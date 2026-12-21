"""Greedy target and speculative generation using immutable prefix snapshots."""

import time
from dataclasses import dataclass, replace

import torch

from .sparse_kv_cache import PREFILL_WINDOW, can_verify, prompt_alignment


@dataclass(frozen=True)
class Prefix:
    ids: tuple
    target: dict
    draft: dict | None
    hidden: torch.Tensor
    next_logits: torch.Tensor
    owner: object


def token_at(scores, row=-1):
    """Private greedy steps may return compact int64 IDs instead of dense logits."""
    return (
        int(scores[row])
        if scores.ndim == 1 and scores.dtype == torch.long
        else int(scores[row].argmax())
    )


@dataclass
class _VerifiedBlock:
    used: int
    scores: torch.Tensor
    hidden: torch.Tensor
    target: object
    batched: bool
    snapshots: dict | None


class Generator:
    def __init__(self, model):
        self.decode_session = None
        self.model = model
        self.owner = object()

    def _prompt_spans(self, start, total, chunk, wide, compact_groups):
        """Yield prompt boundaries and the graph each span can use."""
        model = self.model
        limit = getattr(model, "wide_limit", 8192)
        while start < total:
            rows = chunk
            joined = window = False
            if wide:
                alignment = prompt_alignment(start, limit) if compact_groups else 16
                offset = start % alignment
                if start + 128 <= min(total, limit):
                    rows = alignment - offset if offset else 128
                crosses_dense = start + min(rows, total - start) > 8192
                if limit > 8192 and (compact_groups or crosses_dense):
                    if offset or start + 64 > model.limit:
                        rows = 1

                if hasattr(model, "can_join_tail") and model.can_join_tail(start, total - start):
                    rows = total - start
                    joined = True
                if (rows == 128 and getattr(model.w, "packed_stack", False)
                        and not model.w.qsa_decode_only and hasattr(model, "prefill_window")):
                    final_logits = hasattr(model, "window_logits")
                    last = total if final_logits else total - 1
                    blocks = min(PREFILL_WINDOW // 128, (min(last, limit) - start) // 128)
                    if blocks >= 2 or (blocks == 1 and start == 0 and final_logits):
                        rows = blocks * 128
                        window = True
            end = min(start + rows, total)
            yield start, end, window, joined
            start = end

    def prefill(self, ids, *, mtp=False, prefix=None, trace=None, chunk=None, compact_groups=False,
                dense_logits=False):
        model = self.model
        wide = chunk is None and trace is None and getattr(getattr(model, "w", None), "wide_prefill", False)
        chunk = 64 if chunk is None else chunk
        if not 1 <= chunk <= 4096 or not ids or len(ids) > model.limit:
            raise ValueError("invalid prefill length")
        total = len(ids)
        start = 0
        state = draft = previous = None
        if prefix is not None:
            start = len(prefix.ids)
            if (self.owner is not prefix.owner or tuple(ids[:start]) != prefix.ids
                    or (mtp and start > 1 and prefix.draft is None)):
                raise ValueError("prefix does not cover this request")
            if start == total:
                return prefix
            state, previous = prefix.target, prefix.hidden
            if mtp:
                draft = prefix.draft

        # Only the private greedy session consumes a token ID instead of dense logits.
        compact = (not dense_logits and not mtp and trace is None
                   and getattr(self.decode_session, "optimize_m1", False))
        traces = {}
        for begin, end, window, joined in self._prompt_spans(start, total, chunk, wide, compact_groups):
            part = ids[begin:end]
            final = end == total
            if window:
                extra = {"keep_last": True} if final else {}
                blocks, state = model.prefill_window(part, state, keep_hidden=mtp, **extra)
                if final:
                    logits = model.window_logits(blocks[-1], choose=compact)
                    if not mtp:
                        previous = blocks[-1][-1:].clone()
                if mtp:
                    for row, hidden in enumerate(blocks):
                        offset = row * 128
                        draft = self._shifted_block(part[offset:offset + 128], draft, previous, hidden)
                        previous = hidden[-1:].clone()
                continue

            captured = {} if trace is not None else None
            if not final and captured is None and hasattr(model, "prefill_states"):
                hidden, state = model.prefill_states(part, state)
            elif final and compact:
                logits, hidden, state = self._step(part, state)
            else:
                logits, hidden, state = model.forward(part, state, trace=captured)
            if captured is not None:
                for key, tensor in captured.items():
                    traces.setdefault(key, []).append(tensor)
            if mtp:
                # The target may join a short tail. The draft still advances
                # at its own 64-row convolution and projection boundaries.
                if joined:
                    draft = self._shifted_block(part[:64], draft, previous, hidden[:64])
                    draft = self._shifted_block(part[64:], draft, hidden[63:64], hidden[64:])
                else:
                    draft = self._shifted_block(part, draft, previous, hidden)
            previous = hidden[-1:].clone()
        if trace is not None:
            trace.update({key: torch.cat(parts) for key, parts in traces.items()})
        return Prefix(tuple(ids), state, draft, previous, logits, self.owner)

    def _shifted_block(self, part, draft, previous, hidden):
        shifted = part[1:] if previous is None else part
        if not shifted:
            return draft
        h = hidden[:-1] if previous is None else torch.cat((previous, hidden[:-1]))
        return self._update_draft(shifted, draft, h)

    def _update_draft(self, tokens, cache, hidden):
        if hasattr(self.model, "draft_states"):
            return self.model.draft_states(tokens, cache, hidden)
        return self.model.forward(tokens, cache, draft_hidden=hidden)[2]

    def _step(self, tokens, state, **kwargs):
        if getattr(getattr(self.model, "w", None), "packed_stack", False):
            kwargs["_choose"] = True
        return self.model.forward(tokens, state, **kwargs)

    def draft(self, prefix, first, k):
        return self._propose(prefix, first, k)[0]

    def _propose(self, prefix, first, k, stop=()):
        proposals = []
        anchor = None
        state, previous, token = prefix.draft, prefix.hidden, first
        for index in range(k):
            scores, previous, state = self._step([token], state, draft_hidden=previous)
            token = token_at(scores)
            proposals.append(token)
            if index == 0:
                anchor = state
            if token in stop:
                break
        if len(proposals) > 1 and hasattr(self.model, "discard_draft_suffix"):
            self.model.discard_draft_suffix(anchor, state)
        return proposals, anchor

    def _verify_block(self, prefix, tokens, stop, room, allow_batch):
        weights = getattr(self.model, "w", None)
        packed = getattr(weights, "packed_stack", False)
        joint = (allow_batch and packed and len(tokens) in (2, 4) and weights.rpu_selection
                 and can_verify(prefix.target["position"], len(tokens),
                                getattr(weights, "sparse_kv", False) and self.model.limit > 2051))
        if joint or (allow_batch and not packed):
            snapshots = {} if joint else None
            if joint:
                scores, hidden, target = self._step(tokens, prefix.target, all_logits=True, _verification=snapshots)
            else:
                scores, hidden, target = self.model.forward(tokens, prefix.target, all_logits=True)
            used = 1
            for row, proposed in enumerate(tokens[1:]):
                if token_at(scores, row) != proposed:
                    break
                used += 1
                if proposed in stop:
                    break
            return _VerifiedBlock(used, scores, hidden, target, True, snapshots)

        target = prefix.target
        rows = []
        scores = None
        used = 0
        for token in tokens:
            if used and token_at(scores) != token:
                break
            used += 1
            if token in stop or used == room:
                break
            scores, row, target = self._step([token], target)
            rows.append(row)
        hidden = rows[0] if len(rows) == 1 else torch.cat(rows)
        return _VerifiedBlock(used, scores, hidden, target, False, None)

    def _advance_verified(self, prefix, block, checked, draft):
        n = checked.used
        scores, hidden, target = checked.scores, checked.hidden, checked.target
        if checked.snapshots is not None:
            from .tp_layer_graph import commit_rows

            target = commit_rows(self.model, prefix.target, target, checked.snapshots, block, n)
            scores, hidden = scores[:n], hidden[:n]
        elif checked.batched and n < len(block):
            scores, hidden, target = self.model.forward(block[:n], prefix.target)
        if n > 1:
            draft = self._update_draft(block[1:n], draft, hidden[:n-1])
        return Prefix(prefix.ids, target, draft, hidden[-1:].clone(), scores[-1:].clone(), self.owner)

    def greedy_steps(self, prefix, count, stop=(), *, _compact=False):
        """Yield a token and its preceding snapshot, without consuming stop tokens."""
        if (
            prefix.owner is not self.owner
            or type(count) is not int
            or count < 1
            or len(prefix.ids) + count > self.model.limit
        ):
            raise ValueError("invalid greedy request")
        ids = prefix.ids
        for step, (token, target, hidden, scores) in enumerate(
            self._greedy_rows(prefix, count, stop, _compact)
        ):
            if step:
                prefix = Prefix(ids, target, None, hidden, scores, self.owner)
            yield token, prefix
            if step + 1 < count and token not in stop:
                ids += (token,)

    def _greedy_rows(self, prefix, count, stop, compact):
        # Only callers requesting a public snapshot need the ID history.
        # Rebuilding it per step would copy a 256K prompt on every token.
        step_fn = self._step if compact else self.model.forward
        target, hidden, scores = prefix.target, prefix.hidden, prefix.next_logits
        for step in range(count):
            token = token_at(scores)
            yield token, target, hidden, scores
            if token in stop or step + 1 == count:
                return
            scores, hidden, target = step_fn([token], target)

    def generate(
        self,
        prefix,
        count,
        *,
        k=0,
        stop=(),
        progress=None,
        experimental_batch=False,
        on_prefix=None,
        cancelled=None,
        prompt_lookup=False,
    ):
        if (
            prefix.owner is not self.owner
            or type(count) is not int
            or count < 1
            or count + len(prefix.ids) > self.model.limit
            or k not in (0, 1)
            or (k and len(prefix.ids) > 1 and prefix.draft is None)
        ):
            raise ValueError("invalid decode request or draft prefix")
        result, accepted, proposed = [], 0, 0
        start = time.monotonic()
        session = self.decode_session
        # A single target token already has valid KV and PLE history.
        # Only the shifted draft needs a second prompt token.
        if session is not None and (k == 0 or (experimental_batch and len(prefix.ids) > 1)):
            result, accepted, proposed = session.generate(
                prefix, count, k, stop, progress, experimental_batch, on_prefix,
                cancelled, prompt_lookup=prompt_lookup,
            )
            elapsed = time.monotonic() - start
            stats = {"seconds": elapsed, "decode_tok_s": (len(result) - 1) / max(elapsed, 1e-9),
                     "accepted": accepted, "proposed": proposed}
            if prompt_lookup:
                stats["prompt_lookup_rounds"] = session.last_metrics.get("prompt_lookup_rounds", 0)
            return result, stats
        if k == 0:
            for token, target, hidden, scores in self._greedy_rows(prefix, count, stop, True):
                if cancelled is not None and cancelled():
                    raise ConnectionAbortedError("client closed the stream")
                result.append(token)
                if progress and len(result) < count and token not in stop:
                    progress(result)
            if on_prefix is not None:
                if len(result) > 1:
                    prefix = Prefix(
                        prefix.ids + tuple(result[:-1]), target, None, hidden, scores, self.owner
                    )
                on_prefix(prefix)
        # Only a published prefix needs the concatenated token history.
        # An internal round advances via the target and draft positions.
        committed = 0
        while k and len(result) < count:
            if cancelled is not None and cancelled():
                raise ConnectionAbortedError("client closed the stream")
            anchor = token_at(prefix.next_logits)
            room = count - len(result)
            if anchor in stop or room == 1:
                result.append(anchor)
                break
            # With two places left the anchor alone predicts the final token.
            # A draft and its second target row cannot save another step.
            if room == 2:
                logits, _, _ = self._step([anchor], prefix.target)
                result.extend((anchor, token_at(logits)))
                if progress:
                    progress(result)
                break
            draft, anchor_cache = self._propose(prefix, anchor, min(k, room - 1), stop)
            proposed += len(draft)
            block = [anchor] + draft
            checked = self._verify_block(prefix, block, stop, room, experimental_batch)
            accepted += checked.used - 1
            result.extend(block[:checked.used])
            if progress:
                progress(result)
            if result[-1] in stop or len(result) == count:
                break
            prefix = self._advance_verified(prefix, block, checked, anchor_cache)
            # Drop the rejected suffix before the next reservation inspects
            # live KV views. A retained longer view forces a full-bank copy.
            del checked
            committed = len(result)
        if k and on_prefix is not None:
            # The last block may end at a stop token or a partially verified
            # suffix. Retain only the last fully committed target/draft pair.
            if committed:
                prefix = replace(prefix, ids=prefix.ids + tuple(result[:committed]))
            on_prefix(prefix)
        elapsed = time.monotonic() - start
        return result, {
            "seconds": elapsed,
            "decode_tok_s": (len(result) - 1) / max(elapsed, 1e-9),
            "accepted": accepted,
            "proposed": proposed,
        }
