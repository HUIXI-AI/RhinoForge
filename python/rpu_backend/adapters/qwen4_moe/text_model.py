"""Single-sequence Qwen4 text math with branch-safe prefix snapshots.

Eager TP8 uses device Linear projections with CPU reductions, recurrence,
routing, PLE and attention. The CPU path keeps FP32 activations and weights.
"""

import math
from contextlib import contextmanager
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .sparse_kv_cache import (
    CompactKV,
    DeviceKV,
    append_kv,
    can_verify,
    decode_positions,
    index_scores,
    prompt_alignment,
)
from .checkpoint_weights import BASE, unpack_gdn


IMAGE_ROTARY_CACHE_BYTES = 64 << 20


class _ImageTables(NamedTuple):
    layout: tuple
    phases: tuple
    plain: torch.Tensor
    image: torch.Tensor


def rms(x, w, offset=1):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (offset + w)


def causal_conv(x, weight, previous, dilation):
    width = 3 * dilation
    if previous is None:
        previous = x.new_zeros(width, x.size(1))
    # Keep the four rounded products and additions in causal order.
    taps = weight[:, 0, :].T
    if len(x) <= dilation:
        # Each historical tap lies entirely before the new input. Publish
        # an independent history without copying the old prefix twice.
        n = len(x)
        out = previous[:n] * taps[0]
        out.add_(previous[dilation : dilation + n] * taps[1])
        out.add_(previous[2 * dilation : 2 * dilation + n] * taps[2])
        out.add_(x * taps[3])
        return F.silu(out, inplace=True), torch.cat((previous[n:], x))
    window = torch.cat((previous, x))
    if len(x) >= 64:
        taps = taps.contiguous()
    out = window[: len(x)] * taps[0]
    for i in range(1, 4):
        offset = i * dilation
        out.add_(window[offset : offset + len(x)] * taps[i])
    return F.silu(out, inplace=True), window[-width:].clone()


def phases(pos):
    inv = 1e7 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    angles = pos.float()[:, None, None] * inv
    return angles.cos(), angles.sin()


def rope(x, pos, cs=None):
    a, b = x[..., :32], x[..., 32:64]
    c, s = phases(pos) if cs is None else cs
    return torch.cat((a * c - b * s, b * c + a * s, x[..., 64:]), dim=-1)


def sparse_mask(q, keys, pos, length, *, additive=False, compact=False):
    # Incomplete blocks remain visible only through the causal tail.
    counts = (pos + 1) // 4
    scores = index_scores(q, keys)
    complete = torch.arange(len(keys))[None] < counts[:, None]
    scores.masked_fill_(~complete, -torch.inf)
    ids = scores.topk(min(512, len(keys)), dim=1, sorted=False).indices
    if compact:
        if additive or length // 4 != len(keys) or length - len(q) < 2048:
            raise ValueError("compact QSA requires a complete Top-512 set")
        return ids.sort(dim=1).values.int()
    if additive:
        # Each aligned prompt row has >=512 complete candidates. A zero
        # int64 unmasks exactly four FP16 positions in a single scatter.
        n = len(q)
        start = length - n
        if n != 128 or start < 2048 or start % 16 or length != 4 * len(keys):
            raise ValueError("expected an aligned sparse 128-row prompt block")
        if length <= 8192:
            return ids.to(torch.int16).contiguous()
        out = torch.full((n, length), -torch.inf, dtype=torch.float16)
        out.view(torch.int64).scatter_(1, ids, 0)
        # The first three queries of every four-row block also see their
        # causal tail. The fourth query ranks a complete block normally.
        groups = out[:, start:].view(n // 4, 4, n // 4, 4)
        tails = groups.diagonal(dim1=0, dim2=2)[:3]
        triangle = torch.full((3, 4), -torch.inf, dtype=out.dtype).triu_(1)
        tails.copy_(triangle.unsqueeze(-1))
        return out
    selected = torch.zeros_like(complete)
    selected.scatter_(1, ids, True)
    mask = torch.arange(length)[None] <= pos[:, None]
    mask[:, : 4 * len(keys)] &= (selected | ~complete).repeat_interleave(4, 1)
    return mask


class Text:
    def __init__(
        self,
        weights,
        table,
        limit=4096,
        *,
        native_decode=True,
        fused_decode=True,
        packed_draft_prefill=False,
    ):
        self.w = weights
        self.table = table
        self.wide_limit = 262144 if getattr(weights, "sparse_kv", False) else 8192
        if not 1 <= limit <= max(32768, self.wide_limit):
            raise ValueError("unsupported context capacity")
        self.limit = limit
        self.native_decode = native_decode
        self.fused_decode = native_decode and fused_decode
        if packed_draft_prefill and not getattr(weights, "fused_draft", False):
            raise ValueError("packed draft prefill requires the installed MTP layer")
        self.packed_draft_prefill = packed_draft_prefill
        self._attention = None
        self._rope_tables = None
        self._phase_pos = None
        self._phase_cs = None
        self.image_prompt = None
        self._image_cs = None
        self._image_rotary = None

    def _image_tables(self, prompt, end):
        tables = self._image_rotary
        if tables is not None and tables.layout == prompt.position_layout and tables.image.size(1) >= end:
            return tables
        del tables
        self._image_rotary = None
        # Two FP32 phase vectors and two pairs of FP16 device tables per row.
        max_rows = IMAGE_ROTARY_CACHE_BYTES // (32 * (2 * 4 + 4 * 2))
        capacity = end
        if end <= max_rows:
            capacity = min((end + 2047) // 2048 * 2048, max_rows, max(32768, self.limit))
        indices = torch.arange(capacity)
        cs = prompt.phases(indices)
        plain = torch.stack(phases(indices)).squeeze(2).half().contiguous()
        image = torch.stack(cs).squeeze(2).half().contiguous()
        tables = _ImageTables(prompt.position_layout, cs, plain, image)
        if end <= max_rows:
            self._image_rotary = tables
        return tables

    @contextmanager
    def image_positions(self, prompt, count):
        # Padding and speculative lookahead can read past the last emitted token.
        end = min(max(32768, self.limit), len(prompt.ids) + count + 128)
        tables = self._image_tables(prompt, end)
        self.image_prompt = prompt
        self._image_cs = tuple(part[:end] for part in tables.phases)
        self._phase_pos = None
        try:
            self.w.graph.write_rotary_prefix(*self._rope_tables, tables.image[:, :end].contiguous())
            yield
        finally:
            try:
                self.w.graph.write_rotary_prefix(*self._rope_tables, tables.plain[:, :end].contiguous())
            finally:
                self.image_prompt = self._image_cs = self._phase_pos = self._phase_cs = None

    def input_rows(self, tokens, start):
        rows = self.w.embed(tokens)
        return rows if self.image_prompt is None else self.image_prompt.fill(rows, start)

    def image_phases(self, indices):
        return None if self._image_cs is None else tuple(t.index_select(0, indices) for t in self._image_cs)

    def _single(self, x):
        return self.native_decode and self.w.graph is not None and len(x) == 1

    def norm(self, x, p):
        return rms(x, self.w.param(p + ".weight").view(*x.shape[1:]))

    def hc(self, x, p, final=False):
        if self._single(x):
            return self.w.decode_hc(x, p, final)
        if final and len(x) in (2, 4) and self.native_decode and self.w.packed_stack:
            # The SPM mixer shares both projections with single-token decode.
            return self.w.decode_hc(x, p, True)
        z = self.norm(x, p + ".hc_norm").flatten(1)
        lo = F.silu(self.w.linear(z, p + ".input_mix_weight_down") / 4)
        mix = torch.sigmoid(self.w.linear(lo, p + ".input_mix_weight_up"))
        mixed = (z * mix).view_as(x).mean(1)
        if final:
            return mixed
        inject = 2 * torch.sigmoid(self.w.linear(z, p + ".block_inject_weight") / 4)
        return mixed, inject.unsqueeze(-1)

    def ple(self, x, emb, p, state):
        if self.w.packed_stack:
            key, value = self.w.projections(emb, p + ".key_proj", p + ".value_proj")
        else:
            key = self.w.linear(emb, p + ".key_proj")
            value = self.w.linear(emb, p + ".value_proj")
        return self.ple_mix(x, key, value, p, state)

    def ple_mix(self, x, key, value, p, state):
        short_state = len(x) in (1, 2, 4) and p in state
        if short_state and getattr(self.w, "compact_gates", False) and self.w.graph is not None:
            if getattr(self, "_short_ple", None) is None:
                fields = ("norm_key", "norm_query", "norm_conv")
                gains = [self.w.param(f"{p}.{field}.weight").reshape(4, 2048) for field in fields]
                taps = self.w.param(f"{p}.conv1d.weight").select(1, 0).transpose(0, 1).contiguous()
                self._short_ple = (torch.stack(gains) + 1, taps)
            scales, taps = self._short_ple
            output, next_history = torch.ops.rpu.qwen4_ple_mix(x, key, value, scales, taps, state[p])
            state[p] = next_history
            return output
        key = self.norm(key.view_as(x), p + ".norm_key")
        query = self.norm(x, p + ".norm_query")
        scores = (query * key).sum(-1, keepdim=True).div_(math.sqrt(2048))

        def gate_fn(row):
            return torch.sigmoid(row.sign() * row.abs().clamp_min(1e-6).sqrt())

        # Four scalar gates use a different sigmoid path from larger batches on ARM.
        # A single rounded FP16 residual can perturb routing in later layers.
        if len(x) in (2, 4) and self.w.packed_stack:
            gate = torch.cat([gate_fn(row) for row in scores.split(1)])
        else:
            gate = gate_fn(scores)
        value = gate * value.unsqueeze(1)
        z = self.norm(value, p + ".norm_conv").flatten(1)
        weight = self.w.param(p + ".conv1d.weight")
        if getattr(self.w, "packed_stack", False):
            # The checkpoint stores adjacent taps, while each update reads
            # all 8192 columns of a single tap. Prepare that layout once.
            prepared = getattr(self, "_ple_conv", None)
            if prepared is None or prepared[0] is not weight:
                self._ple_conv = weight, weight.transpose(0, 2).contiguous().transpose(0, 2)
            weight = self._ple_conv[1]
        conv, state[p] = causal_conv(z, weight, state.get(p), 3)
        return value.add_(conv.view_as(value)).add_(x)

    def gdn(self, x, p, state):
        past = state.get(p)
        if self.fused_decode and self._single(x) and self.w.gdn_spm and past is not None:
            out, state[p] = self.w.decode_mixer(x, p, past)
            return out
        if isinstance(past, torch.Tensor):
            past = unpack_gdn(past)
        history, carry = past if past is not None else (None, None)
        if self.fused_decode and self._single(x) and history is not None:
            y, state[p] = self.w.decode_gdn(x, p, history, carry)
            return y
        qkv, z = self.w.projections(x, p + ".in_proj_qkv", p + ".in_proj_z")
        qkv, history = causal_conv(qkv, self.w.param(p + ".conv1d.weight"), history, 1)
        q, k, v = qkv.view(len(x), 64, 128).split((16, 16, 32), 1)

        def l2(y):
            return (y * torch.rsqrt(y.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(
                2, 1
            )

        q, k = l2(q) / math.sqrt(128), l2(k)
        if self._single(x):
            ab = self.w.gate_matrix(p + ".in_proj_a", p + ".in_proj_b")
            a, b = torch.ops.rpu.qwen4_gate_cpu(x, ab).chunk(2, -1)
        else:
            a = self.w.linear(x, p + ".in_proj_a")
            b = self.w.linear(x, p + ".in_proj_b")
        decay = (
            -self.w.param(p + ".A_log").exp() * F.softplus(a + self.w.param(p + ".dt_bias"))
        ).exp()
        beta = torch.sigmoid(b)
        if carry is None:
            carry = x.new_zeros(32, 128, 128)
        if self.w.graph is not None:
            out, carry = torch.ops.rpu.qwen4_gdn_cpu(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                decay.contiguous(),
                beta.contiguous(),
                carry,
            )
        else:
            out = torch.empty_like(v)
            for i in range(len(x)):
                carry = carry * decay[i, :, None, None]
                predicted = torch.bmm(k[i, :, None], carry).squeeze(1)
                delta = beta[i, :, None] * (v[i] - predicted)
                carry.addcmul_(k[i, :, :, None], delta[:, None])
                out[i] = torch.bmm(q[i, :, None], carry).squeeze(1)
        state[p] = history, carry
        y = rms(out, self.w.param(p + ".norm.weight"), offset=0)
        return self.w.linear(y.flatten(1) * torch.sigmoid(z), p + ".out_proj")

    def pool_index(self, raw, idx, length, previous, *, single=False):
        if previous is not None:
            raw = torch.cat((previous[0], raw))
        complete = len(raw) // 4 * 4
        tail = raw[complete:].clone()
        if single and not complete and previous is not None:
            # The unfinished four-token block has no new index key.
            pool = previous[1]
        else:
            pooled = raw[:complete].view(-1, 4, 128).mean(1)
            pooled = rms(pooled, self.w.param(idx + "k_layernorm.weight"))
            starts = torch.arange(length - len(raw), length - len(tail), 4)
            pool = rope(pooled[:, None], starts, self.image_phases(starts)).squeeze(1)
            if previous is not None:
                pool = torch.cat((previous[1], pool))
        return tail, pool

    def prompt_index(self, index, idx, pos):
        # Aligned rows are whole groups. Old keys are already in the
        # device pool, independent of the current query normalization.
        q, raw = index.split((512, 128), -1)
        q = rope(rms(q.view(-1, 4, 128), self.w.param(idx + "q_layernorm.weight")), pos, self.image_phases(pos))
        _, fresh = self.pool_index(raw, idx, int(pos[-1]) + 1, None)
        return q.flatten(1), fresh.half().contiguous()

    def index_mask(
        self,
        index,
        idx,
        pos,
        length,
        previous,
        cs=None,
        *,
        history_only=False,
        additive=False,
        compact=False,
    ):
        n = len(index)
        selected = None
        mask = (
            None
            if n == 1 or history_only or length > 2051
            else torch.arange(length)[None] <= pos[:, None]
        )
        qi, raw = index.split((512, 128), -1)
        tail, pool = self.pool_index(raw, idx, length, previous, single=self._single(index))
        if length > 2051 and not history_only:
            qi = rope(
                rms(qi.view(n, 4, 128), self.w.param(idx + "q_layernorm.weight")),
                pos,
                self.image_phases(pos) if cs is None else cs,
            )
            if n == 1 and self.w.graph is not None and not compact:
                selected = decode_positions(qi, pool, length)
            else:
                mask = sparse_mask(qi, pool, pos, length, additive=additive, compact=compact)
        return tail, pool, selected, mask

    def attention(self, x, p, state, pos, projected=None):
        n = len(x)
        if projected is None:
            q, k, v = self.w.projections(x, p + ".q_proj", p + ".k_proj", p + ".v_proj")
        else:
            q, k, v = projected[:, :9216].split((8192, 512, 512), -1)
        q, gate = q.view(n, 16, 512).chunk(2, -1)
        cs = self.image_phases(pos)
        if self.fused_decode and self.w.graph is not None:
            # pos is a fresh, immutable tensor shared by all 40 layers of this call.
            if pos is not self._phase_pos:
                self._phase_pos, self._phase_cs = pos, phases(pos) if cs is None else cs
            cs = self._phase_cs
        q = rope(rms(q, self.w.param(p + ".q_norm.weight")), pos, cs)
        k = rope(rms(k.view(n, 2, 256), self.w.param(p + ".k_norm.weight")), pos, cs)
        v = v.view(n, 2, 256)
        past = state.get(p)
        if isinstance(past, DeviceKV):
            past = past.host()
        arena = None
        if self.w.graph is not None:
            k, v, arena = append_kv(k, v, past, self.limit)
        elif past is not None:
            k, v = torch.cat((past[0], k)), torch.cat((past[1], v))
        mask = None if n == 1 else torch.arange(len(k))[None] <= pos[:, None]
        selected = None
        tail = pool = None
        if self.limit > 2051:
            idx = p + ".indexer."
            index = (
                projected[:, 9216:]
                if projected is not None
                else self.w.linear(x, idx + "index_qk_proj")
            )
            previous = None if past is None else past[2:4]
            tail, pool, selected, mask = self.index_mask(index, idx, pos, len(k), previous, cs)
        state[p] = k, v, tail, pool, arena
        if selected is not None and self._single(x):
            if self._attention is None:
                self._attention = torch.classes.rpu.Qwen4Attention()
            y = self._attention.run(q, k, v, selected)
        else:
            if selected is not None:
                k = k.index_select(0, selected)
                v = v.index_select(0, selected)
            # GQA, eight contiguous query heads share a single key/value head.
            q = q.transpose(0, 1).reshape(2, 8 * n, 256)
            scores = torch.bmm(q, k.permute(1, 2, 0)).reshape(2, 8, n, -1) / 16
            if mask is not None:
                scores.masked_fill_(~mask, -torch.inf)
            prob = scores.softmax(-1)
            y = torch.bmm(prob.reshape(2, 8 * n, -1), v.transpose(0, 1))
            y = y.reshape(16, n, 256).transpose(0, 1)
        return self.w.linear((y * gate.sigmoid()).flatten(1), p + ".o_proj")

    def moe(self, x, p):
        if getattr(self.w, "w8_expert_layers", ()):
            raise ValueError("W8 experts require the installed target stack")
        if self.fused_decode and self._single(x) and p + ".experts" in self.w.cache:
            return self.w.decode_moe(x, p)
        if self._single(x):
            scores = torch.ops.rpu.qwen4_gate_cpu(x, self.w.gate_matrix(p + ".gate"))
        else:
            scores = self.w.linear(x, p + ".gate")
        top, ids = scores.topk(8, dim=1)
        weights = top.softmax(-1)
        shared = p + ".shared_expert."
        names = (shared + "gate_proj", shared + "up_proj")
        paired = self.w.grouped and self._single(x)
        if self.w.grouped:
            from .expert_dispatch import routed

            if paired:
                (packed, _), widths = self.w.joint_parts(x, names)
                out, gu = routed(self.w, p + ".experts", x, ids, weights, packed)
                gate, up = gu.split(widths, dim=-1)
            else:
                out = routed(self.w, p + ".experts", x, ids, weights)
        else:
            out = torch.zeros_like(x)
            # Every token routes once to each selected expert. Keep index updates on CPU.
            order = ids.flatten().argsort(stable=True)
            counts = ids.flatten().bincount(minlength=256).tolist()
            start = 0
            for expert, count in enumerate(counts):
                if count:
                    sel = order[start : start + count]
                    rows = sel // 8
                    y = self.w.expert(x[rows], f"{p}.experts.{expert}")
                    out[rows] += y * weights.flatten()[sel, None]
                    start += count
        if not paired:
            gate, up = self.w.projections(x, *names)
        h = F.silu(gate) * up
        return (
            out
            + self.w.linear(h, shared + "down_proj")
            * self.w.linear(x, p + ".shared_expert_gate").sigmoid()
        )

    def layer(self, x, p, full, state, pos, trace=None):
        name = p + ".attn_hyper_connection"
        branch = p + (".self_attn" if full else ".linear_attn")
        fold = self.fused_decode and self._single(x) and self.w.block_spm
        if fold and full and self.w.rpu_decode and self.limit <= 2051:
            if self._rope_tables is None:
                self._rope_tables = tuple(
                    t.view(2064, 32).half().to("rpu") for t in phases(torch.arange(2064))
                )
            position = int(pos[0])
            kv = DeviceKV.reserve(state.get(branch), position)
            y, alpha = self.w.dense_attention(
                x, branch, name, kv.arena, position, self._rope_tables
            )
            state[branch] = kv
        elif fold and full and (self.limit <= 2051 or self.w.rpu_decode):
            qkv, alpha = self.w.decode_mixer(x, branch, hc_name=name, index=self.limit > 2051)
            y = self.attention(x, branch, state, pos, projected=qkv)
        elif fold and not full and branch in state:
            y, state[branch], alpha = self.w.decode_mixer(x, branch, state[branch], name)
        else:
            u, alpha = self.hc(x, name)
            y = self.attention(u, branch, state, pos) if full else self.gdn(u, branch, state)
        x = x + y[:, None] * alpha
        if trace is not None and p == BASE + "layers.3":
            trace["layer3_attention"] = x.clone()
        u, alpha = self.hc(x, p + ".mlp_hyper_connection")
        return x + self.moe(u, p + ".mlp")[:, None] * alpha

    def draft_input(self, emb, hidden, *, pack=False):
        if getattr(self.w, "w8_expert_layers", ()):
            raise ValueError("W8 experts require greedy target execution without a draft")
        e = self.norm(emb, "mtp.pre_fc_norm_embedding")
        h = self.norm(hidden, "mtp.pre_fc_norm_hidden")
        if pack:
            # One embedding followed by the four shifted residual streams.
            return torch.cat((e[:, None], h), 1)
        e = self.w.linear(e, "mtp.fc_embedding")
        # The shared projection operates independently on all four streams.
        flat = h.flatten(0, 1)
        rows = [self.w.linear(t, "mtp.fc_hidden") for t in flat.split(128)]
        return e[:, None] + torch.cat(rows).view_as(h)

    @staticmethod
    def discard_draft_suffix(anchor, last):
        """Keep only the first row of a private, unpublished draft branch."""
        key = "mtp.layers.0.self_attn"
        head, end = anchor[key], last[key]
        if isinstance(end, DeviceKV):
            if (
                isinstance(head, DeviceKV)
                and end.arena.used == end.length
                and end.arena is head.arena
            ):
                end.arena.used = head.length
            return
        if isinstance(head, DeviceKV):
            return
        arena = end[4]
        if arena is None or arena.used != len(end[0]):
            return
        # A page boundary may have grown the private branch. Keep that
        # allocation but restore the anchor's own partial block and pool.
        n = len(head[0])
        arena.used = n
        anchor[key] = arena.keys[:n], arena.values[:n], head[2], head[3], arena

    def draft_block(self, emb, hidden):
        """Pack a fixed-width shifted draft graph and hide all padded rows."""
        if getattr(self.w, "w8_expert_layers", ()):
            raise ValueError("W8 experts require greedy target execution without a draft")
        n = len(emb)
        packed = emb.new_empty(640, 2048)
        packed[:n] = self.norm(emb, "mtp.pre_fc_norm_embedding")
        packed[128 : 128 + 4 * n] = self.norm(hidden, "mtp.pre_fc_norm_hidden").flatten(0, 1)
        if n < 128:
            packed[n:128].zero_()
            packed[128 + 4 * n :].zero_()
        kv, raw = (
            self.w.graph.draft_history(packed.view(128, -1))
            .flatten()
            .split((128 * 1024, 128 * 128))
        )
        k, v = kv.view(128, 2, 2, 256)[:n].unbind(2)
        return k, v, raw.view(128, 128)[:n]

    def draft_states(self, tokens, cache, hidden):
        """Commit shifted tokens using target hidden states, without a draft head.

        The one-layer draft has no recurrent state after its attention. Neither
        the MoE nor the output logits affect the next step's keys and values.
        """
        if getattr(self.w, "w8_expert_layers", ()):
            raise ValueError("W8 experts require greedy target execution without a draft")
        if self.w.graph is None:
            return self.forward(tokens, cache, draft_hidden=hidden)[2]
        state = dict(cache or {})
        start = state.get("position", 0)
        n = len(tokens)
        if (
            not 0 < n <= 128
            or hidden.shape != (n, 4, 2048)
            or start + n > self.limit
            or any(type(t) is not int or not 0 <= t < 248320 for t in tokens)
        ):
            raise ValueError("invalid shifted MTP prefix")
        pos = torch.arange(start, start + n)
        correct = (
            getattr(self.w, "fused_draft", False)
            and n <= 3
            and (
                2051 <= start
                and start + n <= 8192
                or (self.w.sparse_kv and self.limit > 2051 and start >= 1)
            )
            and isinstance(state.get("mtp.layers.0.self_attn"), DeviceKV)
        )
        bulk = self.packed_draft_prefill and n >= 64 and self.limit > 2051
        emb = self.input_rows(torch.tensor(tokens, dtype=torch.long), start + 1)
        if not bulk:
            x = self.draft_input(emb, hidden, pack=correct and n == 1)
        if correct:
            # Correct only accepted successors. Keep the shifted KV and QSA
            # histories on device instead of unpacking the entire prefix.
            key = "mtp.layers.0.self_attn"
            for j, row in enumerate(x.split(1)):
                if start + j >= 8192:
                    kv = CompactKV.reserve_index(
                        state[key], start + j, self.limit, graph=self.w.graph
                    )
                else:
                    kv = DeviceKV.reserve_index(state[key], start + j, self.limit, preallocate=True)
                arena = kv.arena
                self.w.graph.correct_draft(
                    row.flatten(1), start + j, [arena.keys, arena.values, arena.raw, arena.pool]
                )
                state[key] = kv
            state["position"] = start + n
            return state
        p = "mtp.layers.0.self_attn"
        if bulk:
            from .tp_layer_graph import install_selection

            install_selection(self)
            k, v, raw = self.draft_block(emb, hidden)
        else:
            u, _ = self.hc(x, "mtp.layers.0.attn_hyper_connection")
            k, v = self.w.projections(u, p + ".k_proj", p + ".v_proj")
        k = rope(rms(k.view(n, 2, 256), self.w.param(p + ".k_norm.weight")), pos, self.image_phases(pos))
        past = state.get(p)
        if isinstance(past, DeviceKV):
            past = past.host()
        k, v, arena = append_kv(k, v.view(n, 2, 256), past, self.limit)
        tail = pool = None
        if self.limit > 2051:
            idx = p + ".indexer."
            previous = None if past is None else past[2:4]
            if bulk:
                tail, pool = self.pool_index(raw, idx, len(k), previous)
            else:
                index = self.w.linear(u, idx + "index_qk_proj")
                tail, pool, _, _ = self.index_mask(
                    index, idx, pos, len(k), previous, history_only=True
                )
        state[p] = k, v, tail, pool, arena
        state["position"] = start + n
        return state

    def _choose_target(self, head):
        parts = self.w.dense_parts("lm_head")
        self.w.linear_calls += len(parts)
        return self.w.graph.choose(
            head, [w for w, _ in parts], [s for _, s in parts if s is not None]
        )

    def window_logits(self, hidden, *, choose=False):
        # Use the same 128-row final mixer and precision as forward().
        mixed = self.hc(hidden, BASE + "hyper_connection_mixer", final=True)
        if choose:
            return self._choose_target(mixed[-1:])
        logits = self.w.linear(mixed[-1:], "lm_head")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite Qwen4 output")
        return logits

    def prefill_window(self, tokens, cache, *, keep_hidden=True, keep_last=False):
        from .tp_layer_graph import prefill_window

        state = dict(cache or {})
        start = state.get("position", 0)
        size = len(tokens)
        stop = start + size
        eligible = self.w.wide_prefill and self.w.packed_stack and not self.w.qsa_decode_only
        aligned = start % prompt_alignment(start, self.wide_limit) == 0 and size % 128 == 0
        if (not eligible or not aligned or not 128 <= size <= 4096 or stop > min(self.limit, self.wide_limit)
                or any(type(token) is not int or token < 0 or token >= 248320 for token in tokens)):
            raise ValueError("invalid Qwen4 prompt window")
        blocks = prefill_window(self, tokens, state, start, keep_hidden, keep_last)
        if start == 0:
            self.w.release_sources()
        state["position"] = stop
        return blocks, state

    def can_join_tail(self, start, rows):
        # A single trailing row always takes the decode path. Both tiles must
        # stay inside the dense prefix, including the unused padding.
        if rows not in range(66, 128) or start % 16 or start + 128 > 2048:
            return False
        return (self.wide_limit > 8192 and self.limit > 2051 and self.w.wide_prefill
                and self.w.packed_stack and not self.w.qsa_decode_only)

    def prefill_states(self, tokens, cache):
        _, hidden, state = self.forward(tokens, cache, _states_only=True)
        return hidden, state

    def forward(
        self,
        tokens,
        cache=None,
        *,
        draft_hidden=None,
        trace=None,
        all_logits=False,
        _states_only=False,
        _verification=None,
        _choose=False,
    ):
        if ((trace is not None or draft_hidden is not None or _verification is not None)
                and (getattr(self.w, "w8_attention_layers", ()) or getattr(self.w, "w8_expert_layers", ()))):
            raise ValueError("W8 overrides only support greedy target execution without layer tracing")
        state = dict(cache or {})
        start = state.get("position", 0)
        wide = (
            len(tokens) == 128
            and self.w.graph is not None
            and self.w.wide_prefill
            and trace is None
            and draft_hidden is None
            and start % prompt_alignment(start, self.wide_limit) == 0
            and start + 128 <= self.wide_limit
        )
        tail128 = trace is None and draft_hidden is None and self.can_join_tail(start, len(tokens))
        if self.w.grouped and len(tokens) > 64 and not (wide or tail128):
            raise ValueError("TP8 expects up to 64 rows or a supported aligned prompt block")
        if (
            not 0 < len(tokens) <= 4096
            or start + len(tokens) > self.limit
            or any(type(t) is not int or not 0 <= t < 248320 for t in tokens)
        ):
            raise ValueError("unsupported Qwen4 input or context length")
        if self.w.packed_stack and not self.w.w8_ready:
            from .tp_layer_graph import install_w8

            install_w8(self)
        pos = torch.arange(start, start + len(tokens))
        ids = torch.tensor(tokens, dtype=torch.long)
        emb = self.input_rows(ids, start + int(draft_hidden is not None))
        if draft_hidden is None:
            history = state.get("ids", self.table.initial)
            overlap = (
                self.w.packed_stack
                and trace is None
                and ((start and self._single(emb)) or wide or _verification is not None)
            )
            if overlap:
                ple = self.table.schedule(tokens, history)
            else:
                ple, state["ids"] = self.table.lookup(tokens, history)
            x = emb[:, None, :].expand(-1, 4, -1)
            if _verification is not None:
                from .tp_layer_graph import verify

                if (
                    len(x) not in (2, 4)
                    or not self.w.packed_stack
                    or not self.w.rpu_selection
                    or not can_verify(start, len(x), self.w.sparse_kv and self.limit > 2051)
                ):
                    raise ValueError(
                        "verification requires two or four packed QSA rows within one supported index stripe"
                    )
                x = verify(self, x, ple, state, pos, _verification)
            elif (
                self.wide_limit > 8192
                and self.limit > 2051
                and trace is None
                and start % prompt_alignment(start, self.wide_limit) == 0
                and start + 64 <= self.limit
                and (not start or len(x) > 1)
                and (len(x) < 64 or tail128)
                and not (start + len(x) <= 8192 < start + 64)
            ):
                from .tp_layer_graph import prefill_tail

                x = prefill_tail(self, x, ple, state, start)
            elif (
                len(x) in (64, 128)
                and self.w.graph is not None
                and self.w.stack_prefill
                and trace is None
            ):
                from .tp_layer_graph import prefill

                x = prefill(self, x, ple, state, pos)
            elif start and self._single(x) and self.w.stack_decode and trace is None:
                from .tp_layer_graph import decode

                x = decode(self, x, ple, state, pos)
            else:
                if getattr(self.w, "w8_expert_layers", ()):
                    raise ValueError("W8 experts require the installed target stack")
                for i in range(40):
                    p = BASE + f"layers.{i}"
                    if i == 1:
                        x = self.ple(x, ple.float(), p + ".ple", state)
                        if trace is not None:
                            trace["layer1_ple"] = x.clone()
                    x = self.layer(x, p, i % 4 == 3, state, pos, trace)
                    if trace is not None and i in (0, 1, 3, 39):
                        trace[f"layer{i}"] = x.clone()
            mixer = BASE + "hyper_connection_mixer"
        else:
            if draft_hidden.shape != (len(tokens), 4, 2048):
                raise ValueError("MTP requires the pre-mixer four-stream state")
            fused = (
                getattr(self.w, "fused_draft", False)
                and len(emb) == 1
                and (
                    2051 <= start < 8192 or (self.w.sparse_kv and self.limit > 2051 and start >= 1)
                )
                and trace is None
            )
            x = self.draft_input(emb, draft_hidden, pack=fused)
            if fused:
                from .tp_layer_graph import install_selection, run

                install_selection(self)
                x = run(self, x, state, start, 40, 1)
            else:
                x = self.layer(x, "mtp.layers.0", True, state, pos)
            mixer = "mtp.hyper_connection_mixer"
        logits = None
        if not _states_only:
            # Keep the final mixer's single-row and verification-size dispatch.
            hidden = self.hc(x[64:] if tail128 and not all_logits else x, mixer, final=True)
            if trace is not None:
                trace["mixer"] = hidden.clone()
            head = hidden if all_logits else hidden[-1:]
            if _choose:
                if self.w.graph is None or len(head) not in (1, 2, 4):
                    raise ValueError("greedy selection requires one, two or four TP8 rows")
                if draft_hidden is not None and "draft_vocab" in self.w.cache:
                    logits = self.w.choose_draft(head)
                else:
                    logits = self._choose_target(head)
            else:
                logits = self.w.linear(head, "lm_head")
        if (
            not _choose and logits is not None and not torch.isfinite(logits).all()
        ) or not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite Qwen4 output")
        if self.w.grouped and start == 0:
            self.w.release_sources()
        state["position"] = start + len(tokens)
        return logits, x, state
