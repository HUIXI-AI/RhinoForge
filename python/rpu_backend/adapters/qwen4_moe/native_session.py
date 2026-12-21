"""Bind model weights once and hand a private decode branch to the native runner."""

from types import SimpleNamespace

import torch

from .checkpoint_weights import BASE, pack_gdn
from .sparse_kv_cache import CompactKV, DeviceKV
from .speculative_decode import Prefix, token_at


LINEAR = tuple(BASE + f"layers.{i}.linear_attn" for i in range(40) if i % 4 != 3)
ATTENTION = tuple(BASE + f"layers.{i}.self_attn" for i in range(3, 40, 4))
PLE = BASE + "layers.1.ple"
MTP = "mtp.layers.0.self_attn"


class NativeDecoder:
    def __init__(self, generator, mtp, *, optimize_m1=False, serial_ple=False):
        if optimize_m1 and mtp:
            raise ValueError("M1 optimizations require greedy decoding")
        from rpu_backend._cpp_ext import Qwen4Session

        self.optimize_m1 = optimize_m1
        model = generator.model
        weights, table = model.w, model.table
        self.model = model
        self.measure = False
        self.last_metrics = {}
        small = torch.empty(1, 2048)
        projection, _ = weights.joint_parts(small, (PLE + ".key_proj", PLE + ".value_proj"))
        gains = [weights.param(PLE + "." + name + ".weight").view(4, 2048)
                 for name in ("norm_key", "norm_query", "norm_conv")]
        head, scales = zip(*weights.dense_parts("lm_head"))
        bind = dict(optimize_m1=optimize_m1, embeddings=weights.token_embeddings(resident=optimize_m1),
                    target_head=head, target_scales=tuple(s for s in scales if s is not None),
                    target_mixer=weights.hc_weights(BASE + "hyper_connection_mixer", True)[:3],
                    ple=projection, gains=torch.stack(gains) + 1,
                    taps=weights.param(PLE + ".conv1d.weight").select(1, 0).T.contiguous(),
                    table=table.table, lookup=table.lut, eos=table.eos, budget=table.row_budget,
                    multipliers=table.mult.tolist(), sizes=table.sizes.tolist(), offsets=table.offsets.tolist())
        if serial_ple:
            if not optimize_m1 or getattr(table, "parallel_ple", False):
                raise ValueError("serial_ple requires greedy M1 with parallel_ple disabled")
            from rpu_backend._cpp_ext import Qwen4RowReader

            bind.update(ple_reader=Qwen4RowReader(1), ple_fd=table.stream.fileno())
        elif getattr(table, "parallel_ple", False) and (reader := table.parallel_reader()):
            bind.update(ple_reader=reader, ple_fd=table.stream.fileno())
        if mtp:
            mapping, packed, metadata = weights.cache.get("draft_vocab", (None, head, scales))
            bind.update(mtp_head=packed, mtp_scales=metadata, mtp_map=mapping,
                        mtp_mixer=weights.hc_weights("mtp.hyper_connection_mixer", True)[:3],
                        norm_e=1 + weights.param("mtp.pre_fc_norm_embedding.weight").view(2048),
                        norm_h=1 + weights.param("mtp.pre_fc_norm_hidden.weight").view(4, 2048))
        self.runtime = Qwen4Session(weights.graph, bind)

    def _bank(self, previous, pos, shifted):
        limit, graph = self.model.limit, self.model.w.graph
        old = previous.arena if isinstance(previous, DeviceKV) else None
        used = old.used if old is not None else 0
        try:
            if pos >= 8192:
                branch = CompactKV.reserve_index(previous, pos, limit, graph=graph)
            else:
                branch = DeviceKV.reserve_index(previous, pos, limit, preallocate=shifted,
                                                graph=graph if shifted else None)
        finally:
            # Native rounds own the writable suffix privately. Only an exported
            # snapshot publishes a new visible cursor to other Python views.
            if old is not None:
                old.used = used
        a = branch.arena
        return a, [a.keys, a.values, a.raw, a.pool]

    @staticmethod
    def _publish_kv(original, tensors, position):
        k, v, raw, pool = tensors
        if k.data_ptr() == original.keys.data_ptr():
            arena = original
        else:
            capacity = len(k) if k.ndim == 3 else min(8192, k.size(1) * 16)
            arena = SimpleNamespace(keys=k, values=v, raw=raw, pool=pool, raw_start=capacity-len(raw))
        arena.used = position
        bank = (CompactKV if k.ndim == 3 else DeviceKV)(arena, position)
        bank.device_index = True
        return bank

    def generate(self, prefix, count, k, stop, progress, batch, publish, cancelled, *, prompt_lookup=False):
        start = len(prefix.ids)
        first = token_at(prefix.next_logits)
        if count == 1 or first in stop:
            self.last_metrics = {}
            if cancelled is not None and cancelled():
                if publish is not None:
                    publish(prefix)
                raise ConnectionAbortedError("client closed the stream")
            if publish is not None:
                publish(prefix)
            return [first], 0, 0
        gdn = [prefix.target[name] for name in LINEAR]
        gdn = [pack_gdn(*v).to("rpu") if isinstance(v, tuple) else v for v in gdn]
        owners, banks = zip(*(self._bank(prefix.target[name], start, False) for name in ATTENTION))
        state = dict(pos=start, limit=self.model.limit, first_token=first, history=prefix.target["ids"],
                     hidden=prefix.hidden, ple=prefix.target[PLE], ple_rows=self.model.table.touched, gdn=gdn, kv=banks)
        if k:
            owner, state["shifted"] = self._bank(prefix.draft[MTP], start-1, True)
            if prompt_lookup and k == 1:
                state["proposal_context"] = prefix.ids[-2048:]
        result = self.runtime.generate(state, count, k, list(stop), batch, publish is not None,
                                       progress, cancelled, self.measure)
        self.model.table.touched = result["ple_rows"]
        self.last_metrics = result.get("metrics", {})
        if "prompt_lookup_rounds" in result:
            self.last_metrics["prompt_lookup_rounds"] = result["prompt_lookup_rounds"]
        if publish is not None:
            live = prefix
            used = result["committed"]
            if used:
                end = start + used
                target = dict(prefix.target, position=end, ids=tuple(result["history"]))
                target.update(zip(LINEAR, result["gdn"], strict=True))
                target[PLE] = result["ple"]
                for name, a, bank in zip(ATTENTION, owners, result["kv"], strict=True):
                    target[name] = self._publish_kv(a, bank, end)
                shifted = None
                if k:
                    shifted = dict(prefix.draft, position=end-1)
                    shifted[MTP] = self._publish_kv(owner, result["shifted"], end-1)
                live = Prefix(prefix.ids + tuple(result["ids"][:used]), target, shifted, result["hidden"],
                              torch.tensor([result["next"]]), prefix.owner)
            publish(live)
        if result["cancelled"]:
            self.last_counts = {key: result[key] for key in (
                "accepted", "proposed", "prompt_lookup_rounds") if key in result}
            raise ConnectionAbortedError("client closed the stream")
        return result["ids"], result["accepted"], result["proposed"]
