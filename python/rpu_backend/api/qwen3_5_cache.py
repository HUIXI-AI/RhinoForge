"""Dual cache for Qwen3.5 hybrid attention.

Full-attention layers use the standard 7-D swizzled KV cache (`RPUCache`); GDN
layers carry a recurrent state + a causal-conv1d window state. All three are
parallel-indexed by layer (length == num_layers); full-attn slots of the GDN
states and GDN slots of the KV cache hold empty placeholders.

- `recurrent_states[L]`: `[num_v_heads, head_k_dim, head_v_dim]` — the gated
  delta-rule state (decode updates it in place each step).
- `conv_states[L]`: `[conv_kernel_dim, conv_dim]` — the conv1d window; slots
  0..k-2 are the previous inputs, slot k-1 is scratch (the decode kernel writes
  the new input there, then the conv output). conv output is read from slot k-1
  right after the step.

`gdn_states` is kept as an alias of `recurrent_states` for the C++ forward
signature.
"""
from __future__ import annotations

from numbers import Integral

import torch

from rpu_backend.api.cache import RPUCache, _zero_whole_rpu_tensors
from rpu_backend.api._execution import QWEN3_5_OPTIONAL_PADDING_CAP, QWEN3_5_TOTAL_PADDING_CAP


_VALID_LAYER_TYPES = frozenset({"linear_attention", "full_attention"})


def _positive_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(
            f"Qwen3_5Cache {name} must be a positive integer, got {value!r}"
        )
    return int(value)


def qwen3_5_kv_replication(config, num_cores: int = 8) -> int:
    """One cold profile geometry for both cache allocation and native weights."""
    from rpu_backend.adapters.qwen3_5.quant_scope import (
        validate_legacy_text_profile, validate_modern_27b_profile,
    )

    tc = getattr(config, "text_config", config)
    nkv = _positive_int("num_key_value_heads", tc.num_key_value_heads)
    if validate_legacy_text_profile(config) or validate_modern_27b_profile(config):
        # The controlled 27B route duplicates each original KV head for all
        # its queries. GQA=1 avoids the accumulated SDPA product=6 erratum at
        # C128. The native planner still checks its actual SPM/SDPA domain.
        return int(tc.num_attention_heads) // nkv
    return num_cores // nkv if nkv < num_cores and num_cores % nkv == 0 else 1


class Qwen3_5Cache(RPUCache):
    """RPUCache (KV for full layers) + per-GDN-layer recurrent_state + conv_state."""

    def __init__(self, num_layers, batch_size, max_seq_len,
                 num_kv_heads, head_dim, layer_types,
                 num_v_heads, key_head_dim, value_head_dim, conv_dim, conv_kernel_dim,
                 attn_tp=8, device="rpu", dtype=torch.float16, *, num_cores=8):
        num_layers = _positive_int("num_layers", num_layers)
        logical_max_seq_len = _positive_int("max_seq_len", max_seq_len)
        num_v_heads = _positive_int("num_v_heads", num_v_heads)
        key_head_dim = _positive_int("key_head_dim", key_head_dim)
        value_head_dim = _positive_int("value_head_dim", value_head_dim)
        conv_dim = _positive_int("conv_dim", conv_dim)
        conv_kernel_dim = _positive_int("conv_kernel_dim", conv_kernel_dim)
        try:
            layer_types = tuple(layer_types)
        except TypeError as exc:
            raise ValueError("Qwen3_5Cache layer_types must be an iterable") from exc
        if len(layer_types) != num_layers:
            raise ValueError(
                "Qwen3_5Cache layer_types length must equal num_layers, got "
                f"{len(layer_types)} versus {num_layers}"
            )
        if any(not isinstance(layer_type, str) for layer_type in layer_types):
            raise ValueError("Qwen3_5Cache layer_types entries must be strings")
        invalid_types = sorted(set(layer_types) - _VALID_LAYER_TYPES)
        if invalid_types:
            raise ValueError(
                f"Qwen3_5Cache unsupported layer_types {invalid_types}; "
                f"expected only {sorted(_VALID_LAYER_TYPES)}"
            )
        from rpu_backend.adapters.qwen3_5.cores import core_topology, topology_tuple
        topology = core_topology({"model": {"num_cores": num_cores}})
        gdn_cores = topology.attn_tp
        if topology.num_cores != 8 and (attn_tp != topology.attn_tp or batch_size != 1):
            raise ValueError("reduced Qwen3_5Cache requires B1 and its fixed attention core count")
        self.execution_topology = topology_tuple(topology)
        self.gdn_num_cores = gdn_cores
        if conv_dim % gdn_cores != 0:
            raise ValueError(
                f"Qwen3_5Cache conv_dim must be divisible by {gdn_cores}, got {conv_dim}"
            )
        # Route-B first adds up to 63 mandatory rows for the 64-row GDN grid,
        # then may spend the public optional budget. Keep the public horizon
        # logical while preserving the complete configured search window even
        # when the prompt consumes that horizon.
        physical_max_seq_len = (
            (logical_max_seq_len + QWEN3_5_TOTAL_PADDING_CAP + 15) // 16
        ) * 16
        self.allocated_max_seq_len = physical_max_seq_len
        # The factory below expands logical full-attention KV heads to an
        # effective 8-head width and passes attn_tp=8, matching the SDPA
        # virtual-8 layout used by the swizzled 7-D cache.
        super().__init__(num_layers, batch_size, physical_max_seq_len,
                         num_kv_heads, head_dim, attn_tp=attn_tp,
                         device=device, dtype=dtype,
                         _kv_layer_mask=tuple(t == "full_attention" for t in layer_types))
        self.max_seq_len = logical_max_seq_len
        empty = torch.empty(0, device=device, dtype=dtype)

        def _is_gdn(t):
            return t == "linear_attention"

        self.recurrent_states = [
            torch.zeros(num_v_heads, key_head_dim, value_head_dim,
                        device=device, dtype=dtype) if _is_gdn(t) else empty
            for t in layer_types]
        # conv_state core-major [num_cores, Kc, conv_dim/num_cores] so each core's
        # conv window is a CONTIGUOUS slice (scatter-friendly) — the fused decode
        # runs the GDN mixer 2-heads/core (8-core), and the per-core channels are
        # the reordered [2q|2k|2v] block (see adapter weight prep). conv_dim must
        # be divisible by num_cores.
        self.conv_states = [
            torch.zeros(gdn_cores, conv_kernel_dim, conv_dim // gdn_cores,
                        device=device, dtype=dtype)
            if _is_gdn(t) else empty
            for t in layer_types]
        # C++ forward takes `gdn_states` (== recurrent_states).
        self.gdn_states = self.recurrent_states

    def reset(self):
        """Reset to an empty conversation: KV cache + position (super) plus the
        per-GDN-layer recurrent + conv-window states. Zeroed IN PLACE so the DDR
        addresses the fused decode graph baked at BUILD stay valid — callers that
        reuse one cache across turns must reset rather than reallocate."""
        self.position = self._seen_tokens = 0
        if (getattr(self, "_reset_groups", None) is None
                and len(self.k_caches) == len(self.v_caches)):
            tensors = [tensor for pair in zip(self.k_caches, self.v_caches)
                       for tensor in pair] + self.recurrent_states + self.conv_states
            if _zero_whole_rpu_tensors(tensors):
                return
        super().reset()
        for s in self.recurrent_states:
            s.zero_()
        for s in self.conv_states:
            s.zero_()

    def reset_to_position(self, pos: int):
        """Reset fully at zero; reject non-zero rewinds of recurrent GDN state."""
        if isinstance(pos, bool) or not isinstance(pos, Integral):
            raise ValueError(
                f"Qwen3_5Cache position must be an integer, got {pos!r}"
            )
        pos = int(pos)
        if pos == 0:
            self.reset()
            return
        if pos == self.position:
            return
        raise ValueError(
            "Qwen3_5Cache cannot reset to a non-zero position: KV slots can be "
            "rewound, but recurrent/conv GDN state cannot be reconstructed. "
            "Call reset_to_position(0) and re-feed the full prefix instead."
        )

    def _reset_for_full_prefill(self):
        """Restart at zero when the next prefill overwrites every readable KV row."""
        self.position = self._seen_tokens = 0
        states = self.recurrent_states + self.conv_states
        if not _zero_whole_rpu_tensors(states):
            for state in states:
                state.zero_()

    @classmethod
    def from_config(cls, text_config, max_seq_len, device="rpu",
                    dtype=torch.float16, *, num_cores=8):
        from rpu_backend.adapters.qwen3_5.cores import validate_core_profile
        # Keep the top-level precision declaration for admission and KV layout;
        # HF stores it outside text_config for ordinary multimodal checkpoints.
        config = text_config
        topology = validate_core_profile(config, {"model": {"num_cores": num_cores}})
        text_config = getattr(config, "text_config", config)
        NUM_CORES = topology.attn_tp
        max_seq_len = _positive_int("max_seq_len", max_seq_len)
        nkv = _positive_int(
            "num_key_value_heads", text_config.num_key_value_heads
        )
        # Share the exact installed geometry with the text weight path.
        kv_rep = qwen3_5_kv_replication(config, NUM_CORES)
        nkv_eff = nkv * kv_rep
        attn_tp = NUM_CORES             # full-attn now runs on all 8 cores (replicated KV)
        nvh = _positive_int(
            "linear_num_value_heads", text_config.linear_num_value_heads
        )
        nkh = _positive_int(
            "linear_num_key_heads", text_config.linear_num_key_heads
        )
        kdim = _positive_int(
            "linear_key_head_dim", text_config.linear_key_head_dim
        )
        vdim = _positive_int(
            "linear_value_head_dim", text_config.linear_value_head_dim
        )
        # No GQA weight replication: q/k stay at nkh heads (the nkh→nvh expansion is
        # a runtime tile in build_gdn_mixer). conv_dim uses TRUE nkh — matches
        # gdn_conv_dim in qwen3_5.py and gdn_conv_dim_ in the C++ mixer (8192 for 4B).
        conv_dim = 2 * (nkh * kdim) + nvh * vdim
        return cls(
            num_layers=_positive_int(
                "num_hidden_layers", text_config.num_hidden_layers
            ),
            batch_size=1,
            max_seq_len=max_seq_len,
            num_kv_heads=nkv_eff,
            head_dim=_positive_int("head_dim", text_config.head_dim),
            layer_types=text_config.layer_types,
            attn_tp=attn_tp,
            num_v_heads=nvh,
            key_head_dim=kdim,
            value_head_dim=vdim,
            conv_dim=conv_dim,
            conv_kernel_dim=_positive_int(
                "linear_conv_kernel_dim", text_config.linear_conv_kernel_dim
            ),
            device=device, dtype=dtype, num_cores=topology.num_cores,
        )

    @classmethod
    def from_model(cls, model, max_seq_len, device="rpu", dtype=torch.float16):
        """Allocate KV/GDN state for this installed model's cold core layout."""
        from rpu_backend.adapters.qwen3_5.cores import core_topology, topology_tuple

        fusion = getattr(model, "model", model)
        inner = getattr(fusion, "language_model", fusion)
        state = getattr(inner, "_rpu_qwen3_5", None)
        installed = getattr(state, "execution_topology", None)
        execution = getattr(model, "_rpu_execution", None)
        if execution is None:
            # Direct text installation retains the cold configuration on its
            # runtime state; only the public wrapper publishes _rpu_execution.
            execution = getattr(state, "execution_config", None)
        expected = (core_topology(execution)
                    if execution is not None or installed is None else installed)
        if installed is not None and topology_tuple(installed) != topology_tuple(expected):
            raise ValueError("Qwen3.5 model config no longer matches its installed core layout")
        if expected.num_cores != 8 and installed is None:
            raise ValueError("reduced Qwen3.5 cache requires a completely installed model")
        return cls.from_config(model.config, max_seq_len=max_seq_len, device=device, dtype=dtype,
                               num_cores=expected.num_cores)
