"""TP8 grouped UINT4 packing and eager dispatch for the 35B-A3B checkpoint."""

import torch
from safetensors import safe_open

from ...quant.grouped_uint4_n32k32 import pack_grouped_uint4_n32k32 as pack_grouped_uint4
from ...quant.grouped_uint4 import pack_grouped_uint4_metadata
from .checkpoint_weights import codes_and_scales



EXPERTS = 256
ROUTES = 8


def _metadata(weight, value):
    matrix = value.reshape(32, -1).to("rpu")
    packed = torch.ops.rpu.w4_pgrp_prepare_metadata(weight, matrix)
    return packed.view_as(value)


def _projection(f, root, role):
    row_parallel = role == "down"
    partition = "row" if row_parallel else "col"
    packed_w, packed_s = [], []
    for start in range(0, EXPERTS, 16):
        names = (f"{root}.{index}.{role}_proj" for index in range(start, start + 16))
        codes, scales = zip(*(codes_and_scales(f, name) for name in names), strict=True)
        packed_w.append(pack_grouped_uint4(torch.stack(codes), partition=partition))
        metadata = torch.stack(scales)
        if row_parallel:
            metadata = metadata.repeat_interleave(2, dim=1)
        packed_s.append(pack_grouped_uint4_metadata(metadata, partition=partition))
    return torch.cat(packed_w), torch.cat(packed_s)


def pack_layer(f, root):
    weights, metadata = zip(*(_projection(f, root, name) for name in ("gate", "up")), strict=True)
    gate_up = torch.cat(weights, dim=1)
    gate_scale = torch.cat(metadata, dim=2)
    del weights, metadata
    down, down_scale = _projection(f, root, "down")
    return dict(gu=gate_up, gs=gate_scale, down=down, ds=down_scale)


def _prepare(w, root):
    cached = w.expert_paths.get(root)
    path = cached if cached is not None else w.root / w.index[root + ".0.gate_proj.qweight"]
    with safe_open(path, framework="pt") as shard:
        if cached is None:
            tensors = pack_layer(shard, root)
        else:
            tensors = {name: shard.get_tensor(name) for name in ("gu", "gs", "down", "ds")}
        return _upload(w, **tensors)


def _upload(w, gu, gs, down, ds):
    first, second = gu.to("rpu"), down.to("rpu")
    if "routed_zeros" not in w.cache:
        down_zero = torch.zeros_like(ds)
        down_zero.select(4, 0).fill_(-8)
        w.cache["routed_zeros"] = (_metadata(first, torch.full_like(gs, -8)), _metadata(second, down_zero))
    gu_zero, down_zero = w.cache["routed_zeros"]
    return first, _metadata(first, gs), gu_zero, second, _metadata(second, ds), down_zero


def routed(w, root, x, ids, weights, shared=None):
    if root not in w.cache:
        w.release_sources()
        w.cache[root] = _prepare(w, root)
    params = w.cache[root]
    single = len(x) == 1 and w.graph is not None
    if single:
        expert_ids, order = ids[0].sort()
        if shared is None:
            sorted_output = w.graph.routed(x, expert_ids, list(params))
        else:
            sorted_output, shared_output = w.graph.routed_shared(x, expert_ids, list(params), shared)
            w.linear_calls += 1
    else:
        flat = ids.reshape(-1)
        order = flat.argsort(stable=True)
        counts = flat.bincount(minlength=EXPERTS).tolist()
        rows = x.index_select(0, order // ROUTES).half().contiguous().to("rpu")
        parts = torch.ops.rpu.qwen4_routed(rows, counts, *params)
        sorted_output = (torch.ops.rpu.qwen4_prefill_read(parts) if w.rpu_decode
                         else parts.cpu().sum(dim=0, dtype=torch.float32))
    w.linear_calls += 2
    original = torch.empty_like(sorted_output)
    original[order] = sorted_output
    output = (original.view(len(x), ROUTES, -1) * weights.unsqueeze(-1)).sum(1)
    return (output, shared_output) if single and shared is not None else output
