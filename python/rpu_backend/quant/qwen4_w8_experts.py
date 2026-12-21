"""Convert one Qwen4 target layer's routed FP8 experts into grouped W8A16 TP8 tensors."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from .fp8 import pack_grouped_weight
from .qwen4_rtn_int4 import BASE, Source, dequantize


_EXPERTS = 256
_BATCH = 8
_ROLES = ("gate", "up", "down")


def pack_grouped_scale(scale: torch.Tensor) -> torch.Tensor:
    """Retain FP16 per-expert scales with the unified ABI's 256-byte stride.

    N remains the logical output width in the launcher. Padding is only at
    the end of each expert's scale row, including for column TP layouts.
    """
    if (not isinstance(scale, torch.Tensor) or scale.dim() != 2
            or scale.dtype != torch.float16 or scale.numel() == 0):
        raise ValueError("grouped scale requires nonempty FP16 [experts,N]")
    experts, n = scale.shape
    if not 1 <= experts <= 32768:
        raise ValueError("grouped experts must be in [1,32768] for m_sizes byte offsets")
    source = scale.detach().to("cpu")
    physical_n = (n + 127) // 128 * 128
    if physical_n == n:
        return source.contiguous()
    padded = source.new_zeros((experts, physical_n))
    padded[:, :n].copy_(source)
    return padded


def _fields(source, prefix):
    for role in _ROLES:
        rows, cols = (2048, 512) if role == "down" else (512, 2048)
        name = f"{prefix}.{role}_proj.weight"
        for key, dtype, shape, size in (
            (name, "F8_E4M3", [rows, cols], rows * cols),
            (name + "_scale_inv", "F32", [rows // 128, cols // 128], rows * cols // 4096),
        ):
            info = source.entries.get(key)
            if info is None or info[2:] != (size, dtype, shape):
                raise ValueError(f"invalid Qwen4 expert tensor: {key}")
            yield key


def _read_batch(source, fields, files, stack):
    # Respect custom readers, including those with their own prefetch/cache.
    # The standard Source opens a shard per field. Keep one descriptor per
    # shard here and coalesce adjacent byte ranges within this batch only.
    blocks = {}
    if type(source) is not Source:
        for key in fields:
            data = source.read(key)
            if len(data) != source.entries[key][2]:
                raise EOFError(key)
            blocks[key] = data
    else:
        spans = sorted((*source.entries[k][:3], k) for k in fields)
        i = 0
        while i < len(spans):
            path, start, size, key = spans[i]
            stop = start + size
            j = i + 1
            while j < len(spans) and spans[j][:2] == (path, stop):
                stop += spans[j][2]
                j += 1
            if path not in files:
                files[path] = stack.enter_context(path.open("rb"))
            f = files[path]
            f.seek(start)
            data = memoryview(f.read(stop - start))
            if len(data) != stop - start:
                raise EOFError(key)
            for _, offset, count, field in spans[i:j]:
                blocks[field] = data[offset - start:offset - start + count]
            i = j
    return SimpleNamespace(entries=source.entries, read=blocks.__getitem__)


def _quantize(source, name):
    # Quantize FP32 dequantized values directly. Round the scales to storage
    # precision before dividing, just as in Weights.prepare(..., "w8").
    with np.errstate(over="ignore", invalid="ignore"):
        w = dequantize(source, name)
        step = np.maximum(np.abs(w).max(axis=1) / np.float32(127), np.float32(1e-7))
        scales = step.astype(np.float16)
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"invalid Qwen4 W8 scale: {name}")
    w /= scales.astype(np.float32)[:, None]
    np.rint(w, out=w)
    return torch.from_numpy(w.clip(-127, 127).astype(np.int8)), torch.from_numpy(scales)


def _pack_batch(batch, prefixes, pool):
    names = [f"{p}.{role}_proj" for p in prefixes for role in _ROLES]
    weights, scales = zip(*pool.map(lambda name: _quantize(batch, name), names), strict=True)
    n = len(prefixes)
    # Each TP rank consumes its own gate slice followed by its own up slice.
    # The same permutation must be applied to the per-output scales.
    def join(parts):
        g, u = (torch.stack(parts[j::3]).view(n, 8, 64, -1) for j in (0, 1))
        return torch.cat((g, u), dim=2).reshape(n, 1024, -1)

    return dict(gu=pack_grouped_weight(join(weights), partition="col"),
                gs=pack_grouped_scale(join(scales).squeeze(-1)),
                down=pack_grouped_weight(torch.stack(weights[2::3]), partition="row"),
                ds=pack_grouped_scale(torch.stack(scales[2::3])))


def pack_expert_layer(source, layer, *, workers=4, expert_ids=None):
    """Read a target layer from a Qwen4 FP8 Source and return CPU gu, gs, down, ds.

    The result always has 256 rows in expert-ID order. Restricting expert_ids
    is for isolated tests only. Unselected rows have zero weights and unit
    scales and must never be routed to. Full layers require all 256 experts.
    """
    if type(layer) is not int or not 0 <= layer < 40:
        raise ValueError("Qwen4 target layer must be in [0, 39]")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be in [1, 16]")
    ids = list(range(_EXPERTS) if expert_ids is None else expert_ids)
    if (not ids or any(type(i) is not int or not 0 <= i < _EXPERTS for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("expert_ids must contain distinct expert indices in [0, 255]")
    ids.sort()
    names = {i: f"{BASE}{layer}.mlp.experts.{i}" for i in ids}
    fields = {i: tuple(_fields(source, names[i])) for i in ids}
    # Allocate the output once. Float matrices and raw bytes live for at
    # most a small batch of experts, independent of the total expert count.
    out = {}
    for key, width, dtype in (("gu", 2097152, torch.int8), ("gs", 1024, torch.float16),
                              ("down", 1048576, torch.int8), ("ds", 2048, torch.float16)):
        out[key] = torch.empty((_EXPERTS, width), dtype=dtype, device="cpu")
        if len(ids) != _EXPERTS:
            out[key].fill_(1 if dtype == torch.float16 else 0)
    files = {}
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(ids), _BATCH):
            selected = ids[start:start + _BATCH]
            keys = [key for i in selected for key in fields[i]]
            batch = _read_batch(source, keys, files, stack)
            packed = _pack_batch(batch, [names[i] for i in selected], pool)
            index = torch.tensor(selected, dtype=torch.long, device="cpu")
            for k, v in packed.items():
                out[k].index_copy_(0, index, v)
            del batch, packed
    if type(source) is Source:
        source.check()
    return out
