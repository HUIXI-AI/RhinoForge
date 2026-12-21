"""Convert Qwen4 FP8 to GPTQ-v1 symmetric RTN plus a separate raw PLE file.

Run directly on a little-endian CPU with numpy and safetensors installed.
The index is the final publication marker. Use --reuse-ple only for the
separately completed qwen4_fp8_checkpoint.py output from this same checkpoint.
"""

import argparse
import hashlib
import json
import resource
import shutil
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

if __package__:
    from .qwen4_fp8_checkpoint import BASE, INDEX, INDEX_SHA, PLE, Source, dump, pack_ple
else:
    from qwen4_fp8_checkpoint import BASE, INDEX, INDEX_SHA, PLE, Source, dump, pack_ple


def fp8_lut():
    # Construct one sign half of E4M3FN, including the subnormal interval.
    magnitude = np.arange(128, dtype=np.uint8)
    exponent = (magnitude // 8).astype(np.int32)
    fraction = (magnitude % 8).astype(np.float32)
    fraction[exponent != 0] += np.float32(8)
    positive = np.ldexp(fraction, np.maximum(1, exponent) - 10)
    values = np.concatenate((positive, -positive))
    values[127::128] = np.nan
    return values


LUT = fp8_lut()


def dequantize(src, name):
    field = name + ".weight"
    _, _, _, encoding, shape = src.entries[field]
    rows, columns = shape
    scales_key = field + "_scale_inv"
    grid = [rows // 128, columns // 128]
    if encoding != "F8_E4M3" or src.entries[scales_key][3:] != ("F32", grid):
        raise ValueError(field)
    factors = np.frombuffer(src.read(scales_key), dtype="<f4").reshape(grid)
    if not np.isfinite(factors).all() or np.any(factors < 0):
        raise ValueError(f"bad block scales: {field}")
    bytes_in = np.frombuffer(src.read(field), dtype=np.uint8)
    tiles = LUT[bytes_in].reshape(grid[0], 128, grid[1], 128)
    np.multiply(tiles, factors[:, None, :, None], out=tiles)
    return tiles.reshape(rows, columns)


def _refine_scales(grouped, maximum, scales, nearest, *, importance=None):
    """Fit per-group scales against stored FP16 values, keeping earlier candidates on ties."""
    def error(codes, step):
        residual = grouped - codes * step.astype(np.float32)[..., None]
        if importance is None:
            return np.einsum("ijk,ijk->ij", residual, residual, dtype=np.float64)
        return np.einsum("ijk,ijk,jk->ij", residual, residual, importance, dtype=np.float64)

    def offer(codes, step, valid=True):
        take_error = error(codes, step)
        take = valid & (take_error < best_error)
        np.copyto(best_step, step, where=take)
        np.copyto(best, codes, where=take[..., None])
        np.copyto(best_error, take_error, where=take)

    if importance is None:
        best_step, best = scales.T.copy(), np.clip(nearest, -8, 7)
        best_error = error(best, best_step)
    else:
        # Start with ordinary MSE, then consider the unmodified RTN encoding.
        mse_step, best = _refine_scales(grouped, maximum, scales, nearest)
        if (importance == 1).all():
            return mse_step, best
        best_step = mse_step.T.copy()
        best_error = error(best, best_step)
        offer(np.clip(nearest, -8, 7), scales.T)

    for fraction in (1.0, 0.95, 0.85):
        step = maximum * np.float32(fraction)
        q = np.rint(grouped / step[..., None]).clip(-8, 7)
        if importance is None:
            numerator = np.einsum("ijk,ijk->ij", grouped, q)
            denominator = np.einsum("ijk,ijk->ij", q, q)
            scale = numerator / np.maximum(denominator, 1)
        else:
            numerator = np.einsum("ijk,ijk,jk->ij", grouped, q, importance)
            denominator = np.einsum("ijk,ijk,jk->ij", q, q, importance)
            # A positive weighted sum of squares may be smaller than one.
            scale = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        with np.errstate(over="ignore"):
            candidate = scale.astype(np.float16)
        valid = (candidate > 0) & np.isfinite(candidate)
        rounded = np.where(valid, candidate, np.float16(1))
        codes = np.rint(grouped / rounded.astype(np.float32)[..., None]).clip(-8, 7)
        offer(codes, rounded, valid)
    return np.ascontiguousarray(best_step.T), best


def quantize_activation_aware(w, activations):
    """Fit one G128 expert matrix using that projection's calibration inputs.

    Pass FP32 source weights [out, in] and floating-point calibration rows
    [samples, in]. Use the routed inputs for gate/up and the source gated
    hidden rows for down. An empty calibration matrix gives ordinary MSE.
    Returns the same GPTQ-v1 quartet as quantize(), with no calibration data
    required at inference. This diagnostic API does not publish a checkpoint.
    """
    if (not isinstance(w, np.ndarray) or w.ndim != 2 or w.dtype != np.float32
            or not w.size or w.shape[0] % 8 or w.shape[1] % 128 or not np.isfinite(w).all()):
        raise ValueError("expected finite FP32 G128 expert weights with eight-row alignment")
    x = activations
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype.kind != "f"
            or x.shape[1] != w.shape[1] or not np.isfinite(x).all()):
        raise ValueError("invalid expert calibration inputs")
    if not len(x):
        return quantize(w, 128, scale_method="mse")

    # Normalize within each group, shrinking sparse estimates toward 16
    # isotropic samples. All-zero groups have equal channel importance.
    with np.errstate(over="ignore"):
        moment = np.mean(np.square(x, dtype=np.float64), axis=0).reshape(-1, 128)
        mean = moment.mean(axis=1, keepdims=True)
    if not np.isfinite(mean).all():
        raise ValueError("nonfinite calibration moments")
    relative = np.divide(moment, mean, out=np.ones_like(moment), where=mean > 0)
    importance = ((len(x) * relative + 16) / (len(x) + 16)).astype(np.float32)
    return _quantize(w, 128, "mse", importance)


def quantize(w, group, *, scale_method="absmax"):
    if scale_method not in ("absmax", "mse"):
        raise ValueError("unsupported RTN scale method")
    return _quantize(w, group, scale_method)


def _quantize(w, group, scale_method, importance=None):
    outputs, inputs = w.shape
    grouped = w.reshape(outputs, inputs // group, group)
    maximum = np.max(np.abs(grouped), axis=2)
    maximum[maximum == 0] = 1
    maximum *= np.float32(2 / 15)
    scales = np.ascontiguousarray(maximum.T, dtype="<f2")
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite RTN scale")

    nearest = np.rint(np.divide(grouped, maximum[..., None]))
    if scale_method == "mse":
        scales, nearest = _refine_scales(grouped, maximum, scales, nearest, importance=importance)
    codes = np.clip(nearest + 8, 0, 15).astype(np.uint8).reshape(outputs, inputs)
    pairs = np.bitwise_or(codes[:, ::2], codes[:, 1::2] << 4)
    words = np.ascontiguousarray(pairs.view("<i4").T)
    return dict(qweight=words, scales=scales,
                qzeros=np.full((inputs // group, outputs // 8), 0x77777777, dtype="<i4"),
                g_idx=np.arange(inputs, dtype="<i4") // group)


def dense_shards(src, dst, mapping):
    # Safetensors BF16 bytes need no round trip through a host floating type.
    parts = {}
    for name, (path, _, size, dtype, shape) in src.entries.items():
        if ".mlp.experts." in name or name.startswith(PLE):
            continue
        if dtype != "BF16":
            raise ValueError(name)
        parts.setdefault(path.name, []).append((name, size, shape))
    total = 0
    for number, entries in enumerate(parts.values()):
        out = dst / f"dense-{number:02}.safetensors"
        tmp = out.with_suffix(".partial")
        offset, header = 0, {"__metadata__": {"format": "pt"}}
        for name, size, shape in entries:
            header[name] = {
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, offset + size],
            }
            offset += size
            mapping[name] = out.name
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with tmp.open("xb") as f:
            f.write(struct.pack("<Q", len(encoded)))
            f.write(encoded)
            for name, _, _ in entries:
                src.copy(name, f)
        tmp.rename(out)
        total += offset
    return total


def layer_names(layer):
    base = BASE + str(layer) if layer < 40 else "mtp.layers.0"
    return [
        f"{base}.mlp.experts.{e}.{proj}_proj" for e in range(256) for proj in ("gate", "up", "down")
    ]


def convert(src, dst, group, threads, reuse_ple, *, scale_method="absmax"):
    if scale_method not in ("absmax", "mse"):
        raise ValueError("unsupported RTN scale method")
    if sys.byteorder != "little" or group not in (32, 128) or threads < 1 or threads > 16:
        raise ValueError("requires little endian, group 32 or 128 and 1..16 threads")
    if src.root.resolve() in (dst.resolve(), *dst.resolve().parents):
        raise ValueError("use a separate output directory")
    if dst.exists() and (
        not reuse_ple
        or any(x.name not in ("ple_ngram_fp8.bin", "ple_ngram_meta.json") for x in dst.iterdir())
    ):
        raise FileExistsError(dst)
    expected = set()
    for layer in range(41):
        for name in layer_names(layer):
            shape = [2048, 512] if name.endswith("down_proj") else [512, 2048]
            if src.entries[name + ".weight"][3:] != ("F8_E4M3", shape):
                raise ValueError(name)
            expected.update((name + ".weight", name + ".weight_scale_inv"))
    if expected != {k for k in src.entries if ".mlp.experts." in k}:
        raise ValueError("incomplete expert inventory")
    if reuse_ple:
        meta = json.loads((dst / "ple_ngram_meta.json").read_text())
        digest = hashlib.sha256()
        with (dst / "ple_ngram_fp8.bin").open("rb") as f:
            while block := f.read(8 << 20):
                digest.update(block)
        if meta["index_sha256"] != INDEX_SHA or digest.hexdigest() != meta["sha256"]:
            raise ValueError("PLE identity mismatch")
    else:
        pack_ple(src, dst)
    config = dict(src.config)
    config["quantization_config"] = {
        "bits": 4,
        "group_size": group,
        "sym": True,
        "desc_act": False,
        "quant_method": "gptq",
        "checkpoint_format": "gptq_v1",
    }
    config["rtn_metadata"] = {
        "algorithm": "RTN",
        "zero": 8,
        "ple": "ple_ngram_meta.json",
        "source_index_sha256": INDEX_SHA,
        "scope": "routed_target_and_mtp",
    }
    dump(dst / "config.json", config)
    for path in src.root.iterdir():
        if path.name == "tokenizer-compat":
            shutil.copytree(path, dst / path.name)
        elif path.name not in ("config.json", INDEX) and path.suffix in (".model", ".json"):
            shutil.copy2(path, dst / path.name)
    mapping = {}
    total = dense_shards(src, dst, mapping)
    print("dense", total, flush=True)

    def one(name):
        return quantize(dequantize(src, name), group, scale_method=scale_method)

    metadata = {"format": "pt", "quantization_algorithm": "RTN"}
    if scale_method != "absmax":
        metadata["rtn_scale_method"] = scale_method
    with ThreadPoolExecutor(threads) as pool:
        for layer in range(41):
            names = layer_names(layer)
            out = dst / f"experts-{layer:02}.safetensors"
            data = {}
            for key, values in zip(names, pool.map(one, names)):
                for suffix, array in values.items():
                    data[f"{key}.{suffix}"] = array
                    total += array.nbytes
            tmp = out.with_suffix(".partial")
            save_file(data, tmp, metadata=metadata)
            tmp.rename(out)
            mapping.update(dict.fromkeys(data, out.name))
            del data
            print(
                f"layer {layer:02} peak_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}",
                flush=True,
            )
    src.check()
    dump(dst / INDEX, {"metadata": {"total_size": total}, "weight_map": mapping})
    return {
        "total_size": total,
        "matrices": 41 * 256 * 3,
        "tensors": len(mapping),
        "group": group,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--group", type=int, choices=(32, 128), default=128)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--reuse-ple", action="store_true")
    ap.add_argument("--scale-method", choices=("absmax", "mse"), default="absmax",
                    help="Use original RTN or minimize per-group reconstruction error with FP16 scales")
    args = ap.parse_args()
    start = time.monotonic()
    stats = convert(Source(args.src), args.dst, args.group, args.threads, args.reuse_ple,
                    scale_method=args.scale_method)
    print(json.dumps(dict(stats, scale_method=args.scale_method, seconds=time.monotonic() - start)))


if __name__ == "__main__":
    main()
