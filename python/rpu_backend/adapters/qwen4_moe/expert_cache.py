"""Offline, machine-local cache of target-only TP8 routed weights.

Run with the same checkpoint as inference. No checkpoint file is modified.
The cache is disposable. It is bound to the resolved source directory, local
file identities, packing layout and exact size/shape of each output tensor.
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint_weights import BASE, Weights

LAYOUT = "qwen4-35b-a3b-g128-tp8-q4-n32k32-g64down-v2"
SPEC = {
    "gu": ("U8", [256, 1048576]),
    "gs": ("F16", [256, 4, 2, 8, 4, 64]),
    "down": ("U8", [256, 524288]),
    "ds": ("F16", [256, 1, 32, 8, 4, 64]),
}


LAYERS = 40


def _stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _shards(w):
    for layer in range(LAYERS):
        key = f"{BASE}layers.{layer}.mlp.experts"
        filename = w.index[f"{key}.0.gate_proj.qweight"]
        yield key, w.root / filename, f"tp8-{layer:02}.safetensors"


def _validate_file(path, key):
    with safe_open(path, framework="pt") as shard:
        if set(shard.keys()) != SPEC.keys() or shard.metadata() != dict(layout=LAYOUT, layer=key):
            raise ValueError(f"wrong TP8 metadata for {key}")
        for field, signature in SPEC.items():
            view = shard.get_slice(field)
            if signature != (view.get_dtype(), view.get_shape()):
                raise ValueError(f"wrong TP8 shape or dtype for {key}.{field}")


def open_cache(w, folder):
    root = Path(folder)
    data = json.loads((root / "manifest.json").read_text())
    stamps = data.get("shards", {})
    if (data.get("source") != str(w.root.resolve()) or data.get("layout") != LAYOUT
            or len(stamps) != LAYERS):
        raise ValueError("wrong Qwen4 TP8 cache layout or source")
    paths = {}
    for layer, source, name in _shards(w):
        dest = root / name
        if stamps.get(layer) != [_stamp(source), _stamp(dest)]:
            raise ValueError(f"stale Qwen4 TP8 cache for {layer}")
        _validate_file(dest, layer)
        paths[layer] = dest
    return paths


def _save_layer(key, source, path, pack):
    before = _stamp(source)
    with safe_open(source, framework="pt") as shard:
        payload = pack(shard, key)
    save_file(payload, path, metadata={"layer": key, "layout": LAYOUT})
    with safe_open(path, framework="pt") as readback:
        for name in payload:
            if not torch.equal(readback.get_tensor(name), payload[name]):
                raise ValueError(f"TP8 verification failed for {key}.{name}")
    if _stamp(source) != before:
        raise ValueError(f"source changed during TP8 conversion: {key}")
    _validate_file(path, key)
    return [before, _stamp(path)]


@torch.inference_mode()
def build(root, folder):
    from .expert_dispatch import pack_layer

    start = time.monotonic()
    w = Weights(root)
    try:
        source_dir = w.root.resolve()
        folder = Path(folder).resolve()
        if folder.is_relative_to(source_dir):
            raise ValueError("place TP8 cache outside the checkpoint")
        folder.mkdir(mode=0o700, parents=True)
        if shutil.disk_usage(folder).free < (18 << 30):
            raise OSError("insufficient space for the target expert cache")
        entries = {}
        for key, source, name in _shards(w):
            path = folder / name
            entries[key] = _save_layer(key, source, path, pack_layer)
            print(name, path.stat().st_size, round(time.monotonic() - start, 2), flush=True)
        manifest = dict(layout=LAYOUT, source=str(source_dir), shards=entries)
        pending = folder / "manifest.partial"
        pending.write_text(json.dumps(manifest, indent=2))
        os.replace(pending, folder / "manifest.json")
        open_cache(w, folder)
        print(json.dumps(dict(layers=LAYERS, bytes=sum(p.stat().st_size for p in folder.iterdir()),
                              seconds=time.monotonic() - start)))
    finally:
        w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    build(args.root, args.output)


if __name__ == "__main__":
    main()
