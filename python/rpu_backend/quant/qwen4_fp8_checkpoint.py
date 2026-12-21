"""Bounded byte ranges for the official Qwen4 FP8 checkpoint and its PLE table."""

import hashlib
import json
import math
import os
import struct
from pathlib import Path

BASE = "model.language_model.layers."
PLE = BASE + "1.ple.ple_embedding."
TABLE = PLE + "ngram_embedding."
ROWS = 1250028
INDEX = "model.safetensors.index.json"
CONFIG_SHA = "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f"
INDEX_SHA = "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


class Source:
    widths = {"F8_E4M3": 1, "BF16": 2, "F32": 4, "I64": 8}

    def __init__(self, root):
        self.root = Path(root)
        self.config = self._metadata("config.json", CONFIG_SHA)
        mapping = self._metadata(INDEX, INDEX_SHA)["weight_map"]
        self.stats, self.entries = {}, {}
        for filename in sorted(set(mapping.values())):
            self._index_shard(filename, mapping)
        if self.entries.keys() != mapping.keys():
            raise ValueError("checkpoint index does not match source shards")

    def _metadata(self, name, expected):
        raw = (self.root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected Qwen4-35B-A3B-FP8 {name}")
        return json.loads(raw)

    def _index_shard(self, filename, mapping):
        path = self.root / filename
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 16 << 20:
                raise ValueError(f"invalid safetensors header: {filename}")
            descriptors = json.loads(stream.read(size))
            payload_at = stream.tell()
        self.stats[filename] = stat.st_size, stat.st_mtime_ns
        descriptors.pop("__metadata__", None)
        cursor = 0
        for name, field in sorted(descriptors.items(), key=lambda pair: pair[1]["data_offsets"]):
            start, stop = field["data_offsets"]
            dtype, shape = field["dtype"], field["shape"]
            nbytes = stop - start
            if (name in self.entries or mapping.get(name) != filename or start != cursor
                    or nbytes != math.prod(shape) * self.widths[dtype]):
                raise ValueError(f"invalid tensor: {name}")
            self.entries[name] = path, payload_at + start, nbytes, dtype, shape
            cursor = stop
        if payload_at + cursor != stat.st_size:
            raise ValueError(f"incomplete shard: {filename}")

    def read(self, name):
        file, offset, size, _, _ = self.entries[name]
        with file.open("rb") as stream:
            stream.seek(offset)
            raw = stream.read(size)
        if len(raw) != size:
            raise EOFError(name)
        return raw

    def copy(self, name, out, digest=None):
        file, offset, remaining, _, _ = self.entries[name]
        with file.open("rb") as stream:
            stream.seek(offset)
            while remaining:
                block = stream.read(min(8 << 20, remaining))
                if not block:
                    raise EOFError(name)
                out.write(block)
                if digest is not None:
                    digest.update(block)
                remaining -= len(block)

    def check(self):
        for name, original in self.stats.items():
            current = (self.root / name).stat()
            if (current.st_size, current.st_mtime_ns) != original:
                raise ValueError(f"source changed: {name}")


def pack_ple(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / "ple_ngram_fp8.bin"
    meta = dest / "ple_ngram_meta.json"
    if target.exists() or meta.exists():
        raise FileExistsError(target)
    (scale,) = struct.unpack("<f", b"\0\0" + source.read(TABLE + "weight_scale"))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid PLE scale")
    info = {
        "weight_scale": scale,
        "eos_token_id": source.config["text_config"]["eos_token_id"],
        "total_rows": 128 * ROWS,
        "head_dim": 128,
        "dtype": "F8_E4M3",
        "index_sha256": INDEX_SHA,
    }
    for name, size in (
        ("layer_multipliers", 3),
        ("ngram_heads_offsets", 16),
        ("ngram_heads_vocab_sizes", 16),
    ):
        info[name] = struct.unpack(f"<{size}q", source.read(PLE + name))
    tmp = target.with_suffix(".partial")
    digest = hashlib.sha256()
    with tmp.open("xb") as f:
        for i in range(128):
            key = TABLE + f"shard_{i}.weight"
            if source.entries[key][3:] != ("F8_E4M3", [ROWS, 128]):
                raise ValueError(key)
            source.copy(key, f, digest)
            if i % 16 == 15:
                print(f"PLE {i + 1}/128", flush=True)
        f.flush()
        os.fsync(f.fileno())
    source.check()
    info["sha256"] = digest.hexdigest()
    tmp.rename(target)
    dump(meta, info)
    return info


def main():
    import sys

    print(pack_ple(Source(sys.argv[1]), Path(sys.argv[2])))


if __name__ == "__main__":
    main()
