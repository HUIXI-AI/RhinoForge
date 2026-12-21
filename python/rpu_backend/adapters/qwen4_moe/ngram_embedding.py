"""Qwen4's 16 hashed lexical heads backed by the checkpoint's read-only FP8 table."""

import errno
import hashlib
import json
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
import torch


PLE_SHA256 = "c7fc1c3c47ca02e4a06bc930bec3c8f46b26f74ddcce4e4ce62698d1346273f2"


def verify_ple(stream, meta):
    """Check the same file descriptor the read-only mapping will use."""
    if meta.get("sha256") != PLE_SHA256:
        raise ValueError("Unexpected 1212 PLE metadata")
    digest = hashlib.sha256()
    while block := stream.read(8 << 20):
        digest.update(block)
    if digest.hexdigest() != PLE_SHA256:
        raise ValueError("Unexpected 1212 PLE table")
    stream.seek(0)


class PleTable:
    WIDTH = 128
    HEADS = 16
    ROWS = 160003584
    VOCAB = 248320

    def __init__(self, root, budget_mb=512, *, ple_file=None, parallel_ple=False):
        root = Path(root)
        meta = json.loads((root / "ple_ngram_meta.json").read_text())
        path = root / "ple_ngram_fp8.bin" if ple_file is None else Path(ple_file)
        self.eos = meta["eos_token_id"]
        self.mult = np.asarray(meta["layer_multipliers"], dtype=np.int64)
        self.sizes = np.asarray(meta["ngram_heads_vocab_sizes"], dtype=np.int64)
        self.offsets = np.asarray(meta["ngram_heads_offsets"], dtype=np.int64)
        scale = meta["weight_scale"]
        shape = (meta["total_rows"], meta["head_dim"])
        if (shape != (self.ROWS, self.WIDTH) or self.eos != 248044 or
                meta["dtype"] != "F8_E4M3" or path.stat().st_size != self.ROWS * self.WIDTH or
                not np.isfinite(scale) or scale <= 0 or budget_mb < 1 or
                self.mult.shape != (3,) or self.sizes.shape != (self.HEADS,) or
                self.offsets.shape != self.sizes.shape):
            raise ValueError("invalid Qwen4 PLE pack")
        cursor = 0
        for offset, count in zip(self.offsets, self.sizes):
            if int(offset) != cursor or not 0 < int(count) <= self.ROWS - cursor:
                raise ValueError("invalid Qwen4 PLE pack")
            cursor += int(count)

        self.initial = (self.eos, self.eos)
        codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.lut = (codes.float() * scale).half().numpy()
        self.row_budget = (budget_mb << 20) // max(65536, mmap.PAGESIZE)
        self.touched = 0
        self.stream = path.open("rb")
        try:
            if ple_file is not None:
                verify_ple(self.stream, meta)
            self.mapping = mmap.mmap(self.stream.fileno(), 0, access=mmap.ACCESS_READ)
        except BaseException:
            self.stream.close()
            raise
        self.mapping.madvise(mmap.MADV_RANDOM)
        self.table = np.ndarray(shape, dtype=np.uint8, buffer=self.mapping)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-read")
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-lookup")
        self._lock = Lock()
        from rpu_backend import _cpp_ext
        self._library = getattr(_cpp_ext, "Qwen4RowReader", None)
        self._row_reader = None
        self.parallel_ple = parallel_ple

    def parallel_reader(self):
        """Lazily share the same worker pool across prefill and native decode."""
        if self._library and self._row_reader is None:
            try:
                self._row_reader = self._library(min(16, len(os.sched_getaffinity(0))))
            except OSError as error:
                if error.errno not in (errno.EAGAIN, errno.ENOMEM):
                    raise
                self._library = None
        return self._row_reader

    @property
    def prefetch_tiles(self):
        return 4 if self._library else 1

    def indices(self, tokens, history):
        current = np.asarray(tokens)
        if (current.ndim != 1 or not 1 <= current.size <= 4096 or
                current.dtype.kind not in "iu" or current.min() < 0 or current.max() >= self.VOCAB or
                len(history) != 2 or min(history) < 0 or max(history) >= self.VOCAB):
            raise ValueError("expected 1..4096 valid token IDs and two previous IDs")
        window = np.empty(current.size + 2, dtype=np.int64)
        window[:2] = history
        window[2:] = current
        prev = window[1:-1]
        two = np.bitwise_xor(window[2:] * self.mult[0], prev * self.mult[1])
        # An EOS immediately to the left severs the three-token history.
        ancestor = np.where(prev == self.eos, self.eos, window[:-2])
        three = np.bitwise_xor(two, ancestor * self.mult[2])
        result = np.empty((current.size, self.HEADS), dtype=np.int64)
        for first, hashed in ((0, two), (8, three)):
            heads = slice(first, first + 8)
            np.remainder(hashed[:, None], self.sizes[heads], out=result[:, heads])
        result += self.offsets
        return result, (int(window[-2]), int(window[-1]))

    def _warm(self, rows):
        page_size = mmap.PAGESIZE
        pages = np.unique(rows * self.WIDTH // page_size)
        # Adjacent mapped rows need a single read-ahead call for the range.
        starts = np.r_[0, np.flatnonzero(np.diff(pages) != 1) + 1]
        for begin, end in zip(starts, np.r_[starts[1:], len(pages)]):
            os.posix_fadvise(self.stream.fileno(), int(pages[begin]) * page_size,
                             int(end - begin) * page_size, os.POSIX_FADV_WILLNEED)

    def schedule(self, tokens, history):
        return self.reader.submit(self.lookup, tuple(tokens), tuple(history))

    def lookup(self, tokens, history):
        indices, updated = self.indices(tokens, history)
        output = np.empty((len(indices), self.HEADS, self.WIDTH), dtype=np.float16)
        batch_rows = max(1, min(128, self.row_budget // self.HEADS))
        with self._lock:
            if self.stream.closed:
                raise ValueError("PLE table is closed")
            if (self.parallel_ple or len(indices) >= 128) and (reader := self.parallel_reader()):
                error = reader.read(self.stream.fileno(), indices, self.lut.view(np.uint16),
                                    output.view(np.uint16), self.ROWS)
                if error:
                    raise OSError(error, os.strerror(error))
                return torch.from_numpy(output.reshape(len(indices), -1)), updated
            hint = self.pool.submit(self._warm, indices) if len(indices) >= 128 else None
            for start in range(0, len(indices), batch_rows):
                part = slice(start, start + batch_rows)
                keys = indices[part]
                if keys.size + self.touched > self.row_budget:
                    size = len(self.mapping)
                    span = 1 << 30
                    for offset in range(0, size, span):
                        self.mapping.madvise(mmap.MADV_DONTNEED, offset, min(span, size - offset))
                    self.touched = 0
                # Decode only this batch. Returned features have their own storage.
                output[part] = self.lut[self.table[keys]]
                self.touched += keys.size
            if hint is not None:
                hint.result()
        return torch.from_numpy(output.reshape(len(indices), self.HEADS * self.WIDTH)), updated

    def close(self):
        self.reader.shutdown(wait=True)
        with self._lock:
            if self.stream.closed:
                return
            if self._row_reader is not None:
                self._row_reader = None
            self.pool.shutdown(wait=True)
            self.table = None
            self.mapping.close()
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
