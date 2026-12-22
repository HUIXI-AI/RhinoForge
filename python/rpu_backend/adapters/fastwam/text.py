"""Optional UMT5-XXL prompt encoder for Wan2.2."""
from __future__ import annotations

import html
import math
from pathlib import Path

import torch
from safetensors import safe_open

from .graph import Buffers, device_empty

ROWS = 128
WIDTH = 4096
DEPTH = 24
GROUPS = tuple((first, first + 6) for first in range(0, DEPTH, 6))
PROJECTIONS = {
    "attn.q": (WIDTH, WIDTH), "attn.k": (WIDTH, WIDTH),
    "attn.v": (WIDTH, WIDTH), "attn.o": (WIDTH, WIDTH),
    "ffn.gate.0": (10240, WIDTH), "ffn.fc1": (10240, WIDTH), "ffn.fc2": (WIDTH, 10240),
}
# The last five blocks use scaled FP16 residuals. Some prompts need
# scaling one down projection earlier, before the preceding FFN rounds
# its output to FP16. Only the last group depends on the transition.
SCALE_FROM = 19
RESIDUAL_SCALE = 1 / 16


def valid_embedding(output, mask):
    # A non-finite residual can silently become an all-zero RMSNorm row.
    peaks = output.abs().amax(dim=-1)
    return bool(torch.isfinite(peaks).all()) and torch.equal(peaks.ne(0), mask[0])


class TextAssets:
    groups = len(GROUPS) + 1

    def __init__(self, text_path, tokenizer_path, config):
        if config.text_length != ROWS:
            raise ValueError("The fused UMT5-XXL encoder requires a 128-token text window")
        try:
            from ftfy import fix_text
        except ModuleNotFoundError:
            fix_text = str
        from transformers import AutoTokenizer

        self.path = Path(text_path)
        self.fix_text = fix_text
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        expected = {"token_embedding.weight": (256384, WIDTH), "norm.weight": (WIDTH,)}
        layer = dict(PROJECTIONS, norm1=(WIDTH,), norm2=(WIDTH,))
        layer["pos_embedding.embedding"] = (32, 64)
        for i in range(DEPTH):
            expected.update({f"blocks.{i}.{name}.weight": shape for name, shape in layer.items()})
        with safe_open(self.path, framework="pt") as archive:
            if set(archive.keys()) != expected.keys():
                raise ValueError("Expected FastWAM UMT5-XXL tensors")
            for name, shape in expected.items():
                tensor = archive.get_slice(name)
                if tuple(tensor.get_shape()) != shape or tensor.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"Expected UMT5 tensor {name} {shape}")

    def tokenize(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty FastWAM prompt")
        prompt = " ".join(html.unescape(html.unescape(self.fix_text(prompt))).split())
        values = self.tokenizer([prompt], padding="max_length", truncation=True, max_length=ROWS,
                                add_special_tokens=True, return_tensors="pt")
        return values.input_ids[0], values.attention_mask.bool()


def relative_buckets():
    pos = torch.arange(ROWS)
    delta = pos[None, :] - pos[:, None]
    distance = delta.abs()
    large = 8 + (torch.log(distance.float().clamp_min(8) / 8) / math.log(ROWS / 8) * 8).long()
    return (delta > 0).long() * 16 + torch.where(distance < 8, distance, large.clamp_max(15))


class TextEncoder(Buffers):
    def __init__(self, assets, graphs):
        super().__init__()
        from rpu_backend.runtime.weights import swizzle_linear

        self.graphs = graphs
        self.assets = assets
        self._early_ids = None
        self._tail_prepared = False
        self.hidden = device_empty(ROWS, WIDTH)
        self.keep, self.mask = device_empty(1, ROWS), device_empty(1, ROWS)
        self.output_mask = device_empty(ROWS, WIDTH)
        self.layers = []
        buckets = relative_buckets()
        with safe_open(assets.path, framework="pt") as archive:
            embedding = archive.get_slice("token_embedding.weight")
            self.embedding = device_empty(*embedding.get_shape())
            for start in range(0, self.embedding.size(0), 1024):
                self.embedding[start:start + 1024].copy_(embedding[start:start + 1024].half())
            self.norm = archive.get_tensor("norm.weight").half().to("rpu")
            for i in range(DEPTH):
                def read(name):
                    return archive.get_tensor(f"blocks.{i}.{name}.weight").half()

                weights = []
                for tag in PROJECTIONS:
                    matrix = read(tag)
                    if i >= SCALE_FROM and tag in ("attn.o", "ffn.fc2"):
                        matrix = matrix * RESIDUAL_SCALE
                    weights.append(swizzle_linear(matrix, 1).to("rpu"))
                relative = read("pos_embedding.embedding")[buckets].permute(2, 0, 1)
                self.layers.append((weights, read("norm1").to("rpu"), read("norm2").to("rpu"),
                                    relative.contiguous().view(8, 8, ROWS, ROWS).to("rpu")))

    def _group(self, first, end, early=False):
        x = self.hidden if first == 0 else self.buffers[first - 1]
        for i in range(first, end):
            if i == SCALE_FROM and not early:
                x = self.math("scaled", x, "mul_scalar", scalar=RESIDUAL_SCALE)
            ffn_scale = RESIDUAL_SCALE if early and i + 1 == SCALE_FROM else 1.0
            eps = 1e-6 * (RESIDUAL_SCALE ** 2 if i >= SCALE_FROM else 1)
            weights, norm1, norm2, relative = self.layers[i]
            out = self.slot(i, x.shape)
            torch.ops.rpu.fastwam_umt5_layer(x, weights, norm1, norm2, eps, relative, self.keep, self.mask,
                                             ffn_scale, out)
            x = out
        if end == DEPTH:
            x = self.math("norm", x, "rms", self.norm, 1e-6 * RESIDUAL_SCALE ** 2)
            self.math("output", x, "mul", self.output_mask)

    def _tail(self, early):
        first, end = GROUPS[-1]
        name = "umt5_tail_early" if early else "umt5_tail"
        self.graphs.run(name, self._group, first, end, early, geometry=(first, end, int(early)))

    def encode(self, prompt):
        if not self._tail_prepared and self.graphs.cache.is_frozen():
            raise ValueError("Call prepare_graphs with a prompt to warm the FastWAM text encoder")
        ids, mask = self.assets.tokenize(prompt)
        if int(ids.min()) < 0 or int(ids.max()) >= self.embedding.size(0):
            raise ValueError("UMT5 tokenizer ID exceeds the checkpoint vocabulary")
        self.keep.copy_(mask.half())
        self.mask.copy_((~mask).half() * torch.finfo(torch.float16).min)
        self.output_mask.copy_(mask.view(ROWS, 1).half().expand(ROWS, WIDTH).contiguous())
        self.hidden.copy_(torch.ops.rpu.gather_embedding(self.embedding, ids.int().to("rpu")))
        for first, end in GROUPS[:-1]:
            self.graphs.run(f"umt5_{first}", self._group, first, end, geometry=(first, end))
        return self._finish(ids, mask)

    def _finish(self, ids, mask):
        # Both tails read the same immutable output of block 17 and write
        # the same owned slots. Prime both before the cache enters READY.
        if not self._tail_prepared:
            self._tail(True)
            self._tail_prepared = True
        early = self._early_ids is not None and torch.equal(self._early_ids, ids)
        self._tail(early)
        output = self.buffers["output"].cpu()
        if not valid_embedding(output, mask):
            if early:
                raise RuntimeError("UMT5 produced invalid FP16 prompt embeddings")
            self._tail(True)
            output = self.buffers["output"].cpu()
            if not valid_embedding(output, mask):
                raise RuntimeError("UMT5 produced invalid FP16 prompt embeddings")
            self._early_ids = ids.clone()
        # R1 exposes a CPU view of shared DDR. The next prompt writes
        # the same graph slot, even when it takes a different tail.
        return output.clone()
