"""Named FastWAM checkpoint tensors and one-time R1 weight transforms."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from rpu_backend.api.fastwam_config import FastWAMConfig, align

LAYERS = 30
HEADS = 24
HEAD_DIM = 128
ATTENTION = HEADS * HEAD_DIM
TEXT_DIM = 4096
FREQ_DIM = 256


def expert_shapes(config: FastWAMConfig, video: bool):
    hidden, ffn = (3072, 14336) if video else (1024, 4096)

    def linear(name, n, k):
        yield name + ".weight", (n, k)
        yield name + ".bias", (n,)

    if video:
        yield "patch_embedding.weight", (hidden, 48, 1, 2, 2)
        yield "patch_embedding.bias", (hidden,)
        yield "head.modulation", (1, 2, hidden)
        yield from linear("head.head", 4 * 48, hidden)
    else:
        yield from linear("action_encoder", hidden, config.action_dim)
        yield from linear("head", config.action_dim, hidden)
    yield from linear("text_embedding.0", hidden, TEXT_DIM)
    yield from linear("text_embedding.2", hidden, hidden)
    yield from linear("time_embedding.0", hidden, FREQ_DIM)
    yield from linear("time_embedding.2", hidden, hidden)
    yield from linear("time_projection.1", 6 * hidden, hidden)
    for i in range(LAYERS):
        block = f"blocks.{i}."
        yield block + "modulation", (1, 6, hidden)
        for name in ("self_attn", "cross_attn"):
            attn = block + name + "."
            for tag in "qkv":
                yield from linear(attn + tag, ATTENTION, hidden)
            for tag in "qk":
                yield attn + "norm_" + tag + ".weight", (ATTENTION,)
            yield from linear(attn + "o", hidden, ATTENTION)
        yield block + "norm3.weight", (hidden,)
        yield block + "norm3.bias", (hidden,)
        yield from linear(block + "ffn.0", ffn, hidden)
        yield from linear(block + "ffn.2", hidden, ffn)


def validate_tensors(name, tensors, expected):
    if not isinstance(tensors, dict):
        raise ValueError(f"Missing FastWAM {name} tensors")
    for key, shape in expected.items():
        value = tensors.get(key)
        if (not isinstance(value, torch.Tensor) or value.shape != shape or
                value.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
            raise ValueError(f"Expected FastWAM {name}.{key} {shape}, got {getattr(value, 'shape', None)}")
    extra = tensors.keys() - expected.keys()
    if extra:
        raise ValueError(f"Unexpected FastWAM {name} tensors: {sorted(extra)[:3]}")


def load_checkpoint(path: str | Path, config: FastWAMConfig):
    # mmap resolves the PyTorch archive's own storage records. Check the
    # complete schema before paging in weights, quantizing or touching RPU.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a FastWAM checkpoint dictionary")
    validate_tensors("proprio_encoder", state.get("proprio_encoder"),
                     {"weight": (TEXT_DIM, config.state_dim), "bias": (TEXT_DIM,)})
    expected = {
        f"mixtures.{kind}.{key}": shape
        for kind in ("video", "action")
        for key, shape in expert_shapes(config, kind == "video")
    }
    validate_tensors("mot", state.get("mot"), expected)
    return state


def time_features(config: FastWAMConfig, video: bool):
    steps = 1 if video else config.steps
    u = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    sigma = config.shift * u / (1.0 + (config.shift - 1.0) * u)
    positions = (sigma[:-1] * 1000.0).half()
    if video:
        positions.zero_()
    freq = torch.pow(10000, -torch.arange(FREQ_DIM // 2, dtype=torch.float64).div(FREQ_DIM // 2))
    phase = torch.outer(positions.double(), freq)
    features = torch.cat((phase.cos(), phase.sin()), dim=1).half()
    return F.pad(features, (0, 0, 0, align(steps) - steps)), (sigma[1:] - sigma[:-1]).half().tolist()


def rotary(config: FastWAMConfig, video: bool):
    def angles(dim, length):
        rates = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).double() / dim))
        phase = torch.outer(torch.arange(length), rates)
        return torch.polar(torch.ones_like(phase), phase)

    if video:
        h, w = config.patch_grid
        spatial = HEAD_DIM // 3
        freqs = torch.cat((
            angles(HEAD_DIM - 2 * spatial, 1).reshape(1, 1, -1).expand(h, w, -1),
            angles(spatial, h).reshape(h, 1, -1).expand(h, w, -1),
            angles(spatial, w).reshape(1, w, -1).expand(h, w, -1),
        ), dim=-1).reshape(h * w, -1)
    else:
        freqs = angles(HEAD_DIM, config.horizon)
    return freqs.real.half().repeat(2, 1), freqs.imag.half().repeat(2, 1)


def linear_fp16(weight, bias, input_pitch=None):
    from rpu_backend.runtime.weights import swizzle_linear

    n, k = weight.shape
    width = input_pitch or align(k)
    weight = F.pad(weight.half(), (0, width - k, 0, align(n, 128) - n))
    bias = F.pad(bias.half(), (0, align(n, 128) - n))
    return swizzle_linear(weight, 1).to("rpu"), bias.to("rpu")


def quantized(weight, bias):
    from rpu_backend.quant._common import quantize_linear_per_channel
    from rpu_backend.runtime.weights import swizzle_linear

    weight, scale = quantize_linear_per_channel(weight.half())
    return swizzle_linear(weight, 1), scale, bias.half()


def self_qkv(tensors):
    # A swizzled matrix has core as its inner shard index. Concatenating
    # swizzled planes is equivalent to a single per-core Q,K,V or K,V swizzle.
    weights, scales, biases = zip(*tensors)

    def by_core(vectors):
        return torch.cat([v.view(8, -1) for v in vectors], dim=1).flatten()

    return torch.cat(weights), by_core(scales), by_core(biases)


def group_vectors(biases, gammas, norms):
    # Projection bias follows the local output shard on each core. RMS
    # and LayerNorm vectors use the same broadcast order on every core.
    local = torch.cat([b.view(8, -1) for b in biases], dim=1)
    broadcast = torch.cat([*gammas, *norms])
    return local, broadcast


@dataclass
class ExpertGroup:
    first: int
    end: int
    handle: int

    def close(self):
        if self.handle:
            torch.ops.rpu.fastwam_destroy(self.handle)
            self.handle = 0


class ExpertWeights:
    def __init__(self, mot, config, video, groups):
        self.groups = []
        self.video = video
        prefix = "mixtures.video." if video else "mixtures.action."
        tensors = {k[len(prefix):]: v for k, v in mot.items() if k.startswith(prefix)}
        self.width = tensors["text_embedding.0.bias"].numel()
        self.linears = {}
        names = ["time_embedding.0", "time_embedding.2", "time_projection.1", "text_embedding.0", "text_embedding.2"]
        names.extend(["patch_embedding"] if video else ["action_encoder", "head"])
        for name in names:
            weight = tensors[name + ".weight"]
            if name == "patch_embedding":
                weight = weight.permute(0, 3, 4, 1, 2).flatten(1)
            self.linears[name] = linear_fp16(weight, tensors[name + ".bias"],
                                             config.action_pitch if name == "action_encoder" else None)
        self.base_modulation = [
            tensors[f"blocks.{i}.modulation"].half().view(6, self.width).to("rpu") for i in range(LAYERS)
        ]
        # Adjacent complex pairs in Wan -> split-half RPU RoPE basis.
        order = torch.arange(ATTENTION).view(HEADS, HEAD_DIM // 2, 2).transpose(1, 2).flatten()
        tables = [table.to("rpu") for table in rotary(config, video)]
        affine = [torch.ones(self.width, dtype=torch.float16), torch.zeros(self.width, dtype=torch.float16)]
        try:
            for first, end in groups:
                params, gammas, norms = [], [], list(affine)
                kv_params, key_norms = [], []
                for i in range(first, end):
                    self._block(tensors, i, order, params, gammas, norms, kv_params, key_norms)
                # Keep the condition-only vectors in a separate suffix so
                # the denoising loop never transfers them into SPM.
                weights, scales, biases = zip(*params, *kv_params)
                local, broadcast = group_vectors(biases, gammas, [*norms, *key_norms])
                handle = torch.ops.rpu.fastwam_create(
                    video, video and end == LAYERS, end - first, config.video_tokens, config.horizon,
                    config.context_length, list(weights), list(scales), local.to("rpu"), broadcast.to("rpu"), *tables,
                )
                self.groups.append(ExpertGroup(first, end, handle))
        except BaseException:
            self.close()
            raise

    def _block(self, tensors, i, order, params, gammas, norms, kv_params, key_norms):
        prefix = f"blocks.{i}."

        def get(name):
            return tensors[prefix + name]

        def pack(name):
            weight, bias = get(name + ".weight"), get(name + ".bias")
            if name in ("self_attn.q", "self_attn.k"):
                weight, bias = weight[order], bias[order]
            return quantized(weight, bias)

        def install(values, target=params):
            weight, scale, bias = values
            target.append((weight.to("rpu"), scale.to("rpu"), bias))

        if self.video and i == LAYERS - 1:
            for tag in "kv":
                install(pack("self_attn." + tag))
            gammas.append(get("self_attn.norm_k.weight")[order].half())
            return

        install(self_qkv([pack("self_attn." + tag) for tag in "qkv"]))
        for name in ("self_attn.o", "cross_attn.q", "cross_attn.o", "ffn.0", "ffn.2"):
            install(pack(name))
        install(self_qkv([pack("cross_attn." + tag) for tag in "kv"]), kv_params)
        for tag in "qk":
            gammas.append(get(f"self_attn.norm_{tag}.weight")[order].half())
        gammas.append(get("cross_attn.norm_q.weight").half())
        key_norms.append(get("cross_attn.norm_k.weight").half())
        norms.extend(get("norm3." + name).half() for name in ("weight", "bias"))

    def close(self):
        for group in self.groups:
            group.close()
        self.groups.clear()
