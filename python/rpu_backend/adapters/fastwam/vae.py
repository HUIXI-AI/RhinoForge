"""Wan2.2 first-frame encoder with channel-last halo buffers."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors import safe_open

from rpu_backend.api.fastwam_config import align
from .graph import device_empty


# WanVideoVAE38 stores these latent statistics as non-persistent buffers.
MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799,  0.0174,  0.1838,  0.1557,
    -0.1382,  0.0542,  0.2813,  0.0891,  0.1570, -0.0098,  0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698,  0.5109,  0.2665, -0.2108, -0.2158,  0.2502,
    -0.2055, -0.0322,  0.1109,  0.1567, -0.0729,  0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649,  0.0117,  0.0723, -0.2839, -0.2083, -0.0520,  0.3748,
    0.0152,  0.1957,  0.1433, -0.2944,  0.3573, -0.0548, -0.1681, -0.0667
)
STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744
)

# (input channels, output channels, spatial stride, temporal stride)
STAGES = ((160, 160, 2, 1), (160, 320, 2, 2), (320, 640, 2, 2), (640, 640, 1, 1))


def encoder_shapes():
    def residual(name, cin, cout):
        yield name + ".residual.0.gamma", (cin, 1, 1, 1)
        yield name + ".residual.2", (cout, cin, 3, 3, 3)
        yield name + ".residual.3.gamma", (cout, 1, 1, 1)
        yield name + ".residual.6", (cout, cout, 3, 3, 3)
        if cin != cout:
            yield name + ".shortcut", (cout, cin, 1, 1, 1)

    yield "encoder.conv1", (160, 12, 3, 3, 3)
    for i, (cin, cout, stride, _) in enumerate(STAGES):
        name = f"encoder.downsamples.{i}.downsamples"
        yield from residual(name + ".0", cin, cout)
        yield from residual(name + ".1", cout, cout)
        if stride > 1:
            yield name + ".2.resample.1", (cout, cout, 3, 3)
    yield from residual("encoder.middle.0", 640, 640)
    yield "encoder.middle.1.norm.gamma", (640, 1, 1)
    yield "encoder.middle.1.to_qkv", (1920, 640, 1, 1)
    yield "encoder.middle.1.proj", (640, 640, 1, 1)
    yield from residual("encoder.middle.2", 640, 640)
    yield "encoder.head.0.gamma", (640, 1, 1, 1)
    yield "encoder.head.2", (96, 640, 3, 3, 3)
    yield "conv1", (96, 96, 1, 1, 1)


def validate_vae(path):
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())

        def check(name, shape):
            if name not in keys or tuple(f.get_slice(name).get_shape()) != shape:
                raise ValueError(f"Expected Wan2.2 VAE tensor {name} {shape}")
            if f.get_slice(name).get_dtype() not in ("BF16", "F16", "F32"):
                raise ValueError(f"Unexpected Wan2.2 VAE tensor dtype for {name}")

        for name, shape in encoder_shapes():
            if name.endswith(".gamma"):
                check(name, shape)
            else:
                check(name + ".weight", shape)
                check(name + ".bias", (shape[0],))


class FirstFrameEncoder:
    def __init__(self, config, path, graphs):
        self.graphs = graphs
        self.buffers = {}
        self.padded = {}
        self.weights = {}
        self.gammas = {}
        h, w = config.padded_size
        self.image = self.slot("image", (h // 2, w // 2, align(12) + 16))
        self.patches = device_empty(align(config.video_tokens), len(MEAN) * 4)
        pixels = (h // 16) * (w // 16)
        self.mask = F.pad(torch.zeros(pixels, dtype=torch.float16), (0, align(pixels) - pixels),
                          value=torch.finfo(torch.float16).min).to("rpu")
        self.shift = F.pad(-torch.tensor(MEAN).half(), (0, 64)).to("rpu")
        self.scale = F.pad(torch.tensor(STD).reciprocal().half(), (0, 64)).to("rpu")
        with safe_open(path, framework="pt") as f:
            for name, _ in encoder_shapes():
                if name.endswith(".gamma"):
                    gamma = f.get_tensor(name).half().flatten()
                    correction = (gamma.numel() / (gamma.numel() + 16)) ** 0.5
                    self.gammas[name] = F.pad((gamma.float() * correction).half(), (0, 16)).to("rpu")
                    continue
                weight = f.get_tensor(name + ".weight")
                # A causal convolution sees only the current temporal
                # plane on frame zero. Temporal resampling is skipped.
                if weight.ndim == 5:
                    weight = weight[:, :, -1]
                stride = 2 if ".resample." in name else 1
                pad = (0, 1, 0, 1) if stride == 2 else (weight.size(2) // 2,) * 4
                self.install(name, weight.half(), f.get_tensor(name + ".bias").half(), stride, pad)
        for i, (cin, cout, fs, ft) in enumerate(STAGES):
            # Fold AvgDown3D into a sparse spatial filter. Only the last
            # temporal plane of each group is live on the first frame.
            group = cin * ft * fs * fs // cout
            weight = torch.zeros((cout, cin, fs, fs), dtype=torch.float16)
            ch, dy, dx = torch.meshgrid(torch.arange(cin), torch.arange(fs), torch.arange(fs), indexing="ij")
            index = ((ch * ft + ft - 1) * fs * fs + dy * fs + dx) // group
            weight[index, ch, dy, dx] = 1.0 / group
            self.install(f"encoder.downsamples.{i}.avg_shortcut", weight, torch.zeros(cout, dtype=torch.float16),
                         fs, (0,) * 4)

    def slot(self, key, shape):
        if key not in self.buffers:
            full = device_empty(shape[0] + 2, *shape[1:])
            inner = full[1:-1]
            self.buffers[key] = inner
            self.padded[id(inner)] = full
        return self.buffers[key]

    def install(self, name, weight, bias, stride, pad):
        cin = weight.size(1)
        packed = F.pad(weight.permute(0, 2, 3, 1), (0, align(cin) + 16 - cin)).contiguous()
        self.weights[name] = (packed.to("rpu"), F.pad(bias, (0, 16)).to("rpu"), stride, pad)

    def conv(self, name, x, *, norm=None, skip=None):
        weight, bias, stride, pad = self.weights[name]
        n, kernel, _, _ = weight.shape
        h = (x.size(0) + pad[0] + pad[1] - kernel) // stride + 1
        w = (x.size(1) + pad[2] + pad[3] - kernel) // stride + 1
        out = self.slot(name, (h, w, n + 16))
        gamma = self.gammas[norm + ".gamma"] if norm is not None else None
        torch.ops.rpu.fastwam_vae_conv(self.padded[id(x)], weight, bias, out, stride, *pad, gamma, skip)
        return out

    def pointwise(self, name, x, op, rhs, scalar=0.0):
        out = self.slot(name, x.shape)
        cols = x.size(-1)
        source, dest, other = x.view(-1, cols), out.view(-1, cols), rhs.view(-1, cols)
        per_core = min(2048, 512 * 1024 // cols)
        first = 0
        while first < source.size(0):
            rows = min(8 * per_core, source.size(0) - first)
            if rows >= 8:
                rows -= rows % 8
            end = first + rows
            operand = other if other.size(0) == 1 else other[first:end]
            torch.ops.rpu.fastwam_math(source[first:end], operand, dest[first:end], op, scalar, True)
            first = end
        return out

    def norm(self, name, x, op="rms_silu"):
        return self.pointwise(name, x, op, self.gammas[name + ".gamma"], 1e-10)

    def residual(self, name, x):
        shortcut = name + ".shortcut"
        skip = self.conv(shortcut, x) if shortcut in self.weights else x
        sub = name + ".residual."
        x = self.conv(sub + "2", x, norm=sub + "0")
        self.buffers[name] = self.conv(sub + "6", x, norm=sub + "3", skip=skip)
        return self.buffers[name]

    def down(self, i):
        name = f"encoder.downsamples.{i}"
        x = self.buffers["encoder.conv1" if i == 0 else f"encoder.downsamples.{i - 1}"]
        skip = self.conv(name + ".avg_shortcut", x)
        sub = name + ".downsamples."
        x = self.residual(sub + "1", self.residual(sub + "0", x))
        if STAGES[i][2] != 1:
            self.buffers[name] = self.conv(sub + "2.resample.1", x, skip=skip)
        else:
            self.pointwise(name, x, "add", skip)

    def middle(self):
        x = self.residual("encoder.middle.0", self.buffers["encoder.downsamples.3"])
        name = "encoder.middle.1"
        qkv = self.conv(name + ".to_qkv", self.norm(name + ".norm", x, "rms"))
        attn = self.slot(name + ".attn", x.shape)
        torch.ops.rpu.fastwam_vae_attention(qkv, self.mask, attn)
        x = self.conv(name + ".proj", attn, skip=x)
        self.residual("encoder.middle.2", x)

    def head(self):
        x = self.conv("encoder.head.2", self.buffers["encoder.middle.2"], norm="encoder.head.0")
        x = self.conv("conv1", x)
        torch.ops.rpu.fastwam_latent_patches(x, self.shift, self.scale, self.slot("latents", x.shape), self.patches)

    def _encode_frame(self):
        self.conv("encoder.conv1", self.image)
        for i in range(len(STAGES)):
            self.down(i)
        self.middle()
        self.head()

    def encode(self, packed):
        self.image.copy_(packed)
        if self.graphs.wide:
            self.graphs.run("vae", self._encode_frame)
            return self.patches
        self.graphs.run("vae_ingress", self.conv, "encoder.conv1", self.image)
        for i in range(len(STAGES)):
            self.graphs.run(f"vae_down_{i}", self.down, i)
        self.graphs.run("vae_middle", self.middle)
        self.graphs.run("vae_head", self.head)
        return self.patches
