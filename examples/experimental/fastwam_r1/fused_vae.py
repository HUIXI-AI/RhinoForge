"""Native RPU first-frame Wan VAE encoder for FastWAM LIBERO."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F

from fastwam.models.wan22.wan_video_vae import (
    AttentionBlock, AvgDown3D, CausalConv3d, Resample38, ResidualBlock, RMS_norm, WanVideoVAE38, patchify,
)
from fused_action import ActionGraph
from graph_linear import LinearBank
from run_stage import check_fixture, error, receive_weights


class VaeGraph(ActionGraph):
    def __init__(self, model, owner=None, *, parallel_pointwise=False):
        self.owner = owner if owner is not None else LinearBank(acquire_board_lock=True, arena_count=9)
        from rpu_backend.graph import GraphCache, GraphSignature

        self.cache = GraphCache(max_entries=7, runtime_policy=self.owner.policy)
        stages = ("ingress", 0, 1, 2, 3, "middle", "head")
        self.signatures = {
            stage: GraphSignature(op_id=f"fastwam_vae_{stage}", shapes=(224, 448, 48, 14, 28), dtypes=(torch.float16,))
            for stage in stages
        }
        self.buffers, self.weights, self.gammas = {}, {}, {}
        self.parallel_pointwise = parallel_pointwise
        self.image = self.slot("image", (112, 224, 32))
        self.attention_mask = F.pad(torch.zeros(392, dtype=torch.float16),
                                    (0, 8), value=torch.finfo(torch.float16).min).to("rpu")
        self.stats_shift = F.pad(-model.mean.half(), (0, 64)).to("rpu").reshape(1, 112)
        self.stats_scale = F.pad(model.inv_std.half(), (0, 64)).to("rpu").reshape(1, 112)
        self.model = model.model
        self.names = {layer: name for name, layer in self.model.named_modules()}
        for layer, name in self.names.items():
            if isinstance(layer, CausalConv3d):
                if layer.stride[0] != 1:
                    continue
                w = layer.weight[:, :, layer._padding[4]]
                padding = (layer._padding[2], layer._padding[3], layer._padding[0], layer._padding[1])
                self.install(name, w, layer.bias, layer.stride[1], padding)
            elif isinstance(layer, torch.nn.Conv2d):
                self.install(name, layer.weight, layer.bias, layer.stride[0],
                             (0, 1, 0, 1) if layer.stride[0] == 2 else (0, 0, 0, 0))
            elif isinstance(layer, AvgDown3D):
                self.install_average(name, layer)
            elif isinstance(layer, RMS_norm):
                channels = layer.gamma.numel()
                correction = (channels / (channels + 16)) ** 0.5
                self.gammas[name] = F.pad((layer.gamma.reshape(-1).float() * correction).half(), (0, 16)).to("rpu")

    def install(self, name, weight, bias, stride, pad):
        n, c, h, w = weight.shape
        assert h == w and h in (1, 2, 3) and n % 16 == 0
        physical = (c + 15) // 16 * 16 + 16
        w_pack = F.pad(weight.permute(0, 2, 3, 1), (0, physical - c)).contiguous().to("rpu")
        bias = torch.zeros(n, dtype=torch.float16) if bias is None else bias
        self.weights[name] = (w_pack, F.pad(bias, (0, 16)).to("rpu"), stride, pad)

    def install_average(self, name, layer):
        fs, ft, per_group = layer.factor_s, layer.factor_t, layer.group_size
        weight = torch.zeros((layer.out_channels, layer.in_channels, fs, fs), dtype=torch.float16)
        for channel in range(layer.in_channels):
            for dy in range(fs):
                for dx in range(fs):
                    # First frame follows any left temporal zero padding.
                    packed = (channel * ft + ft - 1) * fs * fs + dy * fs + dx
                    weight[packed // per_group, channel, dy, dx] = 1.0 / per_group
        self.install(name, weight, None, fs, (0, 0, 0, 0))

    def conv(self, layer, x):
        name = self.names[layer]
        weight, bias, stride, pad = self.weights[name]
        n, kernel, _, _ = weight.shape
        oh = (x.size(0) + pad[0] + pad[1] - kernel) // stride + 1
        ow = (x.size(1) + pad[2] + pad[3] - kernel) // stride + 1
        out = self.slot((name, "conv"), (oh, ow, n + 16))
        torch.ops.fastwam_r1.vae_convolution_into(x, weight, bias, out, stride, *pad)
        return out

    def pointwise(self, name, x, op, b=None, c=0.0):
        out = self.slot((name, op), x.shape)
        cols = x.size(-1)
        source, destination = x.view(-1, cols), out.view(-1, cols)
        if b is not None:
            b = b.view(-1, cols)
        rows = min(2048, 512 * 1024 // cols)
        if self.parallel_pointwise:
            rows -= rows % 8
        for index in range(0, source.shape[0], rows):
            rhs = b if b is None or b.size(0) == 1 else b[index:index + rows]
            torch.ops.fastwam_r1.math_into(source[index:index + rows], rhs, None,
                                          destination[index:index + rows], op, c, self.parallel_pointwise)
        return out

    def residual(self, layer, x):
        h = x if isinstance(layer.shortcut, torch.nn.Identity) else self.conv(layer.shortcut, x)
        for op in layer.residual:
            name = self.names[op]
            if isinstance(op, RMS_norm):
                x = self.pointwise(name, x, "rms", self.gammas[name], 1e-10)
            elif isinstance(op, torch.nn.SiLU):
                x = self.pointwise(name, x, "silu")
            elif isinstance(op, CausalConv3d):
                x = self.conv(op, x)
            elif not isinstance(op, torch.nn.Dropout):
                raise ValueError(f"Unknown VAE residual operation {name}")
        return self.pointwise(self.names[layer], x, "add", h)

    def ingress(self):
        self.conv(self.model.encoder.conv1, self.image)

    def down(self, index):
        block = self.model.encoder.downsamples[index]
        x = self.buffers[("encoder.conv1", "conv")] if index == 0 else self.buffers[(f"encoder.downsamples.{index-1}", "add")]
        shortcut = self.conv(block.avg_shortcut, x)
        for op in block.downsamples:
            if isinstance(op, ResidualBlock):
                x = self.residual(op, x)
            elif isinstance(op, Resample38):
                # The first frame skips the temporal stride convolution.
                x = self.conv(op.resample[-1], x)
            else:
                raise ValueError(f"Unknown VAE downsample operation {op}")
        self.pointwise(self.names[block], x, "add", shortcut)

    def middle(self):
        x = self.buffers[("encoder.downsamples.3", "add")]
        for layer in self.model.encoder.middle:
            name = self.names[layer]
            if isinstance(layer, ResidualBlock):
                x = self.residual(layer, x)
            elif isinstance(layer, AttentionBlock):
                y = self.pointwise(f"{name}.norm", x, "rms", self.gammas[f"{name}.norm"], 1e-10)
                qkv = self.conv(layer.to_qkv, y)
                attn = self.slot((name, "attn"), x.shape)
                torch.ops.fastwam_r1.vae_attention_into(qkv, self.attention_mask, attn)
                x = self.pointwise(name, x, "add", self.conv(layer.proj, attn))

    def head(self):
        x = self.buffers[("encoder.middle.2", "add")]
        x = self.pointwise("encoder.head.0", x, "rms", self.gammas["encoder.head.0"], 1e-10)
        x = self.conv(self.model.encoder.head[2], self.pointwise("encoder.head.1", x, "silu"))
        x = self.conv(self.model.conv1, x)
        x = self.pointwise("vae_mean", x, "add", self.stats_shift)
        self.pointwise("vae_latents", x, "mul", self.stats_scale)

    def run(self, image):
        self.encode(image)
        result = self.latent_buffer().cpu()[..., :48].permute(2, 0, 1).contiguous()
        return result.unsqueeze(0).unsqueeze(2)

    def latent_buffer(self):
        return self.slot(("vae_latents", "mul"), (14, 28, 112))

    def encode(self, image):
        packed = patchify(image, 2)[0].permute(1, 2, 0).contiguous()
        self.image.copy_(F.pad(packed, (0, 20)))
        self.run_graph("ingress", self.ingress)
        for i in range(4):
            self.run_graph(i, self.down, i)
        self.run_graph("middle", self.middle)
        self.run_graph("head", self.head)

    def report(self):
        entries = self.cache.snapshot()
        assert len(entries) == self.cache.size() == 7 and self.cache.cache_invariant_ok()
        assert all(e.kernel_count > 0 and e.recapture_count == 0 and not e.non_replayable_reason for e in entries)
        s = dict(builds=7, replays=sum(e.replay_count for e in entries), recaptures=0)
        self.cache.clear()
        return s


def bench(paths, parallel_pointwise):
    for path in paths:
        check_fixture(path)
    fixtures = [torch.load(path, weights_only=True) for path in paths]
    with torch.device("meta"):
        model = WanVideoVAE38()
    scales = torch.load("vae-scale.pt", weights_only=True)
    model.mean, model.inv_std = scales["mean"], scales["inv_std"]
    model.model.decoder = torch.nn.Identity()
    model.model.conv2 = torch.nn.Identity()
    receive_weights(model, sys.stdin.buffer, prefix="model.")
    vae = VaeGraph(model, parallel_pointwise=parallel_pointwise)
    runs, outputs = [], {}
    for i in range(7):
        index = i % len(paths)
        fixture = fixtures[index]
        started = time.perf_counter()
        output = vae.run(fixture["image"])
        elapsed = time.perf_counter() - started
        metrics = error(output, fixture["image_latents"])
        assert index not in outputs or torch.equal(output, outputs[index])
        if index not in outputs:
            suffix = ".vae-parallel.pt" if parallel_pointwise else ".vae-fused.pt"
            torch.save(output, paths[index].with_suffix(suffix))
        outputs[index] = output.clone()
        record = dict(fixture=paths[index].name, warmup=i < 2, seconds=elapsed, metrics=metrics)
        print(json.dumps(record), flush=True)
        if metrics["max_abs"] > 0.02 or metrics["mean_abs"] > 0.002:
            raise RuntimeError("Native VAE differs from the FP16 reference")
        runs.append(record)
    assert not torch.equal(outputs[0], outputs[1])
    return dict(parallel_pointwise=parallel_pointwise, runs=runs, graph=vae.report(),
                median_seconds=statistics.median(x["seconds"] for x in runs if not x["warmup"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fused-vae",))
    parser.add_argument("paths", type=Path, nargs=2)
    parser.add_argument("--parallel-pointwise", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = bench(args.paths, args.parallel_pointwise)
    print("FASTWAM_R1_VAE=" + json.dumps(result), flush=True)
