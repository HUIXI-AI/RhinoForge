"""Test the resident FP16 video expert with a single native RPU Graph."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F

from fastwam.models.wan22.wan_video_dit import WanVideoDiT, precompute_freqs_cis_3d, sinusoidal_embedding_1d
from fused_action import ActionGraph
from graph_linear import LinearBank, LinearWeights
from run_stage import check_fixture, error, receive_expert_range


class VideoGraph(ActionGraph):
    def __init__(self, model, owner=None, context=None, latent_input=None, visual=None, *, w8a16=False,
                 fused_ffn=False, fused_blocks=False):
        self.owner = owner if owner is not None else LinearBank(acquire_board_lock=True, arena_count=3)
        from rpu_backend.graph import GraphCache, GraphSignature

        self.cache = GraphCache(max_entries=2, runtime_policy=self.owner.policy)
        self.signatures = {
            name: GraphSignature(op_id=f"fastwam_video_{name}", shapes=(98, 112, 129, 24, 128),
                                 dtypes=(torch.float16,))
            for name in ("time", "video")
        }
        self.buffers, self.affines, self.projections = {}, {}, {}
        self.fused_ffn = fused_ffn
        self.fused_blocks = fused_blocks
        self.steps = 1
        self.context = context if context is not None else self.slot("context", (144, 4096))
        self.latent_input = latent_input
        self.patches = self.slot("latent_patches", (112, 192))
        self.kv_packed = [self.device_empty((1, 9, 3, 8, 8, 16, 16)) for _ in range(2)]
        self.keys = [self.slot((i, "key"), (98, 3072)) for i in range(30)] if visual is None else [k for k, _ in visual]
        if visual is not None:
            for i, (_, value) in enumerate(visual):
                self.buffers[(f"blocks.{i}.self_attn.v", "linear")] = value
        self.order = torch.arange(3072).reshape(24, 64, 2).transpose(1, 2).reshape(-1)
        self.inverse_order = self.order.argsort()
        modules = dict(model.named_modules())
        affine = {}
        bias = {}

        def install(key, tensor):
            name, leaf = key.rsplit(".", 1)
            layer = modules[name]
            if isinstance(layer, torch.nn.Linear) or name == "patch_embedding":
                if name.endswith(("self_attn.q", "self_attn.k")):
                    tensor = tensor[self.order]
                if leaf == "weight":
                    if name == "patch_embedding" and self.latent_input is not None:
                        tensor = tensor.permute(0, 3, 4, 1, 2)
                    packed = LinearWeights(tensor.flatten(1), None, w8a16=w8a16 and name.startswith("blocks."))
                    packed.weight = packed.weight.to("rpu")
                    self.projections[name] = packed
                else:
                    bias[name] = tensor
            elif name.endswith(("norm_q", "norm_k")) or isinstance(layer, torch.nn.LayerNorm):
                if name.endswith(("self_attn.norm_q", "self_attn.norm_k")):
                    tensor = tensor[self.order]
                affine.setdefault(name, {})[leaf] = tensor.to("rpu")
            elif leaf == "modulation" and name.startswith("blocks."):
                self.base_mod[int(name.split(".")[1])] = tensor.reshape(6, 3072).to("rpu")
            elif not name.startswith("head"):
                raise ValueError(f"Unused video weight {key}")

        self.base_mod = {}
        receive_expert_range(model, sys.stdin.buffer, "video", consume=install)
        for name, packed in self.projections.items():
            packed.bias = F.pad(bias[name], (0, packed.n_pad - packed.n)).to("rpu")
        self.affines = {name: (pair["weight"], pair.get("bias")) for name, pair in affine.items()}
        self.one = torch.ones((1, 3072), dtype=torch.float16).to("rpu")
        self.zero = torch.zeros((1, 3072), dtype=torch.float16).to("rpu")
        # For the first frame the separated timestep is zero at every patch.
        self.time_input = F.pad(sinusoidal_embedding_1d(model.freq_dim, torch.zeros(1).half()),
                                (0, 0, 0, 15)).to("rpu")
        rope = model.get_freqs(1, 7, 14).reshape(98, 64)
        self.cos = rope.real.half().contiguous().to("rpu")
        self.sin = rope.imag.half().contiguous().to("rpu")
        self.prepare_time_graph()

    def prepare_time_graph(self):
        self.run_graph("time", self.build_static_modulation if self.fused_blocks else self.build_time)

    def math(self, x, name, op, b=None, beta=None, constant=0.0, dst=None):
        if x.numel() <= 512 * 1024:
            return super().math(x, name, op, b, beta, constant, dst)
        assert op == "gelu" and b is None and beta is None and dst is None
        y = self.slot((name, op), x.shape)
        for src_chunk, dst_chunk in zip(x.split(32), y.split(32), strict=True):
            torch.ops.fastwam_r1.math_into(src_chunk, None, None, dst_chunk, op, constant)
        return y

    def attend(self, q, k, v, name, index=None):
        out = self.slot((name, "attention"), q.shape)
        torch.ops.fastwam_r1.dense_attention_into(
            q, k, v, None, None, None if index is None else self.cos, None if index is None else self.sin,
            out, *self.kv_packed, None if index is None else self.keys[index],
        )
        return out

    def build_video(self):
        if self.latent_input is not None:
            torch.ops.fastwam_r1.latent_patch_layout_into(self.latent_input, self.patches)
        x = self.linear(self.patches, "patch_embedding")
        ctx = self.linear(self.context, "text_embedding.0")
        ctx = self.math(ctx, "text_embedding.1", "gelu")
        ctx = self.linear(ctx, "text_embedding.2")
        t_mod = self.buffers[("time_projection.1", "linear")][0].view(6, 3072)
        for layer in range(30):
            name = f"blocks.{layer}"
            if self.fused_blocks:
                shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = self.step_modulation[0][layer]
            else:
                shifts = self.math(t_mod, name, "add", self.base_mod[layer]).view(6, 1, 3072)
                shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = shifts.unbind(0)
            inputs = self.norm_modulate(x, f"{name}.norm1", shift, scale, f"{name}.self_attn",
                                        scale_prepared=self.fused_blocks)
            attn = f"{name}.self_attn"
            q, k, v = self.attention_projections(inputs, attn, "qkv")
            y = self.attend(q, k, v, attn, layer)
            x = self.gated_add(x, gate, self.linear(y, f"{attn}.o"), f"{name}.self_residual")

            attn = f"{name}.cross_attn"
            q, = self.attention_projections(self.norm(x, f"{name}.norm3"), attn, "q")
            k, v = self.attention_projections(ctx, attn, "kv")
            y = self.attend(q, k, v, attn)
            x = self.math(x, f"{name}.cross_residual", "add", self.linear(y, f"{attn}.o"))
            y = self.norm_modulate(x, f"{name}.norm2", shift_ffn, scale_ffn, f"{name}.ffn_input",
                                   scale_prepared=self.fused_blocks)
            x = self.gated_add(x, gate_ffn, self.feed_forward(y, f"{name}.ffn"), f"{name}.ffn_residual")

    def run(self, latents, condition, mask):
        assert mask.all()
        # Unfold only rearranges existing values into the patcher's DDR order.
        patches = F.unfold(latents.squeeze(2), kernel_size=2, stride=2)[0].transpose(0, 1)
        self.patches.copy_(F.pad(patches, (0, 0, 0, 14)))
        self.context.copy_(F.pad(condition[0], (0, 0, 0, 15)))
        self.run_graph("video", self.build_video)
        keys = [key.cpu()[:, self.inverse_order].unsqueeze(0) for key in self.keys]
        values = [self.buffers[(f"blocks.{i}.self_attn.v", "linear")].cpu()[:98].unsqueeze(0).clone()
                  for i in range(30)]
        return keys, values

    def report(self):
        snapshot = self.cache.snapshot()
        assert self.cache.cache_invariant_ok() and len(snapshot) == 2
        assert all(e.kernel_count and e.recapture_count == 0 and not e.non_replayable_reason for e in snapshot)
        result = dict(builds=2, replays=sum(e.replay_count for e in snapshot),
                      kernels=sum(e.kernel_count for e in snapshot), recaptures=0)
        self.cache.clear()
        return result


def bench(paths):
    for path in paths:
        check_fixture(path)
    with torch.device("meta"):
        model = WanVideoDiT(hidden_dim=3072, in_dim=48, ffn_dim=14336, out_dim=48, text_dim=4096,
                            freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=24,
                            attn_head_dim=128, num_layers=30, has_image_input=False,
                            seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    model.freqs = precompute_freqs_cis_3d(model.attn_head_dim)
    video = VideoGraph(model)
    runs, inputs, outputs = [], [], {}
    for path in paths:
        latents = torch.load(path.with_suffix(".vae-rpu.pt"), weights_only=True)
        condition, mask = torch.load(path.with_suffix(".proprio-rpu.pt"), weights_only=True)
        expected = torch.load(path.with_suffix(".video-rpu.pt"), weights_only=True)
        inputs.append((latents, condition, mask, expected))
    for i in range(7):
        index = i % len(paths)
        latents, condition, mask, expected = inputs[index]
        started = time.perf_counter()
        kv = video.run(latents, condition, mask)
        elapsed = time.perf_counter() - started
        joined = torch.stack([torch.stack(x) for x in kv])
        comparisons = [error(torch.stack(got), torch.stack(want)) for got, want in zip(kv, expected, strict=True)]
        assert index not in outputs or torch.equal(joined, outputs[index])
        if index not in outputs:
            torch.save(kv, paths[index].with_suffix(".video-fused.pt"))
        outputs[index] = joined
        record = dict(fixture=paths[index].name, warmup=i < 2, seconds=elapsed,
                      keys=comparisons[0], values=comparisons[1])
        print(json.dumps(record), flush=True)
        if any(result["mean_abs"] > 0.015 for result in comparisons):
            raise RuntimeError("Native video cache comparison diverged")
        runs.append(record)
    assert not torch.equal(outputs[0], outputs[1])
    return dict(runs=runs, graph=video.report(),
                median_seconds=statistics.median(x["seconds"] for x in runs if not x["warmup"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fused-video",))
    parser.add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = bench(args.paths)
    print("FASTWAM_R1_VIDEO=" + json.dumps(result), flush=True)
