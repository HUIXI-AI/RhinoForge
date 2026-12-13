"""Verify and time the fused FastWAM block operators without model weights."""

import argparse
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

from graph_linear import LinearBank, LinearWeights
from roofline_probe import run_graph


def random_tensor(shape, rng):
    return (torch.rand(shape, generator=rng, dtype=torch.float16) - 0.5).to("rpu")


def pointwise(owner, rng, m, c):
    ops = torch.ops.fastwam_r1
    x, residual = (random_tensor((m, c), rng) for _ in range(2))
    gamma, beta, scale, shift, gate = (random_tensor((1, c), rng) for _ in range(5))
    norm, temp, gated, middle, previous, optimized = (torch.empty_like(x) for _ in range(6))
    optimized_norm = torch.empty_like(x)

    def standard():
        for _ in range(30):
            ops.math_into(x, gamma, beta, norm, "ln", 1e-6)
            ops.math_into(norm, scale, None, temp, "mul")
            ops.math_into(temp, shift, None, middle, "add")
            ops.math_into(residual, gate, None, gated, "mul")
            ops.math_into(middle, gated, None, previous, "add")

    def fused():
        for _ in range(30):
            ops.norm_modulate_into(x, gamma, beta, scale, shift, optimized_norm)
            ops.gated_residual_into(optimized_norm, gate, residual, optimized)

    base = run_graph(owner, f"fastwam_standard_pointwise_{m}_{c}", standard)
    fast = run_graph(owner, f"fastwam_fused_pointwise_{m}_{c}", fused)
    assert torch.equal(middle.cpu(), optimized_norm.cpu()) and torch.equal(previous.cpu(), optimized.cpu())
    return dict(stage="pointwise", m=m, k=c, repetitions=30, baseline=base, fused=fast, bit_identical=True)


def projection(owner, rng, m, k, count):
    ops = torch.ops.fastwam_r1
    n = 3072
    x = random_tensor((m, k), rng)
    groups = []
    for _ in range(8):
        weights = []
        for _ in range(count):
            weight = (torch.rand((n, k), generator=rng, dtype=torch.float16) - 0.5) / 16
            bias = (torch.rand((n,), generator=rng, dtype=torch.float16) - 0.5) / 16
            packed = LinearWeights(weight, bias, w8a16=True)
            packed.weight, packed.bias = packed.weight.to("rpu"), packed.bias.to("rpu")
            weights.append(packed)
        gammas = [random_tensor((n,), rng) for _ in range(count - 1)]
        groups.append((weights, gammas))
    raw = torch.empty((m, n), device="rpu", dtype=torch.float16)
    baseline = [torch.empty_like(raw) for _ in range(count)]
    optimized = [torch.empty_like(raw) for _ in range(count)]

    def standard():
        for weights, gammas in groups:
            for j, p in enumerate(weights):
                if j < len(gammas):
                    ops.linear_w8_into(x, p.weight, p.scale, p.bias, raw)
                    ops.math_into(raw, gammas[j], None, baseline[j], "rms", 1e-6)
                else:
                    ops.linear_w8_into(x, p.weight, p.scale, p.bias, baseline[j])

    def fused():
        for weights, gammas in groups:
            ops.project_qkv_w8_into(x, [p.weight for p in weights], [p.scale for p in weights],
                                    [p.bias for p in weights], gammas, optimized)

    tag = f"{m}_{k}_{count}"
    base = run_graph(owner, f"fastwam_standard_projection_{tag}", standard)
    fast = run_graph(owner, f"fastwam_fused_projection_{tag}", fused)
    assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(baseline, optimized, strict=True))
    return dict(stage="attention_projection", m=m, k=k, projections=count, repetitions=len(groups),
                baseline=base, fused=fast, bit_identical=True)


def synthetic_experts(paths):
    from torch.nn import functional as F

    from fastwam.models.wan22.action_dit import ActionDiT
    from fastwam.models.wan22.wan_video_dit import WanVideoDiT, precompute_freqs_cis, precompute_freqs_cis_3d
    from fused_action import ActionGraph
    from fused_video import VideoGraph

    rng = torch.Generator().manual_seed(42)
    templates = {}

    def make_weights(weight):
        shape = tuple(weight.shape)
        if shape not in templates:
            if weight.ndim >= 2:
                extent = weight[0].numel()
                templates[shape] = (torch.randn(shape, generator=rng) / (extent ** 0.5 * 4)).half()
            else:
                templates[shape] = torch.ones(shape, dtype=torch.float16) / 50
        return templates[shape]

    def feed_video(model, stream, stage, consume):
        assert stage == "video"
        for key, weight in model.state_dict().items():
            consume(key, make_weights(weight))

    owner = LinearBank(acquire_board_lock=True, arena_count=18)
    context = ActionGraph.device_empty((144, 4096))
    latent = ActionGraph.device_empty((14, 28, 112))
    visual = [(ActionGraph.device_empty((98, 3072)), ActionGraph.device_empty((112, 3072))) for _ in range(30)]
    with torch.device("meta"):
        action_model = ActionDiT(hidden_dim=1024, action_dim=7, ffn_dim=4096, text_dim=4096,
                                 freq_dim=256, eps=1e-6, num_heads=24, attn_head_dim=128, num_layers=30)
        video_model = WanVideoDiT(hidden_dim=3072, in_dim=48, ffn_dim=14336, out_dim=48, text_dim=4096,
                                 freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=24,
                                 attn_head_dim=128, num_layers=30, has_image_input=False,
                                 seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    action_model.freqs = precompute_freqs_cis(action_model.attn_head_dim)
    video_model.freqs = precompute_freqs_cis_3d(video_model.attn_head_dim)
    action_model.load_state_dict({k: make_weights(t) for k, t in action_model.state_dict().items()}, assign=True)
    action = ActionGraph(action_model, owner=owner, context=context, visual=[(k, v[:98]) for k, v in visual],
                         packed_cache=True, w8a16=True, steps=5, fused_ffn=True)
    with patch("fused_video.receive_expert_range", feed_video):
        video = VideoGraph(video_model, owner=owner, context=context, latent_input=latent, visual=visual,
                           w8a16=True, fused_ffn=True)
    samples = []
    for path in paths:
        vae = torch.load(path.with_suffix(".vae-fused.pt"), weights_only=True)
        cond, mask = torch.load(path.with_suffix(".proprio-rpu.pt"), weights_only=True)
        assert mask.all()
        noise = torch.randn((32, 7), generator=torch.Generator().manual_seed(42)).half()
        samples.append((F.pad(vae[0, :, 0].permute(1, 2, 0), (0, 64)), F.pad(cond[0], (0, 0, 0, 15)),
                        F.pad(noise, (0, 121))))
    expected = {}
    for optimized in (False, True):
        if optimized:
            video.fused_blocks = action.fused_blocks = True
            video.prepare_time_graph()
        for count in (5, 6):
            action.configure_steps(count)
            durations = []
            for i in range(7):
                index = i % len(paths)
                image, prompt, noise = samples[index]
                latent.copy_(image)
                context.copy_(prompt)
                start = time.perf_counter()
                video.run_graph("video", video.build_video)
                prefill = time.perf_counter()
                output = action.predict(noise)
                end = time.perf_counter()
                assert torch.isfinite(output).all()
                key = (count, index)
                if key not in expected:
                    assert not optimized
                    expected[key] = output.clone()
                assert torch.equal(output, expected[key])
                if i >= 2:
                    durations.append((end - start, prefill - start, end - prefill))
            assert not torch.equal(expected[count, 0], expected[count, 1])
            summary = dict(synthetic_weights=True, optimized=optimized, steps=count,
                           median_seconds=statistics.median(x[0] for x in durations),
                           video_seconds=statistics.median(x[1] for x in durations),
                           action_seconds=statistics.median(x[2] for x in durations), graph=action.report(),
                           range_seconds=[min(x[0] for x in durations), max(x[0] for x in durations)])
            print("FASTWAM_TARGETED_EXPERTS=" + json.dumps(summary), flush=True)
        print("FASTWAM_TARGETED_VIDEO_GRAPH=" + json.dumps(video.report()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("targeted-probe",))
    parser.add_argument("--experts", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        if args.experts:
            synthetic_experts(args.experts)
        else:
            owner = LinearBank(acquire_board_lock=True, arena_count=2)
            rng = torch.Generator().manual_seed(42)
            for m, k in ((32, 1024), (112, 3072)):
                print("FASTWAM_TARGETED=" + json.dumps(pointwise(owner, rng, m, k)), flush=True)
            for m, k, count in ((32, 1024, 3), (112, 3072, 3), (144, 3072, 2)):
                print("FASTWAM_TARGETED=" + json.dumps(projection(owner, rng, m, k, count)), flush=True)
