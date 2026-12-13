"""Measure the resident FastWAM policy with cached, device-computed text embeddings."""

import argparse
import ctypes
import gc
import json
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from fastwam.models.wan22.wan_video_dit import WanVideoDiT, precompute_freqs_cis_3d
from fastwam.models.wan22.wan_video_vae import WanVideoVAE38
from fused_action import ActionGraph
from fused_vae import VaeGraph
from fused_video import VideoGraph
from graph_linear import LinearBank, LinearWeights
from run_stage import action_command, check_fixture, error, receive_weights, setup_action


def make_vae(owner, parallel_pointwise=False):
    with torch.device("meta"):
        model = WanVideoVAE38()
    scale = torch.load("vae-scale.pt", weights_only=True)
    model.mean, model.inv_std = scale["mean"], scale["inv_std"]
    model.model.decoder = torch.nn.Identity()
    model.model.conv2 = torch.nn.Identity()
    with open("vae.weights", "rb") as stream:
        receive_weights(model, stream, prefix="model.")
    return VaeGraph(model, owner=owner, parallel_pointwise=parallel_pointwise)


class ProprioGraph:
    def __init__(self, owner, context):
        from rpu_backend.graph import GraphCache, GraphSignature

        with torch.device("meta"):
            layer = torch.nn.Linear(8, 4096)
        with open("proprio.weights", "rb") as f:
            receive_weights(layer, f)
        packed = LinearWeights(layer.weight, layer.bias)
        self.weight, self.bias = packed.weight.to("rpu"), packed.bias.to("rpu")
        self.state = ActionGraph.device_empty((16, 16))
        self.out = ActionGraph.device_empty((16, 4096))
        self.addresses = torch.zeros(4, dtype=torch.int64)
        self.context = context
        self.cache = GraphCache(max_entries=1, runtime_policy=owner.policy)
        self.sig = GraphSignature(op_id="fastwam_chain_state", shapes=(1, 8, 4096, 129), dtypes=(torch.float16,))

    def update(self, prompt, state):
        self.context[:128].copy_(prompt)
        self.state.copy_(state)
        with self.cache.capture(self.sig):
            torch.ops.fastwam_r1.linear_into_stable(self.state, self.weight, self.bias, self.out, self.addresses)
            torch.ops.fastwam_r1.install_state_token(self.out, self.context)

    def report(self, requests):
        (e,) = self.cache.snapshot()
        assert self.cache.cache_invariant_ok() and e.kernel_count > 0 and e.recapture_count == 0
        assert e.replay_count == requests - 1
        self.cache.clear()
        return dict(builds=1, replays=e.replay_count, recaptures=0)


def prepare(paths):
    samples = []
    for path in paths:
        check_fixture(path)
        fixture = torch.load(path, weights_only=True)
        content, mask = torch.load(path.with_suffix(".text-fused.pt"), weights_only=True)
        assert content.shape == (1, 128, 4096) and mask.all()
        noise = torch.randn((32, 7), generator=torch.Generator().manual_seed(fixture["seed"])).half()
        assert torch.equal(noise, fixture["action_steps"][0][0][0])
        samples.append((fixture["image"], content[0], F.pad(fixture["proprio"].half(), (0, 8, 0, 15)),
                        F.pad(noise, (0, 121)), fixture["action"], fixture["command"]))
    return samples


def make_action(owner, context, visual, packed_cache, w8a16, steps, fused_ffn, fused_blocks):
    with open("action.weights", "rb") as stream:
        model = setup_action(stream, direct_archive=True)
    action = ActionGraph(model, owner=owner, context=context, visual=[(k, v[:98]) for k, v in visual],
                         packed_cache=packed_cache, w8a16=w8a16, steps=steps,
                         fused_ffn=fused_ffn, fused_blocks=fused_blocks)
    del model
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    return action


def measure(paths, samples, proprio, vae, video, action, label, check_reference):
    runs, outputs = [], {}
    for i in range(7):
        index = i % len(paths)
        image, prompt, state, noise, expected, expected_command = samples[index]
        started = time.perf_counter()
        proprio.update(prompt, state)
        vae.encode(image)
        encoded = time.perf_counter()
        video.run_graph("video", video.build_video)
        prefetched = time.perf_counter()
        output = action.predict(noise)
        ended = time.perf_counter()
        metrics = error(output, expected)
        command = action_command(output)
        mismatches = int((command[:, -1] != expected_command[:, -1]).sum())
        first_chunk_error = (output[:10].float() - expected[:10].float()).abs()
        assert index not in outputs or torch.equal(output, outputs[index])
        if index not in outputs:
            torch.save((output, command), paths[index].with_suffix(f".chain-{label}.pt"))
        outputs[index] = output.clone()
        record = dict(fixture=paths[index].name, profile=label, warmup=i < 2, seconds=ended - started,
                      stage_seconds=dict(state_and_vae=encoded - started, video=prefetched - encoded,
                                         action=ended - prefetched), metrics=metrics, gripper_mismatches=mismatches,
                      first_10_max_abs=first_chunk_error.max().item(),
                      first_10_gripper_mismatches=int((command[:10, -1] != expected_command[:10, -1]).sum()))
        print(json.dumps(record), flush=True)
        if check_reference and (metrics["max_abs"] > 0.01 or mismatches):
            raise RuntimeError("Resident policy output diverges from the CUDA FP16 reference")
        runs.append(record)
    assert not torch.equal(outputs[0], outputs[1])
    steady = runs[2:]
    return dict(profile=label, steps=action.steps, runs=runs, action_graph=action.report(),
                median_seconds=statistics.median(run["seconds"] for run in steady),
                median_stage_seconds={stage: statistics.median(run["stage_seconds"][stage] for run in steady)
                                      for stage in steady[0]["stage_seconds"]})


def bench(paths, *, packed_cache, precisions, video_w8a16, steps, fused_ffn, parallel_vae,
          fused_blocks, compare_blocks):
    samples = prepare(paths)
    owner = LinearBank(acquire_board_lock=True, arena_count=24)
    context = ActionGraph.device_empty((144, 4096))
    visual = [(ActionGraph.device_empty((98, 3072)), ActionGraph.device_empty((112, 3072))) for _ in range(30)]
    vae = make_vae(owner, parallel_pointwise=parallel_vae)
    proprio = ProprioGraph(owner, context)
    action = make_action(owner, context, visual, packed_cache, precisions[0] == "w8a16", steps[0],
                         fused_ffn, fused_blocks)
    with torch.device("meta"):
        model = WanVideoDiT(hidden_dim=3072, in_dim=48, ffn_dim=14336, out_dim=48, text_dim=4096,
                            freq_dim=256, eps=1e-6, patch_size=(1, 2, 2), num_heads=24,
                            attn_head_dim=128, num_layers=30, has_image_input=False,
                            seperated_timestep=True, video_attention_mask_mode="first_frame_causal")
    model.freqs = precompute_freqs_cis_3d(model.attn_head_dim)
    video = VideoGraph(model, owner=owner, context=context, latent_input=vae.latent_buffer(), visual=visual,
                       w8a16=video_w8a16, fused_ffn=fused_ffn, fused_blocks=fused_blocks)
    trials = []
    video_reports = []
    modes = (False, True) if compare_blocks else (fused_blocks,)
    for mode in modes:
        if video.fused_blocks != mode:
            video.fused_blocks = action.fused_blocks = mode
            video.prepare_time_graph()
            action.configure_steps(steps[0])
        for index, precision in enumerate(precisions):
            if index:
                del action
                gc.collect()
                action = make_action(owner, context, visual, packed_cache, precision == "w8a16", steps[0],
                                     fused_ffn, mode)
            for step_index, count in enumerate(steps):
                if step_index:
                    action.configure_steps(count)
                label = f"{precision}-{'w8a16' if video_w8a16 else 'fp16'}-{'packed' if packed_cache else 'dense'}-{count}"
                if fused_ffn:
                    label += "-spm-ffn"
                if parallel_vae:
                    label += "-parallel-vae"
                if mode:
                    label += "-spm-blocks"
                trial = measure(paths, samples, proprio, vae, video, action, label,
                                check_reference=precision == "fp16" and not video_w8a16 and count == 10)
                trials.append(trial)
                print("FASTWAM_R1_TRIAL=" + json.dumps(trial), flush=True)
        video_reports.append(video.report())
    video_graphs = {key: sum(report[key] for report in video_reports) for key in video_reports[0]}
    graphs = dict(proprio=proprio.report(7 * len(trials)), vae=vae.report(), video=video_graphs)
    return dict(input="normalized observations and cached RPU text", trials=trials, shared_graphs=graphs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fused-chain",))
    parser.add_argument("paths", type=Path, nargs=2)
    parser.add_argument("--packed-cache", action="store_true")
    parser.add_argument("--action-precision", nargs="+", choices=("fp16", "w8a16"), default=["fp16"])
    parser.add_argument("--video-w8a16", action="store_true")
    parser.add_argument("--fused-ffn", action="store_true")
    parser.add_argument("--parallel-vae", action="store_true")
    block_options = parser.add_mutually_exclusive_group()
    block_options.add_argument("--fused-blocks", action="store_true")
    block_options.add_argument("--compare-blocks", action="store_true")
    parser.add_argument("--steps", nargs="+", type=int, choices=range(1, 11), default=[10])
    args = parser.parse_args()
    if args.fused_ffn and (not args.video_w8a16 or args.action_precision != ["w8a16"]):
        parser.error("--fused-ffn requires W8A16 for both experts")
    if (args.fused_blocks or args.compare_blocks) and (not args.video_w8a16 or args.action_precision != ["w8a16"]):
        parser.error("--fused-blocks and --compare-blocks require W8A16 for both experts")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = bench(args.paths, packed_cache=args.packed_cache, precisions=args.action_precision,
                       video_w8a16=args.video_w8a16, steps=args.steps, fused_ffn=args.fused_ffn,
                       parallel_vae=args.parallel_vae, fused_blocks=args.fused_blocks, compare_blocks=args.compare_blocks)
    print("FASTWAM_R1_CHAIN=" + json.dumps(result), flush=True)
