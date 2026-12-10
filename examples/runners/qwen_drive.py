"""Run and time one released Qwen-Drive planner scene or BEV frame."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

from examples.common.results import latency_timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demo-root", type=Path, required=True,
                        help="data/demo from the released Qwen-Drive source")
    parser.add_argument("--task", choices=("bev", "direct", "reasoning"), required=True)
    parser.add_argument("--backbone", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--planner", choices=("planner-sft", "planner-rl"), default="planner-sft")
    parser.add_argument("--planner-projection-attention", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--frame", help="directory name under data/demo/perception")
    parser.add_argument("--bev-voxel-convolutions", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--bev-deformable-sampling", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1 or args.threads < 1:
        parser.error("warmup must be nonnegative, runs and threads must be positive")
    if args.task == "direct" and args.planner == "planner-rl":
        parser.error("the official RL planner is configured for reasoning")
    if "rpu" in (args.bev_voxel_convolutions, args.bev_deformable_sampling) and args.task != "bev":
        parser.error("RPU BEV head operators require --task bev")
    if args.planner_projection_attention == "rpu" and args.task == "bev":
        parser.error("--planner-projection-attention rpu requires direct or reasoning")

    import numpy as np
    import torch
    from examples.common.measurement import _close
    from transformers import AutoTokenizer
    from rpu_backend.api.qwen_drive import (
        extract_bev_features, infer_bev_features, load_backbone, load_bev_head, load_planner,
    )

    torch.set_num_threads(args.threads)
    max_seq_len = 8192
    backbone = load_backbone(args.checkpoint, args.backbone, max_seq_len)
    stage_timings = []
    try:
        if args.task == "bev":
            from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor
            from rpu_backend.api import Qwen3_5Cache

            root = args.demo_root / "perception"
            frame_path = root / args.frame if args.frame else next(
                p for p in sorted(root.iterdir()) if (p / "frame.json").is_file())
            frame = PerceptionFrame(frame_path)
            tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
            inputs, metadata = PerceptionProcessor(tokenizer)(frame)
            cache = (Qwen3_5Cache.from_model(backbone, max_seq_len)
                     if args.backbone == "rpu" else None)
            feature_times = []
            for index in range(args.warmup + args.runs):
                start = perf_counter()
                vit, llm = extract_bev_features(backbone, inputs, metadata, cache=cache)
                if index >= args.warmup:
                    feature_times.append((perf_counter() - start) * 1000)
            stage_timings = latency_timing(feature_times, "prepared cameras through backbone",
                                           metric="backbone_latency")
            if args.backbone == "rpu":
                _close(backbone, "qwen3_5_vision")
            backbone = cache = None
            gc.collect()
            if args.backbone == "rpu":
                torch.rpu.empty_cache()
            head = load_bev_head(args.checkpoint, voxel_convolutions=args.bev_voxel_convolutions,
                                 deformable_sampling=args.bev_deformable_sampling)

            def infer():
                return infer_bev_features(head, vit, llm, metadata)

            sample = frame.token
        else:
            from qwen_drive import InferenceMode
            from qwen_drive.benchmarks import read_scene_file
            from qwen_drive.images import ImageArchive

            planner = load_planner(args.checkpoint, args.planner, backbone=backbone,
                                   backbone_device=args.backbone, max_seq_len=max_seq_len,
                                   projection_attention_device=args.planner_projection_attention)
            image_source = (
                {"image_root": args.demo_root}
                if (args.demo_root / "frames").is_dir()
                else {"image_archive": ImageArchive.open(args.demo_root / "frames.parquet")}
            )
            scene = next(read_scene_file(args.demo_root / "planning_scenes.jsonl", **image_source))
            mode = (InferenceMode.REASONING_PLANNING if args.task == "reasoning"
                    else InferenceMode.DIRECT_PLANNING)
            inputs = planner.processor(scene.scene, with_reasoning=args.task == "reasoning")

            def infer():
                output = planner.plan_from_inputs(inputs, mode=mode)
                return {"trajectories": output.trajectories, "reasoning": output.reasoning or ""}

            sample = scene.token

        times = []
        for index in range(args.warmup + args.runs):
            start = perf_counter()
            output = infer()
            elapsed_ms = (perf_counter() - start) * 1000
            if any(not np.isfinite(value).all() for value in output.values()
                   if isinstance(value, np.ndarray)):
                raise ValueError(f"{args.task} output contains NaN or Inf")
            if index >= args.warmup:
                times.append(elapsed_ms)
        stage_timings += (latency_timing(times, "normalized camera features through BEV head",
                                         metric="head_latency")
                          if args.task == "bev"
                          else latency_timing(times, "prepared input through Planner task head"))
        report = {
            "task": args.task, "sample": sample, "backbone": args.backbone,
            "head": ("cpu+rpu" if "rpu" in (args.bev_voxel_convolutions,
                                           args.bev_deformable_sampling,
                                           args.planner_projection_attention) else "cpu"),
            "threads": args.threads, "warmup": args.warmup, "input_tokens": inputs["input_ids"].shape[1],
            "timing": stage_timings,
            "shapes": {key: list(value.shape) for key, value in output.items()
                       if isinstance(value, np.ndarray)},
        }
        if args.task == "bev":
            report["voxel_convolutions"] = args.bev_voxel_convolutions
            report["deformable_sampling"] = args.bev_deformable_sampling
        else:
            report["projection_attention"] = args.planner_projection_attention
        if args.output is not None:
            np.savez(args.output, **output)
        print(json.dumps(report, ensure_ascii=False))
    finally:
        if args.backbone == "rpu" and backbone is not None:
            _close(backbone, "qwen3_5_vision")


if __name__ == "__main__":
    main()
