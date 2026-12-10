"""Run and time one released Qwen-Drive planner scene or BEV frame."""
import argparse
import gc
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.common.results import latency_timing


def _run_ref(executor, ref, inputs, output_shape):
    import numpy as np
    import torch

    with TemporaryDirectory(prefix="qwen-drive-ref-") as work:
        directory = Path(work)
        files = []
        for index, tensor in enumerate(inputs):
            path = directory / f"{index}.bin"
            tensor.detach().cpu().float().contiguous().numpy().tofile(path)
            files.append(path.name)
        result = subprocess.run(
            [executor, "-f", str(ref), "-i", ",".join(files), "-o", work],
            cwd=work, capture_output=True, text=True, timeout=120, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"{ref.name} failed: {result.stdout}\n{result.stderr}")
        output = np.fromfile(directory / "output.bin", dtype=np.float32).reshape(output_shape)
    if not np.isfinite(output).all():
        raise ValueError(f"{ref.name} produced nonfinite values")
    return torch.from_numpy(output)


def _planner_ref_layer(executor, ref, input_scale, output_scale, add_residual):
    shapes = ((1, 50, 1024), (1, 3385, 4, 256), (1, 3385, 4, 256),
              (1, 50, 1, 64), (1, 50, 1, 64), (1, 1024))

    def forward(hidden, scene_key, scene_value, cos, sin, condition):
        inputs = (hidden, scene_key, scene_value, cos, sin, condition)
        if tuple(tuple(t.shape) for t in inputs) != shapes:
            raise ValueError("Planner ref requires one 3385-token scene and 50 waypoints")
        inputs = (hidden / input_scale, *inputs[1:])
        output = _run_ref(executor, ref, inputs, shapes[0]) * output_scale
        return hidden + output if add_residual else output

    return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demo-root", type=Path, required=True,
                        help="data/demo from the released Qwen-Drive source")
    parser.add_argument("--task", choices=("bev", "direct", "reasoning"), required=True)
    parser.add_argument("--backbone", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--planner", choices=("planner-sft", "planner-rl"), default="planner-sft")
    parser.add_argument("--planner-projection-attention", choices=("cpu", "rpu"), default="cpu")
    planner_refs = parser.add_mutually_exclusive_group()
    planner_refs.add_argument("--planner-layer0-ref", type=Path,
                              help="compiled first Planner-SFT block for the 3385-token direct demo")
    planner_refs.add_argument("--planner-ref-dir", type=Path,
                              help="32 compiled Planner-SFT blocks and their activation scales")
    parser.add_argument("--frame", help="directory name under data/demo/perception")
    parser.add_argument("--bev-voxel-convolutions", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--bev-deformable-sampling", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--bev-map-ref", type=Path, help="compiled BEV map decoder for the released profile")
    parser.add_argument("--ref-executor", default="rhino-execute")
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
    if args.bev_map_ref and args.task != "bev":
        parser.error("--bev-map-ref requires --task bev")
    if (args.planner_layer0_ref or args.planner_ref_dir) and (args.task, args.planner) != (
            "direct", "planner-sft"):
        parser.error("Planner refs require --task direct and --planner planner-sft")
    ref = args.bev_map_ref or args.planner_layer0_ref
    if ref and not ref.is_file():
        parser.error(f"ref file does not exist: {ref}")
    ref = ref.resolve() if ref else None
    if ref or args.planner_ref_dir:
        executor = shutil.which(args.ref_executor)
        if executor is None:
            parser.error("--ref-executor must name an executable")
        executor = str(Path(executor).resolve())
    layers = []
    if args.planner_layer0_ref:
        layers.append((ref, 1.0, 1.0, False))
    if args.planner_ref_dir:
        for i in range(32):
            base = args.planner_ref_dir.resolve() / f"layer{i:02}"
            try:
                layer_ref = base.with_suffix(".ref")
                if not layer_ref.is_file():
                    raise FileNotFoundError(layer_ref)
                metadata = json.loads(base.with_suffix(".json").read_text())
                scales = tuple(float(metadata[key]) for key in ("input_scale", "output_scale"))
                if any(not math.isfinite(scale) or scale < 1 for scale in scales):
                    raise ValueError("scales must be finite and at least one")
                add_residual = metadata.get("add_residual", False)
                if not isinstance(add_residual, bool):
                    raise ValueError("add_residual must be a boolean")
            except (OSError, KeyError, TypeError, ValueError) as error:
                parser.error(f"invalid Planner ref layer {i}: {error}")
            layers.append((layer_ref, *scales, add_residual))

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

            if args.bev_map_ref:
                def decode_map(features):
                    if tuple(features.shape) != (1, 256, 200, 400):
                        raise ValueError("BEV map ref requires [1, 256, 200, 400] features")
                    return _run_ref(executor, ref, (features,), (1, 6, 200, 400))

                head.bev_modeling.head.seg_decoder.forward = decode_map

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
            for layer, ref_config in zip(planner.planning_expert.layers, layers):
                layer.forward = _planner_ref_layer(executor, *ref_config)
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
            "head": ("cpu+rpu" if ref or layers or "rpu" in (args.bev_voxel_convolutions,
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
            if args.bev_map_ref:
                report["map_decoder"] = "ref"
        else:
            report["projection_attention"] = args.planner_projection_attention
            if args.planner_layer0_ref:
                report["expert_layer0"] = "ref"
            if args.planner_ref_dir:
                report["expert_ref_layers"] = len(layers)
        if args.output is not None:
            np.savez(args.output, **output)
        print(json.dumps(report, ensure_ascii=False))
    finally:
        if args.backbone == "rpu" and backbone is not None:
            _close(backbone, "qwen3_5_vision")


if __name__ == "__main__":
    main()
