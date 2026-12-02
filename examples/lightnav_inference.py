#!/usr/bin/env python3
"""Run one LightNav RPU inference per image in an ordered episode JSON."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

if __package__:
    from . import lightnav_benchmark as benchmark
else:
    import lightnav_benchmark as benchmark


def load_episode(input_path: Path, images_dir: Path | None = None):
    """Resolve image names relative to the JSON (or an explicit image directory)."""
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("episode JSON must be an object")
    instruction = data.get("prompt", data.get("instruction"))
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("episode must contain a nonempty 'prompt' or 'instruction'")
    images = data.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("episode must contain a nonempty ordered 'images' list")
    if data.get("task", "tracking") != "tracking":
        raise ValueError("this script supports task='tracking' only")
    root = images_dir if images_dir is not None else input_path.parent
    paths = []
    for index, name in enumerate(images):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"images[{index}] must be a nonempty file name")
        path = (root / name).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"images[{index}] does not exist: {path}")
        paths.append(path)
    return data, instruction, paths


def load_frames(paths, video_size):
    """Use upstream RGB conversion, bilinear resizing and [-1, 1] normalization."""
    import numpy as np
    from PIL import Image
    import torch
    from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor

    frames = torch.empty((len(paths), 3, *video_size), dtype=torch.float32)
    for index, path in enumerate(paths):
        try:
            with Image.open(path) as image:
                rgb = np.array(image.convert("RGB"))
            frames[index].copy_(rgb_frame_to_model_tensor(rgb, video_size))
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot preprocess images[{index}] ({path}): {error}") from error
    return frames


def tracking_decoder(checkpoint, tokenizer, horizon):
    """Use the official RVQ and stop/visibility rules for generated token IDs."""
    from lightnav.serving.protocol import decode_prediction_signals
    from lightnav.serving.tracking_service import TrackingPrediction
    from lightnav.tracking import TrackingAgent
    from lightnav.traj_vocab import load_rvq_bundle

    rvq = load_rvq_bundle(checkpoint / "action_tokenizer", horizon=horizon)
    agent = TrackingAgent(engine=None, rvq_bundle=rvq)

    def decode(token_ids, timings):
        raw_text = tokenizer.decode(token_ids, skip_special_tokens=False)
        waypoints, _ = agent.decode_waypoints(raw_text)
        signals = decode_prediction_signals(raw_text, is_rvq=True, waypoints=waypoints)
        return TrackingPrediction(
            waypoints=waypoints, stop=signals.stop, visible=signals.visible,
            traj_id=None, tpos_id=signals.tpos_id, apos_id=signals.apos_id,
            opos_id=signals.opos_id, timings_ms=timings, raw_text=raw_text,
        )

    return decode


def add_tracking_actions(row, decode, history_frames):
    timings = row["timing_ms"]
    prediction = decode(row["token_ids"], timings)
    from lightnav.serving.protocol import actions_payload

    seq = row["frame_index"]
    history_used = min(seq, history_frames)
    payload = actions_payload(prediction.waypoints, step=history_used + 1)
    signals = {
        "raw_text": prediction.raw_text,
        "stop": prediction.stop,
        "visible": prediction.visible,
    }
    data = {
        "rc": 0,
        "seq": seq,
        "actions": payload,
        "latency_ms": timings["frame_total"],
        "timings_ms": timings,
        **signals,
    }
    row.update(
        signals, step=seq + 1, seq=seq, history_frames_used=history_used,
        waypoints=payload["actions"], response={"action": "next", "data": data},
    )


def load_processor(checkpoint):
    import torch
    from lightnav.inference.model import _build_data_processor, _make_bundle, _resolve_processing_params
    from lightnav.processing import VLNQwen3VLProcessor

    def placeholder_positions(**kwargs):
        ids = kwargs["input_ids"]
        return {
            "position_ids": torch.zeros((3, *ids.shape), dtype=torch.long),
            "rope_deltas": None,
        }

    params = _resolve_processing_params(str(checkpoint), task_type="trackvla")
    processor = VLNQwen3VLProcessor.from_pretrained(
        checkpoint, padding_side="left", local_files_only=True,
    )
    data_processor = _build_data_processor(processor, params, placeholder_positions)
    bundle = _make_bundle(
        None, processor, data_processor, torch.device("cpu"), placeholder_positions, params,
    )
    return processor, data_processor, bundle


@contextmanager
def open_model(checkpoint, constrained_head, vision_acc32=False, *, text_acc32=False):
    import torch
    from rpu_backend.api import RPUCache, RPUModelForConditionalGeneration

    model = RPUModelForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float16, device="rpu",
        rpu_execution={
            "prefill": {"fast_replay": True, "linear_acc32": text_acc32},
            "vision": {"linear_acc32": vision_acc32},
        },
        local_files_only=True, trust_remote_code=False,
    )
    try:
        if constrained_head:
            from rpu_backend.adapters.qwen3_vl import set_lightnav_constrained_lm_head

            set_lightnav_constrained_lm_head(model)
        lm_cache = RPUCache.from_model(
            model.model.language_model,
            max_seq_len=benchmark.MAX_PREFILL_TOKENS + benchmark.OUTPUT_TOKENS,
        )
        yield model, lm_cache
    finally:
        from rpu_backend.adapters.qwen3_vl import _is_retirement_owner

        owner = getattr(model, "_qwen3_vl_retirement_owner", None)
        if not _is_retirement_owner(owner, model):
            raise RuntimeError("Qwen3-VL teardown lost its actual composite retirement owner")
        owner.close()


def reserve_episode_graph_arenas(arena_count=16):
    """Reserve room for retained episode graphs before loading the device model."""
    from rpu_backend.graph import GraphRuntimePolicy

    if not GraphRuntimePolicy.from_environment(graph_arena_count=arena_count).prepare_arenas():
        raise RuntimeError("LightNav episode graphs require R1 graph arena reservation")


def prepare_episode_graphs(model, processor, data_processor, bundle, instruction,
                           lm_cache, *, startup_frames=10, clear_text_graphs=True):
    """Prepare growing-window graphs before serving frames with this instruction."""
    if type(startup_frames) is not int or not 1 <= startup_frames <= 10:
        raise ValueError("startup graph warmup supports one to ten frames")
    import torch
    from lightnav.inference.vit_cache import VitTubeletCache

    started = time.perf_counter()
    if clear_text_graphs:
        model.model.language_model._rpu_text_graph_cache.clear()
    bundle.slowfast_tiers = None
    dummy = torch.zeros((startup_frames, 3, *bundle.video_size), dtype=torch.float32)
    private_cache = VitTubeletCache(
        max_entries=benchmark.VISION_CACHE_ENTRIES, store_device="cpu",
    )
    try:
        for history in range(startup_frames):
            benchmark._run_request(
                model, processor, data_processor, bundle, private_cache,
                dummy, history, 0, instruction, lm_cache,
            )
        for future in getattr(private_cache, "_rpu_pending_pooled_tubelets", {}).values():
            future.result()
    finally:
        lm_cache.reset_to_position(0)
    return (time.perf_counter() - started) * 1000


def infer_episode(model, processor, data_processor, bundle, frames, instruction,
                  vision_cache, lm_cache, image_names, history_draft=False,
                  history_frames=9, prefill_graph_cache=None, progress=True):
    """Slide a window of at most history_frames past frames plus the current one."""
    if type(history_frames) is not int or history_frames < 0:
        raise ValueError("history_frames must be a nonnegative integer")
    if getattr(bundle, "slowfast_tiers", None):
        # A bounded recent-frame window is a different input policy from SlowFast.
        bundle.slowfast_tiers = None
    results = []
    draft = None
    for index, name in enumerate(image_names):
        frame_started = time.perf_counter()
        # Growing prompt shapes need fresh graphs; the full window safely rebinds inputs.
        if prefill_graph_cache is not None and index <= history_frames:
            prefill_graph_cache.clear()
        graph_clear_ms = (time.perf_counter() - frame_started) * 1000
        # Match the benchmark's history-plus-current window. Once full, advance
        # its start by one to drop the oldest frame. The benchmark offsets the
        # builder's local frame IDs by start, keeping cache keys episode-absolute.
        start = max(0, index - history_frames)
        row = benchmark._run_request(
            model, processor, data_processor, bundle, vision_cache,
            frames[: index + 1], index - start, start, instruction, lm_cache,
            draft_tokens=draft,
            prefetch_latest=False,
        )
        frame_total_ms = (time.perf_counter() - frame_started) * 1000
        tokens = row["token_ids"]
        result = {"frame_index": index, "image": name, "token_ids": tokens}
        result["timing_ms"] = {
            key.removesuffix("_ms"): value
            for key, value in row.items() if key.endswith("_ms")
        }
        result["timing_ms"].update(
            graph_clear=graph_clear_ms, frame_total=frame_total_ms,
        )
        for key in ("input_tokens", "cache_hits", "cache_misses", "draft_accepted",
                    "final_instruction", "model_prompt"):
            if key in row:
                result[key] = row[key]
        results.append(result)
        if history_draft:
            draft = tokens
        if progress and "final_instruction" in row:
            print(f"Final instruction for frame {index}:\n{row['final_instruction']}", flush=True)
        if progress:
            print(
                f"[{index + 1}/{len(image_names)}] {name}: {tokens} "
                f"({frame_total_ms:.1f} ms)", flush=True,
            )
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="episode JSON")
    parser.add_argument("--images-dir", type=Path, help="image root; default: JSON directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lightnav-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--history-frames", type=int, default=9,
        help="maximum past frames, excluding the current frame (default: 9; 0: current only)",
    )
    parser.add_argument("--check-config", action="store_true", help="validate paths without loading Torch/RPU")
    parser.add_argument("--constrained-head", action="store_true", help="use the action-token allowlist")
    parser.add_argument("--history-draft", action="store_true", help="verify the previous output as a draft")
    parser.add_argument("--vision-acc32", action="store_true", help="use FP32 accumulation in Vision linear layers")
    parser.add_argument("--text-acc32", action="store_true", help="use FP32 accumulation in Text linear layers")
    parser.add_argument("--bf16-logits", action="store_true", help="round logits to BF16 before greedy selection")
    parser.add_argument("--recompute-vision", action="store_true", help="run Vision on the whole current window in one request")
    parser.add_argument("--stable-vision-cache", action="store_true", help="cache FP16 DeepStack features before GELU")
    parser.add_argument("--decode-actions", action="store_true", help="include official RVQ waypoints and tracking responses")
    parser.add_argument(
        "--warmup-startup-graphs", action="store_true",
        help="prepare growing-window graphs before recording per-frame timings",
    )
    args = parser.parse_args(argv)
    if args.history_frames < 0:
        parser.error("--history-frames must be nonnegative")
    if args.warmup_startup_graphs and (args.history_draft or args.history_frames > 9):
        parser.error("--warmup-startup-graphs requires at most nine history frames and serial decode")
    input_path = args.input.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    source_dir = args.lightnav_source.expanduser().resolve() / "src"
    output_path = args.output.expanduser().resolve()
    try:
        data, instruction, paths = load_episode(
            input_path, args.images_dir.expanduser().resolve() if args.images_dir else None,
        )
        if not (checkpoint / "eval_config.json").is_file():
            raise ValueError("--checkpoint must contain eval_config.json")
        if args.decode_actions and not (checkpoint / "action_tokenizer/manifest.json").is_file():
            raise ValueError("--decode-actions requires the checkpoint's RVQ action_tokenizer")
        for relative in (
            "lightnav/inference/vit_cache.py",
            "lightnav/inference/frame_preprocessing.py",
        ):
            if not (source_dir / relative).is_file():
                raise ValueError(f"--lightnav-source is missing src/{relative}")
        if output_path in [input_path, *paths] or output_path.is_dir():
            raise ValueError("--output must be a file separate from the input JSON and images")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.check_config:
        print(
            f"configuration OK: frames={len(paths)}, inferences={len(paths)}, "
            f"history_frames={args.history_frames}, output_tokens=5"
        )
        return 0

    sys.path.insert(0, str(source_dir))
    if args.constrained_head:
        os.environ["RPU_LIGHTNAV_CONSTRAINED_HEAD"] = "1"

    from lightnav.inference.vit_cache import VitTubeletCache

    processor, data_processor, bundle = load_processor(checkpoint)
    bundle.recompute_vision = args.recompute_vision
    bundle.stable_vision_cache = args.stable_vision_cache
    bundle.bf16_logits = args.bf16_logits
    if args.decode_actions:
        decode = tracking_decoder(checkpoint, processor.tokenizer, bundle.predict_horizon)
    # Decode every image before loading device weights, so corrupt inputs fail early.
    frames = load_frames(paths, tuple(bundle.video_size))
    if args.warmup_startup_graphs:
        reserve_episode_graph_arenas()
    with open_model(checkpoint, args.constrained_head, args.vision_acc32,
                    text_acc32=args.text_acc32) as (model, lm_cache):
        vision_cache = VitTubeletCache(max_entries=benchmark.VISION_CACHE_ENTRIES, store_device="cpu")
        graph_cache = model.model.language_model._rpu_text_graph_cache
        warmup_ms = None
        if args.warmup_startup_graphs:
            warmup_ms = prepare_episode_graphs(
                model, processor, data_processor, bundle, instruction, lm_cache,
                startup_frames=min(len(frames), args.history_frames + 1),
            )
        results = infer_episode(
            model, processor, data_processor, bundle, frames, instruction,
            vision_cache, lm_cache, data["images"], args.history_draft,
            history_frames=args.history_frames,
            prefill_graph_cache=None if args.warmup_startup_graphs else graph_cache,
        )
        if args.decode_actions:
            for row in results:
                add_tracking_actions(row, decode, args.history_frames)
        report = {
            "schema": 2 if args.decode_actions else 1,
            "episode": data.get("episode"),
            "instruction": instruction,
            "output_tokens": benchmark.OUTPUT_TOKENS,
            "history_frames": args.history_frames,
            "recompute_vision": args.recompute_vision,
            "text_linear_acc32": args.text_acc32,
            "bf16_logits": args.bf16_logits,
            "stable_vision_cache": args.stable_vision_cache,
            "lm_head": "action_allowlist" if args.constrained_head else "full_vocabulary",
            "decode_mode": "verified_history_draft" if args.history_draft else "serial",
            "timing_notes": {
                "unit": "milliseconds",
                "frame_total": "Wall time including graph clearing, request processing and prompt decoding; excludes console printing.",
                "total": "Request wall time including preparation, vision and text generation; excludes graph clearing and prompt decoding.",
                "startup": "Model loading and initial decoding/resizing of all images are excluded from per-frame times.",
                "overlap": "Breakdowns are nested: prepare includes prepare_sample/prepare_processor; vision includes its substeps. Do not sum all fields.",
                "graphs": "Graph construction is included; growing-window text Graphs are cleared before full-window replay.",
            },
            "inferences": results,
        }
        if warmup_ms is not None:
            report["startup_graph_warmup_ms"] = round(warmup_ms, 3)
            report["timing_notes"]["graphs"] = (
                "Startup graph warmup is before frame 0 and has its own timing; "
                "online timing includes any additional graph construction."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} inferences to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
