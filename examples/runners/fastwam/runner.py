"""Run a FastWAM action policy on cached observations or raw RGB cameras."""
from __future__ import annotations

import math
import os
from pathlib import Path
import time

from examples.common import cpu, libraries, results

ROOT = Path(__file__).resolve().parents[3]


def _options(profile):
    if profile.get("precision") != "w8a16":
        raise ValueError("[fastwam].precision must be w8a16")
    return {key: value for key, value in profile.items() if key != "precision"}


def _path(value):
    path = os.path.expandvars(value)
    if "$" in path:
        raise ValueError(f"Unresolved FastWAM path {value}")
    return Path(path).expanduser().resolve()


def resolve_paths(config):
    # Logging starts before the runner. Resolve the output once for both.
    config["run"]["output_dir"] = str(_path(config["run"]["output_dir"]))


def validate_example_config(config):
    from examples.common.config import _backend_leaf, validate_logging_config

    validate_logging_config(config)
    cpu.resolve_cpu_threads(config, default=4)
    required = {"fastwam", "input", "run"}
    if not required <= config.keys() or set(config) - (required | {"cpu", "logging"}):
        raise ValueError("FastWAM requires [fastwam], [input] and [run]")
    if not all(isinstance(config[k], dict) for k in required):
        raise ValueError("FastWAM configuration sections must be tables")
    model = _backend_leaf("api/fastwam_config.py").FastWAMConfig(**_options(config["fastwam"]))
    inputs, run = config["input"], config["run"]
    paths = {"checkpoint", "vae_path", "stats_path"}
    text = {"text_path", "tokenizer_path"}
    if not paths <= inputs.keys() or set(inputs) - (paths | text | {"observations", "images", "state", "prompt"}):
        raise ValueError("Invalid FastWAM [input] fields")
    if text & inputs.keys() and not text <= inputs.keys():
        raise ValueError("FastWAM requires text_path and tokenizer_path together")
    for key in (paths | text) & inputs.keys():
        if not isinstance(inputs[key], str) or not inputs[key]:
            raise ValueError(f"[input].{key} must be a path")
    if text <= inputs.keys() and model.text_length != 128:
        raise ValueError("FastWAM UMT5 requires text_length = 128")
    if "observations" in inputs:
        if inputs.keys() & {"images", "state", "prompt"}:
            raise ValueError("Use observations or images with state and prompt")
        files = inputs["observations"]
    else:
        files = inputs.get("images", [])
        if not isinstance(files, list) or len(files) != model.cameras:
            raise ValueError("FastWAM images must match camera_rows")
        state = inputs.get("state")
        if (not isinstance(state, list) or len(state) != model.state_dim or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in state)):
            raise ValueError("FastWAM state must match state_dim and contain only finite values")
        if (not text <= inputs.keys() or not isinstance(inputs.get("prompt"), str)
                or not inputs["prompt"].strip()):
            raise ValueError("Raw cameras require a prompt and the text encoder paths")
    if not isinstance(files, list) or not files or not all(isinstance(p, str) and p for p in files):
        raise ValueError("Expected a nonempty list of FastWAM input paths")
    if set(run) - {"output_dir", "warmup", "runs", "seed", "hwperf", "profile"}:
        raise ValueError("Unsupported FastWAM run setting")
    if run.get("hwperf") or run.get("profile"):
        raise ValueError("FastWAM timing requires tracing disabled")
    if not isinstance(run.get("output_dir"), str) or not run["output_dir"]:
        raise ValueError("FastWAM requires [run].output_dir")
    for key in ("warmup", "runs", "seed"):
        if type(run.get(key)) is not int or run[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid FastWAM [run].{key}")
    if "observations" in inputs and run["runs"] < len(files):
        raise ValueError("FastWAM runs must cover every observation")


def _observations(inputs, seed):
    import torch

    if "observations" in inputs:
        samples = []
        for path in inputs["observations"]:
            sample = torch.load(_path(path), map_location="cpu", weights_only=True)
            if not isinstance(sample, dict):
                raise ValueError("FastWAM observations must be dictionaries of policy inputs")
            samples.append({"seed": seed, **sample})
        return samples

    import numpy as np
    from PIL import Image

    frames = []
    for path in inputs["images"]:
        with Image.open(_path(path)) as frame:
            frames.append(np.array(frame.convert("RGB")))
    return [dict(images=frames, state=torch.tensor(inputs["state"], dtype=torch.float32),
                 prompt=inputs["prompt"], seed=seed)]


def run_example_config(config):
    validate_example_config(config)
    inputs, run = config["input"], config["run"]
    from examples.common.logging import prepare_output_directory

    out = prepare_output_directory(_path(run["output_dir"]))
    env, assets = libraries.current_libraries(ROOT)
    os.environ.update(env)
    # Selected before torch loads the Launch library. Keep explicit user
    # settings and reserve a small arena for each reusable graph segment.
    os.environ.setdefault("LKN_KD_BUF_MB", "1")
    os.environ.setdefault("LKN_INSTR_BUF_MB", "4")
    cpu_settings = cpu.configure_cpu_threads(cpu.resolve_cpu_threads(config, default=4))
    import torch
    from rpu_backend.api import FastWAMConfig, FastWAMPolicy

    cfg = FastWAMConfig(**_options(config["fastwam"]))
    paths = {key: _path(inputs[key]) for key in ("checkpoint", "vae_path", "stats_path", "text_path", "tokenizer_path")
             if key in inputs}
    samples = _observations(inputs, run["seed"])
    report = {"config": config, "cpu": cpu_settings, "libraries": assets, "video_tokens": cfg.video_tokens,
              "padded_size": cfg.padded_size, "patch_grid": cfg.patch_grid, "cameras": cfg.cameras,
              "action_shape": [cfg.horizon, cfg.action_dim]}
    times = []
    boundary = "Images, state and cached text embedding through CPU action commands"
    with results.record_result(report, out, timing=lambda: results.latency_timing(times, boundary),
                               runtime_checks=("finite_actions", "graph_replay", "prepared_queues", "cache_invariant"),
                               output_names=("actions.pt",)):
        with FastWAMPolicy.from_checkpoint(config=cfg, **paths) as policy:
            policy.to("rpu")
            for sample in samples:
                if "prompt" in sample:
                    sample["embedding"] = policy.encode_prompt(sample.pop("prompt"))
            # Capture the longest live prompt first, so shorter ones can
            # reuse the exact same prepared queue without a new signature.
            def active_rows(sample):
                embedding = sample["embedding"].reshape(cfg.text_length, -1)
                indices = embedding.ne(0).any(dim=1).nonzero()
                return int(indices[-1, 0]) + 1 if indices.numel() else 0

            policy.prepare_graphs(**max(samples, key=active_rows))
            for i in range(1, run["warmup"]):
                policy.infer(**samples[i % len(samples)])
            before = policy.graph_stats()
            outputs = {}
            for i in range(run["runs"]):
                index = i % len(samples)
                start = time.perf_counter()
                result = policy.infer(**samples[index])
                times.append((time.perf_counter() - start) * 1000)
                if index in outputs and not torch.equal(result.normalized_actions, outputs[index]["normalized_actions"]):
                    raise RuntimeError("FastWAM action changed for identical replay inputs")
                outputs[index] = vars(result)
            after = policy.graph_stats()
            report.update(graph_before=before, graph_after=after)
            if (before["entries"] != after["entries"] or after["replays"] <= before["replays"] or
                    after["queue_hits"] <= before["queue_hits"] or after["queue_misses"] != before["queue_misses"] or
                    after["recaptures"] or not after["invariant_ok"] or not after["replayable"]):
                raise RuntimeError("FastWAM graph replay check failed")
            torch.save(outputs, out / "actions.pt")
    return 0
