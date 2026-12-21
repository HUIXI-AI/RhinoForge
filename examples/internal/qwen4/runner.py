"""Qwen4 single-turn text generation with the 1212 reasoning-off chat protocol."""

import math
import os
import time

from examples.common import cpu, measurement, results
from pathlib import Path
from .targets import ALIAS
from examples.common.logging import prepare_output_directory


def chat_ids(tokenizer, prompt):
    """Render a single user turn, recognizing special tokens only in the delimiters."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = (encode("<|im_start|>system\n") + encode("Reasoning effort is set to off.")
              + encode("<|im_end|>\n") + encode("<|im_start|>user\n"))
    suffix = (encode("<|im_end|>\n") + encode("<|im_start|>assistant\n")
              + encode("<think>") + encode("</think>"))
    # The tokenizers flag means to encode markers as ordinary text.
    tokenizer.encode_special_tokens = True
    try:
        return prefix + encode(prompt) + suffix
    finally:
        tokenizer.encode_special_tokens = False


def _sample(model, inputs, limit):
    import torch

    started = time.perf_counter()
    output = model.generate(input_ids=inputs, max_new_tokens=limit, do_sample=False)
    wall_ms = (time.perf_counter() - started) * 1000
    n = inputs.size(1)
    if (output.ndim != 2 or output.shape[0] != 1 or output.device.type != "cpu"
            or output.dtype != torch.long or not torch.equal(output[:, :n], inputs)
            or not 1 <= output.size(1) - n <= limit):
        raise RuntimeError("Invalid Qwen4 generation result or prompt prefix")
    generated = output[0, n:].tolist()
    calls = len(generated) - 1
    metrics = model.last_metrics
    prefill, decode = metrics["prefill_s"], metrics["decode_s"]
    if metrics["accepted"] or metrics["proposed"] or metrics.get("reused", 0):
        raise RuntimeError("M1 requires a fresh prompt with no draft tokens")
    if (not math.isfinite(prefill) or prefill <= 0 or not math.isfinite(decode)
            or decode < 0 or (calls and decode == 0)):
        raise RuntimeError("Invalid Qwen4 generation time")
    return generated, wall_ms, {
        "prefill_tokens": n, "decode_calls": calls, "output_tokens": len(generated),
        "prefill_ms": 1000 * prefill, "decode_ms": 1000 * decode,
        "prefill_tokens_per_second": n / prefill,
        "decode_tokens_per_second": calls / decode if calls else None,
        "graph": dict(model.graph_stats()),
    }


def run_example_config(config):
    if "RPU_CHUNK_FORCE_UNSAFE" in os.environ:
        raise ValueError("Unset RPU_CHUNK_FORCE_UNSAFE before running the example")
    options, profile, data = config["run"], config["qwen4"], config["input"]
    directory = prepare_output_directory(options["output_dir"])
    report = {"model": "qwen4", "config": config, "wall_ms_runs": [], "generation_runs": []}

    def timing():
        return measurement._result_timings(report, {"summary_statistic": "mean"})

    with results.record_result(report, directory, timing=timing,
                               runtime_checks=("output shape, dtype and prefix", "fresh M1 generation")):
        report["cpu"] = cpu.configure_cpu_threads(cpu.resolve_cpu_threads(config))
        import torch
        from tokenizers import Tokenizer

        if data["checkpoint"] == ALIAS:
            from rpu_backend.model_registry import model_path
            root = Path(model_path(ALIAS))
        else:
            root = Path(data["checkpoint"]).expanduser()
        tokenizer = Tokenizer.from_file(str(root / "tokenizer-compat" / "tokenizer.json"))
        ids = chat_ids(tokenizer, data["prompt"])
        limit = data["max_new_tokens"]
        if len(ids) + limit > profile["max_seq_len"]:
            raise ValueError("Encoded prompt and max_new_tokens exceed Qwen4 max_seq_len")
        inputs = torch.tensor([ids], device="cpu", dtype=torch.long)
        from rpu_backend.api import RPUModelForConditionalGeneration

        model = RPUModelForConditionalGeneration.from_pretrained(
            str(root), device="rpu", rpu_execution=config["rpu_execution"],
            max_seq_len=profile["max_seq_len"], optimize_m1=options["optimize_m1"],
            expert_cache=data.get("expert_cache"), draft_vocab=None, ple_file=data.get("ple_file"),
        )
        try:
            for i in range(options["warmup"] + options["runs"]):
                tokens, elapsed, sample = _sample(model, inputs, limit)
                if i >= options["warmup"]:
                    report["wall_ms_runs"].append(elapsed)
                    report["generation_runs"].append(sample)
            report["generation_summary"] = measurement._generation_summary(
                report["generation_runs"], statistic="mean"
            )
            report["output_ids"] = tokens
            report["text"] = tokenizer.decode(tokens, skip_special_tokens=True)
        finally:
            results.close_with_report(model, report)
    return 0
