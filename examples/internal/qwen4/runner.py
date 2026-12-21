"""Qwen4 single-turn text generation with the Qwen4 chat template."""

import math
import os
import time

from examples.common import cpu, measurement, results
from pathlib import Path
from .targets import ALIAS
from examples.common.logging import prepare_output_directory
from .targets import M1_SWITCHES


def chat_ids(tokenizer, prompt, *, reasoning_effort="off"):
    """Render a single user turn, recognizing special tokens only in the delimiters."""
    if reasoning_effort not in ("off", "low", "high", "xhigh"):
        raise ValueError("Unsupported Qwen4 reasoning_effort")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = (encode("<|im_start|>system\n") + encode(f"Reasoning effort is set to {reasoning_effort}.")
              + encode("<|im_end|>\n") + encode("<|im_start|>user\n"))
    suffix = (encode("<|im_end|>\n") + encode("<|im_start|>assistant\n")
              + encode("<think>"))
    if reasoning_effort == "off":
        suffix += encode("</think>")
    # The tokenizers flag means to encode markers as ordinary text.
    tokenizer.encode_special_tokens = True
    try:
        return prefix + encode(prompt) + suffix
    finally:
        tokenizer.encode_special_tokens = False


def final_answer(tokenizer, tokens, reasoning_effort):
    """Expose only the answer after the thinking delimiter, even on truncation."""
    if reasoning_effort != "off":
        end = tokenizer.token_to_id("</think>")
        if end is None:
            raise ValueError("Qwen4 tokenizer lacks the closing thinking delimiter")
        if end not in tokens:
            return [], False
        tokens = tokens[tokens.index(end) + 1:]
    return tokens, True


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


def _bind_combined_m1(model, *, top8_addr, kv_columns, kv_read_four=False, gdn_resident=False,
                      joined_stack=False, compact_index=False, index_prefetch=False, parallel_scan=False,
                      compare_select=False, owner_sum=False,
                      hc_send=False, shared_mlp=False, route_network=False, direct_v=False, serial_ple=False,
                      short_full_index=False, initial_gdn=False):
    """Bind the installed instance once. The caller closes it on any rejection."""
    p = model._profile
    if (not p.optimize_m1 or not p.compact_top512 or p.mtp or p.verify_k256 or p.parallel_ple
            or p.guarded_qsa or p.full_w8 or p.w8_expert_layers
            or tuple(p.w8_attention_layers) != tuple(range(3, 40, 4))):
        raise ValueError("installed profile is incompatible with combined_m1")
    if ((gdn_resident and not (top8_addr and kv_columns))
            or ((compact_index or joined_stack) and not gdn_resident)
            or ((index_prefetch or owner_sum) and not joined_stack)
            or ((hc_send or shared_mlp or route_network) and not owner_sum)
            or (direct_v and not (joined_stack and kv_read_four))
            or (parallel_scan and not compact_index)
            or ((short_full_index or initial_gdn)
                and not (parallel_scan and index_prefetch and direct_v and compare_select and hc_send))):
        raise ValueError("incomplete combined_m1 graph dependencies")
    graph = model._engine.model.w.graph
    if graph.try_bind_fixed22() is not True:
        raise RuntimeError("combined_m1 requires fixed W4 expert zero tables")
    if graph.try_bind_long23(3) is not True:
        raise RuntimeError("combined_m1 requires both long Top512 passes")
    if top8_addr and graph.try_bind_top8_addr() is not True:
        raise RuntimeError("combined_m1 requires indexed Top8 addressing")

    def require(name, *args):
        bind = getattr(graph, name, None)
        if not callable(bind) or bind(*args) is not True:
            raise RuntimeError(f"combined_m1 failed to bind {name}")

    if compare_select:
        require("try_bind_compare27")
    if compact_index:
        require("try_bind_a2_checked24", 2)
    if kv_columns:
        bind = getattr(graph, "try_bind_columns25", None)
        if not callable(bind) or bind() is not True:
            raise RuntimeError("combined_m1 could not bind the requested kv_columns programs")
    if kv_read_four:
        bind = getattr(graph, "try_bind_four26", None)
        if not kv_columns or not callable(bind) or bind() is not True:
            raise RuntimeError("combined_m1 could not bind the requested kv_read_four program")
    if compact_index:
        require("try_bind_direct26")
    if gdn_resident:
        require("try_bind_split_prefetch26")
        require("try_bind_resident27", True)
    if compact_index:
        require("try_bind_index27")
    if parallel_scan:
        require("try_bind_parallel_scan27")
    if joined_stack:
        require("try_bind_joined27")
    if index_prefetch:
        require("try_bind_stream27" if compact_index else "try_bind_full27")
    if owner_sum:
        require("try_bind_owner_sum27")
    if hc_send:
        require("try_bind_hc_send27")
    if shared_mlp:
        require("try_bind_shared27")
    if route_network:
        require("try_bind_route27")
    if direct_v:
        require("try_bind_direct_v27")
    if short_full_index:
        require("try_bind_short_full_index")
    if initial_gdn:
        require("try_bind_initial_gdn")
    if serial_ple:
        from rpu_backend.adapters.qwen4_moe.native_session import NativeDecoder

        # Share the verified mapping and installed graph. Keep the prefill
        # reader unchanged. The model owns the new session until close().
        engine = model._engine
        engine.decode_session = NativeDecoder(engine, False, optimize_m1=True, serial_ple=True)
        engine.model.w.release_sources()


def _private_counters(model, compact_index):
    graph = model._engine.model.w.graph
    graphs, steps, loads, stores, updates, mask_bytes, held = graph.resident_stats27()
    if held:
        raise RuntimeError("combined_m1 leaked persistent SPM after generation")
    counters = dict(graphs=graphs, steps=steps, loads=loads, stores=stores,
                    incremental_groups=updates, mask_bytes=mask_bytes)
    if compact_index:
        mode, groups, accepted, scans, fresh, hits, dirty = graph.a2_stats24()
        counters["index"] = dict(mode=mode, groups=groups, accepted=accepted, scans=scans,
                                 fresh=fresh, hits=hits, dirty=dirty)
    return counters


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
        effort = data.get("reasoning_effort", "off")
        ids = chat_ids(tokenizer, data["prompt"], reasoning_effort=effort)
        limit = data["max_new_tokens"]
        if len(ids) + limit > profile["max_seq_len"]:
            raise ValueError("Encoded prompt and max_new_tokens exceed Qwen4 max_seq_len")
        inputs = torch.tensor([ids], device="cpu", dtype=torch.long)
        from rpu_backend.api import RPUModelForConditionalGeneration

        report["guarded_qsa"] = options.get("guarded_qsa", False)
        report["compact_top512"] = options.get("compact_top512", False)
        expert_options = {}
        if profile.get("full_w8", False) is not False:
            expert_options["full_w8"] = profile["full_w8"]
        if profile.get("w8_expert_layers", []) != []:
            expert_options["w8_expert_layers"] = profile["w8_expert_layers"]
        if "expert_fp8_source" in data:
            expert_options["expert_fp8_source"] = data["expert_fp8_source"]
        model = RPUModelForConditionalGeneration.from_pretrained(
            str(root), device="rpu", rpu_execution=config["rpu_execution"],
            max_seq_len=profile["max_seq_len"], optimize_m1=options["optimize_m1"],
            expert_cache=data.get("expert_cache"), draft_vocab=None, ple_file=data.get("ple_file"),
            parallel_ple=data.get("parallel_ple", False), guarded_qsa=report["guarded_qsa"],
            compact_top512=report["compact_top512"],
            w8_attention_layers=profile.get("w8_attention_layers", []), **expert_options,
        )
        try:
            report.update(dict.fromkeys(("combined_m1", *M1_SWITCHES), False))
            if options.get("combined_m1", False):
                requested = {name: options.get(name, False) for name in M1_SWITCHES}
                _bind_combined_m1(model, **requested)
                report.update(combined_m1=True, **requested)
            report["expert_scale_method"] = model.expert_scale_method
            for i in range(options["warmup"] + options["runs"]):
                tokens, elapsed, sample = _sample(model, inputs, limit)
                if i >= options["warmup"]:
                    report["wall_ms_runs"].append(elapsed)
                    report["generation_runs"].append(sample)
            if report["gdn_resident"]:
                report["private_m1_totals"] = _private_counters(model, report["compact_index"])
            report["generation_summary"] = measurement._generation_summary(
                report["generation_runs"], statistic="mean"
            )
            answer, ready = final_answer(tokenizer, tokens, effort)
            report["output_ids"] = answer
            report["text"] = tokenizer.decode(answer, skip_special_tokens=True)
            report["reasoning_effort"] = effort
            report["reasoning_complete"] = ready
            report["reasoning_tokens"] = len(tokens) - len(answer)
        finally:
            results.close_with_report(model, report)
    return 0
