"""Benchmark Qwen4 through the public model API, one mode per process.

The 1212 suite uses the da87fe7 short retest in its original order. The fixtures
come from !207 (bffe42fa), task-fixtures.json and decode-fixtures.json, encoded
with ChatTokens (reasoning off). Both warmups use a 48-token budget inferred
from the retest. Its three inventory requests have no published input IDs.

The historical output hashes are for tuned MTP. For M1, use --compare with a
baseline JSON report to check exact output parity. Generate timings cover the
in-process API only. No client streaming or time-to-first-visible-token is measured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import tomllib
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/qwen4/retest_1212.toml"
CONTEXT = 262144
MTP_MODES = ("tuned", "tuned-k256")
MODES = ("m1-baseline", "m1-optimized", *MTP_MODES)


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_cases(suite):
    data = tomllib.loads(FIXTURES.read_text())
    short = data["short"]
    if [c["phase"] for c in short] != ["warmup"] * 2 + ["test"] * 8:
        raise ValueError("Incomplete 1212 short suite")
    for case in short:
        ids = case["input_ids"]
        if len(ids) != case["input"] or digest(ids) != case["input_ids_sha256"]:
            raise ValueError(f"Input mismatch for {case['id']}")
    if suite == "1212":
        return short, data["eos_token_id"]

    # Synthetic length test. Cycle only user bodies, keeping a single instance
    # of the common 16-token header and 7-token assistant transition.
    bodies = [token for c in short[2:] for token in c["input_ids"][16:-7]]
    header, trailer = short[0]["input_ids"][:16], short[0]["input_ids"][-7:]
    length, budget = {"4k": (4096, 1024), "8k": (8192, 384)}[suite]
    cases = []
    for i in range(7):
        offset = (i * 173) % len(bodies)
        body = bodies[offset:] + bodies[:offset]
        body_length = length - len(header) - len(trailer)
        ids = header + (body * math.ceil(body_length / len(body)))[:body_length] + trailer
        cases.append({
            "id": f"synthetic-{suite}-{i}", "phase": "warmup" if i < 2 else "test",
            "input": len(ids), "input_ids_sha256": digest(ids), "input_ids": ids,
            "max_new_tokens": budget,
        })
    return cases, []  # Disable EOS for this fixed-length test.


def measure(model, case, eos, *, save_tokens=False):
    import torch

    ids = case["input_ids"]
    inputs = torch.tensor([ids], dtype=torch.long, device="cpu")
    start = time.perf_counter()
    output = model.generate(
        input_ids=inputs, max_new_tokens=case["max_new_tokens"], eos_token_id=list(eos)
    )
    elapsed = time.perf_counter() - start
    if (output.ndim != 2 or output.size(0) != 1 or output.device.type != "cpu"
            or output.dtype != torch.long or output[0, :len(ids)].tolist() != ids):
        raise ValueError(f"Invalid generate result for {case['id']}")
    tokens = output[0, len(ids):].tolist()
    if not 0 < len(tokens) <= case["max_new_tokens"] or (
        not eos and len(tokens) != case["max_new_tokens"]
    ):
        raise ValueError(f"Invalid output length for {case['id']}")
    metrics = model.last_metrics
    prefill, decode = metrics["prefill_s"], metrics["decode_s"]
    if (not math.isfinite(prefill) or prefill <= 0 or not math.isfinite(decode)
            or decode < 0 or (len(tokens) > 1 and decode == 0)):
        raise ValueError(f"Invalid timings for {case['id']}")
    if metrics.get("reused", 0):
        raise ValueError("Fresh-prompt benchmark cannot use prefix reuse")
    accepted, proposed = metrics["accepted"], metrics["proposed"]
    if not 0 <= accepted <= proposed:
        raise ValueError(f"Invalid draft counts for {case['id']}")
    row = {k: case[k] for k in ("id", "phase", "input", "input_ids_sha256", "max_new_tokens")}
    row.update(
        output=len(tokens), token_ids_sha256=digest(tokens),
        prefill_s=prefill, decode_s=decode, generate_s=elapsed,
        accepted=accepted, proposed=proposed, graph_stats=dict(model.graph_stats()),
    )
    if not row["graph_stats"].get("invariant_ok") or row["graph_stats"].get("recaptures", 0):
        raise RuntimeError(f"Unstable Qwen4 graph cache at {case['id']}")
    if save_tokens:
        row["output_ids"] = tokens
    if "token_ids_sha256" in case:
        row["matches_1212"] = (row["output"] == case["expected_output_tokens"]
                               and row["token_ids_sha256"] == case["token_ids_sha256"])
    return row


def summarize(samples):
    rows = [r for r in samples if r["phase"] == "test"]

    def total(key):
        return sum(r[key] for r in rows)

    intervals = total("output") - len(rows)
    result = {
        "requests": len(rows), "input_tokens": total("input"), "output_tokens": total("output"),
        "decode_intervals": intervals, "prefill_s": total("prefill_s"),
        "decode_s": total("decode_s"), "generate_s": total("generate_s"),
        "prefill_p50_s": statistics.median(r["prefill_s"] for r in rows),
        "prefill_tok_s": total("input") / total("prefill_s"),
        "decode_tok_s": intervals / total("decode_s") if intervals else None,
        "generate_tok_s": total("output") / total("generate_s"),
        "accepted": total("accepted"), "proposed": total("proposed"),
        "acceptance": total("accepted") / total("proposed") if total("proposed") else None,
    }
    rates = [(r["output"] - 1) / r["decode_s"] for r in rows if r["output"] > 1]
    if rates:
        result.update(decode_p50_tok_s=statistics.median(rates), decode_min_tok_s=min(rates),
                      decode_max_tok_s=max(rates))
    if "matches_1212" in rows[0]:
        result["matches_1212"] = sum(r["matches_1212"] for r in rows)
        result["mismatches_1212"] = [r["id"] for r in rows if not r["matches_1212"]]
    return result


def compare(samples, reference):
    tests = [r for r in samples if r["phase"] == "test"]
    prior = [r for r in reference["samples"] if r["phase"] == "test"]
    mismatches = []
    for row, before in zip(tests, prior, strict=True):
        if any(row[k] != before[k] for k in ("id", "input_ids_sha256", "max_new_tokens")):
            raise ValueError(f"Different reference request at {row['id']}")
        if any(row[k] != before[k] for k in ("output", "token_ids_sha256")):
            mismatches.append(row["id"])
    return mismatches


def run(args, cases, eos):
    if "RPU_CHUNK_FORCE_UNSAFE" in os.environ:
        raise ValueError("Unset RPU_CHUNK_FORCE_UNSAFE before benchmarking")
    import torch
    from rpu_backend.api import RPUModelForConditionalGeneration
    from rpu_backend.adapters.qwen4_moe.ngram_embedding import PLE_SHA256, verify_ple

    local_table = {"ple_file": str(args.ple_file)} if args.ple_file else {}
    expert_options = {}
    if args.full_w8:
        expert_options.update(full_w8=True, merge_rows=0)
    elif args.w8_expert_layers:
        expert_options["w8_expert_layers"] = args.w8_expert_layers
    if args.expert_fp8_source is not None:
        expert_options["expert_fp8_source"] = args.expert_fp8_source

    start = time.perf_counter()
    model = RPUModelForConditionalGeneration.from_pretrained(
        str(args.root), device="rpu", max_seq_len=CONTEXT,
        expert_cache=str(args.expert_cache) if args.expert_cache is not None else None,
        draft_vocab=str(args.draft_vocab) if args.mode in MTP_MODES else None,
        optimize_m1=args.mode == "m1-optimized", verify_k256=args.mode == "tuned-k256",
        parallel_ple=args.parallel_ple, guarded_qsa=args.guarded_qsa, compact_top512=args.compact_top512,
        w8_attention_layers=args.w8_attention_layers,
        **expert_options, **local_table,
    )
    try:
        load_s = time.perf_counter() - start
        expert_scale_method = model.expert_scale_method
        verify_s = None
        if args.verify_ple:
            start = time.perf_counter()
            with (args.root / "ple_ngram_fp8.bin").open("rb") as stream:
                verify_ple(stream, json.loads((args.root / "ple_ngram_meta.json").read_text()))
            verify_s = time.perf_counter() - start
        from rpu_backend import _cpp_ext
        digests = getattr(_cpp_ext, "get_runtime_oplib_digests", dict)()
        samples = []
        with torch.inference_mode():
            for case in cases:
                row = measure(model, case, eos, save_tokens=args.save_tokens)
                if (args.guarded_qsa and args.suite == "8k"
                        and not row["graph_stats"].get("guarded_qsa_emissions")):
                    raise RuntimeError("8k benchmark did not reach guarded compact QSA")
                samples.append(row)
                if args.output:
                    progress = {k: v for k, v in row.items() if k != "output_ids"}
                    print(json.dumps(progress, allow_nan=False), file=sys.stderr, flush=True)
    finally:
        model.close()
    return {
        "mode": args.mode, "guarded_qsa": args.guarded_qsa, "compact_top512": args.compact_top512,
        "suite": args.suite, "max_seq_len": CONTEXT,
        "full_w8": args.full_w8, "merge_rows": 0 if args.full_w8 else 512,
        "w8_attention_layers": list(range(3, 40, 4)) if args.full_w8 else sorted(args.w8_attention_layers),
        "w8_expert_layers": list(range(40)) if args.full_w8 else args.w8_expert_layers,
        "expert_fp8_source": args.expert_fp8_source,
        "expert_scale_method": expert_scale_method,
        "torch_version": str(torch.__version__), "threads": torch.get_num_threads(),
        "verify_ple_s": verify_s, "external_ple": bool(local_table), "parallel_ple": args.parallel_ple,
        "verified_ple_sha256": PLE_SHA256 if args.verify_ple or local_table else None,
        "oplib_sha256": digests, "warmup_runs": sum(c["phase"] == "warmup" for c in cases),
        "decode_intervals_per_request": "output_tokens - 1",
        "timing_scope": "in-process generate", "load_s": load_s,
        "eos_token_id": eos, "samples": samples, "summary": summarize(samples),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, help="Converted Qwen4 checkpoint directory")
    parser.add_argument("--expert-cache", type=Path, help="Required when any routed expert layer uses W4")
    parser.add_argument("--mode", choices=MODES, default="m1-baseline")
    parser.add_argument("--draft-vocab", type=Path, help="Required only for tuned MTP")
    parser.add_argument("--suite", choices=("1212", "4k", "8k"), default="1212",
                        help="1212 short retest (2+8), or synthetic 4096+1024 or 8192+384 (2+5)")
    parser.add_argument("--compare", type=Path, help="Check measured output IDs against an earlier report")
    parser.add_argument("--output", type=Path, help="Save per-request timings and hashes to a new JSON file")
    parser.add_argument("--guarded-qsa", action="store_true",
                        help="Use centered QK, split softmax and FP32 PV for compact TP8 m1-optimized decode")
    parser.add_argument("--compact-top512", action="store_true",
                        help="Use two-stage Top512 in compact TP8 m1-optimized decode at positions 8192..65535")
    parser.add_argument("--parallel-ple", action="store_true",
                        help="Share a pool of up to 16 PLE readers for network-backed checkpoints.")
    parser.add_argument("--w8-attention-layers", nargs="+", type=int, action="extend", default=[],
                        help="Use W8 QKV/O at these zero-based full-attention layers in m1-optimized")
    parser.add_argument("--w8-expert-layers", nargs="+", type=int, action="extend", default=[],
                        help="Use W8 routed experts at strictly increasing layers 0..39 in m1-optimized")
    parser.add_argument("--expert-fp8-source", metavar="DIR",
                        help="Original FP8 directory required with --w8-expert-layers or --full-w8")
    parser.add_argument("--full-w8", action="store_true",
                        help="Use the W8 stack, experts and head in m1-optimized with unmerged prefill")
    ple = parser.add_mutually_exclusive_group()
    ple.add_argument("--ple-file", type=Path,
                     help="Use a byte-identical local PLE copy. Its mandatory checksum is included in loading.")
    ple.add_argument("--verify-ple", action="store_true",
                        help="Hash the full PLE file after loading and before warmup. Report this time separately.")
    parser.add_argument("--save-tokens", action="store_true",
                        help="Include generated token IDs in the JSON for answer checks and divergence analysis")
    parser.add_argument("--check-fixtures", action="store_true", help="Check inputs without loading a model")
    args = parser.parse_args(argv)
    for option, enabled in (("--guarded-qsa", args.guarded_qsa), ("--compact-top512", args.compact_top512)):
        if enabled and (args.mode != "m1-optimized" or args.draft_vocab is not None):
            parser.error(f"{option} requires m1-optimized without --draft-vocab")
    layers = args.w8_attention_layers
    if layers and (args.mode != "m1-optimized" or len(set(layers)) != len(layers)
                   or any(i not in range(3, 40, 4) for i in layers)):
        parser.error("--w8-attention-layers needs distinct indices 3, 7, ..., 39 with m1-optimized")
    experts = args.w8_expert_layers
    if any(not 0 <= i < 40 for i in experts) or experts != sorted(set(experts)):
        parser.error("--w8-expert-layers needs strictly increasing indices 0..39")
    if args.full_w8 and (layers or experts):
        parser.error("--full-w8 cannot be combined with either layer override")
    if (args.full_w8 or experts) and (args.mode != "m1-optimized" or args.draft_vocab is not None):
        parser.error("--full-w8 and --w8-expert-layers require m1-optimized without --draft-vocab")
    if args.expert_fp8_source is not None and not args.expert_fp8_source.strip():
        parser.error("--expert-fp8-source must be a nonempty directory path")
    if (args.full_w8 or bool(experts)) != (args.expert_fp8_source is not None):
        parser.error("supply --expert-fp8-source together with --w8-expert-layers or --full-w8")
    cases, eos = load_cases(args.suite)
    if args.check_fixtures:
        print(json.dumps({"suite": args.suite, "warmups": sum(c["phase"] == "warmup" for c in cases),
                          "test_input_lengths": [c["input"] for c in cases if c["phase"] == "test"]}))
        return 0
    if not args.root:
        parser.error("--root is required")
    if not args.expert_cache and not args.full_w8 and len(experts) < 40:
        parser.error("--expert-cache is required when any routed expert layer uses W4")
    if bool(args.draft_vocab) != (args.mode in MTP_MODES):
        parser.error("--draft-vocab is required only for tuned and tuned-k256")
    if args.mode == "tuned-k256" and not args.compare:
        parser.error("provide an M1 report to check tuned-k256 with --compare")
    if args.output and args.output.exists():
        parser.error("--output must name a new file")
    reference = json.loads(args.compare.read_text()) if args.compare else None
    if args.mode == "tuned-k256" and reference.get("mode") not in ("m1-baseline", "m1-optimized"):
        parser.error("tuned-k256 needs a pure M1 comparison")
    result = run(args, cases, eos)
    summary = result["summary"]
    if reference is not None:
        summary["comparison_mismatches"] = compare(result["samples"], reference)
    if args.output:
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(summary if args.output else result, indent=2, allow_nan=False))
    return int(bool(summary.get("comparison_mismatches")) or
               (args.mode == "tuned" and bool(summary.get("mismatches_1212"))))


if __name__ == "__main__":
    raise SystemExit(main())
