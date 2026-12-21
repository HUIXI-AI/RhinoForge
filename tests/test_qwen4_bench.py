"""Host tests for the Qwen4 in-process benchmark and the frozen 1212 inputs."""

import hashlib
import json
import tomllib

import pytest
import torch

from scripts.perf import qwen4_bench as bench


def test_short_retest_matches_1212_ledger():
    cases, eos = bench.load_cases("1212")
    assert eos == [248046, 248044]
    assert [c["phase"] for c in cases] == ["warmup"] * 2 + ["test"] * 8
    assert [c["input"] for c in cases] == [81, 73, 49, 75, 104, 355, 258, 168, 113, 80]
    assert [c["max_new_tokens"] for c in cases] == [
        48, 48, 256, 768, 768, 512, 1024, 1024, 768, 768,
    ]
    assert sum(c["expected_output_tokens"] for c in cases[2:]) == 1815
    # Ordered da87fe7 short rows in the original CSV, including both warmups.
    signature = [(c["id"], c["input_ids_sha256"], c["token_ids_sha256"]) for c in cases]
    assert bench.digest(signature) == "508dc213489f7dbcf03150f85e335e5cfcb9a1eafb96c149847669156e34d95e"
    inventory = tomllib.loads(bench.FIXTURES.read_text())["inventory_digests_only"]
    assert [c["input"] for c in inventory] == [663, 663, 662]
    assert all("input_ids" not in c for c in inventory)


@pytest.mark.parametrize("suite,length,budget", [("4k", 4096, 1024), ("8k", 8192, 384)])
def test_synthetic_cases_have_fixed_lengths_and_no_embedded_chat_tokens(suite, length, budget):
    cases, eos = bench.load_cases(suite)
    assert not eos
    assert [c["phase"] for c in cases] == ["warmup"] * 2 + ["test"] * 5
    assert len({c["input_ids_sha256"] for c in cases}) == len(cases)
    for case in cases:
        assert len(case["input_ids"]) == case["input"] == length
        assert case["max_new_tokens"] == budget
        assert max(case["input_ids"][16:-7]) < 248044
        assert "token_ids_sha256" not in case


def test_guarded_8k_needs_actual_graph_emission(tmp_path, model):
    path = tmp_path / "guarded.json"
    args = ["--mode", "m1-optimized", "--suite", "8k", "--guarded-qsa", "--root", "model",
            "--expert-cache", "cache", "--output", str(path)]
    with pytest.raises(RuntimeError, match="did not reach"):
        bench.main(args)
    assert model.closed and not path.exists()
    model.graph_stats = lambda: {"invariant_ok": 1, "guarded_qsa_emissions": 10}
    assert bench.main(args) == 0
    result = json.loads(path.read_text())
    assert result["summary"]["decode_intervals"] == 5 * 383
    assert result["samples"][-1]["graph_stats"]["guarded_qsa_emissions"] == 10


def test_summary_uses_measured_tokens_and_post_first_intervals():
    common = dict(phase="test", input=6, proposed=4, accepted=3)
    first = dict(common, output=4, prefill_s=0.5, decode_s=1, generate_s=2)
    second = dict(common, output=8, prefill_s=1, decode_s=4, generate_s=6)
    result = bench.summarize([{"phase": "warmup"}, first, second])
    assert result["requests"] == 2
    assert result["decode_intervals"] == 10
    assert result["decode_tok_s"] == 2
    assert result["prefill_tok_s"] == 8
    assert result["generate_tok_s"] == 1.5
    assert result["acceptance"] == 0.75
    one = bench.summarize([dict(first, output=1, decode_s=0, accepted=0, proposed=0)])
    assert one["decode_tok_s"] is None
    assert one["acceptance"] is None


class FakeModel:
    expert_scale_method = "absmax"

    def __init__(self):
        self.calls = 0
        self.closed = False
        self.last_metrics = dict(prefill_s=0.5, decode_s=1, accepted=0, proposed=0)

    def generate(self, *, input_ids, max_new_tokens, eos_token_id):
        assert input_ids.dtype == torch.long and input_ids.device.type == "cpu"
        assert input_ids.ndim == 2 and input_ids.size(0) == 1
        self.calls += 1
        suffix = [5, eos_token_id[0]] if eos_token_id else [5] * max_new_tokens
        return torch.cat([input_ids, torch.tensor([suffix])], dim=1)

    def graph_stats(self):
        return {"entries": 1, "replays": self.calls - 1, "invariant_ok": 1}

    def close(self):
        self.closed = True


@pytest.fixture
def model(monkeypatch):
    monkeypatch.delenv("RPU_CHUNK_FORCE_UNSAFE", raising=False)
    instance = FakeModel()

    def from_pretrained(root, **kwargs):
        instance.load = (root, kwargs)
        return instance

    from rpu_backend.api import RPUModelForConditionalGeneration
    monkeypatch.setattr(RPUModelForConditionalGeneration, "from_pretrained", staticmethod(from_pretrained))
    return instance


@pytest.mark.parametrize("mode", [m for m in bench.MODES if m != "m1-optimized"])
@pytest.mark.parametrize("option", ["--guarded-qsa", "--compact-top512"])
def test_compact_options_require_optimized_greedy_mode(mode, option):
    with pytest.raises(SystemExit):
        bench.main(["--mode", mode, option, "--check-fixtures"])


def test_compact_top512_without_guarded_qsa(tmp_path, model):
    path = tmp_path / "compact.json"
    argv = ["--mode", "m1-optimized", "--suite", "8k", "--compact-top512"]
    with pytest.raises(SystemExit):
        bench.main([*argv, "--draft-vocab", "unused", "--check-fixtures"])
    assert bench.main([*argv, "--root", "model", "--expert-cache", "cache", "--output", str(path)]) == 0
    assert model.load[1]["compact_top512"] is True and model.load[1]["guarded_qsa"] is False
    report = json.loads(path.read_text())
    assert report["compact_top512"] is True and report["guarded_qsa"] is False


@pytest.mark.parametrize("mode", bench.MODES)
def test_run_public_api_and_report_hash_mismatches(tmp_path, model, mode):
    out = tmp_path / "report.json"
    argv = ["--mode", mode, "--root", "model", "--expert-cache", "cache", "--output", str(out)]
    if mode == "m1-optimized":
        argv += ["--guarded-qsa", "--parallel-ple", "--w8-attention-layers", "39", "3"]
    if mode == "tuned-k256":
        ref = tmp_path / "m1.json"
        cases, eos = bench.load_cases("1212")
        ref.write_text(json.dumps({"mode": "m1-baseline", "samples": [
            bench.measure(FakeModel(), case, eos) for case in cases
        ]}))
        argv += ["--compare", str(ref)]
    if mode in bench.MTP_MODES:
        argv += ["--draft-vocab", "vocab"]
    assert bench.main(argv) == int(mode == "tuned")
    assert model.calls == 10 and model.closed
    assert model.load == ("model", {
        "device": "rpu", "max_seq_len": 262144, "expert_cache": "cache",
        "draft_vocab": "vocab" if mode in bench.MTP_MODES else None,
        "optimize_m1": mode == "m1-optimized", "verify_k256": mode == "tuned-k256",
        "guarded_qsa": mode == "m1-optimized", "parallel_ple": mode == "m1-optimized",
        "compact_top512": False,
        "w8_attention_layers": [39, 3] if mode == "m1-optimized" else [],
    })
    report = json.loads(out.read_text())
    assert report["w8_attention_layers"] == ([3, 39] if mode == "m1-optimized" else [])
    assert report["w8_expert_layers"] == [] and report["expert_fp8_source"] is None
    assert report["full_w8"] is False and report["merge_rows"] == 512
    assert report["expert_scale_method"] == "absmax"
    assert report["guarded_qsa"] == (mode == "m1-optimized")
    assert report["compact_top512"] is False
    assert report["parallel_ple"] == (mode == "m1-optimized")
    assert report["timing_scope"] == "in-process generate"
    assert report["summary"]["matches_1212"] == 0
    assert report["summary"]["output_tokens"] == 16
    assert report["samples"][-1]["graph_stats"]["replays"] == 9
    assert report["samples"][0]["token_ids_sha256"] == bench.digest([5, 248046])
    other = json.loads(out.read_text())
    assert bench.compare(report["samples"], other) == []
    other["samples"][2]["token_ids_sha256"] = "different"
    assert bench.compare(report["samples"], other) == ["zh-explain"]
    other["samples"][2]["input_ids_sha256"] = "different"
    with pytest.raises(ValueError, match="Different reference"):
        bench.compare(report["samples"], other)


@pytest.mark.parametrize("mode,layers", [
    ("m1-baseline", ["3"]), ("tuned", ["3"]), ("m1-optimized", ["4"]), ("m1-optimized", ["3", "3"]),
])
def test_invalid_attention_layers(mode, layers):
    with pytest.raises(SystemExit):
        bench.main(["--check-fixtures", "--mode", mode, "--w8-attention-layers", *layers])


@pytest.mark.parametrize("layers,full", [([0, 39], False), (list(range(40)), False), ([], True)])
def test_expert_loading_and_effective_precision(tmp_path, model, layers, full):
    path = tmp_path / "report.json"
    argv = ["--mode", "m1-optimized", "--root", "model",
            "--expert-fp8-source", "fp8", "--output", str(path)]
    if full:
        argv.append("--full-w8")
    else:
        argv += ["--w8-attention-layers", "39", "3", "--w8-expert-layers", *map(str, layers)]
    if full or len(layers) == 40:
        model.expert_scale_method = "w8_per_output"
    else:
        argv += ["--expert-cache", "cache"]
    assert bench.main(argv) == 0
    assert model.closed
    _, options = model.load
    assert options["expert_cache"] == (None if full or len(layers) == 40 else "cache")
    assert options["expert_fp8_source"] == "fp8" and options["optimize_m1"] is True
    assert options.get("full_w8", False) is full
    assert options.get("w8_expert_layers", []) == layers
    assert options["w8_attention_layers"] == ([] if full else [39, 3])
    report = json.loads(path.read_text())
    assert report["expert_fp8_source"] == "fp8"
    assert report["expert_scale_method"] == model.expert_scale_method
    assert report["full_w8"] is full
    assert report["merge_rows"] == options.get("merge_rows", 512) == (0 if full else 512)
    assert report["w8_expert_layers"] == (list(range(40)) if full else layers)
    assert report["w8_attention_layers"] == (list(range(3, 40, 4)) if full else [3, 39])


@pytest.mark.parametrize("argv", [
    ["--full-w8"], ["--expert-fp8-source", "fp8"], ["--w8-expert-layers", "0"],
    ["--expert-fp8-source", "  ", "--full-w8"],
    ["--expert-fp8-source", "fp8", "--full-w8", "--w8-expert-layers", "0"],
    ["--expert-fp8-source", "fp8", "--full-w8", "--w8-attention-layers", "3"],
    ["--expert-fp8-source", "fp8", "--full-w8", "--draft-vocab", "draft"],
    ["--expert-fp8-source", "fp8", "--w8-expert-layers", "1", "--w8-expert-layers", "1"],
    ["--expert-fp8-source", "fp8", "--full-w"],
    *[["--expert-fp8-source", "fp8", "--w8-expert-layers", *layers]
      for layers in ([], ["1", "0"], ["-1"], ["40"], ["0", "0"], ["true"], ["1.0"])],
])
def test_invalid_expert_options_before_loading(argv):
    with pytest.raises(SystemExit):
        bench.main(["--check-fixtures", "--mode", "m1-optimized", *argv])


@pytest.mark.parametrize("mode", ["m1-baseline", *bench.MTP_MODES])
@pytest.mark.parametrize("flags", [["--full-w8"], ["--w8-expert-layers", "0"]])
def test_w8_experts_require_optimized_greedy(mode, flags):
    with pytest.raises(SystemExit):
        bench.main(["--check-fixtures", "--mode", mode, "--expert-fp8-source", "fp8", *flags])


@pytest.mark.parametrize("flags", [[], ["--mode", "m1-optimized", "--expert-fp8-source", "fp8",
                                        "--w8-expert-layers", *map(str, range(39))]])
def test_remaining_w4_expert_layers_require_a_cache(flags, model):
    with pytest.raises(SystemExit):
        bench.main(["--root", "model", *flags])
    assert not hasattr(model, "load")


def test_digest_includes_final_eos_and_excludes_prompt():
    cases, eos = bench.load_cases("1212")
    case = dict(cases[2], expected_output_tokens=2, token_ids_sha256=bench.digest([5, eos[0]]))
    row = bench.measure(FakeModel(), case, eos)
    assert row["matches_1212"] is True
    assert "output_ids" not in row
    saved = bench.measure(FakeModel(), case, eos, save_tokens=True)
    assert saved.pop("output_ids") == [5, eos[0]]
    assert saved["token_ids_sha256"] == row["token_ids_sha256"]
    assert not bench.measure(FakeModel(), dict(case, expected_output_tokens=3), eos)["matches_1212"]


def test_bad_metrics_never_leave_a_live_model(model):
    model.last_metrics["decode_s"] = float("nan")
    with pytest.raises(ValueError, match="timings"):
        bench.main(["--root", "model", "--expert-cache", "cache"])
    assert model.closed


def test_no_device_when_unsafe_or_missing_tuned_vocabulary(model, monkeypatch):
    argv = ["--root", "model", "--expert-cache", "cache"]
    with pytest.raises(SystemExit):
        bench.main(argv + ["--mode", "tuned"])
    with pytest.raises(SystemExit):
        bench.main(argv + ["--mode", "tuned-k256", "--draft-vocab", "vocab"])
    monkeypatch.setenv("RPU_CHUNK_FORCE_UNSAFE", "0")
    with pytest.raises(ValueError, match="RPU_CHUNK_FORCE_UNSAFE"):
        bench.main(argv)
    assert not hasattr(model, "load")


def test_invalid_graph_stats_rejected():
    cases, eos = bench.load_cases("1212")
    model = FakeModel()
    model.graph_stats = lambda: {"invariant_ok": 1, "recaptures": 1}
    with pytest.raises(RuntimeError, match="Unstable"):
        bench.measure(model, cases[0], eos)


def test_verify_ple_checks_metadata_and_bytes_before_warmup(model, tmp_path, monkeypatch):
    from rpu_backend.adapters.qwen4_moe import ngram_embedding
    data = b"reference table"
    checksum = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(ngram_embedding, "PLE_SHA256", checksum)
    table = tmp_path / "ple_ngram_fp8.bin"
    meta = tmp_path / "ple_ngram_meta.json"
    table.write_bytes(data)
    meta.write_text(json.dumps({"sha256": "wrong"}))
    with pytest.raises(ValueError, match="PLE metadata"):
        with table.open("rb") as f:
            ngram_embedding.verify_ple(f, json.loads(meta.read_text()))
    meta.write_text(json.dumps({"sha256": checksum}))
    table.write_bytes(data)
    with table.open("rb") as f:
        ngram_embedding.verify_ple(f, json.loads(meta.read_text()))
        assert f.tell() == 0
    table.write_bytes(b"corrupt table")
    with pytest.raises(ValueError, match="PLE table"):
        bench.main(["--root", str(tmp_path), "--expert-cache", "cache", "--verify-ple"])
    assert not model.calls and model.closed
