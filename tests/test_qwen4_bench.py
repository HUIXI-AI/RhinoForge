"""Host tests for the Qwen4 in-process benchmark and the frozen 1212 inputs."""

import hashlib
import json
import sys
import tomllib
from types import SimpleNamespace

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


def test_synthetic_cases_have_fixed_lengths_and_no_embedded_chat_tokens():
    cases, eos = bench.load_cases("4k")
    assert not eos
    assert [c["phase"] for c in cases] == ["warmup"] * 2 + ["test"] * 5
    assert len({c["input_ids_sha256"] for c in cases}) == len(cases)
    for case in cases:
        assert len(case["input_ids"]) == case["input"] == 4096
        assert case["max_new_tokens"] == 1024
        assert max(case["input_ids"][16:-7]) < 248044
        assert "token_ids_sha256" not in case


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

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    api = SimpleNamespace(RPUModelForConditionalGeneration=loader)
    monkeypatch.setitem(sys.modules, "rpu_backend.api", api)
    return instance


@pytest.mark.parametrize("mode", bench.MODES)
def test_run_public_api_and_report_hash_mismatches(tmp_path, model, mode):
    out = tmp_path / "report.json"
    argv = ["--mode", mode, "--root", "model", "--expert-cache", "cache", "--output", str(out)]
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
    })
    report = json.loads(out.read_text())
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
