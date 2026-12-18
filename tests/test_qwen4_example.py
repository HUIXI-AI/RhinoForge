"""Offline Qwen4 example validation and public generation entry wiring."""

import contextlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from examples.common import cli, config, logging
from examples.internal.qwen4 import runner


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/internal/qwen4/m1.toml"


def test_example_checks_without_site_packages_or_model(tmp_path):
    checked = subprocess.run(
        [sys.executable, "-B", "-S", str(ROOT / "examples/run.py"), "--config", str(CONFIG),
         "--model", str(tmp_path / "missing"), "--check-config"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "configuration OK" in checked.stdout and "internal Qwen4 M1" in checked.stdout
    bound = config.load_config(CONFIG)
    assert bound["input"]["checkpoint"] == "qwen4-35b-a3b-rtn-g128"
    assert bound["run"]["optimize_m1"] is False


@pytest.mark.parametrize("table,key,value,reason", [
    ("rpu_execution", "model", {"num_cores": 4}, "TP8"),
    ("input", "max_new_tokens", 262144, "max_new_tokens"),
    ("input", "max_new_tokens", True, "max_new_tokens"),
    ("input", "prompt", "", "prompt"),
    ("input", "ple_file", "", "ple_file"),
    ("input", "images", ["photo.png"], "input"),
    ("input", "draft_vocab", "/path/to/vocab", "input"),
    ("run", "runs", 0, "runs"),
    ("input", "checkpoint", "qwen3-0.6b", "qwen4-35b-a3b"),
])
def test_rejects_unsupported_options(table, key, value, reason):
    from examples.internal.qwen4.targets import validate_dedicated
    bound = config.load_config(CONFIG)
    bound[table][key] = value
    with pytest.raises(ValueError, match=reason):
        validate_dedicated(bound)


class Tokens:
    encode_special_tokens = False

    @classmethod
    def from_file(cls, path):
        assert path.endswith("/tokenizer-compat/tokenizer.json")
        return cls()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text == "<|image_pad|>":
            assert self.encode_special_tokens
            return SimpleNamespace(ids=[23, 24])
        assert not self.encode_special_tokens
        return SimpleNamespace(ids=[77])

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens and ids == [45, 248046]
        return "answer"


@pytest.mark.parametrize("failed", [False, True])
def test_cli_calls_m1_and_closes_on_success_or_failure(tmp_path, monkeypatch, failed):
    import torch

    calls = []

    class Model:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(tmp_path)
            assert kwargs == dict(device="rpu", rpu_execution={"model": {"num_cores": 8}},
                                  max_seq_len=262144, optimize_m1=True,
                                  expert_cache=str(tmp_path / "cache"), draft_vocab=None,
                                  ple_file=str(tmp_path / "ple.bin"))
            return cls()

        def generate(self, *, input_ids, max_new_tokens, do_sample):
            assert input_ids.device.type == "cpu" and input_ids.dtype == torch.long
            assert input_ids.tolist() == [[77] * 4 + [23, 24] + [77] * 4]
            assert max_new_tokens == 256 and do_sample is False
            calls.append("generate")
            if failed:
                raise RuntimeError("test failure")
            self.last_metrics = dict(accepted=0, proposed=0, prefill_s=0.25, decode_s=0.125)
            return torch.cat([input_ids, torch.tensor([[45, 248046]])], dim=1)

        def graph_stats(self):
            return {"entries": 1, "replays": len(calls) - 1}

        def close(self):
            calls.append("close")

    monkeypatch.delenv("RPU_CHUNK_FORCE_UNSAFE", raising=False)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Tokens))
    monkeypatch.setitem(sys.modules, "rpu_backend.api", SimpleNamespace(RPUModelForConditionalGeneration=Model))
    monkeypatch.setattr(logging, "logging_session", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(runner.cpu, "configure_cpu_threads", lambda n: {"threads": n})
    monkeypatch.setattr(runner.measurement, "_provenance", lambda config: {})
    folder = tmp_path / "output"
    bound = config.load_config(CONFIG)
    bound["input"].update(expert_cache=str(tmp_path / "cache"), ple_file=str(tmp_path / "ple.bin"),
                          prompt="<|image_pad|>")
    bound["run"].update(optimize_m1=True, output_dir=str(folder))
    monkeypatch.setattr(cli, "load_config", lambda path: bound)
    args = ["--config", str(CONFIG), "--model", str(tmp_path)]
    if failed:
        with pytest.raises(RuntimeError, match="test failure"):
            cli.main(args)
    else:
        assert cli.main(args) == 0
    report = json.loads((folder / "report.json").read_text())
    assert calls == ["generate"] * (1 if failed else 7) + ["close"]
    if failed:
        assert report["execution"]["status"] == "FAILED"
    else:
        assert len(report["generation_runs"]) == 5
        assert report["generation_summary"]["decode_tokens_per_second"] == 8
        assert report["text"] == "answer"
        assert report["validation"]["task"]["status"] == "NOT_EVALUATED"
