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


def configured(path, *, cores=None, assignments=(), checkpoint=None):
    import tomllib
    from examples.internal.qwen4.targets import validate_dedicated
    bound = tomllib.loads(path.read_text())
    if cores is not None:
        bound["rpu_execution"]["model"]["num_cores"] = cores
    if checkpoint is not None:
        bound["input"]["checkpoint"] = checkpoint
    for assignment in assignments:
        key, value = assignment.split("=", 1)
        try:
            value = tomllib.loads("value=" + value)["value"]
        except tomllib.TOMLDecodeError:
            pass
        table, field = key.split(".", 1)
        bound[table][field] = value
    validate_dedicated(bound)
    return bound


def check_cell(path, **kwargs):
    try:
        configured(path, **kwargs)
    except ValueError as exc:
        return str(exc)
    return None


def run_cli(args, monkeypatch):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--set", action="append", default=[])
    options = parser.parse_args(args)
    bound = configured(options.config, assignments=options.set, checkpoint=options.checkpoint)
    monkeypatch.setattr(cli, "load_config", lambda path: bound)
    return cli.main(["--config", str(options.config)])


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
    assert bound["run"]["guarded_qsa"] is False
    assert bound["run"]["compact_top512"] is False
    assert bound["run"]["combined_m1"] is False
    assert bound["run"]["top8_addr"] is False
    assert bound["run"]["kv_columns"] is False
    assert bound["run"]["kv_read_four"] is False
    assert check_cell(CONFIG, assignments=["run.optimize_m1=true", "run.compact_top512=true"]) is None
    assert bound["qwen4"]["w8_attention_layers"] == []
    assert bound["qwen4"]["w8_expert_layers"] == [] and bound["qwen4"]["full_w8"] is False
    assert "expert_fp8_source" not in bound["input"]
    assert check_cell(CONFIG, cores=8, assignments=["input.expert_cache=/path/to/experts"]) is None


@pytest.mark.parametrize("option,reason", [
    ({"cores": 4}, "TP8"),
    ({"cores": 6}, "TP8"),
    ({"assignments": ["input.max_new_tokens=262144"]}, "max_new_tokens"),
    ({"assignments": ["input.max_new_tokens=true"]}, "max_new_tokens"),
    ({"assignments": ['input.prompt=""']}, "prompt"),
    ({"assignments": ['input.ple_file=""']}, "ple_file"),
    ({"assignments": ["input.parallel_ple=1"]}, "parallel_ple"),
    ({"assignments": ["run.guarded_qsa=true"]}, "guarded_qsa"),
    ({"assignments": ["run.combined_m1=true"]}, "combined_m1"),
    ({"assignments": ["run.optimize_m1=true", "run.top8_addr=true"]}, "top8_addr"),
    ({"assignments": ["run.optimize_m1=true", "run.top8_addr=1"]}, "top8_addr"),
    ({"assignments": ["run.kv_columns=true"]}, "kv_columns"),
    ({"assignments": ["run.optimize_m1=true", "run.kv_columns=true"]}, "kv_columns"),
    ({"assignments": ["run.optimize_m1=true", "run.kv_columns=1"]}, "kv_columns"),
    ({"assignments": ["run.kv_read_four=true"]}, "kv_read_four"),
    ({"assignments": ["run.optimize_m1=true", "run.kv_read_four=true"]}, "kv_read_four"),
    ({"assignments": ["run.optimize_m1=true", "run.kv_read_four=1"]}, "kv_read_four"),
    ({"assignments": ["run.optimize_m1=true", "run.combined_m1=1"]}, "combined_m1"),
    ({"assignments": ["run.compact_top512=true"]}, "compact_top512"),
    ({"assignments": ["run.optimize_m1=true", "run.compact_top512=1"]}, "compact_top512"),
    ({"assignments": ["run.optimize_m1=true", "run.guarded_qsa=1"]}, "guarded_qsa"),
    ({"assignments": ["input.reasoning_effort=auto"]}, "reasoning_effort"),
    ({"assignments": ["input.reasoning_effort=1"]}, "reasoning_effort"),
    ({"assignments": ["input.images=['photo.png']"]}, "input"),
    ({"assignments": ["input.draft_vocab=/path/to/vocab"]}, "input"),
    ({"assignments": ["run.runs=0"]}, "runs"),
    ({"checkpoint": "qwen3-0.6b"}, "qwen4-35b-a3b"),
])
def test_rejects_unsupported_options(option, reason):
    assert reason in check_cell(CONFIG, **option)


@pytest.mark.parametrize("layers,optimized", [
    ("[3]", False), ("[3, 3]", True), ("[0]", True), ("[39.0]", True), ("3", True), ("[40]", True),
])
def test_mixed_profile_checks(tmp_path, layers, optimized):
    custom = tmp_path / "mixed.toml"
    custom.write_text(CONFIG.read_text().replace("w8_attention_layers = []", f"w8_attention_layers = {layers}"))
    assert "w8_attention_layers" in check_cell(custom, assignments=[f"run.optimize_m1={str(optimized).lower()}"])


def expert_config(tmp_path, *, layers="[]", full="false", attention="[]"):
    custom = tmp_path / "experts.toml"
    custom.write_text(CONFIG.read_text()
                      .replace("w8_attention_layers = []", f"w8_attention_layers = {attention}")
                      .replace("w8_expert_layers = []", f"w8_expert_layers = {layers}")
                      .replace("full_w8 = false", f"full_w8 = {full}"))
    return custom


@pytest.mark.parametrize("layers", ["[3, 0]", "[0, 0]", "[-1]", "[40]", "[true]", "[1.0]", "0", '"1"'])
def test_rejects_invalid_expert_layers(tmp_path, layers):
    args = ["run.optimize_m1=true", "input.expert_fp8_source=/path/to/fp8"]
    assert "w8_expert_layers" in check_cell(expert_config(tmp_path, layers=layers), assignments=args)


@pytest.mark.parametrize("options,source,optimized,reason", [
    ({}, "fp8", True, "expert_fp8_source"),
    ({"layers": "[0]"}, None, True, "expert_fp8_source"),
    ({"full": "true"}, None, True, "expert_fp8_source"),
    ({"layers": "[0]"}, '""', True, "expert_fp8_source"),
    ({"full": "true"}, "1", True, "expert_fp8_source"),
    ({"layers": "[0]"}, "fp8", False, "optimize_m1"),
    ({"full": "true"}, "fp8", False, "optimize_m1"),
    ({"full": "1"}, "fp8", True, "full_w8"),
    ({"full": "true", "layers": "[0]"}, "fp8", True, "full_w8"),
    ({"full": "true", "attention": "[3]"}, "fp8", True, "full_w8"),
])
def test_expert_options_are_explicit(tmp_path, options, source, optimized, reason):
    args = ["run.optimize_m1=true"] if optimized else []
    if source is not None:
        args.append(f"input.expert_fp8_source={source}")
    assert reason in check_cell(expert_config(tmp_path, **options), assignments=args)


@pytest.mark.parametrize("attention,extra,ok", [
    (list(range(3, 40, 4)), [], True), ([3, 7], [], False),
    (list(range(3, 40, 4)), ["run.guarded_qsa=true"], False),
    (list(range(3, 40, 4)), ["input.parallel_ple=true"], False),
])
def test_combined_profile(tmp_path, attention, extra, ok):
    custom = expert_config(tmp_path, attention=str(attention))
    args = ["run.optimize_m1=true", "run.combined_m1=true"]
    assert "combined_m1" in check_cell(custom, assignments=args)
    error = check_cell(custom, assignments=args + ["run.compact_top512=true", *extra])
    if ok:
        assert error is None
        with_experts = expert_config(tmp_path, attention=str(attention), layers="[1]")
        assert "combined_m1" in check_cell(with_experts, assignments=args + [
            "run.compact_top512=true", "input.expert_fp8_source=/path/to/source",
        ])
    else:
        assert "combined_m1" in error


class Tokens:
    encode_special_tokens = False

    def token_to_id(self, text):
        assert text == "</think>"
        return 248069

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


@pytest.mark.parametrize("effort", ["off", "low", "high", "xhigh"])
def test_effort_reporting(effort):
    tok = Tokens()
    assert check_cell(CONFIG, assignments=[f'input.reasoning_effort="{effort}"']) is None
    assert runner.chat_ids(tok, "<|image_pad|>", reasoning_effort=effort) == (
        [77] * 4 + [23, 24] + [77] * (4 if effort == "off" else 3)
    )
    if effort == "off":
        assert runner.final_answer(tok, [3, 4], effort) == ([3, 4], True)
    else:
        assert runner.final_answer(tok, [3, 4], effort) == ([], False)
        assert runner.final_answer(tok, [3, 248069, 4, 248046], effort) == ([4, 248046], True)


@pytest.mark.parametrize("failed,effort,experts,compact", [
    (False, "off", {}, False), (True, "off", {}, True), (False, "low", {}, False),
    (False, "off", {"w8_expert_layers": [0, 39]}, True), (False, "off", {"full_w8": True}, False),
    (False, "off", {"w8_expert_layers": list(range(40))}, False),
])
def test_cli_calls_m1_and_closes_on_success_or_failure(tmp_path, monkeypatch, failed, effort, experts, compact):
    import torch

    calls = []
    attention = [] if experts.get("full_w8") else [3, 39]
    extra = dict(experts, expert_fp8_source=str(tmp_path / "fp8")) if experts else {}
    all_w8 = experts.get("full_w8") or len(experts.get("w8_expert_layers", [])) == 40
    cache = None if all_w8 else str(tmp_path / "cache")

    class Model:
        expert_scale_method = "mse"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == str(tmp_path)
            assert kwargs == dict(device="rpu", rpu_execution={"model": {"num_cores": 8}},
                                  max_seq_len=262144, optimize_m1=True, guarded_qsa=True,
                                  compact_top512=compact,
                                  expert_cache=cache, draft_vocab=None,
                                  ple_file=str(tmp_path / "ple.bin"), parallel_ple=True,
                                  w8_attention_layers=attention, **extra)
            return cls()

        def generate(self, *, input_ids, max_new_tokens, do_sample):
            assert input_ids.device.type == "cpu" and input_ids.dtype == torch.long
            assert input_ids.tolist() == [[77] * 4 + [23, 24] + [77] * (4 if effort == "off" else 3)]
            assert max_new_tokens == 256 and do_sample is False
            calls.append("generate")
            if failed:
                raise RuntimeError("test failure")
            self.last_metrics = dict(accepted=0, proposed=0, prefill_s=0.25, decode_s=0.125)
            generated = ([22, 248069] if effort == "low" else []) + [45, 248046]
            return torch.cat([input_ids, torch.tensor([generated])], dim=1)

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
    custom = expert_config(tmp_path, attention=str(attention), layers=str(experts.get("w8_expert_layers", [])),
                           full=str(experts.get("full_w8", False)).lower())
    args = [
        "--config", str(custom), "--checkpoint", str(tmp_path),
        "--set", "run.optimize_m1=true",
        "--set", "run.guarded_qsa=true",
        "--set", "input.parallel_ple=true",
        "--set", f"input.ple_file={tmp_path / 'ple.bin'}",
        "--set", "input.prompt=<|image_pad|>", "--set", f"run.output_dir={folder}",
    ]
    if effort != "off":
        args += ["--set", "input.reasoning_effort=low"]
    if compact:
        args += ["--set", "run.compact_top512=true"]
    if cache:
        args += ["--set", f"input.expert_cache={cache}"]
    if experts:
        args += ["--set", f"input.expert_fp8_source={tmp_path / 'fp8'}"]
    if failed:
        with pytest.raises(RuntimeError, match="test failure"):
            run_cli(args, monkeypatch)
    else:
        assert run_cli(args, monkeypatch) == 0
    report = json.loads((folder / "report.json").read_text())
    assert report["guarded_qsa"] is True
    assert report["compact_top512"] is compact
    assert report["combined_m1"] is False
    assert report["top8_addr"] is False
    assert report["kv_columns"] is False
    assert report["kv_read_four"] is False
    assert calls == ["generate"] * (1 if failed else 7) + ["close"]
    if failed:
        assert report["execution"]["status"] == "FAILED"
    else:
        assert report["expert_scale_method"] == "mse"
        assert len(report["generation_runs"]) == 5
        assert report["generation_summary"]["decode_tokens_per_second"] == (8 if effort == "off" else 24)
        assert report["text"] == "answer"
        assert report["reasoning_complete"] and report["reasoning_tokens"] == (0 if effort == "off" else 2)
        assert report["reasoning_effort"] == effort
        assert report["output_ids"] == [45, 248046]
        assert report["validation"]["task"]["status"] == "NOT_EVALUATED"


def test_grouped_reader_requires_column_split(tmp_path):
    custom = expert_config(tmp_path, attention=str(list(range(3, 40, 4))))
    args = ["run.optimize_m1=true", "run.compact_top512=true", "run.combined_m1=true"]
    assert "kv_columns=true" in check_cell(custom, assignments=args + ["run.kv_read_four=true"])
    assert check_cell(custom, assignments=args + ["run.kv_columns=true", "run.kv_read_four=true"]) is None
    # Existing user configs may omit the new field.
    custom.write_text("\n".join(line for line in custom.read_text().splitlines()
                                 if not line.startswith("kv_read_four")))
    assert check_cell(custom, assignments=args + ["run.kv_columns=true"]) is None


@pytest.mark.parametrize("reject,addr,columns,four", [
    (None, False, False, False), (None, True, False, False),
    (None, False, True, False), (None, True, True, False),
    (None, False, True, True), (None, True, True, True),
    ("profile", True, True, True), ("fixed", False, True, True),
    ("long", True, True, True), ("addr", True, True, True),
    ("columns", False, True, False), ("columns", True, True, True),
    ("missing", False, True, False), ("nonbool", False, True, False),
    ("four", True, True, True), ("missing_four", False, True, True),
    ("nonbool_four", False, True, True), ("throw_four", True, True, True),
])
def test_combined_cold_admission_and_close(tmp_path, monkeypatch, reject, addr, columns, four):
    import torch

    order = []

    def accept(stage):
        order.append(stage)
        if stage == "columns" and reject == "nonbool":
            return 1
        if stage == "four" and reject == "nonbool_four":
            return 1
        if stage == "four" and reject == "throw_four":
            raise RuntimeError("four binding failed")
        return stage != reject

    class Model:
        expert_scale_method = "mse"

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert kwargs["optimize_m1"] and kwargs["compact_top512"] and not kwargs["guarded_qsa"]
            assert not kwargs["parallel_ple"] and kwargs["w8_attention_layers"] == list(range(3, 40, 4))
            model = cls()
            graph = SimpleNamespace(
                try_bind_fixed22=lambda: accept("fixed"),
                try_bind_long23=lambda mode: mode == 3 and accept("long"),
                try_bind_top8_addr=lambda: accept("addr"),
            )
            if reject != "missing":
                graph.try_bind_columns25 = lambda: accept("columns")
            if reject != "missing_four":
                graph.try_bind_four26 = lambda: accept("four")
            model._engine = SimpleNamespace(model=SimpleNamespace(w=SimpleNamespace(graph=graph)))
            model._profile = SimpleNamespace(
                **kwargs, mtp=reject == "profile", verify_k256=False, full_w8=False, w8_expert_layers=(),
            )
            return model

        def generate(self, *, input_ids, max_new_tokens, do_sample):
            order.append("generate")
            self.last_metrics = dict(accepted=0, proposed=0, prefill_s=0.25, decode_s=0.125)
            return torch.cat([input_ids, torch.tensor([[45, 248046]])], dim=1)

        def graph_stats(self):
            return {"entries": 1}

        def close(self):
            order.append("close")

    monkeypatch.delenv("RPU_CHUNK_FORCE_UNSAFE", raising=False)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=Tokens))
    monkeypatch.setitem(sys.modules, "rpu_backend.api", SimpleNamespace(RPUModelForConditionalGeneration=Model))
    monkeypatch.setattr(logging, "logging_session", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(runner.cpu, "configure_cpu_threads", lambda n: {"threads": n})
    monkeypatch.setattr(runner.measurement, "_provenance", lambda config: {})
    folder = tmp_path / "output"
    custom = expert_config(tmp_path, attention=str(list(range(3, 40, 4))))
    args = [
        "--config", str(custom), "--checkpoint", str(tmp_path),
        "--set", "run.optimize_m1=true", "--set", "run.compact_top512=true",
        "--set", "run.combined_m1=true", "--set", "input.prompt=<|image_pad|>",
        "--set", f"run.output_dir={folder}",
    ]
    if addr:
        args += ["--set", "run.top8_addr=true"]
    if columns:
        args += ["--set", "run.kv_columns=true"]
    stages = ["fixed", "long"] + (["addr"] if addr else []) + (["columns"] if columns else [])
    if four:
        args += ["--set", "run.kv_read_four=true"]
        stages.append("four")
    if reject:
        match = "four binding failed" if reject == "throw_four" else "combined_m1"
        with pytest.raises((ValueError, RuntimeError), match=match):
            run_cli(args, monkeypatch)
        if reject in ("missing", "missing_four"):
            expected = stages[:-1]
        elif reject in ("nonbool", "nonbool_four", "throw_four"):
            expected = stages
        else:
            expected = [] if reject == "profile" else stages[:stages.index(reject) + 1]
        assert order == expected + ["close"]
    else:
        assert run_cli(args, monkeypatch) == 0
        assert order == stages + ["generate"] * 7 + ["close"]
    report = json.loads((folder / "report.json").read_text())
    assert report["combined_m1"] is (reject is None)
    assert report["top8_addr"] is (addr and reject is None)
    assert report["kv_columns"] is (columns and reject is None)
    assert report["config"]["run"]["kv_read_four"] is four
    assert report["kv_read_four"] is (four and reject is None)
    if reject:
        assert report["execution"]["status"] == "FAILED"


def test_private_m1_dependencies(tmp_path):
    path = expert_config(tmp_path, attention=str(list(range(3, 40, 4))))
    base = ["run.optimize_m1=true", "run.compact_top512=true", "run.combined_m1=true"]
    requirements = ["top8_addr", "kv_columns", "gdn_resident", "joined_stack", "index_prefetch"]
    full = [f"run.{key}=true" for key in requirements]
    assert check_cell(path, assignments=base + full) is None
    assert check_cell(path, assignments=base + full + ["run.compact_index=true"]) is None
    assert check_cell(path, assignments=base + full[:3] + ["run.compact_index=true"]) is None
    assert check_cell(path, assignments=base + ["run.compare_select=true"]) is None
    assert "combined_m1" in check_cell(path, assignments=base[:-1] + ["run.compare_select=true"])
    assert check_cell(path, assignments=base + full + ["run.owner_sum=true"]) is None
    for key in ("hc_send", "shared_mlp", "route_network"):
        enabled = [f"run.{key}=true"]
        assert "owner_sum" in check_cell(path, assignments=base + full + enabled)
        assert check_cell(path, assignments=base + full + ["run.owner_sum=true"] + enabled) is None
    assert "joined_stack" in check_cell(path, assignments=base + full[:3] + ["run.owner_sum=true"])
    direct = ["run.direct_v=true"]
    assert "joined_stack" in check_cell(path, assignments=base + full[:3] + direct)
    assert "kv_read_four" in check_cell(path, assignments=base + full + direct)
    assert check_cell(path, assignments=base + full + direct + ["run.kv_read_four=true"]) is None
    check = ["run.parallel_scan=true"]
    assert "compact_index" in check_cell(path, assignments=base + full + check)
    assert check_cell(path, assignments=base + full + check + ["run.compact_index=true"]) is None
    needed = ["parallel_scan", "index_prefetch", "direct_v", "compare_select", "hc_send"]
    common = base + full[:-1] + [f"run.{k}=true" for k in ("compact_index", "kv_read_four", "owner_sum")]
    short = common + ["run.short_full_index=true"] + [f"run.{k}=true" for k in needed]
    assert check_cell(path, assignments=short) is None
    for key in needed:
        rest = [flag for flag in short if flag != f"run.{key}=true"]
        assert key in check_cell(path, assignments=rest)
    assert "short_full_index" in check_cell(path, assignments=common + ["run.short_full_index=1"])
    initial = common + ["run.initial_gdn=true"] + [f"run.{k}=true" for k in needed]
    assert check_cell(path, assignments=initial) is None
    assert check_cell(path, assignments=initial + ["run.short_full_index=true"]) is None
    for key in needed:
        rest = [flag for flag in initial if flag != f"run.{key}=true"]
        assert key in check_cell(path, assignments=rest)
    assert "initial_gdn" in check_cell(path, assignments=common + ["run.initial_gdn=1"])
    for key in requirements[:-1]:
        rest = [flag for flag in full if flag != f"run.{key}=true"]
        assert key + "=true" in check_cell(path, assignments=base + rest)
    assert "gdn_resident" in check_cell(path, assignments=base + ["run.compact_index=true"])
    assert "ple_file" in check_cell(path, assignments=base + ["run.serial_ple=true"])
    serial = ["run.serial_ple=true", "input.ple_file=/path/to/ple.bin"]
    assert check_cell(path, assignments=base + serial) is None
    assert "parallel_ple" in check_cell(path, assignments=base + serial + ["input.parallel_ple=true"])
    for key in ("gdn_resident", "joined_stack", "compact_index", "index_prefetch", "parallel_scan", "serial_ple", "compare_select", "owner_sum",
                "hc_send", "shared_mlp", "route_network", "direct_v"):
        assert key in check_cell(path, assignments=base + [f"run.{key}=1"])


@pytest.mark.parametrize("narrow,short,initial", [
    (False, False, False), (True, True, False), (True, False, True), (True, True, True),
])
def test_private_m1_binding_and_counters(narrow, short, initial):
    stages = [("fixed22", ()), ("long23", (3,)), ("top8_addr", ())]
    stages += [("compare27", ())]
    if narrow:
        stages += [("a2_checked24", (2,))]
    stages += [("columns25", ()), ("four26", ())]
    if narrow:
        stages += [("direct26", ())]
    stages += [("split_prefetch26", ()), ("resident27", (True,))]
    if narrow:
        stages += [("index27", ()), ("parallel_scan27", ())]
    stages += [("joined27", ()), ("stream27" if narrow else "full27", ())]

    stages += [("owner_sum27", ()), ("hc_send27", ()), ("shared27", ())]
    stages += [("route27", ()), ("direct_v27", ())]
    if short:
        stages += [("short_full_index", ())]
    if initial:
        stages += [("initial_gdn", ())]

    def install(reject, result):
        def invoke(name, *args):
            visits.append((name, args))
            return result if name == reject else True

        methods = {"try_bind_" + name: (lambda *args, name=name: invoke(name, *args)) for name, _ in stages}
        graph = SimpleNamespace(**methods, resident_stats27=lambda: [22, 11, 1, 0, 12, 2048, 0],
                                a2_stats24=lambda: [2, 13, 13, 10, 0, 110, 0])
        model = SimpleNamespace(_profile=SimpleNamespace(
            optimize_m1=True, compact_top512=True, mtp=False, verify_k256=False,
            parallel_ple=False, guarded_qsa=False, full_w8=False, w8_expert_layers=[],
            w8_attention_layers=list(range(3, 40, 4)),
        ), _engine=SimpleNamespace(model=SimpleNamespace(w=SimpleNamespace(graph=graph))))
        runner._bind_combined_m1(model, top8_addr=True, kv_columns=True, kv_read_four=True,
                                 gdn_resident=True, compact_index=narrow, joined_stack=True,
                                 index_prefetch=True, parallel_scan=narrow, compare_select=True, owner_sum=True,
                                 hc_send=True, shared_mlp=True, route_network=True, direct_v=True,
                                 short_full_index=short, initial_gdn=initial)
        return model, graph

    visits = []
    model, graph = install(None, True)
    assert visits == stages
    counters = runner._private_counters(model, narrow)
    assert counters["steps"] == 11 and ("index" in counters) is narrow
    graph.resident_stats27 = lambda: [22, 11, 1, 0, 12, 2048, 1]
    with pytest.raises(RuntimeError, match="persistent"):
        runner._private_counters(model, narrow)
    for i, (name, _) in enumerate(stages[3:], 3):
        for bad in (1, False):
            visits.clear()
            with pytest.raises(RuntimeError, match="combined_m1"):
                install(name, bad)
            assert visits == stages[:i+1]


def test_single_lane_ple_binds_existing_file(tmp_path, monkeypatch):
    from rpu_backend import _cpp_ext
    from rpu_backend.adapters.qwen4_moe.native_session import NativeDecoder

    import torch

    readers = []
    monkeypatch.setattr(_cpp_ext, "Qwen4RowReader", lambda n: readers.append(n) or object(), raising=False)
    monkeypatch.setattr(_cpp_ext, "Qwen4Session", lambda graph, state: state, raising=False)
    stub = torch.zeros(1)
    weights = SimpleNamespace(
        graph=object(), joint_parts=lambda *args: ([stub, stub], None),
        dense_parts=lambda name: [(stub, stub)], hc_weights=lambda *args: [stub] * 3,
        param=lambda name: torch.zeros(8192, 1, 4) if "conv1d" in name else torch.zeros(4, 1, 2048),
        token_embeddings=lambda **kw: stub,
    )
    with (tmp_path / "ple.bin").open("w+b") as stream:
        table = SimpleNamespace(stream=stream, table=stub, lut=stub, eos=0, row_budget=8192,
                                mult=stub, sizes=stub, offsets=stub, parallel_ple=False)
        engine = SimpleNamespace(model=SimpleNamespace(w=weights, table=table))
        default = NativeDecoder(engine, False, optimize_m1=True)
        assert "ple_reader" not in default.runtime and not readers
        decoder = NativeDecoder(engine, False, optimize_m1=True, serial_ple=True)
        assert decoder.runtime["ple_fd"] == stream.fileno() and readers == [1]
        assert not table.parallel_ple and decoder.model is engine.model
        with pytest.raises(ValueError, match="serial_ple"):
            NativeDecoder(engine, False, serial_ple=True)
        table.parallel_ple = True
        with pytest.raises(ValueError, match="serial_ple"):
            NativeDecoder(engine, False, optimize_m1=True, serial_ple=True)
