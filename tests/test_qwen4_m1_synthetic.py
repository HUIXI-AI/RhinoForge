"""Host tests for the bounded synthetic Qwen4 M1 probe."""

import json
import math

import pytest
import torch

from scripts.perf import qwen4_m1_synthetic as probe


def test_numeric_fixture_and_scale_layout_on_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("RPU_CHUNK_FORCE_UNSAFE", raising=False)
    destination = tmp_path / "numeric.json"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            probe.main(["--case", "numeric", "--check-layout", "--output", str(destination)])
    finally:
        torch.set_num_threads(threads)
    result = json.loads(destination.read_text())
    assert result["samples"] == [] and result["summary"]["measured"] is False
    first, second = result["summary"]["cpu_reference"]
    assert first["expert_ids"] == sorted(probe.ROUTES[:8])
    assert second["expert_ids"] == sorted(probe.ROUTES[8:])
    assert set(first["expert_ids"]).isdisjoint(second["expert_ids"])
    for row in (first, second):
        assert set(row["rms"]) == {"hidden", "gdn_residual", "moe_residual", "history", "carry", "routed"}
        assert all(math.isfinite(v) and v > 0 for v in row["rms"].values())


def test_metrics_keep_per_row_direction_and_amplitude():
    x = torch.tensor([[1.0, 0], [0, -3]])
    y = torch.tensor([[2.0, 0], [0, 1]])
    compared = probe.metrics(x, y)
    assert compared["cosine"] == [1, -1]
    assert compared["mae"] == 1.25 and compared["max_abs"] == 4
    assert compared["mse"] == 4.25
    assert compared["sha256"] == probe.metrics(x, -y)["sha256"]
    with pytest.raises(ValueError):
        probe.metrics(x, y[:1])
    with pytest.raises(FloatingPointError):
        probe.metrics(x, y * float("inf"))


def test_chain_counts_only_timed_transitions_and_excludes_anchors():
    class Graph:
        replays = 0

        def stats(self):
            return [4, self.replays, 0, 4, 1, 4, 0, self.replays, 2048, 1024]

    class Session:
        def generate(self, state, count, k, stops, batch, export_state, progress, cancelled, measure):
            assert count == 33 and k == 0 and not stops
            assert not any((batch, export_state, progress, cancelled, measure))
            graph.replays += 1
            start = state["first_token"]
            return dict(
                ids=list(range(start, start + count)),
                committed=count - 1,
                ple_rows=16 * (count - 1),
                accepted=0,
                proposed=0,
                cancelled=False,
            )

    graph = Graph()
    summary, rows = probe.run_chain(Session(), graph, {"pos": 4096}, optimized=False)
    assert [r["phase"] for r in rows] == ["warmup"] * 2 + ["test"] * 5
    assert summary["intervals"] == 160 and summary["distinct_outputs"] == 2
    assert all(len(r["ids"]) == 32 and r["ids"][0] == r["anchor"] + 1 for r in rows)
    assert summary["delta"]["replays"] == 5
    assert rows[-1]["stats"]["native_spm_peak_bytes"] == 2048
    assert rows[-1]["stats"]["stack_spm_peak_bytes"] == 1024

    # A different set of graphs can have the same entry/segment count after LRU eviction.
    class Churn(Graph):
        def stats(self):
            counters = super().stats()
            counters[5] += self.replays
            counters[6] += self.replays
            return counters

    graph = Churn()
    with pytest.raises(AssertionError, match="unstable"):
        probe.run_chain(Session(), graph, {"pos": 4096}, optimized=False)


@pytest.mark.parametrize("case", ["chain", "session", "all", "layer"])
@pytest.mark.parametrize("baseline", [False, True])
def test_fused_hc_enabled_only_on_optimized_session_paths(monkeypatch, case, baseline):
    monkeypatch.delenv("RPU_CHUNK_FORCE_UNSAFE", raising=False)
    flags = []

    class Graph:
        def hc_physical_plan(self, rows):
            return [11, 12, rows]

        def install_hc_plan(self, rows, descriptor, key):
            assert descriptor == [11, 12, rows]
            assert len(key) == 8 and all(0 <= w < 2**32 for w in key)
            flags.append(("plan", rows))

        def set_fused_hc(self, value):
            flags.append(("hc", value))

        def set_indexed_m1(self, value):
            flags.append(("indexed", value))

    def make_weights(device, with_session):
        assert device == "cpu" and with_session == (case != "layer")
        return Graph(), {} if with_session else None

    monkeypatch.setattr(probe, "make_weights", make_weights)
    with torch.random.fork_rng(devices=[]):
        probe.main(["--case", case, "--check-layout"] + (["--baseline"] if baseline else []))
    assert flags == ([("indexed", True), ("plan", 1), ("plan", 2), ("plan", 4), ("hc", True)] if case != "layer" and not baseline else [])
