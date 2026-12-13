"""Verify bitwise A/B equivalence and summarize the R1 replay benchmark."""

import argparse
import json
from pathlib import Path

import torch


def summarize(record, outputs):
    profiles = {trial["profile"]: trial for trial in record["trials"]}
    baseline = [name for name in profiles if not name.endswith("-spm-blocks")]
    if not baseline or len(profiles) != 2 * len(baseline):
        raise ValueError("Expected matched profiles from --compare-blocks")

    rows = []
    for name in baseline:
        optimized = profiles[name + "-spm-blocks"]
        fixtures = {run["fixture"] for run in optimized["runs"]}
        if len(fixtures) != 2 or fixtures != {run["fixture"] for run in profiles[name]["runs"]}:
            raise ValueError(f"Expected the same two fixtures for {name}")
        for fixture in sorted(fixtures):
            path = outputs / fixture
            a = torch.load(path.with_suffix(f".chain-{name}.pt"), weights_only=True, map_location="cpu")
            b = torch.load(path.with_suffix(f".chain-{optimized['profile']}.pt"), weights_only=True, map_location="cpu")
            if len(a) != 2 or len(b) != 2 or not all(
                x.shape == y.shape == (32, 7)
                and x.dtype == y.dtype
                and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
                for x, y in zip(a, b)
            ):
                raise ValueError(f"Action or command differed for {name}, {fixture}")

        steady = [run for run in optimized["runs"] if not run["warmup"]]
        if len(steady) != 5:
            raise ValueError(f"Expected five steady runs for {name}")
        times = [1000 * run["seconds"] for run in steady]
        rows.append({
            "steps": optimized["steps"],
            "baseline_median_ms": 1000 * profiles[name]["median_seconds"],
            "optimized_median_ms": 1000 * optimized["median_seconds"],
            "optimized_range_ms": [min(times), max(times)],
            "optimized_median_stage_ms": {key: 1000 * seconds for key, seconds in optimized["median_stage_seconds"].items()},
            "optimized_max_abs_vs_fp16_10_steps": max(run["metrics"]["max_abs"] for run in steady),
            "bit_identical": True,
        })

    graphs = [trial["action_graph"] for trial in profiles.values()] + list(record["shared_graphs"].values())
    total = {key: sum(graph[key] for graph in graphs) for key in ("builds", "replays", "recaptures")}
    if not total["builds"] or not total["replays"] or total["recaptures"]:
        raise ValueError(f"Graph replay invariant failed: {total}")
    return {
        "comparisons": rows,
        "graph_total": total,
        "most_steps_all_five_under_500_ms": max(
            (row["steps"] for row in rows if row["optimized_range_ms"][1] < 500), default=None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("outputs", type=Path)
    args = parser.parse_args()
    prefix = "FASTWAM_R1_CHAIN="
    with args.log.open() as log:
        records = [json.loads(line.removeprefix(prefix)) for line in log if line.startswith(prefix)]
    if len(records) != 1:
        raise ValueError("Expected one completed FASTWAM_R1_CHAIN record")
    print(json.dumps(summarize(records[0], args.outputs), indent=2))


if __name__ == "__main__":
    main()
