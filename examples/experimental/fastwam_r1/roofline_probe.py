"""Measure RPU DDR traffic and representative FastWAM GEMM shapes in replay."""

import json
import statistics
import time

import torch

from graph_linear import LinearBank, LinearWeights


def run_graph(owner, label, build):
    from rpu_backend.graph import GraphCache, GraphSignature

    cache = GraphCache(max_entries=1, runtime_policy=owner.policy)
    signature = GraphSignature(op_id=label, shapes=(1,), dtypes=(torch.float16,))
    samples = []
    for _ in range(9):
        start = time.perf_counter()
        with cache.capture(signature) as graph:
            if graph.state() == 3:
                torch.ops.fastwam_r1.replay_fixed_action_graph()
            else:
                build()
        del graph
        samples.append(time.perf_counter() - start)
    (entry,) = cache.snapshot()
    assert cache.cache_invariant_ok() and entry.kernel_count and not entry.non_replayable_reason, (
        entry.kernel_count, entry.replay_count, entry.non_replayable_reason)
    assert entry.replay_count == 8 and entry.recapture_count == 0
    cache.clear()
    steady = samples[2:]
    return dict(median_seconds=statistics.median(steady), range_seconds=[min(steady), max(steady)],
                replays=entry.replay_count, kernels=entry.kernel_count)


def bandwidth(owner, size_mib):
    words = size_mib * 2**19
    rows = 16
    pattern = torch.arange(rows, dtype=torch.float16).repeat_interleave(words // rows)
    source = pattern.to("rpu")
    del pattern
    output = torch.empty_like(source)
    perf = run_graph(owner, f"fastwam_ddr_copy_{size_mib}",
                     lambda: torch.ops.fastwam_r1.bandwidth_copy_into(source, output))
    result = output.cpu().reshape(rows, -1)
    expected = torch.arange(rows, dtype=torch.float16)[:, None]
    assert (result == expected).all()
    moved = 2 * size_mib * 2**20
    return dict(kind="ddr_spm_ddr", bytes=moved, gib_per_second=moved / (2**30 * perf["median_seconds"]), **perf)


def linear(owner, generator, m, k, n, w8a16):
    x = (torch.rand((m, k), generator=generator, dtype=torch.float16) / 4).to("rpu")
    outputs, params, addresses = [], [], []
    for _ in range(8):
        weight = (torch.rand((n, k), generator=generator, dtype=torch.float16) - .5) / 16
        packed = LinearWeights(weight, None, w8a16=w8a16)
        packed.weight = packed.weight.to("rpu")
        packed.bias = packed.bias.to("rpu")
        params.append(packed)
        outputs.append(torch.empty((m, n), dtype=torch.float16, device="rpu"))
        addresses.append(torch.zeros(4, dtype=torch.int64))

    def build():
        for packed, out, stable in zip(params, outputs, addresses, strict=True):
            if w8a16:
                torch.ops.fastwam_r1.linear_w8_into(x, packed.weight, packed.scale, packed.bias, out)
            else:
                torch.ops.fastwam_r1.linear_into_stable(x, packed.weight, packed.bias, out, stable)

    perf = run_graph(owner, f"fastwam_linear_{m}_{k}_{n}_{w8a16}", build)
    assert all(torch.isfinite(y.cpu()).all() for y in outputs)
    assert not torch.equal(outputs[0].cpu(), outputs[1].cpu())
    operations = 2 * m * k * n * len(params)
    weight_bytes = k * n * (1 if w8a16 else 2) * len(params)
    seconds = perf["median_seconds"]
    return dict(kind="linear", shape=[m, k, n], w8a16=w8a16, operations=operations, weight_bytes=weight_bytes,
                tops=operations / seconds / 1e12, weight_gib_per_second=weight_bytes / seconds / 2**30, **perf)


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        owner = LinearBank(acquire_board_lock=True, arena_count=2)
        generator = torch.Generator().manual_seed(42)
        print("FASTWAM_ROOFLINE=" + json.dumps(bandwidth(owner, 256)), flush=True)
        for shape in ((32, 1024, 3072), (32, 4096, 1024), (112, 3072, 14336), (144, 3072, 3072)):
            for quantized in (False, True):
                result = linear(owner, generator, *shape, quantized)
                print("FASTWAM_ROOFLINE=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
