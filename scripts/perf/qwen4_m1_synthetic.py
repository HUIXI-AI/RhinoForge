"""Bounded synthetic Qwen4 TP8 checks. No checkpoint, prompt or service timing.

The default chain times 32 native greedy steps per call with two warmups
and five samples. Use --baseline and --compare to check exact token parity.
The layer, session and all cases exercise alternating A/B inputs.
The optimized native chain and session enable the fused HC head before capture.
Numeric compares layer 0 against FP32 PyTorch math on logical weights,
including nonzero recurrent state and distinct routed experts.
Use --check-layout for host packing and CPU reference checks only.
"""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


def report(event, **values):
    print(json.dumps(dict(event=event, **values), sort_keys=True), flush=True)


def fingerprint(tensor):
    x = tensor.detach().cpu().contiguous()
    assert torch.isfinite(x).all(), "nonfinite result"
    return dict(sha=hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16], absmax=float(x.abs().max()))


def pack_w4_host(codes, scales):
    from rpu_backend.quant.grouped_uint4_n32k32 import pack_grouped_uint4_n32k32 as pack_grouped_uint4
    from rpu_backend.quant.grouped_uint4 import pack_grouped_uint4_metadata

    n, k = codes.shape
    payload = pack_grouped_uint4(codes[None], partition="col").bitwise_xor_(0x88)
    meta = pack_grouped_uint4_metadata(scales[None], partition="col")
    return [payload.view(n, k // 2), meta.view(32, -1)]


def make_weights(device, with_session):
    # The graph arena must be reserved before the first device allocation.
    graph = torch.classes.rpu.Qwen4Decode(True, False) if device == "rpu" else None
    from rpu_backend.adapters.qwen4_moe.checkpoint_weights import pack_signed
    from rpu_backend.adapters.qwen4_moe.expert_dispatch import _upload
    from rpu_backend.adapters.qwen4_moe.text_model import phases
    from rpu_backend.quant.grouped_uint4_n32k32 import pack_grouped_uint4_n32k32 as pack_grouped_uint4
    from rpu_backend.runtime.weights import transform_linear_weight

    half = torch.float16

    def codes(n, k):
        return torch.randint(6, 11, (n, k), dtype=torch.uint8)

    def w4(n, k):
        assert n % 512 == 0 and k % 32 == 0
        c = codes(n, k)
        s = torch.full((k // 32, n), 0.002, dtype=half)
        if device == "rpu":
            return list(pack_signed(c, s, 32))
        return pack_w4_host(c, s)

    def w8(n):
        x = torch.randint(-32, 33, (n, 2048), dtype=torch.int8)
        y = transform_linear_weight(x, 1, num_cores=8).contiguous()
        assert y.shape == x.shape
        return [y.to(device), torch.full((n,), 0.0002, dtype=half).to(device)]

    def fp16(n, k):
        x = torch.randn(n, k).mul_(0.001).half()
        return transform_linear_weight(x, 1, num_cores=8).contiguous().to(device)

    def expert(role):
        if role == "down":
            return pack_grouped_uint4(codes(2048, 512)[None], partition="row")
        return pack_grouped_uint4(codes(512, 2048)[None], partition="col")

    report("create_expert_bank")
    gu = torch.cat((expert("gate"), expert("up")), 1).repeat(256, 1)
    down = expert("down").repeat(256, 1)
    gs = torch.full((256, 4, 2, 8, 4, 64), 0.004, dtype=half)
    ds = torch.zeros(256, 1, 32, 8, 4, 64, dtype=half)
    ds.select(4, 0).fill_(0.004)
    if device == "rpu":
        experts = list(_upload(SimpleNamespace(cache={}), gu, gs, down, ds))
    else:
        dz = torch.zeros_like(ds)
        dz.select(4, 0).fill_(-8)
        experts = [gu, gs, torch.full_like(gs, -8), down, ds, dz]
    assert [tuple(t.shape) for t in experts] == [
        (256, 1048576),
        (256, 4, 2, 8, 4, 64),
        (256, 4, 2, 8, 4, 64),
        (256, 524288),
        (256, 1, 32, 8, 4, 64),
        (256, 1, 32, 8, 4, 64),
    ]
    del gu, gs, down, ds
    report("create_tp8_packed_stack")
    norm = torch.ones(4, 2048, dtype=half).to(device)
    common = [norm, norm] + w8(384) + experts
    conv = torch.ones(8, 4, 1024, dtype=half).mul_(0.25).to(device)
    aux = torch.zeros(8, 384, dtype=half)
    aux[:, 256:] = 1
    linear = [conv, aux.to(device)] + common
    rope = [t.view(32768, 32).half() for t in phases(torch.arange(32768))]
    full = [torch.ones(512, dtype=half).to(device)] + [t[:2064].clone().to(device) for t in rope] + common
    hc = w4(512, 8192) + w4(8192, 256)
    tail = w4(2048, 4096) + hc + hc + w4(1024, 2048) + w4(2048, 512)
    lin_w = w4(12800, 2048) + tail
    att_w = w4(9216, 2048) + tail
    layers = [full if i % 4 == 3 else linear for i in range(40)]
    weights = [att_w if i % 4 == 3 else lin_w for i in range(40)]
    index = w8(640) * 10 + w8(128) * 10
    scales = [torch.ones(256, dtype=half).to(device)] * 10
    ids = torch.arange(256, dtype=half).to(device)
    group_ids = torch.arange(2048, dtype=torch.int16).view(half).to(device)
    long_rope = [t.to(device) for t in rope]
    if device == "rpu":
        graph.set_fast_stack(True)
        graph.install_sharded_stack(layers, ids, weights)
        graph.install_index([], index, *long_rope)
        graph.install_selection(scales, group_ids)
    report("stack_ready", layers=len(layers), index_heads=len(scales))
    if not with_session:
        return graph, None
    # Only the immutable subject weights and table are shared. Native snapshots
    # and the ten K/V pairs are always independent and have full logical extent.
    heads = [w4(32768, 2048)] * 7 + [w4(18944, 2048)]
    head, head_scales = zip(*heads)
    assert sum(t.shape[0] for t in head) == 248320
    table = np.random.default_rng(73).integers(0, 256, (16 * 31, 128), dtype=np.uint8)
    emb = torch.randn(1, 2048).mul_(0.1).expand(248320, -1)
    bind = dict(
        embeddings=emb,
        target_head=head,
        target_scales=head_scales,
        target_mixer=[torch.ones(4, 2048), fp16(256, 8192), fp16(8192, 256)],
        ple=w8(10240),
        gains=torch.ones(3, 4, 2048),
        taps=torch.full((4, 8192), 0.003),
        table=table,
        lookup=np.linspace(-0.125, 0.125, 256, dtype=np.float16),
        multipliers=[1, 13, 29],
        sizes=[31] * 16,
        offsets=list(range(0, 31 * 16, 31)),
        eos=0,
        budget=8192,
    )
    report("head_ple_ready", vocab=248320)
    return graph, bind


def make_state(position, device, steps):
    # Paged layouts cover up to 8192 positions. All prefix slots contain finite zeros.
    capacity = max(256, 1 << (position + steps - 1).bit_length())
    if not 1 <= position < position + steps <= capacity <= 8192:
        raise ValueError("The entire timed interval must fit one paged KV arena")
    report("kv", capacity=capacity, start=position, end=position + steps)

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.half).to(device)

    def bank():
        return [
            zeros(1, capacity // 16, 1, 16, 8, 16, 16),
            zeros(1, capacity // 16, 1, 16, 8, 16, 16),
            zeros(capacity, 128),
            zeros(2048, 128),
        ]

    return dict(
        pos=position,
        limit=32768,
        first_token=7,
        history=[5, 6],
        hidden=torch.zeros(1, 4, 2048),
        ple=torch.zeros(9, 8192),
        ple_rows=0,
        gdn=[zeros(8, 69632) for _ in range(30)],
        kv=[bank() for _ in range(10)],
    )


def stats(graph):
    from rpu_backend.adapters.qwen4_moe.checkpoint_weights import graph_counters

    return graph_counters(graph)


STEPS = 32
WARMUPS = 2
TESTS = 5


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def run_chain(session, graph, state, optimized):
    previous = stats(graph)
    fixed = None
    by_anchor = {}
    times = []
    samples = []
    for i in range(WARMUPS + TESTS):
        anchor = (7, 11)[i % 2]
        bound = dict(state, first_token=anchor)
        phase = "warmup" if i < WARMUPS else "test"
        # Only the fresh suffix of the same immutable prefix is writable. Keeping
        # the paged K/V addresses fixed allows the position register patches to replay.
        begin = time.perf_counter_ns()
        out = session.generate(bound, STEPS + 1, 0, [], False, False, None, None, False)
        elapsed = (time.perf_counter_ns() - begin) * 1e-9
        now = stats(graph)
        ids = out["ids"]
        if (
            len(ids) != STEPS + 1
            or ids[0] != anchor
            or out["committed"] != STEPS
            or out["cancelled"]
            or out["accepted"]
            or out["proposed"]
            or out["ple_rows"] != STEPS * 16
            or any(not 0 <= token < 248320 for token in ids)
            or "shifted" in out
        ):
            raise AssertionError(f"Bad native greedy result at sample {i}: {out}")
        # Exclude the forced anchor from speed and equality checks.
        h = digest(ids[1:])
        delta = {key: now[key] - previous[key] for key in ("replays", "recaptures", "fast")}
        sample = dict(
            i=i,
            phase=phase,
            anchor=anchor,
            ids=ids[1:],
            sha256=h,
            seconds=elapsed,
            tps=STEPS / elapsed,
            stats=now,
            delta=delta,
        )
        report("sample", **sample)
        if by_anchor.setdefault(anchor, h) != h:
            raise AssertionError(f"Output changed for repeated input {anchor}")
        if not now["invariant_ok"] or delta["recaptures"]:
            raise AssertionError("Graph cache invariant or recapture failure")
        if i == WARMUPS - 1:
            fixed = now
        if i >= WARMUPS:
            if (
                any(now[key] != fixed[key] for key in ("entries", "segments", "builds", "evictions"))
                or delta["replays"] <= 0
            ):
                raise AssertionError("Timed signature cache is unstable")
            times.append(elapsed)
        samples.append(sample)
        previous = now
    return (
        dict(
            mode="m1-optimized" if optimized else "m1-baseline",
            fused_hc=optimized,
            indexed_m1=optimized,
            position=state["pos"],
            steps=STEPS,
            seed=73,
            warmups=WARMUPS,
            tests=TESTS,
            intervals=STEPS * TESTS,
            distinct_outputs=len(set(by_anchor.values())),
            sha256=digest([s["ids"] for s in samples]),
            seconds=sum(times),
            tps=STEPS * TESTS / sum(times),
            p50_tps=STEPS / statistics.median(times),
            min_tps=STEPS / max(times),
            max_tps=STEPS / min(times),
            ms_per_step=1000 * sum(times) / (STEPS * TESTS),
            stats=previous,
            delta={k: previous[k] - fixed[k] for k in ("replays", "recaptures", "fast")},
        ),
        samples,
    )


def exercise(graph, case, rounds, step):
    base = None
    prev = stats(graph)
    first = {}
    samples = []
    report("begin", case=case, stats=prev)
    for i in range(rounds):
        tag = i % 2
        start = time.perf_counter()
        result = step(tag)
        ms = round((time.perf_counter() - start) * 1000, 3)
        now = stats(graph)
        visible = result()
        sample = dict(case=case, i=i, tag=tag, ms=ms, stats=now, result=visible)
        report("step", **sample)
        samples.append(sample)
        assert now["invariant_ok"] and now["recaptures"] == prev["recaptures"], "cache invariant/recapture"
        if base is not None:
            assert now["entries"] == base["entries"] and now["segments"] == base["segments"], "unstable signatures"
            assert now["builds"] == base["builds"] and now["evictions"] == base["evictions"], "graph churn"
            assert now["replays"] > prev["replays"], "no replay"
        else:
            base = now
        # Compare device payloads, not errors against two distinct CPU inputs.
        observed = {k: v["sha256"] for k, v in visible.items()} if case == "numeric" else visible
        if tag in first:
            assert observed == first[tag], "inconsistent repeated A/B input"
        else:
            first[tag] = observed
        prev = now
    assert first[0] != first[1], "A/B refresh had no effect"
    report("ok", case=case, stats=prev, fast_replay_delta=prev["fast"] - base["fast"])
    return samples


def run_smoke(args, graph, bind, session_type):
    device = "rpu"
    samples = []
    zero = torch.zeros(8, 69632, dtype=torch.half).to(device)
    if args.case != "session":
        x = [torch.randn(1, 8192) * 0.1 for _ in range(2)]

        def single(tag):
            h, state = graph.stack(x[tag], 0, 1, args.position, [zero])
            return lambda: dict(hidden=fingerprint(h), gdn=fingerprint(state))

        samples += exercise(graph, "layer0_gdn_moe", args.rounds, single)
    if args.case != "layer":
        state = make_state(args.position, device, 1)
        session = session_type(graph, dict(bind, optimize_m1=not args.baseline))

        def full(tag):
            anchor = (7, 11)[tag]
            # count=2 consumes exactly one anchor per request. The fixed cursor
            # overwrites only the uncommitted suffix, preserving the same KV DMA addresses.
            out = session.generate(dict(state, first_token=anchor), 2, 0, [], False, True, None, None, False)

            def verify():
                assert out["ids"][0] == anchor and out["committed"] == 1 and out["history"] == [6, anchor]
                assert (out["accepted"], out["proposed"], out["ple_rows"]) == (0, 0, 16)
                assert len(out["gdn"]) == 30 and len(out["kv"]) == 10 and "shifted" not in out
                return dict(
                    hidden=fingerprint(out["hidden"]),
                    ple=fingerprint(out["ple"]),
                    gdn0=fingerprint(out["gdn"][0]),
                    gdn29=fingerprint(out["gdn"][-1]),
                    next=out["next"],
                )

            return verify

        samples += exercise(graph, "native_m1_baseline" if args.baseline else "native_m1", args.rounds, full)

    fused_hc = args.case != "layer" and not args.baseline
    return dict(case=args.case, position=args.position, fused_hc=fused_hc, stats=stats(graph)), samples


# Two disjoint Top-8 sets in different score and grouped-GEMM orders, crossing
# all eight router shards. Nonparticipants have zero logical weight.
ROUTES = (37, 215, 4, 133, 69, 228, 99, 172, 191, 62, 255, 115, 28, 140, 85, 199)


def metrics(actual, expected):
    """Compare complete logical rows. No fixed error or cosine cutoffs."""
    if actual.shape != expected.shape or actual.ndim < 2:
        raise ValueError("numeric comparison requires matching row shapes")
    x, y = (t.detach().cpu().float().flatten(1) for t in (actual, expected))
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise FloatingPointError("nonfinite Qwen4 layer output")
    cos = F.cosine_similarity(x, y)
    error = x - y
    return dict(
        rows=len(x),
        sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),
        cosine=cos.tolist(),
        cosine_mean=cos.mean().item(),
        cosine_min=cos.min().item(),
        mse=error.square().mean().item(),
        mae=error.abs().mean().item(),
        max_abs=error.abs().max().item(),
        ref_rms=y.square().mean().sqrt().item(),
        device_rms=x.square().mean().sqrt().item(),
    )


def logical_w4(n, k, *, group=32, unit=1 / 1024):
    # An exact +/-7 in every group and powers of two make quantization
    # idempotent. Independent G32 or G128 scales expose permutation mistakes.
    q = torch.randint(-7, 8, (n, k // group, group), dtype=torch.int8)
    q[:, :, 0] = torch.where(q[:, :, 0] < 0, -7, 7)
    scale = torch.randint(1, 3, (n, k // group), dtype=torch.int8).half() * unit
    return q.reshape(n, k), scale.T.contiguous()


def logical_dense(n, k, unit=1 / 1024):
    q, scale = logical_w4(n, k, unit=unit)
    return (q.view(n, -1, 32).half() * scale.T.unsqueeze(-1)).view(n, k)


def place_experts(payload, fill=0):
    table = payload.new_full((256, *payload.shape[1:]), fill)
    table.index_copy_(0, torch.tensor(ROUTES), payload)
    return table


def numeric_experts(device):
    from rpu_backend.quant.grouped_uint4_n32k32 import pack_grouped_uint4_n32k32 as pack_grouped_uint4
    from rpu_backend.quant.grouped_uint4 import pack_grouped_uint4_metadata
    from rpu_backend.adapters.qwen4_moe.expert_dispatch import _upload

    # Keep logical, unsharded FP32 matrices as the oracle. Each selected expert
    # has distinct G128 values. The TP8 down partition duplicates each G128
    # scale over two G64 groups, then pads the local metadata stripe.
    logical = {}

    def project(role, n, k, partition):
        q, scale = logical_w4(len(ROUTES) * n, k, group=128, unit=1 / 256)
        logical[role] = (q.view(-1, k // 128, 128).float() * scale.T.unsqueeze(-1)).view(-1, n, k)
        packed = pack_grouped_uint4((q + 8).byte().view(-1, n, k), partition=partition)
        meta = scale.reshape(k // 128, -1, n).transpose(0, 1).contiguous()
        if partition == "row":
            meta = meta.repeat_interleave(2, dim=1)
        return packed, pack_grouped_uint4_metadata(meta, partition=partition)

    gate, gs = project("gate", 512, 2048, "col")
    up, us = project("up", 512, 2048, "col")
    down, ds = project("down", 2048, 512, "row")
    payload = dict(
        gu=place_experts(torch.cat((gate, up), 1), 0x88),
        gs=place_experts(torch.cat((gs, us), 2)),
        down=place_experts(down, 0x88),
        ds=place_experts(ds),
    )
    if device == "cpu":
        from rpu_backend.adapters.qwen4_moe.expert_cache import SPEC

        for field, tensor in payload.items():
            if list(tensor.shape) != SPEC[field][1]:
                raise ValueError(f"invalid expert layout for {field}")
        return logical, None
    return logical, list(_upload(SimpleNamespace(cache={}), **payload))


class LogicalLayer:
    """Unsharded CPU inputs for Text, shared with the production TP8 packers."""

    graph = None
    grouped = False
    packed_stack = True
    stack_w4 = True
    w8_attention_layers = ()
    branch_w4 = True

    def __init__(self, device):
        from rpu_backend.adapters.qwen4_moe.tp_layer_graph import layer_name

        self.device = device
        self.prefix = layer_name(0)
        self.experts, self.packed_experts = numeric_experts(device)
        self.data = {}
        for side in ("attn", "mlp"):
            p = side + "_hyper_connection."
            self.data[p + "hc_norm"] = torch.rand(4, 2048).mul_(0.25).sub_(0.125).half()
            self.data[p + "input_mix_weight_down"] = logical_dense(256, 8192, 1 / 256)
            self.data[p + "block_inject_weight"] = logical_dense(4, 8192, 1 / 256)
            self.data[p + "input_mix_weight_up"] = logical_dense(8192, 256, 1 / 256)
        for key, n in (("qkv", 8192), ("z", 4096), ("a", 32), ("b", 32)):
            self.data["linear_attn.in_proj_" + key] = logical_dense(n, 2048)
        self.data["linear_attn.out_proj"] = logical_dense(2048, 4096)
        self.data["linear_attn.conv1d"] = torch.randn(8192, 1, 4).mul_(0.35).half()
        for key in ("A_log", "dt_bias"):
            self.data["linear_attn." + key] = torch.randn(32).mul_(0.25).half()
        self.data["linear_attn.norm"] = torch.rand(128).mul_(0.4).add_(0.8).half()
        for role in ("gate", "up", "down"):
            n, k = (2048, 512) if role == "down" else (512, 2048)
            self.data["mlp.shared_expert." + role + "_proj"] = logical_dense(n, k, 1 / 256)
        # Positive and negative anchors select different experts with a wide
        # margin. Each nonzero W8 output is exactly 127 times a half scale.
        router = torch.zeros(256, 2048)
        router[list(ROUTES), 0] = torch.cat((torch.arange(1, 9), -torch.arange(1, 9))).float() * (127 / 512)
        self.data["mlp.gate"] = router
        gate = torch.zeros(1, 2048)
        gate[0, 1] = 127 / 256
        self.data["mlp.shared_expert_gate"] = gate

    def raw(self, key):
        return self.data[key.removeprefix(self.prefix + ".").removesuffix(".weight")]

    def param(self, key):
        return self.raw(key).float()

    def linear(self, x, key):
        return F.linear(x, self.param(key))

    def projections(self, x, *keys):
        return [self.linear(x, key) for key in keys]

    def expert(self, x, key):
        i = ROUTES.index(int(key.rsplit(".", 1)[-1]))
        gate, up, down = (self.experts[k][i] for k in ("gate", "up", "down"))
        return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)

    def prepare(self, w, precision):
        from rpu_backend.adapters.qwen4_moe.checkpoint_weights import Weights
        from rpu_backend.quant.int4_pgrp_pack import quantize_int4_group_wise, dequantize_int4_group_wise

        if self.device == "rpu":
            return Weights.prepare(self, w, precision)
        if precision != "w4":
            raise ValueError("expected packed W4 projections")
        q, s, _ = quantize_int4_group_wise(w.float(), 32)
        if not torch.equal(w, dequantize_int4_group_wise(q, s)):
            raise ValueError("fixture changed under W4 quantization")
        return pack_w4_host((q + 8).byte(), s)


def install_numeric(graph, w):
    from rpu_backend.adapters.qwen4_moe.tp_layer_graph import projection_rows
    from rpu_backend.adapters.qwen4_moe.checkpoint_weights import Weights
    from rpu_backend.adapters.qwen4_moe.text_model import phases

    projections = projection_rows(w, 0)
    if graph is None:
        for i, n in enumerate((12800, 2048, 512, 8192, 512, 8192, 1024, 2048)):
            q, s = projections[2 * i : 2 * i + 2]
            if q.shape[0] != n or s.shape != (32, n * q.shape[1] // 512):
                raise ValueError("invalid packed layer projection")
        return
    aux = Weights.gdn_aux(w, w.prefix + ".linear_attn")
    norms = [(1 + w.param(side + "_hyper_connection.hc_norm")).half().to("rpu") for side in ("attn", "mlp")]
    router = w.raw("mlp.gate").view(8, 32, 2048)
    gate = w.raw("mlp.shared_expert_gate").expand(8, 16, 2048)
    combined = torch.cat((router, gate), dim=1).flatten(0, 1)
    common = [*norms, *w.prepare(combined, "w8"), *w.packed_experts]
    linear = [*aux, *common]
    # Run the same GDN a second time with an all-zero MLP input. Subtract
    # these two graph outputs to measure the MoE branch independently.
    muted = linear.copy()
    muted[3] = torch.zeros(4, 2048, dtype=torch.half).to("rpu")
    # install_sharded_stack requires a complete model. Only layers 0 and 1
    # are executed in this case, both with the same initial GDN state.
    rope = [t.view(2064, 32).half().to("rpu") for t in phases(torch.arange(2064))]
    attention = [torch.ones(512, dtype=torch.half).to("rpu"), *rope, *common]
    att = [*w.prepare(torch.zeros(9216, 2048), "w4"), *projections[2:]]
    graph.set_fast_stack(True)
    graph.install_sharded_stack(
        [linear, muted, linear, attention] * 10,
        torch.arange(256, dtype=torch.half).to("rpu"),
        [projections, projections, projections, att] * 10,
    )


def numeric_input(tag):
    # Make the four streams correlated but unequal. A/B flips the leading
    # coordinate used by the router and changes both recurrent inputs.
    x = torch.randn(1, 1, 2048) * 0.25 + torch.randn(1, 4, 2048) * 0.06
    x[:, :, 0] = 0.6 if tag == 0 else -0.6
    return (
        x.half().float(),
        (torch.randn(3, 8192) * 0.13).half().float(),
        (torch.randn(32, 128, 128) * 0.002).half().float(),
    )


def reference_layer(w, x, history, carry):
    from rpu_backend.adapters.qwen4_moe.text_model import Text

    model = Text(w, None, native_decode=False)
    key = w.prefix + ".linear_attn"
    state = {key: (history, carry)}
    mixed, alpha = model.hc(x, w.prefix + ".attn_hyper_connection")
    recurrent = model.gdn(mixed, key, state)[:, None] * alpha
    after = x + recurrent
    mixed, alpha = model.hc(after, w.prefix + ".mlp_hyper_connection")
    ids = w.linear(mixed, "mlp.gate").topk(8).indices.flatten().sort().values
    routed = torch.cat([w.expert(mixed, str(i)) for i in ids.tolist()])
    moe = model.moe(mixed, w.prefix + ".mlp")[:, None] * alpha
    history, carry = state[key]
    return (
        dict(
            hidden=(after + moe)[0],
            gdn_residual=recurrent[0],
            moe_residual=moe[0],
            history=history,
            carry=carry,
            routed=routed,
        ),
        mixed,
        ids,
    )


def run_numeric(args, device):
    from rpu_backend.adapters.qwen4_moe.checkpoint_weights import pack_gdn, unpack_gdn

    graph = torch.classes.rpu.Qwen4Decode(True, False) if device == "rpu" else None
    if graph is not None and not args.baseline:
        graph.set_indexed_m1(True)
    w = LogicalLayer(device)
    install_numeric(graph, w)
    inputs = [numeric_input(tag) for tag in (0, 1)]
    refs = [reference_layer(w, *data) for data in inputs]
    references = []
    for tag, (ref, _, ids) in enumerate(refs):
        if ids.tolist() != sorted(ROUTES[8 * tag : 8 * (tag + 1)]):
            raise AssertionError("synthetic route margin was lost")
        if not all(torch.isfinite(x).all() and x.abs().max() > 0 for x in ref.values()):
            raise FloatingPointError("degenerate CPU reference")
        record = dict(
            tag=tag, expert_ids=ids.tolist(), rms={k: v.square().mean().sqrt().item() for k, v in ref.items()}
        )
        report("cpu_reference", **record)
        references.append(record)
    summary = dict(
        case="numeric", device=device, position=args.position, measured=graph is not None, cpu_reference=references
    )
    if graph is None:
        return summary, []

    def step(tag):
        x, history, carry = inputs[tag]
        ref, mixed, ids = refs[tag]
        bank = pack_gdn(history, carry).to("rpu")
        hidden, next_state = graph.stack(x.view(1, -1), 0, 1, args.position, [bank])
        muted, _ = graph.stack(x.view(1, -1), 1, 1, args.position, [bank])
        routed = graph.routed(mixed.contiguous(), ids, w.packed_experts)

        def inspect():
            history, carry = unpack_gdn(next_state)
            actual = dict(
                hidden=hidden.view(4, 2048),
                gdn_residual=muted.view(4, 2048) - x[0],
                moe_residual=(hidden - muted).view(4, 2048),
                history=history,
                carry=carry,
                routed=routed,
            )
            return {name: metrics(t, ref[name]) for name, t in actual.items()}

        return inspect

    samples = exercise(graph, "numeric", args.rounds, step)
    return dict(summary, stats=stats(graph)), samples


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", type=int, default=4096)
    parser.add_argument("--case", choices=("chain", "numeric", "layer", "session", "all"), default="chain")
    parser.add_argument(
        "--rounds",
        type=int,
        choices=range(4, 11),
        default=5,
        help="Alternating A/B calls for layer, session, all and numeric",
    )
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--check-layout", action="store_true", help="Host only, without device execution")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path, help="Prior native chain report for the same position and seed")
    args = parser.parse_args(argv)
    limit = 8192 - (STEPS if args.case == "chain" else 1)
    if not 1 <= args.position <= limit:
        parser.error(f"--position must be in [1,{limit}]")
    if args.compare and (args.case != "chain" or args.check_layout):
        parser.error("--compare requires a device chain run")
    if "RPU_CHUNK_FORCE_UNSAFE" in os.environ:
        raise ValueError("Unset RPU_CHUNK_FORCE_UNSAFE")
    if args.output and args.output.exists():
        raise ValueError("Use a fresh --output file")
    reference = json.loads(args.compare.read_text())["summary"] if args.compare else None
    if reference and (
        reference["position"] != args.position or reference["steps"] != STEPS or reference["seed"] != 73
    ):
        raise ValueError("Probe comparison requires identical position, step count and seed")
    torch.manual_seed(73)
    device = "cpu" if args.check_layout else "rpu"
    if device == "rpu":
        from rpu_backend import _cpp_ext
        from rpu_backend._native_loader import require_native_backend

        require_native_backend()
        _cpp_ext.qwen4_check_programs()
        torch.rpu.set_caching_allocator(True)
    report(
        "start",
        scope="shared synthetic TP8 M1",
        case=args.case,
        position=args.position,
        device=device,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
    )
    if args.case == "numeric":
        summary, samples = run_numeric(args, device)
    else:
        graph, bind = make_weights(device, args.case != "layer")
        # Match the public adapter's optimized M1 head before the first capture.
        if graph is not None and bind is not None and not args.baseline:
            from rpu_backend.adapters.qwen4_moe import _install_m1_plan

            _install_m1_plan(graph)
        if device == "cpu":
            summary, samples = dict(case=args.case, device=device, measured=False), []
        elif args.case == "chain":
            state = make_state(args.position, device, STEPS)
            session = _cpp_ext.Qwen4Session(graph, dict(bind, optimize_m1=not args.baseline))
            summary, samples = run_chain(session, graph, state, not args.baseline)
        else:
            summary, samples = run_smoke(args, graph, bind, _cpp_ext.Qwen4Session)
    if reference:
        summary["matches_reference"] = reference["sha256"] == summary["sha256"]
        summary["speedup_vs_reference"] = summary["tps"] / reference["tps"]
    report("summary", **summary)
    if args.output:
        with args.output.open("x") as writer:
            json.dump(dict(summary=summary, samples=samples), writer, allow_nan=False, indent=2)
            writer.write("\n")
    if reference and not summary["matches_reference"]:
        raise AssertionError("Native output tokens differ from reference")


if __name__ == "__main__":
    main()
