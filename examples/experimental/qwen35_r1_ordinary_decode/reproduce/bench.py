"""Benchmark the pinned Qwen3.5-9B-Base TP8 W4 G128 runtime."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from time import perf_counter
import tomllib
from unittest.mock import patch

import torch

from examples.common.generation import _cpu_fp32_argmax_token, _reset_generation_cache
from examples.common.measurement import _close
from rpu_backend.adapters.qwen3_5 import Qwen3_5Adapter, text
from rpu_backend.adapters.qwen3_5.cores import core_topology, is_dense_9b_vl_candidate
from rpu_backend.adapters.qwen3_5.quant_scope import (
    W4A16_PGRP, is_full_from_layer_types, resolve_quant_config, resolve_quant_specs,
)
from rpu_backend.api import Qwen3_5Cache, RPUModelForConditionalGeneration
from rpu_backend.api.qwen3_5_inputs import _ordinary_decode_embedding_cpu
from rpu_backend.graph import GraphSignature
from rpu_backend.quant import int4_pgrp_pack as pack

HERE = Path(__file__).resolve().parent
PROMPT_SHA = "a10969c54362c042e6ae278824a471d117f57911482fde01e54ea2fb3fc69edb"
VOCAB = 248320
CONTEXT = 2048
PREFILL = 256
original_retained = text._public_retained_prefill


def g128_retained(config, execution_config=None, *, public_owner=False, vision_admitted=False):
    if original_retained(config, execution_config, public_owner=public_owner, vision_admitted=vision_admitted):
        return True
    return (public_owner and not vision_admitted and is_dense_9b_vl_candidate(config)
            and core_topology(execution_config).num_cores == 8 and has_uniform_g128(config))


def has_uniform_g128(config):
    types = config.text_config.layer_types
    specs = resolve_quant_specs(is_full_from_layer_types(types), resolve_quant_config(config))
    return len(specs) == 248 and all(
        spec.method == W4A16_PGRP and spec.group_size == 128 for spec in specs.values())


def pack_head(weight, group_size, *, num_cores):
    # Same offline RTN as the trunk, packing the full vocabulary at cold install.
    n, k = weight.shape
    if (n, k, num_cores, group_size) != (VOCAB, 4096, 8, 32):
        raise ValueError("this G128 experiment requires the 9B TP8 vocabulary head")
    shape = pack.w4_storage_shape(n, k, 1, num_cores)
    packed = torch.empty(shape, dtype=torch.uint8).reshape(-1)
    scales = torch.empty(k // 128, num_cores, n // num_cores, dtype=torch.float16)
    per_core = weight.reshape(num_cores, n // num_cores, k)
    for start in range(0, n // num_cores, 256):
        stop = min(start + 256, n // num_cores)
        block = per_core[:, start:stop].reshape(-1, k)
        codes, scale, _ = pack.quantize_int4_group_wise(block, 128)
        packed[start * k * num_cores // 2:stop * k * num_cores // 2] = pack.swizzle_pack_int4_pgrp(
            codes, partition=1, num_cores=num_cores)
        scales[:, :, start:stop] = scale.reshape(k // 128, num_cores, -1)
    return packed.reshape(shape), pack.swizzle_int4_pgrp_scale(scales.reshape(k // 128, n), 128, 1, num_cores)


def digest(tensors):
    sha = hashlib.sha256()
    for value in tensors:
        if value.numel():
            cpu = value.detach().cpu().contiguous()
            if not bool(cpu.isfinite().all()):
                raise ValueError("non-finite output or cache state")
            sha.update(cpu.numpy().tobytes())
    return sha.hexdigest()


def prefill(model, cache, ids, steps):
    _reset_generation_cache(model, cache, ids, steps, plain_prefill=True)
    start = perf_counter()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
    logits = out.logits[:, -1].detach().cpu().float()
    token = _cpu_fp32_argmax_token(logits)
    return token, logits, (perf_counter() - start) * 1000


def decode(model, cache, first_token, steps, observe):
    ops = torch.ops.rpu
    fusion = model.model
    inner = fusion.language_model
    state = inner._rpu_qwen3_5
    handle = state.handle
    # First ordinary decode establishes the public one-row execution plan.
    start = perf_counter()
    first = model(input_ids=first_token, past_key_values=cache, use_cache=True, return_dict=True)
    token = _cpu_fp32_argmax_token(first.logits[:, -1])
    latencies = [(perf_counter() - start) * 1000]
    tokens = [first_token, token]
    observe(1, first.logits[:, -1])
    logits = torch.empty((1, VOCAB), dtype=torch.float16, device="rpu")
    if cache.position != PREFILL + 1:
        raise RuntimeError("unexpected first decode position")
    phase_op = ops.qwen35_set_m1_gdn_residency_phase
    empty = torch.empty(0)
    try:
        state.graph_cache.clear()
        ops.qwen35_set_m1_fold_q(handle, True)
        ops.qwen35_set_m1_gdn_front(handle, True)
        ops.qwen35_set_m1_gdn_conv(handle, True)
        ops.qwen35_set_m1_gdn_preload(handle, True)
        ops.qwen35_set_m1_mlp_probe(handle, 3)
        ops.qwen35_set_m1_unique_kv(handle, True)
        ops.qwen35_set_m1_gdn_ba(handle, True)
        ops.qwen35_set_m1_head_probe(handle, model._lm_head_w_rpu_keepalive,
                                     model._lm_head_scale_rpu_keepalive, logits)
        signatures, descriptors = {}, {}
        for side in (1, 2, 3):
            phase_op(handle, side)
            descriptors[side] = ops.qwen3_5_resolve_decode_stage_descriptor(handle)
            signatures[side] = GraphSignature(op_id=f"qwen35_gdn_resident_{side}",
                                               shapes=[1, 4096], dtypes=[torch.float16])
        phase_op(handle, 0)
        phase = 0
        for step in range(2, steps + 1):
            start = perf_counter()
            side = 1 if step == 2 else 3 if step == steps else 2
            position = cache.position
            hidden = _ordinary_decode_embedding_cpu(fusion, inner.embed_tokens, token, position)
            hidden = (inner.embed_tokens(token.to("rpu")).half().contiguous()
                      if hidden is None else hidden.to("rpu"))
            if side != phase:
                phase_op(handle, side)
                phase = side
            with state.graph_cache.capture(signatures[side]):
                ops.qwen3_5_forward(handle, hidden, cache.k_caches, cache.v_caches, cache.gdn_states,
                                     cache.conv_states, None, position, True, 0, descriptors[side])
            cache.update_position(1)
            token = ops.qwen35_m1_exact_top1(logits).reshape(1, 1)
            latencies.append((perf_counter() - start) * 1000)
            tokens.append(token)
            observe(step, logits)
        if cache.position != PREFILL + steps:
            raise RuntimeError("unexpected final decode position")
        return latencies, tokens
    finally:
        phase_op(handle, 0)
        ops.qwen35_set_m1_gdn_preload(handle, False)
        ops.qwen35_set_m1_gdn_conv(handle, False)
        ops.qwen35_set_m1_head_probe(handle, empty, empty, empty)
        state.graph_cache.clear()
        ops.qwen35_set_m1_mlp_probe(handle, 0)
        ops.qwen35_set_m1_unique_kv(handle, False)
        ops.qwen35_set_m1_gdn_ba(handle, False)
        ops.qwen35_set_m1_fold_q(handle, False)
        ops.qwen35_set_m1_gdn_front(handle, False)


def request(model, cache, ids, steps, *, sample_logits=False, carry=True):
    token, first_logits, ttft_ms = prefill(model, cache, ids, steps)
    samples = {}
    # Sample only in a separate validation request, outside performance measurement.
    checkpoints = {0, 8, 64, 768, steps} if sample_logits else {0, steps}

    def observe(step, logits):
        if step in checkpoints:
            samples[str(step)] = digest([logits.float() if logits.device.type == "cpu" else logits.cpu().float()])

    observe(0, first_logits)
    latencies, tokens = decode(model, cache, token, steps, observe)
    counter = torch.ops.rpu.qwen3_5_checked_decode_replay_counters(
        model.model.language_model._rpu_qwen3_5.handle)
    token_tensor = torch.cat(tokens, dim=1)
    result = dict(ttft_ms=ttft_ms, decode_ms=sum(latencies), decode_steps=steps,
                  output_tokens=token_tensor.numel(), token_sha256=digest([token_tensor]),
                  checked_replay=list(counter), logit_sha256=samples)
    if carry:
        result.update(gdn_sha256=digest(cache.gdn_states), conv_sha256=digest(cache.conv_states))
    return result, latencies


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("current", "retain"), required=True)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--steps", type=int, default=1792)
    parser.add_argument("--quality-steps", type=int, default=1792)
    args = parser.parse_args()
    if args.runs < 1 or not (4 <= args.steps <= 1792 and 4 <= args.quality_steps <= 1792):
        parser.error("need at least one run and 4–1792 decode steps")
    if os.environ.get("QWEN35_W4_CHECKED_REPLAY") != "1":
        parser.error("use run.sh to configure the experimental environment")

    config = tomllib.loads((HERE.parent / "fp16_p256_d1792.toml").read_text())
    ids = torch.tensor([config["input"]["prompt_token_ids"]], dtype=torch.long)
    if ids.shape != (1, PREFILL) or digest([ids]) != PROMPT_SHA:
        raise ValueError("P256 token fixture mismatch")
    torch.set_num_threads(8)
    settings = config["rpu_execution"]
    retain = args.arm == "retain"
    main_retained = g128_retained if retain else original_retained
    model = None
    try:
        with patch.object(text, "_public_retained_prefill", main_retained), patch.object(
                pack, "quantize_pack_int4_pgrp_col_bounded", pack_head):
            start = perf_counter()
            raw = RPUModelForConditionalGeneration.from_pretrained(
                str(args.checkpoint), dtype=torch.float16, local_files_only=True,
                rpu_execution=settings, quantization="lm_head_w4a16")
            if not has_uniform_g128(raw.config):
                raise ValueError("use the uniform G128 checkpoint")
            model = Qwen3_5Adapter(raw, rpu_execution=settings).to_rpu(max_seq_len=CONTEXT)
            load_s = perf_counter() - start
        state = model.model.language_model._rpu_qwen3_5
        if state.public_retained_prefill != retain or model._lm_head_scale_rpu_keepalive.shape[0] != 128:
            raise RuntimeError("unexpected prefill or head layout")
        cache = Qwen3_5Cache.from_model(model, max_seq_len=CONTEXT)
        if any(t.dtype != torch.float16 for t in cache.k_caches + cache.v_caches if t.numel()):
            raise RuntimeError("the benchmark requires FP16 KV")
        torch.ops.rpu.qwen35_m1_keep_prefill_plan(retain)
        for _ in range(2):
            request(model, cache, ids, 64, carry=False)
        results, steps = [], []
        for _ in range(args.runs):
            result, latencies = request(model, cache, ids, args.steps)
            if result["checked_replay"][1] == 0 or result["checked_replay"][-1] != 0:
                raise RuntimeError(f"checked replay was not admitted: {result['checked_replay']}")
            result["decode_tok_s"] = 1000 * args.steps / result["decode_ms"]
            results.append(result)
            steps.extend(latencies)
            print(f"{args.arm}: {result['decode_tok_s']:.3f} tok/s, TTFT {result['ttft_ms']:.2f} ms",
                  flush=True)
        quality, _ = request(model, cache, ids, args.quality_steps, sample_logits=True)
        rates = dict(decode_tok_s=1000 * args.steps / median(r["decode_ms"] for r in results),
                     ttft_ms=median(r["ttft_ms"] for r in results),
                     step_p95_ms=sorted(steps)[math.ceil(.95 * len(steps)) - 1])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(
            arm=args.arm, prompt_sha256=PROMPT_SHA, load_seconds=load_s, p50=rates,
            runs=results, quality=quality), indent=2, allow_nan=False) + "\n")
    finally:
        if model is not None:
            _close(model, target="qwen3_5")


if __name__ == "__main__":
    main()
