#!/usr/bin/env python3
"""Benchmark LightNav-0 on RPU with a session-local ViT tubelet cache."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any


OUTPUT_TOKENS = 5
MAX_PREFILL_TOKENS = 4176
DEFAULT_HISTORIES = (8,)
VISION_CACHE_ENTRIES = 1024
VISION_CACHE_ATOL = 1e-3
_POOL_EXECUTOR = None


def parse_histories(value: str) -> tuple[int, ...]:
    histories = tuple(int(item) for item in value.split(",") if item.strip())
    if not histories or any(item < 1 for item in histories):
        raise argparse.ArgumentTypeError(
            "history frames must be a comma-separated list of positive values"
        )
    return histories


def _select_input_window(frames, history_frames: int, offset: int):
    window = frames[offset : offset + history_frames + 1]
    if len(window) != history_frames + 1:
        raise RuntimeError("insufficient frames for history plus current frame")
    return window


class _HistoryOnlyCache:
    """Keep every tubelet except the one containing the current frame."""

    def __init__(self, cache, current_frame_id: int):
        self._cache = cache
        self._current_frame_id = current_frame_id
        self._pooled_segments = OrderedDict()

    def __getattr__(self, name):
        return getattr(self._cache, name)

    def put(self, key, value) -> None:
        if self._current_frame_id not in key[:2]:
            self._cache.put(key, value)

    def get_pooled_segment(self, key):
        value = self._pooled_segments.get(key)
        if value is not None:
            self._pooled_segments.move_to_end(key)
        return value

    def put_pooled_segment(self, key, value) -> None:
        tubelet_keys = key[0]
        if any(self._current_frame_id in tubelet[:2] for tubelet in tubelet_keys):
            return
        self._pooled_segments[key] = value
        self._pooled_segments.move_to_end(key)
        if len(self._pooled_segments) > self._cache.max_entries:
            self._pooled_segments.popitem(last=False)


def _pool_executor():
    global _POOL_EXECUTOR
    if _POOL_EXECUTOR is None:
        _POOL_EXECUTOR = ThreadPoolExecutor(max_workers=1)
    return _POOL_EXECUTOR


def _get_pooled_tubelet(cache, key):
    if hasattr(cache, "get_pooled_segment"):
        return cache.get_pooled_segment(((key[0],), key[1], key[2]))
    pooled = getattr(cache, "_rpu_pooled_tubelets", None)
    if pooled is None:
        return None
    value = pooled.get(key)
    if value is not None:
        pooled.move_to_end(key)
    return value


def _put_pooled_tubelet(cache, key, value) -> None:
    if hasattr(cache, "put_pooled_segment"):
        cache.put_pooled_segment(((key[0],), key[1], key[2]), value)
        return
    pooled = getattr(cache, "_rpu_pooled_tubelets", None)
    if pooled is None:
        pooled = OrderedDict()
        cache._rpu_pooled_tubelets = pooled
    pooled[key] = value
    pooled.move_to_end(key)
    if len(pooled) > getattr(cache, "max_entries", VISION_CACHE_ENTRIES):
        pooled.popitem(last=False)


def _pool_one_tubelet(entry, unit, factor, merge_size, pool):
    import torch

    grid = torch.tensor([[1, int(unit["h"]), int(unit["w"])]], dtype=torch.long)
    return pool(
        entry.base_embed,
        grid,
        spatial_factor=factor,
        merge_size=merge_size,
        deepstack_embeds=entry.deepstack_embeds,
    )


def _prepare_prompt(inputs: dict[str, Any]):
    labels = inputs["labels"]
    answer = (labels != -100).nonzero(as_tuple=False)
    if answer.numel() == 0:
        raise RuntimeError("LightNav processor did not mark an answer boundary")
    answer_start = int(answer[0].item())
    input_ids = inputs["input_ids"][:answer_start].unsqueeze(0)
    attention_mask = inputs["attention_mask"][:answer_start].unsqueeze(0)
    return input_ids, attention_mask, None


def _pool_cached_deepstack(model, plan, raw_grid, pool_factors, merge_size, pool):
    import torch
    from rpu_backend.adapters.qwen3_vl.vision import _finish_deepstack_on_device

    visual = model.model.visual
    entries = [plan.cached_map[unit["key"]] for unit in plan.unit_desc]
    base = torch.cat([entry.base_embed for entry in entries])
    # R1's FP16 CPU GELU rounds differently at different input shapes.
    # Complete DeepStack with the current window in its original order.
    preactivations = [
        torch.cat([entry.deepstack_embeds[index] for entry in entries])
        for index in range(len(visual.deepstack_merger_list))
    ]
    deepstack = _finish_deepstack_on_device(visual, preactivations)
    base, grid, deepstack = pool(
        base, raw_grid, pool_factors, merge_size, deepstack_embeds=deepstack,
    )
    lengths = (grid.prod(-1) // (merge_size * merge_size)).tolist()
    return {
        "pooler_output_parts": list(base.split(lengths)),
        "deepstack_feature_parts": [list(layer.split(lengths)) for layer in deepstack],
        "cached_prefix_parts": 0,
    }, grid


def _cache_vision(
    model,
    processor,
    cache,
    sample: dict[str, Any],
    inputs: dict[str, Any],
    prefetch_latest: bool = False,
    *,
    prefetch_first: bool = False,
    split_misses: bool = False,
):
    import torch
    from lightnav.inference.vit_cache import CachedTubeletEmbeds
    from lightnav.processing import post_vit_spatial_pool

    pixels = inputs["pixel_values_videos"]
    if pixels.ndim == 3:
        pixels = pixels.squeeze(0)
    raw_grid = inputs.get("_original_video_grid_thw", inputs["video_grid_thw"])
    merge_size = int(processor.video_processor.merge_size)
    frame_indices = [
        [int(value) for value in segment["frame_indices"]]
        for segment in sample["video_segments"]
    ]
    lookup_started = time.perf_counter()
    plan = cache.collect_misses(
        pixels, raw_grid.tolist(), frame_indices, merge_size=merge_size,
    )
    lookup_ms = (time.perf_counter() - lookup_started) * 1000
    pool_factors = inputs.get("_post_vit_pool_factors")
    if pool_factors is None:
        pool_factors = torch.ones(raw_grid.shape[0], dtype=torch.long)

    cache_preactivations = sample.get("_rpu_cache_deepstack_preactivations", False)
    vit_units = list(plan.missing_units)
    if (prefetch_latest or prefetch_first) and plan.unit_desc:
        current = plan.unit_desc[-1]
        key = current["key"]
        missing = next(
            (unit for unit in plan.missing_units if unit["key"] == key), None
        )
        if missing is not None and key[0] != key[1]:
            frame_index = 0 if prefetch_first else 1
            frame = key[frame_index]
            prefetch_key = (frame, frame, key[2], key[3])
            if prefetch_key not in cache.cached_keys():
                temporal = int(processor.video_processor.temporal_patch_size)
                patch = int(processor.video_processor.patch_size)
                columns = int(missing["pixels"].shape[1])
                frame_columns = patch * patch
                if temporal != 2 or columns % (temporal * frame_columns):
                    raise RuntimeError(
                        "LightNav frame prefetch requires temporal_patch_size=2 "
                        "and canonical packed video patches"
                    )
                channels = columns // (temporal * frame_columns)
                packed = missing["pixels"].reshape(
                    -1, channels, temporal, patch, patch
                )
                duplicate = packed[:, :, frame_index : frame_index + 1, :, :].expand(
                    -1, -1, temporal, -1, -1
                ).contiguous().reshape_as(missing["pixels"])
                vit_units.append({
                    **missing, "key": prefetch_key, "pixels": duplicate,
                })

    vit_ms = 0.0
    if vit_units:
        miss_grid_rows = list(plan.miss_grid_rows)
        if len(vit_units) != len(plan.missing_units):
            unit = vit_units[-1]
            miss_grid_rows.append([1, int(unit["h"]), int(unit["w"])])
        vit_started = time.perf_counter()
        requested_keys = {unit["key"] for unit in plan.missing_units}
        batches = [(vit_units, miss_grid_rows)]
        if split_misses and len(vit_units) == 2:
            batches = [([unit], [row]) for unit, row in zip(vit_units, miss_grid_rows)]
        for units, grid_rows in batches:
            miss_grid = torch.tensor(grid_rows, dtype=torch.long)
            with torch.no_grad():
                pixel_batch = (units[0]["pixels"].contiguous() if len(units) == 1
                               else torch.cat([unit["pixels"] for unit in units]))
                options = {"_rpu_return_deepstack_preactivations": True} if cache_preactivations else {}
                output = model.model.visual(pixel_batch, grid_thw=miss_grid, **options)
            base = output.pooler_output.detach().to("cpu", dtype=torch.float16)
            deepstack = [
                value.detach().to("cpu", dtype=torch.float16)
                for value in output.deepstack_features
            ]
            split_sizes = [int(unit["out_len"]) for unit in units]
            base_parts = torch.split(base, split_sizes, dim=0)
            deep_parts = [torch.split(value, split_sizes, dim=0) for value in deepstack]
            for index, unit in enumerate(units):
                entry = CachedTubeletEmbeds(
                    base_embed=base_parts[index].contiguous(),
                    deepstack_embeds=[layer[index].contiguous() for layer in deep_parts],
                )
                cache.put(unit["key"], entry)
                if unit["key"] in requested_keys:
                    plan.cached_map[unit["key"]] = entry
        vit_ms = (time.perf_counter() - vit_started) * 1000

    if cache_preactivations:
        pool_started = time.perf_counter()
        precomputed, grid = _pool_cached_deepstack(
            model, plan, raw_grid, pool_factors, merge_size, post_vit_spatial_pool,
        )
        if not torch.equal(grid, inputs["video_grid_thw"]):
            raise RuntimeError("pooled DeepStack grid differs from the processor grid")
        return precomputed, plan.hit, plan.miss, {
            "vision_lookup_ms": lookup_ms,
            "vision_vit_ms": vit_ms,
            "vision_pool_ms": (time.perf_counter() - pool_started) * 1000,
            "vision_pool_wait_ms": 0.0,
            "vision_pool_async_submits": 0,
            "vision_prefetches": len(vit_units) - len(plan.missing_units),
        }

    pending = getattr(cache, "_rpu_pending_pooled_tubelets", None)
    if pending is None:
        pending = {}
        cache._rpu_pending_pooled_tubelets = pending
    for key, future in list(pending.items()):
        if future.done():
            _put_pooled_tubelet(cache, key, future.result())
            del pending[key]

    async_submits = 0
    async_factors = {int(value.item()) for value in pool_factors if int(value.item()) > 1}
    for unit in vit_units:
        entry = plan.cached_map.get(unit["key"])
        if entry is None:
            continue
        for factor in async_factors:
            key = (unit["key"], factor, merge_size)
            if _get_pooled_tubelet(cache, key) is None and key not in pending:
                pending[key] = _pool_executor().submit(
                    _pool_one_tubelet,
                    entry,
                    unit,
                    factor,
                    merge_size,
                    post_vit_spatial_pool,
                )
                async_submits += 1

    base_parts: list[Any] = []
    deepstack_parts: list[list[Any]] = [[], [], []]
    pooled_grids: list[Any] = []
    offset = 0
    pool_wait_ms = 0.0
    pool_started = time.perf_counter()
    for segment_index, row in enumerate(raw_grid):
        tubelets = int(row[0].item())
        segment_units = plan.unit_desc[offset : offset + tubelets]
        entries = [
            plan.cached_map[unit["key"]]
            for unit in segment_units
        ]
        offset += tubelets
        factor = int(pool_factors[segment_index].item())
        pooled_units = []
        for unit, entry in zip(segment_units, entries):
            key = (unit["key"], factor, merge_size)
            pooled_unit = _get_pooled_tubelet(cache, key)
            if pooled_unit is None:
                future = pending.get(key)
                if future is None:
                    future = _pool_executor().submit(
                        _pool_one_tubelet,
                        entry,
                        unit,
                        factor,
                        merge_size,
                        post_vit_spatial_pool,
                    )
                    pending[key] = future
                wait_started = time.perf_counter()
                pooled_unit = future.result()
                pool_wait_ms += (time.perf_counter() - wait_started) * 1000
                del pending[key]
                _put_pooled_tubelet(cache, key, pooled_unit)
            pooled_units.append(pooled_unit)
        pooled_grid = pooled_units[0][1].clone()
        pooled_grid[0, 0] = tubelets
        if len(pooled_units) == 1:
            pooled, _, pooled_deepstack = pooled_units[0]
        else:
            pooled = torch.cat([value[0] for value in pooled_units], dim=0)
            pooled_deepstack = [
                torch.cat([value[2][layer] for value in pooled_units], dim=0)
                for layer in range(3)
            ]
        if pooled_deepstack is None or len(pooled_deepstack) != 3:
            raise RuntimeError("LightNav ViT must return three DeepStack levels")
        base_parts.append(pooled.contiguous())
        pooled_grids.append(pooled_grid)
        for layer, value in enumerate(pooled_deepstack):
            deepstack_parts[layer].append(value.contiguous())

    final_grid = torch.cat(pooled_grids, dim=0)
    expected_grid = inputs["video_grid_thw"]
    if not torch.equal(final_grid, expected_grid):
        raise RuntimeError(
            f"cached pooled grid {final_grid.tolist()} != processor grid "
            f"{expected_grid.tolist()}"
        )
    pool_ms = (time.perf_counter() - pool_started) * 1000
    return {
        "pooler_output_parts": base_parts,
        "deepstack_feature_parts": deepstack_parts,
        "cached_prefix_parts": 0,
    }, plan.hit, plan.miss, {
        "vision_lookup_ms": lookup_ms,
        "vision_vit_ms": vit_ms,
        "vision_pool_ms": pool_ms,
        "vision_pool_wait_ms": pool_wait_ms,
        "vision_pool_async_submits": async_submits,
        "vision_prefetches": len(vit_units) - len(plan.missing_units),
    }


def _generate_five(
    model, input_ids, prefill: dict[str, Any], cache,
    draft_tokens: list[int] | None = None,
    timing: dict[str, Any] | None = None,
    *, bf16_logits: bool = False,
):
    import torch

    def next_token(logits, step=0):
        from rpu_backend.api import greedy_token_ids

        candidates = None
        if getattr(model, "_rpu_lightnav_constrained_head_enabled", False):
            candidates = model._rpu_lightnav_position_token_ids[step]
            logits = logits[..., : candidates.numel()]
            biases = getattr(model, "_rpu_lightnav_position_logit_biases", None)
            if biases is not None:
                logits = logits + biases[step]
        if bf16_logits:
            logits = logits.to("cpu", dtype=torch.bfloat16)
        token = greedy_token_ids(logits)
        if candidates is not None:
            token = candidates.index_select(0, token.reshape(-1)).reshape(token.shape)
        return token

    if input_ids.shape[1] + OUTPUT_TOKENS > cache.max_seq_len:
        raise RuntimeError("LightNav prompt outgrew the stable RPU KV cache")
    if draft_tokens is not None:
        if len(draft_tokens) != OUTPUT_TOKENS:
            raise ValueError("LightNav history draft must contain five tokens")
        draft_prefix = torch.tensor(
            draft_tokens[:-1], dtype=input_ids.dtype, device=input_ids.device,
        ).unsqueeze(0)
        verify_ids = torch.cat((input_ids, draft_prefix), dim=1)
        verify_prefill = dict(prefill)
        for key, value in (("attention_mask", 1), ("mm_token_type_ids", 0)):
            current = verify_prefill[key]
            if current is None:
                continue
            suffix = current.new_full((current.shape[0], OUTPUT_TOKENS - 1), value)
            verify_prefill[key] = torch.cat((current, suffix), dim=1)
        cache.reset_to_position(0)
        verify_started = time.perf_counter()
        with torch.no_grad():
            upload_started = time.perf_counter()
            verify_ids = verify_ids.to("rpu")
            if timing is not None:
                timing["prefill_upload_ms"] = (
                    time.perf_counter() - upload_started
                ) * 1000
            model_started = time.perf_counter()
            output = model(
                input_ids=verify_ids,
                past_key_values=cache,
                logits_to_keep=OUTPUT_TOKENS,
                use_cache=True,
                return_dict=True,
                **verify_prefill,
            )
            if timing is not None:
                timing["prefill_model_ms"] = (
                    time.perf_counter() - model_started
                ) * 1000
            predicted = [
                int(next_token(output.logits[:, index : index + 1], index).item())
                for index in range(output.logits.shape[1])
            ]
        verify_ms = (time.perf_counter() - verify_started) * 1000
        if predicted == draft_tokens:
            return predicted, verify_ms, 0.0, True
        text_graphs = model.model.language_model._rpu_text_graph_cache
        text_graphs.clear()
        generated, prefill_ms, decode_ms, _ = _generate_five(
            model, input_ids, prefill, cache, timing=timing, bf16_logits=bf16_logits,
        )
        text_graphs.clear()
        return generated, verify_ms + prefill_ms, decode_ms, False

    cache.reset_to_position(0)
    generated = []
    prefill_started = time.perf_counter()
    with torch.no_grad():
        upload_started = time.perf_counter()
        rpu_input_ids = input_ids.to("rpu")
        if timing is not None:
            timing["prefill_upload_ms"] = (
                time.perf_counter() - upload_started
            ) * 1000
        model_started = time.perf_counter()
        output = model(
            input_ids=rpu_input_ids,
            past_key_values=cache,
            logits_to_keep=1,
            use_cache=True,
            return_dict=True,
            **prefill,
        )
        if timing is not None:
            timing["prefill_model_ms"] = (
                time.perf_counter() - model_started
            ) * 1000
        prefill_ms = (time.perf_counter() - prefill_started) * 1000
        decode_started = time.perf_counter()
        select_ms = 0.0
        upload_ms = 0.0
        model_ms = 0.0
        model_steps = []
        for step in range(OUTPUT_TOKENS):
            step_started = time.perf_counter()
            next_id = next_token(output.logits, step)
            generated.append(int(next_id.item()))
            select_ms += (time.perf_counter() - step_started) * 1000
            if step + 1 < OUTPUT_TOKENS:
                if getattr(model, "_rpu_lightnav_constrained_head_enabled", False):
                    torch.ops.rpu.causal_decoder_set_lightnav_head_index(
                        model.model.language_model._rpu_decoder_handle, step + 1,
                    )
                upload_started = time.perf_counter()
                # BF16 ranking already returns a host ID accepted by the embedding gather.
                decode_id = next_id if bf16_logits else next_id.to("rpu")
                upload_ms += (time.perf_counter() - upload_started) * 1000
                model_started = time.perf_counter()
                output = model(
                    input_ids=decode_id,
                    past_key_values=cache,
                    logits_to_keep=1,
                    use_cache=True,
                    return_dict=True,
                )
                elapsed = (time.perf_counter() - model_started) * 1000
                model_ms += elapsed
                model_steps.append(elapsed)
        decode_ms = (time.perf_counter() - decode_started) * 1000
        if timing is not None:
            timing.update({
                "decode_select_ms": select_ms,
                "decode_upload_ms": upload_ms,
                "decode_model_ms": model_ms,
                "decode_model_step_ms": model_steps,
            })
    return generated, prefill_ms, decode_ms, None


def _tracking_inputs(processor, data_processor, sample, template):
    key = None
    segments = sample["video_segments"]
    if template is not None and len(segments) == 2 and not sample.get("slowfast_abs_frame_indices"):
        history, current = segments
        vp = processor.video_processor
        indices = history["frame_indices"]
        video = current["video"]
        if (len(indices) == 8 and len(current["frame_indices"]) == 2
                and sample.get("_skip_normalize") and data_processor.video_pool_stage == "post_vit"
                and vp.temporal_patch_size == 2 and not vp.do_resize and not vp.do_sample_frames):
            gh, gw = (n // vp.patch_size for n in video.shape[-2:])
            cached = sample["_vit_cached_keys"]
            if ((*current["frame_indices"], gh, gw) not in cached
                    and all((a, b, gh, gw) in cached for a, b in zip(indices[::2], indices[1::2]))):
                # Timestamps in a fixed tracking window are relative to each segment.
                key = (sample["conversations"][0]["value"], tuple(video.shape), video.dtype,
                       sample["video_fps"], history["pool_spatial"], history["pool_mode"])
                if template.get("key") == key:
                    pixels = vp(videos=[video], do_normalize=False, return_tensors="pt")
                    return {**template["inputs"], "pixel_values_videos": pixels["pixel_values_videos"]}

    inputs = data_processor.process_sample(sample, add_generation_prompt=True, validate_video_shapes=False)
    if key is not None:
        template.update(key=key, inputs={k: v for k, v in inputs.items() if k != "pixel_values_videos"})
    return inputs


def _run_request(
    model,
    processor,
    data_processor,
    bundle,
    cache,
    frames,
    history_frames: int,
    offset: int,
    instruction: str,
    lm_cache,
    capture_vision: bool = False,
    draft_tokens: list[int] | None = None,
    prefetch_latest: bool = False,
    *,
    first_frame_id: int | None = None,
    online_template=None,
    prefetch_first: bool = False,
    split_vision_misses: bool = False,
):
    from lightnav.inference.samples import build_tracking_sample

    if getattr(bundle, "recompute_vision", False):
        from lightnav.inference.vit_cache import VitTubeletCache

        cache = VitTubeletCache(max_entries=VISION_CACHE_ENTRIES, store_device="cpu")

    started = time.perf_counter()
    window = _select_input_window(frames, history_frames, offset)
    sample = build_tracking_sample(window, instruction, None, bundle)
    if getattr(bundle, "stable_vision_cache", False):
        sample["_rpu_cache_deepstack_preactivations"] = True
    first_frame_id = offset if first_frame_id is None else first_frame_id
    for segment in sample["video_segments"]:
        segment["frame_indices"] = [
            int(value) + first_frame_id for value in segment["frame_indices"]
        ]
    sample["_vit_cached_keys"] = cache.cached_keys()
    sample_ms = (time.perf_counter() - started) * 1000
    processor_started = time.perf_counter()
    inputs = _tracking_inputs(processor, data_processor, sample, online_template)
    processor_ms = (time.perf_counter() - processor_started) * 1000
    prepare_ms = (time.perf_counter() - started) * 1000

    vision_started = time.perf_counter()
    precomputed, hits, misses, vision_parts = _cache_vision(
        model, processor, cache, sample, inputs,
        prefetch_latest=prefetch_latest,
        prefetch_first=prefetch_first, split_misses=split_vision_misses,
    )
    vision_ms = (time.perf_counter() - vision_started) * 1000
    input_ids, attention_mask, mm_token_type_ids = _prepare_prompt(inputs)
    if input_ids.shape[1] > MAX_PREFILL_TOKENS:
        raise RuntimeError(
            f"LightNav prompt has {input_ids.shape[1]} tokens; "
            f"RPU Qwen3-VL 4B admits at most {MAX_PREFILL_TOKENS}"
        )
    generation_parts: dict[str, Any] = {}
    tokens, prefill_ms, decode_ms, draft_accepted = _generate_five(
        model,
        input_ids,
        {
            "attention_mask": attention_mask,
            "video_grid_thw": inputs["video_grid_thw"],
            "mm_token_type_ids": mm_token_type_ids,
            "rpu_precomputed_vision": precomputed,
        },
        lm_cache,
        draft_tokens,
        generation_parts,
        bf16_logits=getattr(bundle, "bf16_logits", False),
    )
    result = {
        "offset": offset,
        "input_tokens": int(input_ids.shape[1]),
        "output_tokens": len(tokens),
        "token_ids": tokens,
        "cache_hits": hits,
        "cache_misses": misses,
        "prepare_ms": prepare_ms,
        "prepare_sample_ms": sample_ms,
        "prepare_processor_ms": processor_ms,
        "vision_ms": vision_ms,
        **vision_parts,
        "prefill_ms": prefill_ms,
        "decode_5_ms": decode_ms,
        **generation_parts,
        "draft_accepted": draft_accepted,
        "total_ms": (time.perf_counter() - started) * 1000,
    }
    if capture_vision:
        result["_vision"] = precomputed
    return result


def _vision_feature_max_abs_diff(
    left: dict[str, Any], right: dict[str, Any],
) -> float:
    import torch

    difference = 0.0
    for key in ("pooler_output_parts", "deepstack_feature_parts"):
        left_parts = left[key]
        right_parts = right[key]
        if key == "deepstack_feature_parts":
            left_parts = [part for layer in left_parts for part in layer]
            right_parts = [part for layer in right_parts for part in layer]
        if len(left_parts) != len(right_parts):
            return float("inf")
        for left_part, right_part in zip(left_parts, right_parts):
            if left_part.shape != right_part.shape:
                return float("inf")
            if not torch.isfinite(left_part).all() or not torch.isfinite(right_part).all():
                return float("inf")
            difference = max(
                difference,
                float((left_part.float() - right_part.float()).abs().max().item()),
            )
    return difference


def _median(rows: list[dict[str, Any]], key: str) -> float:
    return round(statistics.median(row[key] for row in rows), 3)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {
        key: _median(rows, key)
        for key in (
            "prepare_ms", "prepare_sample_ms", "prepare_processor_ms", "vision_ms",
            "vision_lookup_ms", "vision_vit_ms", "vision_pool_ms",
            "vision_pool_wait_ms", "vision_pool_async_submits", "prefill_ms",
            "prefill_upload_ms", "prefill_model_ms", "decode_5_ms",
            "decode_select_ms", "decode_upload_ms", "decode_model_ms", "total_ms",
        )
    }
    for key in (
        "input_tokens", "output_tokens", "cache_hits", "cache_misses",
        "vision_prefetches",
    ):
        values = {row[key] for row in rows}
        if len(values) != 1:
            raise RuntimeError(f"measured requests changed {key}: {sorted(values)}")
        summary[key] = values.pop()
    summary["draft_attempts"] = sum(
        row["draft_accepted"] is not None for row in rows
    )
    summary["draft_accepts"] = sum(
        row["draft_accepted"] is True for row in rows
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lightnav-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--history-frames",
        type=parse_histories,
        default=DEFAULT_HISTORIES,
        help="comma-separated even frame counts (default: 8)",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--instruction", default="Navigate to the target and report the next action."
    )
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument(
        "--constrained-head",
        action="store_true",
        help="use the five position-specific LightNav grammar heads",
    )
    parser.add_argument(
        "--history-draft",
        action="store_true",
        help="verify the previous request's five tokens in one prefill",
    )
    parser.add_argument(
        "--vision-acc32",
        action="store_true",
        help="use FP32 accumulation in Vision linear layers",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.constrained_head:
        os.environ["RPU_LIGHTNAV_CONSTRAINED_HEAD"] = "1"
    source_dir = args.lightnav_source.expanduser().resolve() / "src"
    if not (source_dir / "lightnav/inference/vit_cache.py").is_file():
        parser.error("--lightnav-source must point to the LightNav-0 repository")
    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "eval_config.json").is_file():
        parser.error("--checkpoint must contain the LightNav-0 checkpoint")
    sys.path.insert(0, str(source_dir))
    if args.check_config:
        print(
            f"configuration OK: output_tokens={OUTPUT_TOKENS}, "
            f"history_frames={args.history_frames}"
        )
        return 0

    import torch
    from lightnav.inference.model import (
        _build_data_processor,
        _make_bundle,
        _resolve_processing_params,
    )
    from lightnav.inference.vit_cache import VitTubeletCache
    from lightnav.processing import VLNQwen3VLProcessor
    from rpu_backend.api import RPUCache, RPUModelForConditionalGeneration

    def placeholder_positions(**kwargs):
        ids = kwargs["input_ids"]
        return {
            "position_ids": torch.zeros((3, *ids.shape), dtype=torch.long),
            "rope_deltas": None,
        }

    params = _resolve_processing_params(str(checkpoint), task_type="trackvla")
    processor = VLNQwen3VLProcessor.from_pretrained(
        checkpoint, padding_side="left", local_files_only=True,
    )
    data_processor = _build_data_processor(
        processor, params, placeholder_positions,
    )
    bundle = _make_bundle(
        None, processor, data_processor, torch.device("cpu"),
        placeholder_positions, params,
    )
    model = RPUModelForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.float16,
        device="rpu",
        rpu_execution={
            "prefill": {"fast_replay": True},
            "vision": {"linear_acc32": args.vision_acc32},
        },
        local_files_only=True,
        trust_remote_code=False,
    )
    candidate_count = 0
    if args.constrained_head:
        from rpu_backend.adapters.qwen3_vl import (
            set_lightnav_constrained_lm_head,
        )

        candidate_count = len(set_lightnav_constrained_lm_head(model))
    quant_config = getattr(model.config, "quant_config", {}) or {}
    try:
        max_frames = max(args.history_frames) + 1
        frames = torch.empty((max_frames, 3, 256, 448), dtype=torch.float32)
        for index in range(max_frames):
            frames[index].fill_((index % 17) / 8.0 - 1.0)

        report = {
            "checkpoint": str(checkpoint),
            "output_tokens": OUTPUT_TOKENS,
            "graph_warmup_excluded": True,
            "repeats": args.repeats,
            "frame_count_semantics": "history_plus_current",
            "lm_head": (
                "position_grammar" if args.constrained_head else "full_vocabulary"
            ),
            "lm_head_candidates": candidate_count,
            "text_precision": quant_config.get("method", "fp16"),
            "vision_precision": (
                "fp16" if quant_config.get("vision_quantization") == "fp16"
                else quant_config.get("method", "fp16")
            ),
            "task_accuracy_evaluated": False,
            "decode_mode": (
                "verified_history_draft" if args.history_draft else "serial"
            ),
            "history": [],
        }
        for history_frames in args.history_frames:
            lm_cache = RPUCache.from_model(
                model.model.language_model,
                max_seq_len=MAX_PREFILL_TOKENS + OUTPUT_TOKENS,
            )
            # Warm the full-window RPU graphs without retaining visual features.
            warm = _run_request(
                model, processor, data_processor, bundle,
                VitTubeletCache(max_entries=VISION_CACHE_ENTRIES, store_device="cpu"), frames,
                history_frames, 0, args.instruction, lm_cache,
            )
            draft = warm["token_ids"] if args.history_draft else None
            if draft is not None:
                model.model.language_model._rpu_text_graph_cache.clear()
                warm = _run_request(
                    model, processor, data_processor, bundle,
                    VitTubeletCache(max_entries=VISION_CACHE_ENTRIES, store_device="cpu"), frames,
                    history_frames, 0, args.instruction, lm_cache,
                    draft_tokens=draft,
                )
                draft = warm["token_ids"]
            all_miss = []
            for _ in range(args.repeats):
                row = _run_request(
                    model, processor, data_processor, bundle,
                    VitTubeletCache(max_entries=VISION_CACHE_ENTRIES, store_device="cpu"), frames,
                    history_frames, 0, args.instruction, lm_cache,
                    capture_vision=not all_miss,
                    draft_tokens=draft,
                )
                all_miss.append(row)
                if args.history_draft:
                    draft = row["token_ids"]
            all_miss_vision = all_miss[0].pop("_vision")
            if any(row["cache_hits"] != 0 for row in all_miss):
                raise RuntimeError(f"history={history_frames}: all-miss cache hit")

            history_cache = _HistoryOnlyCache(
                VitTubeletCache(max_entries=VISION_CACHE_ENTRIES, store_device="cpu"),
                current_frame_id=history_frames,
            )
            # Populate history entries, then warm the one-current-tubelet graph.
            warm = _run_request(
                model, processor, data_processor, bundle, history_cache, frames,
                history_frames, 0, args.instruction, lm_cache,
                draft_tokens=draft if args.history_draft else None,
            )
            draft = warm["token_ids"] if args.history_draft else None
            warm = _run_request(
                model, processor, data_processor, bundle, history_cache, frames,
                history_frames, 0, args.instruction, lm_cache,
                draft_tokens=draft,
            )
            if args.history_draft:
                draft = warm["token_ids"]
            all_history_hit = []
            for _ in range(args.repeats):
                row = _run_request(
                    model, processor, data_processor, bundle, history_cache, frames,
                    history_frames, 0, args.instruction, lm_cache,
                    capture_vision=not all_history_hit,
                    draft_tokens=draft,
                )
                all_history_hit.append(row)
                if args.history_draft:
                    draft = row["token_ids"]
            history_hit_vision = all_history_hit[0].pop("_vision")
            if any(row["cache_misses"] != 1 for row in all_history_hit):
                raise RuntimeError(
                    f"history={history_frames}: expected only the current "
                    "tubelet to miss"
                )
            feature_diff = _vision_feature_max_abs_diff(
                all_miss_vision, history_hit_vision,
            )
            if feature_diff > VISION_CACHE_ATOL:
                raise RuntimeError(
                    f"history={history_frames}: cached history changed the "
                    "pooler or DeepStack features "
                    f"(max diff={feature_diff}, atol={VISION_CACHE_ATOL})"
                )
            report["history"].append({
                "history_frames": history_frames,
                "current_frames": 1,
                "total_raw_frames": history_frames + 1,
                "all_miss_median": _summarize(all_miss),
                "all_history_hit_median": _summarize(all_history_hit),
                "vision_features_within_tolerance": True,
                "vision_feature_max_abs_diff": feature_diff,
                "vision_feature_atol": VISION_CACHE_ATOL,
                "all_miss_measured": all_miss,
                "all_history_hit_measured": all_history_hit,
            })
            print(
                f"history={history_frames}+current: "
                f"all_miss={report['history'][-1]['all_miss_median']['total_ms']:.1f}ms, "
                f"history_hit={report['history'][-1]['all_history_hit_median']['total_ms']:.1f}ms, "
                f"hit/miss={report['history'][-1]['all_history_hit_median']['cache_hits']}/"
                f"{report['history'][-1]['all_history_hit_median']['cache_misses']}"
            )
            model.model.language_model._rpu_text_graph_cache.clear()
            model.model.visual._rpu_vision_graph_cache.clear()
            del lm_cache
    finally:
        from rpu_backend.adapters.qwen3_vl import _is_retirement_owner

        owner = getattr(model, "_qwen3_vl_retirement_owner", None)
        if not _is_retirement_owner(owner, model):
            raise RuntimeError(
                "Qwen3-VL teardown lost its actual composite retirement owner"
            )
        owner.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
