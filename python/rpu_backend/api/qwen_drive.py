"""Qwen-Drive task heads using the separately released Qwen inference source."""
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial, wraps
from pathlib import Path
from threading import RLock
from typing import NamedTuple

import torch

from .conditional_generation import RPUModelForConditionalGeneration
from .generation import greedy_token_ids
from .qwen3_5_cache import Qwen3_5Cache


def _drive_greedy(logits):
    if (logits.device.type == "rpu" and logits.dtype == torch.float16
            and logits.shape == (1, 248320) and hasattr(torch.ops.rpu, "qwen_drive_top1")):
        return torch.ops.rpu.qwen_drive_top1(logits.contiguous())
    return greedy_token_ids(logits)


def _reasoning_token(logits, endings, suppress):
    token = int(_drive_greedy(logits[:, -1]).item())
    if suppress and token in endings:
        # Only materialize a masked row when the best token would stop too early.
        if logits.device.type == "rpu" and logits.dtype == torch.float16 and logits.size(-1) == 248320:
            mask = torch.zeros((1, logits.size(-1)), dtype=logits.dtype)
            mask[0, endings] = -torch.inf
            return int(_drive_greedy(logits[:, -1] + mask.to(logits.device)).item())
        row = logits[0, -1].to(device="cpu", dtype=torch.float32, copy=True)
        row[endings] = -torch.inf
        token = int(row.argmax())
    return token


def load_backbone(checkpoint, device, max_seq_len, *, vlm_w8a16=False):
    if vlm_w8a16:
        if device != "rpu" or os.environ.get("QWEN3_5_QUANT_ALLOW_UNCERTIFIED") != "1":
            raise ValueError("Qwen-Drive VLM W8A16 requires RPU and QWEN3_5_QUANT_ALLOW_UNCERTIFIED=1")
        if not hasattr(torch.ops.rpu, "qwen3_5_vision_set_weight_scales"):
            raise RuntimeError("Qwen-Drive VLM W8A16 requires a runtime with Vision weight-scale support")
        from rpu_backend.adapters.qwen3_5.drive import quantize_drive_text_w8a16

        model = RPUModelForConditionalGeneration.from_pretrained(
            checkpoint, device="cpu", max_seq_len=max_seq_len, local_files_only=True,
        )
        quantize_drive_text_w8a16(model)
        model.config._rpu_qwen_drive_vision_w8a16 = True
        return model.to("rpu")
    if device == "rpu":
        return RPUModelForConditionalGeneration.from_pretrained(
            checkpoint, device="rpu", max_seq_len=max_seq_len, local_files_only=True,
        )

    if device != "cpu":
        raise ValueError("Qwen-Drive backbone device must be cpu or rpu")
    from rpu_backend.adapters.qwen3_5.drive import load_drive_vlm, load_drive_vlm_config

    config = load_drive_vlm_config(checkpoint, local_files_only=True)
    config.text_config.dtype = torch.float32
    return load_drive_vlm(checkpoint, config, torch.float32, local_files_only=True)


class _DevicePixels(NamedTuple):
    # Upstream plan_from_inputs moves every top-level tensor to the expert's CPU device.
    pixels: torch.Tensor


def _vision_inputs(inputs, config, device):
    ids = inputs["input_ids"]
    patches = inputs["pixel_values"]
    if isinstance(patches, _DevicePixels):
        patches = patches.pixels
    return {
        "input_ids": ids,
        "pixel_values": patches.to("rpu", dtype=torch.float16) if device == "rpu" else patches,
        "image_grid_thw": inputs["image_grid_thw"],
        "mm_token_type_ids": ids.eq(config.image_token_id).long(),
    }


def _planner_cache(cache, layers, num_kv_heads):
    if cache.num_kv_heads % num_kv_heads:
        raise ValueError("Qwen-Drive cannot recover the planner's KV head layout")
    rep = cache.num_kv_heads // num_kv_heads
    return [tuple(x[:, ::rep].transpose(1, 2).contiguous()
                  for x in cache._read_kv_layer(index)) for index in layers]


def _encode_planner_images(processor, scene):
    frames = scene.frames_in_order()
    per_view = scene.num_camera_frames
    config = processor.config
    budgets = [config.current_image_pixels if index % per_view == per_view - 1
               else config.history_image_pixels for index in range(len(frames))]
    def pixels(index):
        size = getattr(frames[index], "target_size", None)
        return size[0] * size[1] if size else budgets[index]

    # Start the largest resizes first, then assemble patches in camera and timestamp order.
    with ThreadPoolExecutor(max_workers=8) as workers:
        jobs = {i: workers.submit(processor._patchify, frames[i], budgets[i])
                for i in sorted(range(len(frames)), key=pixels, reverse=True)}
        patches, sizes = zip(*(jobs[i].result() for i in range(len(frames))))
    return (torch.cat(patches), torch.tensor([(1, height, width) for height, width in sizes]),
            [height * width // processor.merge_size**2 for height, width in sizes])


def load_planner(checkpoint, variant, *, backbone=None, backbone_device="cpu", max_seq_len=8192,
                 projection_attention_device="cpu"):
    """Load an official planning expert, optionally with a RhinoForge backbone."""
    from qwen_drive import PlanningExpert, QwenDriveConfig, QwenDriveForPlanning
    from transformers import PreTrainedModel

    if variant not in {"planner-sft", "planner-rl"}:
        raise ValueError("Qwen-Drive requires planner-sft or planner-rl")
    if projection_attention_device not in {"cpu", "rpu", "rpu-resident", "rpu-full"}:
        raise ValueError("Qwen-Drive Planner requires cpu, rpu, rpu-resident, or rpu-full")
    full = projection_attention_device == "rpu-full"
    if full and variant != "planner-sft":
        raise ValueError("The full-device Planner requires the planner-sft weights")
    resident = projection_attention_device in {"rpu-resident", "rpu-full"}
    use_rpu_planner = projection_attention_device != "cpu"
    if resident and (backbone_device != "rpu" or not hasattr(
        torch.ops.rpu, "qwen_drive_planner_resident_prefix",
    )):
        raise ValueError("Resident Planner requires an RPU backbone and native resident Planner graph")
    if use_rpu_planner and not hasattr(
        torch.ops.rpu, "qwen_drive_planner_attention_out",
    ):
        raise RuntimeError("The RhinoForge build lacks native Qwen-Drive Planner attention")
    if full and not all(hasattr(torch.ops.rpu, name) for name in (
        "qwen_drive_planner_device_condition", "qwen_drive_planner_device_mlp",
        "qwen_drive_planner_trajectory_units", "qwen_drive_waypoint_queries", "qwen_drive_planner_pad_noise",
        "qwen_drive_planner_fourier",
        "qwen_drive_gather_text", "qwen3_5_set_fast_replay",
    )):
        raise RuntimeError("The RhinoForge build lacks the full-device Qwen-Drive kernels")
    if use_rpu_planner:
        torch.rpu.set_caching_allocator(True)
    checkpoint = Path(checkpoint)
    config = QwenDriveConfig.from_pretrained(checkpoint, local_files_only=True)
    if use_rpu_planner:
        expert = config.expert_config
        geometry = (config.num_future_points, expert.num_attention_heads,
                    expert.num_key_value_heads, expert.head_dim, expert.num_hidden_layers,
                    expert.layers_per_kv, expert.hidden_size, expert.intermediate_size)
        if geometry != (50, 16, 4, 256, 32, 4, 1024, 3584):
            raise ValueError("RPU Planner requires the released 50-waypoint expert geometry")
        if resident and int(expert.head_dim * expert.partial_rotary_factor) != 64:
            raise ValueError("Resident RPU Planner requires the released 64-channel rotary geometry")

    class Planner(QwenDriveForPlanning):
        def __init__(self):
            PreTrainedModel.__init__(self, config)
            self.vlm = backbone
            self.planning_expert = PlanningExpert(
                config.expert_config, config.num_future_points,
                config.num_history_points, config.trajectory_point_dim,
            )
            self._rpu_cache = None
            self._rpu_request_lock = RLock()
            self.name_or_path = str(checkpoint)

        @property
        def device(self):
            return self.planning_expert.out_proj.weight.device

        @QwenDriveForPlanning.processor.getter
        def processor(self):
            if backbone_device == "rpu" and getattr(self, "_processor", None) is None:
                processor = super().processor
                processor.encode_images = partial(_encode_planner_images, processor)
                return processor
            return super().processor

        def _rpu_prefill(self, inputs, *, cache_only=False):
            capacity = max_seq_len
            if cache_only:
                # Direct prefill does not append tokens. Grow in buckets to limit reset traffic.
                rows = max(1, inputs["input_ids"].shape[-1])
                capacity = min(max_seq_len, ((rows + 511) // 512) * 512)
            if self._rpu_cache is None or self._rpu_cache.max_seq_len < capacity:
                self._rpu_cache = Qwen3_5Cache.from_model(self.vlm, capacity)
            else:
                # The new multimodal prefix overwrites every KV row the next decode can read.
                self._rpu_cache._reset_for_full_prefill()
            device_prefill = resident and hasattr(torch.ops.rpu, "qwen_drive_gather_text")
            output = self.vlm(**_vision_inputs(inputs, self.vlm.config, "rpu"),
                              past_key_values=self._rpu_cache, logits_to_keep=1,
                              _drive_planner_cache_only=cache_only,
                              _drive_device_prefill=device_prefill,
                              _drive_device_logits=resident and not cache_only)
            if device_prefill:
                return output
            anchor = self._rope_positions(inputs["input_ids"], inputs["image_grid_thw"])[:, :, -1]
            return output, anchor

        def _scene_cache(self, past_key_values):
            if isinstance(past_key_values, Qwen3_5Cache):
                if (use_rpu_planner and past_key_values.num_kv_heads == 8
                        and past_key_values.attn_tp == 8 and past_key_values.head_dim == 256):
                    from .qwen_drive_planner import _PlannerDevicePrefix

                    return [_PlannerDevicePrefix(past_key_values, index)
                            for index in config.full_attention_layers]
                return _planner_cache(past_key_values, config.full_attention_layers,
                                      config.expert_config.num_key_value_heads)
            return super()._scene_cache(past_key_values)

        def _prefill(self, inputs):
            if backbone_device == "rpu":
                _, anchor = self._rpu_prefill(inputs, cache_only=True)
                return self._scene_cache(self._rpu_cache), anchor
            output = self.vlm.model(**_vision_inputs(inputs, self.vlm.config, "cpu"), use_cache=True)
            anchor = self._rope_positions(inputs["input_ids"], inputs["image_grid_thw"])[:, :, -1]
            return self._scene_cache(output.past_key_values), anchor

        @wraps(QwenDriveForPlanning.plan_from_inputs)
        def plan_from_inputs(self, inputs, *args, **kwargs):
            with self._rpu_request_lock:
                pixels = inputs.get("pixel_values")
                if backbone_device == "rpu" and torch.is_tensor(pixels) and pixels.device.type == "rpu":
                    inputs = dict(inputs, pixel_values=_DevicePixels(pixels))
                return super().plan_from_inputs(inputs, *args, **kwargs)

        def _plan_from_cache(self, scene_cache, anchor, inputs, num_samples, num_steps, seed):
            if not full:
                return super()._plan_from_cache(scene_cache, anchor, inputs, num_samples, num_steps, seed)
            if num_samples != 1:
                raise ValueError("Full-device Planner requires one output trajectory")
            expert = self.planning_expert
            execution = expert._rpu_planner_execution
            noise = self._initial_noise(num_samples, config.num_future_points, seed, anchor.device)
            with execution.lock:
                return execution.resident.plan_full(expert, scene_cache, anchor, inputs, noise, num_steps, config)

        def _prefill_with_reasoning(self, inputs, max_new_tokens):
            if backbone_device != "rpu":
                return super()._prefill_with_reasoning(inputs, max_new_tokens)
            if resident and not hasattr(torch.ops.rpu, "qwen_drive_gather_text"):
                raise RuntimeError("Resident reasoning requires the Qwen-Drive text gather operator")
            processor = self.processor
            endings = [processor.im_end_id, config.vlm_config.text_config.eos_token_id]
            closing = [processor.im_end_id, *processor.newline_ids]
            length = inputs["input_ids"].shape[1] + max_new_tokens + len(closing)
            if length > max_seq_len:
                raise ValueError(f"Qwen-Drive reasoning requires {length} cache rows; limit is {max_seq_len}")

            def append(token, *, cache_only=False):
                return self.vlm(input_ids=torch.tensor([[token]]),
                                past_key_values=self._rpu_cache, logits_to_keep=1,
                                _drive_planner_cache_only=cache_only,
                                _drive_device_logits=resident and not cache_only)

            output, anchor = self._rpu_prefill(inputs)
            content = []
            for index in range(max_new_tokens):
                token = _reasoning_token(output.logits, endings, index < config.min_reasoning_tokens)
                if token in endings:
                    break
                content.append(token)
                output = append(token)
            for token in closing:
                # Closing tokens update the scene K/V without predicting the next word.
                append(token, cache_only=True)
            reasoning = processor.tokenizer.decode(content, skip_special_tokens=True)
            return (self._scene_cache(self._rpu_cache), anchor + len(content) + len(closing),
                    reasoning.rsplit("</think>", 1)[-1].strip())

    planner = Planner().eval()
    planner.load_planner(checkpoint / variant)
    if use_rpu_planner:
        from .qwen_drive_planner import prepare_planner

        if full:
            text = backbone.model.language_model._rpu_qwen3_5
            torch.ops.rpu.qwen3_5_set_fast_replay(text.handle, True)
        prepare_planner(planner.planning_expert, resident=resident, full=full)
    return planner


def _voxel_pool_cpu(img_feats, img_depth, coords, mask, shape):
    """Accumulate depth-weighted camera features in the official voxel order."""
    batch, _, channels, height, width = img_feats.shape
    _, _, cameras, depth, _, _ = mask.shape
    x, y, z = shape
    pixels = height * width
    features = img_feats.permute(0, 1, 3, 4, 2).reshape(-1, channels)
    depths = img_depth.reshape(-1)
    valid = mask.flatten().nonzero().flatten()
    coords = coords.reshape(-1, 4)
    out = img_feats.new_zeros((batch * cameras * x * y * z, channels), dtype=torch.float32)
    for points in valid.split(32768):
        b, ix, iy, iz = coords[points].long().unbind(1)
        images = points // (depth * pixels)
        destination = (((b * cameras + images % cameras) * x + ix) * y + iy) * z + iz
        source = images * pixels + points % pixels
        contribution = features[source].float() * depths[points].float().unsqueeze(1)
        out.index_add_(0, destination, contribution)
    return out.reshape(batch, cameras, x, y, z, channels).to(
        torch.promote_types(img_feats.dtype, img_depth.dtype))


def _encode_voxels_cpu(volume, layers):
    """Keep each Conv3d workspace bounded by retaining its depth halo."""
    depth = volume.shape[2]
    for layer in layers:
        halo = layer[0].padding[0]
        chunks = []
        for start in range(0, depth, 4):
            end = min(start + 4, depth)
            begin = max(0, start - halo)
            convolved = layer(volume[:, :, begin:min(depth, end + halo)])
            chunks.append(convolved[:, :, start - begin:end - begin])
        volume = torch.cat(chunks, dim=2)
    return volume


def load_bev_head(checkpoint, *, voxel_convolutions="cpu", deformable_sampling="cpu"):
    """Load the official BEV head on CPU, including depth-aware voxel pooling."""
    if voxel_convolutions not in {"cpu", "rpu"}:
        raise ValueError("Qwen-Drive BEV voxel convolutions require cpu or rpu")
    if voxel_convolutions == "rpu" and not hasattr(torch.ops.rpu, "conv2d_mc_nhwc"):
        raise RuntimeError("RPU BEV voxel convolutions require the native conv2d_mc_nhwc operator")
    if deformable_sampling not in {"cpu", "rpu"}:
        raise ValueError("Qwen-Drive BEV deformable sampling requires cpu or rpu")
    if deformable_sampling == "rpu" and not hasattr(torch.ops.rpu, "qwen_drive_bilinear_sample"):
        raise RuntimeError("The RhinoForge build lacks native Qwen-Drive BEV sampling")
    if "rpu" in (voxel_convolutions, deformable_sampling):
        torch.rpu.set_caching_allocator(True)

    from qwen_drive_perception import QwenDrivePerception

    model, info = QwenDrivePerception.from_pretrained(
        Path(checkpoint) / "perception", dtype=torch.float32,
        local_files_only=True, use_safetensors=True, output_loading_info=True,
    )
    if any(info.values()):
        raise ValueError(f"Qwen-Drive BEV weights do not match the released head: {info}")
    model.eval()
    model._drive_deformable_sampling = deformable_sampling
    view = model.bev_modeling.view_trans

    class CPUViewTransform(type(view)):
        @property
        def frustum(self):
            if self._frustum is None:
                axes = [torch.arange(self.frustum_range[i], self.frustum_range[i + 3],
                                     self.frustum_size[i], dtype=torch.float32)
                        for i in range(3)]
                self._frustum = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
            return self._frustum

        def feat_sampling(self, mlvl_feats, img_depth, voxel_coords, mask):
            pooled = _voxel_pool_cpu(mlvl_feats[0], img_depth[0], voxel_coords, mask,
                                     self.voxel_shape)
            return pooled.sum(dim=1).permute(0, 4, 3, 2, 1)

        def feat_encoding(self, voxel_space):
            if voxel_convolutions == "cpu":
                return _encode_voxels_cpu(voxel_space, self.conv_layer)
            for layer in self.conv_layer:
                voxel_space = layer(voxel_space)
            return voxel_space

    view.__class__ = CPUViewTransform
    if voxel_convolutions == "rpu":
        from .qwen_drive_bev import prepare_bev_convolutions

        prepare_bev_convolutions(model.bev_modeling)
    return model


def _finite_features(x):
    # Both extrema propagate NaNs. Avoid materializing a camera-sized boolean mask.
    lo, hi = x.aminmax()
    return torch.isfinite(lo) and torch.isfinite(hi)


@torch.inference_mode()
def extract_bev_features(backbone, inputs, metadata, *, cache=None, keep_half=False):
    """Return the two normalized camera grids consumed by the released BEV head."""
    from qwen_drive_perception import QwenDrivePerception

    ids, grid = inputs["input_ids"], inputs["image_grid_thw"]
    count = len(metadata["cam_order"])
    if count not in (6, 8) or grid.shape[0] < count or (grid[-count:].tolist() != [[1, 32, 56]] * count):
        raise ValueError("Qwen-Drive BEV requires its six- or eight-camera 896x512 profile")
    if cache is None:
        features = []

        def collect(_module, _args, output):
            features.append(output)

        handle = backbone.model.visual.merger.norm.register_forward_hook(collect)
        try:
            output = backbone.model(**_vision_inputs(inputs, backbone.config, "cpu"), use_cache=False)
        finally:
            handle.remove()
        patches = features[0]
        image_mask = ids[0].eq(backbone.config.image_token_id)
        tokens = backbone.model.language_model.norm(output.last_hidden_state[0][image_mask])
    else:
        cache._reset_for_full_prefill()
        patches, tokens = backbone(**_vision_inputs(inputs, backbone.config, "rpu"),
                                  past_key_values=cache, _drive_bev_features=True)
    vit = (patches[-count:] if patches.ndim == 4
           else torch.stack(QwenDrivePerception._premerge_grids(patches, grid)[-count:]))
    if not keep_half:
        vit = vit.float()
    llm = tokens[-count * 448:].reshape(count, 16, 28, -1)
    if not _finite_features(vit) or not _finite_features(llm):
        raise ValueError("Qwen-Drive BEV backbone produced nonfinite camera features")
    return vit, llm


@torch.inference_mode()
def infer_bev_features(head, vit, llm, metadata):
    """Run the CPU BEV head on prepared post-normalization camera features."""
    bev = head.bev_modeling
    if getattr(getattr(bev, "forward", None), "_drive_half_inputs", False) and vit.dtype == llm.dtype == torch.float16:
        outputs = bev(vit, llm, [metadata])
    elif getattr(head, "_drive_deformable_sampling", "cpu") == "rpu":
        from .qwen_drive_bev import BEVSamplingOnRPU

        with BEVSamplingOnRPU():
            outputs = bev(vit.float(), llm.float(), [metadata])
    else:
        outputs = bev(vit.float(), llm.float(), [metadata])
    if any(not _finite_features(value) for value in outputs.values() if torch.is_tensor(value)):
        raise ValueError("Qwen-Drive BEV head produced nonfinite scores")
    detection = bev.head.get_bboxes(outputs, [metadata])[0]
    # Softmax preserves class order. Reduce scores directly on their native axes.
    return {**detection, "occ": outputs["occ_pred"][0].max(-1).indices.byte().numpy(),
            "map": outputs["seg_preds"][0].max(0).indices.byte().numpy()}
