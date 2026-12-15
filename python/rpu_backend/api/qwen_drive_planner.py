"""RPU projections and joint attention for the released Qwen-Drive Planner."""
from dataclasses import dataclass
from functools import partial
import math
from threading import RLock

import torch
from torch.nn import functional as F

from rpu_backend.graph import GraphCache, GraphSignature
from rpu_backend.runtime.weights import get_linear_partition, transform_linear_weight


class _PlannerLinear(torch.nn.Module):
    def __init__(self, linear, *, retain_host_weight=False, project_host=None, device_activations=False):
        super().__init__()
        self.input_padding = -linear.in_features % 16
        self.device_activations = device_activations
        self.output_size = linear.out_features
        weight = F.pad(linear.weight.detach().half(),
                       (0, self.input_padding, 0, -self.output_size % 128))
        self.partition = get_linear_partition(weight.shape[1], weight.shape[0])
        self.input_limit = 32768 / max(1.0, weight.float().abs().sum(dim=1).max().item())
        self.project_host = project_host if (
            self.partition == 1 and self.input_padding == 0 and self.output_size >= 1024
        ) else None
        self.register_buffer("packed", transform_linear_weight(weight, self.partition).to("rpu"))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        self.register_buffer("device_bias", (
            F.pad(linear.bias.detach().half(), (0, weight.size(0) - self.output_size)).to("rpu")
            if device_activations and linear.bias is not None else None
        ), persistent=False)
        if retain_host_weight:
            self.register_buffer("weight", linear.weight.detach())

    def forward(self, inputs):
        if inputs.device.type == "rpu" and inputs.dtype == torch.float16 and self.device_activations:
            rows = inputs.reshape(-1, inputs.shape[-1])
            if self.input_padding and rows.size(1) != self.packed.size(1):
                rows = F.pad(rows, (0, self.input_padding))
            output = torch.ops.rpu.linear_with_accumulation(
                rows.contiguous(), self.packed, self.device_bias, self.partition, 8, True,
            )
            return output[:, :self.output_size].reshape(*inputs.shape[:-1], self.output_size)
        rows = inputs.reshape(-1, inputs.shape[-1]).float()
        # Preserve the wide intermediate range of the FP32 SwiGLU projection.
        peaks = None
        if rows.device.type == "cpu":
            low, high = torch.aminmax(rows)
            peak = torch.maximum(-low, high)
        else:
            peaks = rows.abs().amax(dim=-1, keepdim=True)
            peak = peaks.max()
        scale = None
        if peak > self.input_limit:
            if peaks is None:
                peaks = rows.abs().amax(dim=-1, keepdim=True)
            scale = (peaks / self.input_limit).clamp_min_(1)
            rows = rows / scale
        if self.project_host is not None and rows.device.type == "cpu" and rows.size(0) == 50:
            output = self.project_host(rows, self.packed)[:, :self.output_size]
        else:
            activation = rows.half()
            if self.input_padding:
                activation = F.pad(activation, (0, self.input_padding))
            output = torch.ops.rpu.linear_with_accumulation(
                activation.to("rpu"), self.packed, None, self.partition, 8, True,
            ).cpu()[:, :self.output_size].float()
        if scale is not None:
            output.mul_(scale)
        if self.bias is not None:
            output.add_(self.bias)
        return output.reshape(*inputs.shape[:-1], self.output_size)


def _apply_rotary_inplace(normalized, cos, sin):
    from qwen_drive.planning_expert import _rotate_half

    # Normalization returns fresh storage. Leave the unrotated channels in place.
    rotated = normalized[..., :cos.shape[-1]]
    other = _rotate_half(rotated).mul_(sin.to(normalized.dtype))
    rotated.mul_(cos.to(normalized.dtype)).add_(other)
    return normalized


def _pack_attention_cache(key, value, value_scale):
    tail = -key.shape[1] % 16
    # Each logical KV head feeds four queries spread across two physical cores.
    key = F.pad(key.half().repeat_interleave(2, dim=2), (0, 0, 0, 0, 0, tail))
    value = F.pad((value / value_scale).half().repeat_interleave(2, dim=2),
                  (0, 0, 0, 0, 0, tail))
    shape = (1, -1, 16, 8, 16, 16)
    key = key.view(shape).permute(0, 1, 4, 3, 2, 5).unsqueeze(2).contiguous()
    value = value.view(shape).permute(0, 1, 4, 3, 5, 2).unsqueeze(2).contiguous()
    return key, value


def _unpack_cache_block(key, value, rows):
    def unpack(tensor, axes):
        return (tensor.cpu().permute(axes).reshape(1, 8, 16, 256)
                [:, ::2, :rows].transpose(1, 2).contiguous())

    return (unpack(key, (0, 4, 2, 1, 5, 3, 6)),
            unpack(value, (0, 4, 2, 1, 6, 3, 5)))


def _write_cache_blocks(destination, rows):
    full, tail = divmod(rows.size(1), 16)
    if full:
        destination[:full].copy_(rows[:, :full * 16].reshape(full, 16, 4, 1, 16, 16))
    if tail:
        destination[full, :tail].copy_(rows[:, full * 16:].reshape(tail, 4, 1, 16, 16))
        destination[full, tail:].zero_()


@dataclass(frozen=True)
class _PlannerDevicePrefix:
    cache: object
    layer: int

    def logical(self):
        return tuple(value[:, ::2].transpose(1, 2).contiguous()
                     for value in self.cache._read_kv_layer(self.layer))


def _prepare_attention_cache(key, value):
    scale = (value.abs().amax(dim=(1, 2, 3), keepdim=True) / 32768).clamp_min(1)
    return (*_pack_attention_cache(key, value, scale), scale)


def _attention_once(query, key, value):
    shards = query.half().view(50, 8, 2, 256).transpose(0, 1).contiguous()
    key_rows = key.size(1)
    key, value, scale = _prepare_attention_cache(key, value)
    out = torch.ops.rpu.qwen_drive_planner_attention(
        shards.to("rpu"), key.to("rpu"), value.to("rpu"), key_rows,
    )
    return out.cpu().float().transpose(0, 1).reshape(1, 50, 16, 256) * scale


def _attend_without_scene(query, key, value):
    return torch.cat([_attention_once(q, k, v)
                      for q, k, v in zip(query.split(1), key.split(1), value.split(1))])


class _PlannerAttention:
    def __init__(self):
        self.graph = GraphCache(max_entries=1)
        self.key_rows = None
        self.source = None
        self.pack_suffix = getattr(torch.ops.rpu, "qwen_drive_planner_pack_suffix", None)

    def _prepare_buffers(self, rows, key=None, value=None):
        key_rows = rows + 50
        source = (key.data_ptr(), value.data_ptr()) if key is not None else None
        self.prefix_blocks = rows // 16
        if key_rows != self.key_rows or source != self.source:
            self.close()
            self.query = torch.empty((8, 50, 2, 256), device="rpu", dtype=torch.float16)
            self.output = torch.empty_like(self.query)
            blocks = (key_rows + 15) // 16
            if key is None:
                self.key = torch.empty((1, blocks, 1, 16, 8, 16, 16),
                                       device="rpu", dtype=torch.float16)
                self.value = torch.empty_like(self.key)
            else:
                self.key, self.value = key[:, :blocks], value[:, :blocks]
            self.signature = GraphSignature(op_id="qwen_drive_planner_attention", shapes=self.query.shape,
                                            dyn_dims=(key_rows,), dtypes=(torch.float16,))
            self.key_rows = key_rows
            self.source = source
            self.staging = self._map_staging()

    def _map_staging(self):
        if (not hasattr(torch.ops.rpu, "qwen3vl_publish_inputs")
                or not torch.rpu.get_ddr_flush_force()):
            return None
        buffers = (self.query, self.key[:, self.prefix_blocks:], self.value[:, self.prefix_blocks:])
        views = tuple(tensor.cpu() for tensor in buffers)
        if any(device.data_ptr() != host.data_ptr() or device.stride() != host.stride()
               for device, host in zip(buffers, views)):
            return None
        _, key, value = views
        shape = (key.size(1), 16, 4, 2, 16, 16)
        return (buffers, views, key.view(shape).permute(0, 4, 2, 3, 1, 5),
                value.view(shape).permute(0, 5, 2, 3, 1, 4))

    def load_scene(self, key, value):
        rows = key.size(1)
        if key.shape != (1, rows, 4, 256) or value.shape != key.shape or rows + 50 > 8192:
            raise ValueError("RPU Planner requires one scene with at most 8142 cache rows")
        self._prepare_buffers(rows)
        self.device_prefix = None
        self.scene_key, self.scene_value = key, value
        prefix_rows = self.prefix_blocks * 16
        self.tail_key, self.tail_value = key[:, prefix_rows:], value[:, prefix_rows:]
        self.scale = (value.float().abs().amax() / 32768).clamp_min(1) if rows else torch.ones(())
        if prefix_rows:
            packed = _pack_attention_cache(key[:, :prefix_rows], value[:, :prefix_rows], self.scale)
            self.key[:, :self.prefix_blocks].copy_(packed[0])
            self.value[:, :self.prefix_blocks].copy_(packed[1])

    def load_device_scene(self, prefix):
        rows = prefix.cache.position
        key, value = prefix.cache.get_cache(prefix.layer)
        blocks = (rows + 50 + 15) // 16
        compatible = (0 < rows <= 8142 and key.ndim == 7
                      and key.size(0) == 1 and key.size(1) >= blocks and key.shape == value.shape
                      and key.shape[2:] == (1, 16, 8, 16, 16))
        if compatible:
            # The packed cache is already replicated. An out-of-range value
            # still takes the original rescaling path.
            lo, hi = torch.aminmax(value[:, :(rows + 15) // 16].cpu())
            compatible = (lo >= -32768 and hi <= 32768)
        if not compatible:
            self.load_scene(*prefix.logical())
            return
        self._prepare_buffers(rows, key, value)
        self.device_prefix = prefix
        self.tail_key = self.tail_value = None
        self.scale = torch.ones(())

    def _tail(self):
        if self.tail_key is None:
            boundary = self.prefix_blocks
            self.tail_key, self.tail_value = _unpack_cache_block(
                self.key[:, boundary:boundary + 1], self.value[:, boundary:boundary + 1],
                (self.key_rows - 50) % 16,
            )
        return self.tail_key, self.tail_value

    def __call__(self, query, key, value):
        outputs = []
        unit_scale = self.device_prefix is not None
        for q, k, v in zip(query.split(1), key.split(1), value.split(1)):
            if unit_scale:
                lo, hi = torch.aminmax(v)
                needs_rescaling = torch.maximum(-lo, hi) > 32768
            else:
                needs_rescaling = v.abs().amax() > self.scale * 32768
            if needs_rescaling:
                scene_key, scene_value = (self.device_prefix.logical() if unit_scale
                                          else (self.scene_key, self.scene_value))
                outputs.append(_attention_once(q, torch.cat((scene_key, k), dim=1),
                                              torch.cat((scene_value, v), dim=1)))
                continue
            if (unit_scale and self.staging is not None and self.pack_suffix is not None
                    and all(t.device.type == "cpu" and t.dtype == torch.float32
                            and t.stride(-1) == 1 for t in (q, k, v))):
                buffers, views, _, _ = self.staging
                self.pack_suffix(q, k, v, *views, (self.key_rows - 50) % 16)
                torch.ops.rpu.qwen3vl_publish_inputs(buffers)
            else:
                tail_key, tail_value = self._tail()
                tail_key = torch.cat((tail_key, k), dim=1)
                tail_value = torch.cat((tail_value, v), dim=1)
                if self.staging is not None:
                    buffers, views, dst_key, dst_value = self.staging
                    views[0].copy_(q.reshape(50, 8, 2, 256).transpose(0, 1))
                    _write_cache_blocks(dst_key, tail_key)
                    _write_cache_blocks(dst_value, tail_value if unit_scale else tail_value / self.scale)
                    torch.ops.rpu.qwen3vl_publish_inputs(buffers)
                else:
                    shards = q.half().view(50, 8, 2, 256).transpose(0, 1).contiguous()
                    packed = _pack_attention_cache(tail_key, tail_value, self.scale)
                    self.query.copy_(shards)
                    self.key[:, self.prefix_blocks:].copy_(packed[0])
                    self.value[:, self.prefix_blocks:].copy_(packed[1])
            with self.graph.capture(self.signature):
                torch.ops.rpu.qwen_drive_planner_attention_out(
                    self.query, self.key, self.value, self.key_rows, self.output,
                )
            rows = self.output.cpu().transpose(0, 1).to(
                torch.float32, memory_format=torch.contiguous_format).view(1, 50, 16, 256)
            outputs.append(rows if unit_scale else rows.mul_(self.scale))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def close(self):
        self.graph.clear()
        self.key_rows = None
        self.source = None
        self.query = self.output = self.key = self.value = None
        self.staging = None
        self.clear_scene()

    def clear_scene(self):
        self.device_prefix = None
        self.scene_key = self.scene_value = None
        self.tail_key = self.tail_value = None

    def release_queue(self):
        if self.key_rows is not None:
            graph = self.graph.lookup(self.signature)
            if graph is not None:
                graph.release_prepared_queues()


def _pack_resident_ffn(gate_up, down, index):
    # Pair gate and up shards on each core. In block 26 the linear branch
    # and down projection absorb 21 bits of the graph's residual scaling.
    packed = (gate_up.cpu().view(2, 28, 64, 2, 4, 16, 16)
              .permute(3, 1, 2, 4, 0, 5, 6).contiguous())
    if index == 25:
        packed[1].mul_(2.0 ** -14)
        down = (down.cpu() * (2.0 ** -7)).to(down.device)
    return packed.view_as(gate_up).to(gate_up.device), down


class _PlannerResidentPrefix:
    # The released expert develops wide residuals in the later blocks.
    layers = 23

    def __init__(self, expert, *, full=False):
        self.full = full
        self.layers = len(expert.layers) if full else self.layers
        projections = []
        parameters = []
        for index, layer in enumerate(expert.layers[:self.layers]):
            # Undo the column swizzle, and give each core two Q/gate heads
            # plus a replicated copy of their shared K/V head.
            logical = (layer.qkv_proj.packed.cpu().view(80, 64, 8, 16, 16)
                       .permute(2, 0, 3, 1, 4).reshape(4, 10, 256, 1024))
            qkv = torch.cat([
                torch.cat((group[2 * pair:2 * pair + 2], group[4 + 2 * pair:6 + 2 * pair],
                           group[8:10]))
                for group in logical for pair in range(2)
            ]).reshape(12288, 1024)
            gate_up, down = _pack_resident_ffn(layer.gate_up_proj.packed, layer.down_proj.packed, index)
            projections.extend((transform_linear_weight(qkv, 1).to("rpu"), layer.o_proj.packed,
                                gate_up, down))
            parameters.append(torch.cat(tuple(norm.weight.detach().half() for norm in (
                layer.input_layernorm, layer.post_attention_layernorm, layer.q_norm, layer.k_norm
            ))))
        self.weights = projections
        self.parameters = torch.stack(parameters).to("rpu")
        self.epsilon = expert.final_layernorm.eps
        self.layers_per_kv = expert.config.layers_per_kv
        if full:
            self.out_weight = expert.out_proj.packed
            self.out_params = torch.cat((
                expert.final_layernorm.weight.detach().half(),
                F.pad(expert.out_proj.bias.half(), (0, 128 - expert.out_proj.output_size)),
            )).to("rpu")
            self.condition_weights = [layer.adaln_modulation[1].packed for layer in expert.layers]
            self.condition_biases = torch.stack([
                layer.adaln_modulation[1].bias.half() for layer in expert.layers
            ]).to("rpu")
            classes = expert.config.nav_command_classes
            # Last row is the upstream all-zero command for invalid indices.
            self.nav_rows = self._device(F.pad(torch.eye(classes), (0, -classes % 16, 0, 1)))
            self.time_rows = None
            time = expert.time_embed
            half = time.dim // 2
            self.time_freqs = self._device(torch.exp(torch.arange(half) * (-math.log(10000) / (half - 1))))
            fourier = expert.fourier_encoder
            self.fourier_freqs = self._device(torch.logspace(
                0, math.log10(fourier.max_frequency), steps=fourier.num_features,
            ) * (2 * math.pi))
            rotary = expert.rotary_emb
            self.axes = torch.zeros(32, dtype=torch.long)
            for offset, length in enumerate(rotary.sections[1:], start=1):
                self.axes[offset:length * 3:3] = offset
            self.rotary_freqs = self._device(1.0 / rotary.rope_theta ** (
                torch.arange(0, 64, 2, dtype=torch.float32) / 64
            ))

    @staticmethod
    def _device(value):
        return value.to("rpu", dtype=torch.float16)

    @staticmethod
    def _device_mlp(module, inputs):
        first, _, second = module
        rows = inputs.reshape(-1, inputs.size(-1))
        if first.input_padding and rows.size(1) != first.packed.size(1) and rows.shape != (1, 8):
            rows = F.pad(rows, (0, first.input_padding))
        output = torch.ops.rpu.qwen_drive_planner_device_mlp(
            rows.contiguous(), first.packed, second.packed, first.device_bias, second.device_bias,
        )
        return output.reshape(*inputs.shape[:-1], output.size(-1))

    def _caches(self, cache):
        groups = (self.layers + self.layers_per_kv - 1) // self.layers_per_kv
        rows = cache[0].cache.position
        blocks = (rows + 50 + 15) // 16
        pairs = [entry.cache.get_cache(entry.layer) for entry in cache[:groups]]
        keys, values = ([pair[index][:, :blocks] for pair in pairs
                         for _ in range(self.layers_per_kv)][:self.layers] for index in (0, 1))
        return keys, values, rows

    def prepare(self, cache, modulations, rotary):
        keys, values, rows = self._caches(cache)
        affine = torch.stack(modulations[:self.layers], dim=1).squeeze(2).to("rpu", dtype=torch.float16)
        cos, sin = [x[0, :, 0, :32].contiguous().to("rpu", dtype=torch.float16) for x in rotary]
        return keys, values, rows, affine, cos, sin

    def run(self, hidden, step, inputs):
        keys, values, rows, affine, cos, sin = inputs
        device_input = hidden.reshape(50, 1024).to("rpu", dtype=torch.float16)
        output = torch.ops.rpu.qwen_drive_planner_resident_prefix(
            device_input, self.weights, self.parameters, affine[step], cos, sin,
            keys, values, rows, self.epsilon,
        )
        host = output.cpu().float().view_as(hidden)
        if not torch.isfinite(host).all():
            raise RuntimeError(f"Resident RPU Planner exceeded the FP16 range in its first {self.layers} layers")
        return host

    def sample_full(self, expert, cache, anchor, history, velocity, acceleration, nav, ego,
                    noise, steps, min_remaining):
        if len(cache) != expert.config.num_kv_sources or any(
            not isinstance(prefix, _PlannerDevicePrefix) for prefix in cache
        ) or noise.shape != (1, 50, 3) or not 0 < steps <= 32:
            raise ValueError("Full-device Direct Planner requires one 50-point sample and RPU scene caches")
        command = int(nav.item())
        if not 0 <= command < expert.config.nav_command_classes:
            command = expert.config.nav_command_classes
        nav = self.nav_rows[command:command + 1]
        pose = self._device_mlp(expert.history_encoder,
                                torch.cat((self._device(history.flatten(1)),
                                           nav[:, :expert.config.nav_command_classes]), dim=-1))
        velocity = self._device_mlp(expert.history_velocity_encoder, self._device(velocity.flatten(1)))
        acceleration = self._device_mlp(expert.history_acceleration_encoder, self._device(acceleration.flatten(1)))
        fixed = (pose, self._device(expert.waypoint_embed.weight), velocity, acceleration)
        if self.time_rows is None or self.time_rows.size(0) != steps:
            angles = self._device(torch.arange(steps, dtype=torch.float32)
                                  .mul(expert.time_embed.scale / steps).unsqueeze(1)) * self.time_freqs
            self.time_rows = self._device_mlp(expert.time_mlp, torch.cat((angles.sin(), angles.cos()), dim=-1))
        times = self.time_rows
        # Broadcast singleton rows in add. Materializing expanded RPU views
        # can read stale rows when the allocator reuses a conditioning buffer.
        nav_condition = self._device_mlp(expert.nav_mlp, nav)
        ego_condition = self._device_mlp(expert.ego_mlp, self._device(ego))
        modulations = torch.ops.rpu.qwen_drive_planner_device_condition(
            times + nav_condition + ego_condition, self.condition_weights, self.condition_biases,
        )
        positions = expert._waypoint_positions(anchor, 50)
        angles = self._device(positions[self.axes, 0].t().contiguous()) * self.rotary_freqs
        cos, sin = angles.cos(), angles.sin()
        keys, values, rows = self._caches(cache)
        waypoints = self._device(F.pad(noise.reshape(50, 3), (0, 13)))
        for step in range(steps):
            point = waypoints[:, :3].contiguous().view(1, 50, 3)
            angles = point.view(150, 1).expand(-1, self.fourier_freqs.numel()).contiguous() * self.fourier_freqs
            features = torch.cat((angles.sin(), angles.cos()), dim=-1).view(1, 50, -1)
            # The trajectory projection already has zero weights in columns 3..15.
            trajectory = expert.trajectory_proj(waypoints.unsqueeze(0))
            queries = torch.ops.rpu.qwen_drive_waypoint_queries([
                trajectory, self._device_mlp(expert.fourier_encoder.net, features), times[step], *fixed,
            ])
            hidden = self._device_mlp(expert.query_fusion, queries)
            gain = (1.0 / steps) / max(1.0 - step / steps, min_remaining)
            waypoints = torch.ops.rpu.qwen_drive_planner_resident_prefix(
                hidden.reshape(50, 1024), self.weights, self.parameters, modulations,
                cos, sin, keys, values, rows, self.epsilon,
                self.out_weight, self.out_params, waypoints, gain, step,
            )
        return waypoints

    def plan_full(self, expert, cache, anchor, inputs, noise, steps, config):
        scale = torch.tensor(config.trajectory_scale, dtype=torch.float32)
        mask = torch.zeros(16)
        mask[2] = 1
        def parameters(scale):
            return self._device(torch.stack((F.pad(scale, (0, 13), value=1), mask)))
        history = self._device(F.pad(inputs["history"].reshape(-1, 3), (0, 13)))
        history = torch.ops.rpu.qwen_drive_planner_trajectory_units(
            history, parameters(scale.reciprocal()), True,
        )[1:, :3].contiguous().unsqueeze(0)
        waypoints = self.sample_full(
            expert, cache, anchor, history, inputs["history_velocity"], inputs["history_acceleration"],
            inputs["nav_command"], inputs["ego_status"], self._device(noise) * config.noise_init_std,
            steps, config.min_one_minus_t,
        )
        physical = torch.ops.rpu.qwen_drive_planner_trajectory_units(waypoints, parameters(scale), False)
        return physical.cpu()[:, :3].float().unsqueeze(0).numpy()


class _PlannerExecution:
    def __init__(self, expert):
        self.expert = expert
        self.sample_reference = expert.sample
        self.predict_reference = expert.predict_endpoint
        self.layer_references = [layer.forward for layer in expert.layers]
        self.attention = [_PlannerAttention() for _ in range(expert.config.num_kv_sources)]
        self.active_attention = None
        self.modulations = None
        self.lock = RLock()
        self.projection_buffers = {}
        self.rms_rotary = getattr(torch.ops.rpu, "qwen_drive_planner_rms_rotary", None)
        self.resident = None
        self.resident_inputs = None

    def condition_layers(self, condition):
        modules = [layer.adaln_modulation for layer in self.expert.layers]
        if (not hasattr(torch.ops.rpu, "qwen_drive_planner_condition")
                or condition.device.type != "cpu" or not 0 < len(modules) <= 32
                or not 0 < condition.shape[0] * condition.shape[1] <= 32
                or not all(isinstance(module, torch.nn.Sequential) and len(module) == 2
                           and type(module[0]) is torch.nn.SiLU and not module[0].inplace
                           and isinstance(module[1], _PlannerLinear)
                           and module[1].partition == 1 and module[1].input_padding == 0
                           and module[1].packed.shape == modules[0][1].packed.shape
                           for module in modules)):
            return [module(condition) for module in modules]
        projections = [module[1] for module in modules]
        rows = F.silu(condition).reshape(-1, condition.shape[-1]).float()
        lo, hi = torch.aminmax(rows)
        if torch.maximum(-lo, hi) > min(projection.input_limit for projection in projections):
            return [projection(rows).view(*condition.shape[:2], -1) for projection in projections]
        output = torch.ops.rpu.qwen_drive_planner_condition(rows, [p.packed for p in projections])
        modulations = []
        for result, projection in zip(output.unbind(), projections):
            result = result[:, :projection.output_size]
            if projection.bias is not None:
                result.add_(projection.bias)
            modulations.append(result.view(*condition.shape[:2], -1))
        return modulations

    def project_host(self, rows, weight):
        with self.lock:
            buffers = self.projection_buffers.get(weight.shape)
            if buffers is None:
                options = {"device": weight.device, "dtype": weight.dtype}
                buffers = (torch.empty(rows.shape, **options),
                           torch.empty((rows.size(0), weight.size(0)), **options))
                self.projection_buffers[weight.shape] = buffers
            return torch.ops.rpu.qwen_drive_planner_linear_host(rows, weight, *buffers)

    @torch.no_grad()
    def sample(self, scene_cache, position_anchor, history, history_velocity, history_acceleration,
               nav_command, ego_status, noise, num_steps, min_one_minus_t):
        from qwen_drive.planning_expert import _one_hot

        if len(scene_cache) != len(self.attention) or noise.shape[1:] != (50, 3) or num_steps < 1:
            raise ValueError("RPU Planner requires the released scene cache and 50-waypoint profile")
        if self.resident and (noise.size(0) != 1
                              or any(not isinstance(prefix, _PlannerDevicePrefix) for prefix in scene_cache)):
            raise ValueError("Resident RPU Planner requires one trajectory and on-device scene caches")
        expert = self.expert
        with self.lock:
            if self.resident and self.resident.full:
                waypoints = self.resident.sample_full(
                    expert, scene_cache, position_anchor, history, history_velocity, history_acceleration,
                    nav_command, ego_status, noise, num_steps, min_one_minus_t,
                )
                return waypoints.cpu()[:, :3].float().unsqueeze(0)
            try:
                first_group = self.resident.layers // self.resident.layers_per_kv if self.resident else 0
                for attention, prefix in zip(self.attention[first_group:], scene_cache[first_group:]):
                    if isinstance(prefix, _PlannerDevicePrefix):
                        attention.load_device_scene(prefix)
                    else:
                        attention.load_scene(*prefix)
                # Like the Pi0.5 action expert, batch each layer's conditioning projection
                # across the denoising steps before entering the sequential sampler.
                step = 1.0 / num_steps
                times = torch.tensor([index * step for index in range(num_steps)], dtype=torch.float32)
                time = expert.time_mlp(expert.time_embed(times).to(expert.dtype)).unsqueeze(1)
                nav = expert.nav_mlp(_one_hot(nav_command, expert.config.nav_command_classes, expert.dtype))
                ego = expert.ego_mlp(ego_status.to(expert.dtype))
                condition = (time + nav.unsqueeze(0) + ego.unsqueeze(0)).expand(-1, noise.size(0), -1)
                self.modulations = self.condition_layers(condition)
                self.time_condition = time.expand(-1, noise.size(0), -1)
                positions = expert._waypoint_positions(position_anchor, noise.size(1))
                self.rotary = expert.rotary_emb(positions, expert.dtype)
                if self.resident:
                    self.resident_inputs = self.resident.prepare(scene_cache, self.modulations, self.rotary)
                self.step = 0
                return self.sample_reference(scene_cache, position_anchor, history, history_velocity,
                                             history_acceleration, nav_command, ego_status, noise,
                                             num_steps, min_one_minus_t)
            finally:
                self.modulations = None
                self.resident_inputs = None
                self.time_condition = self.rotary = None
                if self.active_attention is not None:
                    self.active_attention.release_queue()
                    self.active_attention = None
                for attention in self.attention:
                    attention.clear_scene()

    def predict_endpoint(self, waypoints, flow_time, history_queries, scene_cache,
                         position_anchor, nav_command, ego_status):
        with self.lock:
            if self.modulations is None:
                return self.predict_reference(waypoints, flow_time, history_queries, scene_cache,
                                              position_anchor, nav_command, ego_status)
            expert = self.expert
            batch, length, _ = waypoints.shape
            waypoints = waypoints.to(expert.dtype)
            pose, velocity, acceleration = history_queries
            fixed = (
                self.time_condition[self.step].unsqueeze(1).expand(-1, length, -1),
                pose.unsqueeze(1).expand(-1, length, -1),
                expert.waypoint_embed.weight.unsqueeze(0).expand(batch, -1, -1).to(expert.dtype),
                velocity.unsqueeze(1).expand(-1, length, -1),
                acceleration.unsqueeze(1).expand(-1, length, -1),
            )
            hidden = expert.query_fusion(torch.cat(
                (expert.trajectory_proj(waypoints), expert.fourier_encoder(waypoints), *fixed), dim=-1))
            first_layer = 0
            if self.resident:
                hidden = self.resident.run(hidden, self.step, self.resident_inputs)
                first_layer = self.resident.layers
            for layer in expert.layers[first_layer:]:
                hidden = layer(hidden, None, None, *self.rotary, None)
            self.step += 1
            return expert.out_proj(expert.final_layernorm(hidden)).float()

    def forward_layer(self, index, layer, hidden_states, scene_key, scene_value, cos, sin, condition):
        if self.modulations is None:
            return self.layer_references[index](hidden_states, scene_key, scene_value, cos, sin, condition)
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (
            item.unsqueeze(1) for item in self.modulations[index][self.step].chunk(6, dim=-1)
        )
        hidden = layer.input_layernorm(hidden_states).mul_(1 + scale_attn).add_(shift_attn)
        query, gate, key, value = layer._split_qkv(layer.qkv_proj(hidden))
        if (self.rms_rotary is not None and cos.shape[-1] == 64
                and query.shape[-1] == 256
                and all(t.device.type == "cpu" and t.dtype == torch.float32
                        for t in (query, key, cos, sin, layer.q_norm.weight, layer.k_norm.weight))
                and cos.is_contiguous() and sin.is_contiguous()
                and query.stride(-1) == key.stride(-1) == 1
                and layer.q_norm.weight.is_contiguous() and layer.k_norm.weight.is_contiguous()):
            query = self.rms_rotary(query, layer.q_norm.weight, cos, sin, layer.q_norm.eps)
            key = self.rms_rotary(key, layer.k_norm.weight, cos, sin, layer.k_norm.eps)
        else:
            query = _apply_rotary_inplace(layer.q_norm(query), cos, sin)
            key = _apply_rotary_inplace(layer.k_norm(key), cos, sin)
        attention = self.attention[index // self.expert.config.layers_per_kv]
        if self.active_attention is not attention:
            # Keep the recorded graphs and lend the command arena only to the active group.
            if self.active_attention is not None:
                self.active_attention.release_queue()
            self.active_attention = attention
        attended = attention(query, key, value).flatten(2).mul_(torch.sigmoid(gate.flatten(2)))
        hidden_states = hidden_states + layer.o_proj(attended).mul_(1 + gate_attn)
        hidden = layer.post_attention_layernorm(hidden_states).mul_(1 + scale_ffn).add_(shift_ffn)
        gate, up = layer.gate_up_proj(hidden).chunk(2, dim=-1)
        return hidden_states + layer.down_proj(F.silu(gate).mul_(up)).mul_(1 + gate_ffn)

    def close(self):
        with self.lock:
            for attention in self.attention:
                attention.close()
            self.projection_buffers.clear()
            self.resident = None


def prepare_planner(expert, *, resident=False, full=False):
    if getattr(expert, "_rpu_planner_execution", None) is not None:
        raise RuntimeError("Qwen-Drive Planner is already prepared for RPU execution")
    execution = _PlannerExecution(expert)
    project_host = (execution.project_host
                    if hasattr(torch.ops.rpu, "qwen_drive_planner_linear_host") else None)
    for name, module in list(expert.named_modules()):
        if isinstance(module, torch.nn.Linear):
            path, _, child = name.rpartition(".")
            # The released source reads these two weights for host dtype and device.
            retain_host_weight = name in {"out_proj", "fourier_encoder.net.0"}
            setattr(expert.get_submodule(path), child,
                    _PlannerLinear(module, retain_host_weight=retain_host_weight,
                                   project_host=project_host, device_activations=full))
    if resident:
        execution.resident = _PlannerResidentPrefix(expert, full=full)
    expert.sample = execution.sample
    expert.predict_endpoint = execution.predict_endpoint
    expert._rpu_planner_execution = execution
    for index, layer in enumerate(expert.layers):
        layer._attend = _attend_without_scene
        layer.forward = partial(execution.forward_layer, index, layer)
