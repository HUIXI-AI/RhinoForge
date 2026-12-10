"""RPU projections and joint attention for the released Qwen-Drive Planner."""
from threading import Lock

import torch
from torch.nn import functional as F

from rpu_backend.runtime.weights import get_linear_partition, transform_linear_weight


class _PlannerLinear(torch.nn.Module):
    def __init__(self, linear, *, retain_host_weight=False):
        super().__init__()
        self.input_padding = -linear.in_features % 16
        self.output_size = linear.out_features
        weight = F.pad(linear.weight.detach().half(),
                       (0, self.input_padding, 0, -self.output_size % 128))
        self.partition = get_linear_partition(weight.shape[1], weight.shape[0])
        self.input_limit = 32768 / max(1.0, weight.float().abs().sum(dim=1).max().item())
        self.register_buffer("packed", transform_linear_weight(weight, self.partition).to("rpu"))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        if retain_host_weight:
            self.register_buffer("weight", linear.weight.detach())

    def forward(self, inputs):
        rows = inputs.reshape(-1, inputs.shape[-1]).float()
        # Preserve the wide intermediate range of the FP32 SwiGLU projection.
        scale = (rows.abs().amax(dim=-1, keepdim=True) / self.input_limit).clamp_min(1)
        padded = F.pad((rows / scale).half(), (0, self.input_padding, 0, -len(rows) % 16))
        output = torch.ops.rpu.linear_with_accumulation(
            padded.to("rpu"), self.packed, None, self.partition, 8, True,
        ).cpu().float()[:len(rows), :self.output_size] * scale
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*inputs.shape[:-1], self.output_size)


def _prepare_attention_cache(key, value):
    tail = -key.shape[1] % 16
    value_scale = (value.abs().amax(dim=(1, 2, 3), keepdim=True) / 32768).clamp_min(1)
    # Each logical KV head feeds four queries spread across two physical cores.
    key = F.pad(key.half().repeat_interleave(2, dim=2), (0, 0, 0, 0, 0, tail))
    value = F.pad((value / value_scale).half().repeat_interleave(2, dim=2),
                  (0, 0, 0, 0, 0, tail))
    shape = (1, -1, 16, 8, 16, 16)
    key = key.view(shape).permute(0, 1, 4, 3, 2, 5).unsqueeze(2).contiguous()
    value = value.view(shape).permute(0, 1, 4, 3, 5, 2).unsqueeze(2).contiguous()
    return key, value, value_scale


class _PlannerAttention:
    def __init__(self):
        self.buffers = ()
        self.lock = Lock()

    def __call__(self, query, key, value):
        if tuple(query.shape[1:]) != (50, 16, 256) or not 50 <= key.shape[1] <= 8192:
            raise ValueError("RPU Planner attention requires 50 waypoints and at most 8192 key rows")
        outputs = []
        with self.lock:
            for q, k, v in zip(query.split(1), key.split(1), value.split(1)):
                shards = q.half().view(50, 8, 2, 256).transpose(0, 1).contiguous()
                k, v, scale = _prepare_attention_cache(k, v)
                if not self.buffers or self.buffers[1].shape != k.shape:
                    self.buffers = tuple(torch.empty_like(tensor, device="rpu") for tensor in (shards, k, v))
                for destination, input_buffer in zip(self.buffers, (shards, k, v)):
                    destination.copy_(input_buffer)
                out = torch.ops.rpu.qwen_drive_planner_attention(*self.buffers, key.shape[1])
                outputs.append(out.cpu().float().transpose(0, 1).reshape(1, 50, 16, 256) * scale)
        return torch.cat(outputs)


def prepare_planner(expert):
    for name, module in list(expert.named_modules()):
        if isinstance(module, torch.nn.Linear):
            path, _, child = name.rpartition(".")
            # The released source reads these two weights for host dtype and device.
            retain_host_weight = name in {"out_proj", "fourier_encoder.net.0"}
            setattr(expert.get_submodule(path), child,
                    _PlannerLinear(module, retain_host_weight=retain_host_weight))
    attention = _PlannerAttention()
    for layer in expert.layers:
        layer._attend = attention
