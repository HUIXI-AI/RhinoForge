"""Task-local FP16 Linear graphs with fixed input, weight, bias and output storage."""

import fcntl
from math import prod
import os

import torch
from torch.nn import functional as F


def round_up(size, multiple):
    return (size + multiple - 1) // multiple * multiple


class LinearWeights:
    def __init__(self, weight, bias, w8a16=False):
        from rpu_backend.runtime.weights import swizzle_linear

        self.n, self.k = weight.shape
        self.n_pad, self.k_pad = round_up(self.n, 128), round_up(self.k, 16)
        if self.n != self.n_pad or self.k != self.k_pad:
            weight = F.pad(weight, (0, self.k_pad - self.k, 0, self.n_pad - self.n))
        self.scale = None
        if w8a16:
            from rpu_backend.quant._common import quantize_linear_per_channel

            assert self.n_pad % 256 == 0 and self.k_pad % 32 == 0
            weight, scale = quantize_linear_per_channel(weight)
            self.scale = scale.to("rpu")
        self.weight = swizzle_linear(weight, 1)
        self.bias = (F.pad(bias, (0, self.n_pad - self.n)) if bias is not None
                     else torch.zeros(self.n_pad, dtype=torch.float16))


class LinearGraph:
    def __init__(self, m, k, n, policy, resident=None):
        from rpu_backend.graph import GraphCache, GraphSignature

        self.source = torch.empty((m, k), device="rpu", dtype=torch.float16)
        self.destination = torch.empty((m, n), device="rpu", dtype=torch.float16)
        self.weight = resident.weight if resident is not None else torch.empty((n, k), device="rpu", dtype=torch.float16)
        self.bias = resident.bias if resident is not None else torch.empty(n, device="rpu", dtype=torch.float16)
        self.addresses = torch.zeros(4, dtype=torch.int64)
        self.cache = GraphCache(max_entries=1, runtime_policy=policy)
        self.signature = GraphSignature(op_id="fastwam_fp16_linear", shapes=(m, k, n), dtypes=(torch.float16,))
        self.calls = 0
        self.loaded = resident

    def __call__(self, source, weights):
        if self.loaded is not weights:
            self.weight.copy_(weights.weight)
            self.bias.copy_(weights.bias)
            self.loaded = weights
        self.source.copy_(source)
        with self.cache.capture(self.signature):
            torch.ops.fastwam_r1.linear_into_stable(
                self.source, self.weight, self.bias, self.destination, self.addresses
            )
        self.calls += 1
        return self.destination.cpu().clone()

    def stats(self):
        records = self.cache.snapshot()
        assert len(records) == self.cache.size() == 1 and self.cache.cache_invariant_ok()
        entry = records[0]
        assert entry.kernel_count > 0 and entry.replay_count == self.calls - 1
        assert entry.recapture_count == 0 and not entry.non_replayable_reason
        return dict(calls=self.calls, builds=1, replays=entry.replay_count, recaptures=0, kernels=entry.kernel_count)


class LinearBank:
    def __init__(self, acquire_board_lock=False, arena_count=0):
        self.graphs = {}
        self.policy = None
        if acquire_board_lock and (path := os.environ.get("FASTWAM_RPU_LOCK")):
            # Hold the descriptor through native runtime shutdown. The OS closes it on exit.
            self.lock_fd = os.open(path, os.O_RDONLY)
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX)
        if arena_count:
            from rpu_backend.graph import GraphRuntimePolicy

            self.policy = GraphRuntimePolicy.from_environment(
                execution_core_count=8, graph_arena_count=arena_count, batch_snapshot_mode="off"
            )
            if not self.policy.prepare_arenas():
                raise RuntimeError("FastWAM graph arena reservation requires an available native RPU")
            print(f"Reserved {arena_count} Graph arenas for this stage", flush=True)

    def __call__(self, source, weights, row_multiple=16):
        assert source.device.type == "cpu" and source.dtype == torch.float16
        m = prod(source.shape[:-1])
        m_pad = round_up(m, row_multiple)
        geometry = (m_pad, weights.k_pad, weights.n_pad)
        graph = self.graphs.get(geometry)
        if graph is None:
            graph = self.graphs[geometry] = LinearGraph(*geometry, self.policy)
        matrix = F.pad(source.reshape(m, weights.k), (0, weights.k_pad - weights.k, 0, m_pad - m))
        return graph(matrix, weights)[:m, :weights.n].reshape(*source.shape[:-1], weights.n).contiguous()

    def bind(self, module):
        count = 0
        for layer in module.modules():
            if isinstance(layer, torch.nn.Linear):
                weights = LinearWeights(layer.weight, layer.bias)
                layer.forward = lambda source, weights=weights: self(source, weights)
                layer.weight = None
                layer.bias = None
                count += 1
        return count

    def stats(self):
        return {"x".join(map(str, key)): graph.stats() for key, graph in self.graphs.items()}

    def clear(self):
        for graph in self.graphs.values():
            graph.cache.clear()
        self.graphs.clear()


def bind_single_frame_convolution(layer, bank=None, causal=False):
    if layer.groups != 1 or layer.padding_mode != "zeros":
        raise ValueError("FastWAM convolution requires dense weights and zero padding")
    weight = layer.weight
    padding = layer.padding[-2:]
    if causal:
        tap = layer._padding[4]
        if layer.stride[0] != 1 or layer.dilation[0] != 1 or tap >= weight.size(2):
            raise ValueError("Unsupported single-frame causal convolution")
        weight = weight[:, :, tap]
        padding = (layer._padding[2], layer._padding[0])
    elif weight.ndim == 5:
        if layer.kernel_size[0] != 1 or layer.padding[0] != 0 or layer.stride[0] != 1:
            raise ValueError("Unsupported temporal patch embedding")
        weight = weight.squeeze(2)
    kernel, stride, dilation = layer.kernel_size[-2:], layer.stride[-2:], layer.dilation[-2:]
    weights = LinearWeights(weight.flatten(1), layer.bias) if bank is not None else None
    cpu_weight = weight.float() if bank is None else None
    cpu_bias = layer.bias.float() if bank is None and layer.bias is not None else None
    is_3d = layer.weight.ndim == 5

    def forward(source, cache_x=None):
        if is_3d:
            if source.size(2) != 1 or cache_x is not None:
                raise ValueError("FastWAM convolution expects the first frame without a temporal cache")
            source = source.squeeze(2)
        if bank is None:
            output = F.conv2d(source.float(), cpu_weight, cpu_bias, stride, padding, dilation).half()
            return output.unsqueeze(2) if is_3d else output
        output_shape = tuple(
            (size + 2 * pad - dil * (extent - 1) - 1) // step + 1
            for size, pad, dil, extent, step in zip(source.shape[-2:], padding, dilation, kernel, stride, strict=True)
        )
        columns = F.unfold(source, kernel, dilation=dilation, padding=padding, stride=stride).transpose(1, 2)
        chunk = 128
        output = torch.cat([bank(tile, weights, row_multiple=chunk) for tile in columns.split(chunk, dim=1)], dim=1)
        output = output.transpose(1, 2).reshape(source.size(0), weights.n, *output_shape).contiguous()
        return output.unsqueeze(2) if is_3d else output

    layer.forward = forward
    layer.weight = None
    layer.bias = None
