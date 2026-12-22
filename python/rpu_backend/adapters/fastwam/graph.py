"""Policy-owned graph segments with fixed RPU bindings."""
from __future__ import annotations

import struct

import torch

from rpu_backend.graph import GraphCache, GraphRuntimePolicy, GraphSignature

from .weights import LAYERS


def device_empty(*shape):
    return torch.empty(shape, dtype=torch.float16, device="rpu")


class GraphBank:
    def __init__(self, config, text_groups=0, runtime_policy=None):

        # One state update, seven VAE stages, two timestep initializers,
        # one action condition, and the expert groups for each pass.
        capacity = (1 + 7 + 2 + 1 + len(config.layer_ranges(LAYERS, True))
                    + config.steps * len(config.layer_ranges(LAYERS, False)) + text_groups)
        # Launch fixes the arena pool for the process, even after a policy
        # closes. The same 64 slots cover both shipped profiles, optional
        # UMT5 and tiled video with a ten-step action pass. Unusual plans
        # can explicitly share a larger GraphRuntimePolicy across owners.
        required = capacity + 2
        if runtime_policy is None:
            runtime_policy = GraphRuntimePolicy.from_environment(
                execution_core_count=8, graph_arena_count=max(64, required), batch_snapshot_mode="off"
            )
        elif not isinstance(runtime_policy, GraphRuntimePolicy):
            raise TypeError("graph_runtime_policy must be a GraphRuntimePolicy")
        if runtime_policy.execution_core_count != 8 or runtime_policy.graph_arena_count < required:
            raise ValueError(f"FastWAM requires eight cores and at least {required} graph arenas")
        if not runtime_policy.prepare_arenas():
            raise RuntimeError("Could not reserve FastWAM graph arenas")
        self.cache = GraphCache(max_entries=capacity, runtime_policy=runtime_policy)
        self.signatures = {}
        self.shape = (*config.graph_shape, struct.unpack("q", struct.pack("d", config.shift))[0])

    def run(self, name, build, *args, geometry=()):
        # A segment has exactly one live layout. A longer prompt can
        # require a larger bucket during warmup. Preserve unrelated entries.
        entry = self.signatures.get(name)
        if entry is None or entry[0] != geometry:
            if entry is not None:
                self.cache.evict(entry[1])
            signature = GraphSignature(op_id=f"fastwam_{name}", shapes=(*self.shape, *geometry),
                                       dtypes=(torch.float16,))
            self.signatures[name] = geometry, signature
        else:
            signature = entry[1]
        with self.cache.capture(signature) as graph:
            replay = graph.state() == 3
            # A capture failure must not leave a borrowed graph in its traceback.
            del graph
            if replay:
                # The adapter only updates contents of fixed, owner-held
                # tensors. Graph admission still checks every signature.
                torch.ops.rpu.fastwam_replay()
            else:
                build(*args)

    def report(self):
        entries = self.cache.snapshot()
        return {
            "entries": len(entries),
            "arenas": self.cache.runtime_policy.graph_arena_count,
            "replays": sum(e.replay_count for e in entries),
            "recaptures": sum(e.recapture_count for e in entries),
            "queue_hits": sum(e.prepared_segment_hit_total for e in entries),
            "queue_misses": sum(e.prepared_segment_miss_total for e in entries),
            "submits": sum(e.hw_batch_submit_total for e in entries),
            "invariant_ok": self.cache.cache_invariant_ok(),
            "replayable": all(e.kernel_count > 0 and not e.non_replayable_reason for e in entries),
            "frozen": self.cache.is_frozen(),
        }

    def clear(self):
        self.cache.clear()
        self.signatures.clear()


class Buffers:
    def __init__(self):
        self.buffers = {}

    def slot(self, key, shape):
        if key not in self.buffers:
            self.buffers[key] = device_empty(*shape)
        value = self.buffers[key]
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"FastWAM buffer {key} changed shape")
        return value

    def linear(self, name, x, weights):
        weight, bias = weights
        out = self.slot(name, (x.size(0), weight.size(0)))
        # Launch retains the host address array through Graph replay.
        address = (name, "addresses")
        if address not in self.buffers:
            self.buffers[address] = torch.zeros(4, dtype=torch.int64)
        torch.ops.rpu.fastwam_linear(x, weight, bias, out, self.buffers[address])
        return out

    def math(self, name, x, op, rhs=None, scalar=0.0, out=None):
        if out is None:
            out = self.slot(name, x.shape)
        torch.ops.rpu.fastwam_math(x, rhs, out, op, scalar, False)
        return out
