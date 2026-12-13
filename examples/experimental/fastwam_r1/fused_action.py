"""FP16 action expert with resident parameters and device-only Graph math."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn import functional as F

from fastwam.models.wan22.wan_video_dit import sinusoidal_embedding_1d
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from graph_linear import LinearBank, LinearWeights
from run_stage import action_command, check_fixture, error, setup_action


class ActionGraph:
    def __init__(self, model, owner=None, context=None, visual=None, *, packed_cache=False, w8a16=False,
                 steps=10, fused_denoise=False, fused_ffn=False, fused_blocks=False):
        self.owner = owner if owner is not None else LinearBank(acquire_board_lock=True, arena_count=16)
        from rpu_backend.graph import GraphCache

        self.cache = GraphCache(max_entries=12, runtime_policy=self.owner.policy)
        self.buffers = {}
        self.affines = {}
        self.projections = {}
        self.shape = (32, 128)
        self.sample = self.slot("sample", self.shape)
        self.context = context if context is not None else self.slot("context", (144, 4096))
        self.visual = visual if visual is not None else [
            (self.slot((i, "visual_k"), (98, 3072)), self.slot((i, "visual_v"), (98, 3072))) for i in range(30)
        ]
        self.packed_cache = packed_cache
        self.fused_denoise = fused_denoise
        self.fused_ffn = fused_ffn
        self.fused_blocks = fused_blocks
        kv_shape = (1, 9, 3, 8, 8, 16, 16)
        if packed_cache:
            self.prefix_cache = [(self.device_empty(kv_shape), self.device_empty(kv_shape)) for _ in range(30)]
            self.condition_cache = [(self.device_empty(kv_shape), self.device_empty(kv_shape)) for _ in range(30)]
        else:
            self.kv_packed = [self.device_empty(kv_shape) for _ in range(2)]

        # In the split-half basis the existing RPU RoPE has the same dot
        # products as FastWAM adjacent-pair RoPE. Fold the permutation into
        # the self-attention Q/K projections and their elementwise gamma.
        self.rope_order = torch.arange(3072).reshape(24, 64, 2).transpose(1, 2).reshape(3072)
        for block in model.blocks:
            for tag in ("q", "k"):
                proj = getattr(block.self_attn, tag)
                proj.weight = torch.nn.Parameter(proj.weight[self.rope_order], requires_grad=False)
                proj.bias = torch.nn.Parameter(proj.bias[self.rope_order], requires_grad=False)
                norm = getattr(block.self_attn, f"norm_{tag}")
                norm.weight = torch.nn.Parameter(norm.weight[self.rope_order], requires_grad=False)
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                weight = module.weight
                if name == "action_encoder":
                    weight = F.pad(weight, (0, 128 - weight.size(1)))
                packed = LinearWeights(weight, module.bias, w8a16=w8a16 and name.startswith("blocks."))
                packed.weight = packed.weight.to("rpu")
                packed.bias = packed.bias.to("rpu")
                self.projections[name] = packed
                module.weight = module.bias = None
            elif isinstance(module, torch.nn.LayerNorm) or name.endswith(("norm_q", "norm_k")):
                if getattr(module, "weight", None) is not None:
                    gamma = module.weight.to("rpu")
                    bias = getattr(module, "bias", None)
                    self.affines[name] = (gamma, bias.to("rpu") if bias is not None else None)
        self.one = torch.ones((1, 1024), dtype=torch.float16).to("rpu")
        self.zero = torch.zeros((1, 1024), dtype=torch.float16).to("rpu")
        self.base_mod = [block.modulation.reshape(6, 1024).to("rpu") for block in model.blocks]
        freqs = model.get_freqs(32).reshape(32, 64)
        self.cos = freqs.real.half().contiguous().to("rpu")
        self.sin = freqs.imag.half().contiguous().to("rpu")
        self.freq_dim = model.freq_dim
        self.configure_steps(steps)

    def configure_steps(self, steps):
        from rpu_backend.graph import GraphSignature

        if not 1 <= steps <= 10:
            raise ValueError("FastWAM supports 1 to 10 denoising steps in this profile")
        self.cache.clear()
        self.steps = steps
        denoise_graphs = ("denoise",) if self.fused_denoise else tuple(range(steps))
        self.signatures = {
            name: GraphSignature(op_id=f"fastwam_action_{name}", shapes=(32, 129, 130, 24, 128, steps),
                                 dtypes=(torch.float16,))
            for name in ("time", "condition", *denoise_graphs)
        }
        self.schedule = WanContinuousFlowMatchScheduler().build_inference_schedule(
            steps, torch.device("cpu"), torch.float16, shift_override=5.0
        )
        self.deltas = self.schedule[1].tolist()
        self.time_input = self.slot("time_input", (16, self.freq_dim))
        self.time_input.copy_(F.pad(sinusoidal_embedding_1d(self.freq_dim, self.schedule[0]),
                                    (0, 0, 0, 16 - steps)))
        self.run_graph("time", self.build_static_modulation if self.packed_cache else self.build_time)

    @staticmethod
    def device_empty(shape):
        return torch.empty(shape, device="rpu", dtype=torch.float16)

    def slot(self, key, shape):
        if key not in self.buffers:
            self.buffers[key] = self.device_empty(shape)
        return self.buffers[key]

    def linear(self, x, name):
        params = self.projections[name]
        assert x.shape[1] == params.k_pad
        y = self.slot((name, "linear"), (x.shape[0], params.n_pad))
        if params.scale is not None:
            torch.ops.fastwam_r1.linear_w8_into(x, params.weight, params.scale, params.bias, y)
            return y
        address_key = (name, "linear_addresses")
        if address_key not in self.buffers:
            self.buffers[address_key] = torch.zeros(4, dtype=torch.int64)
        torch.ops.fastwam_r1.linear_into_stable(x, params.weight, params.bias, y, self.buffers[address_key])
        return y

    def math(self, x, name, op, b=None, beta=None, constant=0.0, dst=None):
        y = self.slot((name, op), x.shape) if dst is None else dst
        torch.ops.fastwam_r1.math_into(x, b, beta, y, op, constant)
        return y

    def norm(self, x, name):
        if name.endswith(("norm_q", "norm_k")):
            gamma, _ = self.affines[name]
            return self.math(x, name, "rms", gamma, constant=1e-6)
        gamma, beta = self.affines.get(name, (self.one, self.zero))
        return self.math(x, name, "ln", gamma, beta, constant=1e-6)

    def attention(self, q, k, v, prefix, name, layer):
        out = self.slot((name, "attention"), q.shape)
        if self.packed_cache:
            if prefix is None:
                torch.ops.fastwam_r1.cached_action_attention(q, None, None, None, None, out,
                                                               *self.condition_cache[layer])
            else:
                torch.ops.fastwam_r1.cached_action_attention(q, k, v, self.cos, self.sin, out,
                                                               *self.prefix_cache[layer])
            return out
        pk, pv = prefix if prefix is not None else (None, None)
        torch.ops.fastwam_r1.dense_attention_into(
            q, k, v, pk, pv, self.cos if pk is not None else None, self.sin if pk is not None else None,
            out, *self.kv_packed,
        )
        return out

    def modulate(self, x, shift, scale, name):
        a = self.math(scale, name, "add_scalar", constant=1.0)
        return self.shift_scale(x, shift, a, name)

    def shift_scale(self, x, shift, scale, name):
        b = self.math(x, name, "mul", scale)
        return self.math(b, name, "add", shift)

    def norm_modulate(self, x, norm, shift, scale, name, *, scale_prepared):
        if not self.fused_blocks:
            modulate = self.shift_scale if scale_prepared else self.modulate
            return modulate(self.norm(x, norm), shift, scale, name)
        if not scale_prepared:
            scale = self.math(scale, name, "add_scalar", constant=1.0)
        gamma, beta = self.affines.get(norm, (self.one, self.zero))
        out = self.slot((name, "norm_modulate"), x.shape)
        torch.ops.fastwam_r1.norm_modulate_into(x, gamma, beta, scale, shift, out)
        return out

    def gated_add(self, base, gate, residual, name):
        if self.fused_blocks:
            out = self.slot((name, "add"), base.shape)
            torch.ops.fastwam_r1.gated_residual_into(base, gate, residual, out)
            return out
        r = self.math(residual, name, "mul", gate)
        return self.math(base, name, "add", r)

    def attention_projections(self, x, name, tags):
        if not self.fused_blocks:
            outputs = []
            for tag in tags:
                y = self.linear(x, f"{name}.{tag}")
                outputs.append(y if tag == "v" else self.norm(y, f"{name}.norm_{tag}"))
            return outputs
        packed = [self.projections[f"{name}.{tag}"] for tag in tags]
        gammas = [self.affines[f"{name}.norm_{tag}"][0] for tag in tags if tag != "v"]
        outputs = [self.slot((f"{name}.v", "linear") if tag == "v" else (f"{name}.norm_{tag}", "rms"),
                             (x.shape[0], 3072)) for tag in tags]
        torch.ops.fastwam_r1.project_qkv_w8_into(x, [p.weight for p in packed], [p.scale for p in packed],
                                                [p.bias for p in packed], gammas, outputs)
        return outputs

    def feed_forward(self, x, name):
        if not self.fused_ffn:
            hidden = self.math(self.linear(x, f"{name}.0"), f"{name}.1", "gelu")
            return self.linear(hidden, f"{name}.2")
        up = self.projections[f"{name}.0"]
        down = self.projections[f"{name}.2"]
        out = self.slot((f"{name}.2", "linear"), x.shape)
        torch.ops.fastwam_r1.ffn_w8_into(x, up.weight, up.scale, up.bias, down.weight, down.scale, down.bias, out)
        return out

    def build_time(self):
        x = self.linear(self.time_input, "time_embedding.0")
        x = self.math(x, "time_embedding.1", "silu")
        x = self.linear(x, "time_embedding.2")
        x = self.math(x, "time_projection.0", "silu")
        return self.linear(x, "time_projection.1")

    def build_static_modulation(self):
        time_mod = self.build_time()
        width = self.base_mod[0].shape[-1]
        self.step_modulation = []
        for index in range(self.steps):
            per_layer = []
            for layer in range(len(self.base_mod)):
                modulation = self.base_mod[layer]
                name = ("static_modulation", index, layer)
                y = self.math(time_mod[index].view(6, width), name, "add", modulation)
                shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = y.view(6, 1, width).unbind(0)
                scale = self.math(scale, (name, "self"), "add_scalar", constant=1.0)
                scale_ffn = self.math(scale_ffn, (name, "ffn"), "add_scalar", constant=1.0)
                per_layer.append((shift, scale, gate, shift_ffn, scale_ffn, gate_ffn))
            self.step_modulation.append(per_layer)

    def build_condition(self):
        x = self.linear(self.context, "text_embedding.0")
        x = self.math(x, "text_embedding.1", "gelu")
        x = self.linear(x, "text_embedding.2")
        for index in range(30):
            name = f"blocks.{index}.cross_attn"
            k, v = self.attention_projections(x, name, "kv")
            if self.packed_cache:
                torch.ops.fastwam_r1.prepare_action_kv(k, v, *self.condition_cache[index])
                torch.ops.fastwam_r1.prepare_action_kv(*self.visual[index], *self.prefix_cache[index])

    def build_step(self, index, delta):
        x = self.linear(self.sample, "action_encoder")
        t_mod = self.buffers[("time_projection.1", "linear")][index].view(6, 1024)
        for layer in range(30):
            name = f"blocks.{layer}"
            if self.packed_cache:
                shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = self.step_modulation[index][layer]
            else:
                shifts = self.math(t_mod, name, "add", self.base_mod[layer]).view(6, 1, 1024)
                shift, scale, gate, shift_ffn, scale_ffn, gate_ffn = shifts.unbind(0)
            inputs = self.norm_modulate(x, f"{name}.norm1", shift, scale, f"{name}.self_attn",
                                        scale_prepared=self.packed_cache)
            attn = f"{name}.self_attn"
            q, k, v = self.attention_projections(inputs, attn, "qkv")
            y = self.attention(q, k, v, self.visual[layer], attn, layer)
            x = self.gated_add(x, gate, self.linear(y, f"{attn}.o"), f"{name}.self_residual")

            attn = f"{name}.cross_attn"
            q, = self.attention_projections(self.norm(x, f"{name}.norm3"), attn, "q")
            k = self.buffers[(f"{attn}.norm_k", "rms")]
            v = self.buffers[(f"{attn}.v", "linear")]
            y = self.attention(q, k, v, None, attn, layer)
            x = self.math(x, f"{name}.cross_residual", "add", self.linear(y, f"{attn}.o"))
            y = self.norm_modulate(x, f"{name}.norm2", shift_ffn, scale_ffn, f"{name}.ffn_input",
                                   scale_prepared=self.packed_cache)
            x = self.gated_add(x, gate_ffn, self.feed_forward(y, f"{name}.ffn"), f"{name}.ffn_residual")

        velocity = self.math(self.linear(x, "head"), "euler_delta", "mul_scalar", constant=delta)
        self.math(self.sample, "euler_update", "add", velocity, dst=self.sample)

    def run_graph(self, name, build, *args):
        with self.cache.capture(self.signatures[name]) as graph:
            if graph.state() == 3:
                torch.ops.fastwam_r1.replay_fixed_action_graph()
            else:
                build(*args)

    def run(self, fixture):
        condition, mask = fixture["condition"]
        assert mask.all() and all(torch.equal(a, b) for a, b in zip(self.schedule, fixture["schedule"], strict=True))
        # Prefix tensors enter this action-only benchmark in a normalized
        # layout. This is a change of coordinate order with no arithmetic.
        self.context.copy_(F.pad(condition[0], (0, 0, 0, 15)))
        for (k_slot, v_slot), k, v in zip(self.visual, *fixture["visual_kv"], strict=True):
            k_slot.copy_(k[0, :, self.rope_order].contiguous())
            v_slot.copy_(v[0])
        noise = torch.randn((32, 7), generator=torch.Generator().manual_seed(fixture["seed"])).half()
        return self.predict(F.pad(noise, (0, 121)))

    def predict(self, padded_noise):
        self.sample.copy_(padded_noise)
        self.run_graph("condition", self.build_condition)
        if self.fused_denoise:
            self.run_graph("denoise", self.build_denoise)
        else:
            for i, delta in enumerate(self.deltas):
                self.run_graph(i, self.build_step, i, delta)
        return self.sample.cpu()[:, :7].contiguous()

    def build_denoise(self):
        for i, delta in enumerate(self.deltas):
            self.build_step(i, delta)

    def report(self):
        entries = self.cache.snapshot()
        assert len(entries) == self.cache.size() == len(self.signatures) and self.cache.cache_invariant_ok()
        assert all(entry.kernel_count > 0 and entry.recapture_count == 0 and not entry.non_replayable_reason
                   for entry in entries)
        report = dict(builds=len(entries), replays=sum(e.replay_count for e in entries),
                      kernels=sum(e.kernel_count for e in entries), recaptures=0)
        self.cache.clear()
        return report


def bench(paths, fused_video=False, *, packed_cache=False, w8a16=False, fused_denoise=False,
          fused_ffn=False, fused_blocks=False):
    fixtures = []
    for path in paths:
        check_fixture(path)
        fixture = torch.load(path, weights_only=True)
        fixture["condition"] = torch.load(path.with_suffix(".proprio-rpu.pt"), weights_only=True)
        vision = ".video-fused.pt" if fused_video else ".video-rpu.pt"
        fixture["visual_kv"] = torch.load(path.with_suffix(vision), weights_only=True)
        fixtures.append(fixture)
    model = setup_action(sys.stdin.buffer, direct_archive=True)
    action = ActionGraph(model, packed_cache=packed_cache, w8a16=w8a16,
                         fused_denoise=fused_denoise, fused_ffn=fused_ffn, fused_blocks=fused_blocks)
    del model
    runs, outputs = [], {}
    for i in range(7):
        index = i % len(fixtures)
        started = time.perf_counter()
        result = action.run(fixtures[index])
        elapsed = time.perf_counter() - started
        metrics = error(result, fixtures[index]["action"])
        command = action_command(result)
        mismatches = int((command[:, -1] != fixtures[index]["command"][:, -1]).sum())
        assert index not in outputs or torch.equal(result, outputs[index])
        outputs[index] = result.clone()
        record = dict(fixture=paths[index].name, warmup=i < 2, seconds=elapsed,
                      max_abs=metrics["max_abs"], mean_abs=metrics["mean_abs"],
                      gripper_mismatches=mismatches)
        print(json.dumps(record), flush=True)
        if not w8a16 and (metrics["max_abs"] > 0.01 or mismatches):
            raise RuntimeError("Device action output exceeds the comparison guard")
        runs.append(record)
    assert not torch.equal(outputs[0], outputs[1])
    return dict(profile="all-rpu action expert", fused_video=fused_video, packed_cache=packed_cache,
                w8a16=w8a16, fused_denoise=fused_denoise, fused_ffn=fused_ffn, fused_blocks=fused_blocks, runs=runs,
                median_seconds=statistics.median(x["seconds"] for x in runs if not x["warmup"]),
                graph=action.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fused-action",))
    parser.add_argument("paths", type=Path, nargs=2)
    parser.add_argument("--fused-video", action="store_true")
    parser.add_argument("--packed-cache", action="store_true")
    parser.add_argument("--w8a16", action="store_true")
    parser.add_argument("--fused-denoise", action="store_true")
    parser.add_argument("--fused-ffn", action="store_true")
    parser.add_argument("--fused-blocks", action="store_true")
    args = parser.parse_args()
    if (args.fused_ffn or args.fused_blocks) and not args.w8a16:
        parser.error("--fused-ffn and --fused-blocks require --w8a16")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = bench(args.paths, args.fused_video, packed_cache=args.packed_cache, w8a16=args.w8a16,
                       fused_denoise=args.fused_denoise, fused_ffn=args.fused_ffn, fused_blocks=args.fused_blocks)
    print("FASTWAM_R1_FUSED=" + json.dumps(result), flush=True)
