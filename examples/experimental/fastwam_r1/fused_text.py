"""Device-only numerical path for the two validated FastWAM UMT5 inputs."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

import torch

from fastwam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer, T5LayerNorm, WanTextEncoder
from fused_action import ActionGraph
from graph_linear import LinearBank, LinearWeights
from run_stage import check_fixture, error, receive_text_archive


class TextGraph(ActionGraph):
    def __init__(self, model):
        self.owner = LinearBank(acquire_board_lock=True, arena_count=2)
        from rpu_backend.graph import GraphCache, GraphSignature

        self.cache = GraphCache(max_entries=1, runtime_policy=self.owner.policy)
        self.signatures = {"text": GraphSignature(op_id="fastwam_umt5_fp16", shapes=(128, 64, 4096, 10240, 24),
                                                  dtypes=(torch.float16,))}
        self.buffers, self.projections, self.affines = {}, {}, {}
        self.hidden = self.slot("embedding", (128, 4096))
        self.keep = self.slot("keep_keys", (1, 128))
        self.mask = self.slot("mask_keys", (1, 128))
        self.output_mask = self.slot("mask_output", (128, 4096))
        self.scale = 1 / 16
        self.biases = {}
        modules = dict(model.named_modules())

        def install(key, tensor):
            name, leaf = key.rsplit(".", 1)
            layer = modules[name]
            if tensor is None:
                self.embedding = self.device_empty(layer.weight.shape)
                return self.embedding
            index = int(name.split(".")[1]) if name.startswith("blocks.") else None
            scaled = index is None or index >= 19
            if isinstance(layer, torch.nn.Linear):
                assert leaf == "weight"
                if scaled and name.endswith(("attn.o", "ffn.fc2")):
                    tensor = tensor * self.scale
                packed = LinearWeights(tensor, None)
                packed.weight = packed.weight.to("rpu")
                packed.bias = packed.bias.to("rpu")
                self.projections[name] = packed
            elif isinstance(layer, T5LayerNorm):
                self.affines[name] = tensor.to("rpu"), layer.eps * (self.scale ** 2 if scaled else 1)
            elif name.endswith(".pos_embedding.embedding"):
                assert index is not None and leaf == "weight"
                layer.weight = torch.nn.Parameter(tensor, requires_grad=False)
                relative = model.blocks[index].pos_embedding(128, 128)
                self.biases[index] = relative.reshape(8, 8, 128, 128).contiguous().to("rpu")
                layer.weight = None
            else:
                raise ValueError(f"Unused text weight {key}")

        receive_text_archive(model, sys.stdin.buffer, consume=install)

    def math(self, x, name, op, b=None, beta=None, constant=0.0, dst=None):
        if x.numel() <= 512 * 1024:
            return super().math(x, name, op, b, beta, constant, dst)
        assert op in ("mul", "gelu") and beta is None and dst is None
        y = self.slot((name, op), x.shape)
        for index in range(0, x.size(0), 32):
            torch.ops.fastwam_r1.math_into(x[index:index + 32], None if b is None else b[index:index + 32],
                                           None, y[index:index + 32], op, constant)
        return y

    def norm(self, x, name):
        gamma, eps = self.affines[name]
        return self.math(x, name, "rms", gamma, constant=eps)

    def build(self):
        x = self.hidden
        for i in range(24):
            name = f"blocks.{i}"
            if i == 19:
                x = self.math(x, name, "mul_scalar", constant=self.scale)
            h = self.norm(x, f"{name}.norm1")
            attn = f"{name}.attn"
            q = self.linear(h, f"{attn}.q")
            k = self.linear(h, f"{attn}.k")
            v = self.linear(h, f"{attn}.v")
            y = self.slot((attn, "attention"), x.shape)
            torch.ops.fastwam_r1.dense_text_attention_into(q, k, v, self.biases[i], self.keep, self.mask, y)
            x = self.math(x, f"{name}.attention_residual", "add", self.linear(y, f"{attn}.o"))
            y = self.norm(x, f"{name}.norm2")
            gate = self.math(self.linear(y, f"{name}.ffn.gate.0"), f"{name}.ffn.gate.1", "gelu")
            y = self.math(self.linear(y, f"{name}.ffn.fc1"), f"{name}.ffn_product", "mul", gate)
            x = self.math(x, f"{name}.ffn_residual", "add", self.linear(y, f"{name}.ffn.fc2"))
        self.math(self.norm(x, "norm"), "output", "mul", self.output_mask)

    def run(self, ids, mask):
        # Tokenization and padding metadata are supplied at ingress.
        self.keep.copy_(mask.to(torch.float16))
        self.mask.copy_((~mask).to(torch.float16) * torch.finfo(torch.float16).min)
        self.output_mask.copy_(mask.reshape(128, 1).half().expand(128, 4096).contiguous())
        self.hidden.copy_(torch.ops.rpu.gather_embedding(self.embedding, ids[0].to(torch.int32).to("rpu")))
        self.run_graph("text", self.build)
        return self.buffers[("output", "mul")].cpu().clone().unsqueeze(0)

    def verify_residuals(self):
        # For this exact two-prompt profile the upstream overflow clamp must
        # never activate. Reject the experiment if a residual is non-finite.
        checked = 0
        for key, value in self.buffers.items():
            if isinstance(key, tuple) and key[0].endswith("_residual"):
                assert torch.isfinite(value.cpu()).all(), f"Non-finite UMT5 residual {key}"
                checked += 1
        assert checked == 48

    def report(self):
        (e,) = self.cache.snapshot()
        assert self.cache.cache_invariant_ok() and e.kernel_count > 0 and e.recapture_count == 0
        assert not e.non_replayable_reason and e.replay_count == 6
        result = dict(builds=1, replays=e.replay_count, kernels=e.kernel_count, recaptures=0)
        self.cache.clear()
        return result


def bench(paths):
    tokenizer = HuggingfaceTokenizer(name=str(Path("umt5-xxl").resolve()), seq_len=128, clean="whitespace",
                                    local_files_only=True)
    fixtures = []
    for path in paths:
        check_fixture(path)
        fixture = torch.load(path, weights_only=True)
        ids, mask = tokenizer(fixture["prompt"], return_mask=True, add_special_tokens=True)
        fixtures.append((ids, mask.bool(), fixture["prompt_condition"][0]))
    with torch.device("meta"):
        model = WanTextEncoder()
    text = TextGraph(model)
    runs, outputs = [], {}
    for i in range(7):
        index = i % len(paths)
        ids, mask, expected = fixtures[index]
        started = time.perf_counter()
        output = text.run(ids, mask)
        elapsed = time.perf_counter() - started
        if i < 2:
            text.verify_residuals()
        metrics = error(output, expected)
        assert index not in outputs or torch.equal(output, outputs[index])
        if index not in outputs:
            torch.save((output, torch.ones_like(mask)), paths[index].with_suffix(".text-fused.pt"))
        outputs[index] = output.clone()
        record = dict(fixture=paths[index].name, warmup=i < 2, seconds=elapsed, metrics=metrics)
        print(json.dumps(record), flush=True)
        runs.append(record)
    assert not torch.equal(outputs[0], outputs[1])
    return dict(runs=runs, graph=text.report(),
                median_seconds=statistics.median(x["seconds"] for x in runs if not x["warmup"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fused-text",))
    parser.add_argument("paths", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        result = bench(args.paths)
    print("FASTWAM_R1_TEXT=" + json.dumps(result), flush=True)
