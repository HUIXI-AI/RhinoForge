"""Graph execution for FastWAM video prefill and action denoising."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

from rpu_backend.api.fastwam_config import align, cache_shape
from .graph import Buffers, GraphBank, device_empty
from .inputs import pack_image, pack_noise, pack_state, prompt_bucket
from .vae import FirstFrameEncoder
from .weights import ATTENTION, LAYERS, TEXT_DIM, ExpertWeights, linear_fp16, time_features


class Expert(Buffers):
    def __init__(self, weights, config, graphs, prefix, tails):
        super().__init__()
        self.weights = weights
        self.video = weights.video
        self.kind = "video" if self.video else "action"
        self.graphs = graphs
        self.prefix, self.tails = prefix, tails
        self.boundaries = {}
        self.condition = [
            device_empty(*cache_shape(config.context_length)) for _ in range(2 * (LAYERS - int(self.video)))
        ]
        if not self.video:
            self.sample = device_empty(align(config.horizon), config.action_pitch)
        features, self.deltas = time_features(config, self.video)
        self.time_input = features.to("rpu")
        self.modulations = []
        self.graphs.run(self.kind + "_time", self._build_time)

    def project(self, name, x):
        return self.linear(name, x, self.weights.linears[name])

    def _build_time(self):
        x = self.project("time_embedding.0", self.time_input)
        x = self.math("time_embedding.1", x, "silu")
        x = self.project("time_embedding.2", x)
        x = self.math("time_projection.0", x, "silu")
        x = self.project("time_projection.1", x)
        width = self.weights.width
        self.modulations = []
        for step in range(len(self.deltas)):
            per_group = {}
            for group in self.weights.groups:
                values = device_empty(group.end - group.first, 6, width)
                for i in range(group.first, group.end):
                    rows = values[i - group.first]
                    self.math(None, x[step].view(6, width), "add", self.weights.base_modulation[i], out=rows)
                    for pos in (1, 4):
                        vector = rows[pos:pos + 1]
                        self.math(None, vector, "add_scalar", scalar=1.0, out=vector)
                per_group[group.first] = values
            self.modulations.append(per_group)

    def project_condition(self, context, bucket, tail):
        # Use different storage for the prompt projection and its last tile.
        # A graph never changes its tensor bindings when the instruction changes.
        def project(name, source):
            return self.linear((name, tail), source, self.weights.linears[name])

        x = project("text_embedding.0", context)
        x = self.math(("text_embedding.1", tail), x, "gelu")
        embedded = project("text_embedding.2", x)
        for group in self.weights.groups:
            caches = self.condition[2 * group.first:2 * group.end]
            if caches:
                torch.ops.rpu.fastwam_condition(group.handle, embedded, bucket, caches, tail)

    def _group(self, group, step, patches=None):
        first, end = group.first, group.end
        if first:
            x = self.boundaries[first]
        elif self.video:
            x = self.project("patch_embedding", patches)
        else:
            x = self.project("action_encoder", self.sample)

        x = torch.ops.rpu.fastwam_forward(
            group.handle, x, self.modulations[step][first], self.prefix[2 * first:2 * end],
            self.tails, first, self.condition[2 * first:2 * end],
        )
        if end < LAYERS:
            self.boundaries[end] = x
        elif not self.video:
            velocity = self.math("delta", self.project("head", x), "mul_scalar", scalar=self.deltas[step])
            self.math(None, self.sample, "add", velocity, out=self.sample)

    def prefill(self, patches):
        for group in self.weights.groups:
            self.graphs.run(f"video_{group.first}", self._group, group, 0, patches,
                            geometry=(group.first, group.end))

    def _steps(self, group, first, end):
        for step in range(first, end):
            self._group(group, step)

    def denoise(self, noise):
        self.sample.copy_(noise)
        for first in range(0, len(self.deltas), self.graphs.step_span):
            end = min(first + self.graphs.step_span, len(self.deltas))
            for group in self.weights.groups:
                self.graphs.run(f"action_{first}_{group.first}", self._steps, group, first, end,
                                geometry=(first, end, group.first, group.end))
        return self.sample.cpu()


class FastWAMRuntime(Buffers):
    def __init__(self, config, checkpoint, vae_path, stats, text_assets=None, graph_runtime_policy=None):
        super().__init__()
        self.config = config
        self.stats = stats
        self.bucket = 0
        self.prompt = None
        self.text = None
        self.camera_pool = None
        self.expert_weights = []
        torch.rpu.set_caching_allocator(True)
        self.graphs = GraphBank(config, text_groups=0 if text_assets is None else text_assets.groups,
                                runtime_policy=graph_runtime_policy)
        try:
            self.vae = FirstFrameEncoder(config, vae_path, self.graphs)
            self.state = device_empty(16, align(config.state_dim))
            self.context = torch.zeros((align(config.context_length), TEXT_DIM), dtype=torch.float16).to("rpu")
            self.tail_rows = config.text_length % 16
            if self.tail_rows:
                self.tail_context = torch.zeros((16, TEXT_DIM), dtype=torch.float16).to("rpu")
            encoder = checkpoint["proprio_encoder"]
            self.state_weights = linear_fp16(encoder["weight"], encoder["bias"])
            # A single packed prefix per layer. Action steps rewrite only
            # the tile shared with the last video tokens and their suffix.
            kv = cache_shape(config.video_tokens + config.horizon)
            tails = device_empty(2, 8, LAYERS, max(1, config.video_tokens % 16), ATTENTION // 8)
            prefix = [device_empty(*kv) for _ in range(2 * LAYERS)]
            for video in (True, False):
                weights = ExpertWeights(checkpoint["mot"], config, video, self.graphs.groups[video])
                self.expert_weights.append(weights)
                expert = Expert(weights, config, self.graphs, prefix, tails)
                if video:
                    self.video = expert
                else:
                    self.action = expert
            if text_assets is not None:
                from .text import TextEncoder

                self.text = TextEncoder(text_assets, self.graphs)
            workers = min(config.cameras, torch.get_num_threads())
            if workers > 1:
                # Threads are started lazily, only for independent RGB resizes.
                self.camera_pool = ThreadPoolExecutor(max_workers=workers)
        except BaseException:
            self.close()
            raise

    def _build_condition(self, bucket, tail):
        state = self.linear("state", self.state, self.state_weights)
        if tail:
            context = self.tail_context if self.tail_rows else state
            if self.tail_rows:
                torch.ops.rpu.fastwam_state_token(state, context, self.tail_rows)
        else:
            context = self.context
            torch.ops.rpu.fastwam_state_token(state, context, self.config.text_length)
        self.video.project_condition(context, bucket, tail)
        if self.graphs.wide:
            self.action.project_condition(context, bucket, tail)

    def _project(self, bucket, tail):
        name = "state" if tail else "condition"
        self.graphs.run(name, self._build_condition, bucket, tail, geometry=(bucket,))
        if not self.graphs.wide:
            context = self.context
            if tail:
                context = self.tail_context if self.tail_rows else self.buffers["state"]
            self.graphs.run("action_" + name, self.action.project_condition, context, bucket, tail,
                            geometry=(bucket,))

    def _condition(self, embedding, state, bucket):
        self.state.copy_(state)
        if embedding is None:
            self._project(16, True)
            return
        # Do not publish a new prompt until both experts have updated
        # successfully. A failed update invalidates the previous cache.
        self.prompt = None
        snapshot = embedding.clone()
        self.context[:self.config.text_length].copy_(snapshot)
        if self.tail_rows:
            self.tail_context[:self.tail_rows].copy_(snapshot[-self.tail_rows:])
        if self.bucket == 0:
            self._project(16, True)  # Warm the hit path before freezing.
        self._project(bucket, False)
        self.prompt = snapshot
        self.bucket = bucket

    def run(self, image, state, embedding, noise, seed, normalized):
        config = self.config
        # Inference tensors can be edited in place without a version counter.
        # An exact FP16 match already passed the finite and bucket checks.
        same = self.prompt is not None and torch.equal(self.prompt.view(torch.int16), embedding.view(torch.int16))
        bucket = self.bucket if same else max(self.bucket, prompt_bucket(embedding))
        if bucket > self.bucket and self.graphs.cache.is_frozen():
            raise ValueError("Prompt exceeds the prepared FastWAM text bucket. Call prepare_graphs with this prompt.")
        state = pack_state(config, self.stats, state, normalized)
        noise = pack_noise(config, noise, seed)
        return self._forward(image, state, None if same else embedding, noise, bucket)

    def _forward(self, image, state, embedding, noise, bucket):
        config = self.config
        packed = pack_image(config, image)
        self._condition(embedding, state, bucket)
        patches = self.vae.encode(packed)
        self.video.prefill(patches)
        output = self.action.denoise(noise)
        # Aligned and single-row slices can already be contiguous views
        # of the replay slot. Always return caller-owned CPU storage.
        return output[:config.horizon, :config.action_dim].clone(memory_format=torch.contiguous_format)

    def close(self):
        if self.camera_pool is not None:
            self.camera_pool.shutdown()
            self.camera_pool = None
        self.graphs.clear()
        for weights in self.expert_weights:
            weights.close()
        self.expert_weights.clear()
