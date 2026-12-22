"""Graph execution for FastWAM video prefill and action denoising."""
from __future__ import annotations

import torch

from rpu_backend.api.fastwam_config import align, cache_shape
from .graph import Buffers, GraphBank, device_empty
from .inputs import pack_image, pack_noise, pack_state, prompt_bucket
from .vae import FirstFrameEncoder
from .weights import ATTENTION, LAYERS, TEXT_DIM, ExpertWeights, linear_fp16, time_features


class Expert(Buffers):
    def __init__(self, weights, config, graphs, prefix):
        super().__init__()
        self.weights = weights
        self.video = weights.video
        self.kind = "video" if self.video else "action"
        self.graphs = graphs
        self.prefix = prefix
        self.boundaries = {}
        self.condition = [
            device_empty(*cache_shape(config.context_length)) for _ in range(2 if self.video else 2 * LAYERS)
        ]
        if self.video:
            self.patches = device_empty(align(config.video_tokens), 48 * 4)
        else:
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
            per_layer = []
            for i, base in enumerate(self.weights.base_modulation):
                y = self.math(("modulation", step, i), x[step].view(6, width), "add", base)
                rows = y.view(6, 1, width)
                for pos in (1, 4):
                    self.math(None, rows[pos], "add_scalar", scalar=1.0, out=rows[pos])
                per_layer.append(rows)
            self.modulations.append(per_layer)

    def _embed_context(self, context):
        x = self.project("text_embedding.0", context)
        x = self.math("text_embedding.1", x, "gelu")
        return self.project("text_embedding.2", x)

    def _action_condition(self, context, bucket):
        embedded = self._embed_context(context)
        for group in self.weights.groups:
            torch.ops.rpu.fastwam_condition(
                group.handle, embedded, bucket, self.condition[2 * group.first:2 * group.end]
            )

    def _group(self, group, step, bucket, context=None, latents=None):
        first, end = group.first, group.end
        if first:
            x = self.boundaries[first]
        elif self.video:
            torch.ops.rpu.fastwam_latent_patches(latents, self.patches)
            x = self.project("patch_embedding", self.patches)
            self._embed_context(context)
        else:
            x = self.project("action_encoder", self.sample)

        x = torch.ops.rpu.fastwam_forward(
            group.handle, x, self.modulations[step][first:end], self.prefix[3 * first:3 * end],
            self.condition if self.video else self.condition[2 * first:2 * end],
            self.buffers["text_embedding.2"] if self.video else None, bucket,
        )
        if end < LAYERS:
            self.boundaries[end] = x
        elif not self.video:
            velocity = self.math("delta", self.project("head", x), "mul_scalar", scalar=self.deltas[step])
            self.math(None, self.sample, "add", velocity, out=self.sample)

    def prefill(self, latents, context, bucket):
        for group in self.weights.groups:
            self.graphs.run(f"video_{group.first}", self._group, group, 0, bucket, context, latents,
                            geometry=(group.first, group.end, bucket))

    def denoise(self, noise, context, bucket):
        self.sample.copy_(noise)
        self.graphs.run("action_condition", self._action_condition, context, bucket, geometry=(bucket,))
        for step in range(len(self.deltas)):
            for group in self.weights.groups:
                self.graphs.run(f"action_{step}_{group.first}", self._group, group, step, 0,
                                geometry=(step, group.first, group.end))
        return self.sample.cpu()


class FastWAMRuntime(Buffers):
    def __init__(self, config, checkpoint, vae_path, stats, text_assets=None, graph_runtime_policy=None):
        super().__init__()
        self.config = config
        self.stats = stats
        self.bucket = 0
        self.text = None
        self.expert_weights = []
        torch.rpu.set_caching_allocator(True)
        self.graphs = GraphBank(config, text_groups=0 if text_assets is None else text_assets.groups,
                                runtime_policy=graph_runtime_policy)
        try:
            self.vae = FirstFrameEncoder(config, vae_path, self.graphs)
            self.state = device_empty(16, align(config.state_dim))
            self.context = torch.zeros((align(config.context_length), TEXT_DIM), dtype=torch.float16).to("rpu")
            encoder = checkpoint["proprio_encoder"]
            self.state_weights = linear_fp16(encoder["weight"], encoder["bias"])
            # A single packed prefix per layer. Action steps rewrite only
            # the tile shared with the last video tokens and their suffix.
            kv = cache_shape(config.video_tokens + config.horizon)
            tail = (2, 8, max(1, config.video_tokens % 16), ATTENTION // 8)
            prefix = [device_empty(*shape) for _ in range(LAYERS) for shape in (kv, kv, tail)]
            for video in (True, False):
                weights = ExpertWeights(checkpoint["mot"], config, video)
                self.expert_weights.append(weights)
                expert = Expert(weights, config, self.graphs, prefix)
                if video:
                    self.video = expert
                else:
                    self.action = expert
            if text_assets is not None:
                from .text import TextEncoder

                self.text = TextEncoder(text_assets, self.graphs)
        except BaseException:
            self.close()
            raise

    def _build_state(self):
        state = self.linear("state", self.state, self.state_weights)
        torch.ops.rpu.fastwam_state_token(state, self.context, self.config.text_length)

    def run(self, image, state, embedding, noise, seed, normalized):
        config = self.config
        bucket = max(self.bucket, prompt_bucket(embedding))
        if bucket > self.bucket and self.graphs.cache.is_frozen():
            raise ValueError("Prompt exceeds the prepared FastWAM text bucket. Call prepare_graphs with this prompt.")
        state = pack_state(config, self.stats, state, normalized)
        noise = pack_noise(config, noise, seed)
        return self._forward(image, state, embedding, noise, bucket)

    def _forward(self, image, state, embedding, noise, bucket):
        config = self.config
        packed = pack_image(config, image)
        self.bucket = bucket
        self.context[:config.text_length].copy_(embedding)
        self.state.copy_(state)
        self.graphs.run("state", self._build_state)
        latents = self.vae.encode(packed)
        self.video.prefill(latents, self.context, bucket)
        output = self.action.denoise(noise, self.context, bucket)
        # Aligned and single-row slices can already be contiguous views
        # of the replay slot. Always return caller-owned CPU storage.
        return output[:config.horizon, :config.action_dim].clone(memory_format=torch.contiguous_format)

    def close(self):
        self.graphs.clear()
        for weights in self.expert_weights:
            weights.close()
        self.expert_weights.clear()
