"""FastWAM checkpoint and RPU resource ownership."""
from __future__ import annotations

from rpu_backend.runtime.registry import register_adapter

from rpu_backend.api.fastwam_config import FastWAMConfig
from .inputs import DatasetStats
from .vae import validate_vae
from .weights import load_checkpoint


class FastWAMAdapter:
    def __init__(self, checkpoint, *, config, vae_path, stats_path, text_path=None, tokenizer_path=None,
                 graph_runtime_policy=None):
        if not isinstance(config, FastWAMConfig):
            raise TypeError("config must be a FastWAMConfig")
        if (text_path is None) != (tokenizer_path is None):
            raise ValueError("Provide both text_path and tokenizer_path, or use precomputed embeddings")
        self.config = config
        self.graph_runtime_policy = graph_runtime_policy
        self.stats = DatasetStats(stats_path, config)
        self.vae_path = vae_path
        validate_vae(vae_path)
        self.text_assets = None
        if text_path is not None:
            from .text import TextAssets

            self.text_assets = TextAssets(text_path, tokenizer_path, config)
        self.checkpoint = load_checkpoint(checkpoint, config)
        self.runtime = None

    def to_rpu(self):
        if self.runtime is not None:
            return
        if self.checkpoint is None:
            raise RuntimeError("Reload FastWAM from a clean checkpoint after closing or failed preparation")
        from .runtime import FastWAMRuntime

        checkpoint, self.checkpoint = self.checkpoint, None
        self.runtime = FastWAMRuntime(
            self.config, checkpoint, self.vae_path, self.stats, self.text_assets, self.graph_runtime_policy,
        )

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self.checkpoint = None


register_adapter("FastWAM", FastWAMAdapter)
