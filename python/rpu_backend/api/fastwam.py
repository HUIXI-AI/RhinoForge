"""FastWAM first-frame action policy."""
from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch

from .fastwam_config import FastWAMConfig
from ._execution import ExecutionSession


@dataclass(frozen=True)
class FastWAMActionOutput:
    normalized_actions: torch.Tensor
    actions: torch.Tensor


class FastWAMPolicy:
    """One resident FastWAM policy. Inputs and returned action chunks are on CPU."""

    @classmethod
    def from_checkpoint(cls, checkpoint, *, config: FastWAMConfig, vae_path, stats_path,
                        text_path=None, tokenizer_path=None, rpu_execution=None, graph_runtime_policy=None):
        from rpu_backend.runtime.registry import get_adapter

        self = cls()
        self._execution_session = ExecutionSession(
            self, rpu_execution, entry_point="FastWAMPolicy", supported={}, graph_mode="graph_cache",
        )
        self._adapter = get_adapter("FastWAM")(
            checkpoint, config=config, vae_path=vae_path, stats_path=stats_path,
            text_path=text_path, tokenizer_path=tokenizer_path, graph_runtime_policy=graph_runtime_policy,
        )
        self._finalizer = weakref.finalize(self, self._adapter.close)
        return self

    @property
    def config(self):
        return self._adapter.config

    @property
    def rpu_execution(self):
        return self._execution_session.config

    @torch.inference_mode()
    def to(self, device):
        from .causal_lm import _claim_live_instance, _release_live_instance

        if str(device) not in ("rpu", "rpu:0"):
            raise ValueError("FastWAMPolicy.to supports rpu and rpu:0")
        with self._execution_session.execute():
            if self._adapter.runtime is None:
                if not torch.rpu.is_available() or not hasattr(torch.ops.rpu, "fastwam_create"):
                    raise RuntimeError("FastWAM requires the native R1 backend with FastWAM kernels")
                _claim_live_instance(self)
                try:
                    self._adapter.to_rpu()
                except BaseException:
                    _release_live_instance(self)
                    raise
        return self

    def _runtime(self):
        runtime = self._adapter.runtime
        if runtime is None:
            raise RuntimeError("Call FastWAMPolicy.to('rpu') before inference")
        return runtime

    @torch.inference_mode()
    def encode_prompt(self, prompt: str):
        with self._execution_session.execute():
            encoder = self._runtime().text
            if encoder is None:
                raise ValueError("Provide text_path and tokenizer_path when loading FastWAM to encode prompts")
            return encoder.encode(prompt)

    @torch.inference_mode()
    def infer(self, *, state, images=None, image=None, prompt=None, embedding=None, noise=None, seed=42,
              normalized_state=False) -> FastWAMActionOutput:
        """Use RGB camera views or an assembled normalized CHW image, and text or a cached embedding."""
        from rpu_backend.adapters.fastwam.inputs import assemble_cameras, checked_tensor
        from rpu_backend.adapters.fastwam.weights import TEXT_DIM

        if (images is None) == (image is None):
            raise ValueError("Provide exactly one of images and image")
        if (prompt is None) == (embedding is None):
            raise ValueError("Provide exactly one of prompt and embedding")
        with self._execution_session.execute():
            runtime = self._runtime()
            if images is not None:
                image = assemble_cameras(self.config, images, executor=runtime.camera_pool)
            if prompt is not None:
                embedding = self.encode_prompt(prompt)
            embedding = checked_tensor(embedding, "embedding", (self.config.text_length, TEXT_DIM),
                                       allow_batch=True).half().contiguous()
            actions = runtime.run(image, state, embedding, noise, seed, normalized_state)
            if not torch.isfinite(actions).all():
                raise RuntimeError("FastWAM produced non-finite actions")
            return FastWAMActionOutput(actions, self._adapter.stats.commands(actions))

    def predict_action_chunk(self, **observation) -> torch.Tensor:
        return self.infer(**observation).actions

    def prepare_graphs(self, **observation) -> FastWAMActionOutput:
        """Capture the policy for the supplied observation and freeze replay admission."""
        with self._execution_session.execute():
            graphs = self._runtime().graphs
            graphs.cache.begin_warmup()
            output = self.infer(**observation)
            graphs.cache.freeze()
            return output

    def graph_stats(self):
        with self._execution_session.execute():
            return self._runtime().graphs.report()

    def close(self):
        from .causal_lm import _release_live_instance

        def retire():
            self._finalizer()
            _release_live_instance(self)

        self._execution_session.shutdown(retire)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
