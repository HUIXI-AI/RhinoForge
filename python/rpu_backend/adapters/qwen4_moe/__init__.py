"""Exact Qwen4-35B-A3B RTN G128 text generation on one eight-core R1."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from pathlib import Path
import threading
import time

import torch

from rpu_backend.api._execution import normalize_rpu_execution, resolve_component_rpu_execution
from rpu_backend.api.causal_lm import _claim_live_instance, _release_live_instance
from rpu_backend.api.errors import RPUBackendError, UnsupportedModelError
from rpu_backend.runtime.hw_attrs import (
    install_hw_attr_validator, mark_first_forward_done, validate_postinstall, validate_preinstall,
)
from rpu_backend.runtime.registry import register_adapter

ARCH = "Qwen4MoeForConditionalGeneration"
DRAFT_SHA = "f40cfdb0e0873ce980a9147108585155dc03e46e087da2bd78d6605af1ac93cc"
MAX_CONTEXT = 262144
VOCAB = 248320
MEDIA_IDS = frozenset({248053, 248054, 248056, 248057})


@dataclass(frozen=True)
class Profile:
    root: Path
    expert_cache: Path | None
    draft_vocab: Path | None
    optimize_m1: bool
    merge_rows: int
    ple_file: Path | None = None
    verify_k256: bool = False

    @property
    def mtp(self):
        return self.draft_vocab is not None


def _stop_ids(eos):
    if eos is None:
        return (248046, 248044)
    if type(eos) is int:
        eos = [eos]
    if not isinstance(eos, (tuple, list)) or any(type(i) is not int or not 0 <= i < VOCAB for i in eos):
        raise ValueError("eos_token_id must contain vocabulary indices")
    return tuple(eos)


def _check_inputs(input_ids, count, capacity, *, prefill_only=False):
    if (not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.shape[0] != 1
            or input_ids.shape[1] < 1 or input_ids.dtype != torch.long or input_ids.device.type != "cpu"):
        raise ValueError("Qwen4 needs one nonempty CPU int64 sequence [1, length]")
    if type(count) is not int or count < (0 if prefill_only else 1) or input_ids.size(1) + count > capacity:
        raise ValueError("prompt and max_new_tokens must fit the installed Qwen4 context")
    ids = input_ids[0].tolist()
    if min(ids) < 0 or max(ids) >= VOCAB or not MEDIA_IDS.isdisjoint(ids):
        raise ValueError("expected text tokens from the Qwen4 vocabulary")
    return ids


def _install_m1_plan(graph):
    """Bind the same immutable native HC layout to the planner and the graph owner."""
    from rpu_backend.runtime.execution_planner import GRAPH_RETAINED_CACHE, plan_fixed_component_execution

    graph.set_indexed_m1(True)
    for rows in (1, 2, 4):
        descriptor = list(graph.hc_physical_plan(rows))
        if not descriptor:
            raise RPUBackendError("Qwen4 HC is missing its physical descriptor")
        plan = plan_fixed_component_execution(
            rows, execution_len=rows, chunk_size=16, component_id="qwen4.hc",
            stage="decode", graph_mode=GRAPH_RETAINED_CACHE, physical_descriptor=descriptor,
        )
        graph.install_hc_plan(rows, descriptor, list(plan.graph_key_words()))
    graph.set_fused_hc(True)


def _install(profile, limit, resources):
    from . import tp_layer_graph as stack
    from .checkpoint_weights import Weights
    from .native_session import NativeDecoder
    from .ngram_embedding import PleTable
    from .speculative_decode import Generator
    from .text_model import Text

    table = resources.enter_context(PleTable(profile.root, ple_file=profile.ple_file))
    weights = Weights(
        profile.root, "rpu", grouped=True, join_projections=True, decode_graph=True,
        expert_cache=profile.expert_cache, head_precision="w4", rpu_selection=True,
        wide_prefill=True, sparse_kv=True, stack_w4=True, packed_stack=True, fast_stack=True,
        branch_w4=True, compact_gates=True, fused_draft=profile.mtp,
    )
    resources.callback(weights.close)
    weights.merge_rows = profile.merge_rows
    if profile.optimize_m1:
        _install_m1_plan(weights.graph)
    if profile.verify_k256:
        weights.graph.set_verify_k256(True)
    if profile.mtp:
        weights.install_draft_vocab(profile.draft_vocab)
    # The native cursor always binds an index, even for early dense QSA.
    # Allocate enough logical capacity for its first page-backed segment.
    model = Text(weights, table, max(limit, 8192), packed_draft_prefill=profile.mtp)
    stack.install(model)
    stack.install_chunk(model)
    stack.install_index(model)
    stack.install_selection(model)
    weights.release_sources()
    generator = Generator(model)
    generator.decode_session = NativeDecoder(generator, profile.mtp, optimize_m1=profile.optimize_m1)
    # Release the native owner before its graph and the read-only PLE mapping.
    resources.callback(setattr, generator, "decode_session", None)
    if profile.optimize_m1:
        # The resident embedding now owns its storage. Drop the shard mapping
        # reopened during session construction before serving the first prompt.
        weights.release_sources()
    return generator


class Qwen4Generation(torch.nn.Module):
    """Own one installed model. Every call starts a fresh, single-stream prompt."""

    def __init__(self, config, profile):
        super().__init__()
        self.config = config
        self._profile = profile
        self._gate = threading.RLock()
        self._resources = ExitStack()
        self._engine = None
        self._closed = False
        self._context_limit = MAX_CONTEXT
        self.last_metrics = {}

    def to(self, device):
        if self._closed:
            raise RPUBackendError("closed Qwen4 model")
        if device == "cpu" and self._engine is None:
            return self
        if torch.device(device) not in (torch.device("rpu"), torch.device("rpu:0")):
            raise ValueError("reload the checkpoint to change device")
        return Qwen4MoeAdapter(self).to_rpu()

    def close(self):
        with self._gate:
            if self._closed:
                return
            self._closed = True
            self._engine = None
            try:
                self._resources.close()
            finally:
                _release_live_instance(self)

    def graph_stats(self):
        with self._gate:
            if self._engine is None:
                raise RPUBackendError("Qwen4 is not installed")
            return self._engine.model.w.graph_stats()

    @torch.inference_mode()
    def forward(self, input_ids, *, logits_to_keep=1, use_cache=False):
        """Evaluate a fresh text prefix. Return independent last-position CPU logits."""
        from transformers.modeling_outputs import MoeCausalLMOutputWithPast

        if type(logits_to_keep) is not int or logits_to_keep != 1 or use_cache is not False:
            raise ValueError("Qwen4 forward returns the final row only, without past_key_values")
        with self._gate:
            if self._engine is None:
                raise RPUBackendError("install Qwen4 on the RPU before forward")
            ids = _check_inputs(input_ids, 0, self._context_limit, prefill_only=True)
            self.last_metrics = {}
            mark_first_forward_done(self)
            try:
                prefix = self._engine.prefill(ids, mtp=False, dense_logits=True)
                logits = prefix.next_logits
                if logits.shape != (1, VOCAB) or not logits.is_floating_point():
                    raise RPUBackendError("expected a dense Qwen4 final row")
                return MoeCausalLMOutputWithPast(
                    logits=logits.to(device="cpu", copy=True).unsqueeze(0)
                )
            except BaseException:
                self.close()
                raise

    @torch.inference_mode()
    def generate(self, input_ids, *, max_new_tokens, eos_token_id=None, do_sample=False):
        """Greedy targets, optionally verified with the installed single-candidate draft."""
        if do_sample is not False:
            raise ValueError("Qwen4 supports deterministic generation only")
        with self._gate:
            engine = self._engine
            if engine is None:
                raise RPUBackendError("install Qwen4 on the RPU before generation")
            ids = _check_inputs(input_ids, max_new_tokens, self._context_limit)
            stop = _stop_ids(eos_token_id)
            mtp = self._profile.mtp
            self.last_metrics = {}
            mark_first_forward_done(self)
            try:
                started = time.perf_counter()
                prefix = engine.prefill(ids, mtp=mtp)
                prefill_s = time.perf_counter() - started
                answer, stats = engine.generate(prefix, max_new_tokens, k=int(mtp), stop=stop,
                                                experimental_batch=mtp)
                if not mtp and (stats["accepted"] or stats["proposed"]):
                    raise RPUBackendError("draft computation in a greedy Qwen4 session")
            except BaseException:
                # Native graphs may have advanced a private suffix or failed
                # mid-capture. Do not reuse their mutable inputs on retry.
                self.close()
                raise
            self.last_metrics = dict(prefill_s=prefill_s, decode_s=stats["seconds"],
                                     accepted=stats["accepted"], proposed=stats["proposed"], reused=0)
            return torch.tensor([ids + list(answer)], dtype=torch.long, device="cpu")


class Qwen4MoeAdapter:
    _EXECUTION_SUPPORTED = {"model": ("num_cores",)}
    _rpu_execution_components = {"qwen4.hc": {"decode": ()}}

    def __init__(self, model):
        self.model = model

    @classmethod
    def preflight(cls, config):
        if (getattr(config, "architectures", None) != [ARCH]
                or getattr(config, "model_type", None) != "qwen4_moe"
                or getattr(config, "rtn_metadata", {}).get("algorithm") != "RTN"):
            raise UnsupportedModelError("convert the official Qwen4 FP8 snapshot to RTN G128 first")

    @classmethod
    def preflight_execution(cls, config, execution_config):
        plan = normalize_rpu_execution(
            execution_config, entry_point="Qwen4MoeAdapter", supported=cls._EXECUTION_SUPPORTED,
            supported_components=cls._rpu_execution_components,
        )
        # HC has a single TP8 physical route and no public tile overrides.
        resolve_component_rpu_execution(
            plan, "qwen4.hc", entry_point="Qwen4MoeAdapter", profile_auto={},
            supported_components=cls._rpu_execution_components, supported=cls._EXECUTION_SUPPORTED,
        )
        if plan.get("model", {}).get("num_cores", 8) != 8:
            raise UnsupportedModelError("Qwen4 requires TP8")

    @staticmethod
    def load_pretrained(path, *, config, dtype, expert_cache=None, draft_vocab=None,
                        optimize_m1=False, merge_rows=512, ple_file=None, verify_k256=False,
                        local_files_only=True, **unsupported):
        from .checkpoint_weights import validate

        if unsupported:
            raise ValueError(f"Unsupported Qwen4 options: {sorted(unsupported)}")
        if dtype is not torch.float16 or type(optimize_m1) is not bool:
            raise ValueError("Qwen4 requires FP16 activations and a boolean optimize_m1")
        if type(merge_rows) is not int or merge_rows not in (0, 256, 384, 512):
            raise ValueError("merge_rows must be 0, 256, 384 or 512")
        if type(verify_k256) is not bool or (verify_k256 and draft_vocab is None):
            raise ValueError("verify_k256 is a boolean option for two-row MTP verification only")
        if optimize_m1 and draft_vocab is not None:
            raise ValueError("optimize_m1 cannot be combined with a draft vocabulary")
        root = Path(path).resolve(strict=True)
        validate(root)
        cache = Path(expert_cache).resolve(strict=True) if expert_cache is not None else None
        vocab = Path(draft_vocab).resolve(strict=True) if draft_vocab is not None else None
        if vocab is not None and hashlib.sha256(vocab.read_bytes()).hexdigest() != DRAFT_SHA:
            raise ValueError("unexpected tuned Qwen4 draft vocabulary")
        ple = Path(ple_file).resolve(strict=True) if ple_file is not None else None
        if ple is not None and not ple.is_file():
            raise ValueError("ple_file must be a regular copy of ple_ngram_fp8.bin")
        return Qwen4Generation(config, Profile(root, cache, vocab, optimize_m1, merge_rows, ple, verify_k256))

    @torch.inference_mode()
    def to_rpu(self):
        from rpu_backend import _cpp_ext
        from rpu_backend._native_loader import require_native_backend

        model = self.model
        with model._gate:
            if model._closed:
                raise RPUBackendError("discard the closed Qwen4 instance and reload")
            if model._engine is not None:
                return model
            limit = getattr(model, "_rpu_requested_max_seq_len", MAX_CONTEXT)
            if type(limit) is not int or not 1 <= limit <= MAX_CONTEXT:
                raise ValueError("Qwen4 max_seq_len must be in [1, 262144]")
            self.preflight_execution(model.config, getattr(model, "_rpu_execution", None))
            validate_preinstall(model)
            require_native_backend()
            _claim_live_instance(model)
            try:
                if not hasattr(_cpp_ext, "qwen4_check_programs"):
                    raise RPUBackendError("Qwen4 needs the matching R14 native backend. See examples/internal/qwen4.")
                _cpp_ext.qwen4_check_programs()
                model._rpu_swizzle_started = True
                engine = _install(model._profile, limit, model._resources)
                validate_postinstall(model)
                install_hw_attr_validator(model)
                model._rpu_swizzled = True
                model._context_limit = limit
                model._engine = engine
            except BaseException:
                model._closed = True
                try:
                    model._resources.close()
                finally:
                    _release_live_instance(model)
                raise
        return model


register_adapter(ARCH, Qwen4MoeAdapter)
