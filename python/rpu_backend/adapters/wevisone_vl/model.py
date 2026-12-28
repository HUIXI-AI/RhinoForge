"""Single-image WeVisOne backbone and optional static pixel decoder."""
import hashlib
from pathlib import Path

import torch
from transformers import AutoConfig, AutoProcessor

from rpu_backend.api import RPUCache, RPUModelForConditionalGeneration
from .pipeline import predict
from .pixel_ref import PixelRefs
from .profiles import CHECKPOINTS


class WeVisOneVL:
    def __init__(self, checkpoint, *, refs=None, optimized=None):
        checkpoint = Path(checkpoint)
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        width = config.text_config.hidden_size
        profile = CHECKPOINTS.get(width)
        if (profile is None or config.text_config.vocab_size != 152680
                or hashlib.sha256((checkpoint / "mask_decoder.pt").read_bytes()).hexdigest() != profile[2]):
            raise ValueError("Expected an official WeVisOne-VL checkpoint and matching mask decoder")
        self._optimized = width == 2048 if optimized is None else optimized
        self.pixel_refs = PixelRefs(refs, hidden_size=width) if refs is not None else None
        self.processor = AutoProcessor.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False,
            min_pixels=16 * 32 * 32, max_pixels=2025 * 32 * 32)
        if self.processor.tokenizer.convert_tokens_to_ids("<OBJ>") != 152678:
            raise ValueError("Unexpected WeVisOne OBJ token")
        from rpu_backend.graph import GraphRuntimePolicy
        if not GraphRuntimePolicy.from_environment(graph_arena_count=10).prepare_arenas():
            raise RuntimeError("Could not reserve graph arenas for WeVisOne")
        with torch.inference_mode(False):
            self.model = RPUModelForConditionalGeneration.from_pretrained(
                str(checkpoint), dtype=torch.float16, device="rpu", max_seq_len=768,
                rpu_execution={"vision": {"rpu_mergers": True}} if self._optimized else None,
                local_files_only=True, trust_remote_code=False)
        try:
            self.cache = RPUCache.from_model(self.model.model.language_model, max_seq_len=768)
        except BaseException:
            self.close()
            raise

    def predict(self, image, prompt, *, pixels=False, max_tokens=96):
        if pixels and self.pixel_refs is None:
            raise ValueError("Pixel requests require the matching REF package")
        return predict(self.model, self.processor, image, prompt, self.cache,
                       pixel_refs=self.pixel_refs if pixels else None, max_tokens=max_tokens,
                       mapped_pick=self._optimized)

    def close(self):
        try:
            if self.pixel_refs is not None:
                self.pixel_refs.close()
        finally:
            self.model._qwen3_vl_retirement_owner.close()
