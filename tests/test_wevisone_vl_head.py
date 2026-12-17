from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters import qwen3_vl
from rpu_backend.api.errors import UnsupportedModelError
from test_qwen3_vl_runtime_quant_loading import config


def test_wevisone_preflight_binds_the_untied_fp16_profile():
    cfg = config(source=True)
    cfg.text_config.vocab_size = 152680
    cfg.tie_word_embeddings = cfg.text_config.tie_word_embeddings = False
    qwen3_vl.Qwen3VLAdapter.preflight(cfg)
    qwen3_vl.Qwen3VLAdapter.preflight_execution(cfg, None)

    cfg.tie_word_embeddings = True
    with pytest.raises(UnsupportedModelError, match="dense untied"):
        qwen3_vl.Qwen3VLAdapter.preflight(cfg)


def test_wevisone_padding_never_adds_selectable_tokens(monkeypatch):
    original = torch.arange(152680, dtype=torch.float32).reshape(-1, 1)
    padded = qwen3_vl._pad_wevisone_lm_head(original)
    assert padded.shape == (152704, 1)
    torch.testing.assert_close(padded[:152680], original)
    assert padded[152680:].count_nonzero() == 0

    model = SimpleNamespace(config=SimpleNamespace(
        text_config=SimpleNamespace(vocab_size=152680, hidden_size=1)))
    logits = padded.T.unsqueeze(0)
    logits[..., 152680:] = float("inf")
    monkeypatch.setattr(qwen3_vl, "_apply_prefill_lm_head", lambda *_: logits)
    for raw in (logits, torch.ones(1, 1, 1)):
        logical = qwen3_vl._qwen3_vl_logits(model, raw, slice(None))
        assert logical.shape == (1, 1, 152680)
        assert logical.argmax(dim=-1).item() == 152679


def test_wevisone_fused_vision_requires_the_bounded_execution_profile():
    cfg = config(source=True)
    fusion = {"vision": {"rpu_mergers": True}}
    with pytest.raises(UnsupportedModelError, match="requires WeVisOne"):
        qwen3_vl.Qwen3VLAdapter.preflight_execution(cfg, fusion)
    cfg.text_config.vocab_size = 152680
    cfg.tie_word_embeddings = cfg.text_config.tie_word_embeddings = False
    qwen3_vl.Qwen3VLAdapter.preflight_execution(cfg, fusion)
    for change in ({"chunk_size": 560}, {"linear_acc32": True}):
        with pytest.raises(UnsupportedModelError, match="auto chunking and ACC16"):
            qwen3_vl.Qwen3VLAdapter.preflight_execution(
                cfg, {"vision": {"rpu_mergers": True, **change}})
