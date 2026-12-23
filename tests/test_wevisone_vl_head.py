from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters import qwen3_vl
from rpu_backend.api.errors import UnsupportedModelError
from test_qwen3_vl_runtime_quant_loading import config


@pytest.mark.parametrize("size", [2, 4])
def test_wevisone_preflight_binds_the_untied_fp16_profile(size):
    cfg = config(size=size, source=True)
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


def test_wevisone_head_quantization_handles_tail_and_padding():
    from rpu_backend.quant._common import quantize_linear_per_channel

    weight = torch.randn(4099, 16, dtype=torch.float16)
    weight[-2:] = 0
    packed, scales = qwen3_vl._quantize_wevisone_head(weight)
    torch.testing.assert_close((packed, scales), quantize_linear_per_channel(weight))
    assert packed[-2:].count_nonzero() == 0
    assert (scales > 0).all()


@pytest.mark.parametrize("text_w8,head_w8", [(True, True), (False, False)])
def test_wevisone_w4_rejects_incompatible_precision_before_migration(text_w8, head_w8):
    with pytest.raises(ValueError, match="W4 text requires"):
        qwen3_vl.Qwen3VLAdapter.to_rpu(
            SimpleNamespace(), wevisone_text_w4=True,
            wevisone_text_w8=text_w8, wevisone_head_w8=head_w8)
