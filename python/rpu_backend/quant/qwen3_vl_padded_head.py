"""Padded Qwen3-VL projection profile and weight preparation."""
import torch
from torch import nn

_WEVISONE_VOCAB = 152680
_WEVISONE_HEAD_WIDTH = 152704


def _quantize_wevisone_text(text_model, projections):
    from rpu_backend.quant._common import quantize_linear_per_channel

    for layer in text_model.layers:
        for name in projections:
            projection = layer.get_submodule(name)
            weight, scale = quantize_linear_per_channel(projection.weight)
            projection.weight = nn.Parameter(weight, requires_grad=False)
            projection.register_buffer("weight_scale", scale)


def _quantize_wevisone_head(weight):
    from rpu_backend.quant._common import quantize_linear_per_channel

    # Bound FP32 staging for the 152,704-row projection.
    packed = torch.empty_like(weight, dtype=torch.int8)
    scales = weight.new_empty(weight.size(0))
    for start in range(0, weight.size(0), 4096):
        rows = slice(start, start + 4096)
        packed[rows], scales[rows] = quantize_linear_per_channel(weight[rows])
    return packed, scales


def _pad_wevisone_lm_head(weight):
    # Keep the logical vocabulary in the HF config and the embedding table.
    return torch.nn.functional.pad(weight, (0, 0, 0, _WEVISONE_HEAD_WIDTH - _WEVISONE_VOCAB))


def validate_backbone(config, profile, has_quant_metadata):
    from rpu_backend.api.errors import UnsupportedModelError

    text_cfg = config.text_config
    rope = (getattr(text_cfg, "rope_parameters", None)
            or getattr(text_cfg, "rope_scaling", None) or {})
    if (profile not in ((2048, 6144, 28, 8), (2560, 9728, 36, 8))
            or getattr(config, "architectures", None) != ["Qwen3VLForConditionalGeneration"]
            or getattr(config, "tie_word_embeddings", None) is not False
            or getattr(text_cfg, "tie_word_embeddings", None) is not False
            or has_quant_metadata
            or (text_cfg.model_type, text_cfg.hidden_act, text_cfg.rms_norm_eps,
                text_cfg.attention_bias, text_cfg.use_cache) != (
                    "qwen3_vl_text", "silu", 1e-6, False, True)
            or (rope.get("rope_type"), rope.get("rope_theta"),
                rope.get("mrope_interleaved"), tuple(rope.get("mrope_section", ())))
                != ("default", 5_000_000, True, (24, 20, 20))):
        raise UnsupportedModelError(
            "WeVisOne-VL requires the dense untied FP16 Qwen3-VL 2B or 4B profile."
        )
