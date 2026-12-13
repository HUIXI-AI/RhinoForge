"""Read the Qwen3.5 backbone of an official Qwen-Drive checkpoint."""
from transformers import AutoConfig, AutoModelForImageTextToText, PretrainedConfig

from rpu_backend.api.errors import UnsupportedModelError

from .loader import _CONFIG_KWARGS


def load_drive_vlm_config(path, **kwargs):
    raw, _ = PretrainedConfig.get_config_dict(path, **kwargs)
    vlm = raw.get("vlm_config")
    if not isinstance(vlm, dict):
        raise UnsupportedModelError("Qwen-Drive checkpoint requires vlm_config")
    text = vlm.get("text_config")
    vision = vlm.get("vision_config")
    if (
        raw.get("model_type") != "qwen_drive"
        or raw.get("architectures") != ["QwenDriveForPlanning"]
        or vlm.get("model_type") != "qwen3_5"
        or vlm.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
        or not isinstance(text, dict)
        or not isinstance(vision, dict)
        or tuple(text.get(k) for k in ("num_hidden_layers", "hidden_size", "intermediate_size",
                                       "num_attention_heads", "num_key_value_heads", "vocab_size"))
           != (32, 2560, 9216, 16, 4, 248320)
        or tuple(vision.get(k) for k in ("depth", "hidden_size", "intermediate_size",
                                         "num_heads", "patch_size", "temporal_patch_size",
                                         "spatial_merge_size", "out_hidden_size"))
           != (24, 1024, 4096, 16, 16, 2, 2, 2560)
        or vlm.get("tie_word_embeddings") is not True
        or any(section.get(key) is not None for section in (raw, vlm, text, vision)
               for key in ("quant_config", "quantization_config"))
    ):
        raise UnsupportedModelError("Expected the unquantized Qwen-Drive-1.0-4B vision-language checkpoint")

    config = AutoConfig.for_model(**vlm)
    config._commit_hash = raw.get("_commit_hash")
    config._rpu_qwen_drive_vlm = True
    return config


def load_drive_vlm(path, config, dtype, **kwargs):
    unsupported = set(kwargs) - _CONFIG_KWARGS
    if unsupported:
        raise ValueError(f"Qwen-Drive loading accepts only checkpoint options, got {sorted(unsupported)}")
    model, info = AutoModelForImageTextToText.from_pretrained(
        path, config=config, dtype=dtype, use_safetensors=True,
        key_mapping={r"^vlm\.": ""}, output_loading_info=True, **kwargs,
    )
    if any(info.values()) or model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise UnsupportedModelError(f"Qwen-Drive checkpoint does not match the tied Qwen3.5 backbone: {info}")
    return model.to(dtype=dtype).eval()


def quantize_drive_text_w8a16(model):
    """Prepare VLM projections from the original CPU checkpoint before upload."""
    import torch
    from rpu_backend.quant._common import quantize_linear_per_channel
    from rpu_backend.quant.convert_qwen3_5 import DEFAULT_GROUP_SIZE, _quant_config

    from .quant_scope import W8A16, resolve_quant_specs
    from .text import _iter_text_projections, layer_types_to_is_full

    if not getattr(model.config, "_rpu_qwen_drive_vlm", False):
        raise UnsupportedModelError("W8A16 Direct Planner requires the original Qwen-Drive VLM")
    is_full = layer_types_to_is_full(model.config)
    quant = _quant_config(is_full, None, DEFAULT_GROUP_SIZE, "w8_main_w8_gdn")
    specs = resolve_quant_specs(is_full, quant)
    for linear, name in _iter_text_projections(model.model.language_model, is_full):
        if specs[name].method != W8A16:
            continue
        weight, scale = quantize_linear_per_channel(linear.weight.detach())
        linear.weight = torch.nn.Parameter(weight, requires_grad=False)
        linear.register_buffer("weight_scale", scale)
    model.config.quant_config = quant
    model._qwen3_5_quant_config = quant
