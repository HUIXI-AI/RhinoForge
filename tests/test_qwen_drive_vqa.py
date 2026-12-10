import json
from copy import deepcopy

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, Qwen3_5Config

from rpu_backend.adapters.qwen3_5.drive import load_drive_vlm, load_drive_vlm_config
from rpu_backend.api import RPUModelForConditionalGeneration
from rpu_backend.api.errors import UnsupportedModelError


def test_drive_config_uses_nested_qwen35_and_rejects_quantization(tmp_path):
    raw = {
        "model_type": "qwen_drive",
        "architectures": ["QwenDriveForPlanning"],
        "vlm_config": {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": True,
            "text_config": {
                "num_hidden_layers": 32, "hidden_size": 2560, "intermediate_size": 9216,
                "num_attention_heads": 16, "num_key_value_heads": 4, "vocab_size": 248320,
                "max_position_embeddings": 32768,
            },
            "vision_config": {
                "depth": 24, "hidden_size": 1024, "intermediate_size": 4096,
                "num_heads": 16, "patch_size": 16, "temporal_patch_size": 2,
                "spatial_merge_size": 2, "out_hidden_size": 2560,
            },
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(raw))
    config = load_drive_vlm_config(tmp_path, local_files_only=True)
    assert config.architectures == ["Qwen3_5ForConditionalGeneration"]
    assert config.text_config.max_position_embeddings == 32768

    raw["vlm_config"]["text_config"]["quantization_config"] = {"quant_method": "awq"}
    config_path.write_text(json.dumps(raw))
    with pytest.raises(UnsupportedModelError, match="unquantized Qwen-Drive-1.0-4B"):
        RPUModelForConditionalGeneration.from_pretrained(tmp_path, local_files_only=True)


def test_drive_weights_load_strictly_and_tie_the_output_head(tmp_path):
    config = Qwen3_5Config(
        image_token_id=4,
        tie_word_embeddings=True,
        text_config={
            "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16,
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 1, "hidden_size": 32, "intermediate_size": 64,
            "num_heads": 2, "out_hidden_size": 32, "num_position_embeddings": 4,
        },
    )
    reference = AutoModelForImageTextToText.from_config(config).half().eval()
    reference.generation_config.save_pretrained(tmp_path)
    weights = {f"vlm.{k}": v for k, v in reference.state_dict().items() if k != "lm_head.weight"}
    checkpoint = tmp_path / "model.safetensors"
    save_file(weights, checkpoint)
    actual = load_drive_vlm(tmp_path, deepcopy(config), torch.float16, local_files_only=True)
    assert actual.get_input_embeddings().weight is actual.get_output_embeddings().weight
    cpu_config = deepcopy(config)
    cpu_config.text_config.dtype = torch.float32
    cpu = load_drive_vlm(tmp_path, cpu_config, torch.float32, local_files_only=True)
    assert all(parameter.dtype == torch.float32 for parameter in cpu.parameters())
    with torch.inference_mode():
        inputs = {
            "input_ids": torch.tensor([[1, 4, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "pixel_values": torch.ones((4, 1536), dtype=torch.float16),
            "use_cache": True,
        }
        observed, expected = actual(**inputs), reference(**inputs)
        torch.testing.assert_close(observed.logits, expected.logits, rtol=0, atol=0)
        next_id = torch.tensor([[3]])
        torch.testing.assert_close(
            actual(input_ids=next_id, past_key_values=observed.past_key_values).logits,
            reference(input_ids=next_id, past_key_values=expected.past_key_values).logits,
            rtol=0, atol=0,
        )

    weights.pop("vlm.model.visual.patch_embed.proj.weight")
    save_file(weights, checkpoint)
    with pytest.raises(UnsupportedModelError, match="model.visual.patch_embed.proj.weight"):
        load_drive_vlm(tmp_path, deepcopy(config), torch.float16, local_files_only=True)
