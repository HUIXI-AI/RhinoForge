"""Public Qwen3.5 multimodal construction."""
from __future__ import annotations


from examples.common.inputs import _controlled_images as _images, _controlled_checkpoint as _checkpoint


def _encode_drive_vqa(checkpoint, images, prompt):
    import torch
    from transformers import AutoImageProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    # Only bypass the processor when the released RGB profile needs no resize.
    from PIL import Image
    if (hasattr(torch.ops.rpu, "qwen_drive_patchify") and len(images) == 1
            and isinstance(images[0], Image.Image) and images[0].mode == "RGB"
            and images[0].size == (224, 224)
            and (processor.patch_size, processor.temporal_patch_size, processor.merge_size) == (16, 2, 2)
            and processor.do_normalize and processor.do_rescale and processor.rescale_factor == 1 / 255
            and processor.image_mean == processor.image_std == [0.5] * 3):
        from torchvision.transforms.functional import pil_to_tensor

        pixels = pil_to_tensor(images[0]).flatten().to("rpu", dtype=torch.float16)
        encoded = {"pixel_values": torch.ops.rpu.qwen_drive_patchify(pixels, [14, 14]),
                   "image_grid_thw": torch.tensor([[1, 14, 14]])}
    else:
        encoded = processor(images=images, size={"shortest_edge": 4096, "longest_edge": 921600},
                            return_tensors="pt")
    image_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
    vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False)

    newline = tokens("\n")
    ids = [im_start] + tokens("user") + newline
    for t, h, w in encoded["image_grid_thw"].tolist():
        ids += [vision_start] + [image_id] * (t * h * w // processor.merge_size**2) + [vision_end]
    ids += tokens(prompt) + [im_end] + newline + [im_start] + tokens("assistant") + newline
    encoded["input_ids"] = torch.tensor([ids], dtype=torch.long)
    encoded["mm_token_type_ids"] = encoded["input_ids"].eq(image_id).long()
    return encoded, tokenizer


def _qwen35_vision(runner):
    from examples.common.config import planner_profiles, validate_generation_options

    validate_generation_options(runner.source_config)
    import torch
    from examples.common.generation import _extend_multimodal_input, _generate
    from transformers import AutoProcessor
    from rpu_backend.api import RPUModelForConditionalGeneration

    config, inputs = runner.source_config, runner.source_config["input"]
    timing_mode = config.get("run", {}).get("timing_mode", "per_call")
    checkpoint = str(_checkpoint(config))
    if "profile_id" in config["example"]:
        from examples.common.config import validate_checkpoint_profile

        validate_checkpoint_profile(config, checkpoint)
    images = _images(inputs)
    prompt = inputs.get("prompt", "Describe the image.")
    is_drive = config["example"].get("registry_alias") == "qwen-drive-1.0-4b"
    if is_drive:
        encoded, tokenizer = _encode_drive_vqa(checkpoint, images, prompt)
    else:
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        messages = [{"role": "user", "content": [
            *({"type": "image"} for _ in images), {"type": "text", "text": prompt}
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = processor(text=[text], images=images, return_tensors="pt")
        tokenizer = processor.tokenizer
    if "mm_token_type_ids" not in encoded:
        raise ValueError("Qwen3.5 processor must return mm_token_type_ids for image inference")
    encoded = _extend_multimodal_input(encoded, inputs, tokenizer)
    decode_steps = inputs.get("decode_steps", 4)
    required_len = int(encoded["input_ids"].shape[1]) + decode_steps
    if is_drive:
        profile = planner_profiles()[config["example"]["profile_id"]]
        limit = profile["input_envelope"]["limits"]["max_sequence_tokens"]
        if required_len > limit:
            raise ValueError(
                f"Qwen-Drive image, question and decode require {required_len} tokens; "
                f"this example permits {limit}. Reduce the image size, prompt or decode steps."
            )
    max_seq_len = (required_len if timing_mode == "legacy_dense_vl"
                   else max(64, ((required_len + 63) // 64) * 64))
    is_moe = config["example"]["architecture"] == (
        "Qwen3_5MoeForConditionalGeneration"
    )
    if is_moe:
        from rpu_backend.adapters.qwen3_5_moe import Qwen3_5MoeAdapter
        from rpu_backend.api.qwen3_5_moe_cache import Qwen3_5MoeCache

        raw = RPUModelForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float16,
            local_files_only=True, rpu_execution=config.get("rpu_execution"),
        )
        runner.owner = raw
        model = Qwen3_5MoeAdapter(
            raw, rpu_execution=config.get("rpu_execution")
        ).to_rpu(max_seq_len=max_seq_len)
        cache = Qwen3_5MoeCache.from_model(model, max_seq_len=max_seq_len)
        request = {
            key: encoded[key]
            for key in (
                "input_ids", "pixel_values", "image_grid_thw",
                "attention_mask", "mm_token_type_ids",
            )
            if key in encoded
        }
    else:
        from rpu_backend.api.qwen3_5_cache import Qwen3_5Cache

        if timing_mode == "legacy_dense_vl":
            from rpu_backend.adapters.qwen3_5 import Qwen3_5Adapter

            raw = RPUModelForConditionalGeneration.from_pretrained(
                checkpoint, dtype=torch.float16,
                local_files_only=True, rpu_execution=config.get("rpu_execution"),
            )
            runner.owner = raw
            model = Qwen3_5Adapter(
                raw.half(), rpu_execution=config.get("rpu_execution")
            ).to_rpu(max_seq_len=max_seq_len)
        else:
            model = RPUModelForConditionalGeneration.from_pretrained(
                checkpoint, dtype=torch.float16, device="rpu",
                local_files_only=True, rpu_execution=config.get("rpu_execution"),
            )
        runner.owner = model
        cache = Qwen3_5Cache.from_model(model, max_seq_len=max_seq_len)
        request = {
            key: (
                encoded[key].to("rpu")
                if key == "pixel_values" else encoded[key]
            )
            for key in (
                "input_ids", "pixel_values", "image_grid_thw",
                "mm_token_type_ids",
            )
        }
    runner.owner = model

    input_ids = request.pop("input_ids")
    def infer(decode_steps=decode_steps):
        result = _generate(model, cache, input_ids, decode_steps, request,
                           tokenizer, stop_on_eos=inputs.get("stop_on_eos", is_drive),
                           input_device="cpu", timing_mode=timing_mode)
        if is_drive:
            result["text"] = result["text"].rsplit("</think>", 1)[-1].strip()
        return result

    return infer


prepare = _qwen35_vision
