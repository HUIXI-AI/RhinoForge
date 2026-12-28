"""Single-image generation and static REF matting with the Tencent processor."""
import time

import numpy as np
from PIL import Image
import torch
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.engine import SYSTEM_PROMPT, parse_seg_boxes
from wevisone_vl.feature_bridge import extract_t_seg, per_sample_premerge_feature_maps

from rpu_backend.quant.qwen3_vl_padded_head import _WEVISONE_VOCAB as VOCAB_SIZE


def encode(processor, image, prompt, response=None):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]},
    ]
    if response is not None:
        messages.append({"role": "assistant", "content": response})
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=response is None)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    if (inputs.input_ids.size(1) > 512 or inputs.image_grid_thw.shape != (1, 3)
            or inputs.image_grid_thw[0, 0] != 1 or inputs.pixel_values.size(0) > 784):
        raise ValueError("Expected a single image, at most 784 patches and 512 tokens")
    return inputs


def generate(model, inputs, processor, cache, max_tokens, *, mapped_pick=False):
    start = time.perf_counter()
    history = inputs.input_ids
    generated = []
    seen = set(history[0].tolist()) if mapped_pick else set()
    mapped_steps = 0
    penalty = RepetitionPenaltyLogitsProcessor(1.05)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    out = model(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
    prefill_seconds = time.perf_counter() - start
    decode_start = time.perf_counter()
    for step in range(max_tokens):
        assert out.logits.shape == (1, 1, VOCAB_SIZE)
        token = None
        if mapped_pick:
            from rpu_backend.api import greedy_token_ids

            candidate = greedy_token_ids(out.logits)
            # A penalty above one cannot promote a previously seen token.
            if candidate.item() not in seen:
                token = candidate
                mapped_steps += 1
        if token is None:
            scores = out.logits[:, -1].cpu().float()
            assert torch.isfinite(scores).all()
            token = penalty(history, scores).argmax(dim=-1, keepdim=True)
        token_id = token.item()
        generated.append(token_id)
        if token_id in eos or step + 1 == max_tokens:
            break
        history = torch.cat((history, token), dim=1)
        if mapped_pick:
            seen.add(token_id)
        out = model(input_ids=token, past_key_values=out.past_key_values,
                    use_cache=True, logits_to_keep=1)
    if cache is not None:
        assert cache.position == inputs.input_ids.size(1) + len(generated) - 1
    response = processor.decode(generated, skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    return {
        "response": response.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip(),
        "prefill_tokens": inputs.input_ids.size(1),
        "generated_tokens": len(generated),
        "eos": generated[-1] in eos,
        "prefill_s": prefill_seconds,
        "decode_s": time.perf_counter() - decode_start,
        "logit_columns": out.logits.size(-1),
        "mapped_pick_steps": mapped_steps,
    }


def pixel_features(cfg, image, inputs, response, seg_token_id, hidden, raw_vision):
    box = parse_seg_boxes(response)
    if len(box) != 1:
        raise ValueError("The R1 trial covers one target")
    query = extract_t_seg(hidden, inputs.input_ids, seg_token_id)[0]
    if query.shape != (1, hidden.size(-1)):
        raise ValueError("Expected one OBJ embedding for the generated box")
    grid = inputs.image_grid_thw
    maps = per_sample_premerge_feature_maps(raw_vision, cfg.vision_feature_layers, grid, 2)[0]
    canvas = image.resize((cfg.cnn_image_size, cfg.cnn_image_size), Image.Resampling.BICUBIC)
    rgb = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).contiguous().float().div_(255)
    return rgb, maps, query, box


def ref_inputs(cfg, rgb, maps, query, box):
    features = {f"vit_{i}": level.float().contiguous().numpy()
                for i, level in zip(cfg.vision_feature_layers, maps, strict=True)}
    return dict(rgb=rgb.unsqueeze(0).numpy(), obj=query.float().numpy(),
                box=np.asarray(box, dtype=np.float32), **features)


@torch.inference_mode()
def predict(model, processor, image, prompt, cache, *, pixel_refs=None, max_tokens=96, mapped_pick=False):
    """Return generated text and optional single-object alpha at the input image size."""
    if not 1 <= max_tokens <= 256:
        raise ValueError("max_tokens must be between 1 and 256")
    cache.reset_to_position(0)
    result = generate(model, encode(processor, image, prompt), processor, cache, max_tokens,
                      mapped_pick=mapped_pick)
    if pixel_refs is None:
        return result
    if not parse_seg_boxes(result["response"]):
        return dict(result, alpha=None)
    inputs = encode(processor, image, prompt, result["response"])
    cache.reset_to_position(0)
    hidden, features = model(**inputs, past_key_values=cache, use_cache=True,
                             rpu_wevisone_features=True)
    cfg = Qwen3VLSegConfig()
    raw = dict(zip(cfg.vision_feature_layers, features, strict=True))
    parts = pixel_features(cfg, image, inputs, result["response"], 152678, hidden, raw)
    alpha = pixel_refs.decode(ref_inputs(cfg, *parts), (image.height, image.width))
    return dict(result, alpha=alpha)
