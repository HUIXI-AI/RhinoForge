"""Single-image WeVisOne-VL-2B R1 verification using Tencent's pinned source."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.decoder import build_mask_decoder_from_qwen
from wevisone_vl.engine import SYSTEM_PROMPT, parse_seg_boxes
from wevisone_vl.feature_bridge import (
    LastHiddenCapture,
    VisualFeatureCapture,
    extract_t_seg,
    per_sample_premerge_feature_maps,
    premerge_grid_hw,
)
from wevisone_vl.prompts import build_prompt


CAPACITY = 768
VOCAB_SIZE = 152680
HEAD_WIDTH = 152704
FORCED_RESPONSE = "<box><8><65><770><1000><OBJ></box>"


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
    assert inputs.input_ids.size(1) <= 512
    assert inputs.image_grid_thw.shape == (1, 3)
    assert inputs.image_grid_thw[0, 0] == 1
    assert inputs.pixel_values.size(0) <= 784
    return inputs


def generate(model, inputs, processor, cache, max_tokens, *, mapped_pick=False):
    start = time.perf_counter()
    history = inputs.input_ids
    generated = []
    seen = set(history[0].tolist()) if mapped_pick else set()
    mapped_steps = 0
    penalty = RepetitionPenaltyLogitsProcessor(1.05)
    eos = set(model.generation_config.eos_token_id)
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


def graph_state(graph):
    return {
        "entries": graph.size(),
        "replays": sum(entry.replay_count for entry in graph.snapshot()),
        "invariant": graph.cache_invariant_ok(),
    }


def collect_features(model, inputs, cfg, cache, repeats):
    if cache is None:
        with VisualFeatureCapture(model, cfg.vision_feature_layers) as visual:
            with LastHiddenCapture(model) as hidden:
                model(**inputs, use_cache=False, logits_to_keep=1)
        return hidden.hidden, visual.premerge_features, {}

    text_graph = model.model.language_model._rpu_text_graph_cache
    vision_graph = model.model.visual._rpu_vision_graph_cache
    first = None
    pass_times = []
    before = graph_state(text_graph)
    for _ in range(repeats):
        cache.reset_to_position(0)
        start = time.perf_counter()
        hidden, raw_vision = model(
            **inputs, past_key_values=cache, use_cache=True, rpu_wevisone_features=True)
        pass_times.append(time.perf_counter() - start)
        assert cache.position == inputs.input_ids.size(1)
        assert hidden.shape == (*inputs.input_ids.shape, 2048)
        assert hidden.device.type == "cpu" and torch.isfinite(hidden).all()
        for feature in raw_vision:
            assert feature.shape == (inputs.pixel_values.size(0), 1024)
            assert feature.device.type == "cpu" and torch.isfinite(feature).all()
        if first is None:
            first = (hidden, raw_vision)
            after_build = graph_state(text_graph)
        else:
            for index, (previous, current) in enumerate(
                    zip((first[0], *first[1]), (hidden, *raw_vision), strict=True)):
                assert previous.data_ptr() != current.data_ptr()
                assert torch.equal(previous, current), f"Feature {index} differs on replay"
    after = graph_state(text_graph)
    assert after["invariant"] and graph_state(vision_graph)["invariant"]
    if after_build["entries"] == before["entries"]:
        assert after_build["replays"] > before["replays"]
    else:
        assert after_build["entries"] == before["entries"] + 1
    assert after["entries"] == after_build["entries"]
    assert after["replays"] >= after_build["replays"] + repeats - 1
    return hidden, dict(zip(cfg.vision_feature_layers, raw_vision, strict=True)), {
        "text_before": before, "text_after_build": after_build,
        "text_after_repeat": after, "vision": graph_state(vision_graph),
        "first_pass_s": pass_times[0], "replay_pass_s": pass_times[1:],
    }


def decode_matte(mask_decoder, cfg, image, inputs, response, seg_token_id, hidden, raw_vision,
                 *, export_inputs=None):
    start = time.perf_counter()
    box = parse_seg_boxes(response)
    if len(box) != 1:
        raise ValueError("The R1 trial covers one target")
    query = extract_t_seg(hidden, inputs.input_ids, seg_token_id)[0]
    assert query.shape == (1, 2048)
    grid = inputs.image_grid_thw
    maps = per_sample_premerge_feature_maps(raw_vision, cfg.vision_feature_layers, grid, 2)[0]
    canvas = image.resize((cfg.cnn_image_size, cfg.cnn_image_size), Image.Resampling.BICUBIC)
    rgb = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).contiguous().float().div_(255)
    if export_inputs is not None:
        features = {f"vit_{i}": level.float().contiguous().numpy()
                    for i, level in zip(cfg.vision_feature_layers, maps, strict=True)}
        np.savez(export_inputs, rgb=rgb.unsqueeze(0).numpy(), obj=query.float().numpy(),
                 box=np.asarray(box, dtype=np.float32), **features)
        return None, {"box": box, "pixel_inputs": export_inputs.name}
    assert mask_decoder.training is False
    output = mask_decoder(
        image=rgb.unsqueeze(0),
        visual_features_2d=maps, t_seg=query,
        boxes01=torch.tensor(box, dtype=torch.float32), grid_hw=premerge_grid_hw(grid)[0])
    logits = output["mask_logits"]
    mask = torch.nn.functional.interpolate(
        logits.float().reshape(1, 1, *logits.shape[-2:]).sigmoid(),
        size=(image.height, image.width), mode="bilinear", align_corners=False)[0, 0]
    assert logits.device.type == "cpu" and logits.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(mask).all()
    return mask, {
        "box": box, "alpha_hw": list(mask.shape),
        "alpha_min": mask.min().item(), "alpha_max": mask.max().item(),
        "cpu_s": time.perf_counter() - start,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "rpu"], required=True)
    parser.add_argument("--export-pixel-inputs", action="store_true",
                        help="Save inputs for the standalone pixel REF instead of CPU decoding")
    parser.add_argument("--matting-size", type=int, nargs=2, metavar=("W", "H"), default=(448, 320))
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    text = parser.add_mutually_exclusive_group()
    text.add_argument("--text-w4", action="store_true", help="Use grouped INT4 text with INT8 head")
    text.add_argument("--text-w8", action="store_true",
                        help="Quantize the 28 text layers on load, retaining FP16 vision")
    parser.add_argument("--head-w8", action="store_true",
                        help="Also quantize the padded output projection with --text-w8")
    args = parser.parse_args()
    args.head_w8 = args.head_w8 or args.text_w4
    if args.head_w8 and not (args.text_w8 or args.text_w4):
        parser.error("--head-w8 requires --text-w8 or --text-w4")
    if (args.text_w8 or args.text_w4) and args.device != "rpu":
        parser.error("Quantized text requires RPU")
    if args.optimized and (args.device != "rpu" or args.synthetic):
        parser.error("--optimized requires the original weights on RPU")
    args.output.mkdir(exist_ok=False)
    dtype = torch.float16
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        args.checkpoint, local_files_only=True, trust_remote_code=False,
        min_pixels=16 * 32 * 32, max_pixels=2025 * 32 * 32)
    seg_token_id = processor.tokenizer.convert_tokens_to_ids("<OBJ>")
    sidecar = torch.load(args.checkpoint / "mask_decoder.pt", map_location="cpu", weights_only=True)
    assert seg_token_id == sidecar["seg_token_id"] == 152678
    cfg = Qwen3VLSegConfig.from_dict(sidecar["cfg"])
    if args.device == "rpu":
        from rpu_backend.api import RPUCache, RPUModelForConditionalGeneration
        from rpu_backend.graph import GraphRuntimePolicy

        # Two image grids, detection and matting prefills, decode, and feature
        # prefills each retain device queues; reserve room for transient work.
        assert GraphRuntimePolicy.from_environment(graph_arena_count=10).prepare_arenas()
        if args.synthetic:
            from rpu_backend.adapters.qwen3_vl import Qwen3VLAdapter
            from transformers import GenerationConfig
            from transformers.initialization import no_init_weights

            with torch.inference_mode(False), torch.no_grad():
                config = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
                for component in (config, config.text_config, config.vision_config):
                    component.dtype = dtype
                with no_init_weights():
                    model = AutoModelForImageTextToText.from_config(config).eval()
                for name, weight in model.named_parameters():
                    if weight.ndim > 1:
                        pattern = torch.arange(weight.size(-1), dtype=torch.float32).sin() * 0.001
                        weight.copy_(pattern.to(dtype))
                    else:
                        weight.fill_(1.0 if name.endswith("norm.weight") else 0.0)
                model.generation_config = GenerationConfig.from_pretrained(
                    args.checkpoint, local_files_only=True)
                model._rpu_requested_max_seq_len = CAPACITY
                model = Qwen3VLAdapter(model).to_rpu(
                    wevisone_text_w8=args.text_w8, wevisone_text_w4=args.text_w4,
                    wevisone_head_w8=args.head_w8)
        elif args.text_w8 or args.text_w4:
            from rpu_backend.adapters.qwen3_vl import Qwen3VLAdapter

            with torch.inference_mode(False):
                model = AutoModelForImageTextToText.from_pretrained(
                    args.checkpoint, dtype=dtype, local_files_only=True, trust_remote_code=False)
                model._rpu_requested_max_seq_len = CAPACITY
                if args.optimized:
                    model._rpu_execution = {"vision": {"rpu_mergers": True}}
                model = Qwen3VLAdapter(model.eval()).to_rpu(
                    wevisone_text_w8=args.text_w8, wevisone_text_w4=args.text_w4,
                    wevisone_head_w8=args.head_w8)
        else:
            # Checked replay requires versioned weight owners.
            with torch.inference_mode(False):
                model = RPUModelForConditionalGeneration.from_pretrained(
                    str(args.checkpoint), dtype=dtype, device="rpu", max_seq_len=CAPACITY,
                    rpu_execution={"vision": {"rpu_mergers": True}} if args.optimized else None,
                    local_files_only=True, trust_remote_code=False)
        language = model.model.language_model
        assert model.lm_head.weight.shape == (HEAD_WIDTH, 2048)
        assert model.lm_head.weight.device.type == "rpu"
        assert language.embed_tokens.weight.shape == (VOCAB_SIZE, 2048)
        cache = RPUCache.from_model(language, max_seq_len=CAPACITY)
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.checkpoint, local_files_only=True, trust_remote_code=False, dtype=dtype).eval()
        cache = None
    mask_decoder = None
    if not args.export_pixel_inputs:
        mask_decoder = build_mask_decoder_from_qwen(model, cfg).cpu().eval()
        mask_decoder.load_state_dict(sidecar["state_dict"], strict=True)
    summary = {"device": args.device, "synthetic": args.synthetic, "optimized": args.optimized,
               "text_w8": args.text_w8, "text_w4": args.text_w4, "head_w8": args.head_w8,
               "load_s": time.perf_counter() - start}
    print(json.dumps(summary), flush=True)
    images = args.upstream / "demo" / "examples" / "images"
    if cache is not None:
        cache.reset_to_position(0)
    livingroom = Image.open(images / "livingroom.jpg").convert("RGB").resize(
        (448, 448), Image.Resampling.BICUBIC)
    prompt = build_prompt("detection", ["sofa", "pillow", "coffee table", "lamp"])
    summary["detection"] = generate(
        model, encode(processor, livingroom, prompt), processor, cache,
        4 if args.synthetic else 128, mapped_pick=args.optimized)
    print(json.dumps({"detection": summary["detection"]}), flush=True)
    image = Image.open(images / "seabreeze.jpg").convert("RGB").resize(
        tuple(args.matting_size), Image.Resampling.BICUBIC)
    prompt = build_prompt("matting", "person", image_size=image.size)
    if cache is not None:
        cache.reset_to_position(0)
    response = generate(model, encode(processor, image, prompt), processor, cache,
                        4 if args.synthetic else 96, mapped_pick=args.optimized)
    summary["matting_generation"] = response
    print(json.dumps({"matting_generation": response}), flush=True)
    answers = {"forced": FORCED_RESPONSE}
    if len(parse_seg_boxes(response["response"])) == 1:
        answers["generated"] = response["response"]
    for name, answer in answers.items():
        inputs = encode(processor, image, prompt, answer)
        start = time.perf_counter()
        hidden, raw_vision, graphs = collect_features(model, inputs, cfg, cache, repeats=4)
        if graphs and name == "forced":
            assert graphs["text_after_build"]["entries"] == graphs["text_before"]["entries"] + 1
        feature_s = time.perf_counter() - start
        mask, metrics = decode_matte(
            mask_decoder, cfg, image, inputs, answer, seg_token_id, hidden, raw_vision,
            export_inputs=args.output / f"{name}-pixel.npz" if args.export_pixel_inputs else None)
        summary[name] = {"feature_s": feature_s, "graphs": graphs, **metrics}
        print(json.dumps({name: summary[name]}), flush=True)
        if args.export_pixel_inputs:
            continue
        if not args.synthetic:
            assert mask.max() > mask.min(), "real-weight alpha is constant"
        np.save(args.output / f"{name}-alpha.npy", mask.numpy())
        Image.fromarray((mask.numpy() * 255).round().astype(np.uint8)).save(
            args.output / f"{name}-alpha.png")
    summary["max_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if cache is not None:
        model._qwen3_vl_retirement_owner.close()


if __name__ == "__main__":
    main()
