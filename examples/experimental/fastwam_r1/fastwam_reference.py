"""Run the official LIBERO action path with fixed dual-camera inputs."""

import argparse
import json
import os
import sys
from functools import wraps
from pathlib import Path

import torch

from fastwam_text_precision import scale_umt5_residual
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


UPSTREAM = Path(os.environ.get("FASTWAM_UPSTREAM", "FastWAM")).resolve()
ASSETS = Path(os.environ.get("FASTWAM_ASSETS", "model-assets")).resolve()
CHECKPOINT = ASSETS / "fastwam_release/libero_uncond_2cam224.pt"
STATS = ASSETS / "fastwam_release/libero_uncond_2cam224_dataset_stats.json"
WAN = ASSETS / "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
TOKENIZER = ASSETS / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"


def place_cuda_stages(model):
    # Fit the published model on a 12 GiB GPU by loading one component at a time.
    def stage(owner, name, component, retain=False):
        original = getattr(owner, name)

        @wraps(original)
        def call(*args, **kwargs):
            if not next(component.parameters()).is_cuda:
                component.cuda()
            try:
                return original(*args, **kwargs)
            finally:
                if not retain:
                    component.cpu()

        setattr(owner, name, call)

    model.device = "cuda"
    model.proprio_encoder.cuda()
    stage(model, "_encode_input_image_latents_tensor", model.vae)
    stage(model, "encode_prompt", model.text_encoder)
    stage(model.video_expert, "prepare", model.video_expert, retain=True)
    stage(model.mot, "prefill_video_cache_tensor", model.video_expert)
    stage(model, "_denoise_action_with_video_cache", model.action_expert, retain=True)
    infer_action = model.infer_action

    @wraps(infer_action)
    def release_action_stage(*args, **kwargs):
        try:
            return infer_action(*args, **kwargs)
        finally:
            if next(model.video_expert.parameters()).is_cuda:
                model.video_expert.cpu()
            model.action_expert.cpu()

    model.infer_action = release_action_stage


def capture_stages(model, trace):
    def capture(owner, method, key):
        original = getattr(owner, method)

        @wraps(original)
        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            trace[key] = to_host(result)
            return result

        setattr(owner, method, call)

    def to_host(value):
        if isinstance(value, (tuple, list)):
            return tuple(to_host(item) for item in value)
        return value.detach().cpu().clone()

    capture(model, "_encode_input_image_latents_tensor", "image_latents")
    capture(model, "encode_prompt", "prompt_condition")
    capture(model, "_append_proprio_to_context", "condition")
    capture(model, "_build_mot_attention_mask", "attention_mask")
    capture(model.mot, "prefill_video_cache_tensor", "visual_kv")
    scheduler = model.infer_action_scheduler
    capture(scheduler, "build_inference_schedule", "schedule")
    step = scheduler.step
    trace["action_steps"] = []

    def record_step(prediction, delta, sample):
        updated = step(prediction, delta, sample)
        trace["action_steps"].append(to_host((sample, prediction, updated)))
        return updated

    scheduler.step = record_step


def load_fixture(path, shape):
    import numpy as np
    from PIL import Image

    fixture = json.loads(path.read_text())
    height, width = shape
    cameras = []
    for name in ("image", "wrist_image"):
        with Image.open(path.parent / fixture[name]) as frame:
            if frame.width != frame.height or width != 2 * height:
                raise ValueError("LIBERO 固定样本需要两路方形图像")
            frame = frame.convert("RGB").resize((height, height), Image.Resampling.BILINEAR)
            cameras.append(np.asarray(frame))
    image = torch.from_numpy(np.concatenate(cameras, axis=1)).permute(2, 0, 1).unsqueeze(0)
    state = torch.tensor(fixture["state"], dtype=torch.float32).unsqueeze(0)
    if state.shape != (1, 8) or not torch.isfinite(state).all():
        raise ValueError("LIBERO 固定样本需要 8 维有限状态")
    return fixture["id"], fixture["task"], state, image


@torch.no_grad()
def load_model(cfg, dtype, device, scaled_umt5):
    required = [CHECKPOINT, STATS, WAN / "Wan2.2_VAE.safetensors",
                WAN / "models_t5_umt5-xxl-enc-bf16.safetensors"]
    required += [TOKENIZER / name for name in ("tokenizer.json", "tokenizer_config.json",
                                              "spiece.model", "special_tokens_map.json")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("缺少模型文件\n" + "\n".join(missing))
    if device == "cuda" and (dtype == torch.float32 or not torch.cuda.is_available()):
        raise SystemExit("分阶段 CUDA 参考需要可用的 GPU 和 16 位精度")
    if scaled_umt5 and dtype != torch.float16:
        raise ValueError("UMT5 残差缩放要求 FP16")

    sys.path.insert(0, str(UPSTREAM / "src"))
    from fastwam.models.wan22.fastwam import FastWAM

    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(ASSETS)
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.set_num_threads(8)
    params = OmegaConf.to_container(cfg.model, resolve=True)
    del params["_target_"], params["loss"]
    for kind in ("video", "action"):
        for key, value in params.pop(f"{kind}_scheduler").items():
            params[f"{kind}_{key}"] = value

    model = FastWAM.from_wan22_pretrained(device="cpu", torch_dtype=dtype, **params)
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    model.mot.load_state_dict(weights["mot"], strict=True)
    model.proprio_encoder.load_state_dict(weights["proprio_encoder"], strict=True)
    del weights
    model.eval()
    text_residual_scale = scale_umt5_residual(model.text_encoder) if scaled_umt5 else None
    if device == "cuda":
        place_cuda_stages(model)
    print("已加载 VAE、UMT5 与两个 DiT 专家", flush=True)
    return model, text_residual_scale


def main():
    parser = argparse.ArgumentParser(description="FastWAM LIBERO 整模型参考")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-output", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--scaled-umt5", action="store_true", help="对 FP16 文本编码后五层使用实验性残差缩放")
    args = parser.parse_args()
    if args.scaled_umt5 and args.precision != "fp16":
        parser.error("UMT5 残差缩放要求 FP16")

    with initialize_config_dir(config_dir=str(UPSTREAM / "configs"), version_base=None):
        cfg = compose(config_name="sim_libero", overrides=[
            "mixed_precision=fp16",
            "EVALUATION.sigma_shift=5.0",
            "EVALUATION.compile_action_infer=false",
        ])
    if cfg.mixed_precision != "fp16" or cfg.EVALUATION.compile_action_infer:
        raise ValueError("FP16 参考要求关闭 CUDA 编译")
    if args.check_config:
        print(OmegaConf.to_yaml(cfg.model, resolve=True))
        return

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    model, text_residual_scale = load_model(cfg, dtype, args.device, args.scaled_umt5)
    from fastwam.datasets.lerobot.utils.normalizer import (
        LinearNormalizer,
        load_dataset_stats_from_json,
    )

    trace = {}
    with torch.no_grad():
        if args.trace_output:
            capture_stages(model, trace)

        stats = load_dataset_stats_from_json(str(STATS))
        data = cfg.data.train
        normalizer = LinearNormalizer(data.shape_meta, False, "min/max", None, stats)
        if args.fixture:
            fixture, task, state, image = load_fixture(args.fixture, data.video_size)
        else:
            fixture = "synthetic_dual_camera_seed_42"
            task = "pick up the black bowl."
            state_stats = stats["state"]["default"]
            state = (state_stats["global_min"] + state_stats["global_max"]).unsqueeze(0) / 2
            height, width = data.video_size
            generator = torch.Generator().manual_seed(int(cfg.seed))
            image = torch.randint(256, (1, 3, height, width), generator=generator, dtype=torch.uint8)
        proprio = normalizer.forward({"state": {"default": state}})["state"]["default"]
        image = image.to(device=args.device, dtype=dtype) * (2.0 / 255.0) - 1.0
        horizon = int(data.num_frames) - 1
        prompt = f"A video recorded from a robot's point of view executing the following instruction: {task}"
        action = model.infer_action(
            prompt=prompt,
            input_image=image,
            action_horizon=horizon,
            proprio=proprio,
            num_inference_steps=cfg.EVALUATION.num_inference_steps,
            sigma_shift=cfg.EVALUATION.sigma_shift,
            seed=int(cfg.seed),
            compile_action_infer=False,
        )["action"]
        if action.shape != (horizon, 7) or not torch.isfinite(action).all():
            raise ValueError("动作形状或数值异常")
        result = normalizer.normalizers["action"]["default"].backward(action)
        result[..., -1] = (1 - 2 * result[..., -1]).sign()
        if not torch.isfinite(result).all():
            raise ValueError("反归一化动作包含非有限值")
        if args.trace_output:
            trace.update(image=image.cpu(), proprio=proprio.cpu(), prompt=prompt,
                         seed=int(cfg.seed), action=action, command=result, text_residual_scale=text_residual_scale)
            torch.save(trace, args.trace_output)

    record = {"precision": args.precision, "device": args.device, "fixture": fixture,
              "normalized_action": action.tolist(), "action": result.tolist()}
    if text_residual_scale is not None:
        record["text_residual_scale"] = text_residual_scale
    if args.output:
        args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"{args.precision} 整模型动作输出 {tuple(action.shape)}，全部为有限值", flush=True)


if __name__ == "__main__":
    main()
