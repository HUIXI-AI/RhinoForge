"""Export a static grid of the WeVisOne 2B pixel decoder with known-weight CPU references."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from rpu_backend.adapters.wevisone_vl.profiles import CHECKPOINTS
from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.mask_decoder import WeVisOneMaskDecoder

INPUT_NAMES = ("rgb", "vit_5", "vit_11", "vit_17", "vit_23", "obj", "box")
NATIVE_HW = (1024, 1024)


class PixelExport(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, rgb, level_5, level_11, level_17, level_23, obj, box):
        levels = [level_5, level_11, level_17, level_23]
        logits = self.decoder(rgb, levels, obj, box, tuple(level_5.shape[-2:]))["mask_logits"]
        return logits[:, None].sigmoid()


def make_inputs(image, grid_hw, width, seed, bbox):
    g = torch.Generator().manual_seed(seed)
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].contiguous().float().div_(255)
    levels = [torch.randn((1, 1024, *grid_hw), generator=g) * 0.25 for _ in range(4)]
    obj = torch.randn((1, width), generator=g) * 0.25
    box = torch.tensor([bbox], dtype=torch.float32)
    return (rgb, *levels, obj, box)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def main():
    import onnx

    parser = argparse.ArgumentParser()
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("H", "W"), default=(20, 28))
    args = parser.parse_args()
    if any(n <= 0 or n % 2 for n in args.grid):
        parser.error("pre-merge grid dimensions must be positive and even")
    sidecar_hash = digest(args.sidecar)
    widths = [w for w, profile in CHECKPOINTS.items() if profile[2] == sidecar_hash]
    if len(widths) != 1:
        raise ValueError("Unsupported mask decoder checkpoint")
    width = widths[0]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)

    state = torch.load(args.sidecar, map_location="cpu", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(state["cfg"])
    assert cfg.cnn_image_size == 1024 and state["seg_token_id"] == 152678
    decoder = WeVisOneMaskDecoder([1024]*4, width, cfg).eval()
    decoder.load_state_dict(state["state_dict"], strict=True)
    net = PixelExport(decoder).eval()

    image = Image.open(args.image).convert("RGB").resize(
        (args.grid[1] * 16, args.grid[0] * 16), Image.Resampling.BICUBIC)
    image = image.resize((1024, 1024), Image.Resampling.BICUBIC)
    cases = [make_inputs(image, args.grid, width, 17, [0.011, 0.077, 0.752, 0.999]),
             make_inputs(image, args.grid, width, 23, [0.032, 0.106, 0.705, 0.982])]
    for index, inputs in enumerate(cases):
        alpha = net(*inputs)
        assert tuple(alpha.shape) == (1, 1, *NATIVE_HW) and torch.isfinite(alpha).all()
        np.savez(args.output / f"inputs-{index}.npz",
                 **{name: item.numpy() for name, item in zip(INPUT_NAMES, inputs, strict=True)})
        np.save(args.output / f"alpha-cpu-{index}.npy", alpha.numpy())

    target = args.output / "pixel-decoder.onnx"
    torch.onnx.export(net, cases[0], target, input_names=INPUT_NAMES, output_names=["alpha"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    graph = onnx.load(target)
    onnx.checker.check_model(graph)
    assert tuple(x.name for x in graph.graph.input) == INPUT_NAMES
    print(json.dumps({"onnx_sha256": digest(target), "sidecar_sha256": sidecar_hash,
                      "operators": dict(Counter(x.op_type for x in graph.graph.node))}), flush=True)


if __name__ == "__main__":
    main()
