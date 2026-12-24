"""Time the matching WeVisOne pixel decoder on the R1 CPU."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from wevisone_vl.config import Qwen3VLSegConfig
from wevisone_vl.mask_decoder import WeVisOneMaskDecoder
from export_pixel import INPUT_NAMES, PixelExport
from rpu_backend.adapters.wevisone_vl.profiles import decoder_width

REFINEMENT_INPUTS = ("rgb", "/decoder/pixel_fusion/Add_output_0",
                     "/decoder/Squeeze_output_0", "/decoder/mask_predictor/Add_output_0")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sidecar", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refinement-only", action="store_true")
    args = parser.parse_args()
    width = decoder_width(args.sidecar)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    state = torch.load(args.sidecar, map_location="cpu", weights_only=True)
    cfg = Qwen3VLSegConfig.from_dict(state["cfg"])
    decoder = WeVisOneMaskDecoder([1024] * 4, width, cfg).eval()
    decoder.load_state_dict(state["state_dict"], strict=True)
    net = PixelExport(decoder).eval().to(memory_format=torch.channels_last)
    names = REFINEMENT_INPUTS if args.refinement_only else INPUT_NAMES
    samples = []
    for index in range(2):
        with np.load(args.samples / f"inputs-{index}.npz") as array:
            values = [torch.from_numpy(array[name]) for name in names]
        inputs = [v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v for v in values]
        expected = torch.from_numpy(np.load(args.samples / f"alpha-cpu-{index}.npy"))
        samples.append((inputs, expected))
    times = []
    differences = []
    for index in range(2 + 5):
        inputs, reference = samples[index % 2]
        start = perf_counter()
        if args.refinement_only:
            rgb, feature, query, coarse = inputs
            logits, _ = decoder.highres_refine(rgb, feature, query, None, coarse)
            result = logits[:, None].sigmoid()
        else:
            result = net(*inputs)
        if result.shape[-2:] != reference.shape[-2:]:
            result = torch.nn.functional.interpolate(
                result, size=reference.shape[-2:], mode="bilinear", align_corners=False)
        elapsed = perf_counter() - start
        # The refinement inputs were extracted from the CPU ONNX graph.
        tolerance = 0.002 if args.refinement_only else 5e-4
        torch.testing.assert_close(result, reference, atol=tolerance, rtol=tolerance)
        differences.append((result - reference).abs().max().item())
        if index >= 2:
            times.append(elapsed * 1000)
    report = {"backend": "cpu_fp32", "threads": 8, "layout": "channels_last",
              "scope": "refinement" if args.refinement_only else "full",
              "elapsed_ms": times, "median_ms": median(times),
              "max_alpha_diff_from_export_reference": max(differences)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
