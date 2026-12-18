"""Run single-object pixel REFs by pre-merge grid and resize alpha on the host."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def restore_alpha(alpha, output_hw):
    if alpha.shape != (1, 1, 1024, 1024) or not np.isfinite(alpha).all():
        raise ValueError("Expected finite native alpha [1,1,1024,1024]")
    return F.interpolate(torch.from_numpy(alpha), size=tuple(output_hw),
                         mode="bilinear", align_corners=False).numpy()


class PixelRefs:
    """One lazily initialized engine per grid, for sequential requests."""

    def __init__(self, root):
        self.root = Path(root)
        self.engines = {}

    def decode(self, inputs, output_hw):
        if len(output_hw) != 2 or any(type(x) is not int or x <= 0 for x in output_hw):
            raise ValueError("Expected positive output height and width")
        h, w = inputs["vit_5"].shape[-2:]
        key = f"{h}x{w}"
        shapes = {"rgb": (1, 3, 1024, 1024),
                  **{f"vit_{i}": (1, 1024, h, w) for i in (5, 11, 17, 23)},
                  "obj": (1, 2048), "box": (1, 4)}
        arrays = []
        for name, shape in shapes.items():
            value = inputs[name]
            if value.shape != shape or value.dtype != np.float32:
                raise ValueError(f"{name} requires float32 {shape}, got {value.dtype} {value.shape}")
            arrays.append(np.ascontiguousarray(value))
        if key not in self.engines:
            bundle = self.root / key
            manifest = json.loads((bundle / "compile.json").read_text())
            expected = [{"name": name, "shape": list(shape), "dtype": "float32"}
                        for name, shape in shapes.items()]
            if manifest["inputs"] != expected:
                raise ValueError(f"REF inputs do not match grid {key}")
            import py_rrt_engine

            engine = py_rrt_engine.RhinoInferenceEngine()
            if not engine.init(str(bundle / "model.ref"), str(bundle / "model.json")):
                raise RuntimeError(f"Cannot initialize REF {key}")
            self.engines[key] = engine
        engine = self.engines[key]
        if engine.process(arrays) != 0:
            raise RuntimeError(f"Pixel inference failed for grid {key}")
        alpha = np.array(engine.get_output(0), dtype=np.float32, copy=True)
        return restore_alpha(alpha, output_hw)

    def close(self):
        while self.engines:
            self.engines.popitem()[1].cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--output-hw", type=int, nargs=2, required=True)
    args = parser.parse_args()
    refs = PixelRefs(args.root)
    try:
        with np.load(args.inputs) as data:
            np.save(args.output, refs.decode(data, args.output_hw))
    finally:
        refs.close()
