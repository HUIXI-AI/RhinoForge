"""Compile a static pixel-decoder ONNX with the installed Rhino MLIR SDK."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import rhino_mlir
from rhino_mlir import compile_to_rpu
from rhino_mlir.pass_pipeline import RpuTargetFormat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", type=Path)
    parser.add_argument("example_inputs", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--high-precision", action="store_true")
    parser.add_argument("--rpu-opt-level", type=int, choices=(0, 3), default=3)
    args = parser.parse_args()

    source = onnx.load(args.onnx)
    with np.load(args.example_inputs) as arrays:
        inputs = [np.ascontiguousarray(arrays[v.name]) for v in source.graph.input]
    args.bundle.mkdir(exist_ok=True, parents=True)
    target = args.bundle / "model.ref"
    flags = {"high_precision": True} if args.high_precision else {}
    start = perf_counter()
    compile_to_rpu(model=str(args.onnx.resolve()), output_path=str(target.resolve()),
                   core_num=8, output_type=RpuTargetFormat.ref_binary, example_inputs=inputs,
                   rpu_opt_level=args.rpu_opt_level, **flags)
    compile_s = perf_counter() - start
    assert target.is_file() and target.stat().st_size > 0
    (args.bundle / "model.json").write_text("{}\n")
    with target.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    summary = {"compiler": rhino_mlir.__version__, "core_num": 8, "compile_s": compile_s,
               "ref_bytes": target.stat().st_size, "ref_sha256": digest.hexdigest(),
               "rpu_opt_level": args.rpu_opt_level,
               "high_precision": args.high_precision,
               "inputs": [{"name": x.name, "shape": list(a.shape), "dtype": str(a.dtype)}
                          for x, a in zip(source.graph.input, inputs)]}
    (args.bundle / "compile.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
