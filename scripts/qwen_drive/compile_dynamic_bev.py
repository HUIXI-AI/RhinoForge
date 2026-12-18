"""Compile the nine-input 100x100 BEV graph with the released R1 tile-fusion setting."""
import os
import sys
from pathlib import Path

import numpy as np
import onnx

os.environ["RHINO_MARCH"] = "r1"
from rhino_mlir import RpuTargetFormat, compile_to_rpu, pass_pipeline

source = Path(sys.argv[1]).resolve()
target = source.with_suffix(".ref")
if target.exists():
    raise FileExistsError(target)
graph = onnx.load(source, load_external_data=False).graph
types = {onnx.TensorProto.FLOAT: np.float32, onnx.TensorProto.FLOAT16: np.float16,
         onnx.TensorProto.INT32: np.int32}
inputs = {}
for value in graph.input:
    spec = value.type.tensor_type
    inputs[value.name] = np.zeros([dim.dim_value for dim in spec.shape.dim], types[spec.elem_type])
if len(inputs) != 9 or [x.name for x in graph.output] != ["cls", "bbox", "occ", "map"]:
    raise ValueError("Expected the dynamic BEV graph")
pipeline = pass_pipeline.FUSILE_TILE_AND_FUSE_PIPELINE
key = "opt-level={OPT_LEVEL}"
if pipeline.count(key) != 1:
    raise RuntimeError("Unexpected compiler tile-fusion pipeline")
pass_pipeline.FUSILE_TILE_AND_FUSE_PIPELINE = pipeline.replace(key, "opt-level=O0")
compile_to_rpu(model=str(source), output_path=str(target), output_type=RpuTargetFormat.ref_binary,
               example_inputs=inputs, onnx_opt_level=1, rpu_opt_level=2)
