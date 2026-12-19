"""Make the released 200x200 BEV ONNX accept per-calibration tables."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh


BEV_GRID = 200
VOXEL_CAPACITY = 983040
QUERY_CAPACITY = 7501


def rewrite(graph):
    if (len(graph.node) != 3965 or [x.name for x in graph.input] != ["vit", "llm"]
            or [x.name for x in graph.output] != ["cls", "bbox", "occ", "map"]):
        raise ValueError("Expected the released 200x200 BEV graph after rewrite-bev-rpu-layout")
    nodes = []
    for x in graph.input:
        x.type.tensor_type.elem_type = T.FLOAT16
        nodes.append(h.make_node("Cast", [x.name], [x.name + "_f32"], to=T.FLOAT))
    for name in ("voxel_points", "voxel_sources", "voxel_destinations", "getitem_128"):
        shape = [8, QUERY_CAPACITY] if name == "getitem_128" else [VOXEL_CAPACITY]
        graph.input.append(h.make_tensor_value_info(name + "_i32", T.INT32, shape))
        nodes.append(h.make_node("Cast", [name + "_i32"], [name], to=T.INT64))
    for name, target, shape in (("ref_xy", "view_37", [8, QUERY_CAPACITY, 4, 2]),
                                ("visible", "_to_copy_2", [1, 8, QUERY_CAPACITY, 1]),
                                ("camera_count", "unsqueeze_116", [1, BEV_GRID * BEV_GRID, 1])):
        graph.input.append(h.make_tensor_value_info(name, T.FLOAT, shape))
        nodes.append(h.make_node("Identity", [name], [target]))

    # The six attention layers share a visibility mask. Padded voxels index zero depth.
    graph.initializer.append(nh.from_array(np.zeros((1, 1), np.float32), "zero_row"))
    masks = {f"_to_copy_{2 + 3 * i}" for i in range(6)}
    for node in graph.node:
        if node.output[0] in ("topk__0", "view_37", "_to_copy_2", "unsqueeze_116"):
            continue
        if node.op_type == "Mul" and node.input[1] in masks:
            node.input[1] = "_to_copy_2"
        for i, name in enumerate(node.input):
            if name in ("vit", "llm"):
                node.input[i] = name + "_f32"
        nodes.append(node)
        if node.output[0] == "unsqueeze_44":
            node.output[0] = "depth_flat"
            nodes.append(h.make_node("Concat", ["depth_flat", "zero_row"], ["unsqueeze_44"], axis=0))

    # Drop the fixed camera tables and their producer chains.
    needed = {x.name for x in graph.output}
    keep = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    if any(x.name not in needed for x in graph.input):
        raise ValueError("Unconnected BEV input")
    del graph.node[:]
    graph.node.extend(reversed(keep))
    dynamic_inputs = {"voxel_points", "voxel_sources", "voxel_destinations"}
    weights = [x for x in graph.initializer if x.name in needed and x.name not in dynamic_inputs]
    for x in weights:
        if x.data_type in (T.INT64, T.INT32) and not x.external_data:
            values = nh.to_array(x).copy()
            if x.name == "split_split_sizes":
                if values.tolist() != [32768] * 29 + [7528]:
                    raise ValueError("Unexpected voxel partition")
                values[-1] = 32768
            x.CopyFrom(nh.from_array(values, x.name))
    del graph.initializer[:]
    graph.initializer.extend(weights)
    sizes = {957800: VOXEL_CAPACITY}
    info = [x for x in graph.value_info if x.name in needed]
    for x in info:
        for dim in x.type.tensor_type.shape.dim:
            if dim.dim_value in sizes:
                dim.dim_value = sizes[dim.dim_value]
        if x.name == "unsqueeze_44":
            x.type.tensor_type.shape.dim[0].dim_value += 1
    del graph.value_info[:]
    graph.value_info.extend(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.source.resolve().parent != args.output.resolve().parent:
        parser.error("Write a new ONNX next to the original graph and external weights")
    model = onnx.load(args.source, load_external_data=False)
    rewrite(model.graph)
    onnx.save(model, args.output)
    if model.ir_version <= 9:
        onnx.checker.check_model(str(args.output))
