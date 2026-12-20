"""Make the released 200x200 BEV ONNX accept per-calibration tables."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh


if __package__:
    from .voxel_pool import BUCKET_ROWS, NUM_VOXELS, SAMPLE_SLOTS
else:
    from voxel_pool import BUCKET_ROWS, NUM_VOXELS, SAMPLE_SLOTS


BEV_GRID = 200
QUERY_CAPACITY = 7680


def grouped_voxel_pool(nodes, weights):
    def constant(name, values):
        weights.append(nh.from_array(np.asarray(values, np.int64), name))
        return name

    def emit(op, inputs, output, **attrs):
        nodes.append(h.make_node(op, inputs, [output], **attrs))
        return output

    sections = []
    for level, capacity in enumerate(BUCKET_ROWS):
        width = 1 << level
        block_rows = 32768 // width
        sections.extend((min(block_rows, capacity - offset), width)
                        for offset in range(0, capacity, block_rows))
    sizes = constant("gp_sizes", [rows * width for rows, width in sections])
    axis = constant("gp_axis", [1])
    for name in ("voxel_points_i32", "voxel_sources_i32"):
        nodes.append(h.make_node("Split", [name, sizes], [name + str(i) for i in range(len(sections))], axis=0))
    for name, value in (("gp_zero_i", 0), ("gp_one_i", 1)):
        weights.append(nh.from_array(np.array(value, np.int32), name))

    groups = []
    for i, (rows, width) in enumerate(sections):
        prefix = f"gp{i}_"
        points, sources = f"voxel_points_i32{i}", f"voxel_sources_i32{i}"
        features = emit("Gather", ["view_6", sources], prefix + "feat", axis=0)
        depth = emit("Gather", ["view_7", points], prefix + "d", axis=0)
        source_one = emit("Equal", [sources, "gp_one_i"], prefix + "one")
        point_zero = emit("Equal", [points, "gp_zero_i"], prefix + "zero")
        padding = emit("And", [source_one, point_zero], prefix + "pad")
        weight = emit("Where", [padding, "voxel_pool_zero", depth], prefix + "weight")
        column = emit("Unsqueeze", [weight, axis], prefix + "col")
        values = emit("Mul", [features, column], prefix + "mul")
        if width > 1:
            shape = constant(prefix + "shape", [rows, width, 256])
            grouped = emit("Reshape", [values, shape], prefix + "group")
            values = emit("ReduceSum", [grouped, axis], prefix + "sum", keepdims=0)
        groups.append(values)
    pooled = emit("Concat", groups, "gp_merged", axis=0)
    emit("Gather", [pooled, "voxel_destinations_i32"], "val_1328", axis=0)


def rewrite(graph):
    if (len(graph.node) != 3965 or [x.name for x in graph.input] != ["vit", "llm"]
            or [x.name for x in graph.output] != ["cls", "bbox", "occ", "map"]):
        raise ValueError("Expected the released 200x200 BEV graph after rewrite-bev-rpu-layout")
    nodes = []
    for x in graph.input:
        x.type.tensor_type.elem_type = T.FLOAT16
        nodes.append(h.make_node("Cast", [x.name], [x.name + "_f32"], to=T.FLOAT))
    for name, shape in (("voxel_points_i32", [SAMPLE_SLOTS]), ("voxel_sources_i32", [SAMPLE_SLOTS]),
                        ("voxel_destinations_i32", [NUM_VOXELS]), ("getitem_128_i32", [8, QUERY_CAPACITY])):
        graph.input.append(h.make_tensor_value_info(name, T.INT32, shape))
    nodes.append(h.make_node("Cast", ["getitem_128_i32"], ["getitem_128"], to=T.INT64))
    for name, target, shape in (("ref_xy", "view_37", [8, QUERY_CAPACITY, 4, 2]),
                                ("visible", "_to_copy_2", [1, 8, QUERY_CAPACITY, 1]),
                                ("camera_count", "unsqueeze_116", [1, BEV_GRID * BEV_GRID, 1])):
        graph.input.append(h.make_tensor_value_info(name, T.FLOAT, shape))
        nodes.append(h.make_node("Identity", [name], [target]))

    extra_weights = []
    masks = {f"_to_copy_{2 + 3 * i}" for i in range(6)}
    for node in graph.node:
        if node.output[0] in ("topk__0", "view_37", "_to_copy_2", "unsqueeze_116"):
            continue
        if node.output[0] == "val_1328":
            grouped_voxel_pool(nodes, extra_weights)
            continue
        if node.op_type == "Mul" and node.input[1] in masks:
            node.input[1] = "_to_copy_2"
        for i, name in enumerate(node.input):
            if name in ("vit", "llm"):
                node.input[i] = name + "_f32"
        nodes.append(node)

    # Remove the original static voxel and camera computations.
    needed = {x.name for x in graph.output}
    keep = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    if any(x.name not in needed for x in graph.input):
        raise ValueError("Unconnected BEV input")
    weights = [x for x in graph.initializer if x.name in needed]
    if not any(x.name == "voxel_pool_zero" for x in weights):
        weights.append(h.make_tensor("voxel_pool_zero", T.FLOAT, [], [0.0]))
    query_sizes = {7501: QUERY_CAPACITY, 60008: 8 * QUERY_CAPACITY}
    shape_inputs = {node.input[1] for node in keep if node.op_type in ("Expand", "Reshape")}
    for x in weights:
        if x.name in shape_inputs and x.data_type in (T.INT64, T.INT32) and not x.external_data:
            values = nh.to_array(x).copy()
            for original, padded in query_sizes.items():
                values[values == original] = padded
            x.CopyFrom(nh.from_array(values, x.name))
    info = [x for x in graph.value_info if x.name in needed]
    for x in info:
        for dim in x.type.tensor_type.shape.dim:
            if dim.dim_value in query_sizes:
                dim.dim_value = query_sizes[dim.dim_value]
    graph.CopyFrom(h.make_graph(reversed(keep), "gatherpool", graph.input, graph.output,
                                weights + extra_weights, value_info=info))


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
    onnx.checker.check_model(str(args.output))
