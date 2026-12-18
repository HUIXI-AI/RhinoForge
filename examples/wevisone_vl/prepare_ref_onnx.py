"""Apply two shape-preserving lowerings for the fixed pixel-decoder ONNX."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

STEM = "/decoder/pixel_fusion/cnn/net/"
STEM_CONV = STEM + "net.0/Conv"
STEM_NORM = STEM + "net.4/InstanceNormalization"
FIRST_STEM_NORM = STEM + "net.1/InstanceNormalization"


def lower_model(model, pool_group_norm=False):
    graph = model.graph
    constants = {tensor.name: tensor for tensor in graph.initializer}

    def constant(name, value):
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def op(kind, inputs, out, **attributes):
        return helper.make_node(kind, inputs, [out], name=out, **attributes)

    def grouped_mean(value, result, rows):
        if not pool_group_norm:
            chunks = result + "/chunks"
            return [op("ReduceMean", [value], chunks, axes=[3], keepdims=1),
                    op("ReduceMean", [chunks], result, axes=[2], keepdims=1)]
        chain = []
        stages = rows.bit_length() - 1
        for index in range(stages):
            target = result + f"/pool_{index}"
            chain.append(op("AveragePool", [value], target, kernel_shape=[2, 2], strides=[2, 2]))
            value = target
        chain.append(op("ReduceMean", [value], result, axes=[3], keepdims=1))
        return chain

    nodes = []
    hits = set()
    norms = {STEM_NORM, FIRST_STEM_NORM} if pool_group_norm else {STEM_NORM}
    for node in graph.node:
        if node.name == STEM_CONV:
            assert node.op_type == "Conv" and len(node.input) == 2
            weight = numpy_helper.to_array(constants[node.input[1]])
            assert weight.shape == (128, 3, 3, 3)
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            pieces = []
            for i, filters in enumerate(np.split(weight, 2)):
                name = f"{node.name}/filters_{i}"
                tmp = f"{node.name}/channels_{i}"
                nodes.append(op("Conv", [node.input[0], constant(name, filters.copy())],
                                tmp, **attrs))
                pieces.append(tmp)
            nodes.append(op("Concat", pieces, node.output[0], axis=1))
            hits.add(node.name)
        elif node.name in norms:
            assert node.op_type == "InstanceNormalization" and len(node.input) == 3
            prefix = node.name + "/"
            value, scale, bias = node.input
            epsilon = next(helper.get_attribute_value(a) for a in node.attribute
                           if a.name == "epsilon")
            rows = 1024 if node.name == FIRST_STEM_NORM else 512
            blocks = constant(prefix + "blocks", np.array([1, 32, rows, 1024], np.int64))
            flat = constant(prefix + "flat", np.array([1, 32, rows * 1024], np.int64))
            affine = constant(prefix + "affine", np.array([1, 32, 1], np.int64))
            scale_up = 4 if pool_group_norm else 1
            amp = constant(prefix + "amp", np.float32(scale_up))
            eps = constant(prefix + "epsilon", np.float32(epsilon * scale_up**2))
            nodes.extend([
                op("Reshape", [value, blocks], prefix + "chunks"),
                *grouped_mean(prefix + "chunks", prefix + "group_means", rows),
                op("Sub", [prefix + "chunks", prefix + "group_means"], prefix + "centered"),
                op("Mul", [prefix + "centered", amp], prefix + "amplified"),
                op("Mul", [prefix + "amplified", prefix + "amplified"], prefix + "squared"),
                *grouped_mean(prefix + "squared", prefix + "group_variance", rows),
                op("Add", [prefix + "group_variance", eps], prefix + "stable_variance"),
                op("Sqrt", [prefix + "stable_variance"], prefix + "std"),
                op("Div", [prefix + "amplified", prefix + "std"], prefix + "normalized"),
                op("Reshape", [prefix + "normalized", flat], prefix + "normalized_flat"),
                op("Reshape", [scale, affine], prefix + "scale"),
                op("Reshape", [bias, affine], prefix + "bias"),
                op("Mul", [prefix + "normalized_flat", prefix + "scale"], prefix + "scaled"),
                op("Add", [prefix + "scaled", prefix + "bias"], node.output[0]),
            ])
            hits.add(node.name)
        else:
            nodes.append(node)
    assert hits == {STEM_CONV, *norms}
    del graph.node[:]
    graph.node.extend(nodes)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--pool-group-norm", action="store_true")
    args = parser.parse_args()
    source = onnx.load(args.source)
    if any(node.op_type == "Constant" for node in source.graph.node):
        # Fold static shape operations and make Gemm defaults explicit before rewriting.
        import tempfile
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.optimized_model_filepath = str(Path(tmp) / "basic.onnx")
            ort.InferenceSession(str(args.source), options, providers=["CPUExecutionProvider"])
            source = onnx.load(options.optimized_model_filepath)
    lowered = onnx.shape_inference.infer_shapes(lower_model(source, args.pool_group_norm))
    onnx.checker.check_model(lowered)
    onnx.save(lowered, args.target)
