"""Lower Fourier position encoding for the model's generated 0–1000 box tokens."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch


BOX_PREFIX = "/decoder/query_builder/box_position/"
FOURIER_OUTPUT = BOX_PREFIX + "Concat_output_0"
PROJECTION = BOX_PREFIX + "mlp/mlp.0/Gemm"
COORDINATE_COUNT = 1001
TABLE_SIDE = 1024


def position_tables():
    coordinates = torch.arange(COORDINATE_COUNT, dtype=torch.float32) / 1000
    widths = (coordinates[None, :] - coordinates[:, None]).clamp_min(1e-6)
    size_values, ids = torch.unique(0.2 * widths.log() + 0.5, return_inverse=True)
    padding = -size_values.numel() % 64
    shift = size_values.numel() // 2
    assert shift + padding < 2048
    frequencies = 2.0 ** torch.arange(32, dtype=torch.float32)

    def encode(values):
        phase = 2.0 * torch.pi * values[:, None] * frequencies
        return torch.cat([phase.sin(), phase.cos()], dim=-1).numpy()

    id_table = np.zeros((TABLE_SIDE, TABLE_SIDE), np.float32)
    id_table[:COORDINATE_COUNT, :COORDINATE_COUNT] = ids.numpy() - shift
    return {
        "coordinate_bins": np.arange(TABLE_SIDE, dtype=np.float32)[None, :],
        "coordinate_embeddings": np.pad(encode(coordinates), ((0, TABLE_SIDE-COORDINATE_COUNT), (0, 0))),
        "size_bins": np.arange(-shift, size_values.numel() + padding - shift, dtype=np.float32)[None, :],
        "size_ids": id_table,
        "size_embeddings": np.pad(encode(size_values), ((0, padding), (0, 0))),
    }


def rewrite(model):
    graph = model.graph
    tensors = position_tables()
    projection = next(node for node in graph.node if node.name == PROJECTION)
    assert projection.input[0] == FOURIER_OUTPUT
    assert {a.name: helper.get_attribute_value(a) for a in projection.attribute} == {
        "alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1,
    }
    initializers = {value.name: value for value in graph.initializer}
    weight = numpy_helper.to_array(initializers[projection.input[1]])
    assert weight.shape == (192, 256)
    coordinate_embeddings = tensors.pop("coordinate_embeddings")
    size_embeddings = tensors.pop("size_embeddings")
    for index, block in enumerate(np.split(weight, 4, axis=1)):
        embeddings = coordinate_embeddings if index < 2 else size_embeddings
        tensors[f"projected_{index}"] = (embeddings @ block.T).T.copy()
    tensors["size_ids"] = tensors["size_ids"].T.copy()
    tensors.update(scale=np.float32(1000), half=np.float32(0.5), one=np.float32(1),
                   two=np.float32(2), split=np.ones(4, np.int64), last_axis=np.array([1], np.int64))
    prefix = BOX_PREFIX + "tables/"
    for name, tensor in tensors.items():
        graph.initializer.append(numpy_helper.from_array(np.asarray(tensor), prefix + name))

    new = []

    def op(kind, inputs, suffix, **attrs):
        out = prefix + suffix
        new.append(helper.make_node(kind, inputs, [out], name=out, **attrs))
        return out

    def select(value, bins, name):
        diff = op("Sub", [value, prefix + bins], name + "_diff")
        abs_diff = op("Abs", [diff], name + "_abs")
        slope = op("Mul", [abs_diff, prefix + "two"], name + "_slope")
        edge = op("Sub", [slope, prefix + "half"], name + "_edge")
        ramp = op("Relu", [edge], name + "_ramp")
        mask = op("Sub", [prefix + "one", ramp], name + "_mask")
        return op("Relu", [mask], name)

    scaled = op("Mul", ["box", prefix + "scale"], "scaled_box")
    coords = [prefix + name for name in ("x1", "y1", "x2", "y2")]
    new.append(helper.make_node("Split", [scaled, prefix + "split"], coords, name=prefix + "split_box", axis=1))
    x1, y1, x2, y2 = [select(v, "coordinate_bins", v.rsplit("/", 1)[1] + "_selection") for v in coords]

    def encode_size(start, end, tag):
        row = op("Gemm", [start, prefix + "size_ids"], tag + "_row", transB=1)
        selected = op("Mul", [row, end], tag + "_selected")
        value_id = op("ReduceSum", [selected, prefix + "last_axis"], tag + "_id", keepdims=1)
        return select(value_id, "size_bins", tag + "_selection")

    selections = (x1, y1, encode_size(x1, x2, "width"), encode_size(y1, y2, "height"))
    embeds = [op("Gemm", [value, prefix + f"projected_{i}"], f"embedding_{i}", transB=1)
              for i, value in enumerate(selections)]
    xy = op("Add", embeds[:2], "position")
    wh = op("Add", embeds[2:], "size")
    combined = op("Add", [xy, wh], "combined")
    new.append(helper.make_node("Add", [combined, projection.input[2]], projection.output,
                                name=prefix + "output"))

    # Some exported constants have consumers outside the Fourier subgraph.
    nodes = []
    hits = 0
    for node in graph.node:
        if node.name == PROJECTION:
            nodes.extend(new)
            hits += 1
        elif not node.name.startswith(BOX_PREFIX) or node.op_type == "Constant" or "/mlp/" in node.name:
            nodes.append(node)
    assert hits == 1
    del graph.node[:]
    graph.node.extend(nodes)
    present = {name for node in graph.node for name in node.input}
    values = [value for value in graph.value_info if value.name in present]
    del graph.value_info[:]
    graph.value_info.extend(values)
    updated = onnx.shape_inference.infer_shapes(model)
    inputs = [x.name for x in updated.graph.input]
    return onnx.utils.Extractor(updated).extract_model(inputs, ["alpha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    updated = rewrite(onnx.load(args.source))
    onnx.checker.check_model(updated)
    onnx.save(updated, args.target)
