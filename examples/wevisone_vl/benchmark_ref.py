"""Compare a compiled pixel REF with the FP32 reference and time R1 requests."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import py_rrt_engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--cpu-prefix", type=Path)
    parser.add_argument("--cases", type=int, default=2)
    args = parser.parse_args()
    if args.cases < 2:
        parser.error("--cases must be at least 2")
    manifest = json.loads((args.bundle / "compile.json").read_text())
    names = [x["name"] for x in manifest["inputs"]]
    prefix = None
    prefix_path = args.cpu_prefix or args.bundle / "box-encoder.onnx"
    if args.cpu_prefix is not None or prefix_path.is_file():
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 8 if args.cpu_prefix else 1
        prefix = ort.InferenceSession(str(prefix_path), options, providers=["CPUExecutionProvider"])
        prefix_inputs = [x.name for x in prefix.get_inputs()]
        prefix_outputs = [x.name for x in prefix.get_outputs()]
        assert set(prefix_outputs) <= set(names)
        sample_names = set(prefix_inputs) | (set(names) - set(prefix_outputs))
    else:
        sample_names = names
    samples = []
    for index in range(args.cases):
        with np.load(args.samples / f"inputs-{index}.npz") as array:
            inputs = {name: np.ascontiguousarray(array[name]) for name in sample_names}
        samples.append((inputs, np.load(args.samples / f"alpha-cpu-{index}.npy")))

    engine = py_rrt_engine.RhinoInferenceEngine()
    started = perf_counter()
    assert engine.init(str(args.bundle / "model.ref"), str(args.bundle / "model.json"))
    init_s = perf_counter() - started

    def process(inputs):
        start = perf_counter()
        if prefix is not None:
            results = prefix.run(prefix_outputs, {name: inputs[name] for name in prefix_inputs})
            inputs = {**inputs, **dict(zip(prefix_outputs, results))}
        dev_start = perf_counter()
        assert engine.process([inputs[name] for name in names]) == 0
        dev_end = perf_counter()
        result = np.array(engine.get_output(0), dtype=np.float32, copy=True)
        end = perf_counter()
        return result, (1000 * (dev_end-dev_start), 1000 * (end-start), 1000 * (dev_start-start))

    timing = []
    comparisons = []
    outputs = []
    try:
        for index, (inputs, reference) in enumerate(samples):
            result, _ = process(inputs)
            assert result.shape == reference.shape, (result.shape, reference.shape)
            outputs.append(result)
            finite = np.isfinite(result)
            record = {"sample": index, "finite_fraction": float(finite.mean())}
            if not finite.all():
                comparisons.append(record)
                continue
            diff = np.abs(result-reference)
            mask, ref_mask = result >= 0.5, reference >= 0.5
            union = (mask | ref_mask).sum()
            comparisons.append({**record, "alpha_mae": float(diff.mean()),
                                "alpha_max_abs": float(diff.max()),
                                "mask_iou_at_0_5": float((mask & ref_mask).sum()/union) if union else None,
                                "mask_mismatch_pixels": int((mask != ref_mask).sum()),
                                "reference_foreground_pixels": int(ref_mask.sum()),
                                "output_min": float(result.min()), "output_max": float(result.max())})
        repeat_output_exact = True
        for index in range(2 + 5):
            sample_index = index % len(samples)
            result, elapsed = process(samples[sample_index][0])
            repeat_output_exact &= np.array_equal(result, outputs[sample_index], equal_nan=True)
            if index >= 2:
                timing.append(elapsed)
    finally:
        if hasattr(engine, "cleanup"):
            engine.cleanup()
    report = {"ref_sha256": manifest["ref_sha256"], "init_s": init_s,
              "cpu_prefix": str(prefix_path) if prefix is not None else None,
              "process_ms": [x[0] for x in timing],
              "request_ms": [x[1] for x in timing],
              "process_median_ms": median(x[0] for x in timing),
              "request_median_ms": median(x[1] for x in timing),
              "repeat_output_exact": repeat_output_exact,
              "different_inputs_changed_output": any(
                  not np.array_equal(outputs[0], output, equal_nan=True) for output in outputs[1:]),
              "comparisons": comparisons}
    if prefix is not None:
        report["cpu_prefix_median_ms"] = median(x[2] for x in timing)
    filename = "benchmark-split.json" if args.cpu_prefix else "benchmark.json"
    (args.bundle / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
