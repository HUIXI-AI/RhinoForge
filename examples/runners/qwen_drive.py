"""Run and time one released Qwen-Drive planner scene or BEV frame."""
import argparse
import gc
import json
import math
import shutil
import subprocess
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.common.results import latency_timing


_BEV_FULL_REF = Path("bev-whole-reductions-o2-20261218rc1.ref")


class _ResidentRefExecutor:
    def __init__(self):
        from py_rrt_engine import RHINO_DTYPE_F32, RhinoInferenceEngine

        self.engines = {}
        self.engine_type = RhinoInferenceEngine
        self.float32 = RHINO_DTYPE_F32
        self.load_ms = 0.0

    def run(self, ref, arrays, output_shapes):
        import numpy as np

        half_inputs = (hasattr(self.engine_type, "process_fp16")
                       and all(a.dtype == np.float16 for a in arrays))
        if ref not in self.engines:
            start = perf_counter()
            engine = self.engine_type()
            self.engines[ref] = engine
            if not engine.init(str(ref)):
                raise RuntimeError(f"failed to load {ref}")
            expected = [(tuple(info.shape), info.dtype, info.mem_size) for info in engine.input_infos]
            if len(arrays) == 9:
                from py_rrt_engine import RHINO_DTYPE_F16, RHINO_DTYPE_I32
                from examples.runners.qwen_drive_geometry import INPUT_NAMES

                if (tuple(info.name for info in engine.input_infos) != INPUT_NAMES
                        or tuple(engine.get_output_info(i).name for i in range(engine.output_num))
                        != ("cls", "bbox", "occ", "map")):
                    raise ValueError(f"{ref.name} does not match the dynamic BEV tensor order")
                types = {"float16": RHINO_DTYPE_F16, "int32": RHINO_DTYPE_I32, "float32": self.float32}
                actual = [(a.shape, types.get(a.dtype.name), a.nbytes) for a in arrays]
            else:
                actual = [(a.shape, self.float32, a.size * 4 if half_inputs else a.nbytes) for a in arrays]
            if expected != actual:
                raise ValueError(f"{ref.name} input tensors do not match its compiled profile")
            if engine.output_num != len(output_shapes):
                raise ValueError(f"{ref.name} output count does not match its compiled profile")
            for i, shape in enumerate(output_shapes):
                info = engine.get_output_info(i)
                size = math.prod(shape)
                if (info.dtype != self.float32 or math.prod(info.shape) != size
                        or info.mem_size != size * 4):
                    raise ValueError(f"{ref.name} output {i} does not match its compiled profile")
            self.load_ms += (perf_counter() - start) * 1000
        engine = self.engines[ref]
        if half_inputs:
            status = engine.process_fp16(arrays)
        else:
            status = engine.process(arrays)
        if status != 0:
            raise RuntimeError(f"{ref.name} failed during resident execution")
        outputs = [engine.get_output(i).reshape(shape) for i, shape in enumerate(output_shapes)]
        if any(not np.isfinite(output).all() for output in outputs):
            raise ValueError(f"{ref.name} produced nonfinite values")
        return outputs

    def close(self):
        for engine in self.engines.values():
            engine.cleanup()
        self.engines.clear()


def _run_ref(executor, ref, inputs, output_shape):
    import numpy as np
    import torch

    arrays = [tensor.detach().cpu().float().contiguous().numpy() for tensor in inputs]
    if isinstance(executor, _ResidentRefExecutor):
        output, = executor.run(ref, arrays, (output_shape,))
    else:
        output = _run_ref_cli(executor, ref, arrays, output_shape)
        if not np.isfinite(output).all():
            raise ValueError(f"{ref.name} produced nonfinite values")
    return torch.from_numpy(output)


def _run_ref_cli(executor, ref, arrays, output_shape):
    import numpy as np

    with TemporaryDirectory(prefix="qwen-drive-ref-") as work:
        directory = Path(work)
        files = []
        for index, array in enumerate(arrays):
            path = directory / f"{index}.bin"
            array.tofile(path)
            files.append(path.name)
        result = subprocess.run(
            [executor, "-f", str(ref), "-i", ",".join(files), "-o", work],
            cwd=work, capture_output=True, text=True, timeout=120, check=False,
        )
        if result.returncode:
            raise RuntimeError(f"{ref.name} failed: {result.stdout}\n{result.stderr}")
        return np.fromfile(directory / "output.bin", dtype=np.float32).reshape(output_shape)


def _bev_ref_head(executor, ref, geometry=None):
    import torch

    names = ("all_cls_scores", "all_bbox_preds", "occ_pred", "seg_preds")
    shapes = ((6, 1, 900, 7), (6, 1, 900, 10), (1, 200, 200, 16, 10), (1, 6, 200, 400))

    def forward(vit, llm, metadata):
        arrays = [tensor.detach().contiguous().numpy() for tensor in (vit, llm)]
        if geometry is not None:
            arrays.extend(geometry(metadata[0]))
        outputs = executor.run(ref, arrays, shapes)
        for name, output in zip(names, outputs):
            if not output.any():
                raise RuntimeError(f"{ref.name} returned all-zero {name}")
        return dict(zip(names, map(torch.from_numpy, outputs)))

    forward._drive_half_inputs = geometry is not None or hasattr(executor.engine_type, "process_fp16")
    return forward


def _use_coarse_bev_grid(model, stride=4):
    import torch

    view, head = model.view_trans, model.head
    if tuple(view.voxel_shape) != (200, 200, 16) or (head.bev_h, head.bev_w) != (200, 200):
        raise ValueError("The coarse BEV experiment requires the released 200x200 grid")

    size = 200 // stride
    center = slice(stride // 2, None, stride)
    view.voxel_shape = (size, size, 16)
    dx, dy, dz = view.voxel_size
    view.voxel_size = (dx * stride, dy * stride, dz)
    encode = view.feat_encoding
    view.feat_encoding = lambda volume: encode(volume / stride**2)
    weight = head.bev_embedding.weight.detach().reshape(200, 200, -1)[center, center]
    head.bev_embedding = torch.nn.Embedding.from_pretrained(weight.flatten(0, 1).contiguous())
    for name in ("row_embed", "col_embed"):
        weight = getattr(head.positional_encoding, name).weight.detach()[center]
        setattr(head.positional_encoding, name, torch.nn.Embedding.from_pretrained(weight.contiguous()))
    head.bev_h = head.bev_w = size

    transformer = head.transformer
    adapt = transformer._adapt_volume_for_occ
    project = transformer.uvtr_occ_proj

    def project_and_adapt(volume, *args, **kwargs):
        # A pointwise projection commutes with the clamped trilinear resampling.
        if volume.shape[1] == transformer.embed_dims:
            volume = project(volume)
        return adapt(volume, *args, **kwargs)

    transformer._adapt_volume_for_occ = project_and_adapt
    transformer.uvtr_occ_proj = torch.nn.Identity()


def _use_half_resolution_occupancy(transformer):
    import torch

    # Match the 100x100 REF decoder: resize class scores before selecting labels.
    for name in ("occ_voxel_size", "nuplan_occ_voxel_size"):
        x, y, z = getattr(transformer, name)
        setattr(transformer, name, (2 * x, 2 * y, z))

    def restore_grid(_module, _inputs, scores):
        batch, width, height, depth, classes = scores.shape
        planes = scores.permute(0, 3, 4, 1, 2).reshape(batch, depth * classes, width, height)
        planes = torch.nn.functional.interpolate(planes, scale_factor=2, mode="bilinear", align_corners=False)
        return planes.reshape(batch, depth, classes, 2 * width, 2 * height).permute(0, 3, 4, 1, 2)

    transformer.occ_pred_head.register_forward_hook(restore_grid)


def _limit_planner_image_pixels(scene, processor, budget):
    from qwen_drive.scene import smart_resize

    if budget < processor.min_pixels:
        raise ValueError(f"Planner image budget requires at least {processor.min_pixels} pixels")
    views = {}
    for name, frames in scene.views.items():
        resized = []
        for frame in frames:
            if frame.target_size is None:
                image = frame.load()
                frame = replace(frame, image=image, target_size=image.size)
            width, height = frame.target_size
            height, width = smart_resize(height, width, processor.factor, processor.min_pixels, budget)
            if not processor.min_pixels <= height * width <= budget:
                raise ValueError(f"Planner image budget is too small for camera {name}")
            resized.append(replace(frame, target_size=(width, height)))
        views[name] = resized
    return replace(scene, views=views)


def _camera_inputs(processor, scene, *, reasoning=None):
    """Keep official bicubic resizing, then normalize and patch all cameras together."""
    from copy import copy
    from functools import partial

    import torch

    def process(owner):
        return owner(scene) if reasoning is None else owner(scene, with_reasoning=reasoning)

    if (not hasattr(torch.ops.rpu, "qwen_drive_patchify")
            or (processor.patch_size, processor.merge_size, processor.temporal_patch_size) != (16, 2, 2)):
        return process(processor)

    from torchvision.transforms import InterpolationMode, functional as TF

    def planes(image, size):
        if reasoning is None:
            from qwen_drive_perception.dataset import smart_resize

            image = TF.resize(image, list(reversed(size)), interpolation=InterpolationMode.BICUBIC)
            height, width = smart_resize(image.height, image.width, processor.factor)
        else:
            from qwen_drive.scene import smart_resize

            frame = image
            image = frame.load()
            if frame.target_size is not None:
                image = TF.resize(image, list(reversed(frame.target_size)), interpolation=InterpolationMode.BICUBIC)
                size = processor.grid_pixel_limit
            height, width = smart_resize(image.height, image.width, processor.factor, processor.min_pixels, size)
        image = TF.resize(image, [height, width], interpolation=InterpolationMode.BICUBIC)
        return TF.pil_to_tensor(image).flatten(), (height // 16, width // 16)

    compact = copy(processor)
    compact._patchify = planes
    if reasoning is None:
        from concurrent.futures import ThreadPoolExecutor

        # Camera calibration also reads each image for its original dimensions.
        scene = copy(scene)
        def prepare(cam):
            image = scene.image(cam)
            return image, planes(image, processor.image_size)

        with ThreadPoolExecutor(max_workers=4) as workers:
            prepared = dict(zip(scene.cam_order, workers.map(prepare, scene.cam_order)))
        by_image = {id(image): data for image, data in prepared.values()}
        scene.image = lambda cam: prepared[cam][0]
        compact._patchify = lambda image, size: by_image[id(image)]
    else:
        from rpu_backend.api.qwen_drive import _encode_planner_images

        compact.encode_images = partial(_encode_planner_images, compact)
    result = process(compact)
    inputs = result[0] if reasoning is None else result
    grid = inputs["image_grid_thw"][:, 1:].flatten().tolist()
    if len(grid) > 24 or max(grid) > 64:
        return process(processor)
    inputs["pixel_values"] = torch.ops.rpu.qwen_drive_patchify(
        inputs["pixel_values"].to("rpu", dtype=torch.float16), grid)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--demo-root", type=Path, required=True,
                        help="data/demo from the released Qwen-Drive source")
    parser.add_argument("--task", choices=("bev", "direct", "reasoning"), required=True)
    parser.add_argument("--backbone", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--vlm-w8a16", action="store_true",
                        help="pack VLM block projections in W8A16 at load time")
    parser.add_argument("--planner", choices=("planner-sft", "planner-rl"), default="planner-sft")
    parser.add_argument("--planner-steps", type=int, help="override the checkpoint's flow steps for an experiment")
    parser.add_argument("--planner-image-pixels", type=int,
                        help="experimental per-image pixel budget for Direct Planner")
    parser.add_argument("--planner-projection-attention", choices=("cpu", "rpu", "rpu-resident", "rpu-full"),
                        help="Planner backend, defaults to the backbone backend for planning tasks")
    parser.add_argument("--frame", help="directory name under data/demo/perception")
    parser.add_argument("--bev-voxel-convolutions", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--bev-deformable-sampling", choices=("cpu", "rpu"), default="cpu")
    parser.add_argument("--bev-coarse-grid", type=int, nargs="?", const=50, choices=(50, 100),
                        help="experimental BEV grid (50 by default, 100 also halves the occupancy grid)")
    whole = parser.add_mutually_exclusive_group()
    whole.add_argument("--bev-dynamic-ref", type=Path,
                       help="eight-camera BEV REF with per-calibration geometry inputs")
    whole.add_argument("--bev-full-ref", type=Path, nargs="?", const=_BEV_FULL_REF,
                       help=f"single BEV head for the fixed eight-camera demo (default file: {_BEV_FULL_REF})")
    parser.add_argument("--bev-adaptor-ref", type=Path, help="compiled eight-camera BEV feature pyramid")
    parser.add_argument("--bev-voxel-encoder-ref", type=Path, help="compiled BEV voxel encoder for the 200x200 grid")
    parser.add_argument("--bev-map-ref", type=Path, help="compiled BEV map decoder for the released profile")
    occupancy = parser.add_mutually_exclusive_group()
    occupancy.add_argument("--bev-occ-ref", type=Path, help="compiled classifier for 640000 occupancy voxels")
    occupancy.add_argument("--bev-occ-decoder-ref", type=Path,
                           help="compiled occupancy volume refinement and classification")
    parser.add_argument("--ref-resident", action="store_true",
                        help="keep compiled task modules loaded via py_rrt_engine")
    parser.add_argument("--ref-executor", default="rhino-execute")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.planner_projection_attention is None:
        args.planner_projection_attention = "cpu" if args.task == "bev" else args.backbone
    if args.warmup < 0 or args.runs < 1 or args.threads < 1:
        parser.error("warmup must be nonnegative, runs and threads must be positive")
    if args.task == "direct" and args.planner == "planner-rl":
        parser.error("the official RL planner is configured for reasoning")
    if args.vlm_w8a16 and (args.backbone != "rpu" or (
        args.task == "reasoning" and args.planner_projection_attention not in ("rpu-resident", "rpu-full")
    )):
        parser.error("--vlm-w8a16 requires an RPU backbone and rpu-resident or rpu-full for reasoning")
    if "rpu" in (args.bev_voxel_convolutions, args.bev_deformable_sampling) and args.task != "bev":
        parser.error("RPU BEV head operators require --task bev")
    if args.planner_projection_attention != "cpu" and args.task == "bev":
        parser.error("--planner-projection-attention requires direct or reasoning for RPU execution")
    if args.planner_projection_attention in ("rpu-resident", "rpu-full") and args.backbone != "rpu":
        parser.error("Resident Planner modes require --backbone rpu")
    if args.planner_projection_attention == "rpu-full" and args.planner != "planner-sft":
        parser.error("The full-device Planner requires the planner-sft weights")
    occupancy_path = args.bev_occ_decoder_ref or args.bev_occ_ref
    bev_components = (args.bev_map_ref, occupancy_path, args.bev_adaptor_ref, args.bev_voxel_encoder_ref)
    full_ref = args.bev_dynamic_ref or args.bev_full_ref
    if args.bev_dynamic_ref and args.backbone != "rpu":
        parser.error("--bev-dynamic-ref requires --backbone rpu")
    if (full_ref or any(bev_components)) and args.task != "bev":
        parser.error("BEV refs require --task bev")
    if (full_ref or args.bev_adaptor_ref or args.bev_voxel_encoder_ref) and not args.ref_resident:
        parser.error("BEV full, adaptor and voxel encoder refs require --ref-resident")
    if full_ref and (any(bev_components) or args.bev_coarse_grid
                     or "rpu" in (args.bev_voxel_convolutions, args.bev_deformable_sampling)):
        parser.error("A whole BEV REF requires its own compiled BEV modules")
    if args.bev_full_ref:
        # The exporter embeds the demo's camera projection and visibility tables.
        if args.frame != "4d0d1ccbb1035a90":
            parser.error("--bev-full-ref requires --frame 4d0d1ccbb1035a90")
        frame_dir = args.demo_root / "perception" / args.frame
        for name, digest in (
            ("frame.json", "691da2c212f9c79479daa137c5186dacc209cd9a34f38266cfc4418c8fc913cf"),
            ("calib.npz", "3c1a6269fcbd5f4542b79e362d9eca6097a841f4288e3527e6beb5435e5a4ecc"),
        ):
            path = frame_dir / name
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
                parser.error(f"--bev-full-ref requires the released eight-camera {name}")
    if args.bev_voxel_encoder_ref and args.bev_coarse_grid:
        parser.error("--bev-voxel-encoder-ref requires the original 200x200 grid")
    if args.bev_coarse_grid == 100 and occupancy_path:
        parser.error("the 100x100 occupancy grid requires the native occupancy decoder")
    if args.bev_coarse_grid and args.task != "bev":
        parser.error("--bev-coarse-grid requires --task bev")
    if args.planner_steps is not None and (args.task == "bev" or args.planner_steps < 1):
        parser.error("--planner-steps requires a Planner task and a positive count")
    if args.planner_image_pixels is not None and (args.task != "direct" or args.planner_image_pixels < 1):
        parser.error("--planner-image-pixels requires Direct Planner and a positive budget")
    ref = args.bev_map_ref
    for path in (ref, occupancy_path, args.bev_adaptor_ref, args.bev_voxel_encoder_ref, full_ref):
        if path and not path.is_file():
            parser.error(f"ref file does not exist: {path}")
    ref = ref.resolve() if ref else None
    occ_ref = occupancy_path.resolve() if occupancy_path else None
    adaptor_ref = args.bev_adaptor_ref.resolve() if args.bev_adaptor_ref else None
    voxel_ref = args.bev_voxel_encoder_ref.resolve() if args.bev_voxel_encoder_ref else None
    full_ref = full_ref.resolve() if full_ref else None
    resident_ref = occ_ref or adaptor_ref or voxel_ref or full_ref
    use_ref = ref or resident_ref
    if args.ref_resident and not resident_ref:
        parser.error("--ref-resident requires a compiled task module other than the BEV map")
    cli_executor = None
    if args.bev_map_ref or (use_ref and not args.ref_resident):
        cli_executor = shutil.which(args.ref_executor)
        if cli_executor is None:
            parser.error("--ref-executor must name an executable")
        cli_executor = str(Path(cli_executor).resolve())
    executor = cli_executor
    if args.ref_resident:
        try:
            executor = _ResidentRefExecutor()
        except ImportError as error:
            parser.error(f"--ref-resident requires a compatible py_rrt_engine: {error}")
    import numpy as np
    import torch
    from examples.common.measurement import _close
    from transformers import AutoTokenizer
    from rpu_backend.api.qwen_drive import (
        extract_bev_features, infer_bev_features, load_backbone, load_bev_head, load_planner,
    )

    torch.set_num_threads(args.threads)
    max_seq_len = 8192
    if args.task == "reasoning" and args.backbone == "rpu" and args.planner_projection_attention != "cpu":
        from rpu_backend.graph import GraphRuntimePolicy

        # Vision, prefill and decode stay live alongside Planner attention and projection.
        if not GraphRuntimePolicy.from_environment(graph_arena_count=5).prepare_arenas():
            raise RuntimeError("Qwen-Drive reasoning requires RPU graph arenas before weight upload")
    backbone = load_backbone(args.checkpoint, args.backbone, max_seq_len,
                             vlm_w8a16=args.vlm_w8a16)
    planner = None
    geometry_worker = None
    prepare_inputs = None
    stage_timings = []
    try:
        if args.task == "bev":
            from qwen_drive_perception.dataset import PerceptionFrame, PerceptionProcessor
            from rpu_backend.api import Qwen3_5Cache

            root = args.demo_root / "perception"
            frame_path = root / args.frame if args.frame else next(
                p for p in sorted(root.iterdir()) if (p / "frame.json").is_file())
            frame = PerceptionFrame(frame_path)
            tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
            processor = PerceptionProcessor(tokenizer)
            if args.backbone == "rpu":
                text = backbone.model.language_model._rpu_qwen3_5
                torch.ops.rpu.qwen3_5_set_fast_replay(text.handle, True)
            cache = (Qwen3_5Cache.from_model(backbone, max_seq_len)
                     if args.backbone == "rpu" else None)
            feature_times, head_times = [], []

            def backbone_features(inputs, metadata):
                start = perf_counter()
                features = extract_bev_features(
                    backbone, inputs, metadata, cache=cache,
                    keep_half=bool(args.bev_dynamic_ref or (
                        args.bev_full_ref and hasattr(executor.engine_type, "process_fp16"))),
                )
                feature_times.append((perf_counter() - start) * 1000)
                return features

            if not args.bev_dynamic_ref:
                inputs, metadata = (_camera_inputs(processor, frame) if args.backbone == "rpu"
                                    else processor(frame))
                for _ in range(args.warmup + args.runs):
                    vit, llm = backbone_features(inputs, metadata)
                if args.backbone == "rpu":
                    _close(backbone, "qwen3_5_vision")
                backbone = cache = None
                gc.collect()
                if args.backbone == "rpu":
                    torch.rpu.empty_cache()
            head = load_bev_head(args.checkpoint, voxel_convolutions=args.bev_voxel_convolutions,
                                 deformable_sampling=args.bev_deformable_sampling)
            if args.bev_coarse_grid:
                _use_coarse_bev_grid(head.bev_modeling, stride=200 // args.bev_coarse_grid)
                if args.bev_coarse_grid == 100:
                    _use_half_resolution_occupancy(head.bev_modeling.head.transformer)
                    if args.bev_voxel_convolutions == "rpu" and not adaptor_ref:
                        from rpu_backend.api.qwen_drive_bev import prepare_bev_upsampling

                        prepare_bev_upsampling(head.bev_modeling)

            if full_ref:
                tables = None
                if args.bev_dynamic_ref:
                    from concurrent.futures import ThreadPoolExecutor
                    from examples.runners.qwen_drive_geometry import geometry_inputs

                    geometry_worker = ThreadPoolExecutor(max_workers=1)
                    geometry = geometry_inputs(head.bev_modeling)
                    geometry_ms = None
                    pending = None

                    def prepare_tables(meta):
                        nonlocal geometry_ms
                        start = perf_counter()
                        arrays = geometry(meta)
                        if geometry_ms is None:
                            geometry_ms = (perf_counter() - start) * 1000
                        return arrays

                    def prepare_inputs():
                        nonlocal metadata, pending
                        prepared, metadata = _camera_inputs(processor, PerceptionFrame(frame_path))
                        pending = geometry_worker.submit(prepare_tables, metadata)
                        return prepared

                    def tables(_meta):
                        return pending.result()
                head.bev_modeling.forward = _bev_ref_head(executor, full_ref, tables)
            if adaptor_ref:
                def adapt_bev(features):
                    if tuple(features.shape) != (8, 2560, 16, 28):
                        raise ValueError("BEV adaptor ref requires eight 16x28 camera grids")
                    grid = features.permute(0, 2, 3, 1).detach().contiguous().numpy()
                    shapes = [(8, 256, 64 >> level, 112 >> level) for level in range(4)]
                    return [torch.from_numpy(array) for array in executor.run(adaptor_ref, [grid], shapes)]

                head.bev_modeling.adaptor.forward = adapt_bev
            if voxel_ref:
                def encode_voxels(volume):
                    shape = (1, 256, 16, 200, 200)
                    if tuple(volume.shape) != shape:
                        raise ValueError("BEV voxel encoder ref requires [1, 256, 16, 200, 200] input")
                    return _run_ref(executor, voxel_ref, (volume,), shape)

                head.bev_modeling.view_trans.feat_encoding = encode_voxels
            if args.bev_map_ref:
                def decode_map(features):
                    if tuple(features.shape) != (1, 256, 200, 400):
                        raise ValueError("BEV map ref requires [1, 256, 200, 400] features")
                    return _run_ref(cli_executor, ref, (features,), (1, 6, 200, 400))

                head.bev_modeling.head.seg_decoder.forward = decode_map
            if args.bev_occ_decoder_ref:
                def decode_occupancy(volume):
                    if tuple(volume.shape) != (1, 16, 16, 200, 200):
                        raise ValueError("BEV occupancy decoder ref requires [1, 16, 16, 200, 200]")
                    logits = _run_ref(executor, occ_ref, (volume,), (1, 200, 200, 16, 10))
                    return logits.permute(0, 4, 3, 2, 1)

                transformer = head.bev_modeling.head.transformer
                transformer.occ_decoder.forward = decode_occupancy
                transformer.occ_pred_head = torch.nn.Identity()
            elif occ_ref:
                def classify_occupancy(features):
                    if tuple(features.shape) != (1, 200, 200, 16, 32):
                        raise ValueError("BEV occupancy ref requires [1, 200, 200, 16, 32] features")
                    shape = (1, 200, 200, 16, 10)
                    return _run_ref(executor, occ_ref, (features.reshape(1, -1, 32),), shape)

                head.bev_modeling.head.transformer.occ_pred_head.forward = classify_occupancy

            def infer():
                features = backbone_features(inputs, metadata) if args.bev_dynamic_ref else (vit, llm)
                start = perf_counter()
                result = infer_bev_features(head, *features, metadata)
                head_times.append((perf_counter() - start) * 1000)
                return result

            sample = frame.token
        else:
            from qwen_drive import InferenceMode
            from qwen_drive.benchmarks import read_scene_file
            from qwen_drive.images import ImageArchive

            if args.planner_projection_attention == "rpu-resident":
                text = backbone.model.language_model._rpu_qwen3_5
                torch.ops.rpu.qwen3_5_set_fast_replay(text.handle, True)
            planner = load_planner(args.checkpoint, args.planner, backbone=backbone,
                                   backbone_device=args.backbone, max_seq_len=max_seq_len,
                                   projection_attention_device=args.planner_projection_attention)
            image_source = (
                {"image_root": args.demo_root}
                if (args.demo_root / "frames").is_dir()
                else {"image_archive": ImageArchive.open(args.demo_root / "frames.parquet")}
            )
            scene = next(read_scene_file(args.demo_root / "planning_scenes.jsonl", **image_source))
            mode = (InferenceMode.REASONING_PLANNING if args.task == "reasoning"
                    else InferenceMode.DIRECT_PLANNING)
            processor = planner.processor

            def prepare_inputs():
                driving_scene = scene.scene
                if args.planner_image_pixels is not None:
                    driving_scene = _limit_planner_image_pixels(
                        driving_scene, processor, args.planner_image_pixels)
                if args.backbone == "rpu":
                    return _camera_inputs(processor, driving_scene, reasoning=args.task == "reasoning")
                return processor(driving_scene, with_reasoning=args.task == "reasoning")

            planner_head_times = []
            plan_from_cache = planner._plan_from_cache

            def timed_plan_from_cache(scene_cache, *plan_args, **plan_kwargs):
                start = perf_counter()
                trajectory = plan_from_cache(scene_cache, *plan_args, **plan_kwargs)
                planner_head_times.append((perf_counter() - start) * 1000)
                return trajectory

            planner._plan_from_cache = timed_plan_from_cache

            def infer():
                output = planner.plan_from_inputs(inputs, mode=mode, num_steps=args.planner_steps)
                return {"trajectories": output.trajectories, "reasoning": output.reasoning or ""}

            sample = scene.token

        times = []
        complete_times = []
        preprocessing_times = []
        for index in range(args.warmup + args.runs):
            begin = perf_counter()
            if prepare_inputs is not None:
                inputs = prepare_inputs()
            start = perf_counter()
            with torch.inference_mode():
                output = infer()
            end = perf_counter()
            if any(not np.isfinite(value).all() for value in output.values()
                   if isinstance(value, np.ndarray)):
                raise ValueError(f"{args.task} output contains NaN or Inf")
            if index >= args.warmup:
                times.append((end - start) * 1000)
                if prepare_inputs is not None:
                    preprocessing_times.append((start - begin) * 1000)
                    complete_times.append((end - begin) * 1000)
        if args.task == "bev":
            stage_timings = latency_timing(feature_times[args.warmup:], "prepared cameras through backbone",
                                          metric="backbone_latency")
            stage_timings.extend(latency_timing(head_times[args.warmup:], "camera features through BEV head",
                                                metric="head_latency"))
            if args.bev_dynamic_ref:
                stage_timings.extend(latency_timing(preprocessing_times, "raw cameras through preprocessing",
                                                    metric="preprocessing_latency"))
                stage_timings.extend(latency_timing(complete_times, "raw cameras through BEV outputs",
                                                    metric="end_to_end_latency"))
        else:
            stage_timings = latency_timing(times, "prepared input through Planner task head")
        report = {
            "task": args.task, "sample": sample, "backbone": args.backbone,
            "head": ("rpu" if args.planner_projection_attention == "rpu-full" else
                     "cpu+rpu" if use_ref or args.planner_projection_attention == "rpu-resident"
                     or "rpu" in (args.bev_voxel_convolutions,
                                           args.bev_deformable_sampling,
                                           args.planner_projection_attention) else "cpu"),
            "threads": args.threads, "warmup": args.warmup, "input_tokens": inputs["input_ids"].shape[1],
            "timing": stage_timings,
            "shapes": {key: list(value.shape) for key, value in output.items()
                       if isinstance(value, np.ndarray)},
        }
        if args.vlm_w8a16:
            report["vlm_block_precision"] = "w8a16"
        if args.task == "bev":
            if full_ref:
                report["bev_full_ref"] = True
                report["bev_ref_file"] = full_ref.name
                if args.bev_dynamic_ref:
                    report["bev_geometry_ms"] = geometry_ms
                report["bev_grid"] = ([200, 200] if args.bev_dynamic_ref
                                      else [100, 100] if full_ref.name == "bev-fast-100-100-o2-tile0.ref"
                                      else [200, 200])
            else:
                report["bev_grid"] = [head.bev_modeling.head.bev_h, head.bev_modeling.head.bev_w]
                report["voxel_convolutions"] = args.bev_voxel_convolutions
                report["deformable_sampling"] = args.bev_deformable_sampling
            if adaptor_ref:
                report["adaptor"] = "ref"
            if voxel_ref:
                report["voxel_encoder"] = "ref"
            if args.bev_map_ref:
                report["map_decoder"] = "ref"
            if args.bev_occ_decoder_ref or full_ref:
                report["occ_decoder"] = "ref"
            elif occ_ref:
                report["occ_classifier"] = "ref"
        else:
            report["projection_attention"] = args.planner_projection_attention
            report["planner_steps"] = args.planner_steps or planner.config.num_inference_steps
            if args.planner_image_pixels is not None:
                report["planner_image_pixels"] = args.planner_image_pixels
            stage_timings.extend(latency_timing(planner_head_times[args.warmup:],
                                                "prepared scene cache through Planner",
                                                metric="head_latency"))
            stage_timings.extend(latency_timing(preprocessing_times, "raw scene through preprocessing",
                                                metric="preprocessing_latency"))
            stage_timings.extend(latency_timing(complete_times, "raw scene through trajectory output",
                                                metric="end_to_end_latency"))
        if args.ref_resident:
            report["ref_load_ms"] = executor.load_ms
        if args.output is not None:
            np.savez(args.output, **output)
        print(json.dumps(report, ensure_ascii=False))
    finally:
        if geometry_worker is not None:
            geometry_worker.shutdown()
        if planner is not None and args.planner_projection_attention != "cpu":
            planner.planning_expert._rpu_planner_execution.close()
        if isinstance(executor, _ResidentRefExecutor):
            executor.close()
        if args.backbone == "rpu" and backbone is not None:
            _close(backbone, "qwen3_5_vision")


if __name__ == "__main__":
    main()
