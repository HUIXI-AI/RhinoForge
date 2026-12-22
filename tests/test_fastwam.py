"""FastWAM shape, checkpoint, graph and input tests. No device or private assets."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from examples.common.config import config_target, load_config
from examples.runners.fastwam.runner import validate_example_config
from rpu_backend.api import FastWAMConfig, FastWAMPolicy
from rpu_backend.api.fastwam_config import align, cache_shape
from rpu_backend.adapters.fastwam.graph import GraphBank
from rpu_backend.adapters.fastwam.inputs import (
    DatasetStats, assemble_cameras, pack_image, pack_noise, pack_state, prompt_bucket,
)
from rpu_backend.adapters.fastwam.text import TextAssets, TextEncoder, valid_embedding
from rpu_backend.adapters.fastwam.weights import (
    expert_shapes, group_vectors, load_checkpoint, rotary, self_qkv, time_features,
)
from rpu_backend.runtime.registry import get_adapter

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/configs/fastwam"


@pytest.mark.parametrize("name,grid,shape,tokens,tail", [
    ("libero", (2,), (224, 448), 98, 2),
    ("robotwin", (1, 2), (384, 320), 120, 8),
])
def test_entry_without_device(name, grid, shape, tokens, tail):
    path = CONFIGS / name / "w8a16.toml"
    config = load_config(path)
    assert config_target(config) == "fastwam"
    options = dict(config["fastwam"])
    assert options.pop("precision") == "w8a16"
    cfg = FastWAMConfig(**options)
    assert cfg.camera_rows == grid and cfg.padded_size == shape
    assert cfg.video_tokens == tokens and cfg.video_tokens % 16 == tail
    assert cache_shape(cfg.video_tokens + cfg.horizon)[1] == (tokens + cfg.horizon + 15) // 16
    subprocess.run([sys.executable, "-B", "-S", str(ROOT / "examples/run.py"),
                    "--check-config", "--config", str(path)], check=True)


def test_raw_example_schema():
    cfg = load_config(CONFIGS / "robotwin/w8a16.toml")
    inputs = cfg["input"]
    del inputs["observations"]
    inputs.update(images=["a", "b", "c"], state=[1.0] * 14, prompt="lift",
                  text_path="umt5", tokenizer_path="tokenizer")
    validate_example_config(cfg)
    for override in (dict(images=["a"]), dict(state=[0] * 7), dict(state="0" * 14),
                     dict(state=[float("nan")] * 14), dict(prompt=" "), dict(observations=["sample.pt"])):
        with pytest.raises(ValueError):
            validate_example_config({**cfg, "input": {**inputs, **override}})
    with pytest.raises(ValueError):
        validate_example_config({**cfg, "cpu": {"threads": True}})


def test_config_and_policy_import_leave_models_lazy():
    subprocess.run([sys.executable, "-B", "-c",
                    "import sys\n"
                    "from rpu_backend.api import FastWAMConfig, FastWAMPolicy\n"
                    "assert not any(k.startswith('rpu_backend.adapters.fastwam') for k in sys.modules)\n"
                    "assert FastWAMConfig(384, 320, (1, 2), 14, 14).video_tokens == 120"],
                   check=True)


@pytest.mark.parametrize("distribution", ["rhinoforge", "rpu_backend"])
def test_wheel_config_without_source_tree(tmp_path, monkeypatch, distribution):
    from examples.common import config

    relative = "rpu_backend/api/fastwam_config.py"

    def installed(name):
        if name != distribution:
            raise config.metadata.PackageNotFoundError(name)
        return SimpleNamespace(files=[relative], locate_file=lambda path: ROOT / "python" / path)

    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config.metadata, "distribution", installed)
    assert config._backend_leaf_path("api/fastwam_config.py") == ROOT / "python" / relative


def test_release_bundle_keeps_its_own_config_leaf(tmp_path, monkeypatch):
    from examples.common import config

    relative = "rpu_backend/api/fastwam_config.py"
    monkeypatch.setattr(config, "ROOT", tmp_path)

    def installed(name):
        assert name == "rpu_backend"
        return SimpleNamespace(files=[relative], locate_file=lambda path: ROOT / "python" / path)

    monkeypatch.setattr(config.metadata, "distribution", installed)
    assert config._backend_leaf_path("api/fastwam_config.py") == ROOT / "python" / relative


def test_runner_rejects_incomplete_measurement_and_wrong_prompt_window():
    cfg = load_config(CONFIGS / "robotwin/w8a16.toml")
    cfg["input"]["observations"] = ["sample1", "sample2"]
    cfg["run"]["runs"] = 1
    with pytest.raises(ValueError, match="every observation"):
        validate_example_config(cfg)
    cfg["run"]["runs"] = 2
    cfg["fastwam"]["text_length"] = 64
    validate_example_config(cfg)
    cfg["input"].update(text_path="umt5", tokenizer_path="tokenizer")
    with pytest.raises(ValueError, match="text_length"):
        validate_example_config(cfg)


def test_shape_alignment_and_output_width():
    config = FastWAMConfig(279, 337, (2,), 131, 18, horizon=17, steps=4)
    assert config.padded_size == (288, 352)
    assert config.patch_grid == (9, 11)
    assert config.video_tokens == 99
    image = torch.arange(3 * 279 * 337).remainder(79).float().view(3, 279, 337)
    packed = pack_image(config, image)
    assert packed.shape == (144, 176, 32)
    expected = image[:, :2, :2].transpose(1, 2).flatten()
    torch.testing.assert_close(packed[0, 0, :12].float(), expected)
    assert not packed[:, :, 12:].any() and not packed[-1].any() and not packed[:, -1].any()
    state = pack_state(config, None, torch.ones(18), True)
    assert state.shape == (16, 32)
    assert torch.equal(state[0, :18], torch.ones(18)) and not state[:, 18:].any()
    noise = pack_noise(config, None, 42)
    assert noise.shape == (32, 256)
    assert not noise[17:].any() and not noise[:, 131:].any()
    assert torch.equal(noise, pack_noise(config, None, 42))
    assert not torch.equal(noise, pack_noise(config, None, 43))
    with pytest.raises(ValueError):
        pack_noise(config, torch.ones(17, 7), 42)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1e20])
def test_non_finite_half_inputs_are_rejected(bad):
    cfg = FastWAMConfig(65, 67, (1,), 3, 4)
    with pytest.raises(ValueError, match="state"):
        pack_state(cfg, None, torch.full((4,), bad), True)
    with pytest.raises(ValueError, match="image"):
        pack_image(cfg, torch.full((3, 65, 67), bad))
    with pytest.raises(ValueError, match="noise"):
        pack_noise(cfg, torch.full((32, 3), bad), 42)
    with pytest.raises(ValueError, match="embedding"):
        prompt_bucket(torch.full((128, 8), bad).half())


def test_camera_layout_and_count():
    cfg = FastWAMConfig(384, 320, (1, 2), 14, 14)
    views = [torch.full((7, 11, 3), value, dtype=torch.uint8) for value in (0, 64, 255)]
    assembled = assemble_cameras(cfg, views)
    assert assembled.shape == (1, 3, 384, 320)
    assert (assembled[:, :, :256] == -1).all()
    assert (assembled[:, :, 256:, :160] == torch.tensor(64).half() * (2.0 / 255) - 1).all()
    assert (assembled[:, :, 256:, 160:] == 1).all()
    with pytest.raises(ValueError, match="3 FastWAM"):
        assemble_cameras(cfg, views[:2])
    with pytest.raises(ValueError, match="image"):
        pack_image(cfg, torch.zeros(3, 384, 384))


def test_camera_resize_and_packed_pixels_are_exact():
    from concurrent.futures import ThreadPoolExecutor

    cfg = FastWAMConfig(101, 147, (1, 2), 14, 14)
    views = [torch.randint(0, 256, (h, w, 3), dtype=torch.uint8)
             for h, w in [(cfg.row_heights[0], cfg.width), (33, 71), (83, 132)]]
    expected = assemble_cameras(cfg, views)
    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = assemble_cameras(cfg, views, executor=executor)
    assert torch.equal(expected, actual)
    h, w = cfg.padded_size
    image = torch.nn.functional.pad(expected[0], (0, w - cfg.width, 0, h - cfg.height))
    dense = image.reshape(3, h // 2, 2, w // 2, 2).permute(1, 3, 0, 4, 2).flatten(2)
    packed = pack_image(cfg, actual)
    assert torch.equal(dense, packed[..., :12]) and not packed[..., 12:].any()


@pytest.mark.parametrize("kwargs", [
    {"height": 0}, {"width": 0}, {"camera_rows": []}, {"camera_rows": (0, 1)}, {"action_dim": True},
    {"horizon": 0}, {"gripper_index": 14}, {"steps": 0}, {"shift": float("nan")}, {"text_length": 129},
    {"height": 1024, "width": 1024}, {"normalization": "unknown"},
])
def test_profile_guards(kwargs):
    opts = dict(height=384, width=320, camera_rows=(1, 2), action_dim=14, state_dim=14)
    with pytest.raises(ValueError):
        FastWAMConfig(**{**opts, **kwargs})


def test_layout_boundaries():
    for tokens in (1, 16, 17, 98, 120, 144, 196, 256):
        shape = cache_shape(tokens)
        assert shape == (1, align(tokens) // 16, 3, 8, 8, 16, 16)
    standard = FastWAMConfig(384, 320, (1, 2), 14, 14)
    large = FastWAMConfig(512, 512, (2,), 7, 8, horizon=193)
    short = FastWAMConfig(279, 337, (2,), 7, 8, text_length=64)
    for video in (True, False):
        for cfg in (standard, large, short):
            ranges = cfg.layer_ranges(29, video)
            assert [i for begin, end in ranges for i in range(begin, end)] == list(range(29))
        assert len(large.layer_ranges(30, video)) > len(standard.layer_ranges(30, video))
    assert len(short.layer_ranges(30, True)) > len(standard.layer_ranges(30, True))
    context = torch.zeros(128, 32)
    assert prompt_bucket(context) == 16
    for row, expected in [(13, 16), (14, 32), (45, 48), (46, 64), (127, 144)]:
        context[row, 0] = 1
        assert prompt_bucket(context) == expected


def test_rotary_and_schedule_follow_geometry():
    cfg = FastWAMConfig(384, 320, (1, 2), 14, 14, horizon=17, steps=4, shift=1.)
    for video, tokens in [(True, 120), (False, 17)]:
        cos, sin = rotary(cfg, video)
        assert cos.shape == sin.shape == (2 * tokens, 64)
        assert torch.equal(cos[:tokens], cos[tokens:])
        assert (cos[0] == 1).all() and not sin[0].any()
        assert not torch.equal(cos[0], cos[1])
    features, deltas = time_features(cfg, False)
    assert deltas == [-0.25] * 4 and not features[4:].any()
    first, _ = time_features(cfg, True)
    assert (first[0, :128] == 1).all() and not first[0, 128:].any()


def test_normalization_and_gripper(tmp_path):
    stats = dict(global_min=[0., -1.], global_max=[1., -1.], global_mean=[0., 1.], global_std=[1., 2.])
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({k: {"default": stats} for k in ("state", "action")}))
    z = DatasetStats(path, FastWAMConfig(128, 256, (2,), 2, 2, normalization="z-score"))
    torch.testing.assert_close(z.commands(torch.tensor([[2., 1.]])), torch.tensor([[2., 3.]]))
    torch.testing.assert_close(z.normalize_state(torch.tensor([9., 2.])), torch.tensor([5., .5]))
    mm = DatasetStats(path, FastWAMConfig(128, 256, (2,), 2, 2, gripper_index=0))
    torch.testing.assert_close(mm.normalize_state(torch.tensor([.5, -1.])), torch.zeros(2))
    torch.testing.assert_close(mm.commands(torch.tensor([[-1., 0.], [1., 2.]])),
                               torch.tensor([[1., -1.], [-1., 1.]]))
    with pytest.raises(ValueError, match="3 finite"):
        DatasetStats(path, FastWAMConfig(128, 256, (2,), 3, 2))


def test_named_checkpoint_and_preflight(monkeypatch):
    assert get_adapter("FastWAM").__name__ == "FastWAMAdapter"
    assert callable(FastWAMPolicy.from_checkpoint)
    cfg = FastWAMConfig(384, 320, (1, 2), 14, 14)
    with torch.device("meta"):
        state = {
            "mot": {f"mixtures.{expert}.{key}": torch.empty(shape, dtype=torch.bfloat16)
                    for expert in ("video", "action") for key, shape in expert_shapes(cfg, expert == "video")},
            "proprio_encoder": {"weight": torch.empty((4096, 14)), "bias": torch.empty(4096)},
        }

    def load(path, **kwargs):
        assert kwargs == dict(weights_only=True, mmap=True, map_location="cpu")
        return state

    monkeypatch.setattr(torch, "load", load)
    assert load_checkpoint("named.pt", cfg) is state
    with pytest.raises(ValueError, match="action_encoder"):
        load_checkpoint("other.pt", FastWAMConfig(384, 320, (1, 2), 7, 14))
    state["mot"].pop("mixtures.video.blocks.29.self_attn.k.weight")
    with pytest.raises(ValueError, match="self_attn.k"):
        load_checkpoint("missing.pt", cfg)


@pytest.mark.parametrize("projections", [2, 3])
def test_swizzled_qkv_interleaving(projections):
    from rpu_backend.runtime.weights import swizzle_linear

    matrices = [torch.randint(-127, 128, (256, 64), dtype=torch.int8) for _ in range(projections)]
    scales = [torch.randn(256).half() for _ in range(projections)]
    biases = [torch.randn(256).half() for _ in range(projections)]
    actual = self_qkv([(swizzle_linear(m, 1), s, b) for m, s, b in zip(matrices, scales, biases)])
    raw = torch.cat([w.view(8, 32, 64) for w in matrices], dim=1).reshape(-1, 64)
    assert torch.equal(actual[0], swizzle_linear(raw, 1))
    for packed, vectors in zip(actual[1:], (scales, biases)):
        assert torch.equal(packed.view(8, projections, 32), torch.stack([v.view(8, 32) for v in vectors], dim=1))


def test_prompt_output_rejects_silent_overflow_and_padding_leaks():
    mask = torch.tensor([[True, True, True, False]])
    output = torch.tensor([[1., 0.], [-0.5, 1.0], [1.0, 1.0], [0., 0.]]).half()
    assert valid_embedding(output, mask)
    for pos, value in ((1, 0.), (2, float("nan")), (0, float("inf")), (3, 0.1)):
        invalid = output.clone()
        invalid[pos] = value
        assert not valid_embedding(invalid, mask)


def test_text_scale_recovery_preserves_normal_route_and_reuses_only_matching_ids():
    encoder = TextEncoder.__new__(TextEncoder)
    encoder._tail_prepared = False
    encoder._early_ids = None
    encoder.buffers = {}
    calls = []
    mask = torch.tensor([[True, True, False]])
    normal, other = torch.tensor([3, 1, 0]), torch.tensor([7, 1, 0])
    good = torch.tensor([[2., 1.], [1., 0.], [0., 0.]]).half()
    invalid = torch.zeros_like(good)

    overflow = False

    def run(early):
        calls.append(early)
        encoder.buffers["output"] = invalid if overflow and not early else good

    encoder._tail = run
    assert torch.equal(encoder._finish(normal, mask), good)
    assert calls == [True, False]
    calls.clear()
    overflow = True
    assert torch.equal(encoder._finish(other, mask), good)
    assert calls == [False, True]
    calls.clear()
    assert torch.equal(encoder._finish(other.clone(), mask), good)
    assert calls == [True]
    overflow = False
    assert torch.equal(encoder._finish(normal, mask), good)
    assert calls == [True, False]
    encoder._tail = lambda early: encoder.buffers.update(output=invalid)
    with pytest.raises(RuntimeError, match="invalid FP16"):
        encoder._finish(normal, mask)


def test_prompt_results_survive_reuse_of_the_same_graph_output():
    encoder = TextEncoder.__new__(TextEncoder)
    encoder._tail_prepared = True
    encoder._early_ids = None
    slot = torch.zeros((3, 4), dtype=torch.float16)
    encoder.buffers = {"output": slot}
    mask = torch.tensor([[True, True, False]])
    ids = torch.tensor([2, 1, 0])

    def run(early):
        slot.zero_()
        if early or not overflow:
            slot[:2].fill_(value)

    encoder._tail = run
    value, overflow = 1, False
    first = encoder._finish(ids, mask)
    value, overflow = 2, True
    recovered = encoder._finish(ids + 1, mask)
    value = 3
    direct = encoder._finish(ids + 1, mask)
    slot.zero_()
    for i, result in enumerate((first, recovered, direct), 1):
        assert (result[:2] == i).all() and not result[2:].any()
        assert result.data_ptr() != slot.data_ptr()


@pytest.mark.parametrize("horizon,channels", [(1, 7), (32, 7), (32, 128), (17, 131)])
def test_action_result_survives_next_denoise(horizon, channels):
    from rpu_backend.adapters.fastwam.runtime import FastWAMRuntime

    cfg = FastWAMConfig(32, 32, (1,), channels, 8, horizon=horizon)
    slot = torch.ones(align(horizon), cfg.action_pitch, dtype=torch.float16)
    runtime = SimpleNamespace(
        config=cfg, context=torch.empty(align(cfg.context_length), 4), state=torch.empty(16, 16),
        _condition=lambda *args: None,
        vae=SimpleNamespace(encode=lambda x: x), video=SimpleNamespace(prefill=lambda *args: None),
        action=SimpleNamespace(denoise=lambda *args: slot),
    )
    result = FastWAMRuntime._forward(runtime, torch.zeros(3, 32, 32), torch.zeros(16, 16),
                                     torch.zeros(cfg.text_length, 4), None, 16)
    slot.zero_()
    assert result.shape == (horizon, channels) and result.is_contiguous()
    assert result.data_ptr() != slot.data_ptr() and (result == 1).all()


@pytest.mark.parametrize("length", [15, 16, 63, 128])
@torch.inference_mode()
def test_condition_reuse_and_invalidation(length):
    from rpu_backend.adapters.fastwam.runtime import FastWAMRuntime

    cfg = FastWAMConfig(32, 32, (1,), 7, 8, text_length=length)
    owner = FastWAMRuntime.__new__(FastWAMRuntime)
    owner.config, owner.stats, owner.bucket, owner.prompt = cfg, None, 0, None
    owner.graphs = SimpleNamespace(cache=SimpleNamespace(is_frozen=lambda: False))
    owner.state = torch.empty(16, 16, dtype=torch.float16)
    owner.context = torch.zeros(align(length + 1), 16, dtype=torch.float16)
    owner.tail_rows = length % 16
    owner.tail_context = torch.zeros(16, 16, dtype=torch.float16)
    visits = []
    owner._project = lambda bucket, tail: visits.append((bucket, tail))
    owner._forward = lambda image, state, embedding, noise, bucket: owner._condition(embedding, state, bucket)

    text = torch.zeros(length, 16, dtype=torch.float16)
    text[0, 0] = 1

    def frame(value):
        owner.run(None, torch.full((8,), float(value)), text, None, 42, True)

    frame(0)
    assert visits == [(16, True), (16, False)]
    text = text.clone()
    frame(1)
    assert visits[-1] == (16, True)
    assert len(visits) == 3 and (owner.state[0, :8] == 1).all()
    text[0, 1] = -0.0
    frame(2)
    assert visits[-1] == (16, False)
    text[-1, 0] = 2
    owner.graphs.cache.is_frozen = lambda: True
    if length >= 16:
        with pytest.raises(ValueError, match="exceeds the prepared"):
            frame(3)
        assert owner.prompt[-1, 0] == 0
    owner.graphs.cache.is_frozen = lambda: False
    frame(3)
    assert visits[-1] == (align(length + 1), False)
    if owner.tail_rows:
        assert torch.equal(owner.tail_context[:owner.tail_rows], text[-owner.tail_rows:])

    project = owner._project
    owner._project = lambda *args: pytest.fail("invalid prompt was projected")
    text[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        frame(4)

    def fail(*args):
        raise RuntimeError("incomplete condition update")

    owner._project = fail
    text[0, 0] = 2
    with pytest.raises(RuntimeError, match="incomplete condition"):
        frame(4)
    assert owner.prompt is None
    owner._project = project
    text[0, 0] = 1
    frame(5)
    assert visits[-1] == (align(length + 1), False)
    frame(6)
    assert visits[-1] == (16, True)


@pytest.mark.parametrize("kd,instr,wide,span", [(1, 4, False, 1), (4, 16, True, 1), (8, 32, True, 2)])
def test_graph_capacity_and_process_plan(monkeypatch, kd, instr, wide, span):
    from rpu_backend.adapters.fastwam import graph

    def cache(max_entries, runtime_policy):
        return SimpleNamespace(max_entries=max_entries, runtime_policy=runtime_policy)

    monkeypatch.setattr(graph, "GraphCache", cache)
    monkeypatch.setattr(graph.GraphRuntimePolicy, "from_environment", classmethod(
        lambda cls, **kw: cls(lkn_kd_buf_mb=kd, lkn_instr_buf_mb=instr, **kw)))
    monkeypatch.setattr(graph.GraphRuntimePolicy, "prepare_arenas", lambda self: True)
    configs = [
        FastWAMConfig(224, 448, (2,), 7, 8),
        FastWAMConfig(384, 320, (1, 2), 14, 14),
        FastWAMConfig(279, 337, (2,), 7, 8, horizon=17, steps=4, text_length=64),
        FastWAMConfig(512, 512, (2,), 7, 8),
    ]
    banks = [GraphBank(cfg, text_groups=TextAssets.groups) for cfg in configs]
    reserved = {bank.cache.runtime_policy.graph_arena_count for bank in banks}
    assert len(reserved) == 1
    for bank in banks[:2]:
        assert bank.wide == wide and bank.step_span == span
        assert len(bank.groups[True]) == (1 if wide else 6)
        assert len(bank.groups[False]) == (1 if wide else 3)
    for bank in banks:
        assert bank.cache.max_entries + 2 <= bank.cache.runtime_policy.graph_arena_count
    for cores, slots in ((4, 64), (8, 2)):
        with pytest.raises(ValueError, match="eight cores"):
            GraphBank(configs[0], runtime_policy=graph.GraphRuntimePolicy(
                execution_core_count=cores, graph_arena_count=slots))


@pytest.mark.parametrize("span,starts", [(2, (0,)), (1, (0, 10, 20))])
def test_denoise_graph_order_and_last_step(span, starts):
    from rpu_backend.adapters.fastwam.runtime import Expert

    order, segments = [], []

    def run(name, emit, group, first, end, *, geometry):
        segments.append(name)
        assert geometry == (first, end, group.first, group.end)
        emit(group, first, end)

    owner = Expert.__new__(Expert)
    owner.sample = torch.empty(1)
    owner.deltas = [0] * 5
    owner.graphs = SimpleNamespace(run=run, step_span=span)
    owner.weights = SimpleNamespace(groups=[SimpleNamespace(first=i, end=i + 30 // len(starts)) for i in starts])
    owner._group = lambda group, step: order.append((step, group.first))
    owner.denoise(torch.ones(1))
    assert order == [(step, i) for step in range(5) for i in starts]
    assert len(segments) == len(set(segments)) == ((5 + span - 1) // span) * len(starts)


def test_group_vectors_preserve_unequal_shards_and_norm_order():
    biases = [torch.arange(n).half() + i for i, n in enumerate((384, 128, 256))]
    gammas = [torch.arange(32).half() + i for i in range(3)]
    norms = [torch.ones(64).half(), torch.zeros(64).half()]
    local, broadcast = group_vectors(biases, gammas, norms)
    assert local.shape == (8, 96) and local.is_contiguous()
    for i, expected in enumerate(biases):
        actual = local.split((48, 16, 32), dim=1)[i].reshape(-1)
        assert torch.equal(actual, expected)
    assert torch.equal(broadcast, torch.cat([*gammas, *norms]))


def test_capture_traceback_releases_borrowed_graph():
    import weakref
    from contextlib import contextmanager

    class Graph:
        def state(self):
            return 1

    @contextmanager
    def capture(_):
        nonlocal borrowed
        obj = Graph()
        borrowed = weakref.ref(obj)
        try:
            yield obj
        finally:
            del obj

    borrowed = None
    graphs = GraphBank.__new__(GraphBank)
    graphs.cache = SimpleNamespace(capture=capture)
    graphs.signatures = {"test": ((), None)}

    def fail():
        raise ValueError("build failed")

    with pytest.raises(ValueError) as caught:
        graphs.run("test", fail)
    assert caught.value and borrowed() is None
