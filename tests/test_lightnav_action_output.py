"""LightNav episode outputs preserve tokens and carry executable tracking actions."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import asyncio
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import lightnav_inference as inference


@pytest.mark.parametrize("text_acc32", [False, True])
def test_lightnav_model_binds_text_accumulation_before_device_install(monkeypatch, text_acc32):
    import rpu_backend.api as api
    from rpu_backend.adapters import qwen3_vl

    observed = []
    owner = SimpleNamespace(close=lambda: observed.append("closed"))
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=object()),
        _qwen3_vl_retirement_owner=owner,
    )

    def load(_checkpoint, **kwargs):
        observed.append(kwargs["rpu_execution"])
        return model

    monkeypatch.setattr(api.RPUModelForConditionalGeneration, "from_pretrained", load)
    monkeypatch.setattr(api.RPUCache, "from_model", lambda *_args, **_kwargs: "kv")
    monkeypatch.setattr(qwen3_vl, "_is_retirement_owner", lambda actual, bound: actual is owner and bound is model)

    with inference.open_model("fp16", False, text_acc32=text_acc32) as opened:
        assert opened == (model, "kv")
        assert observed == [{
            "prefill": {"fast_replay": True, "linear_acc32": text_acc32},
            "vision": {"linear_acc32": False},
        }]
    assert observed[-1] == "closed"


@pytest.mark.parametrize("bf16_logits, selected", [(False, 11), (True, 10)])
def test_lightnav_decode_can_match_bf16_logit_tie_breaking(monkeypatch, bf16_logits, selected):
    import torch

    original_to = torch.Tensor.to

    def to(tensor, device, *args, **kwargs):
        return tensor if device == "rpu" else original_to(tensor, device, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.ops.rpu, "causal_decoder_set_lightnav_head_index", lambda *_: None, raising=False)
    logits = torch.tensor([[[1.0, 1.0009765625, 100.0]]], dtype=torch.float16)

    class Model:
        _rpu_lightnav_constrained_head_enabled = True
        _rpu_lightnav_position_token_ids = [torch.tensor([10, 11])] * 5
        model = SimpleNamespace(language_model=SimpleNamespace(_rpu_decoder_handle=1))

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits)

    cache = SimpleNamespace(max_seq_len=16, reset_to_position=lambda _: None)
    tokens, _, _, _ = inference.benchmark._generate_five(
        Model(), torch.tensor([[1, 2]]), {}, cache, bf16_logits=bf16_logits,
    )
    assert tokens == [selected] * 5


def test_tracking_frame_passes_decoded_actions_to_simulator(monkeypatch):
    protocol = ModuleType("lightnav.serving.protocol")
    protocol.actions_payload = lambda points, step: {"actions": points, "step": step}
    monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
    prediction = SimpleNamespace(
        raw_text="<apos_1><opos_2><act_l0_3><act_l1_4><act_l2_5>",
        waypoints=[[0.1, 0.0, 0.02]], stop=False, visible=True,
    )
    ids = [1, 2, 3, 4, 5]
    timings = {"frame_total": 320.0}
    row = {"frame_index": 10, "token_ids": ids, "timing_ms": timings}

    def decode(tokens, stage_timings):
        assert tokens == ids and stage_timings == timings
        return prediction

    inference.add_tracking_actions(row, decode, history_frames=9)
    assert row["token_ids"] == ids
    assert row["step"] == 11 and row["seq"] == 10 and row["history_frames_used"] == 9
    assert row["waypoints"] == prediction.waypoints and row["raw_text"] == prediction.raw_text
    assert row["stop"] is False and row["visible"] is True
    assert row["response"] == {
        "action": "next",
        "data": {
            "rc": 0, "seq": 10, "actions": {"actions": [[0.1, 0.0, 0.02]], "step": 10},
            "raw_text": prediction.raw_text, "stop": False, "visible": True,
            "latency_ms": 320.0, "timings_ms": timings,
        },
    }


def test_tracking_frame_does_not_publish_empty_actions():
    row = {"frame_index": 1, "token_ids": [1, 2], "timing_ms": {"frame_total": 1.0}}

    def invalid(*_):
        raise ValueError("missing RVQ tokens")

    with pytest.raises(ValueError, match="missing RVQ tokens"):
        inference.add_tracking_actions(row, invalid, history_frames=9)
    assert "response" not in row


@pytest.mark.parametrize("reuse_episode_graphs,optimize_startup_vision",
                         [(False, False), (True, False), (True, True)])
def test_tracking_service_slides_absolute_frame_ids_and_resets_vision(
        monkeypatch, reuse_episode_graphs, optimize_startup_vision):
    import torch
    import lightnav_serve as serving

    cache_module = ModuleType("lightnav.inference.vit_cache")
    cache_module.VitTubeletCache = lambda **_kwargs: object()
    frame_module = ModuleType("lightnav.inference.frame_preprocessing")
    frame_module.rgb_frame_to_model_tensor = lambda frame, _size: torch.tensor(frame)
    monkeypatch.setitem(sys.modules, cache_module.__name__, cache_module)
    monkeypatch.setitem(sys.modules, frame_module.__name__, frame_module)
    cleared = []
    graph = SimpleNamespace(clear=lambda: cleared.append(True), size=lambda: 6, max_entries=lambda: 32)
    model = SimpleNamespace(model=SimpleNamespace(
        language_model=SimpleNamespace(_rpu_text_graph_cache=graph)))
    seen = []
    startup_options = []

    def run_request(_model, _processor, _data_processor, _bundle, cache, frames,
                    history, offset, instruction, _kv, *, first_frame_id, **vision_options):
        seen.append((cache, frames.tolist(), history, offset, instruction, first_frame_id))
        template = vision_options.pop("online_template", None)
        if len(frames) == 10:
            assert template is session.online_template
        else:
            assert template is None
        startup_options.append(vision_options)
        return {"token_ids": [1, 2, 3, 4, 5]}

    monkeypatch.setattr(serving.inference.benchmark, "_run_request", run_request)
    service = serving.TrackingService(
        model, None, None, SimpleNamespace(video_size=(1, 1)), None, lambda ids, _ms: ids, 9,
        reuse_episode_graphs=reuse_episode_graphs,
        optimize_startup_vision=optimize_startup_vision,
    )
    session = service.make_session("a")
    session.reset("first")
    first_cache = session.vision_cache
    for frame in range(12):
        session.observe(frame)
        assert asyncio.run(service.predict(session)) == [1, 2, 3, 4, 5]
    assert seen[0] == (first_cache, [0], 0, 0, "first", 0)
    assert seen[9] == (first_cache, list(range(10)), 9, 0, "first", 0)
    assert seen[11] == (first_cache, list(range(2, 12)), 9, 0, "first", 2)
    if optimize_startup_vision:
        assert [i for i, opts in enumerate(startup_options, 1) if opts.get("prefetch_first")] == [4, 6, 8]
        assert [bool(opts.get("split_vision_misses")) for opts in startup_options] == [True] * 10 + [False] * 2
    else:
        assert not any(startup_options)

    session.reset("second")
    assert session.vision_cache is not first_cache
    session.observe(100)
    asyncio.run(service.predict(session))
    assert seen[-1] == (session.vision_cache, [100], 0, 0, "second", 0)
    assert len(cleared) == (0 if reuse_episode_graphs else 11)

    if reuse_episode_graphs:
        graph.size = lambda: serving.TEXT_GRAPH_ARENAS + 1 - inference.benchmark.OUTPUT_TOKENS
        session.observe(101)
        asyncio.run(service.predict(session))
        assert len(cleared) == 1


def test_steady_prompt_reuses_metadata_but_always_processes_new_pixels():
    import torch

    class VideoProcessor:
        patch_size = temporal_patch_size = 2
        do_resize = do_sample_frames = False

        def __call__(self, *, videos, do_normalize, return_tensors):
            assert not do_normalize and return_tensors == "pt"
            return {"pixel_values_videos": videos[0].clone()}

    calls = []

    def process(sample, **_kwargs):
        calls.append(sample["conversations"][0]["value"])
        return {"input_ids": calls[-1], "pixel_values_videos": current["video"].clone()}

    processor = SimpleNamespace(video_processor=VideoProcessor())
    dp = SimpleNamespace(process_sample=process, video_pool_stage="post_vit")
    history = {"frame_indices": list(range(8)), "pool_spatial": 2, "pool_mode": "avg"}
    current = {"frame_indices": [8, 9], "video": torch.zeros(2, 3, 4, 4)}
    sample = {"video_segments": [history, current], "video_fps": 4, "_skip_normalize": True,
              "_vit_cached_keys": {(i, i + 1, 2, 2) for i in range(0, 8, 2)},
              "conversations": [{"value": "follow A"}]}
    template = {}
    run = inference.benchmark._tracking_inputs
    first = run(processor, dp, sample, template)
    current["video"] = torch.ones_like(current["video"])
    second = run(processor, dp, sample, template)
    assert calls == ["follow A"] and first["input_ids"] == second["input_ids"]
    assert torch.equal(second["pixel_values_videos"], current["video"])
    assert not torch.equal(first["pixel_values_videos"], second["pixel_values_videos"])
    sample["conversations"][0]["value"] = "follow B"
    assert run(processor, dp, sample, template)["input_ids"] == "follow B"
    sample["_vit_cached_keys"].clear()
    run(processor, dp, sample, template)
    assert calls == ["follow A", "follow B", "follow B"]


def test_recompute_vision_uses_a_fresh_cache_for_each_request(monkeypatch):
    class FreshCache:
        def __init__(self, *, max_entries, store_device):
            assert max_entries > 0 and store_device == "cpu"

        def cached_keys(self):
            return set()

    samples = ModuleType("lightnav.inference.samples")
    samples.build_tracking_sample = lambda *_: {"video_segments": []}
    caches = ModuleType("lightnav.inference.vit_cache")
    caches.VitTubeletCache = FreshCache
    monkeypatch.setitem(sys.modules, samples.__name__, samples)
    monkeypatch.setitem(sys.modules, caches.__name__, caches)

    class StopAfterVision(Exception):
        pass

    observed = []

    def record_vision(_model, _processor, cache, sample, _inputs, **_kwargs):
        observed.append((cache, sample["_vit_cached_keys"]))
        raise StopAfterVision

    monkeypatch.setattr(inference.benchmark, "_cache_vision", record_vision)
    retained = SimpleNamespace(cached_keys=lambda: {(0, 0, 16, 28)})
    processor = SimpleNamespace(process_sample=lambda *_args, **_kwargs: {})
    bundle = SimpleNamespace(recompute_vision=False)

    def run():
        with pytest.raises(StopAfterVision):
            inference.benchmark._run_request(
                None, None, processor, bundle, retained, [object()], 0, 0, "track", None,
            )

    run()
    bundle.recompute_vision = True
    run()
    run()
    assert observed[0] == (retained, {(0, 0, 16, 28)})
    assert isinstance(observed[1][0], FreshCache) and isinstance(observed[2][0], FreshCache)
    assert observed[1][0] is not observed[2][0]
    assert observed[1][1] == observed[2][1] == set()


def test_cached_deepstack_is_merged_in_current_window_order(monkeypatch):
    import torch
    from rpu_backend.adapters.qwen3_vl import vision

    earlier = SimpleNamespace(
        base_embed=torch.tensor([[1.0]], dtype=torch.float16),
        deepstack_embeds=[torch.tensor([[10.0]], dtype=torch.float16)] * 3,
    )
    later = SimpleNamespace(
        base_embed=torch.tensor([[2.0]], dtype=torch.float16),
        deepstack_embeds=[torch.tensor([[20.0]], dtype=torch.float16)] * 3,
    )
    plan = SimpleNamespace(
        cached_map={"later": later, "earlier": earlier},
        unit_desc=[{"key": "earlier"}, {"key": "later"}],
    )
    calls = []

    def merge(layer, activations, *, keep_fp16, linear_acc32):
        assert keep_fp16 and not linear_acc32
        calls.append(activations.tolist())
        return activations + layer.offset

    monkeypatch.setattr(vision, "_finish_merger_on_device", merge, raising=False)
    vision_model = SimpleNamespace(deepstack_merger_list=[
        SimpleNamespace(offset=index, _rpu_merge_hidden=1) for index in (1, 2, 3)
    ])
    model = SimpleNamespace(model=SimpleNamespace(visual=vision_model))
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]])

    def pool(base, raw_grid, factors, merge_size, *, deepstack_embeds):
        assert factors == [1, 1] and merge_size == 2
        return base, raw_grid, deepstack_embeds

    features, actual_grid = inference.benchmark._pool_cached_deepstack(
        model, plan, grid, [1, 1], 2, pool,
    )
    assert torch.equal(actual_grid, grid)
    assert calls == [[[10.0], [20.0]]] * 3
    assert [p.item() for p in features["pooler_output_parts"]] == [1, 2]
    assert [[p.item() for p in layer] for layer in features["deepstack_feature_parts"]] == [
        [11, 21], [12, 22], [13, 23],
    ]
    calls.clear()
    with pytest.raises(ValueError, match="each merger"):
        vision._finish_deepstack_on_device(vision_model, [torch.zeros((1, 1), dtype=torch.float16)])
    assert calls == []
