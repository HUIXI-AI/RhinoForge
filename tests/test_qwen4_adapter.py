"""Host tests for the public loader, single-session ownership and greedy contracts."""
import json
from types import SimpleNamespace

import pytest
import torch

from rpu_backend import _cpp_ext, _native_loader
from rpu_backend.adapters import qwen4_moe as q4
from rpu_backend.adapters.qwen4_moe import checkpoint_weights as cw
from rpu_backend.adapters.qwen4_moe import expert_cache, tp_layer_graph
from rpu_backend.api import RPUModelForConditionalGeneration
from rpu_backend.api.errors import RPUBackendError, UnsupportedModelError
from rpu_backend.runtime.registry import get_adapter

load = RPUModelForConditionalGeneration.from_pretrained


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        architectures=[q4.ARCH], model_type="qwen4_moe", rtn_metadata={"algorithm": "RTN"})))
    return str(tmp_path)


def test_exact_architecture_and_raw_checkpoint_rejection(checkpoint):
    assert get_adapter(q4.ARCH) is q4.Qwen4MoeAdapter
    with pytest.raises(ValueError, match="unexpected converted Qwen4 config"):
        load(checkpoint)
    with pytest.raises(UnsupportedModelError, match="convert"):
        q4.Qwen4MoeAdapter.preflight(SimpleNamespace(architectures=[q4.ARCH], model_type="qwen4_moe"))


@pytest.mark.parametrize("kwargs", [
    {"rpu_execution": {"model": {"num_cores": 4}}},
    {"rpu_execution": {"prefill": {"chunk_size": 256}}},
    {"quantization": "nvfp4"}, {"image_grid_thw": [[1, 2, 2]]},
    {"guarded_qsa": True}, {"guarded_qsa": 1, "optimize_m1": True},
    {"guarded_qsa": None}, {"guarded_qsa": True, "optimize_m1": True, "draft_vocab": "unused"},
    {"guarded_qsa": True, "optimize_m1": True, "verify_k256": True},
    {"compact_top512": True}, {"compact_top512": 1, "optimize_m1": True},
    {"compact_top512": None}, {"compact_top512": "false", "optimize_m1": True},
    {"compact_top512": True, "optimize_m1": True, "draft_vocab": "unused"},
    {"compact_top512": True, "optimize_m1": True, "verify_k256": True},
    {"parallel_ple": 1}, {"merge_rows": 127}, {"draft_vocab": "unused", "optimize_m1": True},
    {"w8_attention_layers": [3]},
    {"w8_attention_layers": [3], "optimize_m1": True, "draft_vocab": "unused"},
    *[{"w8_attention_layers": v, "optimize_m1": True} for v in (
        3, "3", None, [3.0], [True], [3, 3], [0], [40], [43], [-1], [[3]],
    )],
    {"optimize_m1": "0"}, {"max_seq_len": 0},
    {"verify_k256": True}, {"verify_k256": 1, "draft_vocab": "unused"},
])
def test_reject_profiles_before_weight_access(checkpoint, monkeypatch, kwargs):
    monkeypatch.setattr(cw, "validate", lambda root: pytest.fail("unexpected weight access"))
    with pytest.raises((ValueError, UnsupportedModelError)):
        load(checkpoint, **kwargs)


@pytest.fixture
def fake_runtime(monkeypatch):
    events = []
    monkeypatch.setattr(cw, "validate", lambda path: None)
    monkeypatch.setattr(_native_loader, "require_native_backend", lambda: events.append("device"))
    monkeypatch.setattr(_cpp_ext, "qwen4_check_programs", lambda: events.append("REF"), raising=False)

    def setup(profile, limit, resources):
        events.append("install")
        resources.callback(events.append, "released")

        def prefill(ids, *, mtp):
            assert not mtp
            return ids

        def generate(ids, count, *, stop, k, experimental_batch):
            assert k == 0 and not experimental_batch and not stop
            return [ids[-1]] * count, dict(accepted=0, proposed=0, seconds=0.1)

        state = SimpleNamespace(limit=limit, w=SimpleNamespace(expert_scale_method="absmax"))
        return SimpleNamespace(model=state, prefill=prefill, generate=generate)

    monkeypatch.setattr(q4, "_install", setup)
    return events


def test_guarded_qsa_is_opt_in_and_missing_program_closes_weights(checkpoint, monkeypatch):
    from contextlib import ExitStack, nullcontext
    from rpu_backend.adapters.qwen4_moe import ngram_embedding

    events = []

    def select(enabled):
        assert enabled is True
        events.append("guarded")
        raise RuntimeError("missing guarded program")

    graph = SimpleNamespace(set_guarded_qsa=select)
    weights = SimpleNamespace(graph=graph, close=lambda: events.append("closed"))
    monkeypatch.setattr(cw, "validate", lambda path: None)
    monkeypatch.setattr(cw, "Weights", lambda *args, **kwargs: weights)
    monkeypatch.setattr(ngram_embedding, "PleTable", lambda *args, **kwargs: nullcontext())

    def plan(selected_graph):
        assert selected_graph is graph
        events.append("indexed")

    monkeypatch.setattr(q4, "_install_m1_plan", plan)
    default = load(checkpoint, optimize_m1=True)
    assert default._profile.guarded_qsa is False
    default.close()
    model = load(checkpoint, optimize_m1=True, guarded_qsa=True)
    assert model._profile.guarded_qsa is True
    with pytest.raises(RuntimeError, match="missing guarded program"), ExitStack() as owner:
        q4._install(model._profile, 8193, owner)
    assert events == ["indexed", "guarded", "closed"]
    model.close()


@pytest.mark.parametrize("route", ["off", "on", "both", "no_method", "no_ref", "active"])
def test_compact_top512_cold_gate_and_cleanup(checkpoint, monkeypatch, route):
    from contextlib import nullcontext
    from rpu_backend.adapters.qwen4_moe import native_session, ngram_embedding, text_model

    events = []
    graph = SimpleNamespace(set_guarded_qsa=lambda flag: events.append("guarded"))

    def select(flag):
        assert flag is True and events[-1] == "install_selection"
        events.append("top512")
        if route == "active":
            raise RuntimeError("capture already started")
        return route != "no_ref"

    if route not in ("off", "no_method"):
        graph.set_compact_top512 = select
    weights = SimpleNamespace(graph=graph, close=lambda: events.append("closed"), release_sources=lambda: None)
    monkeypatch.setattr(cw, "validate", lambda path: None)
    monkeypatch.setattr(cw, "Weights", lambda *a, **kw: weights)
    monkeypatch.setattr(ngram_embedding, "PleTable", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(_native_loader, "require_native_backend", lambda: None)
    monkeypatch.setattr(_cpp_ext, "qwen4_check_programs", lambda: None, raising=False)
    monkeypatch.setattr(q4, "_install_m1_plan", lambda g: events.append("indexed"))
    monkeypatch.setattr(text_model, "Text", lambda w, *a, **kw: SimpleNamespace(w=w))
    for name in ("install", "install_chunk", "install_index", "install_selection"):
        monkeypatch.setattr(tp_layer_graph, name, lambda model, op=name: events.append(op))
    monkeypatch.setattr(native_session, "NativeDecoder", lambda *a, **kw: events.append("session"))
    options = {} if route == "off" else {"compact_top512": True}
    model = load(checkpoint, optimize_m1=True, guarded_qsa=route == "both", **options)
    assert model._profile.compact_top512 is (route != "off")
    try:
        reason = {"no_method": "Qwen4Decode", "no_ref": "REF", "active": "capture already started"}
        if route in reason:
            with pytest.raises(RPUBackendError, match=f"compact_top512.*{reason[route]}"):
                model.to("rpu")
            assert "session" not in events and events[-1] == "closed"
        else:
            assert model.to("rpu") is model
            assert model.to("rpu") is model
            assert events[-1] == "session" and events.count("session") == 1
        assert events.count("top512") == int(route not in ("off", "no_method"))
        assert events.count("guarded") == int(route == "both")
    finally:
        model.close()
    assert events.count("closed") == 1


def test_mixed_profile_snapshots_layers(checkpoint, fake_runtime):
    layers = [39, 3]
    model = load(checkpoint, optimize_m1=True, w8_attention_layers=layers)
    layers.clear()
    try:
        assert model._profile.w8_attention_layers == (3, 39)
        assert not fake_runtime
    finally:
        model.close()


@pytest.mark.parametrize("option", ["trace", "draft_hidden", "_verification"])
def test_mixed_rejects_legacy_and_draft_paths(option):
    from rpu_backend.adapters.qwen4_moe.text_model import Text

    model = Text(SimpleNamespace(w8_attention_layers=(7,)), None)
    with pytest.raises(ValueError, match="greedy target"):
        model.forward([2], **{option: {}})


@pytest.mark.parametrize("option", [
    {"sparse_kv": False}, {"qsa_decode_only": True}, {"wide_prefill": False}, {"fused_draft": True},
])
def test_mixed_requires_the_packed_prefill_path(checkpoint, monkeypatch, option):
    monkeypatch.setattr(cw, "validate", lambda path: None)
    settings = dict(grouped=True, join_projections=True, decode_graph=True, compact_gates=True,
                    stack_w4=True, branch_w4=True, fast_stack=True, rpu_selection=True,
                    sparse_kv=True, wide_prefill=True, w8_attention_layers=(7,))
    with pytest.raises(ValueError, match="optimized W4"):
        cw.Weights(checkpoint, "rpu", **(settings | option))


def test_mixed_projection_rows(monkeypatch):
    w = SimpleNamespace(
        packed_stack=True, stack_w4=True, w8_attention_layers=(3, 39),
        prepare=lambda data, dtype: (data, dtype), raw=lambda name: name.rsplit(".", 2)[1],
    )
    monkeypatch.setattr(tp_layer_graph, "index_qkv", lambda w, p, share=False: "shared" if share else "full")
    monkeypatch.setattr(tp_layer_graph, "local_gdn", lambda w, p: "gdn")
    monkeypatch.setattr(tp_layer_graph, "compact_branches", lambda w, p: ("branches",))
    for i in range(40):
        projection, output = ("shared", "o_proj") if i % 4 == 3 else ("gdn", "out_proj")
        precision = "w8" if i in (3, 39) else "w4"
        assert tp_layer_graph.projection_rows(w, i) == [projection, precision, output, precision, "branches"]


@pytest.mark.parametrize("guarded", [False, True])
def test_qsa_graph_emissions_are_opt_in(checkpoint, fake_runtime, guarded):
    model = load(checkpoint, device="rpu", optimize_m1=True, guarded_qsa=guarded)
    try:
        weights = model._engine.model.w
        weights.graph_stats = lambda: {"builds": 2}
        if guarded:
            weights.graph = SimpleNamespace(guarded_qsa_count=lambda: 10)
        assert model.graph_stats() == ({"builds": 2, "guarded_qsa_emissions": 10} if guarded else {"builds": 2})
    finally:
        model.close()


def test_single_install_replay_and_close(checkpoint, fake_runtime):
    model = load(checkpoint, device="rpu", max_seq_len=5120)
    try:
        assert model.to("rpu") is model
        assert fake_runtime == ["device", "REF", "install"]
        assert model.expert_scale_method == "absmax"
        other = load(checkpoint)
        with pytest.raises(RPUBackendError):
            other.to("rpu")
        a = model.generate(torch.tensor([[1, 2]]), max_new_tokens=3, eos_token_id=[])
        b = model.generate(torch.tensor([[1, 3]]), max_new_tokens=3, eos_token_id=[])
        assert a.tolist() == [[1, 2, 2, 2, 2]] and b.tolist() == [[1, 3, 3, 3, 3]]
        assert model.last_metrics["proposed"] == 0
        assert model.last_metrics["accepted"] == 0
        with pytest.raises(ValueError, match="fit"):
            model.generate(torch.ones((1, 4096), dtype=torch.long), max_new_tokens=1025)
    finally:
        model.close()
        model.close()
    with pytest.raises(RPUBackendError):
        model.to("rpu")
    assert fake_runtime.count("released") == 1


def test_failure_releases_owner_without_reusing_partial_state(checkpoint, fake_runtime, monkeypatch):
    def fail(profile, limit, resources):
        resources.callback(fake_runtime.append, "rollback")
        raise RuntimeError("partial install")

    model = load(checkpoint)
    with monkeypatch.context() as ctx:
        ctx.setattr(q4, "_install", fail)
        with pytest.raises(RuntimeError, match="partial install"):
            model.to("rpu")
    assert fake_runtime[-1] == "rollback"
    with pytest.raises(RPUBackendError, match="closed"):
        model.to("rpu")
    load(checkpoint, device="rpu").close()


@pytest.mark.parametrize("n", [4095, 4096, 5119])
def test_last_valid_context_slot(n):
    assert len(q4._check_inputs(torch.zeros((1, n), dtype=torch.long), 5120-n, 5120)) == n


@pytest.mark.parametrize("count", [1, 16, 2048, 4096, 8192, 262143])
def test_generation_budget_includes_the_prompt_at_full_capacity(count):
    ids = torch.zeros((1, 262144 - count), dtype=torch.long)
    assert len(q4._check_inputs(ids, count, q4.MAX_CONTEXT)) == ids.size(1)
    with pytest.raises(ValueError, match="fit the installed"):
        q4._check_inputs(ids, count + 1, q4.MAX_CONTEXT)


@pytest.mark.parametrize("ids", [[], [[1], [2]], [[-1]], [[248320]], [[248056]], [[248057]]])
def test_text_only_inputs(ids):
    with pytest.raises(ValueError):
        q4._check_inputs(torch.tensor(ids, dtype=torch.long), 2, 128)


def test_cache_rejects_previous_packing_layout_before_mapping(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(source=str(tmp_path),
        layout="qwen4-35b-a3b-g128-tp8-q4-n64-g64down-v1", shards={str(i): [] for i in range(40)})))
    with pytest.raises(ValueError, match="wrong Qwen4 TP8 cache layout"):
        expert_cache.open_cache(SimpleNamespace(root=tmp_path), tmp_path)


def test_greedy_layer_count_and_no_draft_cache():
    w = SimpleNamespace(fused_draft=False, packed_stack=True, stack_w4=True,
                        branch_w4=True, compact_gates=True, merge_rows=512)
    assert list(tp_layer_graph.attention_layers(w)) == list(range(3, 40, 4))
    assert tp_layer_graph._merge_blocks(w, 0, 1024) == 4
    w.fused_draft = True
    assert list(tp_layer_graph.attention_layers(w))[-1] == 40


def test_forward_returns_a_fresh_dense_row_at_the_context_limit(checkpoint, fake_runtime):
    model = load(checkpoint, device="rpu", max_seq_len=2, optimize_m1=True)
    reusable = torch.zeros(1, q4.VOCAB)
    try:
        def prefill(ids, *, mtp, dense_logits):
            assert not mtp and dense_logits
            reusable.fill_(ids[-1])
            return SimpleNamespace(next_logits=reusable)

        model._engine.prefill = prefill
        model._engine.model.limit = 8192  # Internal KV reserve exceeds the public request limit.
        a = model(torch.tensor([[1, 2]])).logits
        b = model(torch.tensor([[1, 3]])).logits
        assert a.shape == b.shape == (1, 1, q4.VOCAB)
        assert a[0, 0, 0].item() == 2 and b[0, 0, 0].item() == 3
        assert a.data_ptr() != b.data_ptr()
        with pytest.raises(ValueError, match="fit"):
            model.generate(torch.tensor([[1, 2]]), max_new_tokens=1)
        with pytest.raises(ValueError, match="final row"):
            model(torch.tensor([[1, 2]]), use_cache=True)
    finally:
        model.close()


def test_capture_failure_invalidates_only_the_failed_model(checkpoint, fake_runtime):
    model = load(checkpoint, device="rpu", max_seq_len=10)

    def failed_prefill(*args, **kwargs):
        raise RuntimeError("failed to capture")

    model._engine.prefill = failed_prefill
    with pytest.raises(RuntimeError, match="failed to capture"):
        model.generate(torch.tensor([[1, 2]]), max_new_tokens=1)
    assert fake_runtime[-1] == "released"
    with pytest.raises(RPUBackendError, match="closed"):
        model.to("rpu")
    load(checkpoint, device="rpu").close()


@pytest.mark.parametrize("partition,n,k,digest", [
    ("col", 512, 2048, "57ae02765f3de30be9048d2cb9becc27e25594e8e623143887387a6bf3766742"),
    ("row", 2048, 512, "f34f0cc70aa1472908b43e99210468f8ebea4121072bf7cfe0e308169bd18f8b"),
])
def test_r14_expert_bytes(partition, n, k, digest):
    import hashlib
    import numpy as np
    from rpu_backend.adapters.qwen4_moe.expert_dispatch import pack_grouped_uint4

    codes = torch.from_numpy(np.random.default_rng(42).integers(0, 16, (2, n, k), dtype=np.uint8))
    packed = pack_grouped_uint4(codes, partition=partition)
    assert hashlib.sha256(packed.numpy().tobytes()).hexdigest() == digest
@pytest.fixture
def shared_model(checkpoint, fake_runtime):
    from rpu_backend.adapters.qwen4_moe.native_session import ATTENTION
    from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import CompactKV
    from rpu_backend.adapters.qwen4_moe.speculative_decode import Generator, token_at

    class Prompt:
        limit = wide_limit = 262144
        w = SimpleNamespace(wide_prefill=True, packed_stack=True, qsa_decode_only=False)

        def __init__(self):
            self.calls = []
            self.output = torch.zeros(1, dtype=torch.long)
            self.fail = False

        def prefill_window(self, tokens, cache, *, keep_hidden, keep_last=False):
            assert not keep_hidden
            start = cache["position"] if cache else 0
            self.calls.append((start, len(tokens)))
            if self.fail:
                raise RuntimeError("failed window")
            n = start + len(tokens)
            state = {"position": n}
            for name in ATTENTION:
                bank = CompactKV(SimpleNamespace(used=n, keys=()), n)
                bank.device_index = start >= 32768
                state[name] = bank
            return ([torch.tensor([[tokens[-1]]])] if keep_last else []), state

        def window_logits(self, hidden, *, choose):
            assert choose
            self.output.fill_(int(hidden[-1]))
            return self.output

        def forward(self, tokens, cache, *, _choose=False):
            assert len(tokens) == 1 and _choose
            self.calls.append((cache["position"], 1))
            return torch.tensor(tokens), torch.tensor([tokens]), dict(cache, position=cache["position"] + 1)

    class Session:
        optimize_m1 = True

        def generate(self, prefix, count, k, stop, *args, **kwargs):
            assert k == 0
            first = token_at(prefix.next_logits)
            return [first] * (1 if first in stop else count), 0, 0

    model = load(checkpoint, device="rpu", max_seq_len=262144, optimize_m1=True)
    try:
        model._engine = Generator(Prompt())
        model._engine.decode_session = Session()
        yield model
    finally:
        model.close()


def test_shared_exact_windows_and_private_suffix(shared_model):
    from rpu_backend.adapters.qwen4_moe.native_session import ATTENTION

    model = shared_model
    calls = model._engine.model.calls
    ids = torch.ones(1, 65536, dtype=torch.long)
    ids[0, -1] = 8

    def run(cut, *, prompt=ids):
        return model.generate(prompt, max_new_tokens=3, eos_token_id=[9], shared_prefix_tokens=cut)

    assert run(61567).tolist()[0][-3:] == [8] * 3
    assert calls == [(i, 4096) for i in range(0, 65536, 4096)]
    assert model.last_metrics["reused"] == 0 and model.last_metrics["cached_prefix_tokens"] == 61440
    base = model._shared_prefix[1]
    assert all(not base.target[name].reusable() for name in ATTENTION)
    ids[0, -1] = 9
    calls.clear()
    result = run(61440)
    assert result.shape == (1, 65537) and int(result[0, -1]) == 9
    assert calls == [(61440, 4096)] and model.last_metrics["reused"] == 61440
    # Later graph outputs must not change the retained first token.
    calls.clear()
    assert run(61440, prompt=ids[:, :61440]).tolist()[0][-3:] == [1] * 3
    assert not calls and model._shared_prefix[1] is base
    assert run(61440, prompt=ids[:, :61441]).tolist()[0][-3:] == [1] * 3
    assert calls == [(61440, 1)]
    ids[0, 61439] = 2
    calls.clear()
    run(61440)
    assert calls[0][0] == 0 and model._shared_prefix[1] is not base
    assert model.last_metrics["reused"] == 0
    for index in (0, 30721):
        ids[0, index] += 1
        run(61440)
        assert model.last_metrics["reused"] == 0
    run(65536)
    assert model.last_metrics["reused"] == 0 and model.last_metrics["cached_prefix_tokens"] == 65536
    assert run(65536).shape[1] == 65537 and model.last_metrics["reused"] == 65536
    model.generate(ids, max_new_tokens=1)
    assert model._shared_prefix is None and model.last_metrics["reused"] == 0
    assert "cached_prefix_tokens" not in model.last_metrics


def test_shared_boundaries_owners_and_validation(shared_model):
    model = shared_model
    ids = torch.ones(1, 40960, dtype=torch.long)

    def run(cut):
        return model.generate(ids, max_new_tokens=2, shared_prefix_tokens=cut)

    for cut in (0, 32768, 36863):
        run(cut)
        assert model._shared_prefix is None and model.last_metrics["reused"] == 0
    run(36864)
    old = model._shared_prefix
    for invalid in (None, True, False, -1, 40961, 36864.0, "36864"):
        with pytest.raises(ValueError, match="shared_prefix_tokens"):
            run(invalid)
        assert model._shared_prefix is old
    with pytest.raises(ValueError, match="fit"):
        model.generate(ids, max_new_tokens=262144, shared_prefix_tokens=36864)
    run(36864)
    assert model.last_metrics["reused"] == 36864
    model._engine.owner = object()
    run(36864)
    assert model.last_metrics["reused"] == 0
    model._engine.decode_session = type(model._engine.decode_session)()
    run(36864)
    assert model.last_metrics["reused"] == 0
    model.clear_prefix_cache()
    assert model._shared_prefix is None
    run(36864)
    assert model.last_metrics["reused"] == 0
    model.close()
    model.clear_prefix_cache()
    assert model._shared_prefix is None


def test_shared_forward_and_session_failure(shared_model, monkeypatch):
    model = shared_model
    ids = torch.ones(1, 40960, dtype=torch.long)
    model.generate(ids, max_new_tokens=1, shared_prefix_tokens=36864)
    with monkeypatch.context() as patch:
        def dense(*args, **kwargs):
            assert model._shared_prefix is None and kwargs["dense_logits"]
            return SimpleNamespace(next_logits=torch.zeros(1, q4.VOCAB))

        patch.setattr(model._engine, "prefill", dense)
        model(ids)
    model.generate(ids, max_new_tokens=1, shared_prefix_tokens=36864)
    model._engine.model.fail = True
    with pytest.raises(RuntimeError, match="failed window"):
        model.generate(ids, max_new_tokens=1, shared_prefix_tokens=36864)
    assert model._engine is None and model._shared_prefix is None and not model.last_metrics


@pytest.mark.parametrize("fault", ["position", "device_index", "length", "used", "draft"])
def test_shared_rejects_incomplete_banks(shared_model, monkeypatch, fault):
    from dataclasses import replace
    from rpu_backend.adapters.qwen4_moe.native_session import ATTENTION

    model = shared_model
    build = model._engine.prefill

    def corrupt(*args, **kwargs):
        item = build(*args, **kwargs)
        bank = item.target[ATTENTION[-1]]
        if fault == "position":
            item.target["position"] -= 1
        elif fault == "draft":
            return replace(item, draft={})
        else:
            setattr(bank.arena if fault == "used" else bank, fault, 0)
        return item

    monkeypatch.setattr(model._engine, "prefill", corrupt)
    with pytest.raises(RPUBackendError, match="shared"):
        model.generate(torch.ones(1, 36864, dtype=torch.long), max_new_tokens=1, shared_prefix_tokens=36864)
    assert model._engine is None and model._shared_prefix is None


def test_shared_requires_m1(checkpoint, fake_runtime):
    model = load(checkpoint, device="rpu", max_seq_len=40960)
    try:
        with pytest.raises(ValueError, match="optimize_m1"):
            model.generate(torch.tensor([[7]]), max_new_tokens=1, shared_prefix_tokens=1)
    finally:
        model.close()


@pytest.mark.parametrize("remaining,tail", [
    (0, 0), (1, 256), (128, 256), (255, 256), (256, 256),
    (257, 512), (384, 512), (512, 512), (513, 1024), (4095, 4096),
])
def test_shared_keeps_isolated_blocks_out_of_both_pieces(shared_model, remaining, tail):
    model = shared_model
    n = 65536
    calls = model._engine.model.calls
    ids = torch.ones(1, n, dtype=torch.long)
    for iteration in range(2):
        calls.clear()
        model.generate(ids, max_new_tokens=1, shared_prefix_tokens=n-remaining)
        assert model.last_metrics["cached_prefix_tokens"] == n - tail
        assert model.last_metrics["reused"] == (n - tail if iteration else 0)
        assert not model.last_metrics["borrowed_kv"] and model.last_metrics["cache_cleanup_s"] >= 0
        assert not any(rows == 128 for start, rows in calls)
        if iteration:
            assert calls == ([(n-tail, tail)] if tail else [])


def test_shared_short_window_needs_matching_profile_and_length(shared_model):
    from dataclasses import replace

    model = shared_model
    assert model._shared_length(65535, 65537) == 65280
    assert model._shared_length(65534, 65535) == 65408
    assert model._shared_length(65534, 69632) == 61440
    assert model._shared_length(36863, 36864) == 0
    assert model._shared_length(40959, 40960) == 40704
    for merge in (0, 256, 384):
        model._profile = replace(model._profile, merge_rows=merge)
        assert model._shared_length(65535, 65536) == 61440


def test_shared_suffix_is_cleared_before_the_next_request(shared_model, monkeypatch):
    from rpu_backend.adapters.qwen4_moe.native_session import ATTENTION

    model = shared_model
    n = 65536
    ids = torch.ones(1, n, dtype=torch.long)
    model.generate(ids, shared_prefix_tokens=n, max_new_tokens=1)
    snap = model._shared_prefix[1]
    for key in ATTENTION:
        # The mock uses one column and 12 spare slots. Only the suffix is written.
        a = snap.target[key].arena
        a.keys = torch.zeros(n+12, 1)
        a.values = torch.zeros_like(a.keys)
        a.raw_start = n
        a.raw = torch.zeros(12, 1)
        a.pool = torch.zeros(n//4+3, 1)
    engine = model._engine
    original = engine.generate
    seen = []

    def write(prefix, count, **kwargs):
        borrowed = prefix is not snap
        seen.append(borrowed)
        for k in ATTENTION:
            a = snap.target[k].arena
            b = prefix.target[k].arena
            assert not a.pool[n//4:].count_nonzero() and not a.keys[n:].count_nonzero()
            if borrowed:
                assert b is not a and b.keys is a.keys and b.pool is a.pool
                assert b.used == a.used == n and a.borrowed
                b.keys[n:n+count-1].fill_(3)
                b.pool[n//4:n//4+1].fill_(4)
                b.used += count - 1
        if count == 5:
            raise RuntimeError("decoder aborted")
        return original(prefix, count, **kwargs)

    monkeypatch.setattr(engine, "generate", write)
    for count in (13, 2, 14):
        model.generate(ids, shared_prefix_tokens=n, max_new_tokens=count)
        assert model.last_metrics["borrowed_kv"] == (count <= 13)
    assert seen == [True, True, False]
    with pytest.raises(RuntimeError, match="decoder aborted"):
        model.generate(ids, shared_prefix_tokens=n, max_new_tokens=5)
    assert model._shared_prefix is None and model._engine is None
    for k in ATTENTION:
        a = snap.target[k].arena
        assert not a.borrowed and a.used == n
        assert not a.pool[n//4:].count_nonzero() and not a.keys[n:].count_nonzero()

@pytest.mark.parametrize("whole,tail,declared,retained", [
    (128, 3, 129, 0), (256, 3, 257, 256), (384, 1, 383, 0),
    (640, 1, 639, 0), (640, 8, 640, 640), (768, 19, 767, 512),
    (1152, 0, 1024, 512), (3968, 63, 3850, 3584), (3968, 127, 3968, 3968),
    (4096, 127, 3950, 3840), (4096, 0, 3100, 3072), (4096, 128, 4095, 0),
])
def test_shared_last_partial_window_boundaries(shared_model, whole, tail, declared, retained):
    base = 61440
    n = base + whole + tail
    cut = shared_model._shared_length(base + declared, n)
    assert cut == base + retained and cut <= min(n, base + declared)
    if cut == base or whole == retained:
        return
    assert (whole - retained) >= 256 and retained >= 256
    assert retained % 512 == 0 or (whole, retained) == (4096, 3840)


def test_shared_reuses_complete_blocks_before_a_single_token(shared_model):
    n = 61440 + 7 * 512
    ids = torch.ones(1, n+1, dtype=torch.long)
    model = shared_model
    for i in (6, 9):
        model._engine.model.calls.clear()
        ids[0, -1] = i
        out = model.generate(ids, max_new_tokens=1, shared_prefix_tokens=n)
        assert out[0, -1] == i and model.last_metrics["cached_prefix_tokens"] == n
        assert model.last_metrics["reused"] == (n if i == 9 else 0)
        if i == 9:
            assert model._engine.model.calls == [(n, 1)]
