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
    {"merge_rows": 127}, {"draft_vocab": "unused", "optimize_m1": True},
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

        return SimpleNamespace(model=SimpleNamespace(limit=limit), prefill=prefill, generate=generate)

    monkeypatch.setattr(q4, "_install", setup)
    return events


def test_single_install_replay_and_close(checkpoint, fake_runtime):
    model = load(checkpoint, device="rpu", max_seq_len=5120)
    try:
        assert model.to("rpu") is model
        assert fake_runtime == ["device", "REF", "install"]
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
