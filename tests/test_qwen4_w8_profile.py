"""Host checks for opt-in source W8 experts in native greedy Qwen4 stacks."""
from contextlib import ExitStack, nullcontext
import json
from types import SimpleNamespace

import pytest
import torch

from rpu_backend.adapters import qwen4_moe as q4
from rpu_backend.adapters.qwen4_moe import checkpoint_weights as cw
from rpu_backend.adapters.qwen4_moe import expert_dispatch, native_session, ngram_embedding
from rpu_backend.adapters.qwen4_moe import tp_layer_graph as stack
from rpu_backend.adapters.qwen4_moe.text_model import Text
from rpu_backend.api import RPUModelForConditionalGeneration as Model
from rpu_backend.quant import qwen4_rtn_int4, qwen4_w8_experts


@pytest.mark.parametrize("bad", [
    {"w8_expert_layers": ()}, {"expert_fp8_source": None}, {"expert_fp8_source": False},
    {"expert_fp8_source": ""}, {"optimize_m1": False}, {"verify_k256": True},
    {"draft_vocab": "draft"}, {"full_w8": 1}, {"full_w8": True},
    {"full_w8": True, "w8_expert_layers": (), "w8_attention_layers": [3]},
    {"full_w8": True, "w8_expert_layers": (), "expert_fp8_source": None},
    *[{"w8_expert_layers": v} for v in (False, None, 0, "0", [True], [0., 1], [0, 0],
                                       [0, -1], [40], [39, 3], [[1]])],
])
def test_reject_bad_selection_before_opening_weights(monkeypatch, tmp_path, bad):
    options = dict(optimize_m1=True, w8_expert_layers=[0], expert_fp8_source=tmp_path)
    monkeypatch.setattr(cw, "validate", lambda root: pytest.fail("unexpected checkpoint access"))
    with pytest.raises(ValueError):
        q4.Qwen4MoeAdapter.load_pretrained(tmp_path, config=None, dtype=torch.float16, **(options | bad))


@pytest.mark.parametrize("full", [True, False])
def test_public_load_freezes_selection_and_installs_expected_precision(monkeypatch, tmp_path, full):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        architectures=[q4.ARCH], model_type="qwen4_moe", rtn_metadata={"algorithm": "RTN"})))
    source = tmp_path / "fp8"
    source.mkdir()
    monkeypatch.setattr(cw, "validate", lambda root: None)
    experts = [0, 1, 39]
    options = dict(full_w8=True) if full else dict(w8_expert_layers=experts, w8_attention_layers=[39, 3])
    model = Model.from_pretrained(str(tmp_path), optimize_m1=True, expert_fp8_source=str(source), **options)
    experts.clear()
    p = model._profile
    assert p.expert_fp8_source == source and p.full_w8 == full
    assert p.w8_expert_layers == (tuple(range(40)) if full else (0, 1, 39))
    assert p.w8_attention_layers == (() if full else (3, 39))
    assert p.merge_rows == (0 if full else 512)
    observed = {}

    def weights(root, device, **kwargs):
        observed.update(kwargs)
        return SimpleNamespace(graph=object(), release_sources=lambda: None, close=lambda: None)

    monkeypatch.setattr(cw, "Weights", weights)
    monkeypatch.setattr(ngram_embedding, "PleTable", lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(q4, "_install_m1_plan", lambda graph: None)
    for name in ("install", "install_chunk", "install_index", "install_selection"):
        monkeypatch.setattr(stack, name, lambda model: None)
    monkeypatch.setattr(native_session, "NativeDecoder", lambda *args, **kwargs: object())
    with ExitStack() as owner:
        engine = q4._install(p, 128, owner)
        assert engine.model.w.merge_rows == p.merge_rows
    assert observed["head_precision"] == ("w8" if full else "w4")
    assert observed["stack_w8"] is full
    assert observed["branch_w4"] is observed["stack_w4"] is (not full)
    assert observed["projection_precision"] == "fp16"
    assert all(observed[k] for k in ("packed_stack", "compact_gates", "fast_stack", "sparse_kv"))
    assert observed["w8_expert_layers"] == p.w8_expert_layers
    assert observed["expert_fp8_source"] == source
    model.close()


@pytest.mark.parametrize("opt", ["trace", "draft_hidden", "_verification"])
def test_no_w8_fallback(opt):
    weights = SimpleNamespace(w8_expert_layers=(0,))
    text = Text(weights, None)
    with pytest.raises(ValueError, match="greedy target"):
        text.forward([1], **{opt: {}})


def test_reject_legacy_expert_and_draft_helpers():
    weights = SimpleNamespace(w8_expert_layers=(0,))
    text = Text(weights, None)
    with pytest.raises(ValueError, match="greedy target"):
        text.draft_input(None, None)
    with pytest.raises(ValueError, match="greedy target"):
        text.draft_block(None, None)
    with pytest.raises(ValueError, match="greedy target"):
        text.draft_states(None, None, None)
    with pytest.raises(ValueError, match="greedy target"):
        stack.verify(text, None, None, None, None, None)
    with pytest.raises(ValueError, match="installed target"):
        text.moe(None, None)
    with pytest.raises(ValueError, match="installed target"):
        cw.Weights.expert(weights, None, None)
    with pytest.raises(ValueError, match="installed target"):
        cw.Weights.decode_moe(weights, None, None)


@pytest.mark.parametrize("full", [True, False])
def test_source_opens_only_for_valid_native_profiles(monkeypatch, tmp_path, full):
    monkeypatch.setattr(cw, "validate", lambda root: None)
    options = dict(grouped=True, join_projections=True, decode_graph=True, compact_gates=True,
                   stack_w4=not full, stack_w8=full, branch_w4=not full, fast_stack=True,
                   rpu_selection=True, sparse_kv=True, wide_prefill=True,
                   w8_expert_layers=tuple(range(40)) if full else (1,), expert_fp8_source=tmp_path,
                   head_precision="w8" if full else "w4")

    def open_source(path):
        assert path == tmp_path
        raise OSError("invalid FP8 source")

    monkeypatch.setattr(qwen4_rtn_int4, "Source", open_source)
    for opt in (dict(fused_draft=True), dict(compact_gates=False), dict(sparse_kv=False),
                dict(fast_stack=False), dict(qsa_decode_only=True), dict(head_precision="fp16")):
        with pytest.raises(ValueError, match="W8 experts"):
            cw.Weights(tmp_path, "rpu", **(options | opt))
    with pytest.raises(OSError, match="invalid FP8 source"):
        cw.Weights(tmp_path, "rpu", **options)


@pytest.mark.parametrize("experts,attention", [((0, 39), (3, 39)), (tuple(range(40)), ())])
def test_install_passes_exact_masks_and_never_loads_w4_for_w8(monkeypatch, experts, attention):
    w4, w8, installed = [], [], []
    source = object()

    def prepare(weights, key):
        i = int(key.split(".")[-3])
        assert i not in experts
        w4.append(i)
        return (i,) * 6

    def pack(src, i):
        assert src is source and i in experts
        w8.append(i)
        return {k: torch.tensor(j) for j, k in enumerate(("gu", "gs", "down", "ds"))}

    def param(key):
        if key.endswith("hc_norm.weight"):
            return torch.zeros(8192)
        return torch.zeros(1, 2048).expand(1 if "shared_expert_gate" in key else 256, -1)

    monkeypatch.setattr(expert_dispatch, "_prepare", prepare)
    monkeypatch.setattr(qwen4_w8_experts, "pack_expert_layer", pack)
    monkeypatch.setattr(stack, "projection_rows", lambda w, i: i)
    native_to = torch.Tensor.to

    def cpu_to(self, device=None, *args, **kwargs):
        return self if device == "rpu" else native_to(self, device, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", cpu_to)
    graph = SimpleNamespace(install_w8_experts=lambda *args: installed.append(args))
    w = SimpleNamespace(graph=graph, packed_stack=True, compact_gates=True, stack_ready=False, cache={},
                        expert_fp8_source=source, w8_attention_layers=attention, w8_expert_layers=experts,
                        gdn_aux=lambda p: [1, 2], attention_aux=lambda p, t: [1, 2, 3],
                        release_sources=lambda: None, prepare=lambda *a: ("r", "g"), param=param)
    model = SimpleNamespace(w=w, _rope_tables=())
    stack.install(model)
    stack.install(model)
    assert len(installed) == 1 and w.stack_ready and w.w8_ready
    assert w8 == list(experts) and w4 == sorted(set(range(40)) - set(experts))
    layers, ids, projections, am, em = installed[0]
    assert ids.tolist() == list(range(256)) and ids.dtype == torch.float16
    assert projections == list(range(40)) and len(layers) == 40
    assert am == sum(1 << (i // 4) for i in attention)
    assert em == sum(1 << i for i in experts)
    for i, layer in enumerate(layers):
        assert len(layer) == 6 + (i % 4 == 3) + (4 if i in experts else 6)
        if i in experts:
            assert [v.item() for v in layer[-4:]] == [0, 1, 2, 3]
