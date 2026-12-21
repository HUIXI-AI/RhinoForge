"""Round-trip the optional RTN scale fit through Qwen4's GPTQ-v1 reader."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

from rpu_backend.adapters.qwen4_moe.checkpoint_weights import _check_shards, codes_and_scales
from rpu_backend.quant import qwen4_rtn_int4 as rtn


def unpack(tensors, n, k, group):
    shifts = np.arange(8, dtype=np.uint32) * 4
    words = tensors["qweight"].view(np.uint32).T
    codes = ((words[..., None] >> shifts) & 15).astype(np.float32).reshape(n, k // group, group)
    return (codes - 8) * tensors["scales"].T[..., None].astype(np.float32)


@pytest.mark.parametrize("group", [32, 128])
def test_refit_preserves_gptq_layout_and_improves_group_error(group):
    w = np.random.default_rng(44).standard_normal((64, 512), dtype=np.float32)
    w[0] = 0
    w[1, ::group] = 32
    w[2] *= 1e-9  # Some serialized FP16 scales round to zero.
    original = w.copy()
    x = w.reshape(len(w), -1, group)
    baseline = rtn.quantize(w, group)
    fitted = rtn.quantize(w, group, scale_method="mse")
    np.testing.assert_array_equal(w, original)
    assert baseline.keys() == fitted.keys() == {"g_idx", "qweight", "scales", "qzeros"}
    for name, value in fitted.items():
        assert value.shape == baseline[name].shape and value.dtype == baseline[name].dtype
        assert value.flags.c_contiguous
    for name in ("qzeros", "g_idx"):
        np.testing.assert_array_equal(baseline[name], fitted[name])
    assert np.all(fitted["qzeros"] == 0x77777777)
    np.testing.assert_array_equal(fitted["g_idx"], np.arange(w.shape[1]) // group)
    # The legacy default rounds using the original FP32 scale before storing FP16.
    peak = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(peak > 0, peak, 1) * np.float32(2 / 15)
    expected = np.clip(np.rint(x / scale), -8, 7) * scale.astype(np.float16)
    base = unpack(baseline, *w.shape, group)
    new = unpack(fitted, *w.shape, group)
    np.testing.assert_array_equal(base, expected)
    np.testing.assert_array_equal(base[0], new[0])
    assert np.all(np.isfinite(new))
    old_error = np.sum((x.astype(np.float64) - base) ** 2, axis=2)
    new_error = np.sum((x.astype(np.float64) - new) ** 2, axis=2)
    assert np.all(new_error <= old_error)
    assert new_error.sum() < old_error.sum()


@pytest.mark.parametrize("method", ["absmax", "mse"])
def test_convert_labels_expert_shards_without_changing_the_loader_contract(tmp_path, monkeypatch, method):
    root, dest = tmp_path / "source", tmp_path / "converted"
    root.mkdir()
    w = np.random.default_rng(19).standard_normal((8, 128), dtype=np.float32)
    names = [rtn.layer_names(i)[0] for i in range(41)]
    entries = {}
    for name in names:
        entries[name + ".weight"] = (None, 0, 0, "F8_E4M3", [512, 2048])
        entries[name + ".weight_scale_inv"] = (None, 0, 0, "F32", [4, 16])
    src = SimpleNamespace(root=root, entries=entries, config={}, check=lambda: None)
    # Exercise every target and draft shard with one small synthetic matrix per shard.
    monkeypatch.setattr(rtn, "layer_names", lambda i: [names[i]])
    monkeypatch.setattr(rtn, "dequantize", lambda *_: w)
    monkeypatch.setattr(rtn, "pack_ple", lambda _src, out: out.mkdir(exist_ok=True))
    monkeypatch.setattr(rtn, "dense_shards", lambda *_: 0)
    rtn.convert(src, dest, 128, 2, False, scale_method=method)
    index = json.loads((dest / rtn.INDEX).read_text())["weight_map"]
    expected = unpack(rtn.quantize(w, 128, scale_method=method), 8, 128, 128)
    assert len(index) == 4 * len(names)
    assert _check_shards(dest, set(index.values())) == method
    for name in names:
        with safe_open(dest / index[name + ".qweight"], framework="pt") as shard:
            metadata = shard.metadata()
            assert metadata["quantization_algorithm"] == "RTN"
            assert metadata.get("rtn_scale_method", "absmax") == method
            codes, scales = codes_and_scales(shard, name)
            actual = (codes.float() - 8).reshape(8, 1, 128) * scales.T.float()[..., None]
            assert torch.equal(actual, torch.from_numpy(expected))
    with pytest.raises(FileExistsError):
        rtn.convert(src, dest, 128, 2, False, scale_method=method)


def test_invalid_scale_method_cannot_start_conversion(tmp_path):
    with pytest.raises(ValueError, match="scale method"):
        rtn.convert(None, tmp_path / "new", 128, 1, False, scale_method="unknown")
    assert not (tmp_path / "new").exists()
    with pytest.raises(ValueError, match="scale method"):
        rtn.quantize(np.zeros((8, 128), dtype=np.float32), 128, scale_method="unknown")
    with pytest.raises(ValueError, match="nonfinite"):
        rtn.quantize(np.full((8, 128), np.nan, dtype=np.float32), 128, scale_method="mse")

@pytest.mark.parametrize("method", ["mse", "unknown"])
def test_legacy_and_incompatible_expert_shards_cannot_mix(tmp_path, method):
    tensors = {"marker": np.zeros(1, dtype=np.int32)}
    save_file(tensors, tmp_path / "dense.safetensors")
    save_file(tensors, tmp_path / "experts-00.safetensors", metadata={"quantization_algorithm": "RTN"})
    save_file(tensors, tmp_path / "experts-01.safetensors", metadata={"rtn_scale_method": method})
    assert _check_shards(tmp_path, ["dense.safetensors", "experts-00.safetensors"]) == "absmax"
    with pytest.raises(ValueError, match="scale methods"):
        _check_shards(tmp_path, ["experts-00.safetensors", "experts-01.safetensors"])
    if method == "unknown":
        with pytest.raises(ValueError, match="scale methods"):
            _check_shards(tmp_path, ["experts-01.safetensors"])


def test_activation_fit_preserves_g128_layout_and_compares_stored_scales():
    rng = np.random.default_rng(511)
    w = rng.normal(0, .02, (64, 512)).astype(np.float32)
    w[1] = 0
    w[2] *= 1e-9
    x = rng.normal(size=(30, 512))
    x[:, :128] = 0
    x[:, 128::19] *= 25
    x = x.astype(np.float16)
    original, calibration = w.copy(), x.copy()
    baseline = rtn.quantize(w, 128)
    mse = rtn.quantize(w, 128, scale_method="mse")
    fitted = rtn.quantize_activation_aware(w, x)
    np.testing.assert_array_equal(w, original)
    np.testing.assert_array_equal(x, calibration)
    assert fitted.keys() == baseline.keys()
    for name, value in fitted.items():
        assert value.shape == baseline[name].shape and value.dtype == baseline[name].dtype
        assert value.flags.c_contiguous
    for name in ("qzeros", "g_idx"):
        np.testing.assert_array_equal(fitted[name], baseline[name])

    # Reconstruct the diagonal objective from the calibration rows and
    # decode the actual serialized nibbles independently of the fitter.
    energy = np.square(x.astype(np.float64)).sum(0).reshape(-1, 128)
    mean = energy.mean(axis=1, keepdims=True)
    relative = np.divide(energy, mean, out=np.ones_like(energy), where=mean > 0)
    weights = ((len(x) * relative + 16) / (len(x) + 16)).astype(np.float32)

    def loss(packed):
        diff = w.reshape(len(w), -1, 128) - unpack(packed, *w.shape, 128)
        return (np.square(diff.astype(np.float64)) * weights).sum(-1)

    actual = loss(fitted)
    assert np.isfinite(actual).all()
    for other in (baseline, mse):
        previous = loss(other)
        assert np.all(actual <= previous)
        assert np.any(actual < previous)
    np.testing.assert_array_equal(actual[:, 0], loss(mse)[:, 0])


def test_uniform_or_missing_calibration_returns_exact_mse_quartet():
    w = np.random.default_rng(12).normal(size=(16, 256)).astype(np.float32)
    expected = rtn.quantize(w, 128, scale_method="mse")
    for rows in (np.empty((0, 256)), np.zeros((8, 256)), np.ones((3, 256))):
        result = rtn.quantize_activation_aware(w, rows)
        for name, expected_tensor in expected.items():
            assert result[name].tobytes() == expected_tensor.tobytes()


def test_activation_fit_rejects_invalid_data_before_quantization():
    w = np.ones((8, 128), dtype=np.float32)
    x = np.ones((4, 128), dtype=np.float16)
    for invalid in (w.astype(np.float16), w[:7], w[:, :-1], w[0], w[:0], w * np.nan):
        with pytest.raises(ValueError, match="weights"):
            rtn.quantize_activation_aware(invalid, x)
    for invalid in (x[0], x[:, :-1], x.astype(np.int8), x * np.inf, np.full(x.shape, 1.e300)):
        with pytest.raises(ValueError, match="calibration"):
            rtn.quantize_activation_aware(w, invalid)
    with pytest.raises(ValueError, match="scale method"):
        rtn.quantize(w, 128, scale_method="active")
