"""Check Qwen4 W8 conversion with synthetic block-scaled FP8, without the device."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rpu_backend.quant import qwen4_w8_experts as w8
from rpu_backend.runtime.weights import transform_linear_weight


class Fixture:
    def __init__(self, layer, ids):
        self.entries, self.payload, self.calls = {}, {}, []
        rng = np.random.default_rng(193)
        for i in ids:
            for role in ("gate", "up", "down"):
                name = f"model.language_model.layers.{layer}.mlp.experts.{i}.{role}_proj.weight"
                n, k = (2048, 512) if role == "down" else (512, 2048)
                codes = rng.integers(0, 127, (n, k), dtype=np.uint8)
                codes |= rng.integers(0, 2, (n, k), dtype=np.uint8) << 7
                codes[0] = 0
                factors = rng.uniform(.00001, .01, (n // 128, k // 128)).astype("<f4")
                for field, arr, kind in [(name, codes, "F8_E4M3"), (name + "_scale_inv", factors, "F32")]:
                    self.entries[field] = (None, 0, arr.nbytes, kind, list(arr.shape))
                    self.payload[field] = arr.tobytes()

    def read(self, name):
        self.calls.append(name)
        return self.payload[name]

    def expected(self, name):
        n, k = self.entries[name][4]
        data = torch.frombuffer(bytearray(self.payload[name]), dtype=torch.float8_e4m3fn)
        grid = torch.frombuffer(bytearray(self.payload[name + "_scale_inv"]), dtype=torch.float32)
        f = data.float().reshape(n // 128, 128, k // 128, 128)
        w = (f * grid.reshape(n // 128, 1, k // 128, 1)).reshape(n, k)
        step = (w.abs().amax(1) / 127).clamp_min(1e-7).half()
        return (w / step.float()[:, None]).round().clamp(-127, 127).char(), step


def test_partial_conversion_round_trip_and_tp8_order():
    source = Fixture(39, [7, 241])
    bank = w8.pack_expert_layer(source, 39, workers=2, expert_ids=[241, 7])
    assert sorted(source.calls) == sorted(source.entries)
    assert list(bank) == ["gu", "gs", "down", "ds"]
    for v, width, dtype in zip(bank.values(), (2097152, 1024, 1048576, 2048),
                               (torch.int8, torch.float16) * 2, strict=True):
        assert v.shape == (256, width) and v.dtype == dtype
        assert v.is_contiguous() and v.device.type == "cpu"
        for i in (0, 6, 8, 240, 242, 255):
            assert torch.all(v[i] == (1 if dtype == torch.float16 else 0))
    for i in (7, 241):
        prefix = f"model.language_model.layers.39.mlp.experts.{i}"
        (g, gs), (u, us), (d, ds) = [source.expected(f"{prefix}.{p}_proj.weight")
                                      for p in ("gate", "up", "down")]
        # Independently deswizzle the physical 16x32 tiles and check every
        # gate/up row and scale on each rank, including the zero-weight floor.
        gu = bank["gu"][i].reshape(8, 64, 8, 16, 32).permute(2, 0, 3, 1, 4).reshape(8, 128, 2048)
        for j, (w, scale) in enumerate(((g, gs), (u, us))):
            ranks = slice(64 * j, 64 * (j + 1))
            assert torch.equal(gu[:, ranks].reshape_as(w), w)
            assert torch.equal(bank["gs"][i].reshape(8, 128)[:, ranks].reshape(-1), scale)
        assert torch.equal(bank["ds"][i], ds) and (ds > 0).all()
        assert torch.equal(bank["down"][i], transform_linear_weight(d, 0, num_cores=8).flatten())
        assert not torch.equal(bank["down"][i], transform_linear_weight(d, 1, num_cores=8).flatten())


def test_full_layer_does_not_skip_or_reroute_any_expert(monkeypatch):
    # Avoid a second full layer in memory. Simulate only the expensive
    # quantization and permute step, retaining real batch and scatter logic.
    visited = []
    source = SimpleNamespace(entries={}, read=lambda key: None)

    def stage(_, prefixes, pool):
        ids = [int(name.split(".")[-1]) for name in prefixes]
        assert 0 < len(ids) <= w8._BATCH
        visited.extend(ids)
        vals = torch.tensor(ids).reshape(-1, 1)
        return {k: (vals % 127).to(dtype).expand(-1, width)
                for k, width, dtype in (("gu", 2097152, torch.int8), ("gs", 1024, torch.float16),
                                        ("down", 1048576, torch.int8), ("ds", 2048, torch.float16))}

    monkeypatch.setattr(w8, "_fields", lambda *_: ())
    monkeypatch.setattr(w8, "_pack_batch", stage)
    bank = w8.pack_expert_layer(source, 0)
    assert visited == list(range(256))
    for v in bank.values():
        assert torch.equal(v[:, 0].long(), torch.arange(256) % 127)
        assert torch.equal(v[:, 0], v[:, -1])


@pytest.mark.parametrize("args", [
    dict(layer=-1), dict(layer=40), dict(layer=True), dict(layer=0, workers=0),
    dict(layer=0, workers=17), dict(layer=0, workers=True), dict(layer=0, expert_ids=[]),
    dict(layer=0, expert_ids=[1, 1]), dict(layer=0, expert_ids=[0, 256]),
    dict(layer=0, expert_ids=[True]), dict(layer=0, expert_ids=[-1]),
])
def test_invalid_selection_before_read(args):
    with pytest.raises(ValueError):
        w8.pack_expert_layer(None, **args)


def test_invalid_source_never_fills_selected_rows_with_zeros():
    src = Fixture(0, [0])
    with pytest.raises(ValueError, match="expert tensor"):
        w8.pack_expert_layer(src, 0)
    name = next(iter(src.entries))
    src.payload[name] = bytes([127]) + src.payload[name][1:]
    with pytest.raises(ValueError, match="W8 scale"):
        w8._quantize(src, name.removesuffix(".weight"))
    src.payload[name] = b""
    with ExitStack() as stack, pytest.raises(EOFError):
        w8._read_batch(src, [name], {}, stack)


def test_standard_source_coalesces_adjacent_ranges_and_preserves_gaps(tmp_path):
    path = tmp_path / "sample"
    path.write_bytes(b"0123456789")
    src = w8.Source.__new__(w8.Source)
    src.entries = {"b": (path, 2, 3), "c": (path, 8, 2), "a": (path, 0, 2)}
    files = {}
    with ExitStack() as stack:
        batch = w8._read_batch(src, list(src.entries), files, stack)
        assert batch.read("a") == b"01" and batch.read("b") == b"234" and batch.read("c") == b"89"
        assert batch.read("a").obj is batch.read("b").obj
        assert batch.read("a").obj is not batch.read("c").obj
        assert len(files) == 1
        src.entries["d"] = (path, 9, 2)
        with pytest.raises(EOFError):
            w8._read_batch(src, ["d"], files, stack)
    assert files[path].closed
