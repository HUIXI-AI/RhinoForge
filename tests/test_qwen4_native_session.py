"""CPU checks for Qwen4 greedy prefill and native state publication with graph doubles."""

from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pytest
import torch
from torch import Tensor


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_m1_token_embeddings_survive_shard_release_but_not_close(dtype):
    from contextlib import ExitStack
    from rpu_backend.adapters.qwen4_moe.checkpoint_weights import BASE, Weights

    w = Weights.__new__(Weights)
    w._embedding, w.files, w.maps, w.cache = None, {}, ExitStack(), {}
    source = torch.arange(24, dtype=dtype).reshape(6, 4)
    reads = []
    w.raw = lambda key: reads.append(key) or source
    ids = torch.tensor([5, 0, 5])
    expected = source[ids].float()
    assert w.token_embeddings().data_ptr() == source.data_ptr()
    assert torch.equal(w.embed(ids), expected)
    assert not w.cache
    w.release_sources()
    assert w._embedding is None
    owned = w.token_embeddings(resident=True)
    assert owned.dtype == source.dtype and owned.data_ptr() != source.data_ptr()
    source.zero_()
    w.release_sources()
    assert w.token_embeddings(resident=True) is owned and w.token_embeddings() is owned
    assert torch.equal(w.embed(ids), expected)
    assert reads == [BASE + "embed_tokens.weight"] * 2
    w.close()
    assert not w.cache and w._embedding is None


@pytest.mark.parametrize("length", [1, 64, 65, 66, 127, 128, 129, 256, 662, 663, 8192, 8193])
def test_m1_compact_head_preserves_final_mixer_and_first_token(monkeypatch, length):
    from rpu_backend.adapters.qwen4_moe import tp_layer_graph
    from rpu_backend.adapters.qwen4_moe.speculative_decode import Generator, token_at
    from rpu_backend.adapters.qwen4_moe.text_model import Text

    def scores(head):
        assert head.shape == (1, 2048)
        logits = torch.zeros(1, 128)
        logits[0, int(head[0, 0]) % 127] = logits[0, -1] = 1
        return logits

    def choose(head, params, scales):
        assert params == list(range(8)) and scales == list(range(8, 16))
        return scores(head).argmax(dim=1)

    def hidden(end, rows):
        return torch.arange(end - rows + 1, end + 1).float().view(rows, 1, 1).expand(rows, 4, 2048)

    class Model(Text):
        def __init__(self):
            weights = SimpleNamespace(
                packed_stack=True, grouped=True, sparse_kv=True, wide_prefill=True, qsa_decode_only=False,
                stack_prefill=True, stack_decode=True, w8_ready=True, linear_calls=0,
                graph=SimpleNamespace(choose=choose), dense_parts=lambda name: [(i, i + 8) for i in range(8)],
                linear=lambda head, name: scores(head), release_sources=lambda: None,
            )
            table = SimpleNamespace(initial=(2, 2), lookup=lambda t, h: (None, h), schedule=lambda t, h: None)
            super().__init__(weights, table, 32768)
            self.mixer_rows = []

        def prefill_window(self, tokens, cache, *, keep_hidden, keep_last=False):
            assert not keep_hidden
            end = (cache or {}).get("position", 0) + len(tokens)
            return ([hidden(end, 128)] if keep_last else []), dict(position=end)

        def input_rows(self, tokens, start):
            return hidden(start + len(tokens), len(tokens))[:, 0]

        def hc(self, x, name, final=False):
            assert final
            self.mixer_rows.append(len(x))
            return x[:, 0]

    for method in ("prefill_tail", "prefill", "decode"):
        monkeypatch.setattr(tp_layer_graph, method, lambda model, x, *args: x)
    baseline, optimized = Generator(Model()), Generator(Model())
    optimized.decode_session = SimpleNamespace(optimize_m1=True)
    prompt = [3] * length
    dense = baseline.prefill(prompt)
    compact = optimized.prefill(prompt)
    assert baseline.model.mixer_rows == optimized.model.mixer_rows
    assert dense.next_logits.shape == (1, 128)
    assert compact.next_logits.shape == (1,) and compact.next_logits.dtype == torch.long
    assert token_at(dense.next_logits) == token_at(compact.next_logits) == length % 127
    assert torch.equal(dense.hidden, compact.hidden)
    assert optimized.prefill(prompt, prefix=compact) is compact


def test_mtp_must_not_enable_greedy_optimization():
    from rpu_backend.adapters.qwen4_moe.native_session import NativeDecoder

    with pytest.raises(ValueError, match="greedy"):
        NativeDecoder(None, True, optimize_m1=True)


class _Target(torch.nn.Module):
    """Model the private graph ABI with one counter per recurrent layer."""

    def __init__(self):
        super().__init__()
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("joined", torch.zeros((), dtype=torch.long))
        self.register_buffer("lexical", torch.zeros((), dtype=torch.long))

    @torch.jit.export
    def stack(self, x: Tensor, first: int, count: int, pos: int, state: list[Tensor]) -> list[Tensor]:
        if first == 40:
            return [torch.zeros(1, 8192)]
        if count == 39:
            assert first == 1 and pos < 8192 and x.size(0) == 1
            self.joined.add_(1)
        out = [x.clone()]
        cursor = 0
        for layer in range(first, first + count):
            if layer % 4 == 3:
                assert state[cursor].dim() == (3 if pos >= 8192 else 7)
                cursor += 4
            else:
                assert int(state[cursor].item()) == pos
                for row in range(x.size(0)):
                    out.append(state[cursor] + row + 1)
                cursor += 1
        assert cursor == len(state)
        return out

    @torch.jit.export
    def stack_update_gdn_(self, x: Tensor, first: int, count: int, pos: int, state: list[Tensor]) -> list[Tensor]:
        # A mutating double catches accidental writes into caller-owned prefixes.
        assert x.size(0) == 1
        self.updates.add_(1)
        if count == 39:
            assert first == 1 and pos < 8192 and x.size(0) == 1
            self.joined.add_(1)
        out = [x.clone()]
        cursor = 0
        for layer in range(first, first + count):
            if layer % 4 == 3:
                assert state[cursor].dim() == (3 if pos >= 8192 else 7)
                cursor += 4
            else:
                bank = state[cursor]
                assert int(bank.item()) == pos
                out.append(bank.add_(1))
                cursor += 1
        assert cursor == len(state)
        return out

    @torch.jit.export
    def stack_ple(self, embedding: Tensor, lexical: Tensor, weights: list[Tensor], pos: int,
                  gdn: Tensor, reuse: bool) -> list[Tensor]:
        assert embedding.shape == [1, 2048] and lexical.shape == [1, 2048]
        assert len(weights) == 2
        self.lexical.add_(1)
        x = embedding.repeat(1, 4)
        rows = self.stack_update_gdn_(x, 0, 1, pos, [gdn]) if reuse else self.stack(x, 0, 1, pos, [gdn])
        return [torch.cat([rows[0], torch.zeros(1, 10240)], dim=1), rows[1]]

    @torch.jit.export
    def hc_spm(self, x: Tensor, w: Tensor, v: Tensor, u: Tensor, bias: Optional[Tensor]) -> list[Tensor]:
        return [x[:, 0, :]]

    @torch.jit.export
    def quantized(self, x: Tensor, w: list[Tensor], s: list[Tensor]) -> Tensor:
        return torch.zeros(x.size(0), 10240)

    @torch.jit.export
    def choose(self, x: Tensor, w: list[Tensor], s: list[Tensor]) -> Tensor:
        return x[:, 0].long() + 1

    @torch.jit.export
    def compact_pages(self, k: Tensor, v: Tensor, n: Tensor, m: Tensor):
        pass

    @torch.jit.export
    def compact_copy(self):
        raise AssertionError("unexpected compact growth")

    @torch.jit.export
    def choose_draft(self, x: Tensor, w: list[Tensor], s: list[Tensor]) -> Tensor:
        return torch.zeros(1, dtype=torch.long)

    @torch.jit.export
    def correct_draft(self, x: Tensor, pos: int, state: list[Tensor]):
        assert len(state) == 4


def test_ple_publish_matches_fp32_concatenation(tmp_path):
    """Compare the real single-row packer with a CPU view of the five DMA rows."""
    from torch.utils.cpp_extension import load

    graph = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_decode_graph.cpp").read_text()
    start = graph.index("    static bool pack_row(")
    method = graph[start:graph.index("    void publish(", start)]
    entry = tmp_path / "ple_input.cpp"
    entry.write_text(r"""
#include <torch/extension.h>
#include <cstring>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
constexpr int hidden = 2048;
bool cpu_float(const at::Tensor& tensor) {
    return tensor.device().is_cpu() && tensor.scalar_type() == at::kFloat;
}
struct Slot {
    at::Tensor x, input_view, counts;
    int syncs = 0;
    void sync_host_dma(const at::Tensor& buffer) {
        TORCH_CHECK(buffer.data_ptr() == x.data_ptr() && buffer.numel() == 5 * hidden, "wrong slot");
        ++syncs;
    }
""" + method + r"""
};
void pack(at::Tensor slot, at::Tensor embedding, at::Tensor lexical) {
    Slot b{slot, slot.view({1, 5 * hidden}), {}};
    b.publish_ple(embedding, lexical);
    TORCH_CHECK(b.syncs == 1, "expected one publication");
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack", &pack);
    m.def("unpack", &Slot::unpack_row);
}
""")
    module = load(name="qwen4_ple_input", sources=[str(entry)], build_directory=str(tmp_path))
    rng = torch.Generator().manual_seed(1024)
    rows = torch.randn((3, 4096), generator=rng)
    inputs = [rows[:1, :2048], rows[1:2, ::2], rows[2:, 5:2053], rows[:1, :1].expand(1, 2048)]
    inputs[0][0, :6] = torch.tensor([-0., 0., 2.**-24, 65504., -65504., 1. + 2.**-11])
    storage = torch.full((1, 10240 + 32), -14., dtype=torch.float16)
    slot = storage[:, 16:-16]
    with torch.inference_mode():
        for n in (2048, 8192, 18432):
            source = torch.randn((1, n), generator=rng).half()
            result = module.unpack(source)
            assert torch.equal(result.view(torch.int32), source.float().view(torch.int32))
            assert result.shape == source.shape
            assert result.data_ptr() != source.data_ptr()
        for row in inputs:
            module.pack(slot, row, row)
            expected = torch.cat([row] * 5, dim=1).half()
            assert torch.equal(slot.view(torch.int16), expected.view(torch.int16))
    for embedding in inputs:
        for lexical in inputs:
            module.pack(slot, embedding, lexical)
            expected = torch.cat([embedding] * 4 + [lexical], dim=1).half()
            assert torch.equal(slot.view(torch.int16), expected.view(torch.int16))
            assert (storage[:, :16] == -14.).all() and (storage[:, -16:] == -14.).all()


def test_real_native_session_commits_only_consumed_rows(tmp_path, monkeypatch):
    """Compile the production session on the host, with a CPU PLE and TorchScript graph."""
    from torch.utils.cpp_extension import load
    from rpu_backend import _cpp_ext
    from rpu_backend.adapters.qwen4_moe import native_session as native
    from rpu_backend.adapters.qwen4_moe.speculative_decode import Generator, Prefix, token_at

    entry = tmp_path / "session.cpp"
    entry.write_text(
        '#include "qwen4_native_session.cpp"\n'
        'at::Tensor read_ple(py::dict d, const IDs &tokens, History history) {\n'
        '    if (d.contains("ple_fd")) {\n'
        '        auto reader = std::make_shared<qwen4_ple::RowReader>(4); reader->start();\n'
        '        d["ple_reader"] = py::cast(reader); }\n'
        '    return LexicalTable(d).read(tokens, history); }\n'
        'at::Tensor qwen4_hc_sigmoid_cpu();\n'
        'at::Tensor qwen4_hc_fold_half_cpu(const at::Tensor&, const at::Tensor&, const at::Tensor&);\n'
        'at::Tensor qwen4_hc_norm_m1_cpu(const at::Tensor&, const at::Tensor&);\n'
        'at::Tensor qwen4_hc_fold_m1_cpu(const at::Tensor&, const at::Tensor&);\n'
        'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { bind_qwen4_session(m);\n'
        'py::class_<qwen4_ple::RowReader, std::shared_ptr<qwen4_ple::RowReader>>(m, "Rows", py::module_local());\n'
        'm.def("fold_16", &qwen4_hc_fold_half_cpu); m.def("hc_table", &qwen4_hc_sigmoid_cpu);\n'
        'm.def("embed_one", &embed_one);\n'
        'm.def("read_ple", &read_ple); m.def("hc_fold", &qwen4_hc_fold_m1_cpu);\n'
        'm.def("step_", &qwen4_ple_m1_cpu_); m.def("hc_norm", &qwen4_hc_norm_m1_cpu); }\n'
    )
    src = Path(__file__).resolve().parents[1] / "src/ops"
    module = load(name="qwen4_host_session", sources=[str(entry), str(src / "qwen4_host_projections.cpp")],
                  build_directory=str(tmp_path), extra_include_paths=[str(src), str(src.parent)])
    monkeypatch.setattr(_cpp_ext, "Qwen4Session", module.Qwen4Session, raising=False)
    # Network-backed single-row reads use pread on the prefill pool.
    # Compare different orderings, EOS histories, out-of-order lookups
    # and short reads, with nonzero offsets in every head after the first.
    codes = np.random.default_rng(442).integers(0, 256, (16 * 7, 128), dtype=np.uint8)
    lut = (np.arange(256) * 0.25 - 32).astype(np.float16)
    meta = dict(table=codes, lookup=lut, multipliers=[11111, 22222, 33333], sizes=[7] * 16,
                offsets=list(range(0, 16 * 7, 7)), eos=3, budget=8192)
    with (tmp_path / "lexical").open("w+b") as stream:
        stream.write(codes.tobytes())
        stream.flush()
        parallel = dict(meta, ple_fd=stream.fileno())
        for tokens, past in (([17], [1, 2]), ([3, 7, 1, 2], [2, 3]), ([7], [0, 3])):
            ref = module.read_ple(meta, tokens, past)
            actual = module.read_ple(parallel, tokens, past)
            assert torch.equal(ref, actual)
        stream.truncate(0)
        with pytest.raises(RuntimeError, match="parallel PLE read failed"):
            module.read_ple(parallel, [7], [0, 3])
    # Compare two complete rotations and a partial third one against the
    # chronological implementation, with real nonzero convolution taps.
    rng = torch.Generator().manual_seed(471)
    def sample(*shape):
        return torch.randn(*shape, generator=rng)

    # Offset views share storage with the packed output or gain table.
    # Keep the ATen reduction order and never write back to either view.
    for offset, magnitude in [(0, 1.), (1, 1.e-11), (3, 1.e12), (5, 0.)]:
        data = sample(1, 18432) * magnitude
        gains = sample(8192 + offset)
        x = data[:, offset:offset + 8192].view(1, 4, 2048)
        gain = gains[offset:].view(4, 2048)
        saved = data.clone(), gains.clone()
        norm = x.square().mean(-1, True).add_(1.e-6).rsqrt_()
        expected = x.mul(norm).mul_(gain).view(1, 8192)
        actual = module.hc_norm(x, gain)
        with torch.inference_mode():
            inferred = module.hc_norm(x, gain)
            assert torch.equal(inferred.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        actual.fill_(37.)
        assert torch.equal(data, saved[0]) and torch.equal(gains, saved[1])

    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(32, 2048)
    packed = bits.view(torch.bfloat16)
    for index in range(32):
        row = module.embed_one(packed, index)
        expected = bits[index:index+1].to(torch.int32) << 16
        assert torch.equal(row.view(torch.int32), expected)
    for matrix in (packed[:, ::2], packed._neg_view(), packed[:, :1024].contiguous(),
                   packed.float(), packed[:3].half(), packed.t()):
        row = module.embed_one(matrix, 1)
        ref = matrix[1:2].float()
        assert torch.equal(row.view(torch.int32), ref.view(torch.int32))
    for invalid in (-1, 32):
        with pytest.raises(RuntimeError, match="invalid Qwen4 token"):
            module.embed_one(packed, invalid)

    # The one-row fold keeps ATen product rounding and four-stream order.
    for magnitude in (0., 1.e-39, 1., 1.e15):
        z = sample(1, 8195)[:, 3:] * magnitude
        z[:, ::4] = -0.
        blend = sample(1, 8192).half().float().sigmoid_()
        original = z.clone(), blend.clone()
        expected = (z * blend).view(1, 4, 2048).mean(1)
        actual = module.hc_fold(z, blend)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(z, original[0]) and torch.equal(blend, original[1])
        assert actual.data_ptr() != z.data_ptr() and actual.data_ptr() != blend.data_ptr()

    # Verify the native FP32 sigmoid against every FP16 bit pattern.
    # NaNs keep their class and every other value must match bit for bit.
    raw = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    table = module.hc_table()
    expected = torch.cat([row.float().sigmoid_() for row in raw.split(8192)])
    assert torch.equal(torch.isnan(table), torch.isnan(expected))
    known = ~torch.isnan(expected)
    assert torch.equal(table[known].view(torch.int32), expected[known].view(torch.int32))
    table_copy = table.clone()
    for codes in raw.split(8192):
        # Adjacent codes exercise cancellation, denormals, and signed zero.
        x = sample(1, 8195)[:, 3:]
        gates = codes.nan_to_num(nan=0., posinf=float("inf"), neginf=-float("inf")).view(1, 8192)
        ref = module.hc_fold(x, gates.float().sigmoid_())
        got = module.fold_16(x, gates, table)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
        assert got.data_ptr() != x.data_ptr() and got.data_ptr() != gates.data_ptr()
    assert torch.equal(table.view(torch.int32), table_copy.view(torch.int32))
    with pytest.raises(RuntimeError, match="invalid HC lookup view"):
        module.fold_16(x, gates, table._neg_view())
    with pytest.raises(RuntimeError, match="invalid HC lookup view"):
        module.fold_16(x._neg_view(), gates, table)
    with pytest.raises(RuntimeError, match="FP16 HC row"):
        module.fold_16(x, gates._neg_view(), table)
    with pytest.raises(RuntimeError, match="FP16 HC row"):
        module.fold_16(x, gates.float(), table)
    with pytest.raises(RuntimeError, match="FP32 tensor"):
        module.fold_16(x, gates, table[:8192])

    # Exercise the whole ring at aligned and unaligned FP32 offsets. Every
    # step must read tap -9 before overwriting its slot, including wraparound.
    for offset in (0, 1, 3):
        def sliced(rows, width):
            storage = sample(rows * width + 2 * offset)
            return storage[offset:offset + rows * width].view(rows, width)

        history = sample(9, 8192)
        private = sliced(9, 8192).copy_(history)
        before = private.data_ptr()
        native_ring = torch.empty(9 * 8192 + offset)[offset:].view(9, 8192).copy_(history)
        ring_ptr = native_ring.data_ptr()
        gains = sliced(3, 8192).view(3, 4, 2048)
        taps = sliced(4, 8192)
        saved_gain, saved_taps = gains.clone(), taps.clone()
        for step in range(27):
            joined = sliced(1, 18432)
            if step in (0, 9, 17):
                joined.zero_()
                joined[:, 0::8] = -0.
            elif step % 4 == 0:
                joined.mul_(1.e-5)
            elif step % 4 == 1:
                joined.copy_(joined.half().float())
            saved = joined.clone()
            args = (joined[:, :8192].view(1, 4, 2048), joined[:, 8192:16384], joined[:, 16384:], gains, taps)
            expected, history = torch.ops.rpu.qwen4_ple_mix(*args, history)
            actual = module.step_(*args, private, step % 9)
            with torch.inference_mode():
                inferred = module.step_(*args, native_ring, step % 9)
                assert native_ring.data_ptr() == ring_ptr and inferred.data_ptr() != ring_ptr
                assert torch.equal(inferred.view(torch.int32), actual.view(torch.int32))
                assert torch.equal(native_ring.view(torch.int32), private.view(torch.int32))
            assert before == private.data_ptr()
            assert actual.is_contiguous() and actual.data_ptr() != private.data_ptr()
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
            assert torch.equal(private.roll(-(step + 1) % 9, 0).view(torch.int32), history.view(torch.int32))
            assert torch.equal(saved.view(torch.int32), joined.view(torch.int32))
        assert torch.equal(saved_gain.view(torch.int32), gains.view(torch.int32))
        assert torch.equal(saved_taps.view(torch.int32), taps.view(torch.int32))
    with pytest.raises(RuntimeError, match="cursor"):
        module.step_(*args, private, 9)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="cursor"):
        module.step_(*args, native_ring, 9)
    graph = torch.jit.script(_Target())
    stub = torch.zeros(1)
    weights = SimpleNamespace(
        graph=graph._c, joint_parts=lambda *args: ([stub, stub], None), dense_parts=lambda name: [(stub, stub)],
        hc_weights=lambda *args: [stub] * 3,
        param=lambda name: (torch.zeros(2048) if "norm_embedding" in name else
                            torch.zeros(8192, 1, 4) if "conv1d" in name else torch.zeros(4, 1, 2048)),
        token_embeddings=lambda *, resident: torch.arange(32).reshape(-1, 1).expand(-1, 2048).float(),
    )
    table = SimpleNamespace(table=np.zeros((16, 128), np.uint8), lut=np.zeros(256, np.float16),
                            mult=np.arange(3), sizes=np.ones(16, np.int64), offsets=np.arange(16),
                            eos=0, row_budget=8192, touched=0)
    pages = torch.zeros(1, 512, 1, 1, 1, 1, 1)
    banks = [pages, pages.clone(), torch.zeros(8192, 128), torch.zeros(2048, 128)]
    for options in ({}, {"optimize_m1": True}):
        gen = Generator(SimpleNamespace(limit=32768, w=weights, table=table))
        decoder = native.NativeDecoder(gen, False, **options)
        def bank(old, start, shifted):
            if isinstance(old, native.CompactKV):
                a = old.arena
                return a, [a.keys, a.values, a.raw, a.pool]
            return SimpleNamespace(keys=pages), banks

        decoder._bank = bank
        graph.updates.zero_()
        graph.joined.zero_()
        graph.lexical.zero_()
        gen.decode_session = decoder
        start = 8191
        target = {name: torch.tensor(start) for name in native.LINEAR}
        target.update({name: None for name in native.ATTENTION})
        initial_ple = torch.arange(9.).view(-1, 1).expand(9, 8192).contiguous()
        target.update({native.PLE: initial_ple.clone(), "ids": (5, 6), "position": start})
        prefix = Prefix((3,) * start, target, None, stub, torch.tensor([7]), gen.owner)
        published, sent = [], []
        ids, stats = gen.generate(prefix, 5, stop=[9], on_prefix=published.append,
                                  progress=lambda row: sent.append(row.copy()))
        assert ids == [7, 8, 9] and sent == [[7], [7, 8]]
        assert stats["accepted"] == stats["proposed"] == 0
        snapshot, = published
        assert snapshot.ids == prefix.ids + (7, 8)
        assert snapshot.target["ids"] == (7, 8) and token_at(snapshot.next_logits) == 9
        def check_history(result, committed):
            expected = torch.zeros_like(initial_ple)
            expected[:-committed].copy_(initial_ple[committed:])
            assert torch.equal(result.target[native.PLE], expected)
            assert torch.equal(target[native.PLE], initial_ple)

        check_history(snapshot, 2)
        assert all(snapshot.target[name].item() == 8193 for name in native.LINEAR)
        assert all(target[name].item() == start for name in native.LINEAR)
        assert all(isinstance(snapshot.target[name], native.CompactKV) for name in native.ATTENTION)
        # Resume from an exported prefix. No later step may change this snapshot.
        follow = []
        more, _ = gen.generate(snapshot, 4, on_prefix=follow.append)
        assert more == [9, 10, 11, 12]
        check_history(snapshot, 2)
        check_history(follow[0], 5)
        assert all(follow[0].target[name].item() == 8196 for name in native.LINEAR)
        # Only the first step uses a paged KV layout. After 8192 the
        # first layer still shares the PLE graph, the other layers split.
        assert graph.joined.item() == (1 if options else 0)
        assert graph.lexical.item() == (5 if options else 0)
        assert graph.updates.item() == (9 if options else 0)
        assert all(snapshot.target[name].item() == 8193 for name in native.LINEAR)
        assert all(target[name].item() == start for name in native.LINEAR)
        sent.clear()
        with pytest.raises(ConnectionAbortedError):
            gen.generate(prefix, 5, on_prefix=published.append, progress=lambda row: sent.append(row.copy()),
                         cancelled=lambda: bool(sent))
        assert published[-1].ids == prefix.ids + (7,)
        check_history(published[-1], 1)
        assert all(type(published[-1].target[name]) is native.DeviceKV for name in native.ATTENTION)
        assert snapshot.hidden[0, 0, 0].item() == 8

        if options:
            # Stay paged across 2051. Exercise both fresh and in-place GDN
            # with the joined 39-layer graph and keep the input prefix intact.
            graph.joined.zero_()
            graph.lexical.zero_()
            graph.updates.zero_()
            source = dict(target, position=2049)
            source.update({name: torch.tensor(2049) for name in native.LINEAR})
            paged = Prefix((3,) * 2049, source, None, stub, torch.tensor([7]), gen.owner)
            decoded, _ = gen.generate(paged, 5, on_prefix=published.append)
            assert decoded == [7, 8, 9, 10, 11]
            assert graph.joined.item() == 4 and graph.lexical.item() == 4
            assert graph.updates.item() == 6
            assert all(source[name].item() == 2049 for name in native.LINEAR)
            assert all(published[-1].target[name].item() == 2053 for name in native.LINEAR)

        graph.joined.zero_()
        graph.lexical.zero_()
        source = dict(target, position=1, ids=(0, 3))
        source.update({name: torch.tensor(1) for name in native.LINEAR})
        single = Prefix((3,), source, None, stub, torch.tensor([7]), gen.owner)
        decoded, metrics = gen.generate(single, 3, on_prefix=published.append)
        assert decoded == [7, 8, 9]
        assert published[-1].ids == (3, 7, 8) and published[-1].target["ids"] == (7, 8)
        assert metrics["accepted"] == metrics["proposed"] == 0
        assert graph.joined.item() == graph.lexical.item() == (2 if options else 0)
        assert all(source[name].item() == 1 for name in native.LINEAR)
        assert all(published[-1].target[name].item() == 3 for name in native.LINEAR)

    # Tuned K=1 stays on the original speculative branch. The fixed proposal
    # is accepted after 7 and rejected after 9, then the target supplies 10.
    weights.cache = {"draft_vocab": (torch.tensor([8]), [stub], [stub])}
    gen = Generator(SimpleNamespace(limit=32768, w=weights, table=table))
    decoder = native.NativeDecoder(gen, True)
    decoder._bank = lambda old, start, shifted: (SimpleNamespace(keys=pages), banks)
    gen.decode_session = decoder
    target.update({name: torch.tensor(128) for name in native.LINEAR})
    target.update({native.PLE: torch.zeros(9, 8192), "position": 128})
    prefix = Prefix((3,) * 128, target, {native.MTP: None}, torch.zeros(1, 4, 2048), torch.tensor([7]), gen.owner)
    ids, stats = gen.generate(prefix, 5, k=1, experimental_batch=True, on_prefix=published.append)
    assert ids == [7, 8, 9, 10, 11]
    assert stats["accepted"] == 1 and stats["proposed"] == 2
    assert published[-1].ids == prefix.ids + (7, 8, 9)
    assert published[-1].draft["position"] == 130
