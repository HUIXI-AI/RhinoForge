"""Check the native QSA patch list, independently of device timing."""

import os
from pathlib import Path
import subprocess


def test_shared_mask_keeps_one_token_kv_cursor(tmp_path):
    ops = Path(__file__).resolve().parents[1] / "src" / "ops"
    source = tmp_path / "replay.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>
enum class GraphNodeKind { Kernel };
enum class KernelId {
    PARTIAL_MROPE, LLAMA_INSERT_KCACHE, LLAMA_INSERT_VCACHE, LLAMA_INSERT_KCACHE_V16,
    LLAMA_INSERT_VCACHE_V16, SDPA_FLASH_ATTN_SPM
};
struct Node {
    std::optional<KernelId> kernel_id;
    size_t kernel_idx;
    std::string kernel_name;
    GraphNodeKind kind = GraphNodeKind::Kernel;
    const Node& as_kernel() const { return *this; }
};
struct Plan {
    std::vector<Node>* steps;
    size_t segments_size() const { return 1; }
};
struct RegisterPatch { size_t index; unsigned reg, value, bytes; };
struct RpuKernelGraph {
    std::vector<Node> nodes;
    std::vector<RegisterPatch> patches;
    bool census = false;
    int generation = 1;
    int build_generation() const { return generation; }
    Plan replay_plan() { return {&nodes}; }
    bool kernel_register_census_active() const { return census; }
    void skip_op_stream_for_fast_replay() { assert(false); }
    void skip_op_stream_with_patches(const std::vector<RegisterPatch>& p, std::vector<int>) { patches = p; }
    unsigned get(size_t index, unsigned reg) {
        for (auto p : patches) {
            assert(p.bytes == 4);
            if (p.index == index && p.reg == reg) return p.value;
        }
        assert(false);
        return 0;
    }
};
#include "qwen4_graph_replay.inc"
int main() {
    RpuKernelGraph g;
    for (size_t i = 0; i < 4; ++i) g.nodes.push_back({KernelId::PARTIAL_MROPE, i});
    g.nodes.push_back({KernelId::LLAMA_INSERT_KCACHE, 4});
    g.nodes.push_back({KernelId::LLAMA_INSERT_VCACHE, 5});
    g.nodes.push_back({KernelId::SDPA_FLASH_ATTN_SPM, 6});
    StackReplay replay;
    for (unsigned variant : {0, 8, 4, 2, 12, 22}) {
        const unsigned readers = variant >= 12 ? 2 : variant;
        if (variant == 22) {
            g.nodes.back() = {std::nullopt, 6, "qwen4_sdpa_m1_split"};
            g.nodes.push_back({std::nullopt, 7, "qwen4_sdpa_m1_merge"});
        }
        if (variant == 12) g.nodes.back() = {std::nullopt, 6, "qwen4_sdpa_m1_tp2"};
        const bool pair = readers != 0;
        StackReplay::Request r{3, 2051, {4096, 8192}, true};
        r.paired_heads = pair;
        r.kv_readers = pair ? readers : 8;
        replay.bind(g, r);
        for (unsigned pos : {2051, 4095, 4096, 4097, 5119, 5120, 5121, 8191}) {
            r.position = pos;
            assert(replay.replay(g, r));
            assert(g.patches.size() == (variant == 22 ? 16 : 11));
            if (variant == 22)
                for (auto off : {0, 4, 16, 28, 30}) assert(g.get(6, off) == g.get(7, off));
            for (int i = 0; i < 4; ++i) assert(g.get(i, 8) == (i == 1 ? pos / 4 * 4 : pos));
            assert(g.get(4, 0) == pos && g.get(5, 0) == pos);
            const auto prefix = pair ? pos + 1 - 16 / readers : pos;
            const auto pages = (pos + 16) / 16;
            assert(g.get(6, 0) == pos + 1 && g.get(6, 16) == prefix);
            assert(g.get(6, 4) == (pages | (((prefix + 15) / 16) << 16)));
            for (auto reg : {28, 30}) assert(g.get(6, reg) == ((pages << 16) | 16));
        }
        if (variant == 22) {
            // An incomplete replay plan must never update just one of the two lengths.
            for (unsigned bad = 0; bad < 5; ++bad) {
                auto bad_graph = g;
                auto request = r;
                if (bad == 0) bad_graph.nodes.pop_back();
                if (bad == 1) bad_graph.nodes.erase(bad_graph.nodes.begin() + 6);
                if (bad == 2) std::swap(bad_graph.nodes[6], bad_graph.nodes[7]);
                if (bad == 3) request.kv_readers = 4;
                if (bad == 4) request.paired_heads = false;
                StackReplay rejected;
                rejected.bind(bad_graph, request);
                assert(!rejected.replay(bad_graph, request));
            }
        }
        auto other = r;
        other.kv_readers = r.kv_readers == 2 ? 4 : 2;
        assert(!replay.replay(g, other));
        other = r;
        other.paired_heads = !pair;
        assert(!replay.replay(g, other));
        other = r;
        other.kv[0] += 4096;
        assert(!replay.replay(g, other));
        g.census = true;
        assert(!replay.replay(g, r));
        g.census = false;
        ++g.generation;
        assert(!replay.replay(g, r));
    }
}
""")
    probe = tmp_path / "replay"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(ops),
                    str(source), "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_publish_bias_updates_visible_ddr_per_graph_slot(tmp_path):
    """Compare every byte published by the native QSA mask update with a fresh causal mask."""
    ops = Path(__file__).resolve().parents[1] / "src/ops"
    selection = (ops / "qwen4_decode_group_selection.inc").read_text()
    start = selection.index("    void publish_bias(")
    publish = selection[start:selection.index("\n    }", start) + 6]
    source = tmp_path / "bias.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

constexpr int pool_size = 2048, context = 8192, stride = pool_size + context;
namespace c10 {
struct Half {
    uint16_t bits = 0x5555;
    Half() = default;
    explicit Half(float v) : bits(v == 0.f ? 0 : 0xfbff) { assert(v == 0.f || v == -65504.f); }
};
static_assert(sizeof(Half) == 2);
}
namespace at {
struct Tensor {
    std::vector<c10::Half> data;
    std::vector<uint16_t> shadow;
    bool defined() const { return !data.empty(); }
    size_t nbytes() const { return data.size() * 2; }
    template<class T = void> T* data_ptr() { return static_cast<T*>(data.data()); }
    int options() const { return 0; }
};
Tensor empty(int n, int) {
    return {std::vector<c10::Half>(n), std::vector<uint16_t>(n, 0xaaaa)};
}
}
at::Tensor expert_ids_;
struct Buffers { at::Tensor mask; int paged_bias_length = 0; };
bool g_rpu_ddr_flush_force_enabled = true;
at::Tensor* active;
using Ranges = std::vector<std::pair<size_t, size_t>>;
Ranges writes;
void rpu_ddr_flush_force_sized(const void* ptr, size_t bytes) {
    if (!g_rpu_ddr_flush_force_enabled) return;
    size_t offset = uintptr_t(ptr) - uintptr_t(active->data_ptr());
    assert(offset <= active->nbytes() && bytes <= active->nbytes() - offset);
    assert(offset % 64 == 0 && bytes % 64 == 0);
    std::memcpy(active->shadow.data() + offset / 2, ptr, bytes);
    writes.emplace_back(offset, bytes);
}
""" + publish + r"""

struct Slot {
    Buffers b;
    int last = 0;
    void step(int length, int rows = 1, bool force = true) {
        active = &b.mask;
        g_rpu_ddr_flush_force_enabled = force;
        writes.clear();
        auto* original = b.mask.data_ptr();
        publish_bias(b, length, rows);
        assert(!original || original == b.mask.data_ptr());

        // Independent visibility rule: a pooled key is live only after its
        // fourth token. Raw keys are visible only in the incomplete group.
        constexpr int pages = context / 16;
        const int count = rows * stride, words = rows > 1 ? rows * pages : 0;
        std::vector<uint16_t> expected(count + 2 * words, 0);
        for (int r = 0; r < rows; ++r) {
            int visible = length + r;
            auto* bias = expected.data() + r * stride;
            for (int i = 0; i < pool_size; ++i)
                bias[i] = 4 * (i + 1) <= visible ? 0 : 0xfbff;
            for (int i = 0; i < context; ++i)
                bias[pool_size + i] = i < visible && i / 4 == visible / 4 ? 0 : 0xfbff;
        }
        if (words) {
            const int live = (length + rows - 2) / 16 + 1;
            for (int i = 0; i < rows * live; ++i) {
                int32_t page = (i / live) * pages + i % live;
                std::memcpy(expected.data() + count + 2 * i, &page, sizeof(page));
            }
        }
        assert(b.mask.nbytes() == 2 * expected.size());
        assert(std::memcmp(b.mask.data_ptr(), expected.data(), b.mask.nbytes()) == 0);
        Ranges ranges;
        if (force) {
            assert(b.mask.shadow == expected);
            if (rows == 1 && last && length == last + 1) {
                auto line = [](size_t index) { return 64 * (index / 32); };
                if (length % 4 == 0) ranges.emplace_back(line(length / 4 - 1), 64);
                ranges.emplace_back(line(pool_size + length - 1), 64);
            } else {
                ranges.emplace_back(0, b.mask.nbytes());
            }
        }
        std::sort(writes.begin(), writes.end());
        assert(writes == ranges);
        last = force && rows == 1 ? length : 0;
        assert(b.paged_bias_length == last);
    }
};
int main() {
    Slot first, second;
    for (int length = 2052; length <= context; ++length) {
        first.step(length);
        if (length < context) second.step(length + 1);
    }
    // Repeat, rewind and skip, including the change of query width at 5120.
    for (int length : {8192, 2052, 2053, 2053, 5119, 5120, 5121, 4095, 4096, 8191, 8192})
        first.step(length);
    second.step(4095);
    const auto stale = second.b.mask.shadow;
    second.step(4096, 1, false);
    second.step(4097, 1, false);
    assert(second.b.mask.shadow == stale);
    second.step(4098);
    second.step(4099);
    for (int rows : {2, 4}) {
        Slot verify;
        for (int length : {2052, 2053, 4094, 4095, 4096, 4097, 8193 - rows, 2052})
            verify.step(length, rows);
    }
}
""")
    probe = tmp_path / "bias"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_two_reader_cache_windows_have_original_tp8_stride():
    """Read both logical heads through the central slots at every page."""
    import torch
    from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import _pack_kv

    generator = torch.Generator().manual_seed(73)
    length = 8192
    for is_value in (False, True):
        rows = torch.randn((length, 2, 256), generator=generator, dtype=torch.float16)
        cache = _pack_kv(rows, length, is_value)
        # SDPA uses 8 virtual cores for the page layout. Cores 0 and 1
        # start 3 slots into the page and each read one 16x16 tile.
        tile = 16 * 16
        view = torch.as_strided(cache, (length // 16, 16, 2, 16, 16),
                                (16 * 8 * tile, 8 * tile, tile, 16, 1), 3 * tile)
        if is_value:
            view = view.transpose(3, 4)
        actual = view.permute(0, 3, 2, 1, 4).reshape(length, 2, 256)
        assert torch.equal(actual.view(torch.int16), rows.view(torch.int16))


def test_split_attention_replica_offsets_and_tail_padding():
    """Compare the split readers' slot addresses with the actual prefill packer."""
    import torch
    from rpu_backend.adapters.qwen4_moe.sparse_kv_cache import _pack_kv

    generator = torch.Generator().manual_seed(73)
    tile = 16 * 16
    for length in (2052, 4096, 4097, 5119, 8192):
        pages = (length + 15) // 16
        rows = torch.randint(-32768, 32768, (length, 2, 256), dtype=torch.int16, generator=generator)
        for is_value in (False, True):
            packed = _pack_kv(rows.view(torch.float16), pages * 16, is_value).view(torch.int16)
            for core in range(8):
                view = torch.as_strided(packed, (pages, 16, 16, 16),
                                        (16 * 8 * tile, 8 * tile, 16, 1), core * tile)
                if is_value:
                    view = view.transpose(2, 3)
                actual = view.permute(0, 2, 1, 3).reshape(pages * 16, 256)
                assert torch.equal(actual[:length], rows[:, core // 4])
                assert not torch.count_nonzero(actual[length:])


def test_fixed_dma_rebinds_weight_owners(tmp_path):
    """A changed HC, mixer or index weight must miss the fast replay entry."""
    src = Path(__file__).resolve().parents[1] / "src"
    graph = (src / "graph/graph_infra.h").read_text()
    stack = (src / "ops/qwen4_tp_layer_stack.inc").read_text()
    signature = graph[graph.index("struct GraphSignature {"):]
    signature = signature[:signature.index("\n};") + 3]
    start = stack.index("const bool fixed_weights = indexed_m1_")
    key = stack[start:stack.index("const bool paired_heads", start)]
    source = tmp_path / "weights.cpp"
    source.write_text(r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
""" + signature + r"""
struct Layer {
    uint64_t before[1], after[1], mixer[4];
};
Layer stack_[40]{};
uint64_t index_norms_[10]{};
bool full_attention(int i) { return i % 4 == 3; }
uint64_t devaddr(uint64_t address) { return address; }

GraphSignature capture(int first, int count, bool ple, bool fast = true,
                       bool verify = false, bool draft = false, bool cache_only = false) {
    GraphSignature sig;
    const bool indexed_m1_ = true, target_group = count > 1, sparse = true;
    struct { bool enabled; } fast_replay_{fast};
    std::array<int, 40> stack_w8_{};
""" + key + r"""
    return sig;
}
int main() {
    for (int i = 0; i < 40; ++i) {
        auto& layer = stack_[i];
        std::vector<uint64_t*> weights{layer.before, layer.after,
                                      &layer.mixer[full_attention(i) ? 2 : 3]};
        if (full_attention(i)) weights.push_back(&index_norms_[i / 4]);
        auto active = [i] { return i == 0 ? capture(0, 1, true) : capture(1, 39, false); };
        const auto original = active();
        for (auto* binding : weights) {
            // Use a change above bit 31 to catch address truncation.
            *binding += uint64_t{1} << 32;
            assert(original != active());
            *binding -= uint64_t{1} << 32;
            assert(original == active());
        }
    }
    assert(capture(1, 19, false) != capture(5, 19, false));
    assert(capture(0, 1, false).dyn_dims.empty());
    assert(capture(1, 39, false, false).dyn_dims.empty());
    assert(capture(1, 39, false, true, true).dyn_dims.empty());
    assert(capture(1, 39, false, true, false, true).dyn_dims.empty());
    assert(capture(1, 39, false, true, false, false, true).dyn_dims.empty());
}
""")
    probe = tmp_path / "weights"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_hc_gate4_register_width_and_grid_errors(tmp_path):
    """The odd grid slot rejects the SDK's 32-bit overload."""
    ops = Path(__file__).resolve().parents[1] / "src/ops"
    stack = (ops / "qwen4_tp_layer_stack.inc").read_text()
    start = stack.index("    template<class Kernel>\n    static void set_hc_gate4_regs")
    body = stack[start:stack.index("    // All specializations", start)]
    source = tmp_path / "hc_grid.cpp"
    source.write_text(r"""
#include <cassert>
#include "rpu_linear_tiling.h"
#define TORCH_CHECK(ok, message) do { if (!(ok)) throw std::runtime_error(message); } while (0)
struct Kernel {
    uint16_t slots[67]{};
    int reject;
    template<class T> int set_regs(int, T) = delete;
    int set_regs(int slot, uint16_t value) {
        if (slot == reject) return 3;
        slots[slot] = value;
        return 0;
    }
};
""" + body + r"""
int main() {
    for (int op : {0,1,2,3,4,5}) for (int slot : {-1, 64, 65, 66}) {
        Kernel kernel{};
        kernel.reject = slot;
        try {
            if (op >= 2) {
                const uint16_t width[] = {1600, 1152, 128, 256};
                set_n64_regs(&kernel, 0x12000, 0x34000, width[op - 2], op == 5 ? 512 : 2048);
            }
            else if (op == 1) set_hc_up_regs(&kernel, 0x12000, 0x34000);
            else set_hc_gate4_regs(&kernel, 0x12000, 0x34000);
            assert(slot == -1);
        } catch (const std::runtime_error&) {
            assert(slot != -1);
            continue;
        }
        const auto* r = kernel.slots;
        assert(r[0] == 0x2000 && r[1] == 1 && r[4] == 0x4000 && r[5] == 3);
        if (op >= 4) {
            const bool down = op == 5;
            assert(r[9] == 1 && r[10] == (down ? 256 : 128) && r[12] == (down ? 512 : 2048) && r[15] == 8);
            assert(r[16] == (down ? 1024 : 4096) && r[18] == (down ? 512 : 256));
            assert(r[24] == (down ? 16384 : 8192) && r[25] == 0);
            assert(r[26] == 2 && r[27] == 9 && r[28] == 32 && r[29] == (down ? 16 : 64));
            assert(r[64] == (down ? 4 : 2) && r[65] == 1 && r[66] == 1);
            continue;
        }
        if (op >= 2) {
            assert(r[9] == 1 && r[10] == (op == 2 ? 1600 : 1152) && r[12] == 2048 && r[15] == 8);
            assert(r[16] == 4096 && r[18] == (op == 2 ? 3200 : 2304) && r[24] == (op == 2 ? 36864 : 8192) && r[25] == 1);
            assert(r[26] == 2 && r[27] == 9 && r[28] == 32 && r[29] == 64);
            assert(r[64] == (op == 2 ? 25 : 18) && r[65] == 1 && r[66] == 1);
            continue;
        }
        if (op == 1) {
            assert(r[9] == 1 && r[10] == 1024 && r[12] == 256 && r[15] == 8);
            assert(r[16] == 512 && r[18] == 2048 && r[24] == 0 && r[25] == 1);
            assert(r[26] == 2 && r[27] == 9 && r[28] == 32 && r[29] == 8);
            assert(r[64] == 8 && r[65] == 1 && r[66] == 1);
            continue;
        }
        assert(r[9] == 1 && r[10] == 48 && r[12] == 8192 && r[15] == 8);
        assert(r[16] == 16384 && r[18] == 96 && r[24] == 4096);
        assert(r[27] == 9 && r[28] == 32 && r[29] == 256);
        assert(r[64] == 2 && r[65] == 1 && r[66] == 1);
    }
}
""")
    probe = tmp_path / "hc_grid"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(ops),
                    str(source), "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_overlap_gdn_and_scatter_attention_dma(tmp_path):
    """Check all staged state bytes, live sources, head ownership and barriers."""
    ops = Path(__file__).resolve().parents[1] / "src/ops"
    stack = (ops / "qwen4_tp_layer_stack.inc").read_text()
    graph = (ops / "qwen4_decode_graph.cpp").read_text()
    start = stack.index("struct GdnRead {")
    read = stack[start:stack.index("    };", start) + 6]
    start = graph.index("static void scatter_merged_heads(")
    scatter = graph[start:graph.index("\n    }", start) + 6]
    source = tmp_path / "schedule.cpp"
    source.write_text(r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
namespace c10 { using Half = uint16_t; }
constexpr int tp = 8, bank_size = 4*1024 + 4*128*128;
constexpr size_t shard = bank_size * sizeof(c10::Half);
struct Layout {
    uint32_t addr(int rank, uint32_t offset) const {
        assert(rank >= 0 && rank < tp && offset < (8u << 20));
        return 0x40000000u + (rank << 24) + offset;
    }
} SPM_ALLOC;
namespace graph_dma {
    std::array<bool, tp> started{}, joined{};
    struct Copy { const uint64_t* live; size_t src, dst, size; };
    std::vector<Copy> pieces;
    void emit_barrier(int self, int target) {
        assert((self == 0) != (target == 0));
        int ch = (self + target) / 2;
        assert(ch > 0 && ch < tp && 2 * ch == self + target);
        assert(started[ch] == (self == 0) && !joined[ch]);
        (self ? started : joined)[ch] = true;
    }
    void emit_mutable_src(const uint64_t* slot, size_t at, uint32_t dst, size_t n, int ch) {
        assert(ch > 0 && ch < tp && started[ch] && !joined[ch]);
        assert(n && !(n % 256 || at % 256 || dst % 256));
        pieces.push_back({slot, at, dst, n});
    }
    void emit_fixed(uint32_t src, uint32_t dst, size_t n, int ch) {
        assert(ch == int(pieces.size()) && (!ch || (started[ch] && !joined[ch])));
        pieces.push_back({nullptr, src, dst, n});
    }
    void finish() {
        for (int ch = 1; ch < tp; ++ch) assert(started[ch] && joined[ch]);
        started = joined = {};
        pieces.clear();
    }
}
""" + read + "\n" + scatter + r"""
int main() {
    using namespace graph_dma;
    for (uint32_t offset : {0u, 0xff00u, 0x30200u, (8u << 20) - unsigned(shard)}) {
        uint64_t live = 0x100000000ull;
        GdnRead request{&live, SPM_ALLOC.addr(0, offset)};
        request.start();
        request.join();
        live += 1ull << 32;
        size_t cursor = 0;
        for (auto p : pieces) {
            assert(p.live == &live && *p.live == 0x200000000ull && p.src == cursor);
            assert(p.src % shard + p.size <= shard);
            assert(p.dst == SPM_ALLOC.addr(p.src / shard, offset + p.src % shard));
            cursor += p.size;
        }
        assert(cursor == tp * shard);
        finish();
        scatter_merged_heads(SPM_ALLOC.addr(0, offset), SPM_ALLOC.addr(0, offset + 8192));
        assert(pieces.size() == tp);
        for (int rank = 0; rank < tp; ++rank) {
            auto p = pieces[rank];
            assert(p.size == 1024 && !p.live);
            assert(p.src == SPM_ALLOC.addr(rank / 4, offset + (rank % 4) * 1024));
            assert(p.dst == SPM_ALLOC.addr(rank, offset + 8192));
        }
        finish();
    }
}
""")
    probe = tmp_path / "schedule"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_m1_shared_silu_dispatch_and_fallbacks(tmp_path):
    """Check the fused TP8 peer read and both calls on the original route."""
    stack = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_tp_layer_stack.inc").read_text()
    start = stack.index("const bool fused_product =", stack.index("static void moe_shared("))
    dispatch = stack[start:stack.index("if (shared) shared_projection27(product,", start)]
    source = tmp_path / "shared.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <string_view>
bool census, audited;
struct KernelCache {
    static KernelCache instance() { return {}; }
    int active_oplib_sha256() const { return 73; }
};
struct RpuKernelGraph {
    static RpuKernelGraph active() { return {}; }
    bool kernel_register_census_active() const { return census; }
};
namespace rpu_graph_program_contracts {
bool audited_contracts(int library, std::string_view name) {
    assert(library == 73 && name == "qwen4_moe_shared_silu_m1");
    return audited;
}
}
enum { idle, gathered, multiplied, fused } stage;
uint32_t local_gate_up, product;
constexpr uint32_t gate_up = 0x40020000;
constexpr int tp = 8;
int rows;
void peer_read(std::string_view name, int blocks, std::initializer_list<uint32_t> spm) {
    assert(stage == idle && name == "qwen4_moe_shared_silu_m1" && blocks == 2);
    assert(spm.size() == 2 && spm.begin()[0] == local_gate_up && spm.begin()[1] == product);
    stage = fused;
}
void gather(uint32_t src, uint32_t dst, int width, int n) {
    assert(stage == idle && src == local_gate_up && dst == gate_up && width == 128 && n == rows);
    stage = gathered;
}
void rpu_launch_silu_mul_exact_strided_spm_kernel(uint32_t src, uint32_t dst, int n, int width, int ranks) {
    assert(stage == gathered && src == gate_up && dst == product && n == rows && width == 512 && ranks == tp);
    stage = multiplied;
}
int main() {
    for (unsigned mask = 0; mask < 32; ++mask) for (int count : {1, 2, 4}) {
        const bool indexed_m1 = mask & 1;
        census = mask & 2;
        audited = mask & 4;
        local_gate_up = mask & 8 ? 0x40010002 : 0x40010000;
        product = mask & 16 ? 0x40030002 : 0x40030000;
        rows = count;
        stage = idle;
        """ + dispatch + r"""
        assert(stage == (mask == 5 && count == 1 ? fused : multiplied));
    }
}
""")
    probe = tmp_path / "shared"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_m1_gdn_prepare_dispatch_and_fallbacks(tmp_path):
    """Check TP8 convolution, SiLU/L2 and prepare with exactly one Q/K normalization."""
    graph = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_decode_graph.cpp").read_text()
    start = graph.index("    template<class Alloc>\n    static void vector_step(")
    dispatch = graph[start:graph.index("const auto zero = alloc(splat_size)", start)]
    start = graph.index("const uint32_t convolved =", graph.index("static void emit_gdn("))
    activation = graph[start:graph.index("const auto vout =", start)]
    start = graph.index("if (qwen4::vector_enabled())", start)
    call = graph[start:graph.index("// Qwen4 uses sigmoid(z)", start)]
    source = tmp_path / "prepare.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <string_view>

constexpr int tp = 8, state_size = 4 * 128 * 128;
bool census, conv_ok, silu_ok, prepare_ok, enabled, vector_ok;
bool expect_conv, expect_silu, expect_prepare;
int normalizations, tiles;
constexpr int bank_size = state_size + 4096;
uint64_t live[16];
int stores;
void rpu_launch_spm_scatter_ddr_dma_mutable(uint32_t from, uint64_t* target, int start,
                                            int n, int pitch, int ranks) {
    assert(n == bank_size && pitch == 2 * n && start == 0 && ranks == tp);
    assert(from != 0 && (target == live + 2 || target == live + 10));
    ++stores;
}
struct KernelCache {
    static KernelCache instance() { return {}; }
    int active_oplib_sha256() const { return 73; }
};
struct RpuKernelGraph {
    static RpuKernelGraph active() { return {}; }
    bool kernel_register_census_active() const { return census; }
};
namespace rpu_graph_program_contracts {
bool audited_contracts(int library, std::string_view name) {
    assert(library == 73);
    if (name == "qwen4_gdn_conv_silu_l2_m1") return conv_ok;
    if (name == "qwen4_gdn_silu_l2_m1") return silu_ok;
    assert(name == "qwen4_gdn_prepare_m1");
    return prepare_ok;
}
}
enum { idle, flushed, convolved_row, silu, added, activated, prepared, recurrent, generic } stage;
enum class ValuOpType { ADD, SOFTPLUS, SILU };
enum class GeluMode { NONE };
enum class RpuUnaryPrecision { HIGH };
namespace c10 { using Half = float; }
uint32_t bank, raw, act, aux, ab, b_gate, decay, beta;
uint64_t ddr;
struct Weight {
    c10::Half value;
    template<class T> T* data_ptr() { return &value; }
} w[3];
namespace rhino_lkn {
uint64_t RpuGetDevAddr(c10::Half* ptr) {
    assert(ptr == &w[2].value);
    return ddr;
}
}
void rpu_ddr_flush(c10::Half* ptr) {
    assert(expect_conv && stage == idle && ptr == &w[2].value);
    stage = flushed;
}
void rpu_launch_fla_conv1d_spm_kernel(uint32_t cs, uint32_t x, c10::Half* ptr,
                                       int batch, int dim, int taps, int ranks) {
    assert(!expect_conv && stage == idle && ptr == &w[2].value);
    assert(cs == bank && x == raw && batch == 1 && dim == 1024 && taps == 4 && ranks == tp);
    stage = convolved_row;
}
constexpr uint32_t carry = 0x40010000, vout = 0x40040000;
constexpr uint32_t keys = 0x40050000, queries = 0x40060000;
constexpr uint32_t q = 0x400b0000, k = 0x400c0000;
void rpu_launch_eltwise_unary_spm_kernel(uint32_t x, uint32_t y, int n, ValuOpType op,
                                          GeluMode mode, int ranks, RpuUnaryPrecision precision) {
    assert(stage == convolved_row && !expect_silu && op == ValuOpType::SILU && mode == GeluMode::NONE);
    assert(x == bank + 6144 && y == act && n == 1024 && ranks == tp && precision == RpuUnaryPrecision::HIGH);
    stage = silu;
}
void rpu_launch_tile_spm_kernel(uint32_t x, uint32_t y, int, int, int, int, int, int, int ranks) {
    assert(stage == silu && !enabled && ranks == tp);
    assert(x == act + 512 * tiles && y == (tiles ? k : q));
    ++tiles;
}
void rpu_launch_fill_spm_kernel(uint32_t, int n, float value, int ranks) {
    assert(!vector_ok && n == 128 * 128 && value == 0.f && ranks == tp);
}
template<class... Args>
void rpu_emit_gdn_recurrent_multihead_seq(uint32_t query, uint32_t key, uint32_t v, Args...) {
    assert(!vector_ok && stage == silu && query == q && key == k && v == act + 1024);
    stage = generic;
}
void rpu_launch_eltwise_binary_spm_kernel(uint32_t a, uint32_t dt, uint32_t y, int n, ValuOpType op) {
    assert(stage == silu && !expect_prepare && op == ValuOpType::ADD && n == 4);
    assert(a == ab && dt == aux + 256 && y == ab);
    stage = added;
}
void rpu_launch_eltwise_unary_spm_kernel(uint32_t a, uint32_t y, int n, ValuOpType op, bool gelu, int ranks) {
    assert(stage == added && op == ValuOpType::SOFTPLUS && !gelu && ranks == tp);
    assert(a == ab && y == ab && n == 4);
    stage = activated;
}
void rpu_launch_l2norm_spm_kernel(uint32_t x, uint32_t y, int heads, int width, double eps, int ranks) {
    assert(!expect_silu && stage == (expect_prepare ? silu : activated));
    assert(x == act && y == act && heads == 4 && width == 128 && eps == 1e-6 && ranks == tp);
    ++normalizations;
}
namespace qwen4 {
bool fused_gdn() { return enabled; }
bool vector_enabled() { return vector_ok; }
void launch_local(std::string_view name, int blocks, std::initializer_list<uint32_t> spm,
                  uint32_t weight) {
    assert(stage == flushed && expect_conv && name == "qwen4_gdn_conv_silu_l2_m1" && blocks == 1);
    assert(spm.size() == 3 && spm.begin()[0] == bank && spm.begin()[1] == raw && spm.begin()[2] == act);
    assert((uint64_t{weight} << 8) == ddr);
    stage = silu;
    ++normalizations;
}
void launch_local(std::string_view name, int blocks, std::initializer_list<uint32_t> spm) {
    auto check = [&](std::initializer_list<uint32_t> expected) {
        assert(std::equal(spm.begin(), spm.end(), expected.begin(), expected.end()));
    };
    if (stage == convolved_row) {
        assert(expect_silu && name == "qwen4_gdn_silu_l2_m1" && blocks == 1);
        check({bank + 6144, act});
        stage = silu;
        ++normalizations;
    } else if (stage == (expect_prepare ? silu : activated)) {
        assert(normalizations == 1);
        assert(name == (expect_prepare ? "qwen4_gdn_prepare_m1" : "qwen4_gdn_prepare_decode"));
        assert(blocks == 17);
        check({act, keys, queries, aux, ab, b_gate, decay, beta});
        stage = prepared;
    } else {
        assert(stage == prepared && name == "qwen4_gdn_recurrent_step" && blocks == 2);
        check({carry, keys, queries, act + 1024, decay, beta, vout});
        stage = recurrent;
    }
}
}
""" + dispatch + r"""
    // Stop at the start of the separate non-recurrent implementation.
}
int main() {
    for (unsigned mask = 0; mask < 256; ++mask) for (int rows : {1, 2, 4}) {
        const bool fixed_weights = mask & 1, direct = mask & 2;
        enabled = mask & 4;
        prepare_ok = mask & 8;
        census = mask & 16;
        silu_ok = mask & 32;
        vector_ok = mask & 64;
        conv_ok = mask & 128;
        // Exercise the high byte, an unaligned address and a 40-bit overflow.
        for (auto addr : {0x83fff000ull, 0xfffffe0000ull, 0x83000080ull, 1ull << 40})
        for (int bad = -1; bad < 8; ++bad) {
            ddr = addr;
            bank = 0x40000000;
            raw = 0x40030000;
            act = 0x40070000;
            aux = 0x40080000;
            ab = 0x40090000;
            b_gate = ab + (direct ? 32 : 128);
            decay = 0x400a0000;
            beta = 0x400a0100;
            // Supply the gate independently so a bad B does not also misalign A.
            uint32_t* operands[] = {&act, &aux, &ab, &b_gate, &decay, &beta, &bank, &raw};
            if (bad >= 0) *operands[bad] += 2;
            const uint32_t slots[] = {decay, beta, keys, queries};
            int next = 0;
            auto alloc = [&](int n) {
                if (!vector_ok) return 0x400d0000u;
                assert(next < 4 && n == (next < 2 ? 16 : 8192));
                return slots[next++];
            };
            const bool eligible = fixed_weights && direct && rows == 1 && vector_ok && enabled && !census;
            expect_silu = eligible && silu_ok && bad != 0 && bad != 6;
            expect_conv = expect_silu && conv_ok && bad != 7 && addr % 256 == 0 && addr < (1ull << 40);
            expect_prepare = eligible && prepare_ok && (bad < 0 || bad >= 6);
            stage = idle;
            const bool keep_bank = rows == 1 && (bad & 1);
            constexpr int r = 0;
            normalizations = tiles = stores = 0;
            """ + activation + r"""
            """ + call + r"""
            assert(stores == int(!keep_bank));
            assert(tiles == (enabled ? 0 : 2));
            assert(normalizations == (vector_ok && enabled ? 1 : 0));
            assert(stage == (!vector_ok ? generic : enabled ? recurrent : activated));
            assert(next == (!vector_ok ? 0 : enabled ? 4 : 2));
        }
    }
}
""")
    probe = tmp_path / "prepare"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_m1_optional_dispatch_and_fallbacks(tmp_path):
    """Run the HC, GDN and MoE dispatch logic with independent contract flags."""
    stack = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_tp_layer_stack.inc").read_text()

    def section(first, stop):
        start = stack.index(first)
        return stack[start:stack.index(stop, start)]

    norm = section("const bool direct = m1 && rows == 1", "\n        return true;")
    route = section("const bool sorted_top8 = indexed_m1", "moe_select(")
    normalize = section("const bool fused_reduce = sorted_top8", "if (read) read->join();")
    graph = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_decode_graph.cpp").read_text()
    start = graph.index("if (fixed_weights && rows == 1 && qwen4::fused_gdn()")
    tail = graph[start:graph.index("const auto norm = alloc(512);", start)]
    source = tmp_path / "routes.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>

bool gdn_ok, gdn_enabled, gdn_launched;
bool census, norm_ok, gather_ok, top8_ok, reduce_ok, vector_ok;
bool copied, normalized, normalized_scores;
int send_events;
namespace graph_dma {
void emit_barrier(int a, int b) {
    assert(a == 0 && b == 0 && (send_events == 0 || send_events == 2));
    ++send_events;
}
}
int gathered_blocks;
std::string_view gather_op;
struct KernelCache {
    static KernelCache instance() { return {}; }
    int active_oplib_sha256() const { return 1; }
};
struct RpuKernelGraph {
    static RpuKernelGraph active() { return {}; }
    bool kernel_register_census_active() const { return census; }
};
namespace rpu_graph_program_contracts {
bool audited_contracts(int, std::string_view name) {
    if (name == "qwen4_gdn_norm_gate_m1") return gdn_ok;
    if (name == "qwen4_hc_norm_m1") return norm_ok;
    if (name == "qwen4_hc_gather_m1") return gather_ok;
    if (name == "qwen4_moe_top8_m1") return top8_ok;
    assert(name == "qwen4_moe_reduce_m1");
    return reduce_ok;
}
}
namespace qwen4 {
bool fused_gdn() { return gdn_enabled; }
void launch_local(std::string_view name, int blocks, std::initializer_list<uint32_t> spm) {
    assert(name == "qwen4_gdn_norm_gate_m1" && blocks == 4 && spm.size() == 4);
    auto it = spm.begin();
    assert(*it++ == 32 && *it++ == 64 && *it++ == 96 && *it == 128);
    assert(!gdn_launched);
    gdn_launched = true;
}
bool vector_enabled() { return vector_ok; }
void launch_local(std::string_view name, int blocks, std::initializer_list<uint32_t> spm,
                  std::optional<uint32_t>, int ranks) {
    if (name == "r27_hc_send8") {
        assert(send_events == 1 && !copied && !normalized);
        assert(blocks == 1 && ranks == 4 && spm.size() == 3);
        const auto* p = spm.begin();
        assert(p[0] == 32 && p[1] == 64 && p[2] == 96);
        ++send_events;
        return;
    }
    assert(name == "qwen4_hc_norm_m1" && blocks == 1 && spm.size() == 3 && ranks == 4);
    assert(!copied && !normalized);
    normalized = true;
}
}
enum class RpuRmsNormSpmRoute { NEWTON };
void rpu_launch_spm_local_shard_copy_kernel(int, int, int, int, int) { copied = true; }
void rpu_launch_rmsnorm_spm_kernel(int, int, int, int, int, double, RpuRmsNormSpmRoute, int) {
    assert(copied && !normalized);
    normalized = true;
}
void peer_read(std::string_view name, int blocks, std::initializer_list<uint32_t> spm) {
    assert(normalized && spm.size() == 2);
    gathered_blocks = blocks;
    gather_op = name;
}
void rpu_launch_moe_topk_prob_norm_fp16_spm_kernel(int, int, int, int, int, int, int) {
    normalized_scores = true;
}
bool hc(bool m1, int rows, uint32_t x, bool send) {
    bool was_published = false;
    bool* published = &was_published;
    const uint32_t z=64, gamma=96, norm=128, source=x, local=160;
    const int span=rows*2048, streams=4, hidden=2048;
    """ + norm + r"""
    return true;
}
#define TORCH_CHECK(ok, message) do { if (!(ok)) throw 1; } while (false)
bool moe(bool indexed_m1, bool single, bool identity_ids, uint32_t ids, unsigned extra = 0) {
    const bool network = extra & 1, owner_sum = extra & 2, addr23 = extra & 4, indexed_w4 = extra & 8;
    const uint32_t probs=64, scores=96, selected=128;
    const int t=1, experts=256, routes=8, tp=8;
    """ + route + normalize + r"""
    return fused_reduce;
}
int main() {
    for (unsigned mask=0; mask<512; ++mask) {
        const bool fixed_weights = mask & 1;
        const int rows = mask & 2 ? 1 : 2;
        gdn_enabled = mask & 4;
        gdn_ok = mask & 8;
        census = mask & 16;
        const uint32_t vout = mask & 32 ? 32 : 34, z = mask & 64 ? 64 : 66;
        const uint32_t gamma = mask & 128 ? 96 : 98, gated = mask & 256 ? 128 : 130;
        gdn_launched = false;
        do {
            """ + tail + r"""
            assert(!gdn_launched);
        } while (false);
        assert(gdn_launched == (mask == (511 ^ 16)));
    }
    for (unsigned mask=0; mask<1024; ++mask) {
        norm_ok = mask & 1;
        gather_ok = mask & 2;
        top8_ok = mask & 4;
        reduce_ok = mask & 8;
        vector_ok = mask & 16;
        census = mask & 32;
        bool aligned = mask & 64, identity = mask & 128, m1 = mask & 256, single = mask & 512;
        uint32_t addr = aligned ? 32 : 34;
        copied = normalized = normalized_scores = false;
        gather_op = {};
        const bool fast = aligned && m1 && single && !census;
        send_events = 0;
        assert(hc(m1, single ? 1 : 2, addr, true));
        assert(send_events == (fast ? 3 : 0));
        if (fast) assert(!copied && !normalized && gather_op.empty());
        else assert(copied && normalized && gather_op == "qwen4_hc_gather_streams");
        copied = normalized = false;
        gather_op = {};
        send_events = 0;
        assert(hc(m1, single ? 1 : 2, addr, false));
        assert(send_events == 0);
        assert(normalized && copied == !(fast && norm_ok));
        assert(gather_op == (fast && gather_ok ? "qwen4_hc_gather_m1" : "qwen4_hc_gather_streams"));
        assert(gathered_blocks == (fast && gather_ok ? 8 : single ? 32 : 64));
        const bool fused = moe(m1, single, identity, addr);
        assert(fused == (fast && identity && vector_ok && top8_ok && reduce_ok));
        assert(normalized_scores != fused);
        for (unsigned extra = 1; extra < 16; extra += 2) {
            const bool eligible = extra == 15 && fast && top8_ok && identity;
            try {
                const bool network_reduce = moe(m1, single, identity, addr, extra);
                assert(eligible && network_reduce == fused);
            } catch (int code) { assert(code == 1 && !eligible); }
        }
    }
}
""")
    probe = tmp_path / "routes"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source),
                    "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_hc_silu_up_dispatch_and_peer_fences(tmp_path):
    """Compile the stack's actual TP8 selection, owner bindings and register writes."""
    from qwen4_native import native_root

    ops = native_root() / "src/ops"
    stack = (ops / "qwen4_tp_layer_stack.inc").read_text()
    start = stack.index("    template<class Kernel>\n    static void set_hc_gate4_regs")
    launch = stack[start:stack.index("    // Each rank needs just its own", start)]
    source = tmp_path / "hc_silu_up.cpp"
    source.write_text(r"""
#include <cassert>
#include <optional>
#include <string_view>
#include "rpu_linear_tiling.h"
#define TORCH_CHECK(ok, message) do { if (!(ok)) throw std::runtime_error(message); } while (0)
constexpr int tp = 8;
namespace at {
enum Type { kByte, kHalf, kChar, kPrivateUse1 };
struct Tensor {
    Type dtype;
    int n, k;
    uint64_t addr;
    Tensor device() const { return *this; }
    Type type() const { return kPrivateUse1; }
    bool operator==(const Tensor&) const { return true; }
    int dim() const { return k ? 2 : 1; }
    bool is_contiguous() const { return true; }
    Type scalar_type() const { return dtype; }
    int size(int axis) const { return axis ? k : n; }
    uint64_t data_ptr() const { return addr; }
};
}
using Projections = std::vector<at::Tensor>;
using Name = std::string_view;
constexpr Name fused = "qwen4_hc_silu_up_m1", old = "qwen4_hc_up_m1";
std::string events;
uint32_t joined, all, output, alpha;
bool audit, old_silu, old_up;
struct KernelCache {
    static KernelCache instance() { return {}; }
    int active_oplib_sha256() const { return 5; }
};
namespace rpu_graph_program_contracts {
bool audited_contracts(int id, Name op) {
    assert(id == 5);
    if (op == fused) return audit;
    if (op == old) return old_up;
    assert(op == "qwen4_hc_silu_m1");
    return old_silu;
}
}
struct Kernel {
    Name op;
    uint16_t r[67]{};
    int set_regs(int slot, uint16_t value) { r[slot] = value; return 0; }
    uint32_t pair(int slot) const { return r[slot] | (uint32_t(r[slot+1]) << 16); }
} kernel;
enum class KernelId { PL_U_INT4_ACC32_M32N64K768, PL_U_INT4_ACC32_M112N128K256,
                      PL_U_INT4_ACC32_M64N32K768, PL_U_INT4_ACC32_M352N64K128,
                      PL_U_INT8_ACC32_M176N32K384, PL_U_INT8_ACC32_M128N32K512,
                      PL_U_INT8_ACC32_M112N64K384 };
enum class GraphDdrRegisterRole { PackedInt4ModelWeight, PerGroupScale, Int8ModelWeight, PerChannelScale };
enum class GraphDdrRegisterAccess { Read };
enum class GraphDdrRegisterEncoding { DevAddrShift8LoHi };
struct Endpoint {
    struct Slot { GraphDdrRegisterRole role; GraphDdrRegisterAccess access;
                  GraphDdrRegisterEncoding encoding; int lo, hi; } slot;
    const at::Tensor& owner;
};
struct RpuKernelGraph {
    static RpuKernelGraph& active() { static RpuKernelGraph graph; return graph; }
    struct Writer {
        uint32_t w, s;
        void write(Kernel& k) {
            rpu_pl_tiling::set_u32_reg_pair(k, 2, w);
            rpu_pl_tiling::set_u32_reg_pair(k, 20, s);
        }
    };
    Writer stage_kernel_ddr_registers(KernelId id, std::initializer_list<Endpoint> owners) {
        assert(owners.size() == 2);
        const auto &w = owners.begin()[0], &s = owners.begin()[1];
        assert(w.slot.lo == 2 && w.slot.hi == 3 && s.slot.lo == 20 && s.slot.hi == 21);
        if (w.owner.dtype == at::kChar) {
            assert(w.slot.role == GraphDdrRegisterRole::Int8ModelWeight);
            assert(s.slot.role == GraphDdrRegisterRole::PerChannelScale);
            assert(id == (w.owner.n == 384 ? KernelId::PL_U_INT8_ACC32_M176N32K384 :
                          w.owner.n == 640 ? KernelId::PL_U_INT8_ACC32_M112N64K384 :
                                             KernelId::PL_U_INT8_ACC32_M128N32K512));
            return {uint32_t(w.owner.addr >> 8), uint32_t(s.owner.addr >> 8)};
        }
        assert(w.slot.role == GraphDdrRegisterRole::PackedInt4ModelWeight);
        assert(s.slot.role == GraphDdrRegisterRole::PerGroupScale);
        if (id == KernelId::PL_U_INT4_ACC32_M352N64K128)
            assert(w.owner.addr == 0x7234567800 && s.owner.addr == 0x7934567000);
        if (id == KernelId::PL_U_INT4_ACC32_M32N64K768)
            assert(w.owner.addr == 0x6234567800 && s.owner.addr == 0x6934567000);
        if (id == KernelId::PL_U_INT4_ACC32_M112N128K256) {
            assert(w.owner.addr == 0x8234567800 && s.owner.addr == 0x8934567000);
        }
        return {uint32_t(w.owner.addr >> 8), uint32_t(s.owner.addr >> 8)};
    }
    Kernel* get_kernel_reset(Name name) { kernel = Kernel{name}; return &kernel; }
};
namespace rhino_lkn { uint64_t RpuGetDevAddr(uint64_t v) { return v; } }
void rpu_ddr_flush(uint64_t) {}
namespace graph_dma { void emit_barrier(int i, int j) { assert(!i && !j); events += '|'; } }
namespace qwen4 { int ranks(int n) { return n; } }
struct Queue {
    void set_broadcast_mode(bool enabled) { assert(enabled); }
    void enqueu_kernel(const Kernel& k, std::array<uint16_t,3> grid, int ranks) {
        assert(ranks == tp && grid[1] == 1 && grid[2] == 1);
        if (k.op == "r27_gdn_thin") {
            assert(grid[0] == 25 && k.r[64] == 25 && k.r[10] == 1600 && k.r[12] == 2048);
            assert(k.pair(24) == 102400 && k.pair(2) == 0x62345678 && k.pair(20) == 0x69345670);
            events += 'T';
            return;
        }
        if (k.op == "r27_gate_direct" || k.op == "r28_gate_one") {
            assert(grid[0] == 2 && k.pair(4) == joined && k.pair(6) == 0);
            assert(k.r[10] == 48 && k.r[12] == 8192);
            events += k.op == "r28_gate_one" ? 'B' : 'J';
            return;
        }
        if (k.op == "r27_w8_wide" || k.op == "r27_index_wide" || k.op == "r27_qkv_ahead") {
            const int cols = k.op == "r27_w8_wide" ? 48 : k.op == "r27_index_wide" ? 80 : 1152;
            assert(grid[0] == (cols + 31) / 32 && k.r[64] == grid[0] && k.r[65] == 1 && k.r[66] == 1);
            assert(k.pair(0) == 0x12000 && k.pair(4) == 0x34000 && k.pair(6) == 0);
            assert(k.pair(2) == 0x82345678 && k.pair(20) == 0x89345671);
            assert(k.r[8] == 1 && k.r[9] == 1 && k.pair(10) == cols && k.r[12] == 2048);
            assert(k.r[13] == 128 && !k.r[14] && k.r[15] == 8 && k.pair(16) == 4096);
            assert(k.pair(18) == 2 * cols && k.r[26] == 2 && k.r[27] == 1);
            events += 'W';
            return;
        }
        if (k.op == "qwen4_hc_w4a16_m1_gate4") {
            assert(grid[0] == 2 && k.pair(4) == joined && k.pair(6) == 0);
            events += 'G';
            return;
        }
        if (k.op == "qwen4_gdn_in_m1" || k.op == "r27_down_n64") {
            const bool down = k.op == "r27_down_n64";
            assert(k.pair(0) == 0x12000 && k.pair(4) == 0x34000 && k.pair(6) == 0);
            assert(k.pair(2) == (down ? 0x72345678 : 0x62345678));
            assert(k.pair(20) == (down ? 0x79345670 : 0x69345670));
            assert(k.pair(24) == (down ? 16384 : 8192));
            assert(k.r[10] == (down ? 256 : 128) && k.r[12] == (down ? 512 : 2048));
            assert(grid[0] == (down ? 4 : 2) && k.r[64] == grid[0] && k.r[65] == 1 && k.r[66] == 1);
            events += down ? 'D' : 'K';
            return;
        }
        assert(k.op == old || k.op == fused);
        assert(grid[0] == 8 && k.r[64] == 8 && k.r[65] == 1 && k.r[66] == 1);
        assert(k.pair(0) == (k.op == fused ? joined : all) && k.pair(4) == output);
        assert(k.pair(6) == (k.op == fused ? alpha : 0u) && k.r[14] == 0);
        assert(k.pair(2) == 0x82345678 && k.pair(20) == 0x89345670 && k.pair(24) == 65536);
        assert(k.r[9] == 1 && k.r[10] == 1024 && k.r[12] == 256 && k.r[15] == 8);
        events += k.op == fused ? 'F' : 'U';
    }
};
Queue* GET_QUEUE(int n) { assert(n == tp); static Queue queue; return &queue; }
void decode_projection(uint32_t, const at::Tensor&, uint32_t, int, int, int,
                       const Projections*, int slot) { events += slot == 1 ? 'g' : 'u'; }
void peer_read(Name op, int, std::initializer_list<uint32_t>, int) {
    events += op == "qwen4_hc_silu_m1" ? 'S' : 'P';
}
namespace c10 { using Half = float; }
enum class ValuOpType { SIGMOID, MUL, SILU };
enum class GeluMode { NONE };
enum class RpuUnaryPrecision { HIGH };
void rpu_launch_eltwise_unary_spm_kernel(...) { events += 'A'; }
void rpu_launch_slice_spm_kernel(uint32_t, uint32_t, std::initializer_list<int>,
                                 std::initializer_list<int>, std::initializer_list<int>, int, bool) {}
void rpu_launch_eltwise_binary_scalar_spm_kernel(...) { assert(false); }
void gather(...) { assert(false); }
""" + launch + r"""
int main() {
    Projections shared{
        {at::kByte, 1024, 1024, 0x6234567800}, {at::kHalf, 32, 2048, 0x6934567000},
        {at::kByte, 2048, 256, 0x7234567800}, {at::kHalf, 32, 1024, 0x7934567000}};
    for (bool down : {false, true}) {
        events.clear();
        shared_projection27(0x12000, shared, 0x34000, down);
        assert(events == (down ? "D" : "K"));
        for (int bad = 0; bad < 7; ++bad) {
            auto broken = shared;
            auto& w = broken[down ? 2 : 0];
            auto& scale = broken[down ? 3 : 1];
            if (bad == 0) ++w.k;
            if (bad == 1) ++scale.n;
            if (bad == 2) w.dtype = at::kHalf;
            if (bad == 3) scale.dtype = at::kByte;
            if (bad == 4) ++scale.k;
            events.clear();
            try {
                shared_projection27(0x12000 + (bad == 5 ? 2 : 0), broken, 0x34000 + (bad == 6 ? 2 : 0), down);
                assert(false);
            } catch (const std::runtime_error&) { assert(events.empty()); }
        }
    }
    Projections gdn{{at::kByte, 12800, 1024, 0x6234567800}, {at::kHalf, 32, 25600, 0x6934567000}};
    events.clear();
    launch_k2048(0x12000, gdn, 0x34000, 12800, true);
    assert(events == "T");
    gdn[0].n = 9216;
    gdn[1].k = 18432;
    try {
        launch_k2048(0x12000, gdn, 0x34000, 9216, true);
        assert(false);
    } catch (const std::runtime_error&) { assert(events == "T"); }
    joined = 0x4002ffe0;
    output = 0x40061000;
    alpha = 0x40010060;
    Projections hc = {{}, {at::kByte, 512, 4096, 0x82000000}, {at::kHalf, 32, 4096, 0x86000000},
                      {at::kByte, 8192, 128, 0x8234567800}, {at::kHalf, 32, 2048, 0x8934567000}};
    launch_hc_gate4(0x4005ffe0, hc, joined, true);
    assert(events == "TJ");
    launch_hc_gate4(0x4005ffe0, hc, joined, true, true);
    assert(events == "TJB");
    events.pop_back();
    try {
        launch_hc_gate4(0x4005ffe0, hc, joined, false, true);
        assert(false);
    } catch (const std::runtime_error&) { assert(events == "TJ"); }
    for (int n : {384, 640, 9216}) {
        at::Tensor w{at::kChar, n, 2048, 0x8234567800}, scale{at::kHalf, n, 0, 0x8934567100};
        assert(try_m1_w8(0x12000, w, scale, 0x34000, 1, n, 2048));
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 2, n, 2048));
        assert(!try_m1_w8(0x12002, w, scale, 0x34000, 1, n, 2048));
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 1, n, 4096));
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 1, 2048, 2048));
        scale.k = 1;
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 1, n, 2048));
        scale.k = 0;
        ++scale.addr;
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 1, n, 2048));
        --scale.addr;
        w.dtype = at::kByte;
        assert(!try_m1_w8(0x12000, w, scale, 0x34000, 1, n, 2048));
    }
    assert(events == "TJWWW");
    for (unsigned mask = 0; mask < 8192; ++mask) {
        const bool fast = mask & 1, single = mask & 2, full = mask & 4;
        const bool w1 = mask & 8, w3 = mask & 16;
        audit = mask & 32; old_silu = mask & 64; old_up = mask & 128;
        joined = 0x4002ffe0 + (mask & 256 ? 2 : 0);
        all = 0x40031000 + (mask & 512 ? 2 : 0);
        output = 0x4004fe00 + (mask & 1024 ? 2 : 0);
        alpha = (mask & 2048 ? 0x40010040u : 0x40070100u) + (mask & 4096 ? 2 : 0);
        Projections hc = {{}, {w1 ? at::kByte : at::kHalf, full ? 512 : 384, 4096, 0x82000000},
                          {at::kHalf, 32, 4096, 0x86000000},
                          {w3 ? at::kByte : at::kHalf, 8192, 128, 0x8234567800},
                          {at::kHalf, 32, 2048, 0x8934567000}};
        int i = 0;
        const uint32_t addrs[] = {joined, all, output, 0x40080000};
        events.clear();
        assert(packed_mix(0x40001000, hc, alpha, [&](int) { return addrs[i++]; },
                          single ? 1 : 2, fast) == output);
        const bool shape = fast && single && full;
        std::string expected = shape && w1 ? "G" : "g";
        if (shape && w1 && w3 && audit && !(mask & (256 | 1024 | 4096))) {
            expected += "|F|";
        } else {
            expected += shape && old_silu && !(mask & (256 | 512 | 4096)) ? "S" : "PA";
            expected += shape && w3 && old_up && !(mask & (512 | 1024)) ? "U" : "u";
        }
        assert(events == expected);
    }
}
""")
    probe = tmp_path / "hc_silu_up"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(ops),
                    str(source), "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_mixed_attention_graph_keys(tmp_path):
    """An indexed block can visit layers of both precisions at the same shape."""
    src = Path(__file__).resolve().parents[1] / "src"
    graph = (src / "ops/qwen4_decode_graph.cpp").read_text()
    stack = (src / "ops/qwen4_tp_layer_stack.inc").read_text()
    indexed = (src / "ops/qwen4_indexed_attention.inc").read_text()
    infra = (src / "graph/graph_infra.h").read_text()
    signature = infra[infra.index("struct GraphSignature {"):]
    signature = signature[:signature.index("\n};") + 3]
    helpers = graph[graph.index("    static bool shared_kv("):graph.index("    static void exchange_kv(")]
    expert_key = graph[graph.index("    int64_t expert_w8_mask_"):graph.index("    at::Tensor draft_embedding_")]
    helpers += expert_key.replace("int count) const {", "int count) {")
    pages = (src / "ops/qwen4_sparse_kv_pages.inc").read_text()
    helpers += "constexpr int picked_rows = 2064; bool guarded_qsa_ = false;\n"
    helpers += pages[pages.index("    bool use_guarded_qsa("):pages.index("    static void guarded_product(")].replace(
        ") const {", ") {")
    prefill = indexed[indexed.index("        GraphSignature sig;"):indexed.index("        key_boundaries(sig,i);")]
    decode = stack[stack.index("        GraphSignature sig;"):stack.index("        if (indexed_m1_ && !verify && !draft)")]
    source = tmp_path / "attention_key.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
""" + signature + r"""
namespace at { enum { kByte, kChar }; }
constexpr int tp = 8;
struct Matrix {
    int dtype = at::kByte;
    int scalar_type() const { return dtype; }
    int dim() const { return 2; }
    int size(int d) const { return d ? 2048 : 9216; }
    Matrix device() const { return *this; }
    bool is_cpu() const { return false; }
};
using Projections = std::vector<Matrix>;
std::vector<Projections> stack_w8_(40, Projections(16));
bool full_attention(int i) { return i % 4 == 3; }
""" + helpers + r"""
GraphSignature prefill(int i, int n, bool state = false, bool compact = false) {
    Matrix x;
    const int cap = 2048;
    const int* raw = nullptr;
    struct { std::vector<int> shared{1}; } layer;
    const bool grouped_mask = false;
""" + prefill + r"""
    return sig;
}
#define TORCH_CHECK(x, ...) assert(x)
struct RpuKernelGraph {
    static RpuKernelGraph active() { return {}; }
    bool kernel_register_census_active() const { return false; }
};
GraphSignature decode(int first, int count = 1, bool fast = true,
                      bool zero22_ = false, bool addr23_ = false, bool cache_only = false) {
    const bool allow22_ = true, indexed_m1_ = true, mtp_ = false, verify_k256_ = false;
    const int bound22_ = 40;
    const bool verify = count > 1, sparse = true, draft = false;
    const int rows = verify ? 2 : 1;
    struct { bool enabled; } fast_replay_{fast};
""" + decode + r"""
    return sig;
}
int main() {
    for (int rows : {1, 64, 128}) {
        for (bool compact : {false, true}) {
            guarded_qsa_ = false;
            const auto baseline = prefill(3, rows, false, compact);
            guarded_qsa_ = true;
            assert((baseline != prefill(3, rows, false, compact)) == (compact && rows == 1));
        }
    }
    assert(use_guarded_qsa(1, 8) && !use_guarded_qsa(1, 4));
    assert(!use_guarded_qsa(2, 8) && !use_guarded_qsa(4, 8));
    guarded_qsa_ = false;
    const auto base = decode(3);
    const auto fixed = decode(3, 1, true, true);
    const auto top8 = decode(3, 1, true, true, true);
    assert(base != fixed && base != top8 && fixed != top8);
    assert(base == decode(3, 1, true, false, true));
    assert(base == decode(3, 1, true, true, true, true));
    assert(decode(3, 2) == decode(3, 2, true, true, true));
    // Equal layouts share a key. Distinguish the selected expert even
    // in the three GDN layers appended to indexed attention.
    for (int bit = 0; bit < 4; ++bit) {
        expert_w8_mask_ = int64_t{1} << (3 + bit);
        assert((prefill(3, 128) == prefill(7, 128)) == (bit != 0));
        assert(prefill(3, 128, true) != prefill(7, 128, true));
        assert((decode(3) == decode(7)) == (bit != 0));
        expert_w8_mask_ |= int64_t{1} << (7 + bit);
        assert(prefill(3, 128, true) == prefill(7, 128, true));
    }
    expert_w8_mask_ = int64_t{1} << 39;
    assert(prefill(39, 64) != prefill(3, 64));
    assert(decode(39) != decode(3));
    expert_w8_mask_ = 0;
    for (int mask = 0; mask < 1024; ++mask) {
        for (int i = 3; i < 40; i += 4)
            stack_w8_[i][0].dtype = (mask & (1 << (i / 4))) ? at::kChar : at::kByte;
        for (int i = 3; i < 40; i += 4) {
            const bool same = stack_w8_[i][0].dtype == stack_w8_[3][0].dtype;
            for (int rows : {1, 64, 128})
                assert((prefill(i, rows) == prefill(3, rows)) == same);
            assert((decode(i) == decode(3)) == same);
        }
        for (bool fast : {false, true})
            assert(decode(8, 8, fast) != decode(16, 8, fast));
    }
}
""")
    probe = tmp_path / "attention_key"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source), "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_guarded_qsa_admission_and_spm_registers(tmp_path):
    """Exercise the native profile gate and per-rank address ABI with a mock launch queue."""
    src = Path(__file__).resolve().parents[1] / "src"
    graph = (src / "ops/qwen4_decode_graph.cpp").read_text()
    pages = (src / "ops/qwen4_sparse_kv_pages.inc").read_text()
    launch = pages[pages.index("    static constexpr const char* guarded_qk"):pages.index("    static constexpr int kv_heads")]
    select = graph[graph.index("    void set_guarded_qsa("):graph.index("    void set_verify_k256(")]
    source = tmp_path / "guarded.cpp"
    source.write_text(r"""
#include <array>
#include <cassert>
#include <mutex>
#include <string>
#include <vector>
#include "core/rpu_graph_program_contracts.h"
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw 1; } while (false)
constexpr int tp = 8;
namespace RpuKernelGraph { bool active = false; bool has_active() { return active; } }
namespace KernelId { const char* SOFTMAX_C16_GAUTO = "base"; }
namespace qwen4 { int ranks(int n) { return n; } }
struct KernelCache {
    std::string invalid;
    int mask = 3;
    static KernelCache& instance() { static KernelCache cache; return cache; }
    bool get_kernel(const char* op) { return op != invalid || mask != -2; }
    bool get_program(const char* op) { return op != invalid || mask != -1; }
    int graph_snapshot_program_contracts(const char* op) { return op != invalid ? 3 : mask; }
};
struct {
    uint32_t addr(int i, uint32_t offset) { return 0x4000000 + i * 0x400000 + offset; }
} SPM_ALLOC;
struct Kernel {
    std::array<uint32_t, 4160> regs{};
    std::string name;
    void reset_regs() { regs.fill(0); }
    void set_regs(int reg, uint32_t val) { regs.at(reg) = val; }
} current;
Kernel* GET_KERNEL(const char* name) { current = {}; current.name = name; return &current; }
void rpu_set_scm_u32_checked(Kernel* k, int r, uint32_t val, const char*) { k->set_regs(r, val); }
struct Queue {
    bool broadcast = false, flush = false;
    void set_broadcast_mode(bool b) { broadcast = b; }
    void set_flush_icache(bool b) { flush = b; }
    void enqueu_kernel(Kernel& k, std::array<int,3> grid, int active) {
        assert(broadcast && active == tp && grid[0] == 1 && grid[1] == 1 && grid[2] == 1);
        for (int j = 64; j <= 66; ++j) assert(k.regs[j] == 1);
    }
} queue;
Queue* GET_QUEUE(int n) { assert(n == tp); queue = {}; return &queue; }
struct Graph {
    static constexpr int picked_rows = 2064;
    std::mutex mu_;
    std::vector<int> slots_;
    bool indexed_m1_ = false, mtp_ = false, verify_k256_ = false, guarded_qsa_ = false;
    bool zero22_ = false;
    int64_t long23_ = 0, guarded_qsa_count_ = 0;
""" + launch + select + r"""
};
template<class F> void rejects(F run) { try { run(); assert(false); } catch (int) {} }
int main() {
    Graph g;
    auto enable = [&]{ g.set_guarded_qsa(true); };
    rejects(enable);
    g.indexed_m1_ = true;
    g.long23_ = 3;
    rejects(enable);
    g.long23_ = 0;
    for (bool* conflict : {&g.zero22_, &g.mtp_, &g.verify_k256_, &RpuKernelGraph::active}) {
        *conflict = true;
        rejects(enable);
        *conflict = false;
    }
    auto& cache = KernelCache::instance();
    for (auto name : {g.guarded_qk, g.guarded_softmax, g.guarded_pv}) {
        cache.invalid = name;
        for (int mask : {-2, -1, 0, 1, 2}) {
            cache.mask = mask;
            rejects(enable);
            assert(!g.use_guarded_qsa(1));
        }
    }
    cache.mask = 3;
    enable();
    g.slots_.push_back(1);
    rejects([&]{ g.set_guarded_qsa(false); });
    assert(g.use_guarded_qsa(1));
    const auto a = SPM_ALLOC.addr(0, 32), b = a + 4096, y = b + 8192;
    rejects([&]{ g.guarded_product(g.guarded_qk, a - 64, b, y); });
    rejects([&]{ g.guarded_product(g.guarded_pv, a, b, y + 2); });
    for (auto op : {g.guarded_qk, g.guarded_pv}) {
        g.guarded_product(op, a, b, y);
        assert(queue.flush && current.name == op);
        for (int i = 0; i < tp; ++i) {
            const auto base = i * 0x400000;
            const auto r = 4096 + i * 8;
            assert(current.regs[r] == (a + base) / 32);
            assert(current.regs[r+2] == (b + base) / 32);
            assert(current.regs[r+6] == (y + base) / 32);
        }
    }
    rejects([&]{ g.compact_softmax(a + 1, b, tp, true); });
    for (bool guarded : {false, true}) {
        g.compact_softmax(a, b, tp, guarded);
        assert(current.name == (guarded ? g.guarded_softmax : KernelId::SOFTMAX_C16_GAUTO));
        assert(current.regs[0] == a / 32 && current.regs[2] == b / 32);
        const unsigned dims[] = {16,2064,129,9,129,2064,1};
        for (int j = 0; j < 7; ++j) assert(current.regs[4+j] == dims[j]);
    }
}
""")
    probe = tmp_path / "guarded"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(src),
                    str(source), "-o", str(probe)], check=True)
    subprocess.run([str(probe)], check=True)


def test_hc_gate_shard_equality(tmp_path):
    """Exercise physical stripes, metadata planes and unused lanes."""
    graph = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_decode_graph.cpp").read_text()
    a = graph.index("    static bool same_gate_rows(")
    b = graph.index("    bool replicated_gates() const", a)
    path = tmp_path / "gates.cpp"
    path.write_text(r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
""" + graph[a:b] + r"""
int main() {
    std::vector<uint8_t> w(512 * 4096);
    std::vector<int16_t> s(32 * 4096);
    auto same = [&] { return same_gate_rows(w.data(), s.data()); };
    assert(same());
    // [2,256,8,16,2,16] and [64,8,4,64]
    for (int k : {0, 1, 2, 3, 4, 127, 255}) {
        for (int rank = 0; rank < 8; ++rank) {
            for (int lane = 0; lane < 4; ++lane) {
                int weight = (((256 + k) * 8 + rank) * 16 + lane) * 32;
                for (int byte : {0, 15}) {
                    ++w[weight + byte]; assert(!same()); --w[weight + byte];
                    ++w[weight + 16 + byte]; assert(same());
                }
                int scale = (((k / 4) * 8 + rank) * 4 + k % 4) * 64 + 32 + lane;
                ++s[scale]; assert(!same()); --s[scale];
                ++s[scale - 32]; assert(same());
            }
        }
    }
    w[0] = 1; w[256 * 4096 + 4 * 32] = 0xff;
    s[36] = -1;
    assert(same());
}
""")
    binary = tmp_path / "gates"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(path), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
