"""Exercise the native Qwen4 MoE launch sequence without a device."""

import os
from pathlib import Path
import subprocess


def test_w8_m1_routes_and_grouped_counts(tmp_path):
    stack = (Path(__file__).resolve().parents[1] / "src/ops/qwen4_tp_layer_stack.inc").read_text()
    start = stack.rindex("template<class Alloc>", 0, stack.index("static void moe_select("))
    end = stack.index("\n    }", stack.index("static void stack_moe(")) + 6
    # Compile moe_select, moe_shared, grouped_expert_mlp and stack_moe together.
    source = tmp_path / "moe.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#define TORCH_CHECK(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
constexpr int experts = 256, routes = 8, hidden = 2048, tp = 8;
constexpr uint32_t x = 32, y = 64;
using Projections = std::vector<int>;
namespace at { constexpr int kChar = 1; }
namespace c10 { using Half = float; }
enum class ValuOpType { SIGMOID, MUL };
enum class GroupedParallelLinearWeightMode { INT8 = 8 };
struct Router { int scalar_type() const { return at::kChar; } };
struct StackLayer {
    Router router;
    int gate = 0, gu = 0, down = 0;
    Projections shared, experts_w;
};
struct GdnRead { void start() const {} void join() const {} };
struct SpmAllocator { struct ScopedTemporary {}; };
bool custom_routes() { return true; }

enum Flags { top8 = 1, reduce = 2, gate = 4, silu = 8, census = 16, identity = 32, unaligned = 64 };
int flags, rows;
struct KernelCache {
    static KernelCache instance() { return {}; }
    int active_oplib_sha256() const { return 1; }
};
struct RpuKernelGraph {
    static RpuKernelGraph active() { return {}; }
    bool kernel_register_census_active() const { return flags & census; }
};
namespace rpu_graph_program_contracts {
bool audited_contracts(int, std::string_view name) {
    if (name == "qwen4_moe_top8_m1") return flags & top8;
    if (name == "qwen4_moe_reduce_m1") return flags & reduce;
    if (name == "qwen4_moe_shared_gate_m1") return flags & gate;
    assert(name == "qwen4_moe_shared_silu_m1");
    return flags & silu;
}
}

struct Trace {
    int fast = 0, scalar = 0, route_blocks = 0, bins = 0, norm = 0, fused = 0, short_batch = 0;
    int fixed = 0, addressed = 0, owner = 0, barriers = 0, collective = 0;
    uint32_t partial = 0, local_down = 0;
    int shared_projections = 0, network = 0, peer = 0, gathers = 0, softmax = 0;
    int shared_gate = 0, shared_silu = 0, indexed = 0, w8 = 0, w4 = 0;
    uint32_t expanded = 0, scores = 0, selected = 0;
} trace;
// Model the two-byte SPM payloads at the routing boundary. Reuse the same
// eight IDs across tokens, so T2 and T4 also exercise non-unit counts.
constexpr uint16_t ids[] = {0, 1, 15, 16, 127, 128, 254, 255};
uint16_t spm[1 << 17];
void sorted_ids(uint32_t address) {
    trace.selected = address;
    for (int i = 0; i < rows * routes; ++i) spm[address/2+i] = ids[i/rows];
}
void histogram(uint32_t address) {
    auto bins = spm + address/2;
    std::fill_n(bins, experts, 0);
    for (int i = 0; i < rows * routes; ++i) ++bins[spm[trace.selected/2+i]];
}
void check_bins(uint32_t counts, int n) {
    assert(n == rows * routes);
    for (int i = 0; i < experts; ++i)
        assert(spm[counts/2+i] == rows * std::count(ids, ids + routes, i));
}
namespace graph_dma {
void emit_barrier(int from, int to) {
    assert(!from && !to && trace.fused == 1 && !trace.owner);
    ++trace.barriers;
}
}
namespace qwen4 {
bool vector_enabled() { return true; }
void launch_local(std::string_view op, int blocks, std::initializer_list<uint32_t> args, int = 0) {
    auto a = args.begin();
    if (op == "qwen4_moe_top8_m1" || op == "r23_qwen4_moe_top8_addr" || op == "r27_route_inline") {
        trace.network += op == "r27_route_inline";
        trace.addressed += op == "r23_qwen4_moe_top8_addr";
        assert(rows == 1 && blocks == 1);
        ++trace.fast;
        trace.scores = a[2];
        sorted_ids(a[3]);
    } else if (op == "qwen4_moe_route_one_row" || op == "qwen4_moe_route_two_rows" ||
               op == "qwen4_moe_route_four_rows") {
        assert(trace.scalar == 1 && trace.route_blocks == 0);
        trace.route_blocks = blocks;
        sorted_ids(a[2]);
        if (rows == 1 && blocks == 16) histogram(a[5]);
    } else if (op == "qwen4_moe_reduce_m1") {
        assert(blocks == 8 && a[1] == trace.scores && a[0] == trace.expanded);
        trace.partial = a[2];
        ++trace.fused;
    } else if (op == "r27_moe_owner") {
        assert(blocks == 1 && args.size() == 4 && trace.barriers == 1);
        assert(a[0] == trace.partial && a[1] == trace.local_down && a[2] == 1024 + 64 && a[3] == y);
        assert(a[0] != a[1] && !trace.shared_gate && !trace.collective);
        ++trace.owner;
    } else {
        assert(op == "qwen4_moe_reduce_short_batch" && a[2] == trace.selected);
        assert(trace.norm == 1 && a[0] == trace.expanded);
        ++trace.short_batch;
    }
}
}
void peer_read(std::string_view op, int blocks, std::initializer_list<uint32_t> args) {
    if (op == "r27_rotate_route") {
        assert(blocks == 1 && args.size() == 4 && !trace.fast && !trace.peer);
        auto a = args.begin();
        assert(a[0] == 1024 && a[1] == 96 && !((a[2] | a[3]) & 31u));
        ++trace.peer;
        qwen4::launch_local("r27_route_inline", blocks, args);
        return;
    }
    if (op == "qwen4_moe_shared_gate_m1") { assert(blocks == 8); ++trace.shared_gate; }
    else { assert(op == "qwen4_moe_shared_silu_m1" && blocks == 2); ++trace.shared_silu; }
}
void rpu_launch_moe_bincount_scalar_spm_kernel(uint32_t in, uint32_t out, uint32_t counts,
                                              int n, int k, bool convert, bool write_ids, int ranks) {
    assert(in == trace.selected && out == in && counts != in);
    assert(n == rows * routes && k == experts && ranks == tp);
    // The M1 kernel already returns raw U16. Other rows still need FP16 conversion.
    assert(convert == (rows > 1) && write_ids == convert);
    ++trace.bins;
    histogram(counts);
}
void rpu_launch_tile_spm_kernel(uint32_t input, uint32_t out, int, int, int width,
                               int, int copies, int, int ranks) {
    assert(rows == 1 && input == x && !trace.expanded && copies == routes && width == hidden && ranks == tp);
    trace.expanded = out;
}
void rpu_launch_gather_fp16_spm_kernel(uint32_t input, uint32_t, uint32_t out, int, int, int, int n, int) {
    assert(rows > 1 && input == x && !trace.expanded && n == rows * routes);
    trace.expanded = out;
}
void rpu_launch_grouped_parallel_linear_spm_kernel(uint32_t input, int, uint32_t counts, int,
        uint32_t out, int, int, int, int groups, bool up, int ranks, int n, int mode, bool acc32) {
    assert(groups == experts && ranks == tp && mode == 8 && acc32);
    assert(up == (trace.w8 == 0) && (up ? input : out) == trace.expanded);
    check_bins(counts, n);
    ++trace.w8;
}
void rpu_launch_grouped_parallel_linear_uint4_spm_kernel(uint32_t, int, uint32_t counts, int,
        int, uint32_t, int, int, int, bool, int, int, int n) {
    check_bins(counts, n);
    ++trace.w4;
}
void rpu_launch_qwen4_m1_indexed_uint4_spm_kernel(uint32_t input, int, uint32_t selected,
                                                 int, int, uint32_t out, bool up) {
    assert(rows == 1 && !trace.expanded && selected == trace.selected);
    assert(up == (trace.indexed == 0));
    if (up) assert(input == x);
    else trace.expanded = out;
    ++trace.indexed;
}
void r22_launch_fixed_expert(uint32_t input, int weight, uint32_t selected,
                             int scale, int zeros, uint32_t out, bool up) {
    ++trace.fixed;
    rpu_launch_qwen4_m1_indexed_uint4_spm_kernel(input, weight, selected, scale, zeros, out, up);
}
void rpu_launch_moe_topk_scalar_fp16_spm_kernel(...) { ++trace.scalar; }
void rpu_launch_moe_topk_prob_norm_fp16_spm_kernel(...) { ++trace.norm; }
void rpu_launch_slice_spm_kernel(uint32_t, uint32_t, std::initializer_list<int>,
    std::initializer_list<int>, std::initializer_list<int>, int, bool) {}
void gather(uint32_t, uint32_t, int width, int = 1) { trace.gathers += width == experts / tp; }
void shared_projection27(uint32_t, const Projections& w, uint32_t out, bool down) {
    assert(rows == 1 && w.size() == 4 && trace.shared_projections == int(down));
    ++trace.shared_projections;
    if (down) trace.local_down = out;
}
void decode_projection(uint32_t, int, uint32_t out, int, int n, int, const Projections*, int index) {
    if (index == 2) { assert(n == hidden); trace.local_down = out; }
}
void rpu_launch_linear_spm_to_spm_kernel(...) {}
bool fast_w8_ = false;
int router_calls = 0;
bool try_m1_w8(uint32_t, Router, int, uint32_t, int m, int n, int k) {
    assert(m == 1 && n == 384 && k == 2048);
    ++router_calls;
    return true;
}
void rpu_launch_linear_spm_to_spm_acc16_kernel(...) {}
void rpu_launch_softmax_c16_spm_kernel(...) { ++trace.softmax; }
void rpu_launch_silu_mul_exact_strided_spm_kernel(...) {}
void rpu_launch_eltwise_unary_spm_kernel(...) {}
void rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(...) {}
void rpu_launch_cast_uint16_int32_spm_kernel(...) {}
void rpu_launch_all_reduce_sum_residual_kernel(...) { ++trace.collective; }
void rpu_launch_spm_local_shard_copy_kernel(...) { assert(false); }
void rpu_launch_fill_spm_kernel(...) { assert(false); }
void rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(...) { assert(false); }
void rpu_launch_qwen4_verify_pair_uint4_spm_kernel(...) { assert(false); }
void rpu_launch_moe_gather_mul_v2_fp16_spm_kernel(...) { assert(false); }
void rpu_launch_scatternd_add_u16_fp16_spm_kernel(...) { assert(false); }
uint32_t reduce_rows(...) { assert(false); }
""" + stack[start:end] + r"""

int main() {
    for (int t : {1, 2, 4}) for (bool w8 : {false, true}) for (bool indexed : {false, true}) {
        if (indexed && t > 1) continue;
        rows = t;
        StackLayer layer;
        layer.experts_w.resize(w8 ? 4 : 6);
        if (w8 && t == 2) {
            auto no_alloc = [](int) { assert(false); return 0u; };
            try {
                stack_moe(x, y, 96, layer, no_alloc, t, 0, false, true);
                assert(false);
            } catch (const std::runtime_error&) {}  // W4-only verification must reject W8 before routing.
        }
        for (int mode : {0, 1, 2}) for (flags = 0; flags < 128; ++flags) {
            const bool fixed = indexed && !w8 && (flags & identity) && !(flags & census) && mode != 0;
            const bool addressed = fixed && mode == 2;
            trace = {};
            uint32_t next = 1024;
            auto alloc = [&](int size) {
                auto start = next;
                next += (2*size+31) & ~31u;
                assert(next <= sizeof(spm));
                std::fill_n(spm + start/2, size, 0xffff);
                return start;
            };
            stack_moe(x, y, flags & unaligned ? 98 : 96, layer, alloc, t, 0,
                      indexed, false, nullptr, flags & identity, fixed, addressed);
            const bool allowed = indexed && !(flags & census);
            const bool fast = allowed && (flags & top8) && !(flags & unaligned);
            const bool fused = fast && (flags & identity) && (flags & reduce);
            const bool direct = indexed && !w8;
            assert(trace.fast == fast && trace.scalar == !fast);
            assert(trace.fixed == 2 * fixed && trace.addressed == (fast && addressed));
            assert(trace.route_blocks == (fast ? 0 : t > 1 ? t/2 : direct ? 1 : 16));
            assert(trace.bins == (t > 1 || (fast && w8)));
            assert(trace.shared_gate == (allowed && (flags & gate)));
            assert(trace.shared_silu == (allowed && (flags & silu)));
            assert(trace.norm == !fused && trace.fused == fused && trace.short_batch == !fused);
            assert(trace.indexed == 2 * direct && trace.w8 == 2 * w8 && trace.w4 == 2 * (!direct && !w8));
            assert(trace.collective == 1 && !trace.owner && !trace.barriers);
            assert(!trace.shared_projections);
            assert(!trace.network);
            if (indexed && mode == 2) for (int tensors : {-1, 0, 3, 4, 5}) for (int route : {0, 1, 2}) {
                const bool network = route != 0;
                fast_w8_ = true;
                router_calls = 0;
                const GdnRead read{};
                layer.shared.resize(tensors > 0 ? tensors : 0);
                trace = {};
                next = 1024;
                const bool valid = addressed && fused && (flags & gate) && (tensors < 0 || tensors == 4);
                try {
                    stack_moe(x, y, flags & unaligned ? 98 : 96, layer, alloc, t, 0,
                              true, false, route == 2 ? &read : nullptr, flags & identity, fixed, addressed,
                              true, tensors >= 0, network);
                    assert(trace.shared_projections == 2 * int(tensors == 4));
                    assert(trace.network == int(network) && trace.addressed == int(!network));
                    assert(trace.peer == (route == 1));
                    assert(router_calls == (route == 1));
                    assert(trace.softmax == !trace.peer && trace.gathers == !trace.peer);
                    assert(valid && trace.owner == 1 && !trace.collective && trace.barriers == 1);
                } catch (const std::runtime_error&) {
                    assert(!valid && !trace.owner && !trace.collective && !trace.barriers);
                }
                layer.shared.clear();
            }
        }
    }
}
""")
    probe = tmp_path / "moe"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", str(source), "-o", str(probe)],
                   check=True)
    subprocess.run([str(probe)], check=True, cwd=tmp_path)
