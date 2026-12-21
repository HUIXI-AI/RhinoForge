"""Compile the actual compact route and signature with a mock queue, without a device."""

import hashlib
import os
from pathlib import Path
import subprocess

from qwen4_native import native_root


def test_qwen4_raw_top512(tmp_path):
    src = native_root() / "src"
    graph = (src / "ops/qwen4_decode_graph.cpp").read_text()
    stack = (src / "ops/qwen4_tp_layer_stack.inc").read_text()
    rank = (src / "ops/qwen4_decode_group_selection.inc").read_text()
    setter = graph[
        graph.index("    bool set_compact_top512(") : graph.index(
            "\nprivate:", graph.index("    bool set_compact_top512(")
        )
    ]
    cmp = graph[graph.index("    bool try_bind_direct_v27(") : graph.index("    bool try_bind_parallel_scan27(")]
    short = graph[graph.index("    bool try_bind_short_full_index(") : graph.index("    std::vector<int64_t> resident_stats27(")]
    columns = graph[graph.index("    bool try_bind_columns25(") : graph.index("    void set_guarded_qsa(")]
    other_setters = graph[graph.index("    void set_verify_k256(") : graph.index("    void set_fused_hc(")]
    private = (src / "ops/qwen4_a2_private.h").read_text()
    width_fn = private[private.index("inline int width27(") : private.index("struct TailProof27")]
    gate = stack[
        stack.index("        const bool raw_top512 =") : stack.index("        } else if (cache_only) sig.")
    ]
    context = rank[
        rank.index("    static constexpr int pool_size") : rank.index(
            "    template<class Alloc>\n    void index_projection("
        )
    ]
    compact = stack[
        stack.index("        const bool compact = indexed_group") : stack.index(
            "        const bool sparse = early"
        )
    ]
    start = stack.index("        int stripe = compact ?")
    stripe = stack[start : stack.index("        std::vector<at::Tensor> next(1);", start)]
    assert "tagged_sort27(pool_size, scores, ids, top, selected, true);" in rank
    assert "/*shard_index=*/paired_heads, fixed_weights, paged_cmp," in stack
    assert stack.count("use_norms ? n + Recurrent::index_offset : 0u, fill_norms);") == 3
    rank = rank[rank.index("    static void tagged_sort27(") :]
    assert '.def("set_compact_top512", &Qwen4Decode::set_compact_top512)' in graph
    assert "bool compact_top512_ = false;" in graph
    assert "fixed_weights, raw_top512, use_slots23, index_rows," in stack
    assert "(stream_index || reserved) ? &ahead : nullptr, cmp27, fold27, pool_q," in stack
    assert "use_norms ? n + Recurrent::index_offset : 0u, fill_norms);" in stack
    assert '.def("try_bind_columns25", &Qwen4Decode::try_bind_columns25)' in graph
    assert "bool columns25_ = false;" in graph
    assert '.def("try_bind_four26", &Qwen4Decode::try_bind_four26)' in graph
    assert "bool four26_ = false;" in graph
    pages = (src / "ops/qwen4_sparse_kv_pages.inc").read_text()
    assert 'four ? "r26_qsa_read_four" : "r24_qsa_read_packed_k"' in pages
    assert 'column_heads25(plans, q, gate, full, alloc, four26_, direct_v);' in pages
    assert "fixed_weights, inject_shards, use_columns25, direct_v," in stack
    assert stack.count("mixer, fill_norms);") == 2
    assert "fill_norms = load27 || owner27->norm_sources != sig.dyn_dims;" in stack
    assert stack.index("if (fill_norms) owner27->norm_sources.clear();") < stack.index("const uint32_t norm_base =")
    assert stack.index("Qwen4 lost live GDN banks") < stack.index("if (fill_norms) owner27->norm_sources = sig.dyn_dims;")
    assert "gathered, compact, alloc, false, columns, direct_v);" in graph
    ref = hashlib.sha256((src / "rhinoOpLib_current.ref").read_bytes()).hexdigest()
    assert ref == "91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096"
    assert f"asset-sha256={ref}" in (src / "rhinoOpLib_current.ref.kernels").read_text().splitlines()
    source = tmp_path / "compact_top.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include "core/rpu_graph_program_contracts.h"
#define TORCH_CHECK(x, ...) do { if (!(x)) throw 1; } while (0)
struct KernelCache {
"""
        + f'    std::string ref = "{ref}";'
        + r"""
    std::string missing_kernel, missing_program, incomplete_contract;
    int mask = 3;
    bool kernel = true, program = true;
    static KernelCache& instance() { static KernelCache c; return c; }
    std::string active_oplib_sha256() { return ref; }
    bool get_kernel(const char* op) { return kernel && op != missing_kernel; }
    bool get_program(const char* op) { return program && op != missing_program; }
    int graph_snapshot_program_contracts(const char* op) {
        const int rights = rpu_graph_program_contracts::audited_contracts(ref, op);
        return rights & (op == incomplete_contract ? 1 : mask);
    }
};
#include <array>
#include <algorithm>
std::vector<int> calls;
struct Kernel {
    std::string program;
    uint32_t regs[67]{};
    void set_regs(int n, uint32_t value) { assert(n >= 0 && n < 67); regs[n] = value; }
};
struct RpuKernelGraph {
    static inline bool census = false, compare = false;
    static RpuKernelGraph& active(){ static RpuKernelGraph g; return g; }
    bool kernel_register_census_active() { return census; }
    static inline bool building = false;
    static bool has_active() { return building; }
    Kernel* get_kernel_reset(const char* name) {
        static Kernel k;
        k = Kernel{name};
        return &k;
    }
    void set_broadcast_mode(bool flag) { assert(flag); }
    void enqueu_kernel(const Kernel& k, std::array<uint16_t, 3> dims, int ranks) {
        int width = k.regs[8];
        bool payload = k.regs[2] != 0;
        assert(width == 512 || width == 1024 || width == 2048 || width == 4096 || width == 8192);
        if (compare) {
            assert(k.program == (payload ? "r27_qsa_payload" :
                   width == 4096 ? "r27_qsa_slots" : "r27_qsa_dual"));
            assert(payload ? (width == 512 || width == 1024 || width == 2048 || width == 4096) : width >= 4096);
        } else {
            assert(k.program == (width == 1024 ? "qwen4_qsa_top512_m1" :
                   width == 4096 ? "r22_qsa_make_slots" : "r23_qsa_local_tags"));
            assert(payload == (width == 1024));
        }
        assert(k.regs[0] && k.regs[4] && k.regs[6]);
        assert(k.regs[25] == 0xa92 && k.regs[26] == 0x892 && k.regs[29] == 0xfc00);
        assert(k.regs[30] == 512 && k.regs[31] == 32);
        assert(k.regs[10] == width && k.regs[12] == width / 16 && k.regs[13] == width / 16);
        assert(k.regs[64] == (width == 8192 ? 2 : 1) && k.regs[65] == 1 && k.regs[66] == 1);
        assert(ranks == 8 && dims[0] == k.regs[64] && dims[1] == 1 && dims[2] == 1);
        calls.push_back(width);
    }
};
RpuKernelGraph* GET_QUEUE(int n) { assert(n == 8); return &RpuKernelGraph::active(); }
namespace qwen4 {
    bool vector_enabled() { return true; }
    int ranks(int n) { return n; }
    void launch_local(std::string name, int ctas, std::array<uint32_t,3> buffers, int shift = 0) {
        assert(ctas == 32 && buffers[0] && buffers[1] && buffers[2] == 128);
        assert(shift == 0 || shift == 3 || shift == 4);
        assert(name == (shift ? "r23_qsa_restore_groups" : "r22_qsa_lookup_slots"));
        calls.push_back(11 + shift);
    }
}
namespace SpmAllocator { struct ScopedTemporary {}; }
namespace qwen4_a2 {
    constexpr int keep_rows = 40960;
"""
        + width_fn
        + r"""
}
std::vector<int> index_stages;
struct IndexRead27 {
    const void* next;
    bool weighted;
    void start() const { index_stages.push_back(2); }
    void join() const { index_stages.push_back(4); }
};
enum class ValuOpType { ADD };
void rpu_launch_eltwise_binary_spm_kernel(...) {}
namespace graph_dma {
    bool enabled = true;
    bool active() { return enabled; }
}
int intake, folds;
uint32_t index_dot(...) { index_stages.push_back(1); return 32; }
void peer_read(std::string op, int blocks, std::array<uint32_t,3> args, uint32_t extra) {
    assert(op == "r27_fold_pull" && graph_dma::active());
    assert(args[0] == 32 && args[1] == 32 && args[2] == (1u << (extra >> 16)));
    assert(blocks * 256u == args[2] && (extra & 65535) == uint32_t(intake));
    index_stages.push_back(3);
    ++folds;
}
uint32_t balanced_scores(...) { throw 1; }
void gather(int, int, int) { calls.push_back(0); }
void rpu_launch_qwen4_qsa_raw_top512_spm_kernel(int, int, int, int dst, int stripe, bool merge) {
    assert(stripe == 512 || stripe == 1024 || stripe == 2048);
    if (merge) assert(dst == 128);
    calls.push_back(merge ? 4096 : stripe);
}
void rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(int,int,int,int,int,int,int,int width,int,bool,int) {
    calls.push_back(-width);
}
bool g_rpu_ddr_flush_force_enabled = true;
struct Decoder {
    std::mutex mu_;
    std::vector<int> slots_;
    struct { bool defined() { return true; } } m1_block_ids_;
    bool compact_top512_ = false, indexed_m1_ = true, mtp_ = false, verify_k256_ = false;
    bool guarded_qsa_ = false, reduce_vocab_m1_ = true, hc_gate4_m1_ = true;
    bool zero22_ = false, gather_m1_ = true;
    int long23_ = 0, last_tag = -1;
    bool four26_ = false, compare27_ = false, import27_ = false;
    bool full27_ = false, index27_ = false, stream27_ = false;
    bool initial_gdn_ = false, short_full_index_ = false, parallel_scan27_ = false, pending = false, uncertain = false;
    bool rpu_graph_async_end_pending() const { return pending; }
    bool rpu_graph_async_end_unconfirmed() const { return uncertain; }
    bool joined_compact = false, joined_pages = false, resident = false;
    bool addr23_ = false, identity_expert_ids_ = false, joined27_ = false, resident27_ = false;
    bool owner_sum27_ = false, fixed22 = false;
    int hc_lookups = 0;
    void prepare_hc_lookup() { ++hc_lookups; }
    bool same_gates_ = false, hc_update_ = false, replicas = true;
    bool replicated_gates() const { return replicas; }
    bool hc_send27_ = false, shared27_ = false, route27_ = false, direct_v27_ = false;
    bool columns25_ = false, allow22_ = true, selected_columns = false;
    std::vector<int> last_shapes;
    int a2_mode24_ = 0, pos = 0, first = 0, count = 0, index = 0, state = 0;
    struct Resident {
        bool short_request = false;
        int keep_width = 0, keep_count = 0;
        bool ready = false;
        int reserved_rows() const { return keep_width * (keep_count + 1); }
        bool match_tiles(int, int width, bool approved) {
            const bool reuse = ready && approved && width == keep_width;
            ready = approved && width == keep_width;
            return reuse;
        }
    } tiles;
    Resident* owner27 = &tiles;
    bool allow_history = false;
    int scans = 0, full_reads = 0, checked_width = 0;
    bool admit_a2_24(int stripe, int p, int, int, int, int, std::array<uint64_t, 70>*,
                     int width=0, bool full=false) {
        assert(p == pos && width > 0 && (full ? width == stripe : width < stripe));
        ++(full ? full_reads : scans);
        checked_width = width;
        return allow_history;
    }
    int expert_w8_mask_ = 0, tp = 8;
"""
        + short
        + other_setters
        + setter
        + cmp
        + columns
        + rank
        + context
        + r"""
    bool eligible_at(int pos, bool indexed_group = true) {
        this->pos = pos;
        const int rows = 1;
"""
        + compact
        + stripe
        + r"""
        return eligible(rows, stripe, compact, false, false, false);
    }

    bool eligible(int rows, int stripe, bool compact, bool verify, bool draft, bool cache_only,
                  bool target_group = true) {
        struct { std::vector<int> shapes; } sig;
        auto use_guarded_qsa = [](int) { return false; };
        const bool paired_heads = indexed_m1_ && !draft && !verify && !compact && pos >= 2051 && pos < 8192;
        const bool gate4_m1 = hc_gate4_m1_ && indexed_m1_ && !verify && !draft && !cache_only &&
                              rows == 1 && !RpuKernelGraph::active().kernel_register_census_active();
"""
        + gate
        + r"""
        }
        last_shapes = sig.shapes;
        last_tag = compact ? last_shapes.back() : -1;
        auto has = [&](int tag) { return std::count(last_shapes.begin(), last_shapes.end(), tag) == 1; };
        assert(has(1009) == raw_top512);
        assert(has(271527) == (hc_send27_ && has(271327) && gate4_m1));
        assert(has(272527) == has(271527));
        assert(has(287301) == (same_gates_ && has(271527)));
        assert(has(272927) == (compare27_ && paired_heads && tp == 8 && rows == 1 && !cache_only &&
                               !mtp_ && !verify_k256_ && !RpuKernelGraph::census));
        assert(has(271727) == (shared27_ && has(271327)));
        assert(has(271827) == (route27_ && has(271327) && identity_expert_ids_));
        assert(has(271927) == (direct_v27_ && four26_ && joined_compact && resident && use_columns25));
        assert(has(271127) == (compare27_ && (raw_top512 || use_slots23) &&
                               !RpuKernelGraph::census));
        assert((has(230101) || has(230102)) == use_slots23);
        assert(has(250064) == use_columns25);
        assert(has(260004) == (use_columns25 && four26_));
        selected_columns = use_columns25;
        assert(!use_slots23 || !raw_top512);
        return raw_top512;
    }
};
int main() {
    Decoder g;
    auto& cache = KernelCache::instance();
    auto eligible = [&] { return g.eligible(1, 512, true, false, false, false); };
    assert(!eligible() && !g.set_compact_top512(false));
    for (int mask : {0, 1, 2}) {
        cache.mask = mask;
        assert(!g.set_compact_top512(true) && !eligible());
    }
    cache.mask = 3;
    for (auto* field : {&cache.kernel, &cache.program, &g.indexed_m1_}) {
        *field = false;
        assert(!g.set_compact_top512(true) && !eligible());
        *field = true;
    }
    const auto saved_ref = cache.ref;
    cache.ref[0] ^= 1;
    assert(!g.set_compact_top512(true) && !eligible());
    cache.ref = saved_ref;
    assert(g.set_compact_top512(true) && eligible());
    for (int pos : {2047, 8191, 8192, 16383, 16384, 32767, 32768, 65535, 65536, 131072, 262143}) {
        assert(g.eligible_at(pos) == (pos >= 8192 && pos < 65536));
        assert(!g.eligible_at(pos, false));
    }
    try { g.set_indexed_m1(false); assert(false); } catch (int) {}
    try { g.set_verify_k256(true); assert(false); } catch (int) {}
    assert(eligible() && g.indexed_m1_ && !g.verify_k256_);
    assert(g.reduce_vocab_m1_ && g.hc_gate4_m1_);
    for (int bit = 0; bit < 10; ++bit) {
        g.tp = bit == 0 ? 4 : 8;
        g.indexed_m1_ = bit != 1;
        g.mtp_ = bit == 2;
        g.verify_k256_ = bit == 3;
        assert(!g.eligible(bit == 4 ? 2 : 1, bit == 5 ? 4096 : 512,
                           bit != 6, bit == 7, bit == 8, bit == 9));
    }
    auto alloc = [](uint32_t n) { return n; };
    for (int width : {512, 1024, 2048, 4096, 8192}) {
        bool raw = g.eligible(1, width, true, false, false, false);
        assert(raw == (width <= 2048));
        for (bool enable : {false, true}) {
            calls.clear();
            g.rank_stripes(0, nullptr, width, 64, 0, 0, alloc, enable && raw);
            int sign = enable && raw ? 1 : -1;
            assert((calls == std::vector<int>{sign*width,0,0,sign*4096}));
        }
    }
    for (int mode : {2,3}) {
        g.long23_ = mode;
        for (int pos : {8191,8192,16383,16384,32767,32768,65535,65536,131071,131072,262128,262143}) {
            bool raw = g.eligible_at(pos);
            assert(raw == (pos >= 8192 && pos < 65536));
            if (pos < 65536) assert(g.last_tag == (raw ? 1009 : -1));
            else assert(g.last_tag == (mode == 2 ? 230101 : 230102));
        }
        for (int w : {4096,8192}) {
            for (int bit=0; bit<12; bit++) {
                g.tp = bit==0 ? 4 : 8;
                g.indexed_m1_ = bit!=1;
                g.mtp_ = bit==2;
                g.verify_k256_ = bit==3;
                g.guarded_qsa_ = bit==4;
                g.compact_top512_ = bit!=5;
                RpuKernelGraph::census = bit==6;
                assert(!g.eligible(bit==7 ? 2 : 1,w,bit!=8,bit==9,bit==10,bit==11));
                assert(g.last_tag != 230101 && g.last_tag != 230102);
            }
            assert(!g.eligible(1,w,true,false,false,false));
            calls.clear();
            g.rank_stripes(0,nullptr,w,64,0,0,alloc,false,true);
            std::vector<int> expected = mode==2 ? std::vector<int>{-w,0,0,4096,11} :
                w==4096 ? std::vector<int>{4096,0,0,4096,14} :
                          std::vector<int>{8192,1024,0,0,4096,15};
            assert(calls == expected);
            for (int bit=0; bit<5; ++bit) {
                g.gather_m1_ = bit!=0;
                RpuKernelGraph::census = bit==1;
                calls.clear();
                try {
                    g.rank_stripes(0,nullptr,bit==2?2048:w,bit==3?65:64,0,0,alloc,bit==4,true);
                    assert(false);
                } catch (int) {}
                assert(calls.empty());
            }
        }
    }
    // Exercise the actual cold binder with the installed REF contracts.
    auto rejected = [&] { assert(!g.try_bind_columns25() && !g.columns25_); };
    assert(!g.columns25_ && !g.selected_columns);
    for (int mode : {0, 2}) { g.long23_ = mode; rejected(); }
    g.long23_ = 3;
    for (auto* flag : {&g.compact_top512_, &g.indexed_m1_, &g.allow22_, &g_rpu_ddr_flush_force_enabled}) {
        *flag = false; rejected(); *flag = true;
    }
    for (auto* flag : {&g.mtp_, &g.verify_k256_, &g.guarded_qsa_}) {
        *flag = true; rejected(); *flag = false;
    }
    g.tp = 4; rejected(); g.tp = 8;
    g.expert_w8_mask_ = 1; rejected(); g.expert_w8_mask_ = 0;
    cache.ref[0] ^= 1; rejected(); cache.ref = saved_ref;
    for (const char* name : {
            "gemm_fp16_spm_16b_w64x128_k128_1core_buf1_nn_lpaddr_univ",
            "gemm_fp16_spm_16b_w64x64_k128_1core_buf1_nt_lpaddr_univ",
            "r24_qsa_read_packed_k", "r24_qsa_exchange_v64", "peer_q", "peer_qk", "peer_pv",
            "softmax_c16_gauto", "binary_scalar", "binary_1xC_NxC_tileC", "unary",
            "fill", "binary_sameshape", "qwen4_gather_tp8_m1"}) {
        assert(cache.graph_snapshot_program_contracts(name) == 3);
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = name;
            rejected();
            defect->clear();
        }
    }
    auto frozen = [&] { try { g.try_bind_columns25(); assert(false); } catch (int) {} };
    RpuKernelGraph::building = true; frozen(); RpuKernelGraph::building = false;
    g.slots_.push_back(1); frozen(); g.slots_.clear();
    assert(!g.columns25_);
    g.eligible_at(32768);
    const auto raw_shapes = g.last_shapes;
    g.eligible_at(131072);
    const auto long_shapes = g.last_shapes;
    assert(!g.try_bind_four26() && !g.four26_);
    cache.missing_kernel = "r26_qsa_read_four";
    assert(g.try_bind_columns25() && g.columns25_ && !g.four26_);
    cache.missing_kernel.clear();
    frozen();
    assert(g.columns25_);
    for (int pos : {8191, 8192, 32768, 65535, 65536, 131072, 262143}) {
        g.eligible_at(pos);
        assert(g.selected_columns == (pos >= 8192));
        if (pos == 32768 || pos == 131072) {
            const auto& before = pos == 32768 ? raw_shapes : long_shapes;
            auto after = g.last_shapes;
            assert(before != after);
            after.erase(std::find(after.begin(), after.end(), 250064));
            assert(before == after);
        }
    }
    for (int width : {512, 1024, 2048, 4096, 8192}) {
        for (int bit = 0; bit < 8; ++bit) {
            g.guarded_qsa_ = bit == 0;
            RpuKernelGraph::census = bit == 1;
            g.eligible(bit == 2 ? 2 : 1, width, bit != 3, bit == 4, bit == 5, bit == 6, bit != 7);
            assert(!g.selected_columns);
        }
        g.eligible(1, width, true, false, false, false);
        assert(g.selected_columns);
    }
    auto no_four = [&] { assert(!g.try_bind_four26() && g.columns25_ && !g.four26_); };
    cache.ref[0] ^= 1; no_four(); cache.ref = saved_ref;
    g.tp = 4; no_four(); g.tp = 8;
    g_rpu_ddr_flush_force_enabled = false; no_four(); g_rpu_ddr_flush_force_enabled = true;
    for (const auto* op : {"r26_qsa_read_four", "r24_qsa_read_packed_k", "peer_qk"}) {
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = op; no_four(); defect->clear();
        }
    }
    auto frozen_four = [&] { try { g.try_bind_four26(); assert(false); } catch (int) {} };
    RpuKernelGraph::building = true; frozen_four(); RpuKernelGraph::building = false;
    g.slots_.push_back(1); frozen_four(); g.slots_.clear();
    assert(g.try_bind_four26() && g.four26_ && g.columns25_);
    frozen_four();
    for (int pos : {8191, 8192, 32768, 65535, 65536, 131072, 262143}) {
        g.eligible_at(pos);
        assert(g.selected_columns == (pos >= 8192));
    }
    for (int width : {512, 1024, 2048, 4096, 8192}) {
        for (int bit = 0; bit < 8; ++bit) {
            g.guarded_qsa_ = bit == 0;
            RpuKernelGraph::census = bit == 1;
            g.eligible(bit == 2 ? 2 : 1, width, bit != 3, bit == 4, bit == 5, bit == 6, bit != 7);
            assert(!g.selected_columns);
        }
        g.eligible(1, width, true, false, false, false);
        assert(g.selected_columns);
    }
    auto shard_reject = [&] { assert(!g.try_bind_owner_sum27() && !g.owner_sum27_); };
    assert(!g.try_bind_hc_send27() && !g.hc_send27_);
    assert(!g.try_bind_shared27() && !g.shared27_);
    assert(!g.try_bind_route27() && !g.route27_);
    assert(!g.try_bind_direct_v27() && !g.direct_v27_);
    shard_reject();
    g.zero22_ = g.addr23_ = g.identity_expert_ids_ = g.joined27_ = g.resident27_ = true;
    for (auto* required : {&g.zero22_, &g.addr23_, &g.identity_expert_ids_, &g.joined27_, &g.resident27_}) {
        *required = false; shard_reject(); *required = true;
    }
    cache.ref[0] ^= 1; shard_reject(); cache.ref = saved_ref;
    for (const auto* op : {"r27_moe_owner", "qwen4_hc_inject_m1", "qwen4_moe_shared_gate_m1"}) {
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = op; shard_reject(); defect->clear();
        }
    }
    auto shard_frozen = [&] { try { g.try_bind_owner_sum27(); assert(false); } catch (int) {} };
    RpuKernelGraph::building = true; shard_frozen(); RpuKernelGraph::building = false;
    g.slots_.push_back(1); shard_frozen(); g.slots_.clear();
    assert(g.hc_lookups == 0);
    assert(g.try_bind_owner_sum27() && g.owner_sum27_ && g.hc_lookups == 1);
    shard_frozen();
    {
        auto reject = [&] { assert(!g.try_bind_hc_send27() && !g.hc_send27_); };
        auto frozen = [&] { try { g.try_bind_hc_send27(); assert(false); } catch (int) {} };
        RpuKernelGraph::building = true; frozen(); RpuKernelGraph::building = false;
        g.slots_.push_back(1); frozen(); g.slots_.clear();
        for (auto* required : {&g.hc_gate4_m1_, &g.joined27_, &g.resident27_}) {
            *required = false; reject(); *required = true;
        }
        g.tp = 4; reject(); g.tp = 8;
        cache.ref[0] ^= 1; reject(); cache.ref = saved_ref;
        for (const auto* op : {"r27_norm_all", "r27_blend_pair", "r27_gate_direct", "r27_gdn_thin", "r27_w8_wide", "r27_qkv_ahead", "r27_index_wide", "r27_hc_send8", "qwen4_hc_norm_m1", "qwen4_hc_gather_m1"}) {
            for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
                *defect = op; reject(); defect->clear();
            }
        }
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = "r28_gate_one";
            assert(g.try_bind_hc_send27() && g.hc_send27_ && !g.same_gates_ && !g.hc_update_);
            g.hc_send27_ = false;
            for (const auto* op : {"r30_hc_join", "r30_hc_end", "qwen4_gather_tp8_m1"}) {
                *defect = op;
                assert(g.try_bind_hc_send27() && g.hc_send27_ && g.same_gates_ && !g.hc_update_);
                g.hc_send27_ = false;
            }
            defect->clear();
        }
        g.replicas = false;
        assert(g.try_bind_hc_send27() && !g.same_gates_ && !g.hc_update_);
        g.replicas = true;
        g.hc_send27_ = false;
        assert(g.try_bind_hc_send27() && g.hc_send27_ && g.same_gates_ && g.hc_update_);
        frozen();
    }
    {
        auto reject = [&] { assert(!g.try_bind_shared27() && !g.shared27_); };
        auto frozen = [&] { try { g.try_bind_shared27(); assert(false); } catch (int) {} };
        RpuKernelGraph::building = true; frozen(); RpuKernelGraph::building = false;
        g.slots_.push_back(1); frozen(); g.slots_.clear();
        for (auto* required : {&g.indexed_m1_, &g.zero22_}) {
            *required = false; reject(); *required = true;
        }
        g.tp = 4; reject(); g.tp = 8;
        cache.ref[0] ^= 1; reject(); cache.ref = saved_ref;
        for (const auto* op : {"qwen4_gdn_in_m1", "r27_down_n64"}) {
            for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
                *defect = op; reject(); defect->clear();
            }
        }
        assert(g.try_bind_shared27() && g.shared27_);
        frozen();
    }
    {
        auto reject = [&] { assert(!g.try_bind_route27() && !g.route27_); };
        auto frozen = [&] { try { g.try_bind_route27(); assert(false); } catch (int) {} };
        RpuKernelGraph::building = true; frozen(); RpuKernelGraph::building = false;
        g.slots_.push_back(1); frozen(); g.slots_.clear();
        for (auto* required : {&g.owner_sum27_, &g.indexed_m1_, &g.addr23_, &g.identity_expert_ids_}) {
            *required = false; reject(); *required = true;
        }
        g.tp = 4; reject(); g.tp = 8;
        cache.ref[0] ^= 1; reject(); cache.ref = saved_ref;
        for (const auto* op : {"r27_rotate_route", "r27_route_inline", "r23_qwen4_moe_top8_addr", "qwen4_moe_reduce_m1"}) {
            for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
                *defect = op; reject(); defect->clear();
            }
        }
        assert(g.try_bind_route27() && g.route27_);
        frozen();
    }
    {
        auto reject = [&] { assert(!g.try_bind_direct_v27() && !g.direct_v27_); };
        auto frozen = [&] { try { g.try_bind_direct_v27(); assert(false); } catch (int) {} };
        RpuKernelGraph::building = true; frozen(); RpuKernelGraph::building = false;
        g.slots_.push_back(1); frozen(); g.slots_.clear();
        for (auto* required : {&g.four26_, &g.columns25_, &g.joined27_, &g.resident27_}) {
            *required = false; reject(); *required = true;
        }
        g.tp = 4; reject(); g.tp = 8;
        cache.ref[0] ^= 1; reject(); cache.ref = saved_ref;
        for (const auto* op : {"r27_qsa_direct_v", "r26_qsa_read_four", "peer_q", "peer_pv",
                                 "r27_query", "r27_scores", "r27_gated", "r27_fold_pull", "r27_pool_q"}) {
            for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
                *defect = op; reject(); defect->clear();
            }
        }
        assert(g.try_bind_direct_v27() && g.direct_v27_);
        frozen();
    }
    for (bool held : {false,true}) for (bool joined : {false,true}) for (bool fixed : {false,true}) {
        g.joined_compact = joined;
        g.resident = held;
        g.fixed22 = fixed;
        g.eligible_at(131072);
        assert(std::count(g.last_shapes.begin(),g.last_shapes.end(),271327) == int(held && joined && fixed));
        g.hc_gate4_m1_ = false;
        g.eligible_at(131072);
        assert(!std::count(g.last_shapes.begin(), g.last_shapes.end(), 271527));
        g.hc_gate4_m1_ = true;
    }
    g.joined_compact = false;
    g.resident = g.joined_pages = g.fixed22 = true;
    g.eligible_at(4096);
    assert(std::count(g.last_shapes.begin(), g.last_shapes.end(), 271327) == 1);
    assert(!std::count(g.last_shapes.begin(), g.last_shapes.end(), 271927));
    g.joined_pages = false;
    g.resident = g.joined_compact = g.fixed22 = g.zero22_ = false;
    // Same proof input, with successful and rejected tail scans. No narrow
    // failure may silently turn into a full-width prefetch in the same call.
    g.joined_compact = g.resident = g.stream27_ = g.index27_ = true;
    auto prefetch = [&](int pos, int stripe, int width) {
        const bool full = width == 0;
        for (bool allowed : {false, true}) {
            g.allow_history = allowed;
            g.scans = g.full_reads = 0;
            g.eligible_at(pos);
            assert(g.selected_columns && g.scans == int(!full) && g.full_reads == int(full));
            assert(g.checked_width == (full ? stripe : width));
            auto count = [&](int tag) { return std::count(g.last_shapes.begin(),g.last_shapes.end(),tag); };
            assert(count(280004) == int(allowed && g.checked_width < 4096));
            assert(count(280007) == int(allowed && g.checked_width >= 4096));
            assert(count(270500 + g.checked_width) == int(allowed && !full));
        }
    };
    prefetch(8192, 512, 0);
    prefetch(16383, 512, 0);
    prefetch(16384, 1024, 0);
    prefetch(32767, 1024, 0);
    prefetch(32768, 2048, 1280);
    prefetch(57343, 2048, 1792);
    prefetch(57344, 2048, 0);
    prefetch(65535, 2048, 0);
    prefetch(65536, 4096, 2176);
    prefetch(126975, 4096, 3968);
    prefetch(126976, 4096, 0);
    prefetch(131071, 4096, 0);
    prefetch(131072, 8192, 4352);
    {
        Decoder test;
        test.parallel_scan27_=test.stream27_=test.index27_=test.direct_v27_=true;
        test.compare27_=test.hc_send27_=true;
        for (auto* key : {&test.parallel_scan27_, &test.stream27_, &test.index27_,
                          &test.direct_v27_, &test.compare27_, &test.hc_send27_,
                          &g_rpu_ddr_flush_force_enabled, &test.pending, &test.uncertain}) {
            *key=!*key;
            assert(!test.try_bind_short_full_index() && !test.short_full_index_);
            *key=!*key;
        }
        auto reject=[&] { try { test.try_bind_short_full_index(); assert(false); } catch(int){} };
        test.slots_.push_back(1);reject();test.slots_.clear();
        RpuKernelGraph::building=true;reject();RpuKernelGraph::building=false;
        test.resident27_=test.joined27_=true;
        for (auto* key : {&test.resident27_, &test.joined27_, &test.parallel_scan27_,
                          &test.stream27_, &test.index27_, &test.direct_v27_, &test.compare27_,
                          &test.hc_send27_, &g_rpu_ddr_flush_force_enabled, &test.pending, &test.uncertain}) {
            *key=!*key;
            assert(!test.try_bind_initial_gdn() && !test.initial_gdn_);
            *key=!*key;
        }
        auto refuse=[&] { try { test.try_bind_initial_gdn(); assert(false); } catch(int){} };
        test.slots_.push_back(1);refuse();test.slots_.clear();
        RpuKernelGraph::building=true;refuse();RpuKernelGraph::building=false;
        assert(test.try_bind_initial_gdn());refuse();
        assert(!test.short_full_index_);
        assert(test.try_bind_short_full_index());reject();
        g.short_full_index_=true;
        prefetch(131072, 8192, 4352);
        g.tiles.short_request=true;
        prefetch(131072, 8192, 0);
        prefetch(133119, 8192, 0);
        g.tiles.short_request=false;
        prefetch(131072, 8192, 4352);
        g.short_full_index_=false;
    }
    prefetch(253951, 8192, 7936);
    prefetch(253952, 8192, 0);
    prefetch(262143, 8192, 0);
    // Build, reuse, invalidation and a fresh load after the failed proof
    // must receive distinct graph signatures even with the same SPM layout.
    g.compare27_ = true;
    g.first = 1;
    g.count = 39;
    for (int p : {8193, 32769, 65537, 131073}) {
        g.tiles.keep_width = p == 8193 ? 512 : p == 32769 ? 1280 : p == 65537 ? 2176 : 4352;
        g.tiles.keep_count = p == 8193 ? 9 : p == 32769 ? 7 : p == 65537 ? 3 : 1;
        g.tiles.ready = false;
        int step = 0;
        for (bool allowed : {true,true,false,true,true}) {
            g.allow_history = allowed;
            g.eligible_at(p + step);
            const auto& key = g.last_shapes;
            const int tag = allowed ? g.tiles.keep_count * 2 + int(step == 1 || step == 4) : 0;
            assert(std::count(key.begin(), key.end(), 274400 + g.tiles.reserved_rows()) == 1);
            assert(std::count(key.begin(), key.end(), 274500 + tag) == 1);
            ++step;
        }
    }
    g.first = g.count = 0;
    g.tiles = {};
    g.compare27_ = false;
    g.index27_ = g.stream27_ = false;
    g.full27_ = true;
    prefetch(32768, 2048, 0);
    prefetch(65536, 4096, 0);
    prefetch(131072, 8192, 0);
    g.full27_ = g.joined_compact = g.resident = false;
    auto cmp_reject = [&] { assert(!g.try_bind_compare27() && !g.compare27_); };
    cmp_reject();
    g.zero22_ = true;
    cache.ref[0] ^= 1; cmp_reject(); cache.ref = saved_ref;
    for (const auto* op : {"r27_qsa_payload", "r27_qsa_slots", "r27_qsa_dual"}) {
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = op; cmp_reject(); defect->clear();
        }
    }
    auto cold = [&] { try { g.try_bind_compare27(); assert(false); } catch (int) {} };
    RpuKernelGraph::building = true; cold(); RpuKernelGraph::building = false;
    g.slots_.push_back(1); cold(); g.slots_.clear();
    for (const auto* op : {"r27_import_k", "r27_import_v"}) {
        for (auto* defect : {&cache.missing_kernel, &cache.missing_program, &cache.incomplete_contract}) {
            *defect = op;
            assert(g.try_bind_compare27() && g.compare27_ && !g.import27_);
            g.compare27_ = false;
            defect->clear();
        }
    }
    assert(g.try_bind_compare27() && g.compare27_ && g.import27_);
    cold();
    RpuKernelGraph::compare = true;
    for (int pos : {2050,2051,4096,5119,5120,8191,8192,16384,32767,32768,65535,65536,131071,131072,262143}) {
        for (bool census : {false,true}) {
            RpuKernelGraph::census = census;
            g.eligible_at(pos);
            assert((std::count(g.last_shapes.begin(),g.last_shapes.end(),271127) == 1)
                   == (!census && pos >= 8192));
            assert((std::count(g.last_shapes.begin(),g.last_shapes.end(),272927) == 1)
                   == (!census && pos >= 2051 && pos < 8192));
        }
    }
    RpuKernelGraph::census = false;
    for (int width : {512,1024,2048,4096,8192}) {
        calls.clear();
        g.rank_stripes(32,nullptr,width,64,32,32,alloc,width<=2048,width>2048,0,nullptr,true);
        auto expected = width <= 2048 ? std::vector<int>{width,0,0,4096} :
                        width == 4096 ? std::vector<int>{4096,0,0,4096,14} :
                                        std::vector<int>{8192,1024,0,0,4096,15};
        assert(calls == expected);
        for (int rows : {0, width / 2}) {
            calls.clear();
            intake = rows ? rows : width;
            folds = 0;
            g.rank_stripes(32,nullptr,width,64,32,32,alloc,width<=2048,width>2048,rows,nullptr,true,true);
            assert(calls == expected && folds == 1);
            for (bool weighted : {false,true}) for (bool load : {true,false}) {
                index_stages.clear();
                calls.clear();
                IndexRead27 preload{load ? &g : nullptr, weighted};
                folds=0;
                g.rank_stripes(32,nullptr,width,64,32,32,alloc,width<=2048,width>2048,rows,&preload,true,true);
                const auto stages = !load ? std::vector<int>{1,3} :
                                    weighted ? std::vector<int>{1,2,3,4} : std::vector<int>{1,3,2,4};
                assert(calls==expected && folds==1 && index_stages==stages);
            }
            for (int defect = 0; defect < 4; ++defect) {
                graph_dma::enabled = defect != 0;
                try {
                    g.rank_stripes(32,nullptr,width,64,32,32,alloc,width<=2048,width>2048,
                                   defect == 1 ? width+128 : defect == 2 ? 1 : rows,
                                   nullptr,defect != 3,true);
                    assert(false);
                } catch (int) {}
                assert(folds == 1);
            }
        }
    }
    g.slots_.push_back(1);
    try { g.set_compact_top512(false); assert(false); } catch (int) {}
    assert(eligible());
}
"""
    )
    exe = tmp_path / "compact_top"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(src), str(source), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_qwen4_top512_registers(tmp_path):
    """Check the TP8 raw register ABI and reject unsupported sizes before launch."""
    root = native_root()
    src = (root / "src/ops/rpu_moe_index_shuffle.cpp").read_text()
    support = (root / "src/core/rpu_helpers.h").read_text()
    defines = support[
        support.index("#define ALU_MAX_FP16_WMODE") : support.index("#define F32_TO_F16_RATIO")
    ]
    helper = src[src.index("void set_reg_u32(") : src.index("size_t align256(")]
    align = src[src.index("size_t align16(") : src.index("uint32_t alloc_spm_bytes(")]
    launch = src[src.index("constexpr int64_t KVSORT_SLICE_SIZE") : src.index("struct FullKvsortParams")]
    source = tmp_path / "reg.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <array>
#include <limits>
#include <string>
#include <vector>
#define TORCH_CHECK(x, ...) do { if (!(x)) throw 1; } while (0)
constexpr int tp=8;
namespace rhino_lkn { constexpr int kKernelRegOk=0; }
namespace qwen4 { std::vector<uint8_t> ranks(int n) {
    assert(n==8);
    return {0,1,2,3,4,5,6,7};
}}
struct Kernel_t {
    std::array<uint16_t,67> regs;
    void reset_regs() { regs.fill(0); }
    int set_regs(int n,uint16_t v) { regs.at(n)=v; return 0; }
} current;
struct Queue {
    bool broadcast=false;
    int calls=0;
    void set_broadcast_mode(bool on){broadcast=on;}
    void enqueu_kernel(Kernel_t& k,std::array<uint16_t,3> grid,std::vector<uint8_t> cores){
        assert(&k==&current && broadcast && cores==qwen4::ranks(8));
        assert((grid==std::array<uint16_t,3>{1,1,1}));
        ++calls;
        broadcast=false;
    }
} queue;
struct RpuKernelGraph {
    static RpuKernelGraph& active(){static RpuKernelGraph g; return g;}
    Kernel_t* get_kernel_reset(const char* n) {
        assert(std::string(n)=="qwen4_qsa_top512_m1");
        current.reset_regs();
        return &current;
    }
};
#define GET_KERNEL(...) nullptr
#define GET_QUEUE(...) (&::queue)
"""
        + defines
        + "\nnamespace {\n"
        + helper
        + align
        + launch
        + r"""
}
int main() {
    constexpr uint32_t a=0x40001000, b=0x40006000, c=0x40008000, d=0x40009040;
    for(int stripe:{512,1024,2048}) for(bool merge:{false,true}) {
        int width=merge ? 4096 : stripe;
        // Addresses are in 32-byte units. Only a single 4096-entry slice may run.
        std::array<uint16_t,67> expected{};
        const uint32_t args[] = {a>>5, b>>5, c>>5, d>>5, uint32_t(width), uint32_t(width)};
        for (int j=0; j<6; ++j) {
            expected[2*j] = args[j] & 0xffff;
            expected[2*j+1] = args[j] >> 16;
        }
        expected[12] = expected[13] = width / 16;
        const uint16_t layout[] = {256,16,4,16,4,8,1,32};
        for (int j=0; j<8; ++j) expected[14+j] = layout[j];
        const uint16_t sort[] = {0xa92,0x892,0x3c12,0x3a12,0xfc00,512,32};
        for (int j=0; j<7; ++j) expected[25+j] = sort[j];
        expected[64] = expected[65] = expected[66] = 1;
        rpu_launch_qwen4_qsa_raw_top512_spm_kernel(a,b,c,d,stripe,merge);
        assert(current.regs==expected);
    }
    rpu_launch_qwen4_qsa_top512_m1_spm_kernel(a,b,c,d);
    assert(current.regs[8]==2048 && queue.calls==7);
    auto reject=[](auto f){try { f(); assert(false); } catch(int) {}};
    for(int invalid:{0,511,513,1023,1025,2047,2049,4095,4096,4097,8192}) for(bool merge:{false,true})
        reject([&]{ rpu_launch_qwen4_qsa_raw_top512_spm_kernel(a,b,c,d,invalid,merge); });
    reject([&]{ rpu_launch_qwen4_qsa_raw_top512_spm_kernel(a,b,c,d+2,512,false); });
    for(int width:{512,1024,4096})
        reject([&]{ launch_moe_topk_by_kvsort_fp16_pass(a,b,c,d,1,width,512,true,8,KvSortRoute::QsaTagged); });
    for(int n:{1,2}) for(int k:{256,512}) for(bool desc:{true,false}) for(int cores:{4,8}) {
        if (n==1 && k==512 && desc && cores==8) continue;
        reject([&]{ launch_moe_topk_by_kvsort_fp16_pass(a,b,c,d,n,512,k,desc,cores,KvSortRoute::QsaRaw); });
    }
    assert(queue.calls==7);
}
"""
    )
    exe = tmp_path / "reg"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", str(source), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_compact_direct_kv_append(tmp_path):
    """Each mutable destination follows its own row cursor on replay."""
    src = Path(__file__).resolve().parents[1] / "src"
    pages = (src / "ops/qwen4_sparse_kv_pages.inc").read_text()
    start = pages.index("    static void append_compact27(")
    emit = pages[start : pages.index("    template<class Alloc>", start)]
    source = tmp_path / "append.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <vector>
#define TORCH_CHECK(x, ...) do { if (!(x)) throw 1; } while (0)
namespace c10 { using Half = uint16_t; }
constexpr int tp = 8, kv_heads = 2, head_width = 256;
struct SpmAllocator {
    static constexpr uint32_t SPM_USABLE = (8u << 20) - 1024;
    static uint32_t addr(uint32_t rank, uint32_t offset) {
        assert(rank < 8 && offset < SPM_USABLE);
        return 0x40000000u + (rank << 24) + offset;
    }
} SPM_ALLOC;
namespace graph_dma {
    bool enabled = true;
    bool active() { return enabled; }
    struct Move { uint32_t src; const uint64_t* dst; uint32_t offset; };
    std::vector<Move> moves;
    void emit_mutable_dst(uint32_t src, const uint64_t* dst, uint32_t offset, int bytes, int ch) {
        assert(bytes == 512 && ch == 0);
        moves.push_back({src, dst, offset});
    }
}
"""
        + emit
        + r"""
int main() {
    using namespace graph_dma;
    uint64_t cursor[2]{};
    uint32_t k = SPM_ALLOC.addr(0, 0x1ffe0), v = SPM_ALLOC.addr(0, SpmAllocator::SPM_USABLE - 512);
    append_compact27(cursor, k, v);
    assert(moves.size() == 4);
    for (uint32_t pos : {8192, 65535, 131072, 262143}) {
        cursor[0] = 0x1234000000ull + 1024ull * pos;
        cursor[1] = 0x2345000000ull + 1024ull * pos;
        for (int i = 0; i < 4; ++i) {
            const auto& m = moves[i];
            assert(m.src == (i < 2 ? k : v) + ((i & 1) << 26));
            assert(m.dst == cursor + i / 2 && *m.dst + m.offset == cursor[i/2] + 512*(i&1));
        }
    }
    for (int bad = 0; bad < 5; ++bad) {
        enabled = bad != 0;
        try {
            append_compact27(bad == 1 ? nullptr : cursor,
                             bad == 2 ? k+2 : bad == 3 ? 32 : bad == 4 ? v+32 : k, v);
            assert(false);
        } catch (int) {}
        assert(moves.size() == 4);
    }
}
"""
    )
    exe = tmp_path / "append"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
