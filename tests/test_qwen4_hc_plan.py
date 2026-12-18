"""Run the HC descriptor codec and site consumption on CPU without a device SDK."""

from pathlib import Path
import hashlib
import re
import shutil
import subprocess

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
HC_DISPATCH = (
    ("linear", "down"), ("collective", "gather"), ("activation", "scale"),
    ("activation", "silu"), ("linear", "up"), ("graph_schedule", "scatter"),
)


def _hc_sites():
    def site_id(family, site):
        key = "\0".join(("rpu-fmb-route-site-v1", "fmb-qwen4-hc", "text", "decode", family, "hc." + site))
        digest = hashlib.sha256(key.encode()).digest()
        return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1) or 1

    return {
        f"HC_{site.upper()}_SITE": site_id(family, site)
        for family, site in (*HC_DISPATCH, ("graph_schedule", "layout"))
    }


def test_hc_site_ids_and_dispatch_families():
    path = SRC / "ops/qwen4_hc_fused.cpp"
    constants = re.findall(r"constexpr int64_t (HC_\w+_SITE) = (\d+)LL;", path.read_text())
    assert {name: int(value) for name, value in constants} == _hc_sites()
    assert re.findall(r"rpu_launch_(\w+?)\(", path.read_text()) == [
        "linear_spm_to_spm_kernel", "all_gather_spm_kernel",
        "eltwise_binary_scalar_spm_kernel", "eltwise_unary_spm_kernel",
        "linear_spm_to_spm_kernel", "spm_scatter_ddr_dma",
    ]


def _program():
    from test_fmb_standalone_layout_rebuild import _definition

    # Compile the native manifest, FMB wire/consumer, first-fit allocator and
    # actual layer body. Only the Graph and device launchers are replaced.
    hc = (SRC / "ops/qwen4_hc_fused.cpp").read_text()
    decls = (SRC / "core/rpu_kernel_decls.h").read_text()
    base = (SRC / "core/fused_model_base.cpp").read_text()
    allocator = (SRC / "core/rpu_spm_allocator.cpp").read_text()
    headers = r'''
#include "ops/qwen4_hc_fused.h"
#include "core/fmb_three_stage_chunk_plan.cpp"
#include "core/rpu_spm_allocator.h"
#include <cassert>
#include <iostream>
#define Align(x, y) (((x) + (y)-1) / (y) * (y))
'''
    support = "\n".join((
        _definition(decls, "enum class RpuAllGatherSchedule") + ";",
        _definition(decls, "constexpr RpuAllGatherSchedule rpu_resolve_all_gather_schedule("),
        _definition(allocator, "SpmAllocator::AliasedPlan SpmAllocator::plan_temporary_aliased("),
        "namespace v3 {",
        _definition(base, "int64_t detail::estimate_temporary_total("),
        "}",
        hc[hc.index("namespace qwen4 {"):hc.index("void HcMixFused::set_weights(")],
    ))
    probe = r'''
struct Probe : v3::FmbPhysicalManifestConsumer {
    int64_t seq_len;
    bool input_in_spm = false, output_to_spm = false;
    Probe& ctx() { return *this; }
    void consume_physical_route(FmbRouteFamily family, int64_t site, int64_t selector,
                                int64_t flags, at::IntArrayRef args, int64_t invocation = 0) {
        consume_route(family, site, selector, flags, args, invocation);
    }
    void emit_layer_input_dma(int, const v3::ChunkInfo&) {
        consume_route(FmbRouteFamily::MUTABLE_DMA, v3::FMB_SHARED_LAYER_INPUT_DMA_SITE,
            static_cast<int64_t>(v3::FmbSharedMutableDmaRouteSelector::DDR_BROADCAST_TO_SPM), 0);
    }
    struct Weight {
        int n, k;
        int size(int i) const { return i == 0 ? n : k; }
    } down_{256,8192}, up_{8192,256};
    enum class ValuOpType { MUL, SILU };
    enum class GeluMode { NONE };
    int addr(int, const char*) { return 0; }
    int output_tensor() { return 0; }
    template<class... A> void rpu_launch_linear_spm_to_spm_kernel(A&&...) {}
    template<class... A> void rpu_launch_all_gather_spm_kernel(A&&...) {}
    template<class... A> void rpu_launch_eltwise_binary_scalar_spm_kernel(A&&...) {}
    template<class... A> void rpu_launch_eltwise_unary_spm_kernel(A&&...) {}
    template<class... A> void rpu_launch_spm_scatter_ddr_dma(A&&...) {}
'''
    body = _definition(hc, "void HcMixFused::build_layer_subgraph(").replace("HcMixFused::", "")
    main = r'''
};
} // namespace qwen4
template<class Fn> void reject(Fn f) {
    try { f(); } catch (const c10::Error&) { return; }
    throw std::runtime_error("expected HC plan rejection");
}
int main(int argc, char**) {
    using namespace qwen4;
    reject([]{ HcMixPlan::physical_plan(3); });
    for (int n : {1, 2, 4}) {
        auto wire = HcMixPlan::physical_plan(n);
        if (argc == 1) {
            for (auto word : wire) std::cout << word << " ";
            std::cout << "\n";
            continue;
        }
        std::vector<int64_t> keys(8);
        for (auto& key : keys) assert(std::cin >> key);
        HcMixPlan plan(n, wire, keys);
        assert(plan.graph_key_words() == keys);
        auto candidate = v3::decode_fmb_prefill_stage_candidate(plan.descriptor());
        const auto& manifest = candidate.physical_manifest;
        assert(manifest.state == v3::FmbPhysicalManifestState::COMPLETE);
        assert(manifest.graph_lifecycle == v3::FmbGraphLifecycle::RETAINED_CACHE);
        assert(manifest.linear_accumulation == v3::FmbLinearAccumulationPolicy::ACC32);
        assert(manifest.routes.size() == 7 + n);
        Probe probe;
        probe.seq_len = n;
        for (int repeat = 0; repeat < 3; ++repeat) {
            probe.reset(manifest);
            reject([&]{ probe.require_all_consumed(); });
            probe.build_layer_subgraph(0, candidate.stage_plan.compute.chunks.at(0));
            probe.require_all_consumed();
        }
        const auto& layout = probe.find_route(v3::FmbRouteFamily::GRAPH_SCHEDULE, HC_LAYOUT_SITE);
        assert(layout.arguments == std::vector<int64_t>({n, 16, n * 16896, 16 * 16896}));
        for (size_t i = 0; i < manifest.routes.size(); ++i) {
            auto wrong = manifest;
            wrong.routes[i].selector += 1;
            probe.reset(wrong);
            reject([&]{ probe.build_layer_subgraph(0, candidate.stage_plan.compute.chunks.at(0)); });
        }
        reject([&]{ HcMixPlan(n == 1 ? 2 : 1, wire, keys); });
        auto drift = wire;
        drift.back()++;
        reject([&]{ HcMixPlan(n, drift, keys); });
        keys[0] = 1LL << 32;
        reject([&]{ HcMixPlan(n, wire, keys); });
        keys.pop_back();
        reject([&]{ HcMixPlan(n, wire, keys); });
        for (const auto& route : manifest.routes)
            std::cout << route.site_id << " ";
        std::cout << "\n";
    }
}
'''
    return headers + support + probe + body + main


def test_hc_fixed_plan_and_native_receipts(tmp_path):
    import torch
    from rpu_backend.runtime.execution_planner import GRAPH_RETAINED_CACHE, plan_fixed_component_execution

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    torch_dir = Path(torch.__file__).resolve().parent
    src, exe = tmp_path / "hc.cpp", tmp_path / "hc"
    src.write_text(_program())
    subprocess.run([
        compiler, "-std=c++17", "-O0", "-g0",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{SRC}", f"-I{SRC}/core", f"-I{torch_dir}/include", str(src),
        f"-L{torch_dir}/lib", f"-Wl,-rpath,{torch_dir}/lib", "-ltorch_cpu", "-lc10", "-o", str(exe),
    ], check=True)
    wires = subprocess.check_output([exe], text=True).splitlines()
    words = []
    for rows, line in zip((1, 2, 4), wires, strict=True):
        descriptor = tuple(map(int, line.split()))
        assert descriptor[:5] == (3, len(descriptor), 16, 16, 16)
        plan = plan_fixed_component_execution(
            rows, execution_len=rows, chunk_size=16, component_id="qwen4.hc", stage="decode",
            graph_mode=GRAPH_RETAINED_CACHE, physical_descriptor=descriptor,
        )
        assert plan.selected.stage_tuple.physical_descriptor == descriptor
        words.append(plan.graph_key_words())
    assert len(set(words)) == 3
    receipts = subprocess.check_output(
        [exe, "check"], text=True, input=" ".join(str(word) for key in words for word in key)
    ).splitlines()
    expected = {8256462186627229745, *_hc_sites().values()}  # shared layer input DMA + HC
    for rows, receipt in zip((1, 2, 4), receipts, strict=True):
        sites = tuple(map(int, receipt.split()))
        assert len(sites) == 7 + rows and set(sites) == expected
