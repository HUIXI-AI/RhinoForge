// Qwen4-35B-A3B routed branch. Input rows are sorted by expert on the host.
// Immediate-only TP8: gate and up share one grouped projection in SPM.
#include <torch/library.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include "rhino_launch_buffer.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

at::Tensor rpu_qwen4_routed(
    const at::Tensor& input, at::IntArrayRef counts,
    const at::Tensor& gate_up, const at::Tensor& gate_scale, const at::Tensor& gate_zero,
    const at::Tensor& down, const at::Tensor& down_scale, const at::Tensor& down_zero) {
    RECORD_FUNCTION("rpu::qwen4_routed", {});
    TORCH_CHECK(RpuKernelGraph::active().state() == RpuKernelGraph::State::PASSTHROUGH,
                "qwen4_routed: eager execution required");
    TORCH_CHECK(input.device().type() == at::kPrivateUse1 && input.is_contiguous() &&
                input.scalar_type() == at::kHalf && input.dim() == 2 &&
                input.size(1) == 2048 && input.size(0) > 0 && input.size(0) <= 512 &&
                input.size(0) % 8 == 0, "qwen4_routed: expected 1..64 tokens, 8 routes each");
    const int64_t rows = input.size(0);
    constexpr int cores = 8;
    constexpr int experts = 256;
    TORCH_CHECK(counts.size() == experts, "qwen4_routed: expected 256 expert counts");
    int64_t assigned = 0;
    auto host_sizes = at::empty({experts}, at::TensorOptions().dtype(at::kShort).device(at::kCPU));
    auto* sizes_out = host_sizes.data_ptr<int16_t>();
    for (int64_t count : counts) {
        TORCH_CHECK(count >= 0 && count <= rows / 8, "qwen4_routed: invalid count");
        *sizes_out++ = static_cast<int16_t>(count);
        assigned += count;
    }
    TORCH_CHECK(assigned == rows, "qwen4_routed: counts must cover the sorted input exactly");
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(t.device() == input.device() && t.is_contiguous() &&
                    t.scalar_type() == dtype && t.sizes().equals(shape),
                    "qwen4_routed: invalid TP8 weight or metadata shape");
        const int align = dtype == at::kByte ? 256 : 4096;
        TORCH_CHECK(rhino_lkn::RpuGetDevAddr(t.data_ptr()) % align == 0,
                    "qwen4_routed: misaligned weight or metadata");
    };
    check(gate_up, at::kByte, {experts, 1024*1024});
    check(down, at::kByte, {experts, 512*1024});
    for (auto* scale : {&gate_scale, &gate_zero})
        check(*scale, at::kHalf, {experts, 4, 2, cores, 4, 64});
    for (auto* scale : {&down_scale, &down_zero})
        check(*scale, at::kHalf, {experts, 1, 32, cores, 4, 64});

    auto sizes = host_sizes.to(input.device());
    auto output = at::empty({cores, rows, 2048}, input.options());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary release_after_scatter;
    using AR = SpmAllocator::AllocRequest;
    auto offsets = SPM_ALLOC.alloc_temporary_aliased({
        AR{rows * 2048 * 2, 1, 2}, AR{experts * 2, 1, 4},
        AR{rows * 128 * 2, 2, 3}, AR{rows * 64 * 2, 3, 4},
        AR{rows * 2048 * 2, 4, 5}});
    TORCH_CHECK(SPM_ALLOC.total_used() <= SpmAllocator::SPM_PLANNING_BUDGET,
                "qwen4_routed: expert scratch exceeds per-core SPM planning budget");
    const auto addr = [&](int i) { return SPM_ALLOC.addr(0, offsets[i]); };
    rpu_launch_ddr_broadcast_spm_dma_immediate(
        input.data_ptr<c10::Half>(), rows * 2048, addr(0), cores);
    rpu_launch_ddr_broadcast_spm_dma_immediate(
        reinterpret_cast<c10::Half*>(sizes.data_ptr<int16_t>()), experts, addr(1), cores);
    rpu_launch_grouped_parallel_linear_uint4_spm_kernel(
        addr(0), gate_up, addr(1), gate_scale, gate_zero, addr(2),
        128, 2048, experts, true, cores, 128, rows);
    rpu_launch_silu_mul_exact_strided_spm_kernel(addr(2), addr(3), rows, 64, cores);
    rpu_launch_grouped_parallel_linear_uint4_spm_kernel(
        addr(3), down, addr(1), down_scale, down_zero, addr(4),
        2048, 64, experts, false, cores, 64, rows);
    rpu_launch_spm_scatter_ddr_dma_immediate(
        addr(4), output.data_ptr<c10::Half>(), rows * 2048, rows * 2048 * 2, cores);
    return output;
}

namespace {
at::Tensor host_view(const at::Tensor& device) {
    auto view = rpu_to_cpu_zerocopy(device, true);
#ifdef __aarch64__
    __asm__ volatile("dsb sy" ::: "memory");
#endif
    return view;
}

// The CPU view owns a reference to the device storage and never escapes.
// Accumulate the same eight partials in FP32 without staging a CPU Half copy.
at::Tensor qwen4_prefill_read(const at::Tensor& input) {
    TORCH_CHECK(!RpuKernelGraph::has_active() && input.device().type() == at::kPrivateUse1 &&
                input.scalar_type() == at::kHalf && input.is_contiguous(),
                "Qwen4 prefill read requires a completed RPU FP16 result");
    const bool grouped = input.dim() == 3;
    TORCH_CHECK(grouped ? (input.size(0) == 8 && input.size(1) > 0 &&
                           input.size(1) <= 512 && input.size(1) % 8 == 0 && input.size(2) == 2048)
                        : (input.dim() == 2 && input.size(0) > 0 && input.size(0) <= 128 &&
                           input.size(1) > 0 && input.size(1) <= 16384),
                "invalid Qwen4 prefill result shape");
    auto view = host_view(input);
    if (grouped) return view.sum({0}, false, at::kFloat);
    return view.to(at::kFloat);
}

// Intermediate target-only blocks need no CPU residual. Still check every
// FP16 exponent on the completed device allocation before releasing it.
bool qwen4_prompt_finite(const at::Tensor& input) {
    TORCH_CHECK(!RpuKernelGraph::has_active() && input.device().type() == at::kPrivateUse1 &&
                input.scalar_type() == at::kHalf && input.is_contiguous() &&
                input.sizes() == at::IntArrayRef({128,4,2048}), "invalid Qwen4 prompt residual");
    auto view = host_view(input);
#ifdef __aarch64__
    const auto* bits = reinterpret_cast<const uint16_t*>(view.data_ptr<c10::Half>());
    const auto exponent = vdupq_n_u16(0x7c00);
    auto any = vdupq_n_u16(0);
    for (int64_t offset = 0; offset < view.numel(); offset += 16) {
        const auto first = vandq_u16(vld1q_u16(bits + offset), exponent);
        const auto second = vandq_u16(vld1q_u16(bits + offset + 8), exponent);
        any = vorrq_u16(any, vceqq_u16(vmaxq_u16(first, second), exponent));
    }
    return vmaxvq_u16(any) == 0;
#else
    return at::isfinite(view).all().item<bool>();
#endif
}
} // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.def("qwen4_routed(Tensor input, int[] counts, Tensor gate_up, Tensor gate_scale, "
          "Tensor gate_zero, Tensor down, Tensor down_scale, Tensor down_zero) -> Tensor",
          TORCH_FN(rpu_qwen4_routed));
    m.def("qwen4_prompt_finite(Tensor input) -> bool", TORCH_FN(qwen4_prompt_finite));
    m.def("qwen4_prefill_read(Tensor input) -> Tensor", TORCH_FN(qwen4_prefill_read));
}
