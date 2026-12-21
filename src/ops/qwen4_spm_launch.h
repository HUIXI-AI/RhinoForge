#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <vector>
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

// Two-token verification uses the same K256 tile width as greedy TP8.
void rpu_launch_qwen4_verify_pair_uint4_spm_kernel(
    uint32_t input_spm_addr, const at::Tensor& weight, uint32_t counts,
    const at::Tensor& scale, const at::Tensor& zero, uint32_t output_spm_addr,
    bool gate_up);

void rpu_launch_qwen4_qsa_top512_m1_spm_kernel(
    uint32_t scores, uint32_t ids, uint32_t top, uint32_t selected);

// TP8 greedy decode only. Both passes require the original per-rank
// stripe width, which bounds the raw IDs before the FP16 blend.
void rpu_launch_qwen4_qsa_raw_top512_spm_kernel(
    uint32_t scores, uint32_t ids, uint32_t top, uint32_t selected, int stripe, bool merge);

void rpu_launch_qwen4_sdpa_m1_tp2(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off,
    int64_t length, bool split);

namespace qwen4 {
// The exact TP8 profile uses the fused GDN and vector routes in both modes.
inline constexpr bool vector_enabled() { return true; }
inline constexpr bool fused_gdn() { return true; }
inline const std::vector<uint8_t>& ranks(int active) {
    static const std::vector<uint8_t> half{0, 1, 2, 3}, full{0, 1, 2, 3, 4, 5, 6, 7};
    return active == 4 ? half : full;
}

// Every pointer occupies a pair of registers; SPM operands are offsets from
// rank zero's base. The queue may select one half of the tensor-parallel team.
inline void launch_local(const char* program, uint16_t blocks, std::initializer_list<uint32_t> spm,
                         std::optional<uint32_t> tail = std::nullopt, int active = 8) {
    auto* handle = RpuKernelGraph::active().get_kernel_reset(program);
    TORCH_CHECK(handle, program, " missing from the RPU operator library");
    const uint32_t base = SPM_ALLOC.addr(0, 0);
    uint32_t index = 0;
    for (auto address : spm) {
        handle->set_regs(index, address - base);
        index += 2;
    }
    if (tail.has_value()) handle->set_regs(index, tail.value());
    auto* queue = GET_QUEUE(active);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*handle, {blocks, 1, 1}, ranks(active));
}
}
