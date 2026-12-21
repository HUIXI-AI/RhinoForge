// Generic FP16 SPM MoE selection for backends that keep expert execution dense.
//
// Input scores stay token-major [T,E] for top-k and expert-major [E,T] for the
// downstream dense combine.  Selection is strict and deterministic:
//
//   choice[t,e] = unbiased_score[t,e] + correction_bias[e]
//   selected     = exactly top_k(choice), ties by lower expert index
//   weight[e,t]  = unbiased_score[t,e] if selected else 0
//   weight      /= sum_e(weight)
//
// correction_bias therefore changes membership only; it never leaks into the
// routed weights.  No FP32 value is materialised in SPM.  The three dynamic
// kernels used here already ship in rhinoOpLib_current.ref:
// topk_by_select_fp16, unary_cast_uint16_int32, and
// scatter_elements_v2_spm_smallC.

#include "rpu_kernel_decls.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <c10/util/Half.h>

#include <array>
#include <cmath>
#include <cstdint>

using namespace ::rhino_lkn;

namespace {

Kernel_t* graph_kernel_by_name(const char* name) {
    // get_kernel() performs the dynamic .ref lookup.  The graph's named-kernel
    // path only clones an already-cached program, so prime the cache first.
    TORCH_CHECK(KernelCache::instance().get_kernel(name) != nullptr,
                "backend_moe_select: kernel '", name,
                "' is absent from the active rhino oplib");
    Kernel_t* kernel = RpuKernelGraph::active().get_kernel_reset(name);
    TORCH_CHECK(kernel != nullptr,
                "backend_moe_select: failed to prepare kernel '", name, "'");
    return kernel;
}

void launch_topk_by_select_fp16(
    uint32_t in_key_addr, uint32_t in_value_u16_addr,
    uint32_t out_key_addr, uint32_t out_value_u16_addr,
    int64_t n, int64_t c, int64_t k) {
    TORCH_CHECK(n > 0 && n <= UINT16_MAX,
                "backend_moe_select: topk n must be in [1,65535], got ", n);
    TORCH_CHECK(c > 0 && c < UINT16_MAX && k > 0 && k <= c,
                "backend_moe_select: require 0 < k <= c < 65535, got k=",
                k, " c=", c);

    Kernel_t* kernel = graph_kernel_by_name("topk_by_select_fp16");
    kernel->set_regs(0,  static_cast<uint16_t>(in_key_addr & 0xFFFF));
    kernel->set_regs(1,  static_cast<uint16_t>(in_key_addr >> 16));
    kernel->set_regs(2,  static_cast<uint16_t>(in_value_u16_addr & 0xFFFF));
    kernel->set_regs(3,  static_cast<uint16_t>(in_value_u16_addr >> 16));
    kernel->set_regs(4,  static_cast<uint16_t>(out_key_addr & 0xFFFF));
    kernel->set_regs(5,  static_cast<uint16_t>(out_key_addr >> 16));
    kernel->set_regs(6,  static_cast<uint16_t>(out_value_u16_addr & 0xFFFF));
    kernel->set_regs(7,  static_cast<uint16_t>(out_value_u16_addr >> 16));
    kernel->set_regs(8,  static_cast<uint16_t>(k));
    // cv16_num includes the tail vector even when c is v16-aligned.
    kernel->set_regs(10, static_cast<uint16_t>(c / 16 + 1));
    kernel->set_regs(11, static_cast<uint16_t>(c % 16));
    kernel->set_regs(12, static_cast<uint16_t>(c));
    kernel->set_regs(13, static_cast<uint16_t>(n));
    const uint16_t grid_x = static_cast<uint16_t>((n + 15) / 16);
    kernel->set_regs(64, grid_x);
    kernel->set_regs(65, static_cast<uint16_t>(1));
    kernel->set_regs(66, static_cast<uint16_t>(1));

    auto* queue = GET_QUEUE(1);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {grid_x, 1, 1}, {0});
}

void launch_cast_uint16_int32(
    uint32_t in_addr, uint32_t out_addr, int64_t num_elements) {
    TORCH_CHECK(num_elements > 0,
                "backend_moe_select: cast element count must be positive");
    constexpr int64_t kElementsPerBlock = 63 * 256;
    const int64_t blocks =
        (num_elements + kElementsPerBlock - 1) / kElementsPerBlock;
    TORCH_CHECK(blocks <= UINT16_MAX,
                "backend_moe_select: cast grid exceeds uint16");
    const int64_t last =
        num_elements - (blocks - 1) * kElementsPerBlock;

    Kernel_t* kernel = graph_kernel_by_name("unary_cast_uint16_int32");
    kernel->set_regs(0, static_cast<uint16_t>(kElementsPerBlock));
    kernel->set_regs(1, static_cast<uint16_t>(last));
    kernel->set_regs(4, static_cast<uint16_t>(in_addr & 0xFFFF));
    kernel->set_regs(5, static_cast<uint16_t>(in_addr >> 16));
    kernel->set_regs(6, static_cast<uint16_t>(out_addr & 0xFFFF));
    kernel->set_regs(7, static_cast<uint16_t>(out_addr >> 16));
    kernel->set_regs(64, static_cast<uint16_t>(blocks));
    kernel->set_regs(65, static_cast<uint16_t>(1));
    kernel->set_regs(66, static_cast<uint16_t>(1));

    auto* queue = GET_QUEUE(1);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(
        *kernel, {static_cast<uint16_t>(blocks), 1, 1}, {0});
}

void launch_scatter_axis0_mask(
    uint32_t data_addr, uint32_t indices_i32_addr,
    uint32_t updates_addr, int64_t n, int64_t m, int64_t c) {
    TORCH_CHECK(n >= m && n > 0 && m > 0,
                "backend_moe_select: scatter requires n >= m > 0, got n=",
                n, " m=", m);
    TORCH_CHECK(c > 0 && c <= 128,
                "backend_moe_select: small-C scatter supports c in [1,128], got ",
                c);
    TORCH_CHECK(n <= UINT32_MAX && m <= UINT32_MAX && c <= UINT16_MAX,
                "backend_moe_select: scatter shape exceeds register range");

    Kernel_t* kernel =
        graph_kernel_by_name("scatter_elements_v2_spm_smallC");
    kernel->set_regs(0, static_cast<uint16_t>(data_addr & 0xFFFF));
    kernel->set_regs(1, static_cast<uint16_t>(data_addr >> 16));
    kernel->set_regs(2, static_cast<uint16_t>(indices_i32_addr & 0xFFFF));
    kernel->set_regs(3, static_cast<uint16_t>(indices_i32_addr >> 16));
    kernel->set_regs(4, static_cast<uint16_t>(updates_addr & 0xFFFF));
    kernel->set_regs(5, static_cast<uint16_t>(updates_addr >> 16));
    kernel->set_regs(6, static_cast<uint16_t>(n & 0xFFFF));
    kernel->set_regs(7, static_cast<uint16_t>((n >> 16) & 0xFFFF));
    kernel->set_regs(8, static_cast<uint16_t>(m & 0xFFFF));
    kernel->set_regs(9, static_cast<uint16_t>((m >> 16) & 0xFFFF));
    kernel->set_regs(10, static_cast<uint16_t>(c));
    kernel->set_regs(11, static_cast<uint16_t>(0));  // reduction=none
    kernel->set_regs(12, static_cast<uint16_t>(1));  // one core
    const uint16_t grid_x = static_cast<uint16_t>((m + 127) / 128);
    const uint16_t grid_y = static_cast<uint16_t>((c + 255) / 256);
    kernel->set_regs(64, grid_x);
    kernel->set_regs(65, grid_y);
    kernel->set_regs(66, static_cast<uint16_t>(1));

    auto* queue = GET_QUEUE(1);
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {grid_x, grid_y, 1}, {0});
}

}  // namespace

void rpu_launch_moe_exact_topk_dense_route_fp16_spm_kernel(
    uint32_t scores_spm_addr, uint32_t expert_ids_u16_spm_addr,
    uint32_t weights_spm_addr, uint32_t mask_u16_spm_addr,
    int64_t n, int64_t c, int64_t k, c10::Half routed_scale,
    int num_cores) {
    TORCH_CHECK(n >= 1 && n <= 128 && c == 32 && k == 4,
                "moe_exact_topk_dense_route: require E32/K4 and 1..128 token rows");
    TORCH_CHECK(num_cores >= 1 && num_cores <= 8,
                "moe_exact_topk_dense_route: num_cores must be in [1,8]");
    TORCH_CHECK(std::isfinite(static_cast<float>(routed_scale)) &&
                    static_cast<float>(routed_scale) > 0.0f,
                "moe_exact_topk_dense_route: routed_scale must be positive finite FP16");
    TORCH_CHECK(SPM_ALLOC.is_initialized(),
                "moe_exact_topk_dense_route: SPM allocator is not initialized");
    const uint32_t base = SPM_ALLOC.addr(0, 0);
    const uint64_t bytes = static_cast<uint64_t>(n) * c * sizeof(c10::Half);
    const std::array<uint32_t, 4> addresses{{
        scores_spm_addr, expert_ids_u16_spm_addr,
        weights_spm_addr, mask_u16_spm_addr}};
    for (size_t i = 0; i < addresses.size(); ++i) {
        TORCH_CHECK(addresses[i] >= base && addresses[i] % 32 == 0 &&
                        uint64_t(addresses[i]) - base <=
                            uint64_t(SpmAllocator::SPM_USABLE) - bytes,
                    "moe_exact_topk_dense_route: invalid absolute core-0 SPM interval");
        for (size_t j = 0; j < i; ++j)
            TORCH_CHECK(uint64_t(addresses[i]) + bytes <= addresses[j] ||
                            uint64_t(addresses[j]) + bytes <= addresses[i],
                        "moe_exact_topk_dense_route: all four operands must be disjoint");
    }
    Kernel_t* kernel = GET_KERNEL(KernelId::LINGBOT2_TOPK_DENSE_ROUTE_SAFE);
    TORCH_CHECK(kernel != nullptr,
                "moe_exact_topk_dense_route: optional lingbot2_topk_dense_route_safe is absent");
    kernel->reset_regs();
    for (size_t i = 0; i < addresses.size(); ++i) {
        kernel->set_regs(2 * i, static_cast<uint16_t>(addresses[i]));
        kernel->set_regs(2 * i + 1, static_cast<uint16_t>(addresses[i] >> 16));
    }
    kernel->set_regs(8, static_cast<uint16_t>(c));
    kernel->set_regs(10, static_cast<uint16_t>(2));
    kernel->set_regs(11, static_cast<uint16_t>(1));
    kernel->set_regs(12, static_cast<uint16_t>(1));
    kernel->set_regs(13, static_cast<uint16_t>(k));
    kernel->set_regs(14, static_cast<uint16_t>(1));  // descending
    kernel->set_regs(15, static_cast<uint16_t>(0xfc00));  // negative infinity
    kernel->set_regs(16, static_cast<uint16_t>(2));
    kernel->set_regs(17, static_cast<uint16_t>(1));  // Normalize selected probabilities
    kernel->set_regs(18, static_cast<uint16_t>(static_cast<float>(routed_scale) != 1.0f));
    kernel->set_regs(19, routed_scale.x);
    kernel->set_regs(64, static_cast<uint16_t>(n));
    kernel->set_regs(65, static_cast<uint16_t>(1));
    kernel->set_regs(66, static_cast<uint16_t>(1));
    auto* queue = GET_QUEUE(num_cores);
    queue->set_broadcast_mode(true);
    std::vector<uint8_t> cores;
    for (int core = 0; core < num_cores; ++core) cores.push_back(static_cast<uint8_t>(core));
    queue->enqueu_kernel(*kernel, {static_cast<uint16_t>(n), 1, 1}, cores);
}

void rpu_launch_lingbot2_topk_e32_k4_lane2_safe_spm_kernel(
    uint32_t scores_spm_addr, uint32_t expert_ids_u16_spm_addr,
    uint32_t weights_spm_addr, uint32_t mask_u16_spm_addr,
    int64_t n, int64_t c, int64_t k, c10::Half routed_scale,
    int num_cores) {
    // The owning model cold-admits zero correction bias, canonical expert IDs,
    // and sigmoid scores. The integer reduction keys require finite [0,1]
    // FP16 scores (either signed zero is valid); raw SPM data is not read here.
    TORCH_CHECK((n == 51 || n == 64) && c == 32 && k == 4,
                "lingbot2_fixed_topk: require E32/K4 and 51 or 64 token rows");
    TORCH_CHECK(num_cores >= 1 && num_cores <= 8,
                "lingbot2_fixed_topk: num_cores must be in [1,8]");
    TORCH_CHECK(std::isfinite(static_cast<float>(routed_scale)) &&
                    static_cast<float>(routed_scale) > 0.0f,
                "lingbot2_fixed_topk: routed_scale must be positive finite FP16");
    TORCH_CHECK(SPM_ALLOC.is_initialized(),
                "lingbot2_fixed_topk: SPM allocator is not initialized");
    const uint32_t base = SPM_ALLOC.addr(0, 0);
    const uint64_t bytes = static_cast<uint64_t>(n) * c * sizeof(c10::Half);
    const std::array<uint32_t, 4> addresses{{
        scores_spm_addr, expert_ids_u16_spm_addr,
        weights_spm_addr, mask_u16_spm_addr}};
    for (size_t i = 0; i < addresses.size(); ++i) {
        TORCH_CHECK(bytes <= uint64_t(SpmAllocator::SPM_USABLE) &&
                        addresses[i] >= base && addresses[i] % 32 == 0 &&
                        uint64_t(addresses[i]) - base <=
                            uint64_t(SpmAllocator::SPM_USABLE) - bytes,
                    "lingbot2_fixed_topk: invalid absolute core-0 SPM interval");
        for (size_t j = 0; j < i; ++j)
            TORCH_CHECK(uint64_t(addresses[i]) + bytes <= addresses[j] ||
                            uint64_t(addresses[j]) + bytes <= addresses[i],
                        "lingbot2_fixed_topk: all four operands must be disjoint");
    }
    Kernel_t* kernel = GET_KERNEL(KernelId::LINGBOT2_TOPK_E32_K4_LANE2_SAFE);
    TORCH_CHECK(kernel != nullptr,
                "lingbot2_fixed_topk: optional lingbot2_topk_e32_k4_lane2_safe is absent");
    kernel->reset_regs();
    for (size_t i = 0; i < addresses.size(); ++i) {
        kernel->set_regs(2 * i, static_cast<uint16_t>(addresses[i]));
        kernel->set_regs(2 * i + 1, static_cast<uint16_t>(addresses[i] >> 16));
    }
    // Preserve the SAFE parameter ABI and its selected-sum/epsilon/scale tail.
    kernel->set_regs(8, static_cast<uint16_t>(c));
    kernel->set_regs(10, static_cast<uint16_t>(2));
    kernel->set_regs(11, static_cast<uint16_t>(1));
    kernel->set_regs(12, static_cast<uint16_t>(1));
    kernel->set_regs(13, static_cast<uint16_t>(k));
    kernel->set_regs(14, static_cast<uint16_t>(1));  // descending
    kernel->set_regs(15, static_cast<uint16_t>(0xfc00));  // negative infinity
    kernel->set_regs(16, static_cast<uint16_t>(2));
    kernel->set_regs(17, static_cast<uint16_t>(1));  // Normalize selected probabilities
    kernel->set_regs(18, static_cast<uint16_t>(static_cast<float>(routed_scale) != 1.0f));
    kernel->set_regs(19, routed_scale.x);
    kernel->set_regs(64, static_cast<uint16_t>(n));
    kernel->set_regs(65, static_cast<uint16_t>(1));
    kernel->set_regs(66, static_cast<uint16_t>(1));
    auto* queue = GET_QUEUE(num_cores);
    queue->set_broadcast_mode(true);
    std::vector<uint8_t> cores;
    for (int core = 0; core < num_cores; ++core) cores.push_back(static_cast<uint8_t>(core));
    queue->enqueu_kernel(*kernel, {static_cast<uint16_t>(n), 1, 1}, cores);
}

void rpu_launch_lingbot2_topk_compact_inverse_spm_kernel(
    uint32_t scores_spm_addr, uint32_t expert_ids_u16_spm_addr,
    uint32_t route_spm_addr, uint32_t mask_u16_spm_addr,
    uint32_t weights_transposed_spm_addr, uint32_t membership_transposed_spm_addr,
    c10::Half routed_scale) {
    // Exact T51/Tp64/E32/K4, core 0. The owner cold-admits sigmoid scores,
    // canonical expert IDs and zero correction bias, and retains the external
    // full route fill and relay. Padding rows obey the lane2 score contract.
    TORCH_CHECK(std::isfinite(static_cast<float>(routed_scale)) &&
                    static_cast<float>(routed_scale) > 0.0f,
                "lingbot2_topk_compact: routed_scale must be positive finite FP16");
    TORCH_CHECK(SPM_ALLOC.is_initialized(),
                "lingbot2_topk_compact: SPM allocator is not initialized");
    const uint64_t base = SPM_ALLOC.addr(0, 0);
    const std::array<uint32_t, 6> addresses{{
        scores_spm_addr, expert_ids_u16_spm_addr, route_spm_addr,
        mask_u16_spm_addr, weights_transposed_spm_addr, membership_transposed_spm_addr}};
    // Validate the complete route owner, including all padded compact fields.
    constexpr std::array<uint64_t, 6> bytes{{4096, 4096, 9472, 4096, 4096, 4096}};
    for (size_t i = 0; i < addresses.size(); ++i) {
        const uint64_t address = addresses[i];
        TORCH_CHECK(bytes[i] <= uint64_t(SpmAllocator::SPM_USABLE) &&
                        address >= base && address % 32 == 0 &&
                        address - base <= uint64_t(SpmAllocator::SPM_USABLE) - bytes[i] &&
                        address + bytes[i] <= (uint64_t{1} << 32),
                    "lingbot2_topk_compact: invalid absolute core-0 SPM interval");
        for (size_t j = 0; j < i; ++j)
            TORCH_CHECK(address + bytes[i] <= addresses[j] ||
                            uint64_t(addresses[j]) + bytes[j] <= address,
                        "lingbot2_topk_compact: all six operands must be disjoint");
    }
    constexpr auto id = KernelId::LINGBOT2_TOPK_COMPACT_INVERSE_E32_T51_TP64;
    TORCH_CHECK(KernelCache::instance().has_loaded(id),
                "lingbot2_topk_compact: optional fused payload is absent");
    auto* queue = GET_QUEUE(1);
    TORCH_CHECK(queue != nullptr, "lingbot2_topk_compact: missing core-0 queue");
    Kernel_t* kernel = GET_KERNEL(id);
    TORCH_CHECK(kernel != nullptr, "lingbot2_topk_compact: missing fused kernel");
    kernel->reset_regs();
    kernel->set_regs(0, scores_spm_addr);
    kernel->set_regs(2, expert_ids_u16_spm_addr);
    kernel->set_regs(4, route_spm_addr);
    kernel->set_regs(6, mask_u16_spm_addr);
    // Preserve lane2's original selected-sum/epsilon/scale parameter ABI.
    kernel->set_regs(8, static_cast<uint16_t>(32));
    kernel->set_regs(9, static_cast<uint16_t>(0));
    kernel->set_regs(10, static_cast<uint16_t>(2));
    kernel->set_regs(11, static_cast<uint16_t>(1));
    kernel->set_regs(12, static_cast<uint16_t>(1));
    kernel->set_regs(13, static_cast<uint16_t>(4));
    kernel->set_regs(14, static_cast<uint16_t>(1));
    kernel->set_regs(15, static_cast<uint16_t>(0xfc00));
    kernel->set_regs(16, static_cast<uint16_t>(2));
    kernel->set_regs(17, static_cast<uint16_t>(1));
    kernel->set_regs(18, static_cast<uint16_t>(static_cast<float>(routed_scale) != 1.0f));
    kernel->set_regs(19, routed_scale.x);
    kernel->set_regs(20, weights_transposed_spm_addr);
    kernel->set_regs(22, membership_transposed_spm_addr);
    kernel->set_regs(24, uint32_t(route_spm_addr + 4096));
    kernel->set_regs(26, uint32_t(route_spm_addr + 4608));
    kernel->set_regs(28, uint32_t(route_spm_addr + 5120));
    kernel->set_regs(30, uint32_t(route_spm_addr + 5376));
    kernel->set_regs(64, static_cast<uint16_t>(8));
    kernel->set_regs(65, static_cast<uint16_t>(1));
    kernel->set_regs(66, static_cast<uint16_t>(1));
    // Both barriers count all eight resident warps. Full U32 counter writes
    // must be recorded on every launch, including retained Graph replay.
    kernel->set_regs(128, uint32_t{0});
    kernel->set_regs(130, uint32_t{0});
    queue->set_broadcast_mode(true);
    queue->enqueu_kernel(*kernel, {8, 1, 1}, {0});
}

void rpu_launch_backend_moe_select_fp16_spm(
    uint32_t scores_token_major_addr,
    uint32_t scores_expert_major_addr,
    uint32_t correction_bias_addr,
    uint32_t scatter_ids_u16_addr,
    uint32_t choice_token_major_addr,
    uint32_t topk_keys_addr,
    uint32_t topk_ids_u16_addr,
    uint32_t topk_ids_i32_addr,
    uint32_t dense_mask_addr,
    uint32_t reduce_scratch_addr,
    uint32_t dense_weights_addr,
    int64_t token_rows,
    int64_t num_experts,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    int64_t top_k,
    int num_cores) {
#else // RHINOFORGE_QWEN4_RUNTIME
    int64_t top_k) {
#endif // RHINOFORGE_QWEN4_RUNTIME
    TORCH_CHECK(SPM_ALLOC.is_initialized(),
                "backend_moe_select: SPM allocator is not initialized");
    TORCH_CHECK(token_rows > 0 && token_rows % 16 == 0 && token_rows <= 128,
                "backend_moe_select: token_rows must be v16-aligned and <=128, got ",
                token_rows);
    TORCH_CHECK(num_experts >= 16 && num_experts % 16 == 0 &&
                    (num_experts & (num_experts - 1)) == 0,
                "backend_moe_select: num_experts must be a v16-aligned power of two, got ",
                num_experts);
    TORCH_CHECK(top_k > 0 && top_k <= num_experts,
                "backend_moe_select: invalid top_k=", top_k);
    TORCH_CHECK(num_experts <= (UINT16_MAX - 1) / token_rows,
                "backend_moe_select: flattened scatter ids exceed uint16");

    const int64_t et = num_experts * token_rows;
    const int64_t tk = top_k * token_rows;

    // Bias is selection-only.  Keep the unbiased scores in both source layouts
    // untouched for the later gather-by-mask and normalisation.
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
        correction_bias_addr, scores_token_major_addr,
        choice_token_major_addr,
        /*n=*/token_rows, /*c=*/num_experts, c10::Half(1.0f),
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        ValuOpType::ADD, /*is_bopa=*/false, num_cores);
#else // RHINOFORGE_QWEN4_RUNTIME
        ValuOpType::ADD, /*is_bopa=*/false);
#endif // RHINOFORGE_QWEN4_RUNTIME

    launch_topk_by_select_fp16(
        choice_token_major_addr, scatter_ids_u16_addr,
        topk_keys_addr, topk_ids_u16_addr,
        token_rows, num_experts, top_k);

    // The carried uint16 value is already the flattened [E,T] destination
    // index (expert*T + token).  Widen [T,k] as one contiguous [T*k,1]
    // vector.  scatter_elements reduce=none only supports one index per M row;
    // C=1 is therefore the exact supported contract, unlike a varying [k,T]
    // index matrix.
    launch_cast_uint16_int32(
        topk_ids_u16_addr, topk_ids_i32_addr, tk);

    rpu_launch_fill_spm_kernel(
        dense_mask_addr, et, c10::Half(0.0f), /*num_cores=*/1);
    // Top-k keys are dead after selection; reuse that equally sized slot as
    // [T*k,1] FP16 ones. Preserve the uint16 ids for conformance readback.
    rpu_launch_fill_spm_kernel(
        topk_keys_addr, tk, c10::Half(1.0f), /*num_cores=*/1);
    launch_scatter_axis0_mask(
        dense_mask_addr, topk_ids_i32_addr, topk_keys_addr,
        /*n=*/et, /*m=*/tk, /*c=*/1);

    // Gather from UNBIASED scores, then normalise over exactly top_k experts.
    rpu_launch_eltwise_binary_spm_kernel(
        scores_expert_major_addr, dense_mask_addr, dense_weights_addr,
        et, ValuOpType::MUL, c10::Half(1.0f), /*num_cores=*/1);
    int64_t rows = num_experts / 2;
    rpu_launch_eltwise_binary_spm_kernel(
        dense_weights_addr,
        dense_weights_addr + rows * token_rows * sizeof(c10::Half),
        reduce_scratch_addr, rows * token_rows,
        ValuOpType::ADD, c10::Half(1.0f), /*num_cores=*/1);
    for (rows /= 2; rows >= 1; rows /= 2) {
        rpu_launch_eltwise_binary_spm_kernel(
            reduce_scratch_addr,
            reduce_scratch_addr + rows * token_rows * sizeof(c10::Half),
            reduce_scratch_addr, rows * token_rows,
            ValuOpType::ADD, c10::Half(1.0f), /*num_cores=*/1);
    }
    // The reference adds 1e-20 before normalising.  That value is not
    // representable in FP16, so use the smallest positive FP16 subnormal.  It
    // rounds away for ordinary sums, while keeping an all-underflow selected
    // set finite (zero weights instead of 0/0 NaNs).
    rpu_launch_eltwise_binary_scalar_spm_kernel(
        reduce_scratch_addr,
        c10::Half(0x0001, c10::Half::from_bits()),
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        reduce_scratch_addr, token_rows, ValuOpType::ADD, num_cores);
#else // RHINOFORGE_QWEN4_RUNTIME
        reduce_scratch_addr, token_rows, ValuOpType::ADD);
#endif // RHINOFORGE_QWEN4_RUNTIME
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
        reduce_scratch_addr, dense_weights_addr, dense_weights_addr,
        /*n=*/num_experts, /*c=*/token_rows, c10::Half(1.0f),
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        ValuOpType::DIV, /*is_bopa=*/true, num_cores);
#else // RHINOFORGE_QWEN4_RUNTIME
        ValuOpType::DIV, /*is_bopa=*/true);
#endif // RHINOFORGE_QWEN4_RUNTIME
}
