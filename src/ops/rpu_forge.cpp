#include "rpu_ops.h"
#include "rpu_spm_allocator.h"
#include "spm_stride_planner_reference.hpp"

#include <array>
#include <initializer_list>
#include <vector>

namespace {
constexpr int64_t kMaxCores = 8;
using Registers = r1_post_freeze::KernelRegs;

struct Region {
    uint32_t address;
    uint64_t bytes;
};

uint32_t checked_spm_address(int64_t value, uint64_t bytes) {
    TORCH_CHECK(SPM_ALLOC.is_initialized() && bytes > 0 && bytes <= SpmAllocator::SPM_USABLE,
                "Forge operand needs initialized SPM and a nonempty extent");
    const int64_t base = SPM_ALLOC.addr(0, 0);
    TORCH_CHECK(value >= base && (value % 32 == 0) &&
                    uint64_t(value - base) <= SpmAllocator::SPM_USABLE - bytes,
                "Forge operand exceeds the aligned core-0 SPM arena");
    return static_cast<uint32_t>(value);
}

void require_disjoint(std::initializer_list<Region> live) {
    for (auto a = live.begin(); a != live.end(); ++a) {
        checked_spm_address(a->address, a->bytes);
        for (auto b = live.begin(); b != a; ++b) {
            TORCH_CHECK(uint64_t(a->address) + a->bytes <= b->address ||
                            uint64_t(b->address) + b->bytes <= a->address,
                        "Forge simultaneously live SPM operands overlap");
        }
    }
}

void pack_u32(Registers& regs, size_t index, uint32_t value) {
    regs[index] = static_cast<uint16_t>(value);
    regs[index + 1] = static_cast<uint16_t>(value >> 16);
}

void enqueue_forge_kernel(KernelId id, const char* route, const Registers& regs,
                          const std::array<uint16_t, 3>& grid, int64_t active_cores) {
    TORCH_CHECK(active_cores >= 1 && active_cores <= kMaxCores,
                "Invalid Forge active core count");
    rpu_require_forge_kernel_loaded(id, route);
    auto* kernel = GET_KERNEL(id);
    TORCH_CHECK(kernel != nullptr, "Forge kernel is unavailable: ",
                KERNEL_ID_NAMES[size_t(id)]);
    kernel->reset_regs();
    for (size_t i = 0; i < 18; ++i) {
        TORCH_CHECK(kernel->set_regs(i, regs[i]) == rhino_lkn::kKernelRegOk,
                    "Forge operand register ", i);
    }
    for (size_t i = 0; i < grid.size(); ++i) {
        TORCH_CHECK(kernel->set_regs(64 + i, grid[i]) == rhino_lkn::kKernelRegOk,
                    "Forge grid register ", i);
    }
    std::vector<uint8_t> core_ids(static_cast<size_t>(active_cores));
    for (int64_t c = 0; c < active_cores; ++c) {
        core_ids[static_cast<size_t>(c)] = static_cast<uint8_t>(c);
    }
    auto* queue = GET_QUEUE(active_cores);
    queue->set_broadcast_mode(active_cores > 1);
    queue->enqueu_kernel(*kernel, {grid[0], grid[1], grid[2]}, core_ids);
}
}  // namespace

void rpu_require_forge_kernel_loaded(KernelId id, const char* route) {
    TORCH_CHECK(KernelCache::instance().has_loaded(id),
                route, " explicitly requested ", KERNEL_ID_NAMES[size_t(id)],
                ", but the kernel payload is not loaded in the active operator library; no silent fallback");
}

void rpu_launch_forge_online_sdpa_shd_spm(
        int64_t q, int64_t k, int64_t v, int64_t o, int64_t sequence) {
    using namespace r1_post_freeze;
    TORCH_CHECK(sequence == 256 || sequence == 768,
                "Forge SHD self-attention requires S256 or S768");
    constexpr uint16_t kLocalHeads = 2;
    const auto plan = select_shd_online_attention(kLocalHeads, kLocalHeads, sequence, 64);
    TORCH_CHECK(plan.has_value(), "Unsupported Forge SHD attention geometry");
    const uint64_t span_bytes = uint64_t(kLocalHeads) * uint64_t(sequence) * 64 * 2;
    const uint32_t qa = checked_spm_address(q, span_bytes);
    const uint32_t ka = checked_spm_address(k, span_bytes);
    const uint32_t va = checked_spm_address(v, span_bytes);
    const uint32_t oa = checked_spm_address(o, span_bytes);
    require_disjoint({{qa, span_bytes}, {ka, span_bytes}, {va, span_bytes}, {oa, span_bytes}});
    Registers regs{};
    pack_u32(regs, 0, qa);
    pack_u32(regs, 2, ka);
    pack_u32(regs, 4, va);
    pack_u32(regs, 6, oa);
    regs[10] = static_cast<uint16_t>(sequence);
    regs[11] = kLocalHeads;
    regs[12] = kLocalHeads * 64 * 2;
    regs[13] = 0x3000;
    enqueue_forge_kernel(KernelId::SDPA_FLASH_ONLINE_SHD_G1,
                         "SigLIP Forge SHD attention", regs, plan->grid, kMaxCores);
}

void rpu_launch_forge_gdn_recurrent_spm(
        int64_t q, int64_t k, int64_t v, int64_t state,
        int64_t gexp, int64_t beta, int64_t out,
        int64_t heads, int64_t generation, int64_t num_cores) {
    using namespace r1_post_freeze;
    TORCH_CHECK(heads >= 1 && heads <= 64 && (generation == 1 || generation == 2) &&
                    num_cores >= 1 && num_cores <= kMaxCores,
                "Forge GDN recurrent requires 1..64 heads, g1 or g2, and 1..8 cores");
    const auto plan = select_gdn_recurrent_state_kernel(
        static_cast<uint32_t>(heads), 128, 128, static_cast<uint32_t>(generation));
    TORCH_CHECK(plan.has_value(), "Unsupported Forge GDN recurrent geometry");
    const uint64_t vec_bytes = uint64_t(heads) * 128 * 2;
    const uint64_t state_bytes = uint64_t(heads) * 128 * 128 * 2;
    const uint64_t scalar_bytes = uint64_t((heads + 15) / 16) * 32;
    const uint32_t qa = checked_spm_address(q, vec_bytes);
    const uint32_t ka = checked_spm_address(k, vec_bytes);
    const uint32_t va = checked_spm_address(v, vec_bytes);
    const uint32_t sa = checked_spm_address(state, state_bytes);
    const uint32_t ga = checked_spm_address(gexp, scalar_bytes);
    const uint32_t ba = checked_spm_address(beta, scalar_bytes);
    const uint32_t oa = checked_spm_address(out, vec_bytes);
    require_disjoint({{qa, vec_bytes}, {ka, vec_bytes}, {va, vec_bytes},
                      {sa, state_bytes}, {ga, scalar_bytes}, {ba, scalar_bytes}, {oa, vec_bytes}});
    Registers regs{};
    pack_u32(regs, 0, qa);
    pack_u32(regs, 2, ka);
    pack_u32(regs, 4, va);
    pack_u32(regs, 6, sa);
    pack_u32(regs, 8, ga);
    pack_u32(regs, 10, ba);
    pack_u32(regs, 12, oa);
    const KernelId id = generation == 2
        ? KernelId::GDN_RECURRENT_PINGPONG_G2
        : KernelId::GDN_RECURRENT_FUSED_G1;
    enqueue_forge_kernel(id, "Forge GDN recurrent", regs, plan->grid, num_cores);
}

void rpu_launch_forge_gdn_chunk_step_spm(
        int64_t qc, int64_t kc, int64_t vc, int64_t state,
        int64_t kcdc, int64_t decc, int64_t outc, int64_t gc, int64_t gexpc,
        int64_t heads, int64_t generation, int64_t num_cores) {
    using namespace r1_post_freeze;
    TORCH_CHECK(heads >= 1 && heads <= 64 && (generation == 1 || generation == 2) &&
                    num_cores >= 1 && num_cores <= kMaxCores,
                "Forge GDN chunk step requires 1..64 heads, g1 or g2, and 1..8 cores");
    const auto plan = select_gdn_chunk_step_kernel(
        static_cast<uint32_t>(heads), 64, 128, 128, static_cast<uint32_t>(generation));
    TORCH_CHECK(plan.has_value(), "Unsupported Forge GDN chunk step geometry");
    const uint64_t chunk_vec_bytes = uint64_t(heads) * 64 * 128 * 2;
    const uint64_t state_bytes = uint64_t(heads) * 128 * 128 * 2;
    const uint64_t dec_bytes = uint64_t(heads) * 64 * 64 * 2;
    const uint64_t gate_bytes = uint64_t(heads) * 64 * 2;
    const uint32_t qca = checked_spm_address(qc, chunk_vec_bytes);
    const uint32_t kca = checked_spm_address(kc, chunk_vec_bytes);
    const uint32_t vca = checked_spm_address(vc, chunk_vec_bytes);
    const uint32_t sa = checked_spm_address(state, state_bytes);
    const uint32_t kcdca = checked_spm_address(kcdc, chunk_vec_bytes);
    const uint32_t decca = checked_spm_address(decc, dec_bytes);
    const uint32_t outca = checked_spm_address(outc, chunk_vec_bytes);
    const uint32_t gca = checked_spm_address(gc, gate_bytes);
    const uint32_t gexpca = checked_spm_address(gexpc, gate_bytes);
    require_disjoint({{qca, chunk_vec_bytes}, {kca, chunk_vec_bytes}, {vca, chunk_vec_bytes},
                      {sa, state_bytes}, {kcdca, chunk_vec_bytes}, {decca, dec_bytes},
                      {outca, chunk_vec_bytes}, {gca, gate_bytes}, {gexpca, gate_bytes}});
    Registers regs{};
    pack_u32(regs, 0, qca);
    pack_u32(regs, 2, kca);
    pack_u32(regs, 4, vca);
    pack_u32(regs, 6, sa);
    pack_u32(regs, 8, kcdca);
    pack_u32(regs, 10, decca);
    pack_u32(regs, 12, outca);
    pack_u32(regs, 14, gca);
    pack_u32(regs, 16, gexpca);
    const KernelId id = generation == 2
        ? KernelId::GDN_CHUNK_PINGPONG_G2
        : KernelId::GDN_CHUNK_FUSED_G1;
    enqueue_forge_kernel(id, "Forge GDN chunk step", regs, plan->grid, num_cores);
}
