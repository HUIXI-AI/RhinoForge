#pragma once

#include <array>
#include <cstdint>
#include <optional>

namespace r1_post_freeze {

using KernelRegs = std::array<std::uint16_t, 18>;

struct OnlineShdAttentionLaunch {
    const char* kernel;
    std::array<std::uint16_t, 3> grid;
};

// Bidirectional token-major [S, H, D] online FlashAttention for eight-core TP
// (2 local Q/KV heads per core, D=64, S in {256, 768}, scale 1/sqrt(64)).
constexpr std::optional<OnlineShdAttentionLaunch> select_shd_online_attention(
        std::uint32_t q_heads_per_core, std::uint32_t kv_heads_per_core,
        std::uint32_t sequence, std::uint32_t head_dim) {
    if (q_heads_per_core != 2 || kv_heads_per_core != 2 || head_dim != 64 ||
        (sequence != 256 && sequence != 768))
        return std::nullopt;
    return OnlineShdAttentionLaunch{"sdpa_flash_online_shd_g1",
                                    {static_cast<std::uint16_t>(sequence / 64), 2, 1}};
}

struct GdnRecurrentLaunch {
    const char* kernel;
    std::array<std::uint16_t, 3> grid;
};

// Multi-head FP16 GDN recurrent delta-rule decode step for [H, Dk=128, Dv=128]
// per core. Each warp owns one head (64 conflict-free 512B VLM slots).
constexpr std::optional<GdnRecurrentLaunch> select_gdn_recurrent_state_kernel(
        std::uint32_t heads_per_core, std::uint32_t dk, std::uint32_t dv,
        std::uint32_t generation) {
    if (dk != 128 || dv != 128 || heads_per_core == 0 || heads_per_core > 64)
        return std::nullopt;
    if (generation != 1 && generation != 2)
        return std::nullopt;
    const char* symbol = generation == 2 ? "gdn_recurrent_pingpong_g2" : "gdn_recurrent_fused_g1";
    return GdnRecurrentLaunch{symbol, {1, static_cast<std::uint16_t>(heads_per_core), 1}};
}

struct GdnChunkStepLaunch {
    const char* kernel;
    std::array<std::uint16_t, 3> grid;
};

// Multi-head FP16 GDN chunk-parallel prefill step for one C=64 sub-chunk
// ([Hc, C=64, Dk=128, Dv=128] per core). Each warp owns one head.
constexpr std::optional<GdnChunkStepLaunch> select_gdn_chunk_step_kernel(
        std::uint32_t heads_per_core, std::uint32_t chunk_size,
        std::uint32_t dk, std::uint32_t dv, std::uint32_t generation) {
    if (chunk_size != 64 || dk != 128 || dv != 128 || heads_per_core == 0 || heads_per_core > 64)
        return std::nullopt;
    if (generation != 1 && generation != 2)
        return std::nullopt;
    const char* symbol = generation == 2 ? "gdn_chunk_pingpong_g2" : "gdn_chunk_fused_g1";
    return GdnChunkStepLaunch{symbol, {1, static_cast<std::uint16_t>(heads_per_core), 1}};
}

}  // namespace r1_post_freeze
