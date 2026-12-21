#pragma once

#include "execution_topology.h"

#include <array>
#include <cstdint>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <initializer_list>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <stdexcept>

namespace v3 {

// Pi0.5 owns these exact profiles. Do not extend the generic Qwen decoder
// admission with dimensions that happen to be shared by other architectures.
#if defined(RHINOFORGE_QWEN4_RUNTIME)
//
// Precision of the installed projections. NVFP4 is Action-only: Q/O/Gate/Up/
// Down carry E2M1 codes and K/V stay W8. Down is row-partitioned, so each lane's
// K slice must hold whole vector tiles: 16 FP16, 32 INT8 or 64 E2M1 values.
enum class Pi05ReducedPrecision { FP16, W8A16, NVFP4 };

#endif // RHINOFORGE_QWEN4_RUNTIME
inline int64_t pi05_mlp_physical_size(
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        int64_t logical, int cores, Pi05ReducedPrecision precision) {
#else // RHINOFORGE_QWEN4_RUNTIME
        int64_t logical, int cores, bool w8a16) {
#endif // RHINOFORGE_QWEN4_RUNTIME
    if (cores != 4 && cores != 6 && cores != 8)
        throw std::invalid_argument("Pi0.5 execution cores must be 4, 6 or 8");
    if (logical != 16384 && logical != 4096)
        throw std::invalid_argument("Pi0.5 requires logical MLP width 16384 or 4096");
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    if (precision == Pi05ReducedPrecision::NVFP4 && logical != 4096)
        throw std::invalid_argument("Pi0.5 NVFP4 is admitted for the Action expert only");
#endif // RHINOFORGE_QWEN4_RUNTIME
    if (cores != 6) return logical;
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    const int64_t alignment = cores *
        (precision == Pi05ReducedPrecision::NVFP4 ? 64
         : precision == Pi05ReducedPrecision::W8A16 ? 32 : 16);
#else // RHINOFORGE_QWEN4_RUNTIME
    const int64_t alignment = cores * (w8a16 ? 32 : 16);
#endif // RHINOFORGE_QWEN4_RUNTIME
    return ((logical + alignment - 1) / alignment) * alignment;
}

inline int64_t validate_pi05_reduced_geometry(
        int cores, int64_t q_heads, int64_t kv_heads, int64_t head_dim,
        int64_t hidden, int64_t logical_mlp, int64_t layers,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        bool expert, Pi05ReducedPrecision precision) {
#else // RHINOFORGE_QWEN4_RUNTIME
        bool expert, bool w8a16) {
#endif // RHINOFORGE_QWEN4_RUNTIME
    if ((cores != 4 && cores != 6) || q_heads != 8 || kv_heads != 4 ||
        head_dim != 256 || layers != 18 ||
        hidden != (expert ? 1024 : 2048) ||
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        logical_mlp != (expert ? 4096 : 16384) ||
        (precision == Pi05ReducedPrecision::NVFP4 && !expert))
#else // RHINOFORGE_QWEN4_RUNTIME
        logical_mlp != (expert ? 4096 : 16384))
#endif // RHINOFORGE_QWEN4_RUNTIME
        throw std::invalid_argument("no admitted reduced-core Pi0.5 decoder profile");
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    return pi05_mlp_physical_size(logical_mlp, cores, precision);
#else // RHINOFORGE_QWEN4_RUNTIME
    return pi05_mlp_physical_size(logical_mlp, cores, w8a16);
#endif // RHINOFORGE_QWEN4_RUNTIME
}

inline DecoderExecutionTopology resolve_pi05_reduced_physical_topology(
        int cores, int64_t q_heads, int64_t kv_heads, int64_t head_dim,
        int64_t hidden, int64_t physical_mlp, bool expert) {
    const int64_t logical = expert ? 4096 : 16384;
#if defined(RHINOFORGE_QWEN4_RUNTIME)
    validate_pi05_reduced_geometry(cores, q_heads, kv_heads, head_dim, hidden,
                                   logical, 18, expert, Pi05ReducedPrecision::FP16);
    bool admitted = false;
    for (const auto precision : {Pi05ReducedPrecision::FP16, Pi05ReducedPrecision::W8A16,
                                 Pi05ReducedPrecision::NVFP4}) {
        if (precision != Pi05ReducedPrecision::NVFP4 || expert)
            admitted |= physical_mlp == pi05_mlp_physical_size(logical, cores, precision);
    }
    if (!admitted)
#else // RHINOFORGE_QWEN4_RUNTIME
    validate_pi05_reduced_geometry(
        cores, q_heads, kv_heads, head_dim, hidden, logical, 18, expert, false);
    if (physical_mlp != pi05_mlp_physical_size(logical, cores, false) &&
        physical_mlp != pi05_mlp_physical_size(logical, cores, true))
#endif // RHINOFORGE_QWEN4_RUNTIME
        throw std::invalid_argument("invalid Pi0.5 physical MLP width");
    return {cores, 4, cores};
}

inline void validate_pi05_reduced_projection_shapes(
        const std::array<std::array<int64_t, 2>, 7>& shapes,
        int64_t hidden, int64_t physical_mlp) {
    const std::array<std::array<int64_t, 2>, 7> expected{{
        {2048, hidden}, {1024, hidden}, {1024, hidden}, {hidden, 2048},
        {physical_mlp, hidden}, {physical_mlp, hidden}, {hidden, physical_mlp},
    }};
    if (shapes != expected)
        throw std::invalid_argument("Pi0.5 reduced projection payload shape mismatch");
}

}  // namespace v3
