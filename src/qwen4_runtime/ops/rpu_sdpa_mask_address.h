#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <c10/util/Exception.h>
#include "rpu_graph_program_contracts.h"
#include "rpu_kernel_cache.h"
#include "rpu_spm_allocator.h"

// Only consulted when the narrow V16 calculation would wrap. The program ID
// and the sealed REF digest are independent of the generated contract header.
struct SdpaMaskLaunch {
    KernelId id;
    int64_t heads, kv_heads, dim, cores, vtp, tile_n;
    uint32_t query, output, scratch, mask;
    bool generic;
};

inline bool sdpa_has_wide_mask(const SdpaMaskLaunch& launch, int type,
                               int64_t q, int64_t kv, int64_t tm, int64_t tk) {
    const bool dp = launch.id == KernelId::SDPA_FLASH_ATTN_SPM;
    const bool vc = launch.id == KernelId::SDPA_FLASH_ATTN_SPM_VCTXLEN;
    if (!launch.generic || !(vc || (dp && type == 4)) ||
        launch.heads != 2 || launch.kv_heads != 1 || launch.dim != 128 ||
        launch.cores != 1 || launch.vtp != 1 || launch.tile_n != 128 || tk != 16)
        return false;

    // Bound each offset by the single-tile schedules verified on device.
    // With up to 16 rows only the lane product and K start need carries.
    // Row 17 also uses the wider 16-row stride. Keep its maximum stride
    // within the measured range for each layout, including row padding.
    if (q > 17 || tm != (q <= 16 ? 16 : 32) || kv > 262144) return false;
    const int64_t pages = (kv + 15) / 16;
    const int64_t max_pages = q <= 5 ? 16384 : q <= 9 ? 8192 :
                              type == 4 ? 6144 : 4097;
    if (pages > max_pages) return false;

    constexpr std::string_view digest =
        "91310c4987b1e02d44cf55fd22dfea488bc373fdb87b8398a41f2560b641d096";
    const std::string_view symbol = dp ? "llm_fp16_32b_prefill_flash_attn_univ_dp"
                                       : "llm_fp16_32b_prefill_flash_attn_univ_vctxlen";
    const char* name = KERNEL_ID_NAMES[static_cast<size_t>(launch.id)];
    auto& cache = KernelCache::instance();
    constexpr auto required = rpu_graph_program_contracts::kInstructionArenaReadOnly |
                              rpu_graph_program_contracts::kPositionIndependentPrograms;
    if (symbol != name || !cache.is_initialized() || cache.has_uncertified_oplib() ||
        cache.active_oplib_sha256() != digest ||
        (cache.graph_snapshot_program_contracts(name) & required) != required)
        return false;

    // Q and O each contain Q*H*D halves. The single K/V head needs one
    // N128 x K256 scratch tile. Types 2/3 carry a separate mask per head.
    const uint64_t io_bytes = q * 2 * 128 * 2;
    const uint64_t mask_bytes = (type == 4 ? 1 : 2) * q * pages * 32;
    const uint64_t offsets[] = {launch.query, launch.output, launch.scratch, launch.mask};
    const uint64_t sizes[] = {io_bytes, io_bytes, 128 * 256 * 2, mask_bytes};
    for (int i = 0; i < 4; ++i) {
        const auto end = offsets[i] + sizes[i];
        TORCH_CHECK(!(offsets[i] & 31) && end <= SpmAllocator::SPM_USABLE,
                    "SDPA wide mask requires aligned in-range SPM buffers");
        for (int j = 0; j < i; ++j)
            TORCH_CHECK(end <= offsets[j] || offsets[j] + sizes[j] <= offsets[i],
                        "SDPA wide mask requires disjoint SPM buffers");
    }
    return true;
}

inline void sdpa_validate_mask_address(int type, int64_t q, int64_t kv,
                                       int64_t tile_m, int64_t tile_k_v16,
                                       const SdpaMaskLaunch& launch) {
    if (type < 2 || type > 4) return;
    TORCH_CHECK(q > 0 && kv >= q && kv <= int64_t{UINT16_MAX} * 16 &&
                    tile_m > 0 && tile_k_v16 > 0,
                "Invalid SDPA mask address geometry");
    const int64_t pages = (kv + 15) / 16;
    const int64_t rows = std::min(q, tile_m);
    // VLD advances the lanes within a tile. Only the tile start is added
    // to the thread offset. A second row group also needs a 16-row stride.
    const int64_t last_start = ((pages - 1) / tile_k_v16) * tile_k_v16;
    const int64_t tid = std::min<int64_t>(rows, 16) - 1;
    if (tid * pages + last_start <= UINT16_MAX &&
        (rows <= 16 || 16 * pages <= UINT16_MAX)) return;
    TORCH_CHECK(sdpa_has_wide_mask(launch, type, q, kv, tile_m, tile_k_v16),
                "SDPA explicit mask V16 address would wrap without a verified wide launch",
                " (rows=", rows, ", KV=", kv, ", tile_k_v16=", tile_k_v16, ")");
}
