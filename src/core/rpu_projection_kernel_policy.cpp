// Shared Linear/KV launch policy, extracted unchanged from the R45 fused model.
#include "rpu_kernel_decls.h"
#include "rpu_kernel_cache.h"

// H50 is M50 with a P64 physical KV insert; H10 is M10 with P16. Both horizons
// use the same payloads: every Action GeGLU/pair-owner kernel reads M from a
// register, so the horizon is a launch argument rather than a kernel identity.
// Declared in rpu_kernel_decls.h because the Linear launchers check it too.
bool pi05_action_rows_admitted(int64_t rows) {
    return rows == 50 || rows == 10;
}

int64_t pi05_kv_insert_rows(int64_t rows) {
    return rows == 10 ? 16 : 64;
}

// The double-buffered payload keeps the M320 payload's register ABI and output
// bytes; an expansion REF without it keeps the M320 payload.
bool pi05_nvfp4_acc16_geglu_double_buffered(int64_t rows) {
    return rows <= 64 && KernelCache::instance().has_loaded(
        KernelId::PI05_NVFP4_GEGLU_DB);
}

// The same for the ACC16 M320N64 Linear tile of the Q/O/Down projections.
bool pi05_nvfp4_acc16_linear_double_buffered(int64_t rows) {
    return rows <= 64 && KernelCache::instance().has_loaded(
        KernelId::PI05_NVFP4_LINEAR_DB);
}

// Its tile-contiguous-scale sibling; the scale companions are installed only
// when both are loaded.
bool pi05_nvfp4_acc16_linear_tile_scale() {
    const auto& cache = KernelCache::instance();
    return cache.has_loaded(KernelId::PI05_NVFP4_LINEAR_DB) &&
        cache.has_loaded(KernelId::PI05_NVFP4_LINEAR_DB_TSCALE);
}

// The same for the GeGLU; set_weights installs its Gate/Up companions whenever
// this holds, so planning and dispatch take the tile-scale payload together.
bool pi05_nvfp4_acc16_geglu_tile_scale() {
    const auto& cache = KernelCache::instance();
    return cache.has_loaded(KernelId::PI05_NVFP4_GEGLU_DB) &&
        cache.has_loaded(KernelId::PI05_NVFP4_GEGLU_DB_TSCALE);
}

// Their SPM-scale siblings; set_weights packs the slab source whenever this holds.
bool pi05_nvfp4_acc16_spm_scale() {
    const auto& cache = KernelCache::instance();
    return pi05_nvfp4_acc16_linear_tile_scale() && pi05_nvfp4_acc16_geglu_tile_scale() &&
        cache.has_loaded(KernelId::PI05_NVFP4_LINEAR_DB_SSPM) &&
        cache.has_loaded(KernelId::PI05_NVFP4_GEGLU_DB_SSPM);
}

// The double-buffered W8A16 KV1 pair owner keeps the published payload's
// register ABI, grid and output bytes; FP16 and a REF without it keep theirs.
bool pi05_kv1_pair_owner_w8_double_buffered(int64_t rows) {
    return rows <= 64 && KernelCache::instance().has_loaded(
        KernelId::PI05_KV_OWNER_W8_DB);
}

// The SPM-scale Q Linear and the double-buffered W8 pair owner in one launch:
// the Q body on blocks [0, 4), K and V on 4 and 5, both reading the same input.
bool pi05_q_kv1_pair_owner_fused(int64_t rows) {
    return pi05_kv1_pair_owner_w8_double_buffered(rows) && pi05_nvfp4_acc16_spm_scale() &&
        KernelCache::instance().has_loaded(KernelId::PI05_Q_KV1_PAIR_DB_SSPM);
}

// The row-pair AdaRMS norm and the SPM-scale GeGLU in one launch at the rows
// where the norm runs as the row pair (9..16): the GeGLU's first weight tile
// loads while the norm writes its input rows.
bool pi05_adarms_geglu_fused(int64_t rows) {
    return rows > 8 && rows <= 16 && pi05_nvfp4_acc16_spm_scale() &&
        KernelCache::instance().has_loaded(
            KernelId::PI05_DENOISE_ADARMS_GATE_UP_GEGLU_NVFP4_ACC16_M16N64K128_DB_SSPM);
}

// Eight Gate blocks and eight Up blocks instead of eight blocks running both:
// on the board two waves of eight K tiles stream faster than one wave of 16.
bool pi05_nvfp4_geglu_split(bool norm) {
    return KernelCache::instance().has_loaded(norm
        ? KernelId::PI05_DENOISE_ADARMS_GATE_UP_GEGLU_NVFP4_ACC16_M16N64K128_DB_SSPM_SPLIT
        : KernelId::PI05_DENOISE_GATE_UP_GEGLU_NVFP4_ACC16_M64N64K128_DB_SSPM_SPLIT);
}

// The load-overlapped KV1 direct cache is the M10/M50 instruction stream
// rescheduled: same register ABI, grids and cache bytes; a REF without it keeps
// the published pair.
bool pi05_kv1_direct_cache_overlapped(int64_t rows) {
    return rows <= 64 && KernelCache::instance().has_loaded(
        KernelId::PI05_DENOISE_KV1_DIRECT_CACHE_M64D256_OVERLAP);
}

// The slot-rotated sibling stores the overlap writer's bytes, minus the head
// slots that its param25 marks as unread by the rotated split-KV readers; with
// a zero mask it stores every slot. It comes with the rotated readers.
bool pi05_kv1_direct_cache_rotated(int64_t rows) {
    return rows <= 64 && pi05_split_kv_rotated(rows);
}

// The rotated writer's blocks and then the split-KV query RoPE pack's in one
// launch: the writer stores DDR, the pack reads other cores' SPM, and the
// pack's warps no longer wait for the writer's. The writer alone when a layer
// passes no pack. A chunk of at most 16 rows has no rotated reader: its
// writer runs with mask 0, which stores every slot (the overlap writer's
// bytes), and the pack's two warps run next to its one block in place of the
// separate query RoPE and pack launches.
bool pi05_kv1_direct_cache_q_rope_pack(int64_t rows) {
    const bool admitted = rows <= 16
        ? rows > 0
        : pi05_kv1_direct_cache_rotated(rows) && pi05_split_kv_rope_pack(rows);
    return admitted && KernelCache::instance().has_loaded(
        KernelId::PI05_DENOISE_KV1_DIRECT_CACHE_ROT_Q_ROPE_PACK_M64);
}

// The pack half of that launch reads the chunk's cos/sin rows from SPM; the
// writer can read them there too instead of waiting on the DDR tables at the
// fence that also covers its K/V loads, reducing per-call memory stall.
bool pi05_kv1_direct_cache_spm_rope() {
    return KernelCache::instance().has_loaded(
        KernelId::PI05_DENOISE_KV1_DIRECT_CACHE_ROT_Q_ROPE_PACK_SPM_ROPE_M64);
}
