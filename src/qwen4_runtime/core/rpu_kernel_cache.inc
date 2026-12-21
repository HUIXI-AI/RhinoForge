// Kernel/program discovery and process-wide cache implementation fragment.
#include "rpu_ops.h"
#include "rpu_linear_tiling.h"
#include "rpu_sha256.h"
#include "rpu_kernel_manifest.h"
#include "rpu_graph_program_contracts.h"

#include <dlfcn.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

// KernelCache 实现 - 预加载所有 kernel 以减少运行时开销
// =============================================================================

// Kernel library path: env RPU_KERNEL_LIB_PATH > rhinoOpLib_current.ref next
// to the .so (production install) > <so_dir>/../../src/rhinoOpLib_current.ref
// (dev tree, .so under build/rpu_backend/) > cwd-relative fallback.
//
// rhinoOpLib_current.ref is the canonical published main payload in src/.
// Publish operators in rhino-ops first, then update this file and its manifest
// identity together. No model-specific or historical REF is a runtime input.
static std::string get_kernel_lib_path() {
    const char* env = std::getenv("RPU_KERNEL_LIB_PATH");
    if (env) return std::string(env);

    constexpr const char* REF_NAME = "rhinoOpLib_current.ref";

    auto try_dir = [](const std::string& dir) -> std::string {
        std::string p = dir + "/" + REF_NAME;
        return access(p.c_str(), F_OK) == 0 ? p : std::string{};
    };

    Dl_info info;
    if (dladdr((void*)get_kernel_lib_path, &info) && info.dli_fname) {
        std::string so_dir(info.dli_fname);
        auto pos = so_dir.rfind('/');
        if (pos != std::string::npos) {
            so_dir = so_dir.substr(0, pos);
        }
        // Co-located next to the .so (production install layout).
        if (auto p = try_dir(so_dir); !p.empty()) return p;
        // Dev tree: build/rpu_backend/*.so → ../../src/rhinoOpLib_current.ref.
        if (auto p = try_dir(so_dir + "/../../src"); !p.empty()) return p;
    }

    // Last-ditch fallback: project-relative path from cwd. Caller (KernelCache)
    // will fail loudly with a clear "cannot open ..." if neither dladdr nor
    // cwd resolves to a real file — better than a hardcoded absolute path
    // tied to one developer's machine.
    return std::string("src/") + REF_NAME;
}

static const std::string& KERNEL_LIB_PATH() {
    static const std::string path = get_kernel_lib_path();
    return path;
}

// Lazy mode (the default; RPU_LAZY_KERNEL_CACHE unset, empty or 1):
// initialize() still checks every symbol table and publishes the same
// availability, Graph contracts and op-lib receipts, but each Program/Kernel
// loads from its sealed snapshot on first lookup instead of at import.
// RPU_LAZY_KERNEL_CACHE=0 restores the eager preload. Any other value is
// rejected, so a typo never silently picks a mode.
static bool lazy_kernel_cache_requested() {
    const char* env = std::getenv("RPU_LAZY_KERNEL_CACHE");
    const std::string value = env != nullptr ? env : "";
    TORCH_CHECK(
        value.empty() || value == "0" || value == "1",
        "RPU_LAZY_KERNEL_CACHE must be 0 or 1, got '", value, "'");
    return value != "0";
}

#define RHINO_OP_LIB_PATH           KERNEL_LIB_PATH().c_str()
#define GEMM_LIB_PATH               KERNEL_LIB_PATH().c_str()
#define SOFTMAX_LIB_PATH            KERNEL_LIB_PATH().c_str()

// 需要预加载的 kernel 列表
static const std::vector<std::pair<std::string, std::string>> KERNEL_LIST = {
#define RPU_W8A8_CANDIDATE(id, name, ordinal, m, n, k, local_k, flags) {name, RHINO_OP_LIB_PATH},
#include "rpu_linear_w8a8_candidates.inc"
#undef RPU_W8A8_CANDIDATE
    {"dynamic_quantize_w8a8", RHINO_OP_LIB_PATH},
    {"layer_norm_quantize_w8a8_h1152", RHINO_OP_LIB_PATH},
    {"gelu_tanh_quantize_w8a8_h544", RHINO_OP_LIB_PATH},
    {"pi05_vision_owner_layernorm_quantize_w8a8_m512n1152", RHINO_OP_LIB_PATH},
    {"pi05_vision_owner_layernorm_quantize_w8a8_m768n1152", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h5120_m128", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h5120_m192", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h5120_m256", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h4096_m128", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h4096_m256", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h2560_m256", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h1536_m128", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h1536_m256", RHINO_OP_LIB_PATH},
    {"vl2_rms_quantize_h2048_m512", RHINO_OP_LIB_PATH},
    {"vl2_swiglu_quantize_h768_m512", RHINO_OP_LIB_PATH},
    {"qwen3_rms_quantize_h1024_m512", RHINO_OP_LIB_PATH},
    {"qwen3_swiglu_quantize_h384_m512", RHINO_OP_LIB_PATH},
    {"qwen06_w8a8_res_m64n64k1024_lk1024_single", RHINO_OP_LIB_PATH},
    {"qwen06_w8a8_res_m272n64k384_lk384_single", RHINO_OP_LIB_PATH},
    {"qwen06_w8a8_res_m96n64k1024_lk1024_single", RHINO_OP_LIB_PATH},
    {"qwen06_w8a8_res_m208n96k384_lk384_single", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h448_m512", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h2560_m128", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h2560_m384", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1152_m128", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1152_m384", RHINO_OP_LIB_PATH},
    {"qwen35_4b_w8a8_res_m192n32k320_lk2560", RHINO_OP_LIB_PATH},
    {"qwen35_4b_w8a8_res_m64n64k320_lk2560", RHINO_OP_LIB_PATH},
    {"qwen35_4b_w8a8_res_m192n64k384_lk1152", RHINO_OP_LIB_PATH},
    {"qwen35_4b_w8a8_res_m64n96k768_lk1152", RHINO_OP_LIB_PATH},
    {"rms_norm_quantize_w8a8_h2560_m512", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1152_m512", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h4096_m256", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1536_m256", RHINO_OP_LIB_PATH},
    {"llama32_swiglu_quant_h1024_m256", RHINO_OP_LIB_PATH},
    {"qwen35_9b_w8a8_res_m64n96k384_lk1536", RHINO_OP_LIB_PATH},
    {"qwen35_9b_w8a8_res_m128n32k384_lk4096", RHINO_OP_LIB_PATH},
    {"qwen35_9b_w8a8_res_m96n80k384_lk1536", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h4096_m320", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1536_m320", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h4096_m128", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h1536_m128", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h5120_m128", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h2176_m128", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h5120_m192", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h2176_m192", RHINO_OP_LIB_PATH},
    {"q35_27b_res_m64n32k448_lk5120", RHINO_OP_LIB_PATH},
    {"q35_27b_res_m128n48k512_lk2176", RHINO_OP_LIB_PATH},
    {"q35_27b_res_m64n32k384_lk5120", RHINO_OP_LIB_PATH},
    {"q35_27b_res_m192n48k256_lk2176", RHINO_OP_LIB_PATH},
    {"qwen35_rms_quantize_h5120_m256", RHINO_OP_LIB_PATH},
    {"qwen35_swiglu_quantize_h2176_m256", RHINO_OP_LIB_PATH},
    {"q3527_paced_owner_m256h5120", RHINO_OP_LIB_PATH},
    {"q3527_gdn_head_bias_or_scale", RHINO_OP_LIB_PATH},
    {"q3527_gdn_decay_sub", RHINO_OP_LIB_PATH},
    {"q3527_gdn_state_scale", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h1216_m256", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h2176_m128", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h3200_m128", RHINO_OP_LIB_PATH},
    {"mul_quantize_w8a8_h3200_m192", RHINO_OP_LIB_PATH},
    {"qwen3_up_mul_w8a16_m320n112k128", RHINO_OP_LIB_PATH},
    {"qwen3_up_mul_w8a8_m272n64k384", RHINO_OP_LIB_PATH},
    {"qwen3_up_mul_w8a8_m512n64k128", RHINO_OP_LIB_PATH},
    {"kvsort_dir_v1", RHINO_OP_LIB_PATH},
#define GIL(indexed, dtype, id, symbol, m, n, k) {symbol, RHINO_OP_LIB_PATH},
#include "rpu_grouped_indexed_linear_tiles.inc"
#undef GIL
#define GIL(indexed, dtype, id, symbol, m, n, k) {symbol, RHINO_OP_LIB_PATH},
#include "rpu_grouped_indexed_linear_current_tiles.inc"
#undef GIL
    {"grouped_parallel_linear_m96n80k512_device_m", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_w8a16_acc32_m48n112k384_device_m", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_acc32_m80n80k512_device_m", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_acc32_m80n32k768_device_m", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_w8a16_m48n48k768_device_m", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_w8a16_acc32_m96n48k512_device_m", RHINO_OP_LIB_PATH},
    {"hyvla_vlm_gateup_swiglu_w8_v2", RHINO_OP_LIB_PATH},
    {"hyvla_gateup_resident_pair_fp16_v2", RHINO_OP_LIB_PATH},
    {"hyvla_gateup_resident_pair_w8_v2", RHINO_OP_LIB_PATH},
    {"hyvla_resident_swiglu_fp16_v2", RHINO_OP_LIB_PATH},
    {"fused_geglu_w16a16_acc16_m80n96k512", RHINO_OP_LIB_PATH},
    {"fused_geglu_w16a16_acc32_m64n96k512", RHINO_OP_LIB_PATH},
    {"fused_geglu_w4a16_pgrp_acc16_m464n64k128", RHINO_OP_LIB_PATH},
    {"fused_geglu_w4a16_pgrp_acc16_m736n64k64", RHINO_OP_LIB_PATH},
    {"fused_geglu_w4a16_pgrp_acc32_m352n64k128", RHINO_OP_LIB_PATH},
    {"fused_geglu_w4a16_pgrp_acc32_m496n64k64", RHINO_OP_LIB_PATH},
    {"fused_geglu_w8a16_acc16_m64n80k512", RHINO_OP_LIB_PATH},
    {"fused_geglu_w8a16_acc32_m96n80k384", RHINO_OP_LIB_PATH},
    {"hyvla_expert_gateup_swiglu_fp16_v2", RHINO_OP_LIB_PATH},
    {"hyvla_vlm_gateup_swiglu_fp16_v2", RHINO_OP_LIB_PATH},
    // Source-built MR658 kernels, versioned with the standard expansion payload.
    {"partial_mrope_qk_fused", RHINO_OP_LIB_PATH},
    {"llama_insert_kv_cache_multiwarp_v16", RHINO_OP_LIB_PATH},
    {"llama_insert_kv_cache_multiwarp_decode", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_multiwarp_n_v64", RHINO_OP_LIB_PATH},
    {"qwen3vl_qkv_planar_w8_v2", RHINO_OP_LIB_PATH},
    {"llama_silu_mul_exact_strided", RHINO_OP_LIB_PATH},
    // Qwen3.5 decode fused kernels shipped by the current main op-lib ref.
    {"qwen3_5_rms_norm_gated", RHINO_OP_LIB_PATH},
    {"qwen3_5_rank1_fma", RHINO_OP_LIB_PATH},
    {"qwen3_5_mul_reduce_rows", RHINO_OP_LIB_PATH},
    // Qwen3.5 35B sparse-MoE grouped expert and routing kernels. These are
    // required main-ref symbols: preload them so KernelId fast-cache misses
    // fail during initialization rather than at the first model launch.
    {"grouped_parallel_linear_acc16_expert_y4", RHINO_OP_LIB_PATH},
    {"grouped_parallel_linear_w8a16_acc16_expert_y4", RHINO_OP_LIB_PATH},
    {"lingbot2_route_compact_e32_t51_tp64", RHINO_OP_LIB_PATH},
    {"topk_norm_scalar_fp16", RHINO_OP_LIB_PATH},
    {"lingbot2_routed_col_fp16_m64n64k512_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_routed_col_w8_m64n64k512_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_topk_dense_route_safe", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_nogamma", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_nogamma_v16", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_nogamma_v32", RHINO_OP_LIB_PATH},
    {"lingbot2_combine_t51_r204_h768_scan", RHINO_OP_LIB_PATH},
    {"lingbot2_topk_e32_k4_lane2_safe", RHINO_OP_LIB_PATH},
    {"lingbot2_swiglu_route_r204_d64", RHINO_OP_LIB_PATH},
    {"lingbot2_combine_t51_r204_h768_inverse", RHINO_OP_LIB_PATH},
    {"lingbot2_combine_shared_t51_r204_h768_inverse", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_gateup_routed_acc16_expert_y4", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_gateup_routed_w8a16_acc16_expert_y4", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_gateup_routed_fp16_swiglu_route", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_gateup_routed_w8_swiglu_route", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_down_w8a16_acc16_scale_shuffle", RHINO_OP_LIB_PATH},
    {"lingbot2_insert_kv_t51", RHINO_OP_LIB_PATH},
    {"lingbot2_shared_silu_t51_d96_vector", RHINO_OP_LIB_PATH},
    {"lingbot2_qkv_multibase_fp16_t51_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_qkv_multibase_w8_t51_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_sdpa_t51_k275_tail", RHINO_OP_LIB_PATH},
    {"lingbot2_vision_fc1_gelu_fp16_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_vision_fc1_gelu_w8_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_prefill_qkv_multibase_fp16_m224_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_prefill_qkv_multibase_w8_m224_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_vision_sdpa_spm_b3s256h16d64_32b", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_down_fp16_ordered_combine", RHINO_OP_LIB_PATH},
    {"lingbot2_grouped_down_w8_ordered_combine", RHINO_OP_LIB_PATH},
    {"lingbot2_topk_lane2_compact_inverse_e32_t51_tp64", RHINO_OP_LIB_PATH},
    {"lingbot2_adarms_norm_shift_h768_diagonal", RHINO_OP_LIB_PATH},
    {"lingbot2_vision_qkv_joint_fp16_m768_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_vision_qkv_joint_w8_m768_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_qk_rope_kv_t51", RHINO_OP_LIB_PATH},
    {"lingbot2_prefill_gateup_shared_a_w8_m224_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_router_sigmoid_pad_t51_h768_e32", RHINO_OP_LIB_PATH},
    {"lingbot2_shared_gateup_resident_silu_w8_t51_h768_i96_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_shared_gateup_resident_silu_fp16_t51_h768_i96_v2", RHINO_OP_LIB_PATH},
    {"lingbot2_ring_adarms_norm_shift_t51_h768", RHINO_OP_LIB_PATH},
    {"lingbot2_prefill_qk_norm_rope_m224", RHINO_OP_LIB_PATH},
    {"lingbot2_route_compact_inverse_e32_t51_tp64", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m176n128k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m208n112k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m240n96k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m272n80k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m320n64k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m384n48k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m480n32k128", RHINO_OP_LIB_PATH},
    // Explicit bounded Pi candidate launchers; no automatic model selection.
    {"pi_kv_owner_w8a16_acc16_m64n32k128_db", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m64n64k128_db", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m64n64k128_db_tscale", RHINO_OP_LIB_PATH},
    {"pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db", RHINO_OP_LIB_PATH},
    {"pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_tscale", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc16_m64n64k128_db_sspm", RHINO_OP_LIB_PATH},
    {"pi05_denoise_q_kv1_pair_owner_m64_db_sspm", RHINO_OP_LIB_PATH},
    {"pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_sspm", RHINO_OP_LIB_PATH},
    // Optional at startup for older refs; UINT4 profile consumption fails closed.
    {"wall_base_nvfp4_qkv_bias_barrier_n64", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_qkv_bias_barrier_n32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_o_ring_norm_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_down_ring_norm_h32", RHINO_OP_LIB_PATH},
    {"wall_base_partial_mrope_qk_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_gate_up_parallel_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_kv_parallel_bias_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_qkv_parallel_bias_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_qkv_bias_rope_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_gate_up_parallel_silu_h32", RHINO_OP_LIB_PATH},
    {"wall_base_nvfp4_gate_up_shared_silu_h32", RHINO_OP_LIB_PATH},
    {"wall_base_vision_owner_ring_norm_m672_h1280", RHINO_OP_LIB_PATH},
    {"wall_base_vision_down_owner_ring_norm_m672_h1280", RHINO_OP_LIB_PATH},
    {"wall_base_vision_qk_rope_2d_spm_m672_m324", RHINO_OP_LIB_PATH},
    {"wall_base_vision_ragged_sdpa_b1_s324_s336_h16d80", RHINO_OP_LIB_PATH},
    {"wall_base_prefill_o_owner_ring_norm_m224_h2048", RHINO_OP_LIB_PATH},
    {"topk_scalar_fp16", RHINO_OP_LIB_PATH},
    {"topk_by_kvsort_fp16", RHINO_OP_LIB_PATH},
    {"bincount_scalar", RHINO_OP_LIB_PATH},
    {"llm_topk_prob_norm", RHINO_OP_LIB_PATH},
    {"unary_cast_uint16_int32", RHINO_OP_LIB_PATH},
    {"gather_scalar", RHINO_OP_LIB_PATH},
    {"gather", RHINO_OP_LIB_PATH},
    {"llm_gather_mul_v2", RHINO_OP_LIB_PATH},
    {"scatternd_int16_reduction", RHINO_OP_LIB_PATH},
    {"llama_gemv", RHINO_OP_LIB_PATH},
    {"llama_gemv_wint8", RHINO_OP_LIB_PATH},
    // Qwen3-VL 4B W8 decode fused routes.
    {"qwen3vl_gateup_swiglu_w8_m1_v2", RHINO_OP_LIB_PATH},
    {"qwen3vl_qk_norm_mrope_d128", RHINO_OP_LIB_PATH},
    {"qwen3vl_qk_norm_mrope_kv_insert_d128", RHINO_OP_LIB_PATH},
    {"qwen3vl_o_ring_norm_w8_m1_h2560_v2", RHINO_OP_LIB_PATH},
    // rhinoOpLib kernels
    {"parallel_linear_wnvfp4a16_acc32_m176n128k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m208n112k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m240n96k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m272n80k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m320n64k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m384n48k128", RHINO_OP_LIB_PATH},
    {"parallel_linear_wnvfp4a16_acc32_m480n32k128", RHINO_OP_LIB_PATH},
    {"binary_sameshape", RHINO_OP_LIB_PATH},
    {"binary_sameshape_ddr", RHINO_OP_LIB_PATH},
    {"binary_scalar", RHINO_OP_LIB_PATH},
    {"binary_scalar_ddr", RHINO_OP_LIB_PATH},
    {"binary_scalar_power", RHINO_OP_LIB_PATH},
    {"binary_scalar_power_ddr", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC256_batch", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC256_batch_ddr", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC256_batch_bopa", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC256_batch_bopa_ddr", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_v16_batch", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_v16_batch_ddr", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_v16_batch_bopa", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_v16_batch_bopa_ddr", RHINO_OP_LIB_PATH},
    // V2 tile-based Nx1_NxC (ConvertEltwiseBinary_Nx1_NxC_V2): runtime routes c%16!=0 || c>1024
    // || n>8192 here (e.g. GDN recurrent state *= exp(g_last), c=Dk*Dv=16384).
    {"binary_Nx1_NxC_tileN", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_tileC", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_tileN_bopa", RHINO_OP_LIB_PATH},
    {"binary_Nx1_NxC_tileC_bopa", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v256_batch", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v256_batch_ddr", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v256_batch_bopa", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v256_batch_bopa_ddr", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v16_batch", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v16_batch_ddr", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v16_batch_bopa", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_v16_batch_bopa_ddr", RHINO_OP_LIB_PATH},
    // V2 tile-based 1xC_NxC (ConvertEltwiseBinary_1xC_NxC_V2): the runtime routes
    // c%16!=0 || c>1024 || n>8192 here (e.g. GDN prep dt_bias/neg_exp_A, c=vg_c=4).
    {"binary_1xC_NxC_tileN", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_tileC", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_tileN_bopa", RHINO_OP_LIB_PATH},
    {"binary_1xC_NxC_tileC_bopa", RHINO_OP_LIB_PATH},
    {"unary", RHINO_OP_LIB_PATH},
    {"unary_gelu_tanh", RHINO_OP_LIB_PATH},
    {"unary_gelu_erf", RHINO_OP_LIB_PATH},
    {"unary_gelu_erf_ultra_precision", RHINO_OP_LIB_PATH},
    {"unary_softplus", RHINO_OP_LIB_PATH},
    {"unary_ddr", RHINO_OP_LIB_PATH},
    {"unary_silu_high_precision", RHINO_OP_LIB_PATH},
    {"unary_tanh_high_precision", RHINO_OP_LIB_PATH},
    {"unary_sigmoid_high_precision", RHINO_OP_LIB_PATH},
    {"unary_gelu_erf_high_precision", RHINO_OP_LIB_PATH},
    {"rhinovla_newton_norm_shift_h1024", RHINO_OP_LIB_PATH},
    {"rhinovla_silu_high_mul", RHINO_OP_LIB_PATH},
    {"unary_gelu_tanh_high_precision", RHINO_OP_LIB_PATH},
    {"layer_norm", RHINO_OP_LIB_PATH},
    {"layer_norm_simple", RHINO_OP_LIB_PATH},
    {"layer_norm_bf16", RHINO_OP_LIB_PATH},
    // gemm kernels (常用尺寸) - bmm 动态生成名称，这里预加载常见的组合
    // 格式: gemm_fp16_spm_16b_wMxN_kK_1core_buf1_nt_lpaddr_{peak|univ}
    {"gemm_fp16_spm_16b_w64x64_k64_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x64_k64_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x64_k128_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x64_k128_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k64_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k64_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k128_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k128_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    // GDN chunk A@B (nt_) with N=Dv/Dk=128, M=C=64: value_new/k_cumdecay (K=C=64),
    // out=kcd@S / q@S (K=dk=128), recur_out=attn@v (K=C=64).
    {"gemm_fp16_spm_16b_w64x128_k64_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x128_k64_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x128_k128_1core_buf1_nt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x128_k128_1core_buf1_nt_lpaddr_univ", GEMM_LIB_PATH},
    // GDN chunk transposing bmm: rowByRow (nn_) for attn = q@kᵀ (M=N=C=64, K=dk=128),
    // colByCol (tt_) for state += kᵀ@v (M=N=dk/dv=128, K=C=64). Kernels already in oplib.
    {"gemm_fp16_spm_16b_w64x64_k128_1core_buf1_nn_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w64x64_k128_1core_buf1_nn_lpaddr_univ", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k64_1core_buf1_tt_lpaddr_peak", GEMM_LIB_PATH},
    {"gemm_fp16_spm_16b_w128x128_k64_1core_buf1_tt_lpaddr_univ", GEMM_LIB_PATH},
    // softmax kernel
    {"softmax_c16_gauto", SOFTMAX_LIB_PATH},
    // flash attention kernel
    {"llm_fp16_32b_prefill_flash_attn_univ_dp", RHINO_OP_LIB_PATH},
    {"llm_fp16_16b_prefill_flash_attn_univ_dp", RHINO_OP_LIB_PATH},
    {"llm_fp16_32b_prefill_flash_attn_univ_vctxlen", RHINO_OP_LIB_PATH},  // vctxlen (dynamic context length)
    {"llm_fp16_32b_prefill_flash_attn_univ_vctxlen_minibatch", RHINO_OP_LIB_PATH},  // per-image K/V slicing (multi-image vision packing)
    {"llm_fp16_16b_prefill_flash_attn_univ_vctxlen_minibatch", RHINO_OP_LIB_PATH},
    {"llm_fp16_32b_prefill_trans_prjv_dp_vctxlen", RHINO_OP_LIB_PATH},
    {"llm_fp16_16b_prefill_flash_attn_by_mha_univ_vctxlen", RHINO_OP_LIB_PATH},
    // RoPE kernels
    {"llama_rope", RHINO_OP_LIB_PATH},
    {"all_gather_multi_core", RHINO_OP_LIB_PATH},
    {"all_gather_multi_core_little_chunk", RHINO_OP_LIB_PATH},
    {"llm_all_reduce_residual", RHINO_OP_LIB_PATH},
    {"llm_all_reduce_residual_nopace", RHINO_OP_LIB_PATH},
    {"all_reduce_ring_paced", RHINO_OP_LIB_PATH},
    {"all_reduce_ring_nopace", RHINO_OP_LIB_PATH},
    // tile kernels (for expand/repeat optimization)
    {"tile_Nx1_NxC", RHINO_OP_LIB_PATH},
    {"tile_Nx1_NxC_v16", RHINO_OP_LIB_PATH},
    {"tile_general_largeC", RHINO_OP_LIB_PATH},
    {"tile_general_smallC", RHINO_OP_LIB_PATH},
    // reduce mean kernels
    {"reduce_mean_last_dim", RHINO_OP_LIB_PATH},
    {"reduce_mean_last_dim_ddr", RHINO_OP_LIB_PATH},
    // RMSNorm kernels (llama_rms_norm_fp16 dropped, llama_rms_norm_bf16 renamed
    // to llama_rms_norm in rhinoOpLib v0.1.1_38977cf7)
    {"llama_rms_norm_bf16_ddr", RHINO_OP_LIB_PATH},
    {"llama_rms_norm", RHINO_OP_LIB_PATH},  // SPM版本
    // R48b —— 多行/warp 变体（**optional**：ref 里没有就跳过，不影响启动）
    {"llama_rms_norm_v16", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_v32", RHINO_OP_LIB_PATH},
    // Base Newton is registered below. Newton is optional and consumed only
    // by explicit precision routes or isolated conformance probes.
    {"llama_rms_norm_newton_v16", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_newton_v32", RHINO_OP_LIB_PATH},
    // R50 —— mrope 的 SPM 表孪生（optional；只被隔离探针 / 打开开关的路径取用）
    {"llama_mrope_interleave_local_spm_tbl", RHINO_OP_LIB_PATH},
    {"llama_rms_norm_newton", RHINO_OP_LIB_PATH},  // explicit high-precision opt-in
    {"llama_rope_ddr", RHINO_OP_LIB_PATH},
    // M-RoPE kernel (Qwen3-VL R-Phase 1)
    {"llama_mrope_interleave", RHINO_OP_LIB_PATH},
    // Partial RoPE kernels (Qwen3.5 partial rotary, asm/partial_rope/):
    // partial_mrope = prefill, partial_rope_1d = decode.
    {"partial_mrope", RHINO_OP_LIB_PATH},
    {"partial_rope_1d", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN decode 核心:l2norm + causal conv1d-update(be627ce5 起并入默认 ref)。
    {"l2norm", RHINO_OP_LIB_PATH},
    {"llm_fla_conv1d_w16a16_acc16", RHINO_OP_LIB_PATH},
    {"llm_fla_conv1d_noinplace_w16a16_acc16", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN prefill chunk: cumulative sum (in default ref).
    {"cumsum_reduceC_tileN", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN prefill chunk: strict-lower-tri (I - M)^-1 (in default ref).
    {"unit_tril_inv", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN gated-norm fused silu(x)*y (in default ref).
    {"llama_silu_mul", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN: sum over rows (axis 0), replaces tree-reduce (in default ref).
    {"reduce_sum_non_last_dim_out_seg", RHINO_OP_LIB_PATH},
    // Qwen3.5 GDN prefill chunk: slice/insert_slice (per-chunk PCS/PCI + conv halo) +
    // Bx1xC broadcast eltwise (decay = g_cumsum[row] - g_cumsum[col]). These are
    // lazy-loadable in passthrough but the recorded fused graph needs them preloaded.
    {"slice_last_dim_axis", RHINO_OP_LIB_PATH},
    {"slice_single_axis", RHINO_OP_LIB_PATH},
    {"binary_Bx1xC_BxNxC_tileN", RHINO_OP_LIB_PATH},
    {"binary_Bx1xC_BxNxC_tileC", RHINO_OP_LIB_PATH},
    {"binary_Bx1xC_BxNxC_tileN_bopa", RHINO_OP_LIB_PATH},
    {"binary_Bx1xC_BxNxC_tileC_bopa", RHINO_OP_LIB_PATH},
    // 2D RoPE kernel (Qwen3-VL R-Phase 3 vision encoder)
    // asm in rhino-ops/asm/rope_2d/; rhino-runtime wrapper at
    // schemas/src/kernel_wrapper/r1/rope_2d.cc.
    {"rope_2d_ddr", RHINO_OP_LIB_PATH},
    {"rope_2d_spm", RHINO_OP_LIB_PATH},
    // Fast bilinear pos-embed interpolation (Qwen3-VL / Qwen3.5 vision STEP 0)
    // asm in rhino-ops/asm/fast_pos_embed_interpolate/; rhino-runtime wrapper at
    // schemas/src/kernel_wrapper/r1/fast_pos_embed_interp.cc.
    {"fast_pos_embed_interpolate", RHINO_OP_LIB_PATH},
    // LLaMA KV-Cache kernels
    {"llama_insert_vcache_multiwarp", RHINO_OP_LIB_PATH},
    {"llama_insert_kcache_multiwarp", RHINO_OP_LIB_PATH},
    {"llama_insert_vcache_multiwarp_v16", RHINO_OP_LIB_PATH},
    {"llama_insert_kcache_multiwarp_v16", RHINO_OP_LIB_PATH},
    // DDR to SPM memcpy (multi-core)
    // SPM to DDR memcpy (multi-core)
    // DDR to SPM memcpy v2 (nested loop fix for signed 16-bit counter overflow)
    // SPM to DDR memcpy v2 (nested loop fix for signed 16-bit counter overflow)
    // Argmax/Argmin kernels
    {"argmax_reduceC_tileN", RHINO_OP_LIB_PATH},
    {"argmax_reduceC_tileN_C128", RHINO_OP_LIB_PATH},
    {"argmax_reduceC_tileN_sli", RHINO_OP_LIB_PATH},
    {"argmax_reduceC_tileN_C128_sli", RHINO_OP_LIB_PATH},
    {"argmax_reduceN_tileC", RHINO_OP_LIB_PATH},
    {"argmax_reduceN_tileC_sli", RHINO_OP_LIB_PATH},
    {"argmin_reduceC_tileN", RHINO_OP_LIB_PATH},
    {"argmin_reduceC_tileN_C128", RHINO_OP_LIB_PATH},
    {"argmin_reduceC_tileN_sli", RHINO_OP_LIB_PATH},
    {"argmin_reduceC_tileN_C128_sli", RHINO_OP_LIB_PATH},
    {"argmin_reduceN_tileC", RHINO_OP_LIB_PATH},
    {"argmin_reduceN_tileC_sli", RHINO_OP_LIB_PATH},
    // memset lives in the expansion ref when absent from the main ref.
    {"memset_spm_multi_core_v2", RHINO_OP_LIB_PATH},
    // DDR to SPM memcpy, scatter read DDR, broadcast write spm
    // GDN prefill chunk zeroing: `fill` (1D) replaces the absent memset_v2 (rhino's
    // CreateFill drives this same kernel). Used by rpu_launch_fill_spm_kernel.
    {"fill", RHINO_OP_LIB_PATH},
    // Conv2d SPM kernels (1core, tile_m=128, tile_n=128, univ)
    {"conv_fp16_f1_spm_16b_w128x128_k48_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_16b_w128x128_k64_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_16b_w128x128_k96_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_16b_w128x128_k128_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_16b_w128x128_k48_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_16b_w128x128_k64_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_16b_w128x128_k96_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_16b_w128x128_k128_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_16b_w128x128_k48_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_16b_w128x128_k64_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_16b_w128x128_k96_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_16b_w128x128_k128_1core_buf1_lpaddr_univ", RHINO_OP_LIB_PATH},
    // Conv2d multi-core column kernels (tile_k=32, tile_n=32/64/128)
    {"conv_fp16_f1_spm_column_w128x32_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x32_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x32_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_column_w128x64_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x64_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x64_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_column_w128x128_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x128_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x128_k32_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    // Conv2d multi-core column kernels (tile_k=64, tile_n=32/64/128)
    {"conv_fp16_f1_spm_column_w128x32_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x32_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x32_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_column_w128x64_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x64_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x64_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f1_spm_column_w128x128_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_f3_spm_column_w128x128_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    {"conv_fp16_fn_spm_column_w128x128_k64_coren_buf1_sIsWsO_univ", RHINO_OP_LIB_PATH},
    // Im2col kernels (multi-core, SPM→SPM, for patch embedding fusion)
    {"im2col_coren_m64xn32_buf1_sIsO", RHINO_OP_LIB_PATH},
    {"im2col_coren_m128xn32_buf1_sIsO", RHINO_OP_LIB_PATH},
    {"im2col_coren_m64xn64_buf1_sIsO", RHINO_OP_LIB_PATH},
    {"im2col_coren_m128xn64_buf1_sIsO", RHINO_OP_LIB_PATH},
    // Pad kernel (constant fill, SPM→SPM)
    {"pad_const_NxC_NxCP", RHINO_OP_LIB_PATH},
    // Transpose kernel (3D, SPM→SPM)
    {"transpose_ncb_c16", RHINO_OP_LIB_PATH},
    {"transpose_nbc_c16", RHINO_OP_LIB_PATH},
    // transpose_nbc_c16 above also serves the GDN/NextDiT perm{1,0,2} path.
    // perm{0,2,1} = order 021 for the chunk bmm rowByRow/colByCol pre-transpose.
    {"transpose_bcn_c16", RHINO_OP_LIB_PATH},
    // 4D perm{0,2,1,3} used by G0.5 compact STEP0 Graph capture.
    {"transpose_qnbc_c16", RHINO_OP_LIB_PATH},
    // Opt-in Forge GDN and SHD online attention payloads in the unified oplib.
    {"gdn_chunk_fused_g1", RHINO_OP_LIB_PATH},
    {"gdn_chunk_pingpong_g2", RHINO_OP_LIB_PATH},
    {"gdn_recurrent_fused_g1", RHINO_OP_LIB_PATH},
    {"gdn_recurrent_pingpong_g2", RHINO_OP_LIB_PATH},
    {"sdpa_flash_online_shd_g1", RHINO_OP_LIB_PATH},
#define RPU_QWEN4_GRAPH_PROGRAM(name) {name, RHINO_OP_LIB_PATH},
#include "qwen4_graph_programs.inc"
#undef RPU_QWEN4_GRAPH_PROGRAM
    {"qwen4_grouped_w4a16_m1_gate_up", RHINO_OP_LIB_PATH},
    {"qwen4_qsa_top512_m1", RHINO_OP_LIB_PATH},
    {"r23_qsa_restore_groups", RHINO_OP_LIB_PATH},
    {"r24_qsa_read_packed_k", RHINO_OP_LIB_PATH},
    {"r26_qsa_read_four", RHINO_OP_LIB_PATH},
    {"r27_qsa_payload", RHINO_OP_LIB_PATH},
    {"r27_qsa_slots", RHINO_OP_LIB_PATH},
    {"r27_qsa_dual", RHINO_OP_LIB_PATH},
    {"r27_moe_owner", RHINO_OP_LIB_PATH},
    {"r27_hc_send8", RHINO_OP_LIB_PATH},
    {"r27_blend_pair", RHINO_OP_LIB_PATH},
    {"r27_gate_direct", RHINO_OP_LIB_PATH},
    {"r27_gdn_thin", RHINO_OP_LIB_PATH},
    {"r27_w8_wide", RHINO_OP_LIB_PATH},
    {"r27_qkv_ahead", RHINO_OP_LIB_PATH},
    {"r27_index_wide", RHINO_OP_LIB_PATH},
    {"r27_import_k", RHINO_OP_LIB_PATH},
    {"r27_import_v", RHINO_OP_LIB_PATH},
    {"r27_pool_q", RHINO_OP_LIB_PATH},
    {"r27_norm_all", RHINO_OP_LIB_PATH},
    {"r27_gated", RHINO_OP_LIB_PATH},
    {"r27_scores", RHINO_OP_LIB_PATH},
    {"r27_query", RHINO_OP_LIB_PATH},
    {"r27_fold_pull", RHINO_OP_LIB_PATH},
    {"r27_down_n64", RHINO_OP_LIB_PATH},
    {"r27_route_inline", RHINO_OP_LIB_PATH},
    {"r27_rotate_route", RHINO_OP_LIB_PATH},
    {"r27_qsa_direct_v", RHINO_OP_LIB_PATH},
    {"r24_qsa_exchange_v64", RHINO_OP_LIB_PATH},
    {"peer_q", RHINO_OP_LIB_PATH},
    {"peer_qk", RHINO_OP_LIB_PATH},
    {"peer_pv", RHINO_OP_LIB_PATH},
    {"r23_qsa_local_tags", RHINO_OP_LIB_PATH},
    {"r22_qsa_lookup_slots", RHINO_OP_LIB_PATH},
    {"r22_qsa_make_slots", RHINO_OP_LIB_PATH},
    {"qwen4_qsa_m1_qk_center64", RHINO_OP_LIB_PATH},
    {"qwen4_qsa_m1_softmax_split", RHINO_OP_LIB_PATH},
    {"qwen4_qsa_m1_pv_acc32", RHINO_OP_LIB_PATH},
    {"qwen4_gather_tp8_m1", RHINO_OP_LIB_PATH},
    {"qwen4_moe_shared_gate_m1", RHINO_OP_LIB_PATH},
    {"qwen4_moe_shared_silu_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_silu_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_up_m1", RHINO_OP_LIB_PATH},
    {"qwen4_gdn_in_m1", RHINO_OP_LIB_PATH},
    {"qwen4_gdn_norm_gate_m1", RHINO_OP_LIB_PATH},
    {"qwen4_gdn_prepare_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_silu_up_m1", RHINO_OP_LIB_PATH},
    {"qwen4_gdn_conv_silu_l2_m1", RHINO_OP_LIB_PATH},
    {"qwen4_gdn_silu_l2_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_inject_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_norm_m1", RHINO_OP_LIB_PATH},
    {"qwen4_hc_gather_m1", RHINO_OP_LIB_PATH},
    {"qwen4_moe_reduce_m1", RHINO_OP_LIB_PATH},
    {"qwen4_moe_top8_m1", RHINO_OP_LIB_PATH},
    {"r23_qwen4_moe_top8_addr", RHINO_OP_LIB_PATH},
    {"qwen4_qsa_unmask_m1", RHINO_OP_LIB_PATH},
    {"qwen4_sdpa_m1_tp2", RHINO_OP_LIB_PATH},
    {"qwen4_sdpa_m1_split", RHINO_OP_LIB_PATH},
    {"qwen4_sdpa_m1_merge", RHINO_OP_LIB_PATH},
    {"qwen4_vocab_reduce16_m1", RHINO_OP_LIB_PATH},
    {"qwen4_grouped_w4a16_m1_down", RHINO_OP_LIB_PATH},
    {"r22_qwen4_z8_down", RHINO_OP_LIB_PATH},
    {"r22_qwen4_z8_gate_up", RHINO_OP_LIB_PATH},
    {"qwen4_hc_w4a16_m1_gate4", RHINO_OP_LIB_PATH},
    {"qwen4_hc_blend_m1", RHINO_OP_LIB_PATH},
    // SPM-gather-DDR (empirical test for paligemma2 attn_tp scatter fix).
    // DDR scatter → per-core SPM (address-tabular). Preloaded for future callers.
};

static void print_tensor_info(const at::Tensor &t, const std::string &name) {
    std::cout << "[" << name << "] "
              << "device=" << t.device()
              << ", dtype=" << t.scalar_type()
              << ", layout=" << t.layout()
              << ", sizes=[";
    for (int i = 0; i < t.dim(); i++) {
        std::cout << t.size(i);
        if (i != t.dim() - 1) std::cout << ", ";
    }
    std::cout << "], strides=[";
    for (int i = 0; i < t.dim(); i++) {
        std::cout << t.stride(i);
        if (i != t.dim() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}
// Kernels in KERNEL_LIST that the backend tolerates being ABSENT from both refs
// (skipped, not fatal). Everything else is REQUIRED — absent from both refs ⇒ fail-fast, so a
// missing/misconfigured expansion ref can't silently init an empty cache (→ later nullptr).
static bool is_optional_kernel(const std::string& name) {
    static const std::unordered_set<std::string> optional = {
#define RPU_W8A8_CANDIDATE(id, name, ordinal, m, n, k, local_k, flags) name,
#include "rpu_linear_w8a8_candidates.inc"
#undef RPU_W8A8_CANDIDATE
        "dynamic_quantize_w8a8",
        "layer_norm_quantize_w8a8_h1152",
        "gelu_tanh_quantize_w8a8_h544",
        "pi05_vision_owner_layernorm_quantize_w8a8_m512n1152",
        "pi05_vision_owner_layernorm_quantize_w8a8_m768n1152",
        "rms_norm_quantize_w8a8_h5120_m128",
        "rms_norm_quantize_w8a8_h5120_m192",
        "rms_norm_quantize_w8a8_h5120_m256",
        "rms_norm_quantize_w8a8_h4096_m128",
        "rms_norm_quantize_w8a8_h4096_m256",
        "rms_norm_quantize_w8a8_h2560_m256",
        "mul_quantize_w8a8_h1536_m128",
        "mul_quantize_w8a8_h1536_m256",
        "vl2_rms_quantize_h2048_m512",
        "vl2_swiglu_quantize_h768_m512",
        "qwen3_rms_quantize_h1024_m512",
        "qwen3_swiglu_quantize_h384_m512",
        "qwen06_w8a8_res_m64n64k1024_lk1024_single",
        "qwen06_w8a8_res_m272n64k384_lk384_single",
        "qwen06_w8a8_res_m96n64k1024_lk1024_single",
        "qwen06_w8a8_res_m208n96k384_lk384_single",
        "qwen35_swiglu_quantize_h448_m512",
        "rms_norm_quantize_w8a8_h2560_m128",
        "rms_norm_quantize_w8a8_h2560_m384",
        "qwen35_swiglu_quantize_h1152_m128",
        "qwen35_swiglu_quantize_h1152_m384",
        "qwen35_4b_w8a8_res_m192n32k320_lk2560",
        "qwen35_4b_w8a8_res_m64n64k320_lk2560",
        "qwen35_4b_w8a8_res_m192n64k384_lk1152",
        "qwen35_4b_w8a8_res_m64n96k768_lk1152",
        "rms_norm_quantize_w8a8_h2560_m512",
        "qwen35_swiglu_quantize_h1152_m512",
        "qwen35_rms_quantize_h4096_m256",
        "qwen35_swiglu_quantize_h1536_m256",
        "llama32_swiglu_quant_h1024_m256",
        "qwen35_9b_w8a8_res_m64n96k384_lk1536",
        "qwen35_9b_w8a8_res_m128n32k384_lk4096",
        "qwen35_9b_w8a8_res_m96n80k384_lk1536",
        "qwen35_rms_quantize_h4096_m320",
        "qwen35_swiglu_quantize_h1536_m320",
        "qwen35_rms_quantize_h4096_m128",
        "qwen35_swiglu_quantize_h1536_m128",
        "qwen35_rms_quantize_h5120_m128",
        "qwen35_swiglu_quantize_h2176_m128",
        "qwen35_rms_quantize_h5120_m192",
        "qwen35_swiglu_quantize_h2176_m192",
        "q35_27b_res_m64n32k448_lk5120",
        "q35_27b_res_m128n48k512_lk2176",
        "q35_27b_res_m64n32k384_lk5120",
        "q35_27b_res_m192n48k256_lk2176",
        "qwen35_rms_quantize_h5120_m256",
        "qwen35_swiglu_quantize_h2176_m256",
        "q3527_paced_owner_m256h5120",
        "q3527_gdn_head_bias_or_scale",
        "q3527_gdn_decay_sub",
        "q3527_gdn_state_scale",
        "mul_quantize_w8a8_h1216_m256",
        "mul_quantize_w8a8_h2176_m128",
        "mul_quantize_w8a8_h3200_m128",
        "mul_quantize_w8a8_h3200_m192",
        "qwen3_up_mul_w8a16_m320n112k128",
        "qwen3_up_mul_w8a8_m272n64k384",
        "qwen3_up_mul_w8a8_m512n64k128",
        "parallel_linear_wnvfp4a16_acc16_m64n64k128_db_sspm",
        "pi05_denoise_q_kv1_pair_owner_m64_db_sspm",
        "pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_sspm",
#define GIL(indexed, dtype, id, symbol, m, n, k) symbol,
#include "rpu_grouped_indexed_linear_tiles.inc"
#undef GIL
#define GIL(indexed, dtype, id, symbol, m, n, k) symbol,
#include "rpu_grouped_indexed_linear_current_tiles.inc"
#undef GIL
        // New grouped ACC32 payloads are required only by an explicit ACC32
        // MoE handle. Older refs retain all existing ACC16 model routes.
        "grouped_parallel_linear_acc16_expert_y4",
        "grouped_parallel_linear_w8a16_acc16_expert_y4",
        "lingbot2_route_compact_e32_t51_tp64",
        "topk_norm_scalar_fp16",
        "lingbot2_routed_col_fp16_m64n64k512_v2",
        "lingbot2_routed_col_w8_m64n64k512_v2",
        "lingbot2_topk_dense_route_safe",
        "llama_rms_norm_nogamma",
        "llama_rms_norm_nogamma_v16",
        "llama_rms_norm_nogamma_v32",
        "lingbot2_combine_t51_r204_h768_scan",
        "lingbot2_topk_e32_k4_lane2_safe",
        "lingbot2_swiglu_route_r204_d64",
        "lingbot2_combine_t51_r204_h768_inverse",
        "lingbot2_combine_shared_t51_r204_h768_inverse",
        "lingbot2_grouped_gateup_routed_acc16_expert_y4",
        "lingbot2_grouped_gateup_routed_w8a16_acc16_expert_y4",
        "lingbot2_grouped_gateup_routed_fp16_swiglu_route",
        "lingbot2_grouped_gateup_routed_w8_swiglu_route",
        "lingbot2_grouped_down_w8a16_acc16_scale_shuffle",
        "lingbot2_insert_kv_t51",
        "lingbot2_shared_silu_t51_d96_vector",
        "lingbot2_qkv_multibase_fp16_t51_v2",
        "lingbot2_qkv_multibase_w8_t51_v2",
        "lingbot2_sdpa_t51_k275_tail",
        "lingbot2_vision_fc1_gelu_fp16_v2",
        "lingbot2_vision_fc1_gelu_w8_v2",
        "lingbot2_prefill_qkv_multibase_fp16_m224_v2",
        "lingbot2_prefill_qkv_multibase_w8_m224_v2",
        "lingbot2_vision_sdpa_spm_b3s256h16d64_32b",
        "lingbot2_grouped_down_fp16_ordered_combine",
        "lingbot2_grouped_down_w8_ordered_combine",
        "lingbot2_topk_lane2_compact_inverse_e32_t51_tp64",
        "lingbot2_adarms_norm_shift_h768_diagonal",
        "lingbot2_vision_qkv_joint_fp16_m768_v2",
        "lingbot2_vision_qkv_joint_w8_m768_v2",
        "lingbot2_qk_rope_kv_t51",
        "lingbot2_prefill_gateup_shared_a_w8_m224_v2",
        "lingbot2_router_sigmoid_pad_t51_h768_e32",
        "lingbot2_shared_gateup_resident_silu_w8_t51_h768_i96_v2",
        "lingbot2_shared_gateup_resident_silu_fp16_t51_h768_i96_v2",
        "lingbot2_ring_adarms_norm_shift_t51_h768",
        "lingbot2_prefill_qk_norm_rope_m224",
        "lingbot2_route_compact_inverse_e32_t51_tp64",
        // Required only when an NVFP4 owner selects ACC16.
        "parallel_linear_wnvfp4a16_acc16_m176n128k128",
        "parallel_linear_wnvfp4a16_acc16_m208n112k128",
        "parallel_linear_wnvfp4a16_acc16_m240n96k128",
        "parallel_linear_wnvfp4a16_acc16_m272n80k128",
        "parallel_linear_wnvfp4a16_acc16_m320n64k128",
        "parallel_linear_wnvfp4a16_acc16_m384n48k128",
        "parallel_linear_wnvfp4a16_acc16_m480n32k128",
        // A missing UINT4 family must not prevent unrelated FP16/FP8 profiles.
        // Exact Wall H32 optional bias barriers; old REFs retain separate ADD.
        "wall_base_nvfp4_qkv_bias_barrier_n64",
        "wall_base_nvfp4_qkv_bias_barrier_n32",
        "wall_base_nvfp4_o_ring_norm_h32",
        "wall_base_nvfp4_down_ring_norm_h32",
        "wall_base_partial_mrope_qk_h32",
        "wall_base_nvfp4_gate_up_parallel_h32",
        "wall_base_nvfp4_kv_parallel_bias_h32",
        "wall_base_nvfp4_qkv_parallel_bias_h32",
        "wall_base_nvfp4_qkv_bias_rope_h32",
        "wall_base_nvfp4_gate_up_parallel_silu_h32",
        "wall_base_nvfp4_gate_up_shared_silu_h32",
        "wall_base_vision_owner_ring_norm_m672_h1280",
        "wall_base_vision_down_owner_ring_norm_m672_h1280",
        "wall_base_vision_qk_rope_2d_spm_m672_m324",
        "wall_base_vision_ragged_sdpa_b1_s324_s336_h16d80",
        "wall_base_prefill_o_owner_ring_norm_m224_h2048",
        // RMSNorm vector kernels are optional at process startup. An explicit
        // production route still fails at its launcher if V16/V32 is absent.
        "llama_rms_norm_newton",
        "llama_rms_norm_v16", "llama_rms_norm_v32",
        "llama_rms_norm_newton_v16", "llama_rms_norm_newton_v32",
        // Older REFs retain BASE arithmetic. Explicit HIGH installation fails
        // before recording when any required high-precision symbol is absent.
        "unary_silu_high_precision", "unary_tanh_high_precision",
        "unary_sigmoid_high_precision",
        // Required by Ouro at owner installation; unrelated profiles can
        // continue using their existing residual collective on older REFs.
        "all_reduce_ring_paced", "all_reduce_ring_nopace",
        "unary_gelu_erf_high_precision",
        "unary_gelu_tanh_high_precision",
        "rhinovla_newton_norm_shift_h1024", "rhinovla_silu_high_mul",
        // Qwen3-VL fused decode payloads are optional: older board refs use
        // the checked generic route when these symbols are absent.
        "qwen3vl_gateup_swiglu_w8_m1_v2",
        "qwen3vl_qk_norm_mrope_d128",
        "qwen3vl_qk_norm_mrope_kv_insert_d128",
        "qwen3vl_o_ring_norm_w8_m1_h2560_v2",
        // R50 —— mrope SPM 表孪生：同上，默认路径不碰。
        "llama_mrope_interleave_local_spm_tbl",
        // Opt-in Forge payloads: default-off models do not invoke them, while
        // explicit opt-in fails closed via rpu_require_forge_kernel_loaded.
        "gdn_chunk_fused_g1",
        "gdn_chunk_pingpong_g2",
        "gdn_recurrent_fused_g1",
        "gdn_recurrent_pingpong_g2",
        "sdpa_flash_online_shd_g1",
#define RPU_QWEN4_GRAPH_PROGRAM(name) name,
#include "qwen4_graph_programs.inc"
#undef RPU_QWEN4_GRAPH_PROGRAM
        "qwen4_grouped_w4a16_m1_gate_up",
        "qwen4_qsa_top512_m1",
        "r23_qsa_restore_groups",
        "r24_qsa_read_packed_k",
        "r26_qsa_read_four",
        "r27_qsa_payload",
        "r27_qsa_slots",
        "r27_qsa_dual",
        "r27_moe_owner",
        "r27_hc_send8",
        "r27_blend_pair",
        "r27_gate_direct",
        "r27_gdn_thin",
        "r27_w8_wide",
        "r27_qkv_ahead",
        "r27_index_wide",
        "r27_import_k",
        "r27_import_v",
        "r27_pool_q",
        "r27_norm_all",
        "r27_gated",
        "r27_scores",
        "r27_query",
        "r27_fold_pull",
        "r27_down_n64",
        "r27_route_inline",
        "r27_rotate_route",
        "r27_qsa_direct_v",
        "r24_qsa_exchange_v64",
        "peer_q",
        "peer_qk",
        "peer_pv",
        "r23_qsa_local_tags",
        "r22_qsa_lookup_slots",
        "r22_qsa_make_slots",
        "qwen4_qsa_m1_qk_center64",
        "qwen4_qsa_m1_softmax_split",
        "qwen4_qsa_m1_pv_acc32",
        "qwen4_gather_tp8_m1",
        "qwen4_moe_shared_gate_m1",
        "qwen4_moe_shared_silu_m1",
        "qwen4_hc_silu_m1",
        "qwen4_hc_up_m1",
        "qwen4_gdn_in_m1",
        "qwen4_gdn_norm_gate_m1",
        "qwen4_gdn_prepare_m1",
        "qwen4_hc_silu_up_m1",
        "qwen4_gdn_conv_silu_l2_m1",
        "qwen4_gdn_silu_l2_m1",
        "qwen4_hc_inject_m1",
        "qwen4_hc_norm_m1",
        "qwen4_hc_gather_m1",
        "qwen4_moe_reduce_m1",
        "qwen4_moe_top8_m1",
        "r23_qwen4_moe_top8_addr",
        "qwen4_qsa_unmask_m1",
        "qwen4_sdpa_m1_tp2",
        "qwen4_sdpa_m1_split",
        "qwen4_sdpa_m1_merge",
        "qwen4_vocab_reduce16_m1",
        "qwen4_grouped_w4a16_m1_down",
        "r22_qwen4_z8_down",
        "r22_qwen4_z8_gate_up",
        "qwen4_hc_w4a16_m1_gate4",
        "qwen4_hc_blend_m1",
    };
    return optional.count(name) != 0;
}

// Recorded reason for every declared kernel that is ABSENT from the current ref
// pair. The loader cannot tell from a name alone whether a missing payload is on
// its way, was evaluated upstream and turned down, or was never published at all
// — and until this table existed it did not have to, because the mixed set
// skipped every miss without a word. Each absence that is expected is written
// down here with the upstream source that explains it, so the question gets
// asked once instead of never.
//
// `kRejected` is asserted in reverse. These payloads exist upstream only under
// rhino-ops `experiments/`, which that repository's README keeps outside build
// discovery: "unselected candidates cannot become cold runtime capabilities
// merely by being archived here". So their absence is the expected state, and
// their *presence* would mean a turned-down experiment is about to serve as a
// default route — initialization stops instead.
struct DeclaredKernelIntent {
    const char* name;
    KernelCache::KernelIntent intent;
    const char* upstream;
};

// Paths below are relative to `rpu_backend/ddr_expansion_ops/` on rhino-ops
// `feat/ddr-expansion-ops`, the branch that owns the complete expansion
// library. Verified against that branch on 2026-10-26: every name carrying one
// of the four `kExperiments*` reasons resolves under `experiments/` only and
// appears in no `asm/` package.
static constexpr const char* kExperimentsWallBase =
    "rhino-ops experiments/backend_operators_20261004/sources/scripts/ops/"
    "wall_base/asm: evaluated, not promoted to asm/";
static constexpr const char* kExperimentsHyvla =
    "rhino-ops experiments/hyvla_20260930/sources/*/asm: evaluated, not among "
    "the 24 promoted to asm/hyvla_20260930/";
static constexpr const char* kExperimentsPi05 =
    "rhino-ops experiments/pi05_*: evaluated, not promoted to asm/";
static constexpr const char* kExperimentsG05 =
    "rhino-ops experiments/backend_operators_20261004/sources/scripts/ops/"
    "g05_*: evaluated, not promoted to asm/";
// The selected migration source package places this closure under the normal
// expansion asm/ build discovery. Seven payloads back selected Wall model
// physical descriptors; seven retain the cold capability dependency chain.
// Their availability remains optional per exact profile. Other archived
// candidates keep kRejected; this is not a blanket experiment opt-in.
static constexpr const char* kSelectedWallClosure =
    "rhino-ops rpu_backend/ddr_expansion_ops/asm/wall_independent_20261021/: "
    "selected Wall route or required cold capability dependency";
// Preserve the existing GU4/GU8 public option. This source is staged in the
// complete migration package, but its exact caller/model and matched performance
// validation remain separate release obligations; availability is not certification.
static constexpr const char* kSelectedHyvlaResidentScales =
    "rhino-ops rpu_backend/ddr_expansion_ops/asm/hyvla_20260930/: "
    "existing GU4/GU8 resident-scale option; validation tracked separately";
// Fixed operator sources are bound by dependency_manifest.v1.json. Keep the
// optional capability contract: selecting W8A8 still validates every payload
// before installation, while other precisions keep their existing admission.
static constexpr const char* kPublishedW8A8Main =
    "rhino-ops main refs/tags/rpubackend-w8a8-main-20261113: "
    "asm/parallel_linear/w8a8_acc32/";
static constexpr const char* kPublishedW8A8Expansion =
    "rhino-ops feat/ddr-expansion-ops refs/tags/rpubackend-w8a8-expansion-20261113: "
    "rpu_backend/ddr_expansion_ops/asm/; complete library";
static constexpr const char* kQwenProducerSourceCandidate =
    "rhino-ops source candidate 10658ca147e35378458d8914bcf80b9dc71af6a3 "
    "(expansion draft); complete expansion library; canonical publication pending";
static constexpr DeclaredKernelIntent kDeclaredKernelIntents[] = {
#define RPU_W8A8_CANDIDATE(id, name, ordinal, m, n, k, local_k, flags) \
    {name, KernelCache::KernelIntent::kOptional, kPublishedW8A8Main},
#include "rpu_linear_w8a8_candidates.inc"
#undef RPU_W8A8_CANDIDATE
    {"dynamic_quantize_w8a8", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"layer_norm_quantize_w8a8_h1152", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"gelu_tanh_quantize_w8a8_h544", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"pi05_vision_owner_layernorm_quantize_w8a8_m512n1152", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"pi05_vision_owner_layernorm_quantize_w8a8_m768n1152", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"rms_norm_quantize_w8a8_h5120_m128", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"rms_norm_quantize_w8a8_h5120_m192", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"rms_norm_quantize_w8a8_h5120_m256", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"rms_norm_quantize_w8a8_h4096_m128", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"rms_norm_quantize_w8a8_h4096_m256", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"rms_norm_quantize_w8a8_h2560_m256", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"mul_quantize_w8a8_h1536_m128", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"mul_quantize_w8a8_h1536_m256", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"vl2_rms_quantize_h2048_m512", KernelCache::KernelIntent::kOptional, "Exact H2048/I6144 fused M512 MLP producer"},
    {"vl2_swiglu_quantize_h768_m512", KernelCache::KernelIntent::kOptional, "Exact H2048/I6144 fused M512 MLP producer"},
    {"qwen3_rms_quantize_h1024_m512", KernelCache::KernelIntent::kOptional, "Exact H1024/I3072 fused M512 MLP producer"},
    {"qwen3_swiglu_quantize_h384_m512", KernelCache::KernelIntent::kOptional, "Exact H1024/I3072 fused M512 MLP producer"},
    {"qwen06_w8a8_res_m64n64k1024_lk1024_single", KernelCache::KernelIntent::kOptional, "Resident Qwen3-0.6B MLP projection"},
    {"qwen06_w8a8_res_m272n64k384_lk384_single", KernelCache::KernelIntent::kOptional, "Resident Qwen3-0.6B MLP projection"},
    {"qwen06_w8a8_res_m96n64k1024_lk1024_single", KernelCache::KernelIntent::kOptional, "Resident Qwen3-0.6B MLP projection"},
    {"qwen06_w8a8_res_m208n96k384_lk384_single", KernelCache::KernelIntent::kOptional, "Resident Qwen3-0.6B MLP projection"},
    {"qwen35_swiglu_quantize_h448_m512", KernelCache::KernelIntent::kOptional, "Fused Qwen3.5-0.8B H448 SwiGLU and row quantization"},
    {"rms_norm_quantize_w8a8_h2560_m128", KernelCache::KernelIntent::kOptional, "Fused Qwen3.5-4B RMSNorm and row quantization"},
    {"rms_norm_quantize_w8a8_h2560_m384", KernelCache::KernelIntent::kOptional, "Fused Qwen3.5-4B RMSNorm and row quantization"},
    {"qwen35_swiglu_quantize_h1152_m128", KernelCache::KernelIntent::kOptional, "Fused Qwen3.5-4B SwiGLU and row quantization"},
    {"qwen35_swiglu_quantize_h1152_m384", KernelCache::KernelIntent::kOptional, "Fused Qwen3.5-4B SwiGLU and row quantization"},
    {"qwen35_4b_w8a8_res_m192n32k320_lk2560", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B resident W8A8 MLP projection"},
    {"qwen35_4b_w8a8_res_m64n64k320_lk2560", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B resident W8A8 MLP projection"},
    {"qwen35_4b_w8a8_res_m192n64k384_lk1152", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B resident W8A8 MLP projection"},
    {"qwen35_4b_w8a8_res_m64n96k768_lk1152", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B resident W8A8 MLP projection"},
    {"rms_norm_quantize_w8a8_h2560_m512", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B M512 RMSNorm and row quantization"},
    {"qwen35_swiglu_quantize_h1152_m512", KernelCache::KernelIntent::kOptional, "Qwen3.5-4B M512 SwiGLU and row quantization"},
    {"qwen35_rms_quantize_h4096_m256", KernelCache::KernelIntent::kOptional, "9B M256 RMSNorm and row quantization"},
    {"qwen35_swiglu_quantize_h1536_m256", KernelCache::KernelIntent::kOptional, "9B M256 SwiGLU and row quantization"},
    {"llama32_swiglu_quant_h1024_m256", KernelCache::KernelIntent::kOptional, "Llama 3.2 1B M256 SwiGLU and row quantization"},
    {"qwen35_9b_w8a8_res_m64n96k384_lk1536", KernelCache::KernelIntent::kOptional, "9B M256 resident Down projection"},
    {"qwen35_9b_w8a8_res_m128n32k384_lk4096", KernelCache::KernelIntent::kOptional, "9B M128 resident Gate/Up projection"},
    {"qwen35_9b_w8a8_res_m96n80k384_lk1536", KernelCache::KernelIntent::kOptional, "9B M128 resident Down projection"},
    {"qwen35_rms_quantize_h4096_m320", KernelCache::KernelIntent::kOptional, "9B M320 fused activation quantization"},
    {"qwen35_swiglu_quantize_h1536_m320", KernelCache::KernelIntent::kOptional, "9B M320 fused activation quantization"},
    {"qwen35_rms_quantize_h4096_m128", KernelCache::KernelIntent::kOptional, "9B M128 fused activation quantization"},
    {"qwen35_swiglu_quantize_h1536_m128", KernelCache::KernelIntent::kOptional, "9B M128 fused activation quantization"},
    {"qwen35_rms_quantize_h5120_m128", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"qwen35_swiglu_quantize_h2176_m128", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"qwen35_rms_quantize_h5120_m192", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"qwen35_swiglu_quantize_h2176_m192", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"q35_27b_res_m64n32k448_lk5120", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"q35_27b_res_m128n48k512_lk2176", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"q35_27b_res_m64n32k384_lk5120", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"q35_27b_res_m192n48k256_lk2176", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"qwen35_rms_quantize_h5120_m256", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"qwen35_swiglu_quantize_h2176_m256", KernelCache::KernelIntent::kOptional, "27B bounded prefill MLP"},
    {"q3527_paced_owner_m256h5120", KernelCache::KernelIntent::kOptional, "27B C256 intermediate-layer residual owner rows"},
    {"q3527_gdn_head_bias_or_scale", KernelCache::KernelIntent::kOptional, "27B C256 direct FP16 GDN arithmetic"},
    {"q3527_gdn_decay_sub", KernelCache::KernelIntent::kOptional, "27B C256 direct FP16 GDN arithmetic"},
    {"q3527_gdn_state_scale", KernelCache::KernelIntent::kOptional, "27B C256 direct FP16 GDN arithmetic"},
    {"mul_quantize_w8a8_h1216_m256", KernelCache::KernelIntent::kOptional,
     kQwenProducerSourceCandidate},
    {"mul_quantize_w8a8_h2176_m128", KernelCache::KernelIntent::kOptional,
     "rhino-ops 9f85d1d6: rpu_backend/ddr_expansion_ops/rasm/mul_quantize_w8a8/"},
    {"mul_quantize_w8a8_h3200_m128", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"mul_quantize_w8a8_h3200_m192", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"qwen3_up_mul_w8a16_m320n112k128", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"qwen3_up_mul_w8a8_m272n64k384", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    {"qwen3_up_mul_w8a8_m512n64k128", KernelCache::KernelIntent::kOptional,
     kPublishedW8A8Expansion},
    // Wall-OSS base candidates (KERNEL_LIST optional role).
    {"wall_base_nvfp4_down_ring_norm_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_gate_up_parallel_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_gate_up_parallel_silu_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_gate_up_shared_silu_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_kv_parallel_bias_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_o_ring_norm_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_qkv_bias_barrier_n32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_qkv_bias_barrier_n64", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_qkv_bias_rope_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_nvfp4_qkv_parallel_bias_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_partial_mrope_qk_h32", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_prefill_gate_up_shared_a_m384n48k128", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_prefill_gate_up_shared_silu_fp16_m320n80k128", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_prefill_gate_up_shared_silu_m384n48k128", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_prefill_gate_up_shared_silu_noup_m384n48k128", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_prefill_o_owner_ring_norm_m224_h2048", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_vision_down_owner_ring_norm_m672_h1280", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_vision_owner_ring_norm_m672_h1280", KernelCache::KernelIntent::kRejected, kExperimentsWallBase},
    {"wall_base_vision_qk_rope_2d_spm_m672_m324", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    {"wall_base_vision_ragged_sdpa_b1_s324_s336_h16d80", KernelCache::KernelIntent::kOptional, kSelectedWallClosure},
    // HyVLA candidates (mixed soft-load role).
    {"hyvla_expert_down_nextnorm_nvfp4_s51_n128", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_down_nextnorm_nvfp4_s51_overlap", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_down_nvfp4_s51_n128", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_gateup_w8_s51_m512n48k128", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_o_resident_w8_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_o_ring_postnorm_nvfp4_s51_n128_overlap", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_o_ring_postnorm_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_q_nvfp4_s51_n32", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_q_nvfp4_s51_overlap", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_sdpa_k128_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_sdpa_m16_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_expert_xor3_norm_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_nvfp4_gateup_swiglu_input_reuse_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_nvfp4_gateup_swiglu_s51_overlap", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_nvfp4_resident_scales_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_nvfp4_resident_scales_swiglu_s51", KernelCache::KernelIntent::kOptional, kSelectedHyvlaResidentScales},
    {"hyvla_nvfp4_resident_swiglu_s51_overlap", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_vlm_gateup_swiglu_w8_s240", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    {"hyvla_w8_resident_swiglu_s51", KernelCache::KernelIntent::kRejected, kExperimentsHyvla},
    // Pi0.5 and G05 candidates (mixed soft-load role).
    {"pi05_denoise_gateup_resident_w8a16_m512n48k128", KernelCache::KernelIntent::kRejected, kExperimentsPi05},
    {"pi05_denoise_q_pair16_rope_m50n256k1024", KernelCache::KernelIntent::kRejected, kExperimentsPi05},
    {"pi05_prefill_qkv_weight_outer_w8a16_c400x2_m128n64k128", KernelCache::KernelIntent::kRejected, kExperimentsPi05},
    {"pi05_vision_fc_weight_outer_w8a16_m768n80k128", KernelCache::KernelIntent::kRejected, kExperimentsPi05},
    {"g05_o_resident_w8a16_acc16_m32n1024k256_n128", KernelCache::KernelIntent::kRejected, kExperimentsG05},
    {"gdn_chunk_fused_g1", KernelCache::KernelIntent::kOptional, "Unified operator library: opt-in Forge GDN chunk prefill"},
    {"gdn_chunk_pingpong_g2", KernelCache::KernelIntent::kOptional, "Unified operator library: opt-in Forge GDN chunk prefill"},
    {"gdn_recurrent_fused_g1", KernelCache::KernelIntent::kOptional, "Unified operator library: opt-in Forge GDN recurrent step"},
    {"gdn_recurrent_pingpong_g2", KernelCache::KernelIntent::kOptional, "Unified operator library: opt-in Forge GDN recurrent step"},
    {"sdpa_flash_online_shd_g1", KernelCache::KernelIntent::kOptional, "Unified operator library: opt-in Forge SHD online attention"},
#define RPU_QWEN4_GRAPH_PROGRAM(name) {name, KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 text"},
#include "qwen4_graph_programs.inc"
#undef RPU_QWEN4_GRAPH_PROGRAM
    {"qwen4_grouped_w4a16_m1_gate_up", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 sorted expert IDs"},
    {"qwen4_qsa_top512_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA Top512"},
    {"r23_qsa_restore_groups", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r24_qsa_read_packed_k", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r26_qsa_read_four", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_qsa_payload", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_qsa_slots", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_qsa_dual", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_moe_owner", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_hc_send8", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_blend_pair", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_gate_direct", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_gdn_thin", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_w8_wide", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_qkv_ahead", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_index_wide", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_import_k", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_import_v", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_pool_q", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_norm_all", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_gated", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_scores", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_query", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_fold_pull", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_down_n64", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_route_inline", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_rotate_route", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r27_qsa_direct_v", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r24_qsa_exchange_v64", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"peer_q", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"peer_qk", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"peer_pv", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r23_qsa_local_tags", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r22_qsa_lookup_slots", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r22_qsa_make_slots", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"qwen4_qsa_m1_qk_center64", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA centered QK"},
    {"qwen4_qsa_m1_softmax_split", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA split softmax"},
    {"qwen4_qsa_m1_pv_acc32", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA FP32 accumulation PV"},
    {"qwen4_gather_tp8_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 TP8 gather"},
    {"qwen4_moe_shared_gate_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 MoE shared expert gate"},
    {"qwen4_moe_shared_silu_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 MoE shared expert gather and SiLU product"},
    {"qwen4_hc_silu_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC projection gate and SiLU"},
    {"qwen4_hc_up_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC up projection"},
    {"qwen4_gdn_in_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 GDN input projection"},
    {"qwen4_gdn_norm_gate_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 GDN RMSNorm and sigmoid gate"},
    {"qwen4_gdn_prepare_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 GDN gate preparation and QK splats"},
    {"qwen4_hc_silu_up_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC peer gather, SiLU and up projection"},
    {"qwen4_gdn_conv_silu_l2_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 GDN convolution, SiLU and QK normalization"},
    {"qwen4_gdn_silu_l2_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 GDN SiLU and QK normalization"},
    {"qwen4_hc_inject_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 sharded HC residual injection"},
    {"qwen4_hc_norm_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC stream RMSNorm"},
    {"qwen4_hc_gather_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC stream gather"},
    {"qwen4_moe_reduce_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 normalized expert reduction"},
    {"qwen4_moe_top8_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 sorted top eight experts"},
    {"r23_qwen4_moe_top8_addr", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 register-addressed top eight experts"},
    {"qwen4_qsa_unmask_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA group writes"},
    {"qwen4_sdpa_m1_tp2", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA two readers"},
    {"qwen4_sdpa_m1_split", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA split"},
    {"qwen4_sdpa_m1_merge", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 QSA merge"},
    {"qwen4_hc_w4a16_m1_gate4", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC four gate channels"},
    {"qwen4_hc_blend_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 HC four-stream blend"},
    {"qwen4_vocab_reduce16_m1", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 vocabulary candidate reduction"},
    {"qwen4_grouped_w4a16_m1_down", KernelCache::KernelIntent::kOptional, "Unified operator library: Qwen4 M1 sorted expert IDs"},
    {"r22_qwen4_z8_down", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    {"r22_qwen4_z8_gate_up", KernelCache::KernelIntent::kOptional, "Qwen4 M1 private operator"},
    // `lingbot2_prefill_qk_norm_rope_m224` and
    // `w8a16_row_weight_reuse_m352n80k256` were both published to
    // `feat/ddr-expansion-ops` on 2026-10-26 and resolve from the expansion ref
    // the dependency manifest now pins, so they take the ordinary optional
    // default here instead of a recorded absence reason. The three Pi0.5
    // action-horizon-10 payloads under `rasm/pi05_h10/`
    // (`pi05_all_reduce_residual_xor3_m10n1024`,
    // `pi05_xor3_gated_residual_m10n1024` and
    // `pi05_denoise_kv1_direct_cache_m10d256p16`) were published there on
    // 2026-10-30 and resolve the same way, as does the double-buffered
    // `pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db` under
    // `rasm/pi05_nvfp4_geglu_db/` and
    // `parallel_linear_wnvfp4a16_acc16_m64n64k128_db` under
    // `rasm/pi05_nvfp4_linear_db/`, and the three split-KV attention payloads
    // under `rasm/pi05_split_kv_attn/` (`pi05_split_kv_pack_q`,
    // `pi05_flash_attn_split_kv_dp` and `pi05_split_kv_merge`), the
    // low-barrier `pi05_ring_gated_residual_lb_m10n1024` under
    // `rasm/pi05_ring_gated_residual_lb/`, the exact-M50
    // `pi05_adarms_norm_shift_h1024_m50_warp8` under
    // `rasm/pi05_adarms_norm_shift/`, the tile-contiguous-scale
    // `parallel_linear_wnvfp4a16_acc16_m64n64k128_db_tscale` and
    // `pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_tscale` under
    // `rasm/pi05_nvfp4_linear_db_tscale/` and `rasm/pi05_nvfp4_geglu_db_tscale/`,
    // the double-buffered `pi_kv_owner_w8a16_acc16_m64n32k128_db`
    // under `rasm/pi05_kv1_pair_owner_db/`, the load-overlapped
    // `pi05_denoise_kv1_direct_cache_m64d256_overlap` under
    // `rasm/pi05_kv1_direct_cache_overlap/`, the RoPE-folded
    // `pi05_split_kv_pack_q_rope_g4d256` under `rasm/pi05_split_kv_rope_pack/`,
    // the SPM-share `pi05_flash_attn_split_kv_spm_dp` under
    // `rasm/pi05_split_kv_attn_spm/`, the SPM-scale
    // `parallel_linear_wnvfp4a16_acc16_m64n64k128_db_sspm` and
    // `pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_sspm` under
    // `rasm/pi05_nvfp4_linear_db_sspm/` and `rasm/pi05_nvfp4_geglu_db_sspm/`,
    // the Q + KV1 pair owner `pi05_denoise_q_kv1_pair_owner_m64_db_sspm`
    // under `rasm/pi05_q_kv1_pair_sspm/`, the slot-rotated
    // `pi05_flash_attn_split_kv_dp_rot` and `pi05_flash_attn_split_kv_spm_dp_rot`
    // under `rasm/pi05_split_kv_attn_rot/`, their writer
    // `pi05_denoise_kv1_direct_cache_m64d256_rot` under
    // `rasm/pi05_kv1_direct_cache_rot/`, and the whole-row-shard M50
    // continuations `pi05_xor3_gated_adarms_m50n1024` and
    // `pi05_xor3_gated_rows_m50n1024` under `rasm/pi05_xor3_gated_adarms/`,
    // the rotated-load `pi05_split_kv_merge_rot` under
    // `rasm/pi05_split_kv_merge_rot/`, and the direct cache + query RoPE pack
    // `pi05_denoise_kv1_direct_cache_rot_q_rope_pack_m64` under
    // `rasm/pi05_kv1_cache_q_rope_pack/`, and the two-rows-per-block
    // `pi05_adarms_norm_shift_h1024_row_pair` under
    // `rasm/pi05_adarms_norm_shift/`, the overlapped
    // `pi05_split_kv_merge_rot_ov` under `rasm/pi05_split_kv_merge_rot_ov/`,
    // the two-peer `pi05_xor3_gated_adarms_twopeer_m50n1024` under
    // `rasm/pi05_xor3_gated_adarms_twopeer/`, the norm + GeGLU
    // `pi05_denoise_adarms_gate_up_geglu_nvfp4_acc16_m16n64k128_db_sspm` under
    // `rasm/pi05_adarms_geglu_nvfp4_db_sspm/`, the Gate/Up split siblings
    // `pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_sspm_split` and
    // `pi05_denoise_adarms_gate_up_geglu_nvfp4_acc16_m16n64k128_db_sspm_split`
    // under `rasm/pi05_nvfp4_geglu_db_sspm_split/`, the merge + O linears
    // `pi05_split_kv_merge_o_nvfp4_acc16_m64n64k128_db_sspm` and
    // `pi05_split_kv_merge_rot_ov_o_nvfp4_acc16_m64n64k128_db_sspm` under
    // `rasm/pi05_split_kv_merge_o_sspm/`, the SPM-RoPE direct cache + pack
    // `pi05_denoise_kv1_direct_cache_rot_q_rope_pack_spm_rope_m64` under
    // `rasm/pi05_kv1_cache_q_rope_pack/`, the late-V SPM-share attention
    // `pi05_flash_attn_split_kv_spm_dp_late_v` and
    // `pi05_flash_attn_split_kv_spm_dp_rot_late_v` under
    // `rasm/pi05_split_kv_attn_spm_late_v/`, the one-warp
    // `pi05_xor3_gated_adarms_onewarp_m50n1024` under
    // `rasm/pi05_xor3_gated_adarms_onewarp/`, and the SPM-resident-Q pair owner
    // `pi05_denoise_q_kv1_pair_owner_m64_db_wspm` under
    // `rasm/pi05_q_kv1_pair_wspm/`.
    // The six `qwen35_vla_*` payloads (mixed soft-load role) were published to
    // `feat/ddr-expansion-ops` on 2026-10-30 and resolve from the expansion ref
    // the dependency manifest now pins, so they take the ordinary optional
    // default here instead of a recorded absence reason. Each route stays opt-in
    // and keeps its original calls when the payload is absent.
    };

static const DeclaredKernelIntent* declared_kernel_intent(const std::string& name) {
    for (const auto& entry : kDeclaredKernelIntents) {
        if (name == entry.name) return &entry;
    }
    return nullptr;
}

// Set of kernel names present in a sealed .ref snapshot, validated against its
// paired rhinoforge-kernels-v2 sidecar (`<path>.kernels`, binding asset-size and
// asset-sha256 to the memfd-sealed image with zero disk TOCTOU). Used to probe
// optional kernels before create_with_binary_file, which aborts on a miss.
const std::unordered_set<std::string>& KernelCache::ref_kernel_names(const std::string& lib_path) {
    const auto snapshot = oplib_snapshot(lib_path);
    std::string digest;
    {
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        auto found = oplib_symbols_.find(lib_path);
        if (found != oplib_symbols_.end()) return found->second;
        digest = oplib_sha256_.at(lib_path);
    }
    auto names = rpu_kernel_manifest::load_from_text_or_path(
        std::filesystem::path(lib_path + ".kernels"), snapshot->size(), digest);
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    return oplib_symbols_.emplace(lib_path, std::move(names)).first->second;
}

static std::string canonical_payload_path(const std::string& path) {
    std::error_code error;
    const auto canonical = std::filesystem::canonical(path, error);
    TORCH_CHECK(
        !error, "cannot canonicalize runtime payload '", path,
        "': ", error.message());
    return canonical.string();
}

static const std::string& FROZEN_KERNEL_LIB_PATH() {
    static const std::string path = canonical_payload_path(KERNEL_LIB_PATH());
    return path;
}

// The one publication of cold payload availability from a per-ID table.
static void publish_payload_availability(
    KernelPayloadAvailability& payload_availability_,
    const std::bitset<static_cast<size_t>(KernelId::_COUNT)>& available) {
    KernelPayloadAvailability::ExtendedPayloads pi05_extended_payloads;
    const size_t extended_begin = KernelPayloadAvailability::kExtendedBegin;
    for (size_t i = extended_begin; i < static_cast<size_t>(KernelId::_COUNT); ++i) {
        if (available[i]) pi05_extended_payloads.set(i - extended_begin);
    }
    payload_availability_.publish(
        available[static_cast<size_t>(KernelId::RMS_NORM_SPM_V16)],
        available[static_cast<size_t>(KernelId::RMS_NORM_SPM_V32)],
        false,
        available[static_cast<size_t>(
            KernelId::PI05_VISION_OWNER_REDUCE_LAYERNORM_M768N1152)],
        available[static_cast<size_t>(
            KernelId::PI05_VISION_XOR3_COMPACT_RESIDUAL_RAW_FULL_M768N1152)],
        false,
        pi05_extended_payloads,
        available[static_cast<size_t>(KernelId::QWEN3VL_GATEUP_SWIGLU_GEMV)],
        available[static_cast<size_t>(KernelId::QWEN3VL_QK_NORM_MROPE_D128)],
        available[static_cast<size_t>(KernelId::QWEN3VL_QK_NORM_MROPE_KV_INSERT_D128)],
        available[static_cast<size_t>(KernelId::QWEN3VL_O_RING_NORM_M1_H2560_W8)],
        available[static_cast<size_t>(KernelId::RMS_NORM_NEWTON_SPM)],
        available[static_cast<size_t>(KernelId::RMS_NORM_SPM_NEWTON_V16)],
        available[static_cast<size_t>(KernelId::RMS_NORM_SPM_NEWTON_V32)],
        false,
        available[static_cast<size_t>(KernelId::PI05_ADARMS_NORM_SHIFT_H1024)],
        available[static_cast<size_t>(KernelId::PI05_GATED_RESIDUAL_H1024)],
        available[static_cast<size_t>(KernelId::PARALLEL_LINEAR_NVFP4_V2_M320N64)],
        available[static_cast<size_t>(KernelId::PARALLEL_LINEAR_NVFP4_V2_M384N48)],
        available[static_cast<size_t>(KernelId::QWEN3VL_SILU_MUL_EXACT_STRIDED)]);
}

std::shared_ptr<OplibSnapshot> KernelCache::oplib_snapshot(const std::string& path) {
    {
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        auto found = oplib_snapshots_.find(path);
        if (found != oplib_snapshots_.end()) return found->second;
    }
    std::string sealed_bytes;
    auto snapshot = std::make_shared<OplibSnapshot>(path, &sealed_bytes);
    // Hash the sealed image consumed by Program_t outside loaded_oplib_paths_mutex_,
    // never the mutable role path.
    const auto digest = rpu_payload_identity::sha256(sealed_bytes);
    const bool digest_certified =
        (digest == rpu_oplib_identity::kPublishedOplibSha256);
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    auto existing = oplib_snapshots_.find(path);
    if (existing != oplib_snapshots_.end()) {
        return existing->second;
    }
    TORCH_CHECK(
        digest_certified,
        "uncertified op-library payload '", path, "' (sha256=", digest,
        ", expected=", rpu_oplib_identity::kPublishedOplibSha256,
        "); payload must match the published qwen4-runtime-dependencies.json digest");
    const auto inserted = oplib_snapshots_.emplace(path, snapshot);
    try {
        oplib_sha256_.emplace(path, digest);
    } catch (...) {
        oplib_snapshots_.erase(inserted.first);
        throw;
    }
    return snapshot;
}

CachedKernel KernelCache::load_kernel_from_oplib(
    const std::string& path, const std::string& kernel_name) {
    // Callers pass the frozen canonical role path. Never resolve it afresh:
    // replacement/deletion must not change which snapshot a later Program uses.
    const auto snapshot = oplib_snapshot(path);
    CachedKernel cached;
    cached.program = std::make_unique<::rhino_lkn::Program_t>();
    const int32_t rc = cached.program->create_with_binary_file(
        snapshot->path(), kernel_name.c_str());
    TORCH_CHECK(
        rc == 0, "failed to load kernel '", kernel_name, "' from '",
        path, "': rc=", rc);
    cached.kernel = std::make_unique<::rhino_lkn::Kernel_t>(
        *cached.program, kernel_name.c_str());
    {
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        cached.graph_snapshot_contracts =
            rpu_graph_program_contracts::audited_contracts(
                oplib_sha256_.at(path), kernel_name);
        loaded_oplib_paths_.insert(path);
    }
    return cached;
}

std::vector<std::string> KernelCache::loaded_oplib_paths() const {
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    return {loaded_oplib_paths_.begin(), loaded_oplib_paths_.end()};
}

std::vector<std::pair<std::string, std::string>> KernelCache::loaded_oplib_bytes() const {
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    TORCH_CHECK(initialized_, "runtime oplib identity requires completed kernel initialization");
    std::vector<std::pair<std::string, std::string>> result;
    for (const auto& path : loaded_oplib_paths_) {
        result.emplace_back(path, oplib_snapshots_.at(path)->bytes());
    }
    return result;
}

std::vector<std::pair<std::string, std::string>> KernelCache::loaded_oplib_role_digests() const {
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    TORCH_CHECK(initialized_, "runtime oplib identity requires completed kernel initialization");
    return {
        {"oplib", oplib_sha256_.at(FROZEN_KERNEL_LIB_PATH())},
    };
}

std::string KernelCache::active_oplib_sha256() {
    const std::string& frozen_path = FROZEN_KERNEL_LIB_PATH();
    for (;;) {
        (void)oplib_snapshot(frozen_path);
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        const auto found = oplib_sha256_.find(frozen_path);
        if (found != oplib_sha256_.end()) {
            return found->second;
        }
    }
}

bool KernelCache::has_uncertified_oplib() const {
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    return has_uncertified_oplib_;
}

std::vector<KernelCache::KernelResolution> KernelCache::kernel_resolution() const {
    std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
    TORCH_CHECK(initialized_,
                "kernel resolution requires completed kernel initialization");
    return kernel_resolution_;
}

uint32_t KernelCache::graph_snapshot_program_contracts(
    const std::string& kernel_name) const {
    const auto contracts = std::atomic_load_explicit(
        &graph_snapshot_contracts_, std::memory_order_acquire);
    if (!contracts) return 0;
    const auto found = contracts->find(kernel_name);
    return found == contracts->end() ? 0 : found->second;
}

std::shared_ptr<const std::unordered_map<std::string, uint32_t>>
KernelCache::graph_snapshot_contracts_snapshot() const {
    auto result = std::make_shared<std::unordered_map<std::string, uint32_t>>();
    // A staged kernel's contracts are those its load will compute.
    for (const auto& item : deferred_payloads_) {
        if (item.second.graph_snapshot_contracts) {
            result->emplace(item.first, item.second.graph_snapshot_contracts);
        }
    }
    for (const auto& item : kernels_) {
        if (item.second.program && item.second.kernel && item.second.graph_snapshot_contracts) {
            (*result)[item.first] = item.second.graph_snapshot_contracts;
        }
    }
    return result;
}

void KernelCache::stage_kernel(
    const std::string& path, const std::string& kernel_name) {
    if (!lazy_) {
        CachedKernel cached = load_kernel_from_oplib(path, kernel_name);
        // Some names are staged by more than one list; the last one wins.
        // Destroy a replaced Kernel before its owning Program.
        kernels_.erase(kernel_name);
        kernels_.emplace(kernel_name, std::move(cached));
        return;
    }
    // Callers have already found the symbol in this role's sealed snapshot,
    // which is the image the deferred Program_t will be created from.
    DeferredPayload deferred{path, 0};
    {
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        deferred.graph_snapshot_contracts =
            rpu_graph_program_contracts::audited_contracts(
                oplib_sha256_.at(path), kernel_name);
        loaded_oplib_paths_.insert(path);
    }
    deferred_payloads_.insert_or_assign(kernel_name, std::move(deferred));
}

CachedKernel* KernelCache::load_deferred_locked(const std::string& kernel_name) {
    const auto deferred = deferred_payloads_.find(kernel_name);
    if (deferred == deferred_payloads_.end()) return nullptr;
    CachedKernel cached;
    try {
        cached = load_kernel_from_oplib(deferred->second.path, kernel_name);
    } catch (const std::exception& e) {
        // Availability already told the planner this payload exists, so a
        // silent fallback here would run a route nobody selected.
        TORCH_CHECK(false,
                    "[KernelCache] kernel '", kernel_name, "' was published as "
                    "available but failed to load from '", deferred->second.path,
                    "' on first use (lazy kernel cache; RPU_LAZY_KERNEL_CACHE=0 "
                    "preloads at import): ", e.what());
    }
    return &kernels_.emplace(kernel_name, std::move(cached)).first->second;
}

void KernelCache::initialize() {
    if (initialized_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> kernels_lock(kernels_mutex_);
    if (initialized_.load(std::memory_order_relaxed)) return;

    if (log_at(3)) {
        std::cout << "[KernelCache] Initializing kernel cache..." << std::endl;
    }
    auto start = std::chrono::high_resolution_clock::now();
    lazy_ = lazy_kernel_cache_requested();

    const std::string& oplib_path = FROZEN_KERNEL_LIB_PATH();
    const auto& oplib_symbols = ref_kernel_names(oplib_path);
    static constexpr const char* kMainRoleCanaries[] = {
        "qwen3_5_rms_norm_gated",
        "qwen3_5_rank1_fma",
        "qwen3_5_mul_reduce_rows",
    };
    for (const char* name : kMainRoleCanaries) {
        TORCH_CHECK(
            oplib_symbols.count(name) != 0,
            "[KernelCache] op-lib canary kernel '", name,
            "' absent from '", oplib_path, "'");
    }

    // Turned-down candidates must stay absent. Their presence would mean a
    // payload the upstream repository kept out of build discovery is about to
    // act as a default route, which no later check would notice.
    for (const auto& entry : kDeclaredKernelIntents) {
        if (entry.intent != KernelCache::KernelIntent::kRejected) continue;
        TORCH_CHECK(
            oplib_symbols.count(entry.name) == 0,
            "[KernelCache] '", entry.name, "' is recorded as an upstream-rejected "
            "candidate (", entry.upstream, ") but the active op-lib '",
            oplib_path, "' ships it. A turned-down experiment must not become "
            "a default route: promote it upstream and update the recorded "
            "intent, or rebuild the ref without it.");
    }

    // Declaration-order resolution, published once initialization settles.
    std::vector<KernelResolution> resolution;
    const auto intent_for = [](const std::string& name, bool optional) {
        if (const auto* entry = declared_kernel_intent(name)) return entry->intent;
        return optional ? KernelCache::KernelIntent::kOptional
                        : KernelCache::KernelIntent::kRequired;
    };

    std::vector<std::string> missing_required;
    for (const auto& [kernel_name, lib_path] : KERNEL_LIST) {
        (void)lib_path;
        const char* role_name = "oplib";
        if (oplib_symbols.count(kernel_name) == 0) {
            // Probe before create_with_binary_file: the SDK aborts on a missing
            // symbol, so required kernels fail through an actionable exception.
            const bool optional = is_optional_kernel(kernel_name);
            const auto intent = intent_for(kernel_name, optional);
            resolution.push_back({kernel_name, role_name, intent, false});
            if (optional) {
                // A payload nobody upstream has evaluated is the one worth
                // raising: it was declared on the expectation of arriving.
                if (intent == KernelCache::KernelIntent::kPending && log_at(2)) {
                    const auto* entry = declared_kernel_intent(kernel_name);
                    std::cerr << "[KernelCache] declared kernel '" << kernel_name
                              << "' absent from its designated " << role_name
                              << " ref and not published upstream ("
                              << (entry != nullptr ? entry->upstream : "no recorded intent")
                              << ") — its gated route falls back" << std::endl;
                } else if (log_at(3)) {
                    std::cout << "[KernelCache] optional kernel '" << kernel_name
                              << "' absent from its designated " << role_name
                              << " ref — skipping (tolerated)" << std::endl;
                }
            } else {
                missing_required.push_back(std::string("oplib:") + kernel_name);
            }
            continue;
        }
        try {
            stage_kernel(oplib_path, kernel_name);
            resolution.push_back(
                {kernel_name, role_name,
                 intent_for(kernel_name, is_optional_kernel(kernel_name)), true});
        } catch (const std::exception& e) {
            resolution.push_back(
                {kernel_name, role_name,
                 intent_for(kernel_name, is_optional_kernel(kernel_name)), false});
            if (log_at(2)) {
                std::cerr << "[KernelCache] Warning: Failed to load kernel '"
                          << kernel_name << "': " << e.what() << std::endl;
            }
            // Probe said the ref ships this symbol but the load still threw ⇒ corrupt
            // or ABI-incompatible ref. A REQUIRED kernel must abort via the same
            // fail-fast as the absent path, not leave a nullptr behind.
            if (!is_optional_kernel(kernel_name)) {
                missing_required.push_back(std::string("oplib:") + kernel_name);
            }
        }
    }

    TORCH_CHECK(missing_required.empty(),
                "[KernelCache] ", missing_required.size(),
                " required kernel(s) absent from designated op-lib ref "
                "(oplib='", oplib_path, "'). First missing: '",
                (missing_required.empty() ? std::string() : missing_required.front()),
                "'. Check the .ref install and RPU_KERNEL_LIB_PATH.");

    // All ordinary, grouped, and Pi/Wall Linear tiles use the unified oplib ABI.
    {
        auto at_names = rpu_pl_tiling::autotile_kernel_names();
        const auto grouped_names = rpu_pl_tiling::grouped_autotile_kernel_names();
        at_names.insert(at_names.end(), grouped_names.begin(), grouped_names.end());
        at_names.insert(at_names.end(), std::begin(rpu_pi_wall::candidate_names),
                        std::end(rpu_pi_wall::candidate_names));
        std::vector<std::string> missing_at;
        for (const auto& kname : at_names) {
            if (!oplib_symbols.count(kname)) {
                missing_at.push_back(std::string("oplib:") + kname);
            }
        }
        // Program_t may terminate the process instead of throwing when a symbol
        // is absent. Inspect the sealed manifest first so an old/wrong artifact
        // fails through a normal, actionable TORCH_CHECK.
        TORCH_CHECK(
            missing_at.empty(),
            "[KernelCache] autotile ref mismatch: ", missing_at.size(), "/",
            at_names.size(), " required tiled linear kernels are absent from "
            "their designated ref (oplib='", oplib_path, "'). First missing: '",
            (missing_at.empty() ? std::string() : missing_at.front()),
            "'. Install the op ref matching the selected runtime profile.");
        int at_loaded = 0;
        for (const auto& kname : at_names) {
            try {
                // Some tiled names are also part of the fixed preload list;
                // stage_kernel() replaces that entry.
                stage_kernel(oplib_path, kname);
                // Generated catalog entries are required in oplib.
                // A fixed preload may mention the same name; publish one final
                // resolution record with the stronger generated-catalog intent.
                resolution.erase(std::remove_if(resolution.begin(), resolution.end(),
                    [&](const KernelResolution& item) { return item.name == kname; }),
                    resolution.end());
                resolution.push_back({kname, "oplib", KernelIntent::kRequired, true});
                ++at_loaded;
            } catch (const std::exception& e) {
                if (log_at(2)) {
                    std::cerr << "[KernelCache] autotile: failed to load '" << kname
                              << "' from " << oplib_path << ": " << e.what() << std::endl;
                }
            }
        }
        TORCH_CHECK(
            at_loaded == static_cast<int>(at_names.size()),
            "[KernelCache] autotile ref mismatch: loaded ", at_loaded, "/",
            at_names.size(), " required tiled linear kernels from designated "
            "ref (oplib='", oplib_path, "'). Install the op ref matching the "
            "selected runtime profile.");
        if (log_at(3)) {
            std::cout << "[KernelCache] autotile: loaded " << at_loaded
                      << "/" << at_names.size()
                      << " tiled linear variants from oplib role"
                      << std::endl;
        }
    }

    // Preload the optional mixed/local-SPM/QKV family from the unified oplib.
    // Missing symbols are tolerated so unrelated installs remain unchanged;
    // an exact-profile caller fails at lookup with a targeted error.
    {
        const std::string& mixed_lib = oplib_path;
        int mixed_loaded = 0;
        static constexpr const char* kMixedNames[] = {
            "llm_all_reduce_residual_bf16_partial_fp16_residual",
            "llm_all_reduce_residual_bf16_partial_fp16_residual_nopace",
            "llm_all_reduce_residual_fp16_partial_bf16_residual",
            "llm_all_reduce_residual_fp16_partial_bf16_residual_nopace",
            "llm_all_reduce_residual_local_spm",
            "vl32_reduce_scatter_residual_local_m128h5120",
            "llm_all_reduce_residual_fp16_partial_bf16_residual_local_spm",
            "llama_rms_norm_bf16in_fp16out",
            "llama_rms_norm_bf16in_fp16out_v16",
            "llama_rms_norm_bf16in_fp16out_v32",
                                    "wall_ring_postnorm_fp16_partial_bf16_residual_m320n2048",
            "wall_ring_postnorm_fp16_partial_bf16_residual_local_inout_m320n2048",
                "wall_down_postnorm_m576_fp16_partial_fp16_residual",
            "wall_down_postnorm_m576_bf16_partial_fp16_residual",
            "wall_down_postnorm_m576_fp16_partial_bf16_residual",
            "llm_fp16_16b_prefill_flash_attn_by_mha_wall_window_b3s576h16d80",
            "wall_ring_postnorm_m576_fp16_partial_fp16_residual_local_inout_xor3",
            "wall_ring_postnorm_m576_bf16_partial_fp16_residual_local_inout_xor3",
            "wall_ring_postnorm_m576_fp16_partial_bf16_residual_local_inout_xor3",
                        "pi05_adarms_norm_shift_h1024",
            "pi05_gated_residual_h1024",
            "pi05_all_reduce_residual_xor3_m768n1152",
            "pi05_all_reduce_residual_xor3_m400n2048",
            "pi05_all_reduce_residual_xor3_m50n1024",
            "pi05_k_rope_insert_m50d256p64",
                "gr00t_ff1_resident_w8a16_v2",
            "gr00t_qkv_multibase_w8a16_v2",
            "gr00t_all_reduce_residual_xor3_m41n1536",
            "g05_linear_fp16_acc32_spm_weight_m304n80k128_v2",
            "g05_kv_owner_fp16_acc32_m32n256k1024_v2",
            "g05_kv_owner_fanout_m32d256",
            "g05_vision_owner_reduce_layernorm_m256n1024",
            "g05_vision_xor3_compact_residual_raw_full_m256n1024",
            "g05_q_gate_fp16_acc32_m32n256k1024_v2",
            "g05_gate_up_fp16_acc32_m32n512k1024_v2",
            "g05_silu_round_mul_m32n512",
            "g05_vision_qkv_fp16_acc32_m256n128k1024_v2",
            "g05_text_gate_up_fp16_acc32_m256n768k2048_v2",
            "g05_gateup_resident_w8a16_acc32_m240n96k128_v2",
            "g05_kv_owner_w8a16_acc32_m32n256k1024_v2",
            "g05_q_gate_w8a16_acc32_m32n256k1024_v2",
            "g05_gate_up_w8a16_acc32_m32n512k1024_v2",
            "g05_vision_qkv_w8a16_acc32_m256n128k1024_v2",
            "g05_text_gate_up_w8a16_acc32_m256n768k2048_v2",
            "g05_qkv_gate_owner_w8a16_acc32_m32n256k1024_v2",
            "g05_k_owner_rms_norm_m32d256",
            "g05_k_owner_partial_mrope_m32d256r64",
            "g05_owner_insert_kcache_multiwarp",
            "g05_owner_insert_kcache_multiwarp_v16",
            "g05_owner_insert_vcache_multiwarp",
            "g05_owner_insert_vcache_multiwarp_v16",
            "g05_gateup_resident_w8a16_acc16_m352n96k128_v2",
            "g05_kv_owner_w8a16_acc16_m32n256k1024_v2",
            "g05_q_gate_w8a16_acc16_m32n256k1024_v2",
            "g05_gate_up_w8a16_acc16_m32n512k1024_v2",
            "g05_vision_qkv_w8a16_acc16_m256n128k1024_v2",
            "g05_text_gate_up_w8a16_acc16_m256n768k2048_v2",
            "g05_qkv_gate_owner_w8a16_acc16_m32n256k1024_v2",
            "g05_sub_gated_residual_h1024",
            "g05_adarms_split_norm_shift_m32h1024",
            "g05_o_resident_w8a16_acc16_m32n1024k256_v2",
            "g05_eltwise_split_sub_gated_residual_m32h1024",
    "g05_o_resident_w8a16_acc16_m32n1024k256_n128",
    "g05_ring_allreduce_split_sub_gated_residual_m32h1024",
    "g05_down_partial672_w8a16_acc16_m32n1024k512_v2",
    "g05_vision_fc2_weight_outer_w8a16_acc16_m768n1024k512_v2",
    "g05_gate_up_paired_nvfp4_acc16_m32n512k1024_n128",
    "g05_o_resident_nvfp4_acc16_m32n1024k256_n80",
    "g05_down_resident_nvfp4_acc16_m32n1024k512_n64",
    "g05_gate_up_swiglu_nvfp4_acc16_m32n512k1024_n128",
    "g05_gate_kv_owner_w8a16_acc16_m32n256k1024_n128_v2",
    "g05_q_norm_partial_rope_m32d256r64_group4",
    "g05_k_owner_norm_partial_rope_m32d256r64_group4",
    "g05_text_ring_owner_rms_m256h2048",
    "g05_owner_insert_kv_cache_m32d256_p0",
    "g05_owner_insert_kv_cache_m32d256_p245",
    "g05_attn_sigmoid_round_mul_m32d256",
    "g05_ring_allreduce_split_residual_norm_shift_m32h1024",
    "g05_gate_up_fp16_acc16_m32n512k1024_v2",
    "g05_text_gate_up_fp16_acc16_m256n768k2048_v2",
    "g05_gate_up_paired_nvfp4_acc32_m32n512k1024_n128",
    "g05_o_resident_nvfp4_acc32_m32n1024k256_n80",
    "g05_down_resident_nvfp4_acc32_m32n1024k512_n64",
    "g05_gate_up_swiglu_nvfp4_acc32_m32n512k1024_n128",
    "hyvla_expert_rmsnorm_v16_bitcopy",
                    "pi05_owner_norm_full_residual_m400n2048",
            "pi05_owner_norm_compact_residual_m400n2048",
            "pi05_xor3_compact_residual_raw_full_m400n2048",

                "pi05_xor3_gated_residual_m50n1024",
            "pi05_denoise_kv1_direct_cache_m50d256p64",
                    "pi05_prefill_kv1_direct_cache_m400d256p400",
            "pi05_denoise_gate_up_geglu_nvfp4_acc32_m320n64k128",
            "pi05_denoise_gate_up_geglu_nvfp4_acc16_m320n64k128",
            "pi05_owner_norm_compact_a8_m400n2048",
                    "pi05_vision_owner_reduce_layernorm_m768n1152",
            "pi05_vision_xor3_compact_residual_raw_full_m768n1152_epoch",
            "pi05_all_reduce_residual_xor3_m10n1024",
            "pi05_xor3_gated_residual_m10n1024",
            "pi05_denoise_kv1_direct_cache_m10d256p16",
            "pi05_split_kv_pack_q",
            "pi05_flash_attn_split_kv_dp",
            "pi05_split_kv_merge",
            "pi05_ring_gated_residual_lb_m10n1024",
            "pi05_adarms_norm_shift_h1024_m50_warp8",
            "pi05_denoise_kv1_direct_cache_m64d256_overlap",
            "pi05_split_kv_pack_q_rope_g4d256",
            "pi05_flash_attn_split_kv_spm_dp",
            "pi05_flash_attn_split_kv_dp_rot",
            "pi05_flash_attn_split_kv_spm_dp_rot",
            "pi05_denoise_kv1_direct_cache_m64d256_rot",
            "pi05_xor3_gated_adarms_m50n1024",
            "pi05_xor3_gated_rows_m50n1024",
            "pi05_split_kv_merge_rot",
            "pi05_denoise_kv1_direct_cache_rot_q_rope_pack_m64",
            "pi05_adarms_norm_shift_h1024_row_pair",
            "pi05_split_kv_merge_rot_ov",
            "pi05_xor3_gated_adarms_twopeer_m50n1024",
            "pi05_denoise_adarms_gate_up_geglu_nvfp4_acc16_m16n64k128_db_sspm",
            "pi05_denoise_gate_up_geglu_nvfp4_acc16_m64n64k128_db_sspm_split",
            "pi05_denoise_adarms_gate_up_geglu_nvfp4_acc16_m16n64k128_db_sspm_split",
            "pi05_split_kv_merge_o_nvfp4_acc16_m64n64k128_db_sspm",
            "pi05_split_kv_merge_rot_ov_o_nvfp4_acc16_m64n64k128_db_sspm",
            "pi05_denoise_kv1_direct_cache_rot_q_rope_pack_spm_rope_m64",
            "pi05_flash_attn_split_kv_spm_dp_late_v",
            "pi05_flash_attn_split_kv_spm_dp_rot_late_v",
            "pi05_xor3_gated_adarms_onewarp_m50n1024",
            "pi05_denoise_q_kv1_pair_owner_m64_db_wspm",
            "pi05_vision_owner_reduce_layernorm_m512n1152",
            "pi05_vision_xor3_compact_residual_raw_full_m512n1152_epoch",
            "pi05_all_reduce_residual_xor3_m512n1152",
            "pi05_all_reduce_residual_xor3_m272n2048",
            "pi05_owner_norm_full_residual_m272n2048",
            "pi05_owner_norm_compact_residual_m272n2048",
            "pi05_xor3_compact_residual_raw_full_m272n2048",
            "pi05_owner_norm_compact_a8_m272n2048",
            "pi05_prefill_kv1_direct_cache_m272d256p272",
                                                                "pi05_all_reduce_residual_xor3_m416n2048",
            "pi05_owner_norm_full_residual_m416n2048",
            "pi05_owner_norm_compact_residual_m416n2048",
            "pi05_xor3_compact_residual_raw_full_m416n2048",
            "pi05_owner_norm_compact_a8_m416n2048",
            "pi05_prefill_kv1_direct_cache_m416d256p416",
                                                "pi05_all_reduce_residual_xor3_m288n2048",
            "pi05_owner_norm_full_residual_m288n2048",
            "pi05_owner_norm_compact_residual_m288n2048",
            "pi05_xor3_compact_residual_raw_full_m288n2048",
            "pi05_owner_norm_compact_a8_m288n2048",
            "pi05_prefill_kv1_direct_cache_m288d256p288",
                                                "pi05_all_reduce_residual_xor3_m448n2048",
            "pi05_all_reduce_residual_xor3_m464n2048",
            "pi05_owner_norm_full_residual_m448n2048",
            "pi05_owner_norm_full_residual_m464n2048",
            "pi05_owner_norm_compact_residual_m448n2048",
            "pi05_owner_norm_compact_residual_m464n2048",
            "pi05_xor3_compact_residual_raw_full_m448n2048",
            "pi05_xor3_compact_residual_raw_full_m464n2048",
            "pi05_owner_norm_compact_a8_m448n2048",
            "pi05_owner_norm_compact_a8_m464n2048",
            "pi05_prefill_kv1_direct_cache_m448d256p448",
            "pi05_prefill_kv1_direct_cache_m464d256p464",
            "pi05_all_reduce_residual_xor3_m480n2048",
            "pi05_owner_norm_full_residual_m480n2048",
            "pi05_owner_norm_compact_residual_m480n2048",
            "pi05_xor3_compact_residual_raw_full_m480n2048",
            "pi05_prefill_kv1_direct_cache_m480d256p480",
                                                                                    "pi05_all_reduce_residual_xor3_m320n2048",
            "pi05_all_reduce_residual_xor3_m336n2048",
            "pi05_owner_norm_full_residual_m320n2048",
            "pi05_owner_norm_full_residual_m336n2048",
            "pi05_owner_norm_compact_residual_m320n2048",
            "pi05_owner_norm_compact_residual_m336n2048",
            "pi05_xor3_compact_residual_raw_full_m320n2048",
            "pi05_xor3_compact_residual_raw_full_m336n2048",
            "pi05_owner_norm_compact_a8_m320n2048",
            "pi05_owner_norm_compact_a8_m336n2048",
            "pi05_prefill_kv1_direct_cache_m320d256p320",
            "pi05_prefill_kv1_direct_cache_m336d256p336",

                                                                "pi05_all_reduce_residual_xor3_m432n2048",
            "pi05_owner_norm_full_residual_m432n2048",
            "pi05_owner_norm_compact_residual_m432n2048",
            "pi05_xor3_compact_residual_raw_full_m432n2048",
            "pi05_owner_norm_compact_a8_m432n2048",
            "pi05_prefill_kv1_direct_cache_m432d256p432",
                                                "pi05_all_reduce_residual_xor3_m304n2048",
            "pi05_owner_norm_full_residual_m304n2048",
            "pi05_owner_norm_compact_residual_m304n2048",
            "pi05_xor3_compact_residual_raw_full_m304n2048",
            "pi05_owner_norm_compact_a8_m304n2048",
            "pi05_prefill_kv1_direct_cache_m304d256p304",
                                                                                                        "wall_action_qkv_fp16_ddr_partial_mrope_v2",
            "wall_action_qkv_fp16_owner_partial_mrope_v2",
            "wall_action_qkv_fp16_compact_partial_mrope_v2",
            "hyvla_expert_o_ring_postnorm_fp16_s51_v2",
            "hyvla_expert_qk_rope_s51",
            "hyvla_expert_qk_rope_norm_s51",
            "hyvla_expert_kv_nvfp4_s51",
            "hyvla_expert_qkv_nvfp4_s51",
            "hyvla_expert_qk_rope_norm_kv_s51",
            "hyvla_nvfp4_resident_swiglu_s51",
            "hyvla_expert_q_nvfp4_s51_n32",
            "hyvla_expert_q_nvfp4_s51_overlap",
            "hyvla_nvfp4_resident_scales_s51",
            "hyvla_nvfp4_resident_scales_swiglu_s51",
            "hyvla_expert_qkv_nvfp4_s51_overlap",
            "hyvla_expert_sdpa_m16_s51",
            "hyvla_expert_o_ring_postnorm_nvfp4_s51_n128_overlap",
            "hyvla_expert_down_nextnorm_nvfp4_s51_overlap",
            "hyvla_nvfp4_gateup_swiglu_s51_overlap",
            "hyvla_nvfp4_resident_swiglu_s51_overlap",
            "hyvla_expert_sdpa_k128_s51",
            "hyvla_vlm_vision_gu176_w8",
            "hyvla_mot_paired_rmsnorm_v32",
            "hyvla_expert_kv_fp16_s51_v2",
            "hyvla_expert_kv_w8_s51_v2",
            "hyvit2_vision_owner_reduce_layernorm_m392n1152",
            "hyvit2_vision_xor3_compact_residual_raw_full_m392n1152",
            "hyvla_expert_gateup_swiglu_w8_v2",
            "hyvla_resident_swiglu_w8_v2",
            "hyvla_expert_o_ring_postnorm_w8_s51_v2",
            "hyvla_expert_o_resident_w8_v2",
            "hyvla_nvfp4_gateup_swiglu_s51",
            "hyvla_nvfp4_gateup_resident_s51",
            "hyvla_expert_o_ring_postnorm_nvfp4_s51",
            "hyvla_expert_o_ring_postnorm_nvfp4_s51_n128",
            "hyvla_nvfp4_gateup_swiglu_input_reuse_s51",
            "hyvla_expert_down_nvfp4_s51_n128",
            "hyvla_expert_down_nextnorm_nvfp4_s51",
            "hyvla_expert_down_nextnorm_nvfp4_s51_n128",
            "hyvla_expert_xor3_norm_s51",
            "hyvla_vlm_gateup_swiglu_w8_s240",
                                        "wall_action_qkv_w8_ddr_partial_mrope_v2",
                "wall_ring_postnorm_pair_fp16_partial_bf16_residual_local_inout_m320x2n2048",

            "wall_action_qkv_w8_compact_partial_mrope_v2",
                    "wall_action_qkv_w8_owner_partial_mrope_v2",
            "kv_owner_fanout_m20",
                "owner_direct_kv_m640",
                                "wall_ring_postnorm_pair_tile40_fp16_partial_bf16_residual_local_inout_m320x2n2048",
            // Qwen3.5-2B VLA exact optional payloads; each route keeps its
            // original calls when its payload is absent.
            "qwen35_vla_gate_up_acc32_spm_weight_m304n80k128",
            "qwen35_vla_ring_gated_residual_m32h1024",
            "qwen35_vla_ring_3xm196h1024",
            "qwen35_vla_ring_owner_rms_m384h2048",
            "qwen35_vla_gdn_last_sub_exp_h2c64",
            "qwen35_vla_gdn_state_scale_h2d128",
            "qwen35_vla_gdn_chunk_step_h2c64d128",
            "qwen35_vla_action_identity_h1024",
            "qwen35_vla_gdn_prep_c64d128",
            "qwen35_vla_gdn_heads_c64d128",
            "qwen35_vla_gdn_gate_c64",
            "qwen35_vla_gdn_gated_norm_c64d128",
            "qwen35_vla_ring_gated_norm_shift_m32h1024",
            "qwen35_vla_ring_gated_identity_m32h1024",
            "qwen35_vla_action_qk_norm_rope_m32d256r64",
            "qwen35_vla_action_kv_insert_m32d256",
            "qwen35_vla_gate_up_swiglu_acc32_m32n96k256",
            "qwen35_vla_gate_up_swiglu_acc32_spm_weight_m32n96k128",
            "qwen35_vla_gate_up_swiglu_m400n96k128",
        };
        if (access(mixed_lib.c_str(), F_OK) == 0) {
            const auto& mixed_symbols = oplib_symbols;
            for (const char* name : kMixedNames) {
                const std::string kname(name);
                if (mixed_symbols.count(kname) == 0) {
                    // This used to be a bare `continue`: the whole soft-load set
                    // skipped its misses without a word, so a route gated here
                    // degraded to its fallback and nothing said so. An absence
                    // with a recorded upstream reason stays at INFO; one with no
                    // reason, or one still waiting on a publication, is raised.
                    const auto* entry = declared_kernel_intent(kname);
                    const auto intent = entry != nullptr
                        ? entry->intent
                        : KernelCache::KernelIntent::kOptional;
                    resolution.push_back({kname, "mixed", intent, false});
                    const bool unexplained =
                        entry == nullptr ||
                        entry->intent == KernelCache::KernelIntent::kPending;
                    if (unexplained && log_at(2)) {
                        std::cerr << "[KernelCache] mixed kernel '" << kname
                                  << "' absent from " << mixed_lib << " ("
                                  << (entry != nullptr ? entry->upstream
                                                       : "no recorded intent")
                                  << ") — its gated route falls back" << std::endl;
                    } else if (log_at(3)) {
                        std::cout << "[KernelCache] mixed kernel '" << kname
                                  << "' absent (" << entry->upstream
                                  << ") — expected, route falls back" << std::endl;
                    }
                    continue;
                }
                try {
                    stage_kernel(mixed_lib, kname);
                    ++mixed_loaded;
                    resolution.push_back(
                        {kname, "mixed",
                         declared_kernel_intent(kname) != nullptr
                             ? declared_kernel_intent(kname)->intent
                             : KernelCache::KernelIntent::kOptional,
                         true});
                } catch (const std::exception& e) {
                    resolution.push_back(
                        {kname, "mixed", KernelCache::KernelIntent::kOptional, false});
                    if (log_at(2)) {
                        std::cerr << "[KernelCache] mixed: failed to load '"
                                  << kname << "' from " << mixed_lib << ": "
                                  << e.what() << std::endl;
                    }
                }
            }
        }
        if (log_at(3) && mixed_loaded != 0) {
            std::cout << "[KernelCache] mixed: loaded " << mixed_loaded
                      << "/" << sizeof(kMixedNames) / sizeof(kMixedNames[0])
                      << " kernels from "
                      << mixed_lib << std::endl;
        }
    }

    {
        const std::set<std::string> expected_paths = {oplib_path};
        std::lock_guard<std::mutex> lock(loaded_oplib_paths_mutex_);
        TORCH_CHECK(
            loaded_oplib_paths_ == expected_paths,
            "[KernelCache] loaded op-lib receipt does not match the frozen "
            "oplib role");
        kernel_resolution_ = std::move(resolution);
    }

    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double, std::milli>(end - start).count();
    if (log_at(3)) {
        std::cout << "[KernelCache] Loaded " << kernels_.size() << " kernels";
        if (lazy_) {
            std::cout << ", staged " << deferred_payloads_.size()
                      << " for first use (lazy; RPU_LAZY_KERNEL_CACHE=0 preloads)";
        }
        std::cout << " in " << elapsed << "ms" << std::endl;
    }

    // 填充快速缓存数组 (O(1) 访问)
    populate_fast_cache();

    // Publish only after the complete pointer table is ready. Capability
    // readers acquire this immutable summary instead of racing the raw cache.
    // Commit initialized_ after publication succeeds: constructing the immutable
    // snapshot may throw, and a failed initialization must remain retryable.
    // A staged kernel is available exactly as its eager load would be: its
    // symbol is in the sealed snapshot of its role.
    std::bitset<static_cast<size_t>(KernelId::_COUNT)> available = deferred_ids_;
    for (size_t i = 0; i < static_cast<size_t>(KernelId::_COUNT); ++i) {
        if (fast_cache_[i].load(std::memory_order_relaxed) != nullptr) available.set(i);
    }
    // Allocate both immutable summaries before publishing either capability.
    const auto graph_contracts = graph_snapshot_contracts_snapshot();
    publish_payload_availability(payload_availability_, available);
    std::atomic_store_explicit(
        &graph_snapshot_contracts_, graph_contracts, std::memory_order_release);
    initialized_ = true;
}

void KernelCache::populate_fast_cache() {
    // 根据 KernelId 枚举和 KERNEL_ID_NAMES 填充 fast_cache_ 数组
    deferred_ids_.reset();
    for (size_t i = 0; i < static_cast<size_t>(KernelId::_COUNT); ++i) {
        const char* name = KERNEL_ID_NAMES[i];
        auto it = kernels_.find(name);
        if (it != kernels_.end()) {
            fast_cache_[i].store(it->second.kernel.get(), std::memory_order_release);
        } else {
            fast_cache_[i].store(nullptr, std::memory_order_release);
            if (deferred_payloads_.count(name) != 0) {
                deferred_ids_.set(i);
                continue;
            }
            const bool optional_id = is_optional_kernel(name);
            // 这些是热点 kernel，如果找不到则警告
            if (log_at(2) && !optional_id) {
                std::cerr << "[KernelCache] Warning: Fast cache kernel '"
                          << name << "' not found" << std::endl;
            }
        }
    }
    if (log_at(3)) {
        std::cout << "[KernelCache] Populated fast cache with "
                  << static_cast<size_t>(KernelId::_COUNT) << " kernel pointers" << std::endl;
    }
}

::rhino_lkn::Kernel_t* KernelCache::load_deferred_kernel(size_t index) {
    std::lock_guard<std::mutex> lock(kernels_mutex_);
    ::rhino_lkn::Kernel_t* kernel =
        fast_cache_[index].load(std::memory_order_acquire);
    if (kernel != nullptr) return kernel;
    if (!deferred_ids_.test(index)) return nullptr;
    const std::string name = KERNEL_ID_NAMES[index];
    const auto found = kernels_.find(name);
    CachedKernel* cached =
        found != kernels_.end() ? &found->second : load_deferred_locked(name);
    TORCH_CHECK(cached != nullptr, "[KernelCache] staged kernel '", name,
                "' has no recorded payload");
    kernel = cached->kernel.get();
    fast_cache_[index].store(kernel, std::memory_order_release);
    return kernel;
}

::rhino_lkn::Kernel_t* KernelCache::get_kernel(const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(kernels_mutex_);
    auto it = kernels_.find(kernel_name);
    if (it != kernels_.end()) {
        return it->second.kernel.get();
    }
    if (CachedKernel* cached = load_deferred_locked(kernel_name)) {
        return cached->kernel.get();
    }

    // 如果没找到，尝试动态加载 (fallback)
    if (log_at(2)) {
        std::cerr << "[KernelCache] Warning: Kernel '" << kernel_name
                  << "' not in cache, loading dynamically..." << std::endl;
    }

    // Dynamic/generated kernels resolve from the frozen unified oplib snapshot.
    const std::string& oplib_path = FROZEN_KERNEL_LIB_PATH();
    if (ref_kernel_names(oplib_path).count(kernel_name) != 0) {
        try {
            CachedKernel cached = load_kernel_from_oplib(
                oplib_path, kernel_name);
            auto* ptr = cached.kernel.get();
            kernels_.erase(kernel_name);
            kernels_.emplace(kernel_name, std::move(cached));
            if (initialized_) {
                const auto contracts = graph_snapshot_contracts_snapshot();
                std::atomic_store_explicit(
                    &graph_snapshot_contracts_, contracts, std::memory_order_release);
            }
            return ptr;
        } catch (...) {
        }
    }

    return nullptr;
}

::rhino_lkn::Program_t* KernelCache::get_program(const std::string& kernel_name) {
    std::lock_guard<std::mutex> lock(kernels_mutex_);
    auto it = kernels_.find(kernel_name);
    if (it != kernels_.end()) {
        return it->second.program.get();
    }
    if (CachedKernel* cached = load_deferred_locked(kernel_name)) {
        return cached->program.get();
    }
    return nullptr;
}
