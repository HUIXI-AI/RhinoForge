// rpu_sdpa.cpp — native SPM SDPA launchers.
//
// rpu_launch_sdpa_spm_unified_kernel_v2 is the fused-model FP16 path;
// sdpa_dma_mask_to_spm and related helpers prepare its operands.
// The eager unified-layout entry point computes on CPU.
//
// device unified layout is [batch, seq_len, num_heads, head_dim]. K/V caches use
// the swizzled format produced by rpu_launch_llama_insert_kcache/_vcache.
// Other SDPA variants live in sibling rpu_sdpa_*.cpp files.

#include <limits>
#include <array>
#include <utility>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include "rhino_launch_buffer.h"

#include "rhino_launch_program.h"
#include "rhino_launch_queue.h"
#include "rpu_ops.h"
#include "rpu_qwen3vl_vision_sdpa.h"
#include "rpu_hyvla_sdpa_tiling.h"
#include "rpu_spm_allocator.h"
#include <c10/util/Half.h>
#include <torch/library.h>
#include <cmath>
#include <map>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace at;
using namespace ::rhino_lkn;

// Constants
#define MAX_CORES 8
#define V16_NUM 16
#define SCM_PARAMS_PER_CORE 8  // 4 addresses * 2 uint16 each
#define SCM_REG_OFFSET 4096    // SCM params are set via set_regs(idx + 4096, value)

// Attention mask types
enum AttnMaskType {
  MASK_NONE = 0,
  MASK_LTM = 1,   // Lower Triangular Mask (causal)
  MASK_4D = 2,    // [batch, num_heads, seq_q, seq_k]
  MASK_3D = 3,    // [num_heads, seq_q, seq_k]
  MASK_2D = 4,    // [seq_q, seq_k]
  MASK_1D = 5,    // [seq_k]
};

static void launch_qwen_drive_planner_attention(const at::Tensor& query,
                                                const at::Tensor& key,
                                                const at::Tensor& value,
                                                int64_t key_rows,
                                                const at::Tensor& output) {
  constexpr int64_t cores = 8, query_rows = 50, heads = 16, head_dim = 256;
  for (const auto& tensor : {query, key, value, output}) {
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1 &&
                    tensor.device() == query.device() && tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous(),
                "Qwen-Drive planner attention requires contiguous FP16 RPU tensors");
  }
  TORCH_CHECK(key_rows >= query_rows && key_rows <= 8192,
              "Qwen-Drive planner attention requires 50 to 8192 key rows");
  TORCH_CHECK(query.sizes() == at::IntArrayRef({cores, query_rows, 2, head_dim}),
              "Qwen-Drive planner requires sharded [8,50,2,256] queries");
  TORCH_CHECK(output.sizes() == query.sizes(),
              "Qwen-Drive planner attention output must match the query layout");
  const auto cache_blocks = CeilDiv(key_rows, int64_t{16});
  TORCH_CHECK(key.sizes() == at::IntArrayRef({1, cache_blocks, 1, 16, cores, 16, 16}) &&
                  key.sizes() == value.sizes(),
              "Qwen-Drive planner requires matching swizzled 8-head K/V caches");

  const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, head_dim, heads, cores,
                       static_cast<int>(cores), MASK_NONE};
  TORCH_CHECK(sdpa_call_valid(cfg, query_rows, key_rows - query_rows),
              "Qwen-Drive planner attention geometry is unsupported");
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  const auto elements = query.numel() / cores;
  const auto bytes = elements * sizeof(c10::Half);
  SpmAllocator::ScopedTemporary scratch;
  const auto q = SPM_ALLOC.alloc_temporary(bytes);
  const auto out = SPM_ALLOC.alloc_temporary(bytes);
  const auto tmp = SPM_ALLOC.alloc_temporary(sdpa_compute_tmp_v16_size(cfg, query_rows) * 32);
  auto& graph = RpuKernelGraph::active();
  graph.keep_alive(query);
  graph.keep_alive(key);
  graph.keep_alive(value);
  graph.keep_alive(output);
  rpu_launch_ddr_scatter_spm_dma(query, 0, elements, bytes, SPM_ALLOC.addr(0, q), cores);
  rpu_launch_sdpa_spm_unified_kernel_v2(key, value, MASK_NONE, std::nullopt,
      q, out, tmp, 0, query_rows, heads, cores, head_dim, key_rows, cores, cores);
  rpu_launch_spm_scatter_ddr_dma(SPM_ALLOC.addr(0, out), output, 0, elements, bytes, cores);
}

at::Tensor rpu_qwen_drive_planner_attention(const at::Tensor& query,
                                           const at::Tensor& key,
                                           const at::Tensor& value,
                                           int64_t key_rows) {
  TORCH_CHECK(!RpuKernelGraph::has_active(),
              "Qwen-Drive planner attention requires its own execution scope");
  auto output = at::empty_like(query);
  RpuKernelGraph graph;
  graph.begin();
  try {
    launch_qwen_drive_planner_attention(query, key, value, key_rows, output);
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static void qwen_drive_planner_attention_out(const at::Tensor& query,
                                             const at::Tensor& key,
                                             const at::Tensor& value,
                                             int64_t key_rows,
                                             at::Tensor& output) {
  TORCH_CHECK(RpuKernelGraph::has_active(),
              "Qwen-Drive planner attention out requires an active graph");
  launch_qwen_drive_planner_attention(query, key, value, key_rows, output);
}

// The FP32 reference rounds both products before the rotary sum.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
static at::Tensor qwen_drive_planner_rms_rotary(const at::Tensor& rows,
                                                const at::Tensor& weight,
                                                const at::Tensor& cos,
                                                const at::Tensor& sin,
                                                double eps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  RECORD_FUNCTION("rpu::qwen_drive_planner_rms_rotary", {});
  using Vec = at::vec::Vectorized<float>;
  constexpr int64_t lanes = Vec::size(), channels = 256;
  for (const auto& tensor : {rows, weight, cos, sin}) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.layout() == at::kStrided &&
                    tensor.scalar_type() == at::kFloat,
                "Planner RMS/rotary requires FP32 CPU operands");
  }
  TORCH_CHECK(rows.dim() == 4 && rows.size(3) == channels && rows.stride(3) == 1 &&
                  weight.sizes() == at::IntArrayRef({channels}) && weight.is_contiguous() &&
                  cos.dim() == 4 && cos.size(0) == rows.size(0) && cos.size(1) == rows.size(1) &&
                  cos.size(2) == 1 && cos.size(3) > 0 && cos.size(3) <= channels &&
                  cos.size(3) % (2 * lanes) == 0 &&
                  cos.sizes() == sin.sizes() && cos.is_contiguous() && sin.is_contiguous(),
              "Planner RMS/rotary shape or layout mismatch");
  auto inverse = rows.pow(2).mean(-1, true).add_(eps).rsqrt_().contiguous();
  auto output = at::empty(rows.sizes(), rows.options());
  const auto* data = rows.const_data_ptr<float>();
  const auto* gamma = weight.const_data_ptr<float>();
  const auto* scales = inverse.const_data_ptr<float>();
  const auto* cos_data = cos.const_data_ptr<float>();
  const auto* sin_data = sin.const_data_ptr<float>();
  auto* dest = output.mutable_data_ptr<float>();
  const auto length = rows.size(1);
  const auto heads = rows.size(2);
  const auto dim = cos.size(3);
  const auto half = dim / 2;
  const auto rotated_rows = rows.numel() / channels;
  at::parallel_for(0, rotated_rows, 32, [&](int64_t begin, int64_t end) {
    for (auto index = begin; index < end; ++index) {
      const auto token = index / heads;
      const auto* src = data + (token / length) * rows.stride(0) +
          (token % length) * rows.stride(1) + (index % heads) * rows.stride(2);
      auto* out = dest + index * channels;
      const auto* c = cos_data + token * dim;
      const auto* s = sin_data + token * dim;
      const Vec inv(scales[index]);
      for (int64_t j = 0; j < half; j += lanes) {
        const auto low = (Vec::loadu(src + j) * inv) * Vec::loadu(gamma + j);
        const auto high = (Vec::loadu(src + j + half) * inv) * Vec::loadu(gamma + j + half);
        (low * Vec::loadu(c + j) + high.neg() * Vec::loadu(s + j)).store(out + j);
        (high * Vec::loadu(c + j + half) + low * Vec::loadu(s + j + half)).store(out + j + half);
      }
      for (int64_t j = dim; j < channels; j += lanes) {
        ((Vec::loadu(src + j) * inv) * Vec::loadu(gamma + j)).store(out + j);
      }
    }
  });
  return output;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

static void qwen_drive_planner_pack_suffix(const at::Tensor& query,
                                          const at::Tensor& key,
                                          const at::Tensor& value,
                                          at::Tensor& packed_query,
                                          at::Tensor& packed_key,
                                          at::Tensor& packed_value,
                                          int64_t prefix_rows) {
  RECORD_FUNCTION("rpu::qwen_drive_planner_pack_suffix", {});
  constexpr int64_t rows = 50, cores = 8, head_dim = 256, lanes = 16;
  TORCH_CHECK(prefix_rows >= 0 && prefix_rows < lanes,
              "Planner attention expects a partial prefix block");
  const auto blocks = CeilDiv(rows + prefix_rows, lanes);
  TORCH_CHECK(query.sizes() == at::IntArrayRef({1, rows, 2 * cores, head_dim}) &&
                  key.sizes() == at::IntArrayRef({1, rows, cores / 2, head_dim}) &&
                  value.sizes() == key.sizes(),
              "Planner attention suffix shape mismatch");
  for (const auto& tensor : {query, key, value}) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.layout() == at::kStrided &&
                    tensor.scalar_type() == at::kFloat && tensor.stride(-1) == 1,
                "Planner attention suffix must have contiguous FP32 head channels");
  }
  TORCH_CHECK(packed_query.sizes() == at::IntArrayRef({cores, rows, 2, head_dim}) &&
                  packed_key.sizes() == at::IntArrayRef({1, blocks, 1, lanes, cores, lanes, lanes}) &&
                  packed_value.sizes() == packed_key.sizes() &&
                  !packed_query.is_alias_of(packed_key) && !packed_query.is_alias_of(packed_value) &&
                  !packed_key.is_alias_of(packed_value),
              "Planner attention suffix needs separate packed destinations");
  for (const auto& tensor : {packed_query, packed_key, packed_value}) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous() && !tensor.is_alias_of(query) &&
                    !tensor.is_alias_of(key) && !tensor.is_alias_of(value),
                "Planner attention suffix destinations must be contiguous FP16 CPU views");
  }
  const auto* q = query.const_data_ptr<float>();
  const auto* k = key.const_data_ptr<float>();
  const auto* v = value.const_data_ptr<float>();
  auto* dst_q = packed_query.mutable_data_ptr<c10::Half>();
  auto* dst_k = packed_key.mutable_data_ptr<c10::Half>();
  auto* dst_v = packed_value.mutable_data_ptr<c10::Half>();
  at::parallel_for(0, cores, 1, [&](int64_t start, int64_t end) {
    for (auto core = start; core < end; ++core) {
      for (int64_t row = 0; row < blocks * lanes - prefix_rows; ++row) {
        const bool live = row < rows;
        if (live) {
          for (int64_t head = 0; head < 2; ++head) {
            const auto* src = q + row * query.stride(1) + (2 * core + head) * query.stride(2);
            auto* dst = dst_q + ((core * rows + row) * 2 + head) * head_dim;
            for (int64_t channel = 0; channel < head_dim; ++channel) {
              dst[channel] = c10::Half(src[channel]);
            }
          }
        }
        const auto* src_k = live ? k + row * key.stride(1) + (core / 2) * key.stride(2) : nullptr;
        const auto* src_v = live ? v + row * value.stride(1) + (core / 2) * value.stride(2) : nullptr;
        const auto block = (row + prefix_rows) / lanes;
        const auto lane = (row + prefix_rows) % lanes;
        // Each pair of cores shares a KV head. Leave existing prefix rows in DDR.
        for (int64_t tile = 0; tile < head_dim / lanes; ++tile) {
          const auto offset = ((block * (head_dim / lanes) + tile) * cores + core) * lanes * lanes;
          for (int64_t channel = 0; channel < lanes; ++channel) {
            const auto index = tile * lanes + channel;
            dst_k[offset + lane * lanes + channel] = live ? c10::Half(src_k[index]) : c10::Half(0);
            dst_v[offset + channel * lanes + lane] = live ? c10::Half(src_v[index]) : c10::Half(0);
          }
        }
      }
    }
  });
}

TORCH_LIBRARY_FRAGMENT(rpu, m) {
  m.def("qwen_drive_planner_attention_out(Tensor query, Tensor key, Tensor value, int key_rows, Tensor(a!) output) -> ()",
        TORCH_FN(qwen_drive_planner_attention_out));
  m.def("qwen_drive_planner_pack_suffix(Tensor query, Tensor key, Tensor value, Tensor(a!) packed_query, Tensor(b!) packed_key, Tensor(c!) packed_value, int prefix_rows) -> ()",
        TORCH_FN(qwen_drive_planner_pack_suffix));
  m.def("qwen_drive_planner_rms_rotary(Tensor rows, Tensor weight, Tensor cos, Tensor sin, float eps) -> Tensor",
        TORCH_FN(qwen_drive_planner_rms_rotary));
}

at::Tensor rpu_temporal_sdpa_composite_test(
    const at::Tensor& q_shard,
    const at::Tensor& k_shard,
    const at::Tensor& v_shard)
{
  constexpr int64_t cores = 8;
  constexpr int64_t frames = 6;
  constexpr int64_t head_dim = 64;
  auto check = [=](const at::Tensor& x, const char* name) {
    TORCH_CHECK(x.device().type() == at::kPrivateUse1 &&
                x.scalar_type() == at::kHalf && x.is_contiguous(),
                name, " must be contiguous fp16 device");
    TORCH_CHECK(x.dim() == 4 && x.size(0) == cores &&
                x.size(1) == frames && x.size(3) == head_dim,
                name, " must be [8,6,P*2,64], got ", x.sizes());
  };
  check(q_shard, "q_shard");
  check(k_shard, "k_shard");
  check(v_shard, "v_shard");
  TORCH_CHECK(q_shard.sizes() == k_shard.sizes() &&
              q_shard.sizes() == v_shard.sizes(),
              "temporal composite Q/K/V shapes must match");
  TORCH_CHECK(q_shard.size(2) > 0 && q_shard.size(2) % 2 == 0,
              "temporal composite local heads must be positive and even");

  const int64_t patch_group = q_shard.size(2) / 2;
  const int64_t heads = patch_group * 16;
  const int64_t elems_per_core = q_shard.numel() / cores;
  const int64_t shard_bytes = elems_per_core * sizeof(c10::Half);
  const int64_t core_stride_bytes = q_shard.stride(0) * sizeof(c10::Half);

  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM,
                 head_dim, heads, heads, static_cast<int>(cores), MASK_LTM};
  const int64_t tmp_bytes = Align(
      sdpa_compute_tmp_v16_size(cfg, frames) * 32, 256);
  using AR = SpmAllocator::AllocRequest;
  auto offsets = SPM_ALLOC.alloc_temporary_aliased({
      AR{shard_bytes, 1, 2},
      AR{shard_bytes, 1, 2},
      AR{shard_bytes, 1, 2},
      AR{shard_bytes, 2, 3},
      AR{tmp_bytes,   2, 2},
  });
  const uint32_t q_off = offsets[0];
  const uint32_t k_off = offsets[1];
  const uint32_t v_off = offsets[2];
  const uint32_t out_off = offsets[3];
  const uint32_t tmp_off = offsets[4];

  rpu_launch_ddr_scatter_spm_dma_immediate(
      const_cast<c10::Half*>(q_shard.data_ptr<c10::Half>()),
      elems_per_core, core_stride_bytes, SPM_ALLOC.addr(0, q_off), cores);
  rpu_launch_ddr_scatter_spm_dma_immediate(
      const_cast<c10::Half*>(k_shard.data_ptr<c10::Half>()),
      elems_per_core, core_stride_bytes, SPM_ALLOC.addr(0, k_off), cores);
  rpu_launch_ddr_scatter_spm_dma_immediate(
      const_cast<c10::Half*>(v_shard.data_ptr<c10::Half>()),
      elems_per_core, core_stride_bytes, SPM_ALLOC.addr(0, v_off), cores);

  auto key_cache = at::empty(
      {1, 1, patch_group * 2, 4, 8, 16, 16}, q_shard.options());
  auto value_cache = at::empty_like(key_cache);
  const KvInsertSegmentPlan kv_plan =
      rpu_resolve_kvinsert_segment_plan_auto(
          /*position=*/0, frames, frames, cores, heads, head_dim,
          KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16);
  rpu_launch_insert_kvcache_spm_unified_with_plan(
      key_cache, value_cache, k_off, v_off, heads, head_dim, cores,
      /*k_cache_batch_offset_elems=*/0,
      /*v_cache_batch_offset_elems=*/0,
      /*spm_rows=*/frames, kv_plan);
  rpu_launch_sdpa_spm_unified_kernel_v2(
      key_cache, value_cache,
      MASK_LTM, 1.0 / 8.0,
      q_off, out_off, tmp_off, 0,
      frames, heads, heads, head_dim, frames,
      cores, cores);

  auto output = at::empty_like(q_shard);
  rpu_launch_spm_scatter_ddr_dma_immediate(
      SPM_ALLOC.addr(0, out_off), output.data_ptr<c10::Half>(),
      elems_per_core, core_stride_bytes, cores);
  SPM_ALLOC.reset_temporary();
  return output;
}

// float32_to_uint32 now in rpu_helpers.h (included via rpu_ops.h)

static at::Tensor sdpa_cache_batch_operand(
    const at::Tensor& cache,
    int64_t cache_batch_offset_elems,
    const char* what) {
  if (cache_batch_offset_elems == 0) return cache;

  TORCH_CHECK(cache_batch_offset_elems > 0 && cache.dim() == 7 &&
                  cache.is_contiguous() && cache.stride(0) > 0 &&
                  cache_batch_offset_elems % cache.stride(0) == 0,
              what, ": cache_batch_offset_elems=", cache_batch_offset_elems,
              " must select one contiguous batch slot (stride0=",
              cache.stride(0), ")");
  const int64_t batch_slot = cache_batch_offset_elems / cache.stride(0);
  TORCH_CHECK(batch_slot < cache.size(0),
              what, ": batch slot ", batch_slot,
              " out of range for batch=", cache.size(0));
  const int64_t off_bytes =
      cache_batch_offset_elems * static_cast<int64_t>(sizeof(c10::Half));
  TORCH_CHECK(off_bytes % 256 == 0,
              what, ": batch slot byte offset ", off_bytes,
              " must be 256-aligned for the v128 cache address");
  return cache.select(0, batch_slot);
}

// ============================================================================
// SPM Unified Layout SDPA Kernel
// ============================================================================
// SDPA SPM Unified Kernel V2
// tile_m_v16: sQry<=128 ? CeilDiv(sQry,16) : 8
// tile_k_v16: from sdpa_compute_tiling (= tile_m_v16 initially, may VLM-shrink)
// grid_dim_x: CeilDiv(sQry, tile_m)  (seq tiles)
// grid_dim_y: num_heads_per_core      (heads)
// ============================================================================

// Published tail payload is parameterized by logical key rows. Keep this
// extension bounded to the common single-prefix LingBot Action geometries;
// other lengths retain the ordinary SDPA selector.
bool rpu_lingbot2_sdpa_tail_t51_key_rows_supported(int64_t key_rows) {
  return key_rows == 275 || key_rows == 291 || key_rows == 307 ||
      key_rows == 371 || key_rows == 451;
}

static void launch_sdpa_spm_unified_impl(
    const at::Tensor &key,
    const at::Tensor &value,
    int attn_mask_type,
    std::optional<double> scale,
    uint32_t q_off, uint32_t output_off, uint32_t sdpa_tmp_off, uint32_t sdpa_mask_off,
    int64_t seq_q, int64_t num_heads, int64_t num_kv_heads, int64_t head_dim,
    int64_t kv_seq_len,
    int num_cores,
    int virtual_num_cores,
    int64_t cache_batch_offset_elems,
    bool use_16b,
    bool qwen3vl_tm160,
    const SdpaTiling* admitted_tiling,
    std::optional<KernelId> admitted_kernel = std::nullopt,
    bool lingbot2_tail = false)
{
  // Validate before divisions, cache operand staging, or narrowed queue/grid ABI.
  TORCH_CHECK(num_cores >= 1 && num_cores <= MAX_CORES &&
                  virtual_num_cores >= -1 && virtual_num_cores <= MAX_CORES,
              "SDPA SPM requires 1..8 real cores and -1/0 or 1..8 virtual cores");
  TORCH_CHECK(seq_q > 0 && seq_q <= UINT16_MAX &&
                  kv_seq_len > 0 && kv_seq_len <= int64_t{UINT16_MAX} * 16 &&
                  num_heads > 0 && num_heads <= UINT16_MAX &&
                  num_kv_heads > 0 && num_kv_heads <= UINT16_MAX &&
                  head_dim > 0 && head_dim <= UINT16_MAX && head_dim % 16 == 0,
              "SDPA SPM geometry exceeds its positive register domain");
  TORCH_CHECK(num_heads % num_cores == 0 &&
                  ((num_kv_heads % num_cores == 0) ||
                   (num_cores % num_kv_heads == 0)) &&
                  num_heads % num_kv_heads == 0,
              "SDPA SPM requires integral attention head partitions and GQA");
  TORCH_CHECK(!admitted_kernel ||
                  (!lingbot2_tail && admitted_tiling &&
                   ((*admitted_kernel == KernelId::HYVLA_EXPERT_SDPA_M16_S51 &&
                     admitted_tiling->tile_m_v16 == 1 && admitted_tiling->tile_m == 16 &&
                     admitted_tiling->tile_k_v16 == 16 && admitted_tiling->tile_k == 256) ||
                    (*admitted_kernel == KernelId::HYVLA_EXPERT_SDPA_K128_S51 &&
                     admitted_tiling->tile_m_v16 == 4 && admitted_tiling->tile_m == 64 &&
                     admitted_tiling->tile_k_v16 == 8 && admitted_tiling->tile_k == 128)) &&
                   admitted_tiling->tile_n_v16 == 8 && admitted_tiling->tile_n == 128 &&
                   !use_16b && !qwen3vl_tm160 && seq_q == 51 &&
                   rpu_hyvla_s51_key_rows_supported(kv_seq_len) &&
                   head_dim == 128 && num_heads == 16 && num_kv_heads == 8 &&
                   num_cores == 8 && virtual_num_cores == 8 && attn_mask_type == 4 &&
                   cache_batch_offset_elems == 0),
              "HyVLA attention alias requires its exact admitted physical schedule");
  const KernelId sdpa_kernel_id = admitted_kernel.value_or(lingbot2_tail
      ? KernelId::LINGBOT2_SDPA_T51_K275_TAIL : use_16b
      ? KernelId::SDPA_FLASH_ATTN_SPM_16B
      : KernelId::SDPA_FLASH_ATTN_SPM);

  if (lingbot2_tail) {
    TORCH_CHECK(seq_q == 51 && rpu_lingbot2_sdpa_tail_t51_key_rows_supported(kv_seq_len) &&
                    num_heads == 32 &&
                    num_kv_heads == 8 && head_dim == 128 && num_cores == 8 &&
                    virtual_num_cores == 8 && attn_mask_type == MASK_2D &&
                    !scale.has_value() && cache_batch_offset_elems == 0 &&
                    !use_16b && !qwen3vl_tm160 && admitted_tiling == nullptr,
                "Lingbot2 SDPA tail requires admitted T51/K{275,291,307,371,451}/Q32/KV8/D128/TP8 MASK2D");
    TORCH_CHECK(KernelCache::instance().has_loaded(sdpa_kernel_id),
                "Lingbot2 SDPA tail optional payload is absent");
    TORCH_CHECK(GET_QUEUE(8) != nullptr, "Lingbot2 SDPA tail eight-core queue is absent");
  }

  int64_t core_num = num_cores;  // real cores for dispatch and SPM addressing

  // Virtual tp for parameter computation (cache layout, head distribution, registers).
  // Use virtual TP=8 with an eight-way cache layout, even when fewer cores run.
  int64_t vtp = (virtual_num_cores > 0) ? virtual_num_cores : core_num;

  TORCH_CHECK(!qwen3vl_tm160 ||
                  (!use_16b && seq_q == 576 && kv_seq_len == 576 &&
                   head_dim == 64 && num_heads == 16 && num_kv_heads == 16 &&
                   core_num == 8 && vtp == 8 && attn_mask_type == 0 &&
                   cache_batch_offset_elems == 0),
              "Qwen3-VL tm160 requires the exact noncausal 2B/P576 Vision profile");

  // Compute "virtual" total head counts as runtime does:
  //   numHead = q_heads_per_core * virtual_tp
  //   nKVHead = kv_heads_per_core * virtual_tp
  // This inflates the totals but per-core values come out correct.
  int64_t q_heads_per_core = num_heads / core_num;
  int64_t kv_heads_per_core = CeilDiv(num_kv_heads, core_num);
  int64_t virtual_num_heads = q_heads_per_core * vtp;
  int64_t virtual_num_kv_heads = kv_heads_per_core * vtp;
  TORCH_CHECK(virtual_num_heads <= UINT16_MAX && virtual_num_kv_heads <= UINT16_MAX,
              "SDPA SPM virtual head counts exceed uint16 registers");

  size_t dwidth = sizeof(c10::Half);
  int64_t dwidth_v16 = dwidth * V16_NUM;

  // Per-core head counts (same whether computed from real or virtual)
  int64_t num_heads_per_core = q_heads_per_core;  // = num_heads / core_num

  // ===== K/V already in DDR in swizzle format =====
  TORCH_CHECK(
      cache_batch_offset_elems == 0 ||
          !RpuKernelGraph::active().kernel_register_census_active(),
      "typed DDR-register census does not yet encode a KV-cache batch "
      "offset; refusing an unproven SDPA cache subrange");
  const at::Tensor key_operand = sdpa_cache_batch_operand(
      key, cache_batch_offset_elems, "sdpa_spm_unified_kernel_v2(key)");
  const at::Tensor value_operand = sdpa_cache_batch_operand(
      value, cache_batch_offset_elems, "sdpa_spm_unified_kernel_v2(value)");
  auto register_writer =
      RpuKernelGraph::active().stage_kernel_ddr_registers(
          sdpa_kernel_id,
          std::vector<GraphDdrRegisterOperandSpec>{
              GraphDdrRegisterOperandSpec{
                  GraphDdrRegisterAbi{
                      GraphDdrRegisterRole::KeyCache,
                      GraphDdrRegisterAccess::Read,
                      GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                      50, 51},
                  key_operand},
              GraphDdrRegisterOperandSpec{
                  GraphDdrRegisterAbi{
                      GraphDdrRegisterRole::ValueCache,
                      GraphDdrRegisterAccess::Read,
                      GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                      52, 53},
                  value_operand}});
  if (lingbot2_tail) {
    RpuKernelGraph::active().keep_alive(key_operand);
    RpuKernelGraph::active().keep_alive(value_operand);
  }
  c10::Half* k_ptr = key_operand.data_ptr<c10::Half>();
  c10::Half* v_ptr = value_operand.data_ptr<c10::Half>();
  rpu_ddr_flush(k_ptr);
  rpu_ddr_flush(v_ptr);

  // ===== Calculate SDPA parameters using virtual tp =====
  int64_t nkv_head_per_core = CeilDiv(virtual_num_kv_heads, vtp);
  int64_t gqa_group_size = num_heads_per_core / nkv_head_per_core;

  // Cache layout parameters — must match RPUCache allocation (uses effective_kv_slots)
  int64_t nkv_head_chunk = std::min(vtp, virtual_num_kv_heads);
  int64_t nkv_head_vx = CeilDiv(virtual_num_kv_heads, vtp);
  int64_t core_num_per_kv_head = CeilDiv(vtp, virtual_num_kv_heads);

  int64_t head_dim_chunk = 16;
  int64_t head_dim_vx = CeilDiv(head_dim, head_dim_chunk);
  int64_t seq_k = kv_seq_len;
  int64_t seq_k_chunk = 16;
  int64_t seq_k_vx = CeilDiv(seq_k, seq_k_chunk);
  int64_t seq_v_chunk = seq_k_chunk;
  int64_t seq_v_vx = seq_k_vx;

  int64_t seq_q_v16 = CeilDiv(seq_q, 16);
  int64_t seq_k_v16 = CeilDiv(seq_k, 16);
  int64_t seq_q_acc = seq_k - seq_q;
  int64_t seq_q_acc_v16 = CeilDiv(seq_q_acc, 16);

  int64_t head_dim_q_v16 = CeilDiv(head_dim, 16);
  int64_t head_dim_k_v16 = head_dim_q_v16;
  int64_t head_dim_v_v16 = head_dim_q_v16;

  // Kernel tiling.
  // Use virtual head counts and virtual tp to match the rest of the kernel
  // parameter computation in this function (cache strides assume virtual_attn_tp).
  SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM,
                 head_dim, virtual_num_heads, virtual_num_kv_heads,
                 static_cast<int>(vtp), attn_mask_type};
  SdpaTiling t = sdpa_compute_tiling(cfg, seq_q);
  if (qwen3vl_tm160) {
    const auto tile_k = choose_tile_k_conservative(10, t.tile_n_v16, 0, 4);
    TORCH_CHECK(tile_k.has_value() &&
                    *tile_k * 4 <= t.tile_k_v16 * CeilDiv(seq_q, t.tile_m),
                "Qwen3-VL tm160 exceeds the declared SDPA workspace");
    t.tile_m_v16 = 10;
    t.tile_k_v16 = *tile_k;
    t.tile_m = 160;
    t.tile_k = *tile_k * 16;
  }
  if (admitted_tiling) {
    TORCH_CHECK(!qwen3vl_tm160,
                "ordinary SDPA tiling cannot share the delivery selector");
    t = *admitted_tiling;
  }
  int64_t tile_m_v16 = t.tile_m_v16;
  int64_t tile_n_v16 = t.tile_n_v16;
  int64_t tile_k_v16 = t.tile_k_v16;

  int64_t tile_m = tile_m_v16 * 16;
  int64_t tile_n = tile_n_v16 * 16;
  int64_t tile_k = tile_k_v16 * 16;
  TORCH_CHECK(tile_m > 0 && tile_m <= UINT16_MAX &&
                  tile_n > 0 && tile_n <= UINT16_MAX &&
                  tile_k > 0 && tile_k <= UINT16_MAX,
              "SDPA SPM tile dimensions exceed uint16 registers");

  // Mask type (passed directly, mask data already in SPM if needed)
  AttnMaskType mask_type = static_cast<AttnMaskType>(attn_mask_type);
  bool is_causal = (mask_type == MASK_LTM);

  // Scale factor
  float scale_factor = scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim)));
  uint32_t scale_u32 = float32_to_uint32(scale_factor);

  // Grid dimensions: x=seq_tiles, y=heads, z=batch.
  uint16_t grid_dim_x = CeilDiv(seq_q, tile_m);
  uint16_t grid_dim_y = num_heads_per_core;
  uint16_t grid_dim_z = 1;  // batch=1 always

  sdpa_validate_kernel_call(seq_q, seq_k,
                            tile_m_v16, tile_n_v16, tile_k_v16, tile_m,
                            grid_dim_x, gqa_group_size,
                            head_dim_q_v16, head_dim_k_v16, head_dim_v_v16,
                            attn_mask_type);

  // KV cache addressing
  int64_t row_size = 512;
  int64_t page_size = row_size * nkv_head_chunk;
  int64_t chapter_size = page_size * head_dim_vx;
  int64_t section_size = chapter_size * nkv_head_vx;

  int64_t row_size_v128 = row_size >> 8;
  int64_t page_size_v128 = page_size >> 8;
  int64_t chapter_size_v128 = chapter_size >> 8;
  int64_t section_size_v128 = section_size >> 8;
  TORCH_CHECK(section_size_v128 <= UINT16_MAX,
              "SDPA SPM cache section stride exceeds uint16 registers");

  // Use pre-allocated tmp addresses from spm_cache (managed by SimpleSpmBuffers)
  std::vector<uint32_t> tmp_addr_v16_vec(core_num);
  for (int i = 0; i < core_num; ++i) {
    tmp_addr_v16_vec[i] = SPM_ALLOC.addr(i, sdpa_tmp_off) >> 5;
  }

  // Mask data is already in SPM (loaded by caller via weight preload or DMA).
  // No CPU memcpy here — fully batch-compatible.

  // Define register setup lambda
  // Uses virtual values (vtp, virtual_num_heads, virtual_num_kv_heads) for cache
  // addressing registers, but real core_num for SPM address setup and dispatch.
  auto setup_regs = [=](Kernel_t* kernel) {
    kernel->set_regs(0, (uint16_t)(seq_k & 0xFFFF));
    kernel->set_regs(1, (uint16_t)(seq_k >> 16));
    kernel->set_regs(2, (uint16_t)seq_q);
    kernel->set_regs(3, (uint16_t)seq_q_v16);
    kernel->set_regs(4, (uint16_t)seq_k_v16);
    kernel->set_regs(5, (uint16_t)seq_q_acc_v16);
    kernel->set_regs(6, (uint16_t)virtual_num_heads);    // virtual total Q heads
    kernel->set_regs(7, (uint16_t)virtual_num_kv_heads);  // virtual total KV heads
    kernel->set_regs(8, (uint16_t)num_heads_per_core);
    kernel->set_regs(9, (uint16_t)nkv_head_per_core);
    kernel->set_regs(10, (uint16_t)head_dim);
    kernel->set_regs(11, (uint16_t)head_dim);
    kernel->set_regs(12, (uint16_t)head_dim);
    kernel->set_regs(13, (uint16_t)head_dim_q_v16);
    kernel->set_regs(14, (uint16_t)head_dim_k_v16);
    kernel->set_regs(15, (uint16_t)head_dim_v_v16);
    kernel->set_regs(16, (uint16_t)(seq_q_acc & 0xFFFF));
    kernel->set_regs(17, (uint16_t)(seq_q_acc >> 16));
    kernel->set_regs(18, (uint16_t)vtp);  // virtual tp for cache addressing
    kernel->set_regs(19, (uint16_t)gqa_group_size);

    kernel->set_regs(20, (uint16_t)section_size_v128);
    kernel->set_regs(21, (uint16_t)chapter_size_v128);
    kernel->set_regs(22, (uint16_t)page_size_v128);
    kernel->set_regs(23, (uint16_t)row_size_v128);
    kernel->set_regs(24, (uint16_t)nkv_head_chunk);
    kernel->set_regs(25, (uint16_t)nkv_head_vx);
    kernel->set_regs(26, (uint16_t)head_dim_chunk);
    kernel->set_regs(27, (uint16_t)head_dim_vx);
    kernel->set_regs(28, (uint16_t)seq_k_chunk);
    kernel->set_regs(29, (uint16_t)seq_k_vx);
    kernel->set_regs(30, (uint16_t)seq_v_chunk);
    kernel->set_regs(31, (uint16_t)seq_v_vx);
    kernel->set_regs(32, (uint16_t)core_num_per_kv_head);

    kernel->set_regs(40, (uint16_t)(scale_u32 & 0xFFFF));
    kernel->set_regs(41, (uint16_t)(scale_u32 >> 16));
    kernel->set_regs(42, (uint16_t)1);  // has_scale

    kernel->set_regs(56, (uint16_t)mask_type);

    kernel->set_regs(58, (uint16_t)tile_m);
    kernel->set_regs(59, (uint16_t)tile_n);
    kernel->set_regs(60, (uint16_t)tile_k);
    kernel->set_regs(61, (uint16_t)tile_m_v16);
    kernel->set_regs(62, (uint16_t)tile_n_v16);
    kernel->set_regs(63, (uint16_t)tile_k_v16);

    kernel->set_regs(64, (uint16_t)grid_dim_x);
    kernel->set_regs(65, (uint16_t)grid_dim_y);
    kernel->set_regs(66, (uint16_t)grid_dim_z);

    // For SPM kernel: Q input and output addresses are in SPM (v16 units: addr >> 5)
    for (int i = 0; i < core_num; ++i) {
      uint32_t q_spm_addr_v16 = SPM_ALLOC.addr(i, q_off) >> 5;
      uint32_t out_spm_addr_v16 = SPM_ALLOC.addr(i, output_off) >> 5;
      uint32_t tmp_addr_v16 = tmp_addr_v16_vec[i];
      uint32_t mask_addr_v16 = (mask_type == MASK_2D) ? (SPM_ALLOC.addr(i, sdpa_mask_off) >> 5) : 0;

      int scm_base = SCM_REG_OFFSET + i * SCM_PARAMS_PER_CORE;
      rpu_set_scm_u32_checked(
          kernel, scm_base + 0, q_spm_addr_v16, "rpu_sdpa query");
      rpu_set_scm_u32_checked(
          kernel, scm_base + 2, tmp_addr_v16, "rpu_sdpa temporary");
      rpu_set_scm_u32_checked(
          kernel, scm_base + 4, mask_addr_v16, "rpu_sdpa mask");
      rpu_set_scm_u32_checked(
          kernel, scm_base + 6, out_spm_addr_v16, "rpu_sdpa output");
    }
  };

  std::vector<uint8_t> core_list;
  for (int i = 0; i < core_num; ++i) {
    core_list.push_back(static_cast<uint8_t>(i));
  }

  // Graph-aware unified path: GET_KERNEL / GET_QUEUE 透明处理 PASSTHROUGH
  // (立即发射) 和 RECORDING / REPLAYING (走 RpuKernelGraph batch 捕获)。
  Kernel_t* kernel = GET_KERNEL(sdpa_kernel_id);
  TORCH_CHECK(kernel != nullptr, "Failed to get SDPA SPM kernel");
  setup_regs(kernel);
  register_writer.write(*kernel);

  auto* wq = GET_QUEUE(core_num);
  wq->set_broadcast_mode(true);
  wq->set_flush_icache(false);

  wq->enqueu_kernel(*kernel, {grid_dim_x, grid_dim_y, grid_dim_z}, core_list);
}

void rpu_launch_sdpa_spm_unified_kernel_v2(
    const at::Tensor& key, const at::Tensor& value,
    int attn_mask_type, std::optional<double> scale,
    uint32_t q_off, uint32_t output_off, uint32_t sdpa_tmp_off, uint32_t sdpa_mask_off,
    int64_t seq_q, int64_t num_heads, int64_t num_kv_heads, int64_t head_dim,
    int64_t kv_seq_len, int num_cores, int virtual_num_cores,
    int64_t cache_batch_offset_elems, bool use_16b, bool qwen3vl_tm160) {
  launch_sdpa_spm_unified_impl(
      key, value, attn_mask_type, scale,
      q_off, output_off, sdpa_tmp_off, sdpa_mask_off,
      seq_q, num_heads, num_kv_heads, head_dim, kv_seq_len,
      num_cores, virtual_num_cores, cache_batch_offset_elems,
      use_16b, qwen3vl_tm160, nullptr);
}

// Bounded LingBot Action tail SDPA. Arguments are allocator offsets, converted
// once by the shared SCM setup. The unchanged packed cache includes ceil16(K)
// physical rows, and the explicit row-major mask uses that same stride.
void rpu_launch_lingbot2_sdpa_tail_t51_spm_kernel(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off,
    int64_t kv_seq_len) {
  TORCH_CHECK(rpu_lingbot2_sdpa_tail_t51_key_rows_supported(kv_seq_len),
              "Lingbot2 SDPA tail key rows are outside the bounded Action profile");
  const int64_t physical_rows = CeilDiv(kv_seq_len, int64_t{16}) * 16;
  const auto cache_ok = [physical_rows](const at::Tensor& tensor) {
    if (!(tensor.defined() && tensor.scalar_type() == at::kHalf &&
          tensor.device().type() == c10::DeviceType::PrivateUse1 &&
          tensor.layout() == c10::Layout::Strided && tensor.is_contiguous() &&
          tensor.dim() == 7 && tensor.size(0) == 1 && tensor.size(1) >= physical_rows / 16 &&
          tensor.size(2) == 1 && tensor.size(3) == 8 && tensor.size(4) == 8 &&
          tensor.size(5) == 16 && tensor.size(6) == 16 &&
          tensor.storage_offset() >= 0)) return false;
    const uint64_t storage_bytes = tensor.storage().nbytes();
    const uint64_t offset = static_cast<uint64_t>(tensor.storage_offset());
    if (offset > storage_bytes / sizeof(c10::Half) ||
        tensor.nbytes() > storage_bytes - offset * sizeof(c10::Half)) return false;
    const uint64_t address = RpuGetDevAddr(tensor.data_ptr());
    constexpr uint64_t limit = uint64_t{1} << 40;
    return address != 0 && (address & 255u) == 0 && address < limit &&
        tensor.nbytes() <= limit - address;
  };
  TORCH_CHECK(cache_ok(key) && cache_ok(value) && key.device() == value.device() &&
                  key.sizes() == value.sizes(),
              "Lingbot2 SDPA tail requires complete same-device aligned FP16 KV caches "
              "[1,capacity/16,1,8,8,16,16] with capacity >= ceil16(K)");
  TORCH_CHECK(SPM_ALLOC.is_initialized(), "Lingbot2 SDPA tail requires initialized SPM");
  const std::array<std::pair<uint32_t, uint64_t>, 4> ranges{{
      {q_off, 51 * 512 * 2}, {output_off, 51 * 512 * 2},
      {tmp_off, 65536}, {mask_off, uint64_t{51} * static_cast<uint64_t>(physical_rows) * 2}}};
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto [offset, bytes] = ranges[i];
    TORCH_CHECK((offset & 31u) == 0 && bytes <= SpmAllocator::SPM_USABLE &&
                    offset <= SpmAllocator::SPM_USABLE - bytes,
                "Lingbot2 SDPA tail requires complete aligned SPM offset intervals");
    for (int core = 0; core < 8; ++core) {
      const uint64_t base = SPM_ALLOC.addr(core, 0);
      TORCH_CHECK((base & 31u) == 0 && base + offset + bytes <= (uint64_t{1} << 32),
                  "Lingbot2 SDPA tail SPM interval exceeds its U32 address domain");
    }
    for (size_t j = 0; j < i; ++j)
      TORCH_CHECK(uint64_t{offset} + bytes <= ranges[j].first ||
                      uint64_t{ranges[j].first} + ranges[j].second <= offset,
                  "Lingbot2 SDPA tail query, output, temporary and mask must be disjoint");
  }
  const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, 128, 32, 8, 8, MASK_2D};
  const auto tile = sdpa_compute_tiling(cfg, 51);
  TORCH_CHECK(tile.tile_m_v16 == 4 && tile.tile_n_v16 == 8 && tile.tile_k_v16 == 16,
              "Lingbot2 SDPA tail requires its original physical tile 4/8/16");
  launch_sdpa_spm_unified_impl(
      key, value, MASK_2D, std::nullopt, q_off, output_off, tmp_off, mask_off,
      51, 32, 8, 128, kv_seq_len, 8, 8, 0, false, false, nullptr, std::nullopt, true);
}


// Preserve the already-published six-argument ABI and exact K275 behavior.
void rpu_launch_lingbot2_sdpa_t51_k275_tail_spm_kernel(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off) {
  rpu_launch_lingbot2_sdpa_tail_t51_spm_kernel(
      key, value, q_off, output_off, tmp_off, mask_off, 275);
}

void rpu_launch_sdpa_qwen3vl_n1200_tm160(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t sdpa_tmp_off,
    int64_t seq_q, int64_t declared_tmp_bytes) {
  const auto t = rpu_qwen3vl_n1200_tm160_tiling(seq_q, 1200, declared_tmp_bytes);
  TORCH_CHECK(t.has_value(), "ordinary Qwen3-VL N1200 Tm160 geometry/workspace mismatch");
  launch_sdpa_spm_unified_impl(
      key, value, /*MASK_NONE=*/0, /*1/sqrt(64)=*/0.125,
      q_off, output_off, sdpa_tmp_off, /*mask_off=*/0,
      seq_q, /*Q=*/16, /*KV=*/16, /*D=*/64, /*Sk=*/1200,
      /*cores=*/8, /*vtp=*/8, /*cache_offset=*/0,
      /*use_16b=*/false, /*delivery_tm160=*/false, &*t);
}

// Both explicit HyVLA schedules share complete cache and SPM owner checks.
// The caller selects a bounded tile first; no generic SDPA selector changes.
static void launch_sdpa_hyvla_s51_checked(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off,
    int64_t query_rows, int64_t key_rows, int64_t declared_tmp_bytes,
    const std::optional<SdpaTiling>& tile, KernelId kernel_id) {
  TORCH_CHECK(tile.has_value() && SPM_ALLOC.is_initialized(),
              "HyVLA attention requires Q51/P{192,208,224,240}/D128/GQA2/MASK2D and its declared scratch");
  for (const auto* cache : {&key, &value}) {
    TORCH_CHECK(cache->defined() && cache->is_contiguous() &&
                    cache->device().type() == c10::DeviceType::PrivateUse1 &&
                    cache->scalar_type() == at::kHalf && cache->dim() == 7 &&
                    cache->size(0) == 1 && cache->size(1) >= CeilDiv(key_rows, int64_t{16}) &&
                    cache->size(2) == 1 && cache->size(3) == 8 && cache->size(4) == 8 &&
                    cache->size(5) == 16 && cache->size(6) == 16,
                "HyVLA attention requires FP16 device [1,ceil16(K)/16,1,8,8,16,16] cache capacity");
    const uint64_t address = rhino_lkn::RpuGetDevAddr(cache->data_ptr());
    constexpr uint64_t limit = UINT64_C(1) << 40;
    TORCH_CHECK(address != 0 && address % 256 == 0 && address < limit &&
                    cache->nbytes() <= limit - address,
                "HyVLA attention requires complete encodable cache DDR ranges");
  }
  TORCH_CHECK(key.device() == value.device() && key.size(1) == value.size(1),
              "HyVLA attention cache device/capacity mismatch");
  const std::array<std::pair<uint32_t, uint64_t>, 4> regions{{
      {q_off, 51 * 256 * 2}, {output_off, 51 * 256 * 2},
      {tmp_off, uint64_t(declared_tmp_bytes)}, {mask_off, uint64_t(51 * CeilDiv(key_rows, int64_t{16}) * 16 * 2)}}};
  for (size_t i = 0; i < regions.size(); ++i) {
    const uint64_t offset = regions[i].first, bytes = regions[i].second;
    TORCH_CHECK(offset % 256 == 0 && offset + bytes <= SpmAllocator::SPM_USABLE,
                "HyVLA attention requires complete aligned SPM offset owners");
    for (int core = 0; core < 8; ++core)
      TORCH_CHECK(uint64_t(SPM_ALLOC.addr(core, 0)) + offset + bytes <= uint64_t(UINT32_MAX) + 1,
                  "HyVLA attention SPM address overflows on a core");
    for (size_t j = 0; j < i; ++j)
      TORCH_CHECK(offset + bytes <= regions[j].first ||
                      uint64_t(regions[j].first) + regions[j].second <= offset,
                  "HyVLA attention requires disjoint query/output/scratch/mask owners");
  }
  launch_sdpa_spm_unified_impl(
      key, value, /*MASK_2D=*/4, std::nullopt,
      q_off, output_off, tmp_off, mask_off,
      query_rows, /*Q=*/16, /*KV=*/8, /*D=*/128, key_rows,
      /*cores=*/8, /*vtp=*/8, /*cache_offset=*/0,
      /*use_16b=*/false, /*delivery_tm160=*/false, &*tile, kernel_id);
}

// Identical N/K tiling and online K order; additional query tiles require
// independently declared 256KiB scratch.
void rpu_launch_sdpa_hyvla_s51_m16(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off,
    int64_t query_rows, int64_t key_rows, int64_t declared_tmp_bytes) {
  launch_sdpa_hyvla_s51_checked(key, value, q_off, output_off, tmp_off, mask_off,
      query_rows, key_rows, declared_tmp_bytes,
      rpu_hyvla_s51_m16_tiling(query_rows, key_rows, declared_tmp_bytes),
      KernelId::HYVLA_EXPERT_SDPA_M16_S51);
}

// Keep M64/N128, halve K and scratch. Online-softmax rounding differs from
// K256; numerical diagnostics belong to this separately admitted profile.
void rpu_launch_sdpa_hyvla_s51_k128(
    const at::Tensor& key, const at::Tensor& value,
    uint32_t q_off, uint32_t output_off, uint32_t tmp_off, uint32_t mask_off,
    int64_t query_rows, int64_t key_rows, int64_t declared_tmp_bytes) {
  launch_sdpa_hyvla_s51_checked(key, value, q_off, output_off, tmp_off, mask_off,
      query_rows, key_rows, declared_tmp_bytes,
      rpu_hyvla_s51_k128_tiling(query_rows, key_rows, declared_tmp_bytes),
      KernelId::HYVLA_EXPERT_SDPA_K128_S51);
}

// =============================================================================
// SDPA Mask: prepare (CPU side) + DMA (device side, batch-compatible)
// =============================================================================
//
// Route B mask slot: the prepared mask is `.to(at::kPrivateUse1)`-allocated
// fresh each call (data_ptr unstable across forwards) — graph-mode DMA bakes
// the src addr at BUILD and can't rebind on REPLAY. Each FusedModelBase owns
// one typed cache containing a stable device tensor per
// (seq_q, seq_k_aligned, dtype, device). The model-owned strong reference keeps
// the address stable across sequential host threads and releases it with the
// model, without process-global owner keys or ABA-prone raw identities.
//
// Caller-level mask caches (e.g. adarms's prepared_mask_input_ref_) still
// short-circuit redundant sdpa_prepare_mask calls when the same input tensor
// is passed across forwards; Route B handles the OTHER path (cache miss
// during BUILD then REPLAY of the same shape — now safe because the slot
// pointer is stable).
struct SdpaStableMaskCache::Impl {
    struct Key {
        int64_t seq_q;
        int64_t seq_k_aligned;
        at::ScalarType dtype;
        at::DeviceType device;
        // Several same-shape chunk masks can be alive at once. Without this
        // identity, the last copy_ overwrites every earlier chunk's DMA source.
        int64_t ordinal;

        bool operator<(const Key& other) const {
            if (seq_q != other.seq_q) return seq_q < other.seq_q;
            if (seq_k_aligned != other.seq_k_aligned) {
                return seq_k_aligned < other.seq_k_aligned;
            }
            if (dtype != other.dtype) return dtype < other.dtype;
            if (device != other.device) return device < other.device;
            return ordinal < other.ordinal;
        }
    };

    std::mutex mutex;
    std::map<Key, at::Tensor> slots;
};

SdpaStableMaskCache::SdpaStableMaskCache()
    : pimpl_(std::make_unique<Impl>()) {}

SdpaStableMaskCache::~SdpaStableMaskCache() = default;

at::Tensor SdpaStableMaskCache::stable_slot(
    int64_t seq_q,
    int64_t seq_k_aligned,
    at::TensorOptions options,
    int64_t ordinal) {
    Impl::Key key{seq_q, seq_k_aligned,
                  options.dtype().toScalarType(),
                  options.device().type(), ordinal};
    std::lock_guard<std::mutex> lock(pimpl_->mutex);
    auto [it, inserted] = pimpl_->slots.try_emplace(key);
    if (inserted || !it->second.defined()) {
        it->second = at::empty({seq_q, seq_k_aligned}, options);
    }
    return it->second;
}

// CPU side: reduce dims, convert type, pad if needed, move to device DDR.
// Skips pad_nd entirely when seq_k is already v16-aligned.
PreparedMask sdpa_prepare_mask(
    const c10::optional<at::Tensor> &attn_mask,
    bool is_causal,
    int64_t seq_q, int64_t seq_k,
    SdpaStableMaskCache& stable_cache,
    int64_t ordinal)
{
    if (is_causal) return {{}, 1};   // MASK_LTM
    if (!attn_mask.has_value() || !attn_mask->defined()) return {{}, 0};  // MASK_NONE

    at::Tensor mask_2d = attn_mask.value();
    if (mask_2d.dim() == 4) {
        mask_2d = mask_2d.select(0, 0).select(0, 0);
    } else if (mask_2d.dim() == 3) {
        mask_2d = mask_2d.select(0, 0);
    }
    TORCH_CHECK(mask_2d.dim() == 2, "SDPA mask must reduce to 2D, got ", mask_2d.dim(), "D");
    TORCH_CHECK(mask_2d.size(0) == seq_q && mask_2d.size(1) == seq_k,
                "SDPA mask shape [", mask_2d.size(0), ",", mask_2d.size(1),
                "] != expected [", seq_q, ",", seq_k, "]");
    if (mask_2d.scalar_type() != at::kHalf) mask_2d = mask_2d.to(at::kHalf);
    if (mask_2d.device().type() != c10::DeviceType::CPU) mask_2d = mask_2d.to(at::kCPU);
    mask_2d = mask_2d.contiguous();

    int64_t seq_k_aligned = Align(seq_k, 16);
    // Pad the beyond-kv_seq columns with -inf (masked), NOT 0 (attended): those columns map to
    // key slots [seq_k, seq_k_aligned) that hold stale cache K/V. With 0 the kernel attends them,
    // inflating the softmax denominator (½-magnitude bug on the wall-oss denoise). -inf masks them.
    at::Tensor mask_padded = (seq_k_aligned != seq_k)
        ? at::constant_pad_nd(mask_2d, {0, seq_k_aligned - seq_k},
                              -std::numeric_limits<float>::infinity())
        : mask_2d;

    // Route B: copy into the shape-keyed stable slot so graph-mode DMA can
    // bake its address at BUILD and have it stay valid across REPLAYs. Publish
    // directly from CPU: a temporary device upload followed by host-backed device
    // copy_ adds an unnecessary allocation and two cache-maintenance passes.
    at::Tensor slot = stable_cache.stable_slot(
        seq_q, seq_k_aligned, mask_padded.options().device(at::kPrivateUse1), ordinal);
    slot.copy_(mask_padded);
    return {slot, 4};  // MASK_2D, stable slot
}

// device side: DMA prepared mask DDR → SPM (batch-compatible).
void sdpa_dma_mask_to_spm(
    const PreparedMask &mask,
    uint32_t sdpa_mask_off,
    int64_t seq_q, int64_t seq_k,
    int num_cores)
{
    if (mask.mask_type <= 1) return;  // MASK_NONE or MASK_LTM — no DMA needed

    int64_t seq_k_v16 = CeilDiv(seq_k, (int64_t)16);
    int64_t mask_elements = seq_q * seq_k_v16 * 16;

    // mask.ddr_tensor is the stable Route B slot (see sdpa_prepare_mask);
    // DMA src is safe to bake. Graph-mode broadcast DMA replaces the legacy
    // rpu_launch_ddr2spm_multicore here — eliminates the last graph-mode
    // legacy launcher in src/ops/.
    if (graph_dma::active()) {
        rpu_launch_ddr_broadcast_spm_dma(
            mask.ddr_tensor, /*src_offset_elements=*/0, mask_elements,
            SPM_ALLOC.addr(0, sdpa_mask_off), num_cores);
    } else {
        // Immediate-mode fallback for non-graph callers (currently none — the
        // helper is only reached from build_layer_subgraph). Kept for safety.
        rpu_launch_ddr_broadcast_spm_dma_immediate(
            mask.ddr_tensor.data_ptr<c10::Half>(), mask_elements,
            SPM_ALLOC.addr(0, sdpa_mask_off), num_cores);
    }
}

// Legacy combined API: prepare + DMA in one call.
int sdpa_load_mask_to_spm(
    const c10::optional<at::Tensor> &attn_mask,
    bool is_causal,
    uint32_t sdpa_mask_off,
    int64_t seq_q, int64_t seq_k,
    int num_cores,
    at::Tensor* out_mask_ddr_ref,
    SdpaStableMaskCache& stable_cache)
{
    if (out_mask_ddr_ref) *out_mask_ddr_ref = at::Tensor();

    PreparedMask prepared = sdpa_prepare_mask(
        attn_mask, is_causal, seq_q, seq_k, stable_cache);

    if (out_mask_ddr_ref && prepared.ddr_tensor.defined()) {
        *out_mask_ddr_ref = prepared.ddr_tensor;
    }

    sdpa_dma_mask_to_spm(prepared, sdpa_mask_off, seq_q, seq_k, num_cores);
    return prepared.mask_type;
}
