#include "rhino_launch_buffer.h"

#include "rhino_launch_program.h" // for Program_t
#include "rhino_launch_queue.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"  // eager linear stages through the SPM arena
#include "rpu_linear_tiling.h"  // host-side generated-tile selection
#include "rpu_qwen3vl_linear_contracts.h"
#include "rpu_specialized_linear_contracts.h"
#include "rpu_hyvla_gateup_resident.h"
#include "execution_coordinator.h"
#include "pi05_execution_topology.h"  // Action MLP width per lane count
#include <ATen/MemoryOverlap.h>
#include <c10/util/Half.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>   // for vector

using namespace at;
using namespace ::rhino_lkn;

#define NUM_CORES 8

static GraphKernelRegisterWriter wall_precision_registers(
    KernelId kernel_id, bool fp16,
    std::vector<GraphDdrRegisterOperandSpec> operands) {
  if (fp16) {
    operands.erase(std::remove_if(operands.begin(), operands.end(),
        [](const auto& operand) {
          return operand.abi.role == GraphDdrRegisterRole::PerChannelScale;
        }), operands.end());
    for (auto& operand : operands) {
      if (operand.abi.role == GraphDdrRegisterRole::Int8ModelWeight)
        operand.abi.role = GraphDdrRegisterRole::ModelWeight;
    }
  }
  // Resident FP16 kernels can be entirely SPM-backed. Let GET_KERNEL apply
  // their intrinsic-no-DDR policy instead of staging an empty typed-DDR set.
  if (operands.empty()) return {};
  return RpuKernelGraph::active().stage_kernel_ddr_registers(
      kernel_id, std::move(operands));
}

// ============================================================================
// Thread-local Output Tensor Cache for Linear
// ============================================================================
// 对于推理场景，output shape 通常是固定的，通过缓存避免重复分配
// ============================================================================

// Output tensor cache removed: key collision (batch<<32|out_features) caused
// DDR coherency bugs when multiple linears share the same output shape (e.g.
// k_proj and v_proj both with out_features=256).

at::Tensor rpu_retain_linear_quant_scale(
    const at::Tensor& weight,
    const at::Tensor& scale, int64_t num_cores) {
  if (!scale.defined() || weight.scalar_type() != at::kByte ||
      scale.scalar_type() != at::kHalf) {
    return scale;
  }
  TORCH_CHECK(
      scale.dim() == 2 &&
          scale.device().type() == c10::DeviceType::PrivateUse1 &&
          scale.is_contiguous(),
      "W4 pgrp scale must be a contiguous 2D device tensor");

  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES,
              "W4 pgrp scale core count must be in [1,8]");
  const int64_t kAlignmentBytes =
      std::lcm(int64_t{NUM_CORES * 512}, int64_t{num_cores * 512});
  const uint64_t source_addr =
      RpuGetDevAddr(scale.data_ptr<c10::Half>());
  if (source_addr % kAlignmentBytes == 0) return scale;

  const int64_t kAlignmentElements =
      kAlignmentBytes / static_cast<int64_t>(sizeof(c10::Half));
  auto storage = at::empty(
      {scale.numel() + kAlignmentElements}, scale.options());
  const uint64_t storage_addr =
      RpuGetDevAddr(storage.data_ptr<c10::Half>());
  const int64_t byte_offset = static_cast<int64_t>(
      (kAlignmentBytes - (storage_addr % kAlignmentBytes)) %
      kAlignmentBytes);
  TORCH_INTERNAL_ASSERT(
      byte_offset % static_cast<int64_t>(sizeof(c10::Half)) == 0);
  auto aligned = storage
      .narrow(0, byte_offset / sizeof(c10::Half), scale.numel())
      .view(scale.sizes());
  aligned.copy_(scale);
  TORCH_INTERNAL_ASSERT(
      RpuGetDevAddr(aligned.data_ptr<c10::Half>()) % kAlignmentBytes == 0);
  return aligned;
}

at::Tensor rpu_retain_nvfp4_tile_scale_candidate(const at::Tensor& scale) {
  TORCH_CHECK(!RpuKernelGraph::has_active(), "Tile scales must be retained before Graph recording");
  TORCH_CHECK(scale.defined() && scale.scalar_type() == at::kByte &&
                  scale.device().type() == c10::DeviceType::PrivateUse1 &&
                  scale.dim() == 4 && scale.size(0) > 0 && scale.size(1) > 0 &&
                  scale.size(2) == 8 && scale.size(3) == 512 && scale.is_contiguous(),
              "Tile scales require the explicit [N64,K128,8,512] byte layout");
  constexpr uint64_t alignment = 4096;
  if (RpuGetDevAddr(scale.data_ptr()) % alignment == 0) return scale;
  auto storage = at::empty({scale.numel() + int64_t(alignment)}, scale.options());
  const uint64_t address = RpuGetDevAddr(storage.data_ptr());
  const int64_t offset = (alignment - address % alignment) % alignment;
  auto aligned = storage.narrow(0, offset, scale.numel()).view(scale.sizes());
  aligned.copy_(scale);
  TORCH_INTERNAL_ASSERT(RpuGetDevAddr(aligned.data_ptr()) % alignment == 0);
  return aligned;
}

namespace {
constexpr size_t kPi05ResidentW8PerCore = 524288;

}  // namespace






namespace {
constexpr size_t kGr00tFf1ResidentW8PerCore = 1179648;

}  // namespace




namespace {
}  // namespace










// Optional genuine generated ACC16 pairs; the ACC32 ABI remains independent.





// G05 W8A16 Action variants retain the generic W8 ACC32 arithmetic.

// Optional exact G05 mixed profile: W8 attention gate + K/V owner, ACC16, no fanout.























// Helper: check shapes and produce useful error messages
static void check_linear_shapes(const Tensor &input, const Tensor &weight,
                                const c10::optional<Tensor> &bias_opt) {
  TORCH_CHECK(input.options().dtype() == at::kHalf,
              "rpu_linear: only half supported");
  if (weight.dim() != 2) {
    TORCH_CHECK(false, "weight must be 2-D (out_features, in_features), got ",
                weight.dim(), "D");
  }
  if (input.dim() < 1) {
    TORCH_CHECK(false, "input must have at least 1 dim, got ", input.dim(),
                "D");
  }
  int64_t in_features = weight.size(1);
  if (input.size(-1) != in_features) {
    TORCH_CHECK(false, "The last dimension of input (", input.size(-1),
                ") does not match weight.size(1) (in_features=", in_features,
                ")");
  }
  if (bias_opt.has_value()) {
    const Tensor &bias = bias_opt.value();
    TORCH_CHECK(bias.dim() <= 1, "bias must be 1-D or scalar (got ", bias.dim(),
                "D)");
    if (bias.dim() == 1) {
      TORCH_CHECK(bias.size(0) == weight.size(0), "bias length (", bias.size(0),
                  ") must equal out_features (", weight.size(0), ")");
    }
  }
}

// Row partition: 按 K 维度切分 weight
at::Tensor tp_row_swizzle_mc_weight(
        const at::Tensor& w,
        int64_t num_cores,
        int64_t dwidth)
{
    TORCH_CHECK(w.dim() == 2, "w must be 2D");
    auto sizes = w.sizes();
    int64_t N = sizes[0];
    int64_t K = sizes[1];

    int64_t num_ele_32B = 32 / dwidth;

    TORCH_CHECK(N % 16 == 0, "N must be divisible by 16");
    TORCH_CHECK(K % (num_ele_32B * num_cores) == 0,
                "K must be divisible by num_ele_32B * num_cores");

    // new shape = (N/16, 16, num_cores, K/num_ele_32B/num_cores, num_ele_32B)
    std::vector<int64_t> new_shape = {
        N / 16,
        16,
        num_cores,
        K / num_ele_32B / num_cores,
        num_ele_32B
    };

    at::Tensor v = w.view(new_shape);

    // permute(0, 3, 2, 1, 4)
    at::Tensor p = v.permute({0, 3, 2, 1, 4}).reshape({N, K});

    return p.contiguous();
}

// Col partition: 按 N 维度切分 weight
at::Tensor tp_col_swizzle_mc_weight(
        const at::Tensor& w,
        int64_t num_cores,
        int64_t dwidth)
{
    TORCH_CHECK(w.dim() == 2, "w must be 2D");
    auto sizes = w.sizes();
    int64_t N = sizes[0];
    int64_t K = sizes[1];

    int64_t num_ele_32B = 32 / dwidth;

    TORCH_CHECK(N % (16 * num_cores) == 0, "N must be divisible by 16 * num_cores");
    TORCH_CHECK(K % num_ele_32B == 0, "K must be divisible by num_ele_32B");

    // new shape = (num_cores, N/16/num_cores, 16, K/num_ele_32B, num_ele_32B)
    std::vector<int64_t> new_shape = {
        num_cores,
        N / 16 / num_cores,
        16,
        K / num_ele_32B,
        num_ele_32B
    };

    at::Tensor v = w.view(new_shape);

    // permute(1, 3, 0, 2, 4)
    at::Tensor p = v.permute({1, 3, 0, 2, 4}).reshape({N, K});

    return p.contiguous();
}






// The payload, scale operand, local shape and grid of one Action NVFP4 v2
// projection, defined with its launcher below; the fused Q + KV1 pair owner
// checks the Q projection against the same plan.
struct ActionNvfp4V2Plan {
  KernelId id;
  bool spm_scaled;
  const at::Tensor* block_scale;
  int64_t ln, lk;
  uint16_t gx, gy;
};
static ActionNvfp4V2Plan plan_action_nvfp4_v2(
    const at::Tensor& weight, const at::Tensor& scale, int64_t rows, int64_t n,
    int64_t k, int partition, int cores, bool linear_acc32, bool pi05,
    const at::Tensor& tile_scale, uint32_t spm_scale, int db_candidate = 0);





Tensor cpu_fallback_linear(const Tensor &input, const Tensor &weight,
                           const c10::optional<Tensor> &bias_opt) {
  // 零拷贝 fallback 到 CPU
  auto cpu_input = rpu_to_cpu_zerocopy(input);
  auto cpu_weight = rpu_to_cpu_zerocopy(weight);
  Tensor cpu_bias;
  if (bias_opt.has_value()) {
    cpu_bias = rpu_to_cpu_zerocopy(*bias_opt);
  }

  // 预分配 device 输出
  std::vector<int64_t> out_sizes = input.sizes().vec();
  out_sizes.back() = weight.size(0);
  auto result = at::empty(out_sizes, input.options());
  auto cpu_result = rpu_to_cpu_zerocopy(result);

  // 使用 addmm_out 或 mm_out 直接写入共享内存
  // linear: output = input @ weight.T + bias
  auto input_2d = cpu_input.dim() == 2 ? cpu_input : cpu_input.view({-1, input.size(-1)});
  auto result_2d = cpu_result.dim() == 2 ? cpu_result : cpu_result.view({-1, weight.size(0)});

  if (bias_opt.has_value()) {
    // result = input @ weight.T + bias
    at::mm_out(result_2d, input_2d, cpu_weight.t());
    result_2d.add_(cpu_bias);
  } else {
    at::mm_out(result_2d, input_2d, cpu_weight.t());
  }

  return result;
}


// ---------------------------------------------------------------------------
// Linear via the generated FP16 ACC32 SPM kernels, operands moved by DMA.  The
// The DDR-facing launcher name is kept for its call sites, but computation is
// always staged through the generated SPM auto-tile family.
//
// Both directions are DMA, and both modes (graph-recorded and eager) run the
// same code: the graph DMA wrappers fall back to their `_immediate` twins when
// no graph scope is active.
//
//   col partition (N%128==0):  broadcast X -> GEMM -> all_gather -> ONE core-0
//     SPM->DDR copy. all_gather turns the per-core column blocks into the full
//     [m, N] row layout in SPM, so the write-back is a single contiguous DMA
//     with no host work — which is what makes this replay-safe.
//
//   row partition (N%128!=0):  EAGER ONLY. Each core needs a strided column
//     slice of X and a DMA moves contiguous blocks only, so the repack is a host
//     memcpy; the cross-core partial sums are likewise reduced on the host. Host
//     work does not replay. No graph-mode caller exists (the only one is the
//     SigLIP projector, which is col) — making it replay-safe would mean one DMA
//     per row per core on the way in, plus all_reduce with a zeroed residual on
//     the way out.
//
// Staging is DMA, never memcpy-into-SPM: there is no coherency guarantee between
// the host and GlobalSPM (SPM_ALLOC.cpu_ptr() has no other user in the tree and
// Buffer_t / GlobalSPM_t export no flush/invalidate).
//
// M is chunked so one chunk fits whatever SPM the live fused subsystems left
// free — this can run right after a fused BUILD has taken most of it. There is
// no CPU fallback when even one row does not fit: the weight reaching this
// function is already swizzled, so a CPU GEMM would be silently wrong (P1).
// ---------------------------------------------------------------------------
// DDR-only version: Input, Output, Bias, Weight all in DDR
// partition: 0 = row (按K切分), 1 = col (按N切分)
// NOTE: weight must be pre-transformed using rpu_transform_linear_weight() or
//       Python-side convert_model_for_rpu() before calling this function
namespace {
KernelId autotile_linear_acc32_kernel_id(bool is_fp16, const rpu_pl_tiling::TilePick& tile);

void validate_parallel_linear_geometry(
    int64_t M, int64_t N, int64_t K, int64_t partition, int64_t num_cores) {
  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES,
              "parallel Linear num_cores must be in [1,8], got ", num_cores);
  TORCH_CHECK(partition == 0 || partition == 1,
              "parallel Linear partition must be row(0) or col(1), got ", partition);
  TORCH_CHECK(M > 0 && N > 0 && K > 0 && N % 16 == 0 && K % 16 == 0,
              "parallel Linear requires positive M and 16-aligned N/K; got ",
              M, ",", N, ",", K);
  TORCH_CHECK(M <= INT32_MAX && N <= INT32_MAX && K <= INT32_MAX,
              "parallel Linear dimensions exceed the signed tile-selector ABI");
  TORCH_CHECK((partition == 0 ? K : N) % (16 * num_cores) == 0,
              "parallel Linear partition dimension must be divisible by 16*num_cores; got ",
              "N=", N, " K=", K, " partition=", partition, " cores=", num_cores);
}

void validate_parallel_linear_grid(size_t rows, size_t cols,
                                   size_t tile_m, size_t tile_n) {
  TORCH_CHECK(tile_m > 0 && tile_n > 0 &&
                  (rows - 1) / tile_m < UINT16_MAX &&
                  (cols - 1) / tile_n < UINT16_MAX,
              "parallel Linear grid exceeds the uint16 launch ABI");
}

// An eager col-partition DDR Linear is a short fixed sequence of device steps:
// bias scatter, then per row chunk an input broadcast, the GEMM, the
// all-gather and the write-back. Issued one by one, every step is its own
// synchronous SDK submission. Each small step incurs its own SDK round-trip overhead,
// so issuing steps individually dominates small eager Linear calls regardless of core count, M or weight size
// (lane H, 2026-11-10). Recording the steps in a private, signature-less
// Graph scope runs them as one non-replayable one-shot batch on the
// QueueCache queues, the path the runtime contract reserves for one-shot
// work, so the call pays one round trip instead of one per step.
//
// Only used when no Graph is on the active stack: inside a capture, a replay
// or a PASSTHROUGH suffix the launcher keeps its existing per-step behaviour.
// The scope is per core count so core/DMA channel admission matches num_cores.
using EagerLinearBatch = ScopedEagerAtomicBatch;
}

// Public W4 DDR projection uses the same pgrp ABI as fused decoder projections.
// Validate before allocating/staging so a malformed packed shape cannot become
// a half-width activation DMA or launch with an undersized scale payload.
static void check_linear_w4a16_operands(
    const Tensor& input, const Tensor& weight, const Tensor& scale,
    const c10::optional<Tensor>& bias_opt, int64_t num_cores = NUM_CORES,
    int64_t logical_out_features = -1) {
  TORCH_CHECK(!graph_dma::active(),
              "linear_w4a16: fresh DDR operands require eager execution");
  TORCH_CHECK(input.dim() >= 1 && weight.dim() == 2,
              "linear_w4a16: input must have at least one dimension and weight be 2-D");
  TORCH_CHECK(input.scalar_type() == at::kHalf && weight.scalar_type() == at::kByte,
              "linear_w4a16: input must be FP16 and packed weight UINT8");
  TORCH_CHECK(input.device().type() == at::kPrivateUse1 &&
                  weight.device() == input.device(),
              "linear_w4a16: input and weight must share an RPU device");
  const int64_t k = input.size(-1);
  const int64_t n = logical_out_features < 0 ? weight.size(0) : logical_out_features;
  TORCH_CHECK(k > 0 && k % 32 == 0 && weight.size(1) == k / 2,
              "linear_w4a16: packed weight requires logical K divisible by 32");
  TORCH_CHECK(weight.is_contiguous(),
              "linear_w4a16: pgrp packed weight must be contiguous");
  validate_parallel_linear_geometry(input.numel() / k, n, k, 1, num_cores);
  const int64_t physical_n = ((n / num_cores + 31) / 32 * 32) * num_cores;
  TORCH_CHECK(weight.size(0) == physical_n,
              "linear_w4a16: weight rows must include per-core N32 padding, expected ",
              physical_n, ", got ", weight.size(0));
  TORCH_CHECK(scale.defined() && scale.device() == input.device() &&
                  scale.scalar_type() == at::kHalf && scale.dim() == 2 &&
                  scale.size(0) == 32 && scale.is_contiguous(),
              "linear_w4a16: scale must be contiguous device FP16 pgrp G32 payload");
  const int64_t scale_elements = ((k / 32 + 3) / 4) *
      ((n / num_cores + 63) / 64) * num_cores * 4 * 64;
  TORCH_CHECK(scale.numel() == scale_elements,
              "linear_w4a16: controller-striped scale payload has ", scale.numel(),
              " elements, expected ", scale_elements);
  if (bias_opt.has_value()) {
    const auto& bias = *bias_opt;
    TORCH_CHECK(bias.device() == input.device() &&
                    bias.scalar_type() == at::kHalf && bias.dim() == 1 &&
                    bias.numel() == n && bias.is_contiguous(),
                "linear_w4a16: bias must be contiguous device FP16 [N]");
  }
}

void rpu_launch_linear_ddr_kernel(const at::Tensor &input, const at::Tensor &weight,
                                  at::Tensor &output, const at::Tensor &bias,
                                  bool has_bias, int partition,
                                  const uint64_t *live_dst_base,
                                  int64_t dst_offset_bytes,
                                  const uint64_t *live_bias_base,
                                  int num_cores,
                                  const at::Tensor& weight_scale,
                                  c10::optional<bool> linear_acc32,
                                  const LinearConv1dSlab *conv_slab,
                                  GeluMode epilogue_gelu) {
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2,
              "rpu_linear DDR launcher requires rank-2 input/weight/output");
  const bool w4a16 = weight.scalar_type() == at::kByte;
  const bool w8a16 = weight.scalar_type() == at::kChar;
  if (w4a16) {
    TORCH_CHECK(partition == 1,
                "rpu_linear W4A16 DDR supports eager col partition only");
    check_linear_w4a16_operands(input, weight, weight_scale,
        has_bias ? c10::optional<Tensor>(bias) : c10::optional<Tensor>{},
        num_cores, output.size(1));
  }
  const int64_t logical_k = w4a16 ? input.size(1) : weight.size(1);
  // Rows of `output`: one per input row for a GEMM, one per convolution window
  // for the slab. The slab's `input` is [L, C], so it is NOT the M axis.
  const int64_t halo =
      conv_slab ? (conv_slab->taps - 1) * conv_slab->dilation : 0;
  const int64_t logical_m = conv_slab ? output.size(0) : input.size(0);
  validate_parallel_linear_geometry(
      logical_m, output.size(1), logical_k, partition, num_cores);
  if (conv_slab) {
    // Everything the slab route cannot express, refused here. A dilation the
    // registers cannot encode must not fall through to a dilation-1 answer.
    TORCH_CHECK(conv_slab->taps == 7 && conv_slab->dilation == 1,
                "rpu_linear conv slab: only taps=7 dilation=1 is implemented "
                "(the kernel's A-operand pitch is a single per-row stride, so a "
                "dilated tap's extra t*(d-1)*C offset has nowhere to live); got "
                "taps=", conv_slab->taps, " dilation=", conv_slab->dilation);
    TORCH_CHECK(conv_slab->channels > 0 && conv_slab->channels % 16 == 0,
                "rpu_linear conv slab: channels must be positive and "
                "16-aligned, got ", conv_slab->channels);
    TORCH_CHECK(logical_k == conv_slab->taps * conv_slab->channels,
                "rpu_linear conv slab: weight K (", logical_k, ") must be "
                "taps*channels (", conv_slab->taps * conv_slab->channels, ")");
    TORCH_CHECK(input.size(1) == conv_slab->channels,
                "rpu_linear conv slab: input must be the compact [L, C] "
                "activation, got row width ", input.size(1), " for C=",
                conv_slab->channels);
    TORCH_CHECK(input.size(0) == logical_m + halo,
                "rpu_linear conv slab: input length (", input.size(0), ") must "
                "be M + (taps-1)*dilation (", logical_m + halo, ")");
    TORCH_CHECK(input.is_contiguous(),
                "rpu_linear conv slab: the compact activation must be "
                "contiguous — the staging DMA moves whole rows");
    TORCH_CHECK(partition == 1 && !w8a16 && !w4a16,
                "rpu_linear conv slab: FP16 col partition only");
    TORCH_CHECK(output.size(1) == weight.size(0),
                "rpu_linear conv slab: output width must be weight N");
  } else {
    TORCH_CHECK(input.size(1) == logical_k &&
                    output.size(0) == input.size(0) &&
                    (w4a16 || output.size(1) == weight.size(0)),
                "rpu_linear DDR input/weight/output geometry mismatch");
  }
  TORCH_CHECK(input.scalar_type() == at::kHalf,
              "rpu_linear: input must be Half, got ", input.scalar_type());
  TORCH_CHECK(weight.scalar_type() == at::kHalf || w8a16 || w4a16,
              "rpu_linear: weight must be Half, scaled Int8 or packed W4, got ", weight.scalar_type());
  if (w8a16) {
    TORCH_CHECK(partition == 1 && !graph_dma::active(),
                "rpu_linear W8A16 DDR supports eager col partition only");
    TORCH_CHECK(weight.size(1) % 32 == 0,
                "rpu_linear W8A16 col-swizzle requires K divisible by 32");
    TORCH_CHECK(weight_scale.defined() &&
                    weight_scale.device() == input.device() &&
                    weight_scale.scalar_type() == at::kHalf &&
                    weight_scale.dim() == 1 &&
                    weight_scale.numel() == weight.size(0) &&
                    weight_scale.is_contiguous(),
                "rpu_linear W8A16 requires contiguous device FP16 scale [N]");
  } else if (!w4a16) {
    TORCH_CHECK(!weight_scale.defined(), "FP16 linear does not take a W8 scale");
  }
  TORCH_CHECK(output.scalar_type() == at::kHalf,
              "rpu_linear: output must be Half, got ", output.scalar_type());
  TORCH_CHECK(output.is_contiguous(), "rpu_linear: output must be contiguous");

  const bool use_acc32 = linear_acc32.value_or(!w8a16 && !w4a16);
  const bool in_graph = graph_dma::active();
  if (conv_slab) {
    // The acc16 SPM->SPM kernel takes no input pitch (it derives the A address
    // from local_k alone), so it cannot read a compact slab.
    TORCH_CHECK(use_acc32,
                "rpu_linear conv slab: requires the ACC32 tiled kernel — the "
                "ACC16 path derives its A address from local_k and has no "
                "runtime input pitch to point at a compact row");
    // The staging DMA's source address is baked at BUILD on this path, and the
    // caller's compact activation is produced fresh per forward.
    TORCH_CHECK(!in_graph,
                "rpu_linear conv slab: eager only (the input staging DMA is "
                "fixed, so REPLAY would gather from the previous forward's "
                "activation)");
  }
  TORCH_CHECK(partition != 0 || !in_graph,
              "rpu_linear: row partition is eager-only — its per-core input "
              "slice is strided (DMA moves contiguous blocks only) and its "
              "cross-core reduce runs on the host, neither of which replays. "
              "Use a valid col-partition shape for the selected cores or the fused "
              "rpu_launch_linear_spm_to_spm_acc16_kernel.");
  // The epilogue runs on each core's own output block before the gather. A
  // row-partition core holds partial sums there, so GELU would be wrong.
  TORCH_CHECK(epilogue_gelu == GeluMode::NONE ||
                  (epilogue_gelu == GeluMode::ERF && partition != 0),
              "rpu_linear: only the exact-ERF GELU epilogue on a col partition "
              "is implemented");
  // The row path's write-back is a host reduce, not a DMA — there is no DMA
  // destination to rebind, so a live base there would silently do nothing.
  TORCH_CHECK(live_dst_base == nullptr || partition != 0,
              "rpu_linear: live_dst_base is only meaningful for the "
              "col-partition write-back DMAs (row partition reduces on host)");
  // Graph-mode operand-stability gate.
  //
  // BOTH DDR operands of the col path are baked into kd_buf at BUILD: the input
  // upload below is the FIXED `rpu_launch_ddr_broadcast_spm_dma(xp + row0*k, …)`
  // and has no mutable twin, and the write-back only gets one when the caller
  // hands over live_dst_base. REPLAY refreshes a fixed node's addresses only on
  // the full-rebuild path; the sync-only fast path (which a single-segment graph
  // always takes) leaves the BUILD-time address frozen — see the ⚠️ Fixed DMA
  // trap comment on launch_segment_sync_only, graph_runtime_execute.cpp. A
  // caller whose tensors are fresh per forward therefore reads AND writes the
  // PREVIOUS forward's DDR, silently, in both directions.
  //
  // There is deliberately no `live_src_base` twin: no caller needs one. The only
  // in-tree graph-mode caller is the SigLIP projector, whose input is the
  // per-shape `temp_ddr_slots_[{seq_len,h}]` the model owns for exactly this
  // reason and whose output already rides live_dst_base. The two eager callers
  // (`rpu_linear` for aten::linear, and `linear_with_partition`) allocate their
  // output with a fresh `at::empty` per call, so a src parameter alone could not
  // make either correct — the dst would still be baked, and C-1
  // (docs/pitfalls.md) additionally requires keep_alive on any operand a graph
  // dereferences after the caller returned. Refuse the case loudly instead of
  // shipping a parameter nothing routes.
  //
  // Passing live_dst_base is therefore also the caller's assertion that `input`
  // is replay-stable. If you add a graph-mode caller whose input drifts, add the
  // live_src_base twin then — with a caller to route it to.
  TORCH_CHECK(!in_graph || live_dst_base != nullptr,
              "rpu_linear: recorded inside a graph capture by a caller that did "
              "not hand over a live write-back base (live_dst_base). Both DDR "
              "operands are baked at BUILD on this path, so REPLAY would "
              "silently read the input from — and write the result to — the "
              "PREVIOUS forward's buffers. Either give this launcher "
              "replay-stable operands and pass live_dst_base (see the SigLIP "
              "projector, src/fused/rpu_siglip_model.cpp), or call it outside "
              "the capture scope.");

  const size_t a_dwidth = input.element_size();  // fp16 = 2 bytes
  const size_t m = static_cast<size_t>(logical_m);
  const size_t k = static_cast<size_t>(logical_k);
  const size_t n = output.size(1);
  const size_t local_n = (partition == 0) ? n : n / num_cores;
  const size_t local_k = (partition == 0) ? k / num_cores : k;
  // Halves between consecutive A rows. For the slab this is C, so tap t of row
  // m reads row m+t of the same staged block (the conv identity); for a GEMM it
  // is the full K the row occupies.
  const size_t in_pitch = conv_slab ? static_cast<size_t>(conv_slab->channels)
                                    : local_k;

  c10::Half *xp = input.data_ptr<c10::Half>();
  c10::Half *yp = output.data_ptr<c10::Half>();
  void *wp = weight.data_ptr();
  c10::Half *bp = has_bias ? bias.data_ptr<c10::Half>() : nullptr;

  // Row partition: bias must NOT go through the kernel. Every core would add the
  // full bias and the cross-core reduce below then sums it num_cores times
  // (measured: output + 7*bias). This DDR path adds it once after reduction.
  // Direct SPM callers instead own the per-core bias distribution.
  const bool kernel_applies_bias = has_bias && partition != 0;

  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  // mark/release, NOT reset_temporary(): a fused subsystem's temporaries may be
  // live and reset_temporary() would wipe them too.
  SpmAllocator::ScopedTemporary spm_scope;

  // Per core, per row: x + the GEMM's own y, plus (col) the all-gathered
  // full-width row every core ends up holding.
  size_t row_bytes =
      (in_pitch + local_n + (partition == 0 ? 0 : n)) * a_dwidth;
  const size_t bias_bytes =
      kernel_applies_bias ? Align(local_n * a_dwidth, SpmAllocator::ALIGN) : 0;
  // The slab's halo rows are read by the last window of a chunk but start no
  // window of their own, so they are a fixed surcharge, not a per-row cost.
  const size_t halo_bytes = static_cast<size_t>(halo) * in_pitch * a_dwidth;
  const size_t slack =
      bias_bytes + halo_bytes + 3 * SpmAllocator::ALIGN;  // per-alloc round-up
  size_t free_bytes = SPM_ALLOC.free_space();
  if (w8a16 || w4a16) {
    constexpr size_t budget = SpmAllocator::SPM_PLANNING_BUDGET &
        ~(SpmAllocator::ALIGN - 1);
    const size_t used = SPM_ALLOC.total_used();
    TORCH_CHECK(used <= budget,
                "rpu_linear quantized: existing SPM exceeds the shared planning budget");
    free_bytes = std::min(free_bytes, budget - used);
  }

  // The col path's all-gather landing zone (the `+ n` term above) dominates a
  // vocab-width GEMV: at N=151936 it is 297 KB on its own, more than the SPM
  // left free once a fused decoder graph holds its persistent buffers. That is
  // a REGRESSION vs the DDR kernel this replaced (it needed no SPM at all) and
  // it bites the eager prefill lm_head — qwen3-1.7b M=1 K=2048 died here while
  // 0.6b/4b happened to still fit.
  //
  // A single eager row never needs the landing zone: let each core DMA its OWN
  // column block straight to DDR. Also use this path when the landing zone
  // does not fit. For a SINGLE row the per-core
  // blocks are exactly that row's contiguous column slices, so the core-major
  // scatter lands them precisely where the gathered copy would have — hence
  // m_chunk is pinned to 1 on this path. Keep the existing captured-Graph and
  // multi-row selection unless the landing zone cannot fit; their general
  // core-major blocks need the gather to restore row-major output.
  bool col_scatter = false;
  if (partition != 0 &&
      ((!in_graph && m == 1) || free_bytes <= slack + row_bytes)) {
    col_scatter = true;
    row_bytes = (in_pitch + local_n) * a_dwidth;
  }
  // Eager multi-row col GEMM whose landing zone splits M into more chunks than
  // the rows alone would need: each chunk re-reads the whole weight, so write
  // the chunk back with one per-row scatter batch instead of gathering it. Each
  // row's values come from the same kernel either way; only the DMA route moves.
  // The per-row batch issues m*num_cores DMAs where the gather issues one
  // all-gather and one copy per chunk. Each extra DMA has a launch cost.
  // Select the per-row route only if it avoids rereading at least
  // kRowScatterWeightBytesPerDma of the weight matrix per
  // added DMA. The G0.5 0.8B head it was added for (M <= 21, a 248k-row weight,
  // at most 168 DMAs) saves megabytes per DMA. The Qwen3-TTS codec's long-M
  // Linears (tens of thousands of rows) save far less, and the many
  // scatter launches can outweigh the savings on those shapes.
  // The Wall-OSS vision patch_embed (M=1728, a 3 MB weight, 13,824 DMAs) saves
  // 219 bytes per DMA; the route noticeably slowed its TP8 vision pass.
  constexpr size_t kRowScatterWeightBytesPerDma = size_t{256} << 10;
  bool col_scatter_rows = false;
  if (partition != 0 && !col_scatter && !in_graph && !conv_slab &&
      live_dst_base == nullptr) {
    const size_t scatter_row_bytes = (in_pitch + local_n) * a_dwidth;
    const size_t usable = free_bytes - slack;
    const size_t gather_chunk = usable / row_bytes;
    const size_t scatter_chunk =
        std::min<size_t>(usable / scatter_row_bytes, 65535);
    const auto passes = [m](size_t chunk) { return (m + chunk - 1) / chunk; };
    if (gather_chunk > 0 && gather_chunk < m && passes(scatter_chunk) < passes(gather_chunk)) {
      const size_t saved_weight_bytes = (passes(gather_chunk) - passes(scatter_chunk)) *
                                        static_cast<size_t>(weight.nbytes());
      const size_t added_dmas = m * static_cast<size_t>(num_cores);
      if (saved_weight_bytes / added_dmas >= kRowScatterWeightBytesPerDma) {
        col_scatter_rows = true;
        row_bytes = scatter_row_bytes;
      }
    }
  }
  TORCH_CHECK(free_bytes > slack + row_bytes,
              "rpu_linear: free SPM (", free_bytes, " B) cannot hold one row of "
              "M=", m, " K=", k, " N=", n, " (needs ", slack + row_bytes, " B",
              col_scatter ? ", already without the all-gather landing zone)" : ")");
  size_t m_chunk = col_scatter ? 1 : (free_bytes - slack) / row_bytes;
  if (col_scatter_rows) {
    const size_t flush_threshold = ScopedEagerAtomicBatch::default_flush_node_threshold();
    const size_t max_rows_per_batch = std::max<size_t>(
        1, flush_threshold / std::max<size_t>(1, static_cast<size_t>(num_cores)));
    m_chunk = std::min(m_chunk, max_rows_per_batch);
  }
  if (m_chunk > m) m_chunk = m;
  if (m_chunk > 65535) m_chunk = 65535;  // reg8 (local_m) / all_gather reg1 are uint16

  const uint32_t x_addr = SPM_ALLOC.addr(
      0, SPM_ALLOC.alloc_temporary((m_chunk + halo) * in_pitch * a_dwidth));
  const uint32_t y_addr =
      SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(m_chunk * local_n * a_dwidth));
  const uint32_t g_addr =
      (partition == 0 || col_scatter || col_scatter_rows)
          ? 0
          : SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(m_chunk * n * a_dwidth));
  // Eager col partition (including col_scatter_rows): run as one atomic
  // one-shot SDK submission via EagerLinearBatch. Declared after spm_scope, so
  // every SPM temporary of this call outlives the batch, and after col_scatter
  // / col_scatter_rows were chosen from the eager state.
  EagerLinearBatch eager_batch(
      partition != 0 && !RpuKernelGraph::has_active(),
      num_cores);
  uint32_t b_addr = 0;
  if (kernel_applies_bias) {
    b_addr = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(local_n * a_dwidth));
  }
  auto emit_col_bias_upload = [&]() {
    if (!kernel_applies_bias) return;
    // col partition: core c owns columns [c*local_n, (c+1)*local_n) of the bias
    //
    // The weight reaches the kernel as a REGISTER (w_addr), which REPLAY re-syncs
    // via sync_mutable_params — so a set_weights that swaps the weight tensor takes
    // effect. The bias reaches it as a DMA, which sync-only does NOT rebind, so the
    // same swap silently kept feeding the OLD bias. live_bias_base closes that
    // asymmetry for callers that can hand over a live base.
    if (live_bias_base) {
      // Unlike the fixed wrapper, mutable DMA does not publish its source.
      // Publish before it can execute synchronously in the eager path.
      rpu_ddr_flush(bp);
      rpu_launch_ddr_scatter_spm_dma_mutable(live_bias_base,
                                             /*src_offset_bytes=*/0, local_n,
                                             local_n * a_dwidth, b_addr,
                                             num_cores);
    } else {
      rpu_launch_ddr_scatter_spm_dma(bp, local_n, local_n * a_dwidth,
                                     b_addr, num_cores);
    }
  };
  emit_col_bias_upload();

  // Row partition only: DDR staging for the strided input repack and for the
  // per-core partial sums on the way back. Both are host-touched, so both need
  // the BOUNDARY force flush — `rpu_ddr_flush` is gated on
  // g_rpu_ddr_flush_enabled, which is OFF by default, i.e. a no-op. Without the
  // force flush the DMA reads stale/zero staging (measured: every row-partition
  // case wrong, M=1 all zeros) and the host reads stale outputs coming back.
  at::Tensor x_stage, y_stage;
  c10::Half *xs = nullptr, *ys = nullptr;
  if (partition == 0) {
    x_stage = at::empty({(int64_t)(num_cores * m_chunk * local_k)}, input.options());
    y_stage = at::empty({(int64_t)(num_cores * m_chunk * local_n)}, input.options());
    xs = x_stage.data_ptr<c10::Half>();
    ys = y_stage.data_ptr<c10::Half>();
  }

  // Col input and fixed bias are published by their DDR->SPM wrappers in
  // eager and Graph paths. Row repacking reads a device-produced input on the
  // CPU, so acquire the logical range before memcpy even when the optional
  // intra-device flush is disabled. Mutable col bias was published before DMA.
  if (partition == 0) rpu_ddr_flush_force_sized(xp, input.nbytes());
  rpu_ddr_flush(wp);
  if (has_bias && partition == 0) rpu_ddr_flush(bp);

  for (size_t row0 = 0; row0 < m; row0 += m_chunk) {
    const size_t cur_m = (m - row0 < m_chunk) ? (m - row0) : m_chunk;
    const size_t est_chunk_nodes =
        (col_scatter_rows ? cur_m * static_cast<size_t>(num_cores) : 0) + 64;
    if (eager_batch.active() &&
        eager_batch.recorded_node_count() + est_chunk_nodes >
            ScopedEagerAtomicBatch::default_flush_node_threshold()) {
      eager_batch.flush_and_reopen();
      emit_col_bias_upload();
    }
    EagerLinearBatch row_chunk_batch(
        partition == 0 && !in_graph && !RpuKernelGraph::has_active(),
        num_cores);

    if (partition == 0) {
      // core c gets the column slice [c*local_k, (c+1)*local_k) of every row
      for (int c = 0; c < num_cores; ++c) {
        for (size_t r = 0; r < cur_m; ++r) {
          memcpy(xs + (c * cur_m + r) * local_k,
                 xp + (row0 + r) * k + c * local_k,
                 local_k * a_dwidth);
        }
      }
      rpu_ddr_flush_force(xs);
      rpu_launch_ddr_scatter_spm_dma(xs, cur_m * local_k,
                                     cur_m * local_k * a_dwidth,
                                     x_addr, num_cores);
    } else {
      // every core needs the whole rows, already contiguous in the input
      //
      // Slab: the rows this chunk's windows reach are [row0, row0+cur_m+halo),
      // still one contiguous run, so the same flat broadcast stages them — it
      // just moves (cur_m+halo)*C halves instead of cur_m*taps*C.
      rpu_launch_ddr_broadcast_spm_dma(xp + row0 * in_pitch,
                                       (cur_m + halo) * in_pitch,
                                       x_addr, num_cores);
    }

    if (w8a16 || w4a16 || !use_acc32) {
      rpu_launch_linear_spm_to_spm_acc16_kernel(
          x_addr, weight, y_addr, cur_m, n, k, partition, num_cores,
          b_addr, weight_scale, 0, 0, use_acc32);
    } else {
      // The conv-slab route narrows the A-operand row pitch to one channel row
      // while local_k stays taps*channels. Each recorded chunk still obtains
      // its own kernel and typed DDR writer through the shared launcher.
      rpu_launch_linear_spm_to_spm_kernel(
          x_addr, weight, y_addr, cur_m, n, k, partition, num_cores, b_addr,
          static_cast<uint32_t>(in_pitch * a_dwidth));
    }

    if (epilogue_gelu != GeluMode::NONE) {
      // Core c holds columns [c*local_n, (c+1)*local_n) of these rows. GELU is
      // elementwise, so it runs there in place, in the same submission, before
      // the all-gather or scatter write-back.
      rpu_launch_eltwise_unary_spm_kernel(y_addr, y_addr, cur_m * local_n,
                                          ValuOpType::ADD, epilogue_gelu,
                                          num_cores);
    }

    if (partition != 0) {
      // Write-back destination. With live_dst_base the DDR address is bound per
      // replay (mutable DMA) instead of baked at BUILD; the wrapper then does no
      // flush of its own, so mirror the fixed variant's rpu_ddr_flush here to
      // keep coherency behavior identical between the two bindings.
      const int64_t row_dst_off = dst_offset_bytes + (int64_t)(row0 * n * a_dwidth);
      if (live_dst_base) rpu_ddr_flush(yp + row0 * n);
      if (col_scatter) {
        // cur_m == 1: core c holds columns [c*local_n, (c+1)*local_n) of this
        // row, so the core-major scatter IS the row's layout. No gather needed.
        if (live_dst_base) {
          rpu_launch_spm_scatter_ddr_dma_mutable(y_addr, live_dst_base,
                                                 row_dst_off, local_n,
                                                 local_n * a_dwidth, num_cores);
        } else {
          rpu_launch_spm_scatter_ddr_dma(y_addr, yp + row0 * n, local_n,
                                         local_n * a_dwidth, num_cores);
        }
        continue;
      }
      if (col_scatter_rows) {
        // Core c holds row r's columns [c*local_n, (c+1)*local_n) at
        // y_addr + r*local_n; every row is the m == 1 scatter above.
        rpu_launch_spm_scatter_rows_ddr_dma(
            y_addr, yp + row0 * n, static_cast<int64_t>(cur_m),
            static_cast<int64_t>(local_n),
            static_cast<int64_t>(local_n * a_dwidth),
            static_cast<int64_t>(n * a_dwidth),
            static_cast<int64_t>(local_n * a_dwidth), num_cores);
        continue;
      }
      // per-core outputs are different COLUMN blocks of one answer -> concat.
      // (all_reduce_sum is its row-partition counterpart; picking the wrong one
      // is silently wrong, not a crash.)
      rpu_launch_all_gather_spm_kernel(
          y_addr, g_addr, cur_m, local_n, a_dwidth, num_cores,
          rpu_resolve_all_gather_schedule(local_n, a_dwidth));
      if (live_dst_base) {
        rpu_launch_spm_copy_ddr_dma_mutable(g_addr, live_dst_base, row_dst_off,
                                            cur_m * n);
      } else {
        rpu_launch_spm_copy_ddr_dma(g_addr, yp + row0 * n, cur_m * n);
      }
      continue;
    }

    // Row partition (eager only): per-core outputs are full-width PARTIAL SUMS.
    rpu_launch_spm_scatter_ddr_dma(y_addr, ys, cur_m * local_n,
                                   cur_m * local_n * a_dwidth, num_cores);
    if (row_chunk_batch.active()) {
      row_chunk_batch.submit();
    }
    rpu_ddr_flush_force(ys);

    c10::Half* out = yp + row0 * n;
    const size_t cnt = cur_m * local_n;
    for (size_t j = 0; j < cnt; ++j) {
      float acc = 0.0f;
      for (int c = 0; c < num_cores; ++c)
        acc += static_cast<float>(ys[c * cnt + j]);
      out[j] = static_cast<c10::Half>(acc);
    }
    // Bias was withheld from the GEMM (see kernel_applies_bias) so it lands
    // exactly ONCE, here, after the cross-core reduce.
    if (has_bias) {
      for (size_t r = 0; r < cur_m; ++r) {
        c10::Half* orow = out + r * local_n;
        for (size_t col = 0; col < local_n; ++col)
          orow[col] = static_cast<c10::Half>(static_cast<float>(orow[col]) +
                                             static_cast<float>(bp[col]));
      }
    }
    rpu_ddr_flush_force(out);  // host wrote it; publish before the next chunk
  }

  if (eager_batch.active()) {
    eager_batch.submit();
    // The immediate fixed write-backs flush their destination again after the
    // DMA; recorded ones flush only before it. Keep the eager post-flush.
    // Mutable destinations stay the caller's to publish, as before.
    if (live_dst_base == nullptr) {
      for (size_t row0 = 0; row0 < m; row0 += m_chunk)
        rpu_ddr_flush(yp + row0 * n);
    }
  }
}


// Get partition strategy for given weight shape
// Returns: 0=row, 1=col, -1=fallback to CPU
int rpu_get_linear_partition(int64_t in_features, int64_t out_features, int64_t dwidth) {
  int64_t num_ele_32B = 32 / dwidth;

  // Row partition 要求: K % (num_ele_32B * NUM_CORES) == 0, N % 16 == 0
  // Col partition 要求: N % (16 * NUM_CORES) == 0, K % num_ele_32B == 0
  bool can_row = (in_features % (num_ele_32B * NUM_CORES) == 0) && (out_features % 16 == 0);
  bool can_col = (out_features % (16 * NUM_CORES) == 0) && (in_features % num_ele_32B == 0);

  if (can_row && can_col) {
    // Tie-break: col. This is what eager `aten::linear` ASSUMES about any
    // weight handed to it — from the shape alone, it cannot see how the weight
    // was actually swizzled.
    //
    // ⚠️ It is NOT what the Python converter always chooses. `o_proj` /
    // `down_proj` are pinned to ROW by name, and attention projections are
    // swizzled over `attn_num_cores` rather than NUM_CORES, because that is
    // what the fused SPM decoders launch them with. For typical LLM dims both
    // partitions are legal, so those weights disagree with this tie-break
    // when both partitions fit. The converter therefore records its choice on the
    // module and installs a forward that honours it —
    // `runtime/weights.py::_record_linear_layout`. Nothing that reaches this
    // function is allowed to carry a layout this tie-break would misread.
    return 1;
  } else if (can_row) {
    return 0;
  } else if (can_col) {
    return 1;
  } else {
    return -1;  // fallback
  }
}

// Transform weight for device linear kernel
// This should be called once before inference (e.g., in model loading)
// partition: 0=row, 1=col (use rpu_get_linear_partition to determine)
Tensor rpu_transform_linear_weight(const Tensor &weight, int partition) {
  TORCH_CHECK(weight.dim() == 2, "weight must be 2D [out_features, in_features]");
  TORCH_CHECK(partition == 0 || partition == 1, "partition must be 0 (row) or 1 (col)");

  int64_t dwidth = weight.element_size();

  if (partition == 0) {
    return tp_row_swizzle_mc_weight(weight, NUM_CORES, dwidth);
  } else {
    return tp_col_swizzle_mc_weight(weight, NUM_CORES, dwidth);
  }
}

// Main kernel: linear implemented for backend "rpu"
// NOTE: weight is expected to be pre-transformed using rpu_transform_linear_weight()
// The partition parameter must match the transformation applied to weight
Tensor rpu_linear(const Tensor &input, const Tensor &weight,
                  const c10::optional<Tensor> &bias_opt) {
  // return cpu_fallback_linear(input, weight, bias_opt);
#if RPU_PROFILE_ENABLED
  WrapperProfileData wp;
  PROFILE_START();
#endif

  // Basic checks
  check_linear_shapes(input, weight, bias_opt);

  // Decide compute dtype/device
  Device device = input.device();
  ScalarType dtype = input.scalar_type();

  // Ensure contiguous for efficient matmul
  Tensor input_c = input;
  if (!input.is_contiguous()) {
    input_c = input.contiguous();
  }

  // For simplicity: handle no half
  if (dtype != ScalarType::Half) {
    return cpu_fallback_linear(input, weight, bias_opt);
  }

  int64_t in_features = weight.size(1);
  int64_t out_features = weight.size(0);
  int64_t dwidth = input.element_size();  // fp16 = 2 bytes

  // Get partition strategy
  int partition = rpu_get_linear_partition(in_features, out_features, dwidth);
  if (partition < 0) {
    TORCH_WARN_ONCE("Warning: Cannot use multi-core linear for K=", in_features,
                    ", N=", out_features, ". Falling back to CPU.");
    return cpu_fallback_linear(input, weight, bias_opt);
  }

  int64_t batch = 1;
  std::vector<int64_t> leading_shape;
  if (input_c.dim() > 1) {
    leading_shape.assign(input_c.sizes().data(),
                         input_c.sizes().data() + input_c.dim() - 1);
    batch = 1;
    for (auto s : leading_shape)
      batch *= s;
  } else {
    batch = 1;
  }

  Tensor input_2d;
  if (input_c.dim() == 1) {
    input_2d = input_c.unsqueeze(0);
  } else {
    input_2d = input_c.reshape({batch, in_features});
  }

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(wp.preprocess_ms);
#endif

  // NOTE: weight is already pre-transformed, use directly
  // No weight transformation here - should be done in Python before inference

  // Tensor weight_trans = rpu_transform_linear_weight(weight, partition);

  Tensor bias;
  bool has_bias = false;
  if (bias_opt.has_value()) {
    has_bias = true;
    bias = bias_opt.value();
  }

  Tensor out_2d = at::empty({batch, out_features}, input.options());

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(wp.alloc_ms);
  wp.contiguous_ms = 0;  // contiguous 已在 preprocess 阶段完成
#endif

  rpu_launch_linear_ddr_kernel(input_2d, weight, out_2d, bias, has_bias, partition);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(wp.kernel_ms);
#endif

  // Restore output shape - 优化：避免不必要的 reshape
  // 对于最常见的 2D input [batch, in_features]，output 已经是正确的 shape [batch, out_features]
  if (input_c.dim() != 2) {
    if (input_c.dim() == 1) {
      out_2d = out_2d.view({out_features});
    } else {
      leading_shape.push_back(out_features);
      out_2d = out_2d.view(leading_shape);
    }
  }

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(wp.postprocess_ms);
  wp.total_ms = wp.preprocess_ms + wp.alloc_ms + wp.contiguous_ms + wp.kernel_ms + wp.postprocess_ms;
  PROFILE_RECORD_AND_PRINT("linear", g_profile_linear, wp, g_last_kernel_profile);
#endif

  return out_2d;
}

Tensor rpu_linear_with_accumulation(
    const Tensor& input, const Tensor& weight,
    const c10::optional<Tensor>& bias_opt,
    int64_t partition, int64_t num_cores, bool linear_acc32,
    const c10::optional<Tensor>& scale_opt,
    int64_t logical_out_features, bool gelu_erf) {
  RECORD_FUNCTION("rpu::linear_with_accumulation", {});
  TORCH_CHECK(!gelu_erf || partition == 1,
              "linear_with_accumulation: gelu_erf requires the col partition");
  const bool packed = weight.scalar_type() == at::kByte;
  if (packed) {
    TORCH_CHECK(partition == 1,
                "rpu_linear W4A16 DDR supports eager col partition only");
    TORCH_CHECK(scale_opt.has_value(), "packed W4 Linear requires scales");
    check_linear_w4a16_operands(input, weight, *scale_opt, bias_opt, num_cores,
                                logical_out_features);
  } else {
    check_linear_shapes(input, weight, bias_opt);
  }
  TORCH_CHECK(input.device().type() == at::kPrivateUse1 &&
                  weight.device() == input.device(),
              "linear_with_core_count: input and weight must be on the same device");
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
                  (weight.scalar_type() == at::kHalf ||
                   weight.scalar_type() == at::kChar || packed),
              "linear_with_accumulation: FP16 input and FP16/W8/W4 weight required");
  TORCH_CHECK(weight.is_contiguous(),
              "linear_with_core_count: swizzled weight must be contiguous");
  TORCH_CHECK(!graph_dma::active(),
              "linear_with_core_count: fresh DDR operands require execution outside graph capture");

  const int64_t k = packed ? input.size(-1) : weight.size(1);
  const int64_t n = logical_out_features < 0 ? weight.size(0) : logical_out_features;
  TORCH_CHECK(packed || n == weight.size(0),
              "linear_with_accumulation: logical output override is only for padded W4");
  TORCH_CHECK(k > 0, "linear_with_core_count: in_features must be positive");
  const int64_t rows = input.numel() / k;
  validate_parallel_linear_geometry(rows, n, k, partition, num_cores);

  Tensor bias;
  const bool has_bias = bias_opt.has_value();
  if (has_bias) {
    bias = *bias_opt;
    TORCH_CHECK(bias.device() == input.device() &&
                    bias.scalar_type() == at::kHalf &&
                    bias.dim() == 1 && bias.numel() == n && bias.is_contiguous(),
                "linear_with_core_count: bias must be a contiguous FP16 [N] tensor on the input device");
  }
  auto output_shape = input.sizes().vec();
  output_shape.back() = n;
  Tensor input_2d = input.contiguous().view({rows, k});
  Tensor output = at::empty(output_shape, input.options());
  Tensor output_2d = output.view({rows, n});
  const Tensor scale = scale_opt.has_value()
      ? (packed ? rpu_retain_linear_quant_scale(weight, *scale_opt,
                                               num_cores) : *scale_opt)
      : Tensor{};
  rpu_launch_linear_ddr_kernel(
      input_2d, weight, output_2d, bias, has_bias, static_cast<int>(partition),
      nullptr, 0, nullptr, static_cast<int>(num_cores), scale, linear_acc32,
      nullptr, gelu_erf ? GeluMode::ERF : GeluMode::NONE);
  return output;
}

namespace {

constexpr int64_t kTtsCodecLayerNormRows = 16;
constexpr size_t kTtsCodecIm2colBudget = 4ULL << 20;







}  // namespace












Tensor rpu_linear_with_core_count(
    const Tensor& input, const Tensor& weight,
    const c10::optional<Tensor>& bias_opt,
    int64_t partition, int64_t num_cores) {
  TORCH_CHECK(weight.scalar_type() == at::kHalf,
              "linear_with_core_count: weight must be FP16");
  return rpu_linear_with_accumulation(
      input, weight, bias_opt, partition, num_cores, true, c10::nullopt, -1, false);
}

// Dilation-1 1-D convolution over a COMPACT [L, C] activation: the im2col the
// host used to materialise is done by the GEMM kernel's own row addressing (see
// LinearConv1dSlab). The caller uploads L*C halves instead of M*taps*C, which
// for the TTS codec residual stack is 7x less H2D and 7x less device DDR read.
//
// `weight` is the TAP-MAJOR col-swizzled FP16 weight: logical row n holds
// `[t*C + c]`, i.e. Conv1d.weight.permute(0, 2, 1).flatten(1), NOT the
// channel-major `flatten(1)`. Feeding a channel-major weight here is silently
// wrong (both layouts have the same shape), so the TAP-MAJOR requirement is the
// caller's contract — `install_rpu_residual_convolutions` is the one producer.
Tensor rpu_conv1d_slab_with_accumulation(
    const Tensor& input, const Tensor& weight,
    const c10::optional<Tensor>& bias_opt,
    int64_t taps, int64_t dilation, int64_t num_cores) {
  RECORD_FUNCTION("rpu::conv1d_slab_with_accumulation", {});
  TORCH_CHECK(input.device().type() == at::kPrivateUse1 &&
                  weight.device() == input.device(),
              "conv1d_slab: input and weight must be on the same RPU");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2,
              "conv1d_slab: input must be [L, C] and weight [N, taps*C]");
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf,
              "conv1d_slab: FP16 input and FP16 weight required");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
              "conv1d_slab: input and swizzled weight must be contiguous");
  TORCH_CHECK(!graph_dma::active(),
              "conv1d_slab: fresh DDR operands require execution outside graph capture");
  TORCH_CHECK(taps > 0 && dilation > 0,
              "conv1d_slab: taps and dilation must be positive");

  const int64_t channels = input.size(1);
  const int64_t n = weight.size(0);
  TORCH_CHECK(weight.size(1) == taps * channels,
              "conv1d_slab: weight K (", weight.size(1), ") must be taps*C (",
              taps * channels, ") for the tap-major layout");
  const int64_t rows = input.size(0) - (taps - 1) * dilation;
  TORCH_CHECK(rows > 0,
              "conv1d_slab: activation length ", input.size(0),
              " is shorter than the ", (taps - 1) * dilation + 1,
              "-wide dilated kernel");
  validate_parallel_linear_geometry(rows, n, taps * channels, 1, num_cores);

  Tensor bias;
  const bool has_bias = bias_opt.has_value();
  if (has_bias) {
    bias = *bias_opt;
    TORCH_CHECK(bias.device() == input.device() &&
                    bias.scalar_type() == at::kHalf &&
                    bias.dim() == 1 && bias.numel() == n && bias.is_contiguous(),
                "conv1d_slab: bias must be a contiguous FP16 [N] tensor on the input RPU");
  }
  Tensor output = at::empty({rows, n}, input.options());
  const LinearConv1dSlab slab{channels, taps, dilation};
  rpu_launch_linear_ddr_kernel(
      input, weight, output, bias, has_bias, /*partition=*/1,
      nullptr, 0, nullptr, static_cast<int>(num_cores), Tensor{},
      /*linear_acc32=*/true, &slab);
  return output;
}



void rpu_linear_into(const Tensor &input, const Tensor &weight,
                     const c10::optional<Tensor> &bias_opt,
                     Tensor &output, bool linear_acc32) {
  RECORD_FUNCTION("rpu::linear_into", {});
  check_linear_shapes(input, weight, bias_opt);
  TORCH_CHECK(input.scalar_type() == at::kHalf,
              "rpu_linear_into: input must be Half");
  TORCH_CHECK(weight.scalar_type() == at::kHalf,
              "rpu_linear_into: weight must be Half");
  TORCH_CHECK(output.scalar_type() == at::kHalf,
              "rpu_linear_into: output must be Half");
  TORCH_CHECK(input.device().type() == at::kPrivateUse1 &&
                  weight.device().type() == at::kPrivateUse1 &&
                  output.device().type() == at::kPrivateUse1,
              "rpu_linear_into: input, weight, and output must be on device");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "rpu_linear_into: input, weight, and output must be contiguous");

  const int64_t in_features = weight.size(1);
  const int64_t out_features = weight.size(0);
  int64_t batch = 1;
  std::vector<int64_t> output_shape = input.sizes().vec();
  output_shape.back() = out_features;
  TORCH_CHECK(output.sizes() == output_shape,
              "rpu_linear_into: output shape must be ", output_shape,
              ", got ", output.sizes());

  std::vector<int64_t> leading_shape;
  if (input.dim() > 1) {
    leading_shape.assign(input.sizes().data(),
                         input.sizes().data() + input.dim() - 1);
    for (auto s : leading_shape)
      batch *= s;
  }
  Tensor input_2d;
  if (input.dim() == 1) {
    input_2d = input.unsqueeze(0);
  } else {
    input_2d = input.view({batch, in_features});
  }
  Tensor output_2d = output.view({batch, out_features});

  const int partition =
      rpu_get_linear_partition(in_features, out_features, input.element_size());
  TORCH_CHECK(partition >= 0,
              "rpu_linear_into: unsupported K=", in_features,
              ", N=", out_features);

  Tensor bias;
  bool has_bias = false;
  if (bias_opt.has_value()) {
    bias = bias_opt.value();
    has_bias = true;
    TORCH_CHECK(bias.device().type() == at::kPrivateUse1,
                "rpu_linear_into: bias must be on device");
    TORCH_CHECK(bias.scalar_type() == at::kHalf,
                "rpu_linear_into: bias must be Half");
    TORCH_CHECK(bias.dim() == 1 && bias.numel() == out_features,
                "rpu_linear_into: bias must be a vector with ", out_features,
                " elements, got shape ", bias.sizes());
    TORCH_CHECK(bias.is_contiguous(),
                "rpu_linear_into: bias must be contiguous");
  }

  rpu_launch_linear_ddr_kernel(
      input_2d, weight, output_2d, bias, has_bias, partition,
      nullptr, 0, nullptr, NUM_CORES, {}, linear_acc32);
}

void rpu_linear_w8a16_into(const Tensor& input, const Tensor& weight,
                          const Tensor& scale,
                          const c10::optional<Tensor>& bias_opt,
                          Tensor& output, bool linear_acc32) {
  RECORD_FUNCTION("rpu::linear_w8a16_into", {});
  check_linear_shapes(input, weight, bias_opt);
  TORCH_CHECK(!graph_dma::active(),
              "linear_w8a16: eager DDR operands cannot be recorded in a graph");
  TORCH_CHECK(input.device().type() == at::kPrivateUse1 &&
                  weight.device() == input.device() &&
                  output.device() == input.device(),
              "linear_w8a16: input, weight and output must share an RPU device");
  TORCH_CHECK(weight.scalar_type() == at::kChar &&
                  output.scalar_type() == at::kHalf,
              "linear_w8a16: weight must be INT8 and output FP16");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous() &&
                  output.is_contiguous(),
              "linear_w8a16: input, swizzled weight and output must be contiguous");
  const int64_t k = weight.size(1), n = weight.size(0);
  TORCH_CHECK(k > 0 && n > 0, "linear_w8a16: empty weight dimensions");
  const int64_t rows = input.numel() / k;
  validate_parallel_linear_geometry(rows, n, k, /*partition=*/1, NUM_CORES);
  auto shape = input.sizes().vec();
  shape.back() = n;
  TORCH_CHECK(output.sizes() == shape,
              "linear_w8a16: output shape must be ", shape);
  at::assert_no_overlap(output, input);
  at::assert_no_overlap(output, weight);
  if (scale.defined()) at::assert_no_overlap(output, scale);
  Tensor bias;
  if (bias_opt.has_value()) {
    bias = *bias_opt;
    TORCH_CHECK(bias.device() == input.device() &&
                    bias.scalar_type() == at::kHalf &&
                    bias.dim() == 1 && bias.numel() == n && bias.is_contiguous(),
                "linear_w8a16: bias must be contiguous device FP16 [N]");
    at::assert_no_overlap(output, bias);
  }
  Tensor input_2d = input.view({rows, k});
  Tensor output_2d = output.view({rows, n});
  rpu_launch_linear_ddr_kernel(input_2d, weight, output_2d, bias,
                              bias_opt.has_value(), /*partition=*/1,
                              nullptr, 0, nullptr, NUM_CORES, scale, linear_acc32);
}

Tensor rpu_linear_w8a16(const Tensor& input, const Tensor& weight,
                       const Tensor& scale,
                       const c10::optional<Tensor>& bias) {
  check_linear_shapes(input, weight, bias);
  TORCH_CHECK(!graph_dma::active(),
              "linear_w8a16: fresh DDR output requires eager execution");
  auto shape = input.sizes().vec();
  shape.back() = weight.size(0);
  auto output = at::empty(shape, input.options());
  rpu_linear_w8a16_into(input.contiguous(), weight, scale, bias, output);
  return output;
}

Tensor rpu_linear_w4a16(const Tensor& input, const Tensor& weight,
                       const Tensor& scale,
                       const c10::optional<Tensor>& bias, int64_t logical_out_features) {
  RECORD_FUNCTION("rpu::linear_w4a16", {});
  check_linear_w4a16_operands(input, weight, scale, bias, NUM_CORES, logical_out_features);
  auto shape = input.sizes().vec();
  const int64_t k = input.size(-1);
  const int64_t n = logical_out_features < 0 ? weight.size(0) : logical_out_features;
  const int64_t rows = input.numel() / k;
  shape.back() = n;
  auto aligned_scale = rpu_retain_linear_quant_scale(weight, scale);
  auto input_2d = input.contiguous().view({rows, k});
  auto output = at::empty(shape, input.options());
  auto output_2d = output.view({rows, n});
  rpu_launch_linear_ddr_kernel(input_2d, weight, output_2d,
                              bias.has_value() ? *bias : Tensor{},
                              bias.has_value(), /*partition=*/1,
                              nullptr, 0, nullptr, NUM_CORES, aligned_scale);
  return output;
}

// ============================================================================
// O_proj Linear: SPM input -> DDR output
// ============================================================================
// This function implements the o_proj linear layer with input from SDPA output

// Old SpmAddressCache-based overloads removed.
// Use direct address versions below (rpu_launch_linear_spm_to_spm_kernel etc.)

namespace {

int autotile_n_index(int n_tile) {
  switch (n_tile) {
    case 128: return 0;
    case 112: return 1;
    case 96: return 2;
    case 80: return 3;
    case 64: return 4;
    case 48: return 5;
    case 32: return 6;
    default:
      TORCH_CHECK(false, "unsupported parallel-linear n_tile: ", n_tile);
  }
}

KernelId autotile_linear_kernel_id(bool is_fp16, const rpu_pl_tiling::TilePick& tile) {
  return parallel_linear_kernel_id(is_fp16 ? rpu_pl_tiling::WeightType::Fp16
                                           : rpu_pl_tiling::WeightType::Int8,
                                   false, tile);
}

KernelId autotile_linear_acc32_kernel_id(bool is_fp16, const rpu_pl_tiling::TilePick& tile) {
  return parallel_linear_kernel_id(is_fp16 ? rpu_pl_tiling::WeightType::Fp16
                                           : rpu_pl_tiling::WeightType::Int8,
                                   true, tile);
}

KernelId autotile_nvfp4_acc16_kernel_id(int n_tile) {
  return static_cast<KernelId>(
      static_cast<int>(KernelId::PL_AT_NVFP4_ACC16_M176N128) +
      autotile_n_index(n_tile));
}

KernelId autotile_nvfp4_acc32_kernel_id(int n_tile) {
  return static_cast<KernelId>(
      static_cast<int>(KernelId::PL_AT_NVFP4_ACC32_M176N128) +
      autotile_n_index(n_tile));
}

// SPM bias is local to each core. For row partition, callers put the real
// bias on core 0 and zero on the other cores, so the later all-reduce counts
// it once (ParallelLinearGenerator's contract). This applies to M=1 too:
// GEMM adds the local bias internally; GEMV uses the elementwise add below.
void add_m1_gemv_bias(
    uint32_t bias_spm_addr,
    uint32_t output_spm_addr,
    int64_t n,
    int partition,
    int num_cores) {
  if (bias_spm_addr == 0) return;

  const int64_t local_n = (partition == 1) ? n / num_cores : n;
  rpu_launch_eltwise_binary_spm_kernel(
      bias_spm_addr, output_spm_addr, output_spm_addr, local_n,
      ValuOpType::ADD, c10::Half(1.0f), num_cores);
}

}  // namespace

void rpu_launch_linear_spm_to_spm_kernel(
    uint32_t input_spm_addr,           // Input SPM address (core 0 base)
    const at::Tensor &weight,          // DDR weight [out_features, in_features]
    uint32_t output_spm_addr,          // Output SPM address (core 0 base)
    int64_t M,                         // batch * seq_len
    int64_t N,                         // out_features
    int64_t K,                         // in_features
    int partition,                     // 0=row, 1=col
    int num_cores,                     // number of cores for partition (attn_tp or tp)
    uint32_t bias_spm_addr,
    uint32_t input_m_byte_step)        // 0 = plain-GEMM pitch of local_k halves
{
  validate_parallel_linear_geometry(M, N, K, partition, num_cores);

  size_t dwidth = sizeof(c10::Half);

  // Calculate local dimensions based on partition type
  size_t local_k, local_n, local_m;
  local_m = M;

  if (partition == 0) {
    // Row partition: split K across cores
    local_k = K / num_cores;
    local_n = N;
  } else {
    // Col partition: split N across cores
    local_k = K;
    local_n = N / num_cores;
  }

  auto tile = rpu_pl_tiling::select_tile_acc32(
      static_cast<int>(local_m), static_cast<int>(local_n),
      static_cast<int>(local_k), /*is_fp16=*/true);
  const size_t n_per_wrp = static_cast<size_t>(tile.n_tile);
  const size_t m_per_wrp = static_cast<size_t>(tile.m_tile);
  validate_parallel_linear_grid(local_m, local_n, m_per_wrp, n_per_wrp);
  const KernelId kernel_id =
      autotile_linear_acc32_kernel_id(/*is_fp16=*/true, tile);

  // Weight in DDR
  c10::Half *wp = weight.data_ptr<c10::Half>();
  auto register_writer =
      RpuKernelGraph::active().stage_kernel_ddr_registers(
          kernel_id,
          std::vector<GraphDdrRegisterOperandSpec>{
              GraphDdrRegisterOperandSpec{
                  GraphDdrRegisterAbi{
                      GraphDdrRegisterRole::ModelWeight,
                      GraphDdrRegisterAccess::Read,
                      GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                      2, 3},
                  weight}});
  rpu_ddr_flush(wp);

  std::vector<uint16_t> grid_dims = {
    (uint16_t)CeilDiv(local_n, n_per_wrp),
    (uint16_t)CeilDiv(local_m, m_per_wrp),
    (uint16_t)1
  };

  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(kernel != nullptr,
              "Failed to get FP16 ACC32 parallel_linear tile m", m_per_wrp,
              "n", n_per_wrp);
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel,
      rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, output_spm_addr, bias_spm_addr,
          static_cast<uint32_t>(local_m), static_cast<uint32_t>(local_n),
          static_cast<uint32_t>(local_k),
          static_cast<uint16_t>(bias_spm_addr != 0),
          static_cast<uint16_t>(num_cores),
          input_m_byte_step ? input_m_byte_step
                            : static_cast<uint32_t>(local_k * dwidth),
          static_cast<uint32_t>(local_n * dwidth),
          0, static_cast<uint16_t>(partition), 2});
  register_writer.write(*kernel);

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i) core_list.push_back(i);
  wq->enqueu_kernel(*kernel, grid_dims, core_list);
}

// Exact core-0 Router fusion. Keep original ACC32 GEMM and FP16 logits;
// BASE sigmoid consumes that retirement and writes the original Tp64 padding.

void rpu_launch_linear_spm_to_spm_acc32_out_bf16_kernel(
    uint32_t input_spm_addr,
    const at::Tensor &weight,
    uint32_t output_spm_addr,
    int64_t M,
    int64_t N,
    int64_t K,
    int partition,
    int num_cores,
    uint32_t bias_spm_addr)
{
  const bool vision_profile =
      (M == 288 || M == 576) && N == 1280 && (K == 3456 || K == 3584);
  const bool bf16_prefill_profile =
      (M == 320 || M == 336) && N == 2048 && K == 11008;
  TORCH_CHECK(
      partition == 0 && num_cores == 8 &&
          (vision_profile || bf16_prefill_profile),
      "Wall-OSS mixed Linear supports only Vision (288/576,1280,3456/3584) or "
      "BF16 output Linear (320/336,2048,11008), row,tp=8; got M=",
      M, " N=", N, " K=", K, " partition=", partition,
      " num_cores=", num_cores);
  TORCH_CHECK(
      (vision_profile && bias_spm_addr != 0) ||
          (bf16_prefill_profile && bias_spm_addr == 0),
      "Wall-OSS mixed Linear bias contract drifted for ",
      vision_profile ? "Vision" : "BF16 output Linear");
  TORCH_CHECK(
      weight.scalar_type() == at::kHalf && weight.dim() == 2 &&
          weight.size(0) == N && weight.size(1) == K &&
          weight.is_contiguous(),
      "Wall-OSS mixed Linear requires contiguous FP16 weight [N,K]=[",
      N, ",", K, "], got ", weight.sizes(), " ", weight.scalar_type());

  const int64_t local_m = M;
  const int64_t local_n = N;
  const int64_t local_k = K / num_cores;
  TORCH_CHECK(
      K % num_cores == 0 && local_k % 16 == 0,
      "Wall-OSS mixed Linear local K must be 16-aligned; got K=", K,
      " num_cores=", num_cores);

  const auto selected = rpu_pi_wall::select(
      rpu_pi_wall::Operation::Bf16Output, rpu_pl_tiling::WeightType::Fp16,
      true, local_m, local_n, local_k);
  const KernelId kernel_id = pi_wall_kernel_id(selected.ordinal);
  const uint16_t grid_x = selected.grid_x;
  const uint16_t grid_y = selected.grid_y;

  auto register_writer =
      RpuKernelGraph::active().stage_kernel_ddr_registers(
          kernel_id,
          std::vector<GraphDdrRegisterOperandSpec>{
              GraphDdrRegisterOperandSpec{
                  GraphDdrRegisterAbi{
                      GraphDdrRegisterRole::ModelWeight,
                      GraphDdrRegisterAccess::Read,
                      GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                      2, 3},
                  weight}});
  rpu_ddr_flush(weight.data_ptr<c10::Half>());

  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(
      kernel != nullptr,
      "Wall-OSS mixed Linear kernel is unavailable for ",
      vision_profile ? "Vision" : "BF16 output Linear",
      "; install the combined expansion op library");
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel,
      rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, output_spm_addr, bias_spm_addr,
          static_cast<uint32_t>(local_m), static_cast<uint32_t>(local_n),
          static_cast<uint32_t>(local_k),
          static_cast<uint16_t>(bias_spm_addr != 0),
          static_cast<uint16_t>(num_cores),
          static_cast<uint32_t>(local_k * sizeof(c10::Half)),
          static_cast<uint32_t>(local_n * sizeof(c10::Half)),
          0, static_cast<uint16_t>(partition), 2});
  kernel->set_regs(64, grid_x);
  kernel->set_regs(65, grid_y);
  kernel->set_regs(66, static_cast<uint16_t>(1));
  register_writer.write(*kernel);

  auto* queue = GET_QUEUE(num_cores);
  queue->set_broadcast_mode(true);
  queue->enqueu_kernel(
      *kernel, {grid_x, grid_y, static_cast<uint16_t>(1)},
      {0, 1, 2, 3, 4, 5, 6, 7});
}

// =============================================================================



// One exact BASE FP16 ACC16 col tile (see rpu_kernel_decls.h)
// =============================================================================

bool rpu_linear_fp16_acc16_fixed_tile_exists(int tile_n, int tile_k) {
  // Base Linear payloads are required library members, not optional capabilities.
  return rpu_pl_tiling::detail::candidate_ordinal(
             rpu_pl_tiling::WeightType::Fp16, /*acc32=*/false, tile_n, tile_k,
             rpu_pl_tiling::Family::Parallel) >= 0;
}

void rpu_launch_linear_fp16_acc16_fixed_tile_kernel(
    uint32_t input_spm_addr, const at::Tensor& weight, uint32_t output_spm_addr,
    int64_t M, int64_t N, int64_t K, int num_cores, int tile_n, int tile_k) {
  validate_parallel_linear_geometry(M, N, K, /*partition=*/1, num_cores);
  TORCH_CHECK(weight.device().type() == c10::DeviceType::PrivateUse1 &&
                  weight.scalar_type() == at::kHalf && weight.dim() == 2 &&
                  weight.size(0) == N && weight.size(1) == K,
              "Fixed-tile Linear requires an RPU FP16 [N,K] weight");
  TORCH_CHECK(rpu_linear_fp16_acc16_fixed_tile_exists(tile_n, tile_k),
              "No BASE FP16 ACC16 tile n", tile_n, " k", tile_k);
  const int ordinal = rpu_pl_tiling::parallel_kernel_ordinal(
      rpu_pl_tiling::WeightType::Fp16, /*acc32=*/false, tile_n, tile_k);
  const auto& candidate = rpu_pl_tiling::detail::parallel_candidates[ordinal];
  const auto tile = candidate.tile;
  const int64_t local_n = N / num_cores;
  TORCH_CHECK(M <= tile.m_tile, "Fixed-tile Linear rows exceed tile m", tile.m_tile);
  const KernelId kernel_id =
      parallel_linear_kernel_id(rpu_pl_tiling::WeightType::Fp16, /*acc32=*/false, tile);
  auto writer = RpuKernelGraph::active().stage_kernel_ddr_registers(
      kernel_id, std::vector<GraphDdrRegisterOperandSpec>{GraphDdrRegisterOperandSpec{
          GraphDdrRegisterAbi{GraphDdrRegisterRole::ModelWeight,
                              GraphDdrRegisterAccess::Read,
                              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3},
          weight}});
  rpu_ddr_flush(weight.data_ptr<c10::Half>());
  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(kernel != nullptr, "Failed to get fixed-tile Linear kernel ", candidate.name);
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel, rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, output_spm_addr, 0, static_cast<uint32_t>(M),
          static_cast<uint32_t>(local_n), static_cast<uint32_t>(K), 0,
          static_cast<uint16_t>(num_cores), static_cast<uint32_t>(K * 2),
          static_cast<uint32_t>(local_n * 2), 0, 1, 2});
  writer.write(*kernel);
  auto* queue = GET_QUEUE(num_cores);
  queue->set_broadcast_mode(true);
  std::vector<uint8_t> cores;
  for (int i = 0; i < num_cores; ++i) cores.push_back(static_cast<uint8_t>(i));
  queue->enqueu_kernel(
      *kernel,
      {static_cast<uint16_t>((local_n + tile.n_tile - 1) / tile.n_tile),
       static_cast<uint16_t>((M + tile.m_tile - 1) / tile.m_tile), 1},
      cores);
}

// Direct Address SPM-to-SPM Linear Kernel (ACC16 - FP16 accumulation)
// =============================================================================
// Same dispatch contract as ACC32, using the generated FP16-accumulation
// auto-tile family selected from the complete shape table.
// =============================================================================

void rpu_launch_linear_spm_to_spm_acc16_kernel(
    uint32_t input_spm_addr,           // Input SPM address (core 0 base)
    const at::Tensor &weight,          // DDR weight [out_features, in_features]
    uint32_t output_spm_addr,          // Output SPM address (core 0 base)
    int64_t M,                         // batch * seq_len
    int64_t N,                         // out_features
    int64_t K,                         // in_features
    int partition,                     // 0=row, 1=col
    int num_cores,                     // number of cores for partition (attn_tp or tp)
    uint32_t bias_spm_addr,
    const at::Tensor &scale,           // quant scale (fp16 W8/INT4 or fp8 NVFP4)
    uint32_t nvfp4_tensor_scale_spm_addr,
    uint16_t nvfp4_layer_id,
    bool force_acc32,
    bool prefer_gemv,
    bool qkv_planar_direct,
    bool prefer_row_weight_reuse,
    const at::Tensor& negative_zero)
{
  validate_parallel_linear_geometry(M, N, K, partition, num_cores);
  const bool is_uint4 = negative_zero.defined() && negative_zero.numel() != 0;
  const bool packed_w4 = weight.scalar_type() == at::kByte &&
      weight.dim() == 2 && weight.size(1) == K / 2 &&
      scale.defined() && scale.scalar_type() == at::kHalf;
  TORCH_CHECK(!is_uint4 || packed_w4,
              "negative_zero is only valid for packed W4 with FP16 scale");
  if (prefer_row_weight_reuse) {
    TORCH_CHECK(
        rpu_pl_tiling::supports_w8a16_row_weight_reuse(
            M, N, K, partition, num_cores) &&
            !force_acc32 && !prefer_gemv && !qkv_planar_direct &&
            bias_spm_addr == 0 && nvfp4_tensor_scale_spm_addr == 0,
        "W8A16 row weight reuse requires measured M512/N1024/K2048 row TP8 "
        "ACC16 without bias, GEMV, planar QKV or NVFP4 tensor scale");
    TORCH_CHECK(
        weight.device().type() == c10::DeviceType::PrivateUse1 &&
            weight.scalar_type() == at::kChar && scale.defined() &&
            scale.device() == weight.device() &&
            scale.scalar_type() == at::kHalf,
        "W8A16 row weight reuse requires device signed-int8 weight and FP16 scale");
    TORCH_CHECK(SPM_ALLOC.is_initialized(),
                "W8A16 row weight reuse requires initialized SPM");
    const uint64_t input_bytes = static_cast<uint64_t>(M) * (K / num_cores) * 2;
    const uint64_t output_bytes = static_cast<uint64_t>(M) * N * 2;
    const uint32_t spm_base = SPM_ALLOC.addr(0, 0);
    const auto check_spm_range = [&](uint32_t address, uint64_t bytes) {
      TORCH_CHECK(
          address >= spm_base && address % 256 == 0 &&
              bytes <= SpmAllocator::SPM_USABLE &&
              static_cast<uint64_t>(address - spm_base) <=
                  SpmAllocator::SPM_USABLE - bytes,
          "W8A16 row weight reuse requires aligned bounded local SPM ranges");
    };
    check_spm_range(input_spm_addr, input_bytes);
    check_spm_range(output_spm_addr, output_bytes);
    TORCH_CHECK(
        static_cast<uint64_t>(input_spm_addr) + input_bytes <= output_spm_addr ||
            static_cast<uint64_t>(output_spm_addr) + output_bytes <= input_spm_addr,
        "W8A16 row weight reuse input/output SPM ranges must not overlap");
    TORCH_CHECK(
        KernelCache::instance().has_loaded(
            pi_wall_kernel_id(rpu_pi_wall::select(rpu_pi_wall::Operation::RowWeightReuse,
                rpu_pl_tiling::WeightType::Int8, false, M, N, K / num_cores).ordinal)),
        "Selected W8A16 row weight reuse payload is not loaded");
  }
  const bool register_census_active =
      RpuKernelGraph::active().kernel_register_census_active();
  // Full-byte raw uint8 [N,K] plus FP16 [N] scale is the Qwen3.5 E4M3
  // contract. Packed W4/NVFP4 remains [N,K/2] and is handled below.
  const bool fp8_e4m3_weight =
      weight.scalar_type() == at::kByte && weight.dim() == 2 &&
      weight.size(0) == N && weight.size(1) == K;
  // Frozen per-handle state is the only production authority. The retained
  // compatibility default is deterministic ACC16, never a process fallback.
  const bool use_acc32 = force_acc32;
  if (register_census_active) {
    TORCH_CHECK(weight.scalar_type() == at::kHalf ||
                    weight.scalar_type() == at::kChar ||
                    fp8_e4m3_weight || packed_w4,
                "typed DDR-register census admits FP16 Linear, signed-int8 "
                "W8A16, full-byte E4M3 or packed I4/U4 weights");
  }

  if (force_acc32) {
    const bool fp16 = weight.scalar_type() == at::kHalf;
    const bool quantized = weight.scalar_type() == at::kChar ||
        weight.scalar_type() == at::kByte;
    TORCH_CHECK(fp16 || quantized,
                "per-handle ACC32 requires FP16, W8, W4, E4M3 or NVFP4 weights");
    TORCH_CHECK(!fp16 || ((!scale.defined() || scale.numel() == 0) &&
                            nvfp4_tensor_scale_spm_addr == 0),
                "FP16 ACC32 does not take quantization scales");
    // The family branches below validate exact packed layout, scale dtype,
    // extent and alignment before selecting their accumulator-specific table.
    TORCH_CHECK(!quantized || (scale.defined() && scale.numel() > 0),
                "quantized ACC32 requires its family scale payload");
  }

  TORCH_CHECK(!qkv_planar_direct ||
                  (!use_acc32 && !prefer_gemv && weight.scalar_type() == at::kChar &&
                   M == 192 && N == 4096 && K == 2048 && partition == 1 &&
                   num_cores == 8 && bias_spm_addr == 0),
              "Qwen3-VL planar QKV requires exact M192/N4096/K2048 ACC16 W8 "
              "TP8 column partition without bias or GEMV");

  // FP16/W8A16 only. Packed W4/NVFP4 and every caller that leaves the opt-in
  // false retain the generated auto-tile route.
  if (M == 1 && prefer_gemv && !use_acc32 &&
      (weight.scalar_type() == at::kHalf ||
       weight.scalar_type() == at::kChar)) {
    rpu_launch_gemv_spm_to_spm_kernel(
        input_spm_addr, weight, output_spm_addr,
        M, N, K, partition, num_cores, scale);
    add_m1_gemv_bias(
        bias_spm_addr, output_spm_addr, N, partition, num_cores);
    return;
  }

  if (use_acc32 && weight.scalar_type() == at::kHalf) {
    // FP16 ACC32 selects the accumulator-specific auto-tile table.
    rpu_launch_linear_spm_to_spm_kernel(
        input_spm_addr, weight, output_spm_addr,
        M, N, K, partition, num_cores, bias_spm_addr);
    return;
  }

  size_t dwidth = sizeof(c10::Half);

  // Calculate local dimensions based on partition type
  size_t local_k, local_n, local_m;
  local_m = M;

  if (partition == 0) {
    local_k = K / num_cores;
    local_n = N;
  } else {
    local_k = K;
    local_n = N / num_cores;
  }

  if (weight.scalar_type() == at::kChar || fp8_e4m3_weight) {
    const bool is_fp8_e4m3 = fp8_e4m3_weight;
    TORCH_CHECK(scale.defined() && scale.scalar_type() == at::kHalf,
                is_fp8_e4m3
                    ? "E4M3 prefill GEMM requires a defined fp16 scale tensor"
                    : "W8A16 prefill GEMM requires a defined fp16 scale tensor");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == N &&
                    weight.size(1) == K && weight.is_contiguous(),
                is_fp8_e4m3
                    ? "E4M3 prefill GEMM requires contiguous raw-uint8 weight "
                      "[N,K]"
                    : "W8A16 prefill GEMM requires contiguous signed-int8 weight "
                    "[N,K]=[", N, ",", K, "], got ", weight.sizes());
    TORCH_CHECK(scale.dim() == 1 && scale.size(0) == N &&
                    scale.is_contiguous(),
                is_fp8_e4m3
                    ? "E4M3 prefill GEMM requires contiguous per-channel fp16 "
                      "scale"
                    : "W8A16 prefill GEMM requires contiguous per-channel fp16 "
                    "scale [N]=[", N, "], got ", scale.sizes());
    TORCH_CHECK(weight.nbytes() ==
                    static_cast<size_t>(N) * static_cast<size_t>(K) &&
                    scale.nbytes() ==
                    static_cast<size_t>(N) * sizeof(c10::Half),
                is_fp8_e4m3
                    ? "E4M3 prefill GEMM weight/scale byte extent drifted"
                    : "W8A16 prefill GEMM weight/scale byte extent drifted");

    if (prefer_row_weight_reuse) {
      // The shared typed writer supplies DDR registers below. Check the full
      // tensor range before staging a census occurrence or mutating a kernel.
      constexpr uint64_t kDdrAddressLimit = UINT64_C(1) << 40;
      for (const at::Tensor* operand : {&weight, &scale}) {
        const uint64_t address = RpuGetDevAddr(operand->data_ptr());
        TORCH_CHECK(address % 256 == 0 && address < kDdrAddressLimit &&
                        operand->nbytes() <= kDdrAddressLimit - address,
                    "W8A16 row weight reuse DDR operand range is not encodable");
      }
    }

    uint32_t x_addr8 = input_spm_addr;
    uint32_t y_addr8 = output_spm_addr;
    uint32_t b_addr8 = bias_spm_addr;
    uint16_t has_bias8 = (bias_spm_addr != 0) ? 1 : 0;

    // Kernel + grid m/n-tiling come from the accumulator-specific rhino-ops
    // table. Fixed base kernels were retired; the current ref requires auto-tile.
    const auto w8_type = is_fp8_e4m3 ? rpu_pl_tiling::WeightType::Fp8E4M3
                                       : rpu_pl_tiling::WeightType::Int8;
    const auto tp8 = rpu_pl_tiling::select_tile(
        static_cast<int>(local_m), static_cast<int>(local_n),
        static_cast<int>(local_k), w8_type, use_acc32);
    const auto reuse = prefer_row_weight_reuse
        ? rpu_pi_wall::select(rpu_pi_wall::Operation::RowWeightReuse,
            rpu_pl_tiling::WeightType::Int8, false, local_m, local_n, local_k)
        : rpu_pi_wall::Selection{};
    const KernelId kernel_id8 = prefer_row_weight_reuse
        ? pi_wall_kernel_id(reuse.ordinal)
        : (qkv_planar_direct
            ? KernelId::QWEN3VL_PREFILL_QKV_PLANAR_DIRECT
            : parallel_linear_kernel_id(w8_type, use_acc32, tp8));
    const uint16_t gx8 = static_cast<uint16_t>(CeilDiv(
        local_n, prefer_row_weight_reuse ? static_cast<size_t>(reuse.tile.n_tile)
            : (qkv_planar_direct ? static_cast<size_t>(rpu_qwen3vl_linear::contract(KernelId::QWEN3VL_PREFILL_QKV_PLANAR_DIRECT).n)
                                : static_cast<size_t>(tp8.n_tile))));
    // The reuse payload walks every M352 block internally while retaining W.
    // An ordinary grid.y would repeat that work and overwrite the same output.
    const uint16_t gy8 = prefer_row_weight_reuse ? uint16_t{1}
        : static_cast<uint16_t>(CeilDiv(
            local_m, qkv_planar_direct ? static_cast<size_t>(rpu_qwen3vl_linear::contract(KernelId::QWEN3VL_PREFILL_QKV_PLANAR_DIRECT).m)
                                       : static_cast<size_t>(tp8.m_tile)));

    GraphDdrRegisterAbi scale_abi8{
        GraphDdrRegisterRole::PerChannelScale,
        GraphDdrRegisterAccess::Read,
        GraphDdrRegisterEncoding::DevAddrShift8LoHi,
        20, 21};
    auto register_writer8 =
        RpuKernelGraph::active().stage_kernel_ddr_registers(
            kernel_id8,
            std::vector<GraphDdrRegisterOperandSpec>{
                GraphDdrRegisterOperandSpec{
                    GraphDdrRegisterAbi{
                        is_fp8_e4m3
                            ? GraphDdrRegisterRole::Fp8ModelWeight
                            : GraphDdrRegisterRole::Int8ModelWeight,
                        GraphDdrRegisterAccess::Read,
                        GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                        2, 3},
                    weight},
                GraphDdrRegisterOperandSpec{scale_abi8, scale}});

    void *wp8 = weight.data_ptr();
    c10::Half *sp = scale.data_ptr<c10::Half>();
    rpu_ddr_flush(wp8);
    rpu_ddr_flush(sp);

    Kernel_t* kernel8 = GET_KERNEL(kernel_id8);
    TORCH_CHECK(kernel8 != nullptr,
                "autotile: failed to get ",
                is_fp8_e4m3 ? "E4M3 " : "W8A16 ",
                use_acc32 ? "ACC32" : "ACC16", " tile m", tp8.m_tile,
                "n", tp8.n_tile, "k", tp8.k_tile);
    kernel8->reset_regs();
      rpu_pl_tiling::set_parallel_linear_regs(
          *kernel8,
          rpu_pl_tiling::ParallelLinearRegisterArgs{
              x_addr8, 0, y_addr8, b_addr8,
              static_cast<uint32_t>(local_m), static_cast<uint32_t>(local_n),
              static_cast<uint32_t>(local_k), has_bias8,
              static_cast<uint16_t>(num_cores),
              static_cast<uint32_t>(local_k * dwidth),
              static_cast<uint32_t>(local_n * dwidth),
              0, static_cast<uint16_t>(partition),
              static_cast<uint16_t>(is_fp8_e4m3 ? 5 : 1)});
    register_writer8.write(*kernel8);

    auto* wq8 = GET_QUEUE(num_cores);
    wq8->set_broadcast_mode(true);
    std::vector<uint8_t> core_list8;
    for (int i = 0; i < num_cores; ++i) core_list8.push_back(i);
    wq8->enqueu_kernel(*kernel8, {gx8, gy8, (uint16_t)1}, core_list8);
    return;
  }

  if (weight.scalar_type() == at::kByte) {
    // Packed INT4 uses the generated pgrp family. The logical quantization may
    // still be per-channel, represented by repeating one channel scale across
    // all K groups before applying the controller-striped pgrp layout.
    TORCH_CHECK(scale.defined(),
                "4-bit prefill GEMM requires a defined scale tensor");
    TORCH_CHECK(
        partition != 0 || bias_spm_addr == 0,
        "packed int4: row-partition Linear cannot add bias before the "
        "cross-core all-reduce; add bias after reduction instead");
    if (scale.scalar_type() == at::kByte) {
      TORCH_CHECK(nvfp4_tensor_scale_spm_addr != 0,
                  "NVFP4A16 requires the FP32 tensor-scale SPM address");
      TORCH_CHECK(weight.dim() == 2 && weight.size(0) == N && weight.size(1) == K / 2,
                  "NVFP4A16 packed weight must be [N,K/2]=[", N, ",", K / 2,
                  "], got ", weight.sizes());
      TORCH_CHECK(K % 16 == 0 && scale.dim() == 2 &&
                      scale.size(0) == K / 16 && scale.size(1) == N,
                  "NVFP4A16 striped fp8 block scale metadata must be [K/16,N]=[", K / 16, ",", N,
                  "], got ", scale.sizes());
      TORCH_CHECK(weight.is_contiguous() && scale.is_contiguous(),
                  "NVFP4A16 packed weight and fp8 block scale must be contiguous");
      TORCH_CHECK(local_n % 16 == 0 && local_k % 64 == 0 &&
                      local_m <= UINT16_MAX && local_k <= UINT16_MAX,
                  "NVFP4A16 requires local_n%16==0, local_k%64==0 and "
                  "uint16 local_m/local_k, got ", local_m, ",", local_n, ",", local_k);
      TORCH_CHECK(nvfp4_tensor_scale_spm_addr % 32 == 0,
                  "NVFP4A16 tensor-scale SPM base must be 32-byte aligned");

      auto* wp = weight.data_ptr<uint8_t>();
      auto* sp = scale.data_ptr<uint8_t>();
      rpu_ddr_flush(wp);
      rpu_ddr_flush(sp);
      const uint64_t w_addr = RpuGetDevAddr(wp);
      const uint64_t s_addr = RpuGetDevAddr(sp);
      TORCH_CHECK(w_addr % 256 == 0, "NVFP4A16 weight DDR not 256-byte aligned");
      TORCH_CHECK(s_addr % 256 == 0, "NVFP4A16 scale DDR not 256-byte aligned");

      const auto nvfp4_tile = use_acc32
          ? rpu_pl_tiling::select_tile_nvfp4_acc32(local_m, local_n, local_k)
          : rpu_pl_tiling::select_tile_nvfp4_acc16(local_m, local_n, local_k);
      const KernelId nvfp4_kernel_id = use_acc32
          ? autotile_nvfp4_acc32_kernel_id(nvfp4_tile.n_tile)
          : autotile_nvfp4_acc16_kernel_id(nvfp4_tile.n_tile);
      validate_parallel_linear_grid(
          local_m, local_n, nvfp4_tile.m_tile, nvfp4_tile.n_tile);
      auto* kernel = GET_KERNEL(nvfp4_kernel_id);
      TORCH_CHECK(kernel != nullptr,
                  (use_acc32 ? rpu_pl_tiling::autotile_kernel_name_nvfp4_acc32(
                                   nvfp4_tile.m_tile, nvfp4_tile.n_tile)
                             : rpu_pl_tiling::autotile_kernel_name_nvfp4_acc16(
                                   nvfp4_tile.m_tile, nvfp4_tile.n_tile)),
                  " missing from the selected operator ref");

      kernel->reset_regs();
      // Physical FP8 scales: [localK/32, cores, localN/16, 2, 16].
      const uint64_t scale_kpair_step =
          static_cast<uint64_t>(num_cores) * local_n * 2;
      TORCH_CHECK(scale_kpair_step <= UINT32_MAX,
                  "NVFP4 scale K-pair stride exceeds the 32-bit register ABI");
      rpu_pl_tiling::set_parallel_linear_nvfp4_regs(*kernel, {
          {input_spm_addr, w_addr, output_spm_addr, bias_spm_addr,
           static_cast<uint32_t>(local_m), static_cast<uint32_t>(local_n),
           static_cast<uint32_t>(local_k),
           static_cast<uint16_t>(bias_spm_addr != 0),
           static_cast<uint16_t>(num_cores),
           static_cast<uint32_t>(local_k * dwidth),
           static_cast<uint32_t>(local_n * dwidth), s_addr,
           static_cast<uint16_t>(partition == 1), 0},
          static_cast<uint32_t>(scale_kpair_step),
          nvfp4_tensor_scale_spm_addr, nvfp4_layer_id});
      const uint16_t gx = (uint16_t)CeilDiv(
          local_n, static_cast<size_t>(nvfp4_tile.n_tile));
      const uint16_t gy = (uint16_t)CeilDiv(
          local_m, static_cast<size_t>(nvfp4_tile.m_tile));
      kernel->set_regs(64, gx);
      kernel->set_regs(65, gy);
      kernel->set_regs(66, (uint16_t)1);

      auto* queue = GET_QUEUE(num_cores);
      queue->set_broadcast_mode(true);
      std::vector<uint8_t> core_list;
      for (int i = 0; i < num_cores; ++i) core_list.push_back(i);
      queue->enqueu_kernel(*kernel, {gx, gy, (uint16_t)1}, core_list);
      return;
    }
    TORCH_CHECK(scale.scalar_type() == at::kHalf,
                "wINT4 prefill GEMM requires fp16 scale, got ",
                scale.scalar_type());
    // The physical scale payload is controller-striped
    // [ceil(localG/4),ceil(localN/64),cores,4,64]; its 2D view carries group_size
    // in dim 0 for this dispatcher. The 63b68ace ABI extends common regs 0..23
    // with {24:groupSize,25:localG,26-27:SGBlockByteStep}.
    //
    // Registers, weight packing, scale layout and fallback tiles match
    // ParallelLinearInt4PgrpGenerator at 63b68ace. The conformance matrix
    // includes 8-core col/row and Wall TP2 col/row projections.
    {
      TORCH_CHECK(scale.dim() == 2,
                  "pgrp int4 requires a controller-striped 2D scale payload; got ",
                  scale.sizes());
      const int64_t k_bs = scale.size(0);
      TORCH_CHECK(k_bs == 32 || k_bs == 64 || k_bs == 128,
                  "pgrp int4: scale dim 0 must carry group_size 32/64/128, got ",
                  k_bs, " for shape ", scale.sizes());
      TORCH_CHECK(local_k % static_cast<size_t>(k_bs) == 0,
                  "pgrp int4: localK(", local_k,
                  ") not divisible by group_size(", k_bs, ")");
      const size_t local_g = local_k / static_cast<size_t>(k_bs);
      const size_t scale_group_blocks = CeilDiv(local_g, size_t{4});
      const size_t scale_n_blocks = CeilDiv(local_n, size_t{64});
      constexpr size_t kScaleStripeElements = 4 * 64;
      constexpr size_t kScaleStripeBytes =
          kScaleStripeElements * sizeof(c10::Half);
      const size_t expected_scale_elements =
          scale_group_blocks * scale_n_blocks *
          static_cast<size_t>(num_cores) * kScaleStripeElements;
      TORCH_CHECK(scale.is_contiguous() &&
                      static_cast<size_t>(scale.numel()) == expected_scale_elements,
                  "pgrp int4: controller-striped scale payload has ",
                  scale.numel(), " elements, expected ", expected_scale_elements,
                  " for localG=", local_g, " localN=", local_n,
                  " cores=", num_cores);
      const size_t physical_n = CeilDiv(local_n, size_t{32}) * 32;
      const size_t expected_weight_bytes = physical_n * local_k * num_cores / 2;
      TORCH_CHECK(static_cast<size_t>(weight.numel()) == expected_weight_bytes,
                  "pgrp W4: expected N32K32 packed bytes ", expected_weight_bytes,
                  ", got ", weight.numel());

      {
        TORCH_CHECK(weight.device().type() == c10::DeviceType::PrivateUse1 &&
                        weight.is_contiguous() && scale.device() == weight.device(),
                    "pgrp W4 requires contiguous device weight and scale");
        TORCH_CHECK(local_m <= UINT16_MAX && local_k <= UINT16_MAX &&
                        local_k % 32 == 0 && local_n % 16 == 0,
                    "pgrp W4 requires uint16 localM/localK, K%32 and N%16");
        if (is_uint4) {
          TORCH_CHECK(negative_zero.device() == weight.device() &&
                          negative_zero.scalar_type() == at::kHalf &&
                          negative_zero.is_contiguous() &&
                          negative_zero.sizes() == scale.sizes(),
                      "pgrp UINT4 negative_zero must match the contiguous device FP16 scale payload");
        }
        const size_t scale_alignment =
            static_cast<size_t>(num_cores) * kScaleStripeBytes;

        const auto wtype = is_uint4 ? rpu_pl_tiling::WeightType::Uint4
                                   : rpu_pl_tiling::WeightType::Int4;
        const auto tp = rpu_pl_tiling::select_tile(
            static_cast<int>(local_m), static_cast<int>(physical_n),
            static_cast<int>(local_k), wtype, use_acc32,
            rpu_pl_tiling::Family::Parallel, static_cast<int>(k_bs));
        const KernelId pgrp_kernel_id = parallel_linear_kernel_id(wtype, use_acc32, tp);
        std::vector<GraphDdrRegisterOperandSpec> operands{
            {{is_uint4 ? GraphDdrRegisterRole::PackedUint4ModelWeight
                        : GraphDdrRegisterRole::PackedInt4ModelWeight,
              GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3}, weight},
            {{GraphDdrRegisterRole::PerGroupScale, GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21}, scale}};
        if (is_uint4) {
          operands.push_back({
              {GraphDdrRegisterRole::NegativeZeroPoint, GraphDdrRegisterAccess::Read,
               GraphDdrRegisterEncoding::DevAddrShift8LoHi, 22, 23}, negative_zero});
        }
        auto register_writer = RpuKernelGraph::active().stage_kernel_ddr_registers(
            pgrp_kernel_id, std::move(operands));
        for (const auto* metadata : {&scale, &negative_zero}) {
          if (!metadata->defined() || metadata->numel() == 0) continue;
          TORCH_CHECK(RpuGetDevAddr(metadata->data_ptr()) % scale_alignment == 0,
                      "pgrp W4 scale/negative_zero DDR must be aligned to cores*512=",
                      scale_alignment, " bytes");
          rpu_ddr_flush(metadata->data_ptr());
        }
        TORCH_CHECK(RpuGetDevAddr(weight.data_ptr()) % 256 == 0,
                    "pgrp UINT4: weight DDR not 256-byte aligned");
        rpu_ddr_flush(weight.data_ptr());
        const size_t sgblock_byte_step_size =
            scale_n_blocks * static_cast<size_t>(num_cores) * kScaleStripeBytes;
        TORCH_CHECK(sgblock_byte_step_size <= UINT32_MAX,
                    "pgrp int4: SGBlockByteStep exceeds uint32: ",
                    sgblock_byte_step_size);
        const uint32_t sgblock_byte_step =
            static_cast<uint32_t>(sgblock_byte_step_size);
        Kernel_t *kpg = GET_KERNEL(pgrp_kernel_id);
        TORCH_CHECK(kpg != nullptr, "pgrp int4: failed to get ",
                    use_acc32 ? "ACC32" : "ACC16", " tile m", tp.m_tile,
                    "n", tp.n_tile, "k", tp.k_tile);
        // IN-KERNEL bias (rhino-ops 3187afe1 / rhinoOpLib c33d2bc8 fixed the pgrp
        // bias-broadcast loop to iterate over N_V16 with unit step — the old stride-16 form was
        // the col+bias cos ~0.72 bug). reg6/7 = bias SPM addr lo/hi as a RAW per-core
        // SPM byte address (same space as in/out regs 0/1,4/5 — NOT >>8-shifted).
        // Scale uses regs 20/21 and bias uses reg14. Only col-partition +bias is
        // exercised by Wall-OSS int4 qkv/gate/up; o/down are bias-free.
        // Row+bias stays out-of-envelope (needs core-0-only bias staging, unvalidated).
        kpg->reset_regs();
        rpu_pl_tiling::set_parallel_linear_w4_group_regs(
            *kpg,
            rpu_pl_tiling::ParallelLinearW4GroupRegisterArgs{
                rpu_pl_tiling::ParallelLinearRegisterArgs{
                    input_spm_addr, 0, output_spm_addr, bias_spm_addr,
                    static_cast<uint32_t>(local_m),
                    static_cast<uint32_t>(local_n),
                    static_cast<uint32_t>(local_k),
                    static_cast<uint16_t>(bias_spm_addr != 0),
                    static_cast<uint16_t>(num_cores),
                    static_cast<uint32_t>(local_k * dwidth),
                    static_cast<uint32_t>(local_n * dwidth), 0,
                    static_cast<uint16_t>(partition), 1},
                static_cast<uint16_t>(k_bs),
                static_cast<uint16_t>(local_g),
                sgblock_byte_step, 0, is_uint4});
        uint16_t gxg = (uint16_t)CeilDiv(local_n, (size_t)tp.n_tile);
        uint16_t gyg = (uint16_t)CeilDiv(local_m, (size_t)tp.m_tile);
        kpg->set_regs(64, gxg);
        kpg->set_regs(65, gyg);
        kpg->set_regs(66, (uint16_t)1);
        register_writer.write(*kpg);

        auto *wqg = GET_QUEUE(num_cores);
        wqg->set_broadcast_mode(true);
        std::vector<uint8_t> core_list_g;
        for (int i = 0; i < num_cores; ++i) core_list_g.push_back(i);
        wqg->enqueu_kernel(*kpg, {gxg, gyg, (uint16_t)1}, core_list_g);
        return;
      }


    }
  }

  // Weight in DDR
  c10::Half *wp = weight.data_ptr<c10::Half>();
  const auto tp = [&] {
    // Measured FP16 ACC16 geometry refinements. Use actual rows and TP;
    // allocation capacity and other model/component shapes keep auto ranking.
    int measured_n_tile = 0;
    if (M == 201 && num_cores == 4 && weight.scalar_type() == at::kHalf &&
        !use_acc32 && bias_spm_addr != 0 && !prefer_gemv &&
        !qkv_planar_direct && !prefer_row_weight_reuse) {
      if (N == 768 && K == 768) {
        measured_n_tile = partition == 1 ? 112 : 48;
      } else if ((N == 3072 && K == 768 && partition == 1) ||
                 (N == 768 && K == 3072 && partition == 0)) {
        measured_n_tile = 80;
      }
    }
    if (measured_n_tile != 0) {
      return rpu_pl_tiling::select_tile(
          static_cast<int>(local_m), static_cast<int>(local_n),
          static_cast<int>(local_k), rpu_pl_tiling::WeightType::Fp16,
          false, rpu_pl_tiling::Family::Parallel, 0, 2,
          measured_n_tile, 128);
    }
    return rpu_pl_tiling::select_tile_acc16(
        static_cast<int>(local_m), static_cast<int>(local_n),
        static_cast<int>(local_k), /*is_fp16=*/true);
  }();
  const size_t at_n = static_cast<size_t>(tp.n_tile);
  const size_t at_m = static_cast<size_t>(tp.m_tile);
  validate_parallel_linear_grid(local_m, local_n, at_m, at_n);
  std::vector<uint16_t> grid_dims = {
    (uint16_t)CeilDiv(local_n, at_n),
    (uint16_t)CeilDiv(local_m, at_m),
    (uint16_t)1
  };

  const KernelId kernel_id =
      autotile_linear_kernel_id(/*is_fp16=*/true, tp);

  auto register_writer =
      RpuKernelGraph::active().stage_kernel_ddr_registers(
          kernel_id,
          std::vector<GraphDdrRegisterOperandSpec>{
              GraphDdrRegisterOperandSpec{
                  GraphDdrRegisterAbi{
                      GraphDdrRegisterRole::ModelWeight,
                      GraphDdrRegisterAccess::Read,
                      GraphDdrRegisterEncoding::DevAddrShift8LoHi,
                      2, 3},
                  weight}});
  rpu_ddr_flush(wp);

  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(kernel != nullptr, "autotile: failed to get FP16 ACC16 tile m",
              at_m, "n", at_n, "k", tp.k_tile);
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel,
      rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, output_spm_addr, bias_spm_addr,
          static_cast<uint32_t>(local_m), static_cast<uint32_t>(local_n),
          static_cast<uint32_t>(local_k),
          static_cast<uint16_t>(bias_spm_addr != 0),
          static_cast<uint16_t>(num_cores),
          static_cast<uint32_t>(local_k * dwidth),
          static_cast<uint32_t>(local_n * dwidth),
          0, static_cast<uint16_t>(partition), 2});
  register_writer.write(*kernel);

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i) core_list.push_back(i);
  wq->enqueu_kernel(*kernel, grid_dims, core_list);
}

// Exact Vision FC1 + BASE tanh-GELU. Preserve each current ACC16 auto tile,
// FP16 bias retirement, unchanged packed owners and typed DDR register ABI.

// Exact Action T51/H768/Q4096/KV1024/TP8 QKV dispatch. Each branch retains
// the current auto ACC16 tile, independent swizzled owners and bias order.

// Exact no-bias M224/H2560/Q4096/KV1024/TP8 language prefill.
// Only dispatch is combined; both original K128/ACC16 bodies are retained.

// Exact biased Vision M768/H1024/QKV1024/TP8 ACC16 dispatch.
// Preserve independent packed owners, per-channel scales and bias retirement.

static void check_wall_action_spm_weight_range(
    uint32_t weight_spm_addr,
    uint64_t weight_bytes,
    const char* name) {
  TORCH_CHECK(SPM_ALLOC.is_initialized(),
              "Wall Action SPM-weight launcher requires initialized SPM");
  const uint32_t spm_base0 = SPM_ALLOC.addr(0, 0);
  const bool in_range =
      weight_spm_addr >= spm_base0 &&
      weight_bytes <= SpmAllocator::SPM_USABLE &&
      static_cast<uint64_t>(weight_spm_addr - spm_base0) <=
          SpmAllocator::SPM_USABLE - weight_bytes;
  TORCH_CHECK(in_range && weight_spm_addr % 256 == 0,
              "Wall Action ", name,
              " compact weight must be a 256-byte-aligned local SPM range");
}

// HyVLA's M51 Gate/Up pair uses the reviewed runtime-M Wall SPM payload.
// Keep the separate Wall launcher and its M20 owner contract unchanged.

void rpu_launch_wall_action_gate_up_w8a16_multibase_spm_kernel(
    uint32_t input_spm_addr,
    const at::Tensor& gate_weight,
    const at::Tensor& up_weight,
    uint32_t gate_output_spm_addr,
    uint32_t up_output_spm_addr,
    const at::Tensor& gate_scale,
    const at::Tensor& up_scale,
    uint32_t gate_weight_spm_addr,
    uint32_t up_weight_spm_addr,
    const RpuWallCompactRouteConfig& sorting, int64_t rows) {
  const bool fp16 = gate_weight.scalar_type() == at::kHalf;
  TORCH_CHECK(!fp16 || (sorting.fp16_transfer_mask & 4u),
              "Wall FP16 Action transfer requires its cold opt-in");
  TORCH_CHECK(wall_action_fused_rows_supported(rows, sorting),
              "Wall Action fusion requires M20 or cold opted-in M32");
  const int64_t kM = rows;
  constexpr int64_t kK = 1024;
  constexpr int64_t kN = 2048;
  constexpr int64_t kNPerCore = 256;
  const uint64_t kWeightBytes = kNPerCore * kK * (fp16 ? 2 : 1);
  const bool use_spm_weight =
      gate_weight_spm_addr != 0 || up_weight_spm_addr != 0;
  // The M592 SPM-weight payload has the same runtime M loop as DDR. The
  // separate A16-resident payload retains its exact M20 activation layout.
  TORCH_CHECK(rows == 20 || !use_spm_weight || !sorting.action_activation_reuse,
              "Wall Action M32 Gate/Up does not admit resident activation reuse");
  TORCH_CHECK(!use_spm_weight ||
                  (gate_weight_spm_addr != 0 && up_weight_spm_addr != 0),
              "Wall Action gate+up requires both local SPM weight addresses");

  auto check_weight = [&](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.scalar_type() == (fp16 ? at::kHalf : at::kChar) &&
                    tensor.is_contiguous() && tensor.dim() == 2 &&
                    tensor.size(0) == kN && tensor.size(1) == kK,
                "Wall Action gate+up multibase ", name,
                " weight must be contiguous device int8 [", kN, ",", kK,
                "], got ", tensor.sizes());
  };
  auto check_scale = [&](const at::Tensor& tensor, const char* name) {
    if (fp16) { TORCH_CHECK(!tensor.defined(), "FP16 has no quant scale"); return; }
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous() && tensor.dim() == 1 &&
                    tensor.size(0) == kN,
                "Wall Action gate+up multibase ", name,
                " scale must be contiguous device fp16 [", kN, "], got ",
                tensor.sizes());
  };
  if (use_spm_weight) {
    check_wall_action_spm_weight_range(
        gate_weight_spm_addr, kWeightBytes, "gate");
    check_wall_action_spm_weight_range(
        up_weight_spm_addr, kWeightBytes, "up");
  } else {
    check_weight(gate_weight, "gate");
    check_weight(up_weight, "up");
  }
  check_scale(gate_scale, "gate");
  check_scale(up_scale, "up");
  TORCH_CHECK(input_spm_addr != 0 && gate_output_spm_addr != 0 &&
                  up_output_spm_addr != 0 &&
                  gate_output_spm_addr != up_output_spm_addr,
              "Wall Action gate+up multibase requires non-zero distinct "
              "gate/up SPM outputs");

  const auto selected = rpu_pi_wall::select((use_spm_weight ? rpu_pi_wall::Operation::SharedRawSpmWeight : rpu_pi_wall::Operation::SharedRaw), (fp16 ? rpu_pl_tiling::WeightType::Fp16 : rpu_pl_tiling::WeightType::Int8), false, rows, kNPerCore, kK);
  const auto kernel_id = pi_wall_kernel_id(selected.ordinal);
  std::vector<GraphDdrRegisterOperandSpec> operands;
  if (!use_spm_weight) {
    operands.push_back(GraphDdrRegisterOperandSpec{
        GraphDdrRegisterAbi{
            GraphDdrRegisterRole::Int8ModelWeight,
            GraphDdrRegisterAccess::Read,
            GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3},
        gate_weight});
  }
  operands.push_back(GraphDdrRegisterOperandSpec{
      GraphDdrRegisterAbi{
          GraphDdrRegisterRole::PerChannelScale,
          GraphDdrRegisterAccess::Read,
          GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21},
      gate_scale});
  if (!use_spm_weight) {
    operands.push_back(GraphDdrRegisterOperandSpec{
        GraphDdrRegisterAbi{
            GraphDdrRegisterRole::Int8ModelWeight,
            GraphDdrRegisterAccess::Read,
            GraphDdrRegisterEncoding::DevAddrShift8LoHi, 32, 33},
        up_weight});
  }
  operands.push_back(GraphDdrRegisterOperandSpec{
      GraphDdrRegisterAbi{
          GraphDdrRegisterRole::PerChannelScale,
          GraphDdrRegisterAccess::Read,
          GraphDdrRegisterEncoding::DevAddrShift8LoHi, 34, 35},
      up_scale});
  auto register_writer =
      wall_precision_registers(
          kernel_id, fp16, std::move(operands));

  if (!use_spm_weight) {
    for (const at::Tensor* tensor : {&gate_weight, &up_weight}) {
      if (!tensor->defined()) continue;
    rpu_ddr_flush(tensor->data_ptr());
      TORCH_CHECK(RpuGetDevAddr(tensor->data_ptr()) % 256 == 0,
                  "Wall Action gate+up multibase DDR weight is not 256-byte "
                  "aligned");
    }
  }
  for (const at::Tensor* tensor : {&gate_scale, &up_scale}) {
    if (!tensor->defined()) continue;
    rpu_ddr_flush(tensor->data_ptr());
    TORCH_CHECK(RpuGetDevAddr(tensor->data_ptr()) % 256 == 0,
                "Wall Action gate+up multibase DDR scale is not 256-byte "
                "aligned");
  }

  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(kernel != nullptr, "Current shared-input Action kernel is absent");
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel,
      rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, gate_output_spm_addr, 0,
          static_cast<uint32_t>(kM), static_cast<uint32_t>(kNPerCore),
          static_cast<uint32_t>(kK), 0, NUM_CORES,
          static_cast<uint32_t>(kK * sizeof(c10::Half)),
          static_cast<uint32_t>(kNPerCore * sizeof(c10::Half)), 0, 1, static_cast<uint16_t>(fp16 ? 2 : 1)});
  if (use_spm_weight) {
    rpu_pl_tiling::set_u32_reg_pair(*kernel, 2, gate_weight_spm_addr);
    rpu_pl_tiling::set_u32_reg_pair(*kernel, 32, up_weight_spm_addr);
  }
  kernel->set_regs(36, static_cast<uint16_t>(up_output_spm_addr));
  kernel->set_regs(37, static_cast<uint16_t>(up_output_spm_addr >> 16));
  register_writer.write(*kernel);

  auto* queue = GET_QUEUE(NUM_CORES);
  queue->set_broadcast_mode(true);
  const std::vector<uint8_t> cores{0, 1, 2, 3, 4, 5, 6, 7};
  queue->enqueu_kernel(*kernel, {selected.grid_x, selected.grid_y, 1}, cores);
}


void rpu_launch_qwen3vl_4b_prefill_gate_up_swiglu_w8a16_spm_kernel(
    uint32_t input_spm_addr,
    const at::Tensor& gate_weight,
    const at::Tensor& up_weight,
    uint32_t gate_output_spm_addr,
    int64_t rows,
    const at::Tensor& gate_scale,
    const at::Tensor& up_scale) {
  constexpr int64_t kK = 2560;
  constexpr int64_t kN = 9728;
  constexpr int64_t kNPerCore = kN / NUM_CORES;
  TORCH_CHECK(rows >= 16 && rows <= 256 && rows % 16 == 0,
              "Qwen3-VL 4B Prefill fused gate+up+SwiGLU rows must be "
              "16-aligned in [16,256], got ", rows);
  auto check_weight = [&](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.defined() &&
                    tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.scalar_type() == at::kChar && tensor.is_contiguous() &&
                    tensor.dim() == 2 && tensor.size(0) == kN && tensor.size(1) == kK,
                "Qwen3-VL 4B Prefill fused ", name,
                " weight must be contiguous device int8 [9728,2560]");
  };
  auto check_scale = [&](const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.defined() &&
                    tensor.device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor.scalar_type() == at::kHalf && tensor.is_contiguous() &&
                    tensor.dim() == 1 && tensor.size(0) == kN,
                "Qwen3-VL 4B Prefill fused ", name,
                " scale must be contiguous device fp16 [9728]");
  };
  check_weight(gate_weight, "gate");
  check_weight(up_weight, "up");
  check_scale(gate_scale, "gate");
  check_scale(up_scale, "up");
  TORCH_CHECK(SPM_ALLOC.is_initialized(),
              "Qwen3-VL 4B Prefill fused gate+up requires initialized SPM");
  const uint32_t spm_base0 = SPM_ALLOC.addr(0, 0);
  const uint64_t input_bytes = rows * kK * sizeof(c10::Half);
  const uint64_t output_bytes = rows * kNPerCore * sizeof(c10::Half);
  const auto in_spm = [spm_base0](uint32_t address, uint64_t bytes) {
    return address >= spm_base0 && address % 256 == 0 &&
        bytes <= SpmAllocator::SPM_USABLE &&
        static_cast<uint64_t>(address) - spm_base0 <=
            SpmAllocator::SPM_USABLE - bytes;
  };
  TORCH_CHECK(in_spm(input_spm_addr, input_bytes) &&
                  in_spm(gate_output_spm_addr, output_bytes) &&
                  (static_cast<uint64_t>(input_spm_addr) + input_bytes <=
                       gate_output_spm_addr ||
                   static_cast<uint64_t>(gate_output_spm_addr) + output_bytes <=
                       input_spm_addr),
              "Qwen3-VL 4B Prefill fused gate+up requires disjoint, "
              "256-byte-aligned in-range absolute SPM operands");

  const auto selected = rpu_pi_wall::select(rpu_pi_wall::Operation::SharedSilu,
      rpu_pl_tiling::WeightType::Int8, false, rows, kNPerCore, kK);
  const KernelId kernel_id = pi_wall_kernel_id(selected.ordinal);
  auto register_writer =
      RpuKernelGraph::active().stage_kernel_ddr_registers(
          kernel_id,
          std::vector<GraphDdrRegisterOperandSpec>{
              {GraphDdrRegisterAbi{
                   GraphDdrRegisterRole::Int8ModelWeight,
                   GraphDdrRegisterAccess::Read,
                   GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3},
               gate_weight},
              {GraphDdrRegisterAbi{
                   GraphDdrRegisterRole::PerChannelScale,
                   GraphDdrRegisterAccess::Read,
                   GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21},
               gate_scale},
              {GraphDdrRegisterAbi{
                   GraphDdrRegisterRole::Int8ModelWeight,
                   GraphDdrRegisterAccess::Read,
                   GraphDdrRegisterEncoding::DevAddrShift8LoHi, 32, 33},
               up_weight},
              {GraphDdrRegisterAbi{
                   GraphDdrRegisterRole::PerChannelScale,
                   GraphDdrRegisterAccess::Read,
                   GraphDdrRegisterEncoding::DevAddrShift8LoHi, 34, 35},
               up_scale}});
  for (const at::Tensor* tensor :
       {&gate_weight, &up_weight, &gate_scale, &up_scale}) {
    rpu_ddr_flush(tensor->data_ptr());
    TORCH_CHECK(RpuGetDevAddr(tensor->data_ptr()) % 256 == 0,
                "Qwen3-VL 4B Prefill fused gate+up DDR operand is not "
                "256-byte aligned");
    RpuKernelGraph::active().keep_alive(*tensor);
  }
  Kernel_t* kernel = GET_KERNEL(kernel_id);
  TORCH_CHECK(kernel != nullptr,
              "Current Qwen3-VL prefill SwiGLU kernel missing from expansion ref");
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel, rpu_pl_tiling::ParallelLinearRegisterArgs{
          input_spm_addr, 0, gate_output_spm_addr, 0,
          static_cast<uint32_t>(rows), static_cast<uint32_t>(kNPerCore),
          static_cast<uint32_t>(kK), 0, NUM_CORES,
          static_cast<uint32_t>(kK * sizeof(c10::Half)),
          static_cast<uint32_t>(kNPerCore * sizeof(c10::Half)), 0, 1, 1});
  // This existing direct-store payload ignores the legacy scratch p28..31.
  // The COMPLETE owner keeps input/gate lifetimes; no out-of-band SPM is used.
  register_writer.write(*kernel);
  auto* queue = GET_QUEUE(NUM_CORES);
  queue->set_broadcast_mode(true);
  const std::vector<uint8_t> cores{0, 1, 2, 3, 4, 5, 6, 7};
  queue->enqueu_kernel(*kernel, {selected.grid_x, selected.grid_y, 1}, cores);
}

// The FP16 payload uses runtime M/N/K and retires each N tile independently.
// Unlike its W8 counterpart it does not read the external scratch registers.
template <int64_t Rows, int64_t Hidden, int64_t Intermediate>






















// Generic W8A8 tile, column partition without bias: FP16 X is replicated at
// full K on every lane, the kernel quantizes it per row, and the FP32 scale is
// [N] in channel order. M/N/K come from the caller's owner; the tile from the
// selector.
void rpu_launch_linear_w8a8_spm_to_spm_kernel(
    uint32_t input_spm_addr, const at::Tensor& weight, uint32_t output_spm_addr,
    const at::Tensor& scale, int64_t M, int64_t N, int64_t K, int num_cores) {
  validate_parallel_linear_geometry(M, N, K, /*partition=*/1, num_cores);
  TORCH_CHECK(weight.defined() && weight.device().type() == at::kPrivateUse1 &&
                  weight.scalar_type() == at::kChar && weight.is_contiguous() &&
                  weight.storage_offset() == 0 &&
                  weight.sizes() == at::IntArrayRef({N, K}),
              "W8A8 Linear requires installed RPU int8 weight [N,K]");
  TORCH_CHECK(scale.defined() && scale.device().type() == at::kPrivateUse1 &&
                  scale.scalar_type() == at::kFloat && scale.is_contiguous() &&
                  scale.storage_offset() == 0 &&
                  scale.sizes() == at::IntArrayRef({N}),
              "W8A8 Linear requires cold promoted RPU FP32 scale [N]");
  TORCH_CHECK(SPM_ALLOC.is_initialized(), "W8A8 Linear requires initialized SPM");
  const int64_t local_n = N / num_cores;
  const uint64_t input_bytes = static_cast<uint64_t>(M) * K * 2;
  const uint64_t output_bytes = static_cast<uint64_t>(M) * local_n * 2;
  const uint32_t spm_base = SPM_ALLOC.addr(0, 0);
  for (const auto& range : std::array<std::pair<uint32_t, uint64_t>, 2>{{
           {input_spm_addr, input_bytes}, {output_spm_addr, output_bytes}}}) {
    TORCH_CHECK(range.first >= spm_base && range.first % 256 == 0 &&
                    range.second <= SpmAllocator::SPM_USABLE &&
                    static_cast<uint64_t>(range.first - spm_base) <=
                        SpmAllocator::SPM_USABLE - range.second,
                "W8A8 Linear requires aligned bounded local SPM ranges");
  }
  TORCH_CHECK(input_spm_addr + input_bytes <= output_spm_addr ||
                  output_spm_addr + output_bytes <= input_spm_addr,
              "W8A8 Linear input and output must be disjoint");
  const auto selected = rpu_pi_wall::select(
      rpu_pi_wall::Operation::A8Online, rpu_pl_tiling::WeightType::Int8,
      /*acc32=*/true, static_cast<int>(M), static_cast<int>(local_n),
      static_cast<int>(K));
  const KernelId id = pi_wall_kernel_id(selected.ordinal);
  auto writer = RpuKernelGraph::active().stage_kernel_ddr_registers(id,
      std::vector<GraphDdrRegisterOperandSpec>{
        {{GraphDdrRegisterRole::Int8ModelWeight, GraphDdrRegisterAccess::Read,
          GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3}, weight},
        {{GraphDdrRegisterRole::Fp32PerChannelScale, GraphDdrRegisterAccess::Read,
          GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21}, scale}});
  for (const auto* tensor : {&weight, &scale}) {
    const uint64_t address = RpuGetDevAddr(tensor->data_ptr());
    TORCH_CHECK(address && address % 256 == 0 && (address >> 8) <= UINT32_MAX,
                "W8A8 Linear DDR operand exceeds the aligned shift8 ABI");
    rpu_ddr_flush(tensor->data_ptr());
  }
  auto* kernel = GET_KERNEL(id);
  TORCH_CHECK(kernel != nullptr,
              rpu_pi_wall::candidate_names[selected.ordinal],
              " missing from the selected operator ref");
  kernel->reset_regs();
  rpu_pl_tiling::set_parallel_linear_regs(
      *kernel, rpu_pl_tiling::ParallelLinearRegisterArgs{
                   input_spm_addr, RpuGetDevAddr(weight.data_ptr()),
                   output_spm_addr, 0,
                   static_cast<uint32_t>(M), static_cast<uint32_t>(local_n),
                   static_cast<uint32_t>(K), 0,
                   static_cast<uint16_t>(num_cores),
                   static_cast<uint32_t>(K * 2),
                   static_cast<uint32_t>(local_n * 2),
                   RpuGetDevAddr(scale.data_ptr()),
                   /*partition=*/1, /*dtype_mode=*/1, /*x_dtype=*/2});
  kernel->set_regs(50, static_cast<uint16_t>(0x57f0));
  kernel->set_regs(51, static_cast<uint16_t>(0xd7f0));
  kernel->set_regs(64, selected.grid_x);
  kernel->set_regs(65, selected.grid_y);
  kernel->set_regs(66, static_cast<uint16_t>(1));
  writer.write(*kernel);
  auto* queue = GET_QUEUE(num_cores);
  queue->set_broadcast_mode(true);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i) core_list.push_back(static_cast<uint8_t>(i));
  queue->enqueu_kernel(*kernel, {selected.grid_x, selected.grid_y, static_cast<uint16_t>(1)}, core_list);
}
























static ActionNvfp4V2Plan plan_action_nvfp4_v2(
    const at::Tensor& weight, const at::Tensor& scale, int64_t rows, int64_t n,
    int64_t k, int partition, int cores, bool linear_acc32, bool pi05,
    const at::Tensor& tile_scale, uint32_t spm_scale, int db_candidate) {
  const bool col = partition == 1;
  TORCH_CHECK(cores == 4 || cores == 6 || cores == 8,
              "Action NVFP4 v2 requires 4, 6 or 8 lanes");
  // Q/O keep 2048; the MLP is 4096, or its zero-padded six-lane width.
  const int64_t mlp = v3::pi05_mlp_physical_size(
      4096, cores, v3::Pi05ReducedPrecision::NVFP4);
  const int64_t ln = col ? n / cores : n, lk = col ? k : k / cores;
  // An explicit DB candidate (1, or 2 for a full tile-contiguous scale owner)
  // names its payload instead of the Pi routing below.
  const bool candidate_tscale = db_candidate == 2;
  TORCH_CHECK(db_candidate >= 0 && db_candidate <= 2 &&
                  (db_candidate == 0 || (!linear_acc32 && cores == 8 &&
                   rows > 0 && rows <= 64 && ln % 64 == 0 && lk % 128 == 0)),
              "Pi DB candidate requires ACC16/TP8/M<=64 and full N64/K128 tiles");
  TORCH_CHECK((col && k == 1024 && (n == 2048 || n == mlp) && n % (cores * 16) == 0) ||
                  (partition == 0 && n == 1024 && (k == 2048 || k == mlp) &&
                   k % (cores * 64) == 0),
              "Action NVFP4 v2 requires admitted projection geometry");
  TORCH_CHECK(weight.scalar_type() == at::kByte && scale.scalar_type() == at::kByte &&
                  weight.device().type() == at::kPrivateUse1 && scale.device() == weight.device() &&
                  weight.is_contiguous() && scale.is_contiguous() &&
                  weight.sizes() == at::IntArrayRef({n, k / 2}) &&
                  (candidate_tscale
                      ? scale.sizes() == at::IntArrayRef({ln / 64, lk / 128, 8, 512})
                      : scale.sizes() == at::IntArrayRef({k / 16, n})),
              "Action NVFP4 v2 packed weight/FP8 scale shape, dtype or device mismatch");
  if (candidate_tscale) {
    TORCH_CHECK(RpuGetDevAddr(scale.data_ptr()) % 4096 == 0,
                "Pi tile-contiguous scale requires a 4096-byte aligned full owner");
  }
  const bool gate_up = col && n == mlp;
  const auto tile = db_candidate ? rpu_pl_tiling::TilePick{64, 64, 128} : linear_acc32
      ? rpu_pl_tiling::TilePick{gate_up ? 48 : 64, gate_up ? 384 : 320}
      : rpu_pl_tiling::select_tile_nvfp4_acc16(rows, ln, lk);
  // Pi rows <= 64 on the M320N64 tile may take its double-buffered sibling,
  // which has the same register ABI and output bytes.
  const bool double_buffered = !db_candidate && pi05 && !linear_acc32 && cores == 8 &&
      ln % 64 == 0 && lk % 128 == 0 && tile.n_tile == 64 && tile.m_tile == 320 &&
      pi05_nvfp4_acc16_linear_double_buffered(rows);
  // That sibling reads the same scales from a tile-contiguous companion when
  // the caller installed one (rpu_pack_pi05_nvfp4_tile_scale).
  const bool tile_scaled = double_buffered && tile_scale.defined();
  TORCH_CHECK(!tile_scaled ||
                  (tile_scale.scalar_type() == at::kByte && tile_scale.device() == scale.device() &&
                   tile_scale.is_contiguous() && tile_scale.sizes() == scale.sizes() &&
                   lk % 128 == 0 && ln % 64 == 0),
              "Action NVFP4 v2 tile-scale companion shape, dtype or device mismatch");
  // Its SPM-scale sibling reads this core's tiles of the same companion from
  // the slab at spm_scale, which the caller filled.
  const bool spm_scaled = spm_scale != 0;
  TORCH_CHECK(!spm_scaled ||
                  (tile_scaled && SPM_ALLOC.is_initialized() &&
                   spm_scale >= SPM_ALLOC.addr(0, 0) && spm_scale % 256 == 0 &&
                   uint64_t{spm_scale - SPM_ALLOC.addr(0, 0)} + k / 16 * n / cores <= SpmAllocator::SPM_USABLE),
              "Action NVFP4 v2 SPM scale requires the tile-scale payload and an in-range slab");
  const uint16_t nt = tile.n_tile, mt = double_buffered ? 64 : tile.m_tile;
  const auto id = db_candidate
      ? (candidate_tscale ? KernelId::PI05_NVFP4_LINEAR_DB_TSCALE : KernelId::PI05_NVFP4_LINEAR_DB)
      : linear_acc32
      ? (gate_up ? KernelId::PARALLEL_LINEAR_NVFP4_V2_M384N48
                 : KernelId::PARALLEL_LINEAR_NVFP4_V2_M320N64)
      : spm_scaled ? KernelId::PI05_NVFP4_LINEAR_DB_SSPM
      : tile_scaled ? KernelId::PI05_NVFP4_LINEAR_DB_TSCALE
      : double_buffered ? KernelId::PI05_NVFP4_LINEAR_DB
                        : autotile_nvfp4_acc16_kernel_id(tile.n_tile);
  return {id, spm_scaled, tile_scaled ? &tile_scale : &scale, ln, lk,
          static_cast<uint16_t>((ln + nt - 1) / nt), static_cast<uint16_t>((rows + mt - 1) / mt)};
}

// Registers 0..27 of the plan's payload; the DDR writer fills 2/3 (and 20/21
// unless the scales are in SPM).
template <typename Kernel>
static void write_action_nvfp4_v2_regs(
    Kernel& kernel, const ActionNvfp4V2Plan& plan, uint32_t input, uint32_t output,
    int64_t rows, int partition, int cores, uint32_t tensor_scale, uint16_t layer,
    uint32_t spm_scale) {
  const auto u16 = [&](int reg, uint16_t value) { kernel.set_regs(reg, value); };
  const auto u32 = [&](int reg, uint32_t value) { u16(reg, value & 0xffff); u16(reg + 1, value >> 16); };
  const int64_t ln = plan.ln, lk = plan.lk;
  u32(0, input); u32(4, output); u32(6, 0);
  u16(8, rows); u32(10, ln); u16(12, lk); u16(13, lk / 64);
  u16(14, 0); u16(15, cores); u32(16, lk * 2); u32(18, ln * 2);
  u32(22, cores * ln * 2); u32(24, tensor_scale); u16(26, partition == 1); u16(27, layer);
  if (plan.spm_scaled) u32(20, spm_scale);
}

static void launch_action_nvfp4_v2_kernel(
    uint32_t input, const at::Tensor& weight, uint32_t output,
    int64_t rows, int64_t n, int64_t k, int partition, int cores,
    const at::Tensor& scale, uint32_t tensor_scale, uint16_t layer,
    bool linear_acc32, bool pi05 = false, const at::Tensor& tile_scale = at::Tensor(),
    uint32_t spm_scale = 0, const Pi05SplitKvMerge* merge = nullptr, int db_candidate = 0) {
  const auto plan = plan_action_nvfp4_v2(weight, scale, rows, n, k, partition, cores,
                                         linear_acc32, pi05, tile_scale, spm_scale,
                                         db_candidate);
  const at::Tensor& block_scale = *plan.block_scale;
  // A merge left by the split-KV attention writes this launch's input rows.
  // The one-row-block SPM-scale payload has a merge + O sibling, which runs
  // the merge on blocks [0, merge grid) and this Linear's N64 blocks after
  // them; any other payload runs after the merge.
  const bool merge_o = merge != nullptr && plan.id == KernelId::PI05_NVFP4_LINEAR_DB_SSPM &&
                       plan.gy == 1 && partition == 0;
  if (merge != nullptr && !merge_o) rpu_launch_pi05_split_kv_merge(*merge);
  const KernelId id = !merge_o ? plan.id
      : merge->rot_ov ? KernelId::PI05_SPLIT_KV_MERGE_ROT_OV_O_NVFP4_ACC16_M64N64K128_DB_SSPM
                      : KernelId::PI05_SPLIT_KV_MERGE_O_NVFP4_ACC16_M64N64K128_DB_SSPM;
  std::vector<GraphDdrRegisterOperandSpec> ddr_operands{
      {{GraphDdrRegisterRole::PackedFp4ModelWeight, GraphDdrRegisterAccess::Read,
        GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3}, weight}};
  if (!plan.spm_scaled) {
    ddr_operands.push_back(
        {{GraphDdrRegisterRole::Fp8BlockScale, GraphDdrRegisterAccess::Read,
          GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21}, block_scale});
  }
  auto writer = RpuKernelGraph::active().stage_kernel_ddr_registers(id, std::move(ddr_operands));
  rpu_ddr_flush(weight.data_ptr());
  rpu_ddr_flush(block_scale.data_ptr());
  auto* kernel = GET_KERNEL(id);
  TORCH_CHECK(kernel, "Action NVFP4 v2 kernel missing: install the striped-v2 expansion REF");
  kernel->reset_regs();
  write_action_nvfp4_v2_regs(*kernel, plan, input, output, rows, partition, cores,
                             tensor_scale, layer, spm_scale);
  uint16_t gx = plan.gx;
  if (merge_o) {
    // The Linear's blocks wait at core counter 0 for every merge block.
    gx += pi05_split_kv_write_merge_o_regs(kernel, *merge);
    kernel->set_regs(128, uint32_t{0});
    kernel->set_regs(130, uint32_t{0});
  }
  kernel->set_regs(64, gx); kernel->set_regs(65, plan.gy); kernel->set_regs(66, uint16_t{1});
  writer.write(*kernel);
  auto* queue = GET_QUEUE(cores);
  queue->set_broadcast_mode(true);
  std::vector<uint8_t> core_list;
  for (int core = 0; core < cores; ++core) core_list.push_back(core);
  queue->enqueu_kernel(*kernel, {gx, plan.gy, uint16_t{1}}, core_list);
}


void rpu_launch_pi05_nvfp4_v2_kernel(
    uint32_t input, const at::Tensor& weight, uint32_t output,
    int64_t rows, int64_t n, int64_t k, int partition, int cores,
    const at::Tensor& scale, uint32_t tensor_scale, uint16_t layer,
    bool linear_acc32, const at::Tensor& tile_scale, uint32_t spm_scale,
    const Pi05SplitKvMerge* merge) {
  TORCH_CHECK((cores == 4 || cores == 6 || cores == 8) && rows > 0 && rows <= 64 &&
                  layer < 18 && tensor_scale != 0 &&
                  (cores == 8 || (!tile_scale.defined() && spm_scale == 0 && merge == nullptr)),
              "Pi05 NVFP4 v2 requires 4, 6 or 8 lanes, <=64 action rows, layer<18 and tensor-scale SPM");
  TORCH_CHECK(merge == nullptr ||
                  (cores == 8 && merge->plan.seq_q == rows && SPM_ALLOC.addr(0, merge->output_off) == input),
              "Pi05 NVFP4 v2 input rows differ from the deferred merge's output");
  launch_action_nvfp4_v2_kernel(input, weight, output, rows, n, k, partition,
                               cores, scale, tensor_scale, layer, linear_acc32,
                               /*pi05=*/true, tile_scale, spm_scale, merge);
}


void rpu_parallel_linear_w4_test_out(
    const at::Tensor& input_per_core, const at::Tensor& weight,
    const at::Tensor& scale, const std::optional<at::Tensor>& negative_zero,
    const at::Tensor& output_per_core, bool is_col_parallel, bool linear_acc32) {
  TORCH_CHECK(weight.defined() && weight.scalar_type() == at::kByte &&
                  weight.dim() == 2 && weight.is_contiguous(),
              "W4 probe requires packed uint8 [N,K/2] weight");
  for (const auto* tensor : {&input_per_core, &output_per_core}) {
    TORCH_CHECK(tensor->defined() &&
                    tensor->device().type() == c10::DeviceType::PrivateUse1 &&
                    tensor->scalar_type() == at::kHalf && tensor->dim() == 3 &&
                    tensor->is_contiguous(),
                "W4 probe input/output must be contiguous device FP16 [cores,M,local_dim]");
  }
  const int64_t cores = input_per_core.size(0), m = input_per_core.size(1);
  const int64_t n = weight.size(0), k = weight.size(1) * 2;
  const int partition = is_col_parallel ? 1 : 0;
  validate_parallel_linear_geometry(m, n, k, partition, cores);
  const int64_t local_k = is_col_parallel ? k : k / cores;
  const int64_t local_n = is_col_parallel ? n / cores : n;
  TORCH_CHECK(input_per_core.size(2) == local_k &&
                  output_per_core.sizes() == at::IntArrayRef({cores, m, local_n}),
              "W4 probe per-core input/output shape mismatch");
  TORCH_CHECK(scale.defined() && scale.scalar_type() == at::kHalf &&
                  scale.dim() == 2 && scale.is_contiguous() &&
                  scale.device() == input_per_core.device() &&
                  weight.device() == input_per_core.device(),
              "W4 probe requires device weight and contiguous FP16 2D scale metadata");
  if (negative_zero.has_value() && negative_zero->defined() && negative_zero->numel()) {
    TORCH_CHECK(negative_zero->device() == scale.device() &&
                    negative_zero->scalar_type() == at::kHalf &&
                    negative_zero->is_contiguous() &&
                    negative_zero->sizes() == scale.sizes(),
                "W4 probe negative_zero must match FP16 scale metadata");
  }
  at::assert_no_overlap(output_per_core, input_per_core);
  at::assert_no_overlap(output_per_core, weight);
  at::assert_no_overlap(output_per_core, scale);
  if (negative_zero.has_value() && negative_zero->defined() && negative_zero->numel())
    at::assert_no_overlap(output_per_core, *negative_zero);
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scope;
  const uint32_t input_addr = SPM_ALLOC.addr(0,
      SPM_ALLOC.alloc_temporary(m * local_k * sizeof(c10::Half)));
  const uint32_t output_addr = SPM_ALLOC.addr(0,
      SPM_ALLOC.alloc_temporary(m * local_n * sizeof(c10::Half)));
  rpu_launch_ddr_scatter_spm_dma(input_per_core, 0, m * local_k,
      m * local_k * sizeof(c10::Half), input_addr, cores);
  rpu_launch_linear_spm_to_spm_acc16_kernel(
      input_addr, weight, output_addr, m, n, k, partition, cores, 0, scale,
      0, 0, linear_acc32, false, false, false,
      negative_zero.value_or(at::Tensor{}));
  rpu_launch_spm_scatter_ddr_dma(output_addr, output_per_core, 0,
      m * local_n, m * local_n * sizeof(c10::Half), cores);
}
