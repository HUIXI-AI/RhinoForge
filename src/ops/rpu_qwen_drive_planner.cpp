#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <torch/library.h>
#include <cmath>

namespace {

constexpr int kNoMask = 0;

static at::Tensor qwen_drive_planner_resident_prefix(
    const at::Tensor& input, at::TensorList weights, const at::Tensor& parameters,
    const at::Tensor& modulation, const at::Tensor& cos, const at::Tensor& sin,
    at::TensorList keys, at::TensorList values, int64_t prefix, double epsilon) {
  constexpr int64_t m = 50, h = 1024, d = 256, cores = 8, a = 2 * d, f = 448;
  constexpr int64_t p = 2 * h + 2 * d, c = 6 * h, fused_qkv = 2 * a + 2 * d;
  const int64_t layers = keys.size();
  TORCH_CHECK(!RpuKernelGraph::has_active() && layers > 0 && layers <= 23 &&
              static_cast< int64_t>(values.size()) == layers &&
              static_cast< int64_t>(weights.size()) == 4 * layers &&
              prefix >= 0 && prefix <= 8192 - m && std::isfinite(epsilon) && epsilon > 0 &&
              c10::Half(epsilon) > c10::Half(0), "unsupported Planner resident graph");
  auto check = [&](const at::Tensor& x, at::IntArrayRef shape) {
    TORCH_CHECK(x.device().type() == at::kPrivateUse1 && x.device() == input.device() &&
                x.scalar_type() == at::kHalf && x.is_contiguous() && x.sizes() == shape,
                "invalid Planner resident operand ", x.sizes(), ", expected ", shape);
  };
  check(input, {m, h});
  check(parameters, {layers, p});
  check(modulation, {layers, c});
  check(cos, {m, 32});
  check(sin, {m, 32});
  TORCH_CHECK(!parameters.is_alias_of(modulation), "Planner parameter buffers overlap");
  const auto blocks = (prefix + m + 15)/16;
  for (int64_t layer = 0; layer < layers; ++layer) {
    check(weights[4 * layer], {cores * fused_qkv, h});
    check(weights[4 * layer + 1], {h, cores * a});
    check(weights[4 * layer + 2], {2 * cores * f, h});
    check(weights[4 * layer + 3], {h, cores * f});
    check(keys[layer], {1, blocks, 1, 16, cores, 16, 16});
    check(values[layer], keys[layer].sizes());
    TORCH_CHECK(!keys[layer].is_alias_of(values[layer]), "Planner KV buffers overlap");
  }
  const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, d, 16, cores, cores, kNoMask};
  TORCH_CHECK(sdpa_call_valid(cfg, m, prefix), "Planner SDPA size is unsupported");
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  auto allocate = [](int64_t elements) { return SPM_ALLOC.alloc_temporary(elements * sizeof(c10::Half)); };
  auto absolute = [](uint32_t offset) { return SPM_ALLOC.addr(0, offset); };
  const auto state = absolute(allocate(m * h)), affine = absolute(allocate(c)), gamma = absolute(allocate(p));
  const auto projected = absolute(allocate(m * h / cores));
  const auto output = at::empty({m, h}, input.options());
  auto rms = [&](uint32_t x, uint32_t y, uint32_t scale, int64_t n, int64_t width) {
    rpu_launch_rmsnorm_spm_kernel(x, y, scale, n, width, epsilon, RpuRmsNormSpmRoute::NEWTON, cores);
  };
  auto broadcast = [&](uint32_t vector, uint32_t matrix, uint32_t dst, int64_t width, ValuOpType op) {
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(vector, matrix, dst, m, width, c10::Half(1), op, false, cores);
  };
  auto norm = [&](uint32_t normalized, uint32_t weight, uint32_t shift, uint32_t scale) {
    rms(state, normalized, weight, m, h);
    rpu_launch_eltwise_binary_scalar_spm_kernel(scale, c10::Half(1), scale, h, ValuOpType::ADD, cores);
    broadcast(scale, normalized, normalized, h, ValuOpType::MUL);
    broadcast(shift, normalized, normalized, h, ValuOpType::ADD);
  };
  auto residual = [&](uint32_t scale) {
    SpmAllocator::ScopedTemporary phase;
    const auto dense = absolute(allocate(m * h));
    rpu_launch_all_gather_spm_kernel(projected, dense, m, h / cores, 2, cores, rpu_resolve_all_gather_schedule(h / cores, 2));
    rpu_launch_eltwise_binary_scalar_spm_kernel(scale, c10::Half(1), scale, h, ValuOpType::ADD, cores);
    broadcast(scale, dense, dense, h, ValuOpType::MUL);
    rpu_launch_eltwise_add_spm_kernel(state, dense, state, m * h);
  };
  auto slice = [&](uint32_t qkv, uint32_t dst, int64_t offset, int64_t width) {
    rpu_launch_slice_spm_kernel(qkv, dst, {m, fused_qkv}, {m, width}, {0, offset}, cores, true);
  };
  const auto plan = rpu_resolve_kvinsert_segment_plan_auto(prefix, m, m, cores, cores, d,
      KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16 | KV_INSERT_CAP_HYBRID2 | KV_INSERT_CAP_HYBRID3);
  RpuKernelGraph graph;
  graph.begin();
  try {
    for (const auto& owner : {input, parameters, modulation, cos, sin, output}) graph.keep_alive(owner);
    for (const auto& owner : weights) graph.keep_alive(owner);
    for (const auto& owner : keys) graph.keep_alive(owner);
    for (const auto& owner : values) graph.keep_alive(owner);
    rpu_launch_ddr_broadcast_spm_dma(input, 0, m * h, state, cores);
    for (int64_t layer = 0; layer < layers; ++layer) {
      rpu_launch_ddr_broadcast_spm_dma(parameters, layer * p, p, gamma, cores);
      rpu_launch_ddr_broadcast_spm_dma(modulation, layer * c, c, affine, cores);
      {
        // QKV and the gathered projection input have disjoint lifetimes.
        SpmAllocator::ScopedTemporary phase;
        const auto attention = allocate(m * a);
        {
          SpmAllocator::ScopedTemporary operands;
          const auto q = allocate(m * a), gate = absolute(allocate(m * a));
          const auto k = allocate(m * d), v = allocate(m * d);
          {
            SpmAllocator::ScopedTemporary split;
            const auto normalized = absolute(allocate(m * h)), qkv = absolute(allocate(m * fused_qkv));
            norm(normalized, gamma, affine, affine + 2 * h);
            rpu_launch_linear_spm_to_spm_kernel(normalized, weights[4 * layer], qkv, m, cores * fused_qkv, h, 1, cores, 0);
            slice(qkv, absolute(q), 0, a);
            slice(qkv, gate, a, a);
            slice(qkv, absolute(k), 2 * a, d);
            slice(qkv, absolute(v), 2 * a + d, d);
          }
          rms(absolute(q), absolute(q), gamma + 4 * h, 2 * m, d);
          rms(absolute(k), absolute(k), gamma + 4 * h + 2 * d, m, d);
          rpu_launch_partial_mrope_spm_kernel(absolute(q), absolute(q), cos, sin, 0, m, 2, d, 64, cores);
          rpu_launch_partial_mrope_spm_kernel(absolute(k), absolute(k), cos, sin, 0, m, 1, d, 64, cores);
          auto key = keys[layer], value = values[layer];
          rpu_launch_insert_kvcache_spm_unified_with_plan(key, value, k, v, cores, d, cores, 0, 0, m, plan);
          const auto sdpa_tmp = allocate(sdpa_compute_tmp_v16_size(cfg, m)*16);
          rpu_launch_sdpa_spm_unified_kernel_v2(key, value, kNoMask, std::nullopt, q, attention, sdpa_tmp, 0, m, 16, cores, d, prefix + m, cores, cores);
          rpu_launch_eltwise_unary_spm_kernel(gate, gate, m * a, ValuOpType::SIGMOID);
          rpu_launch_eltwise_mul_spm_kernel(gate, absolute(attention), absolute(attention), m * a);
        }
        const auto merged = absolute(allocate(m * cores * a));
        rpu_launch_all_gather_spm_kernel(absolute(attention), merged, m, a, 2, cores, rpu_resolve_all_gather_schedule(a, 2));
        rpu_launch_linear_spm_to_spm_kernel(merged, weights[4 * layer + 1], projected, m, h, cores * a, 1, cores, 0);
      }
      residual(affine + 4 * h);
      {
        // Reuse the gate / up scratch once its local SwiGLU result is ready.
        SpmAllocator::ScopedTemporary phase;
        const auto activated = absolute(allocate(m * f));
        {
          SpmAllocator::ScopedTemporary expansion;
          const auto normalized = absolute(allocate(m * h)), gu = absolute(allocate(2 * m * f));
          norm(normalized, gamma + 2 * h, affine + 6 * h, affine + 8 * h);
          rpu_launch_linear_spm_to_spm_kernel(normalized, weights[4 * layer + 2], gu, m, 2 * f * cores, h, 1, cores, 0);
          rpu_launch_silu_mul_exact_strided_spm_kernel(gu, activated, m, f, cores);
        }
        const auto intermediate = absolute(allocate(m * f * cores));
        rpu_launch_all_gather_spm_kernel(activated, intermediate, m, f, 2, cores, rpu_resolve_all_gather_schedule(f, 2));
        rpu_launch_linear_spm_to_spm_kernel(intermediate, weights[4 * layer + 3], projected, m, h, f * cores, 1, cores, 0);
      }
      residual(affine + 10 * h);
    }
    rpu_launch_spm_copy_ddr_dma(state, output, 0, m * h);
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
  m.def("qwen_drive_planner_resident_prefix(Tensor input, Tensor[] weights, Tensor parameters, Tensor modulation, Tensor cos, Tensor sin, Tensor(a!)[] keys, Tensor(b!)[] values, int prefix, float epsilon) -> Tensor",
        TORCH_FN(qwen_drive_planner_resident_prefix));
}
