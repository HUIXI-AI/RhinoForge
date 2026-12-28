#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <torch/library.h>
#include <torch/custom_class.h>
#include <mutex>
#include <cmath>

namespace {

constexpr int kNoMask = 0;

static at::Tensor qwen_drive_planner_trajectory_units(
    const at::Tensor& poses, const at::Tensor& parameters, bool normalize_history) {
  constexpr int64_t width = 16, cores = 8;
  TORCH_CHECK(!RpuKernelGraph::has_active() && poses.dim() == 2 &&
                  poses.size(0) > 0 && poses.size(0) <= 50 && poses.size(1) == width &&
                  parameters.sizes() == at::IntArrayRef({2, width}),
              "Device Planner requires padded poses and per-coordinate parameters");
  for (const auto& tensor : {poses, parameters}) {
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1 && tensor.device() == poses.device() &&
                    tensor.is_contiguous() && tensor.scalar_type() == at::kHalf,
                "Device Planner poses require contiguous FP16 device owners");
  }
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  const auto rows = poses.size(0), count = poses.numel();
  auto spm = [](int64_t elems) {
    return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elems * sizeof(c10::Half)));
  };
  const auto x = spm(count), wrapped = spm(count), scale = spm(2 * width);
  auto output = at::empty_like(poses);
  auto broadcast = [&](uint32_t vector, uint32_t src, uint32_t dst, ValuOpType op, bool reverse = false) {
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
        vector, src, dst, rows, width, c10::Half(1), op, reverse, cores);
  };
  auto scalar = [&](uint32_t src, double value, uint32_t dst, ValuOpType op) {
    rpu_launch_eltwise_binary_scalar_spm_kernel(src, c10::Half(value), dst, count, op, cores);
  };
  constexpr double pi = 3.14159265358979323846;
  RpuKernelGraph graph;
  graph.begin();
  try {
    for (const auto& owner : {poses, parameters, output}) graph.keep_alive(owner);
    rpu_launch_ddr_broadcast_spm_dma(poses, 0, count, x, cores);
    rpu_launch_ddr_broadcast_spm_dma(parameters, 0, 2 * width, scale, cores);
    if (normalize_history) {
      const auto origin = spm(width);
      rpu_launch_ddr_broadcast_spm_dma(poses, 0, width, origin, cores);
      broadcast(origin, x, x, ValuOpType::SUB, true);
    } else {
      broadcast(scale, x, x, ValuOpType::MUL);
    }
    // x - floor((x + pi) / (2*pi)) * 2*pi, applied only to the heading.
    scalar(x, pi, wrapped, ValuOpType::ADD);
    scalar(wrapped, 0.5 / pi, wrapped, ValuOpType::MUL);
    rpu_launch_eltwise_unary_spm_kernel(wrapped, wrapped, count, ValuOpType::FLOOR);
    scalar(wrapped, 2 * pi, wrapped, ValuOpType::MUL);
    broadcast(scale + width * sizeof(c10::Half), wrapped, wrapped, ValuOpType::MUL);
    rpu_launch_eltwise_sub_spm_kernel(x, wrapped, x, count);
    if (normalize_history) broadcast(scale, x, x, ValuOpType::MUL);
    rpu_launch_spm_copy_ddr_dma(x, output, 0, count);
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static at::Tensor qwen_drive_planner_pad_noise(const at::Tensor& noise, double scale) {
  constexpr int rows = 50, dims = 3, padded = 16;
  TORCH_CHECK(!RpuKernelGraph::has_active() && noise.is_contiguous() &&
                  (noise.device().is_cpu() || noise.device().type() == at::kPrivateUse1) &&
                  (noise.scalar_type() == at::kHalf || noise.scalar_type() == at::kFloat) &&
                  noise.sizes() == at::IntArrayRef({1, rows, dims}) && std::isfinite(scale),
              "Expected one contiguous 50-waypoint noise tensor and finite scale");
  // Upload the 150 coordinates into a whole number of 16-byte DMA bursts.
  auto options = noise.options().device(at::kPrivateUse1).dtype(at::kHalf);
  constexpr int transfer = (rows * dims + 7) / 8 * 8;
  auto staging = at::empty({transfer}, options);
  staging.narrow(0, 0, rows * dims).copy_(noise.view({-1}));
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  const auto src = SPM_ALLOC.alloc_temporary(transfer * sizeof(c10::Half));
  const auto dst = SPM_ALLOC.alloc_temporary(rows * padded * sizeof(c10::Half));
  auto output = at::empty({rows, padded}, options);
  RpuKernelGraph graph;
  graph.begin();
  try {
    graph.keep_alive(staging);
    graph.keep_alive(output);
    rpu_launch_ddr_broadcast_spm_dma(staging, 0, transfer, SPM_ALLOC.addr(0, src), 1);
    rpu_launch_pad_channel_spm(src, dst, rows, dims, 0, padded - dims, 1);
    if (scale != 1.0)
      rpu_launch_eltwise_binary_scalar_spm_kernel(SPM_ALLOC.addr(0, dst), c10::Half(scale),
          SPM_ALLOC.addr(0, dst), rows * padded, ValuOpType::MUL, 1);
    rpu_launch_spm_copy_ddr_dma(SPM_ALLOC.addr(0, dst), output, 0, output.numel());
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static at::Tensor qwen_drive_planner_fourier(const at::Tensor& points, const at::Tensor& frequencies) {
  constexpr int rows = 50, width = 16, coords = 3 * rows, count = coords * width;
  TORCH_CHECK(!RpuKernelGraph::has_active() && points.device().type() == at::kPrivateUse1 &&
                  points.device() == frequencies.device() && points.scalar_type() == at::kHalf &&
                  frequencies.scalar_type() == at::kHalf && points.is_contiguous() &&
                  frequencies.is_contiguous() && points.sizes() == at::IntArrayRef({rows, width}) &&
                  frequencies.sizes() == at::IntArrayRef({width}), "Invalid Planner Fourier inputs");
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  auto spm = [](int n) { return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(n * sizeof(c10::Half))); };
  const auto freq = spm(width), xyz = spm(coords), angles = spm(count);
  const auto planes = spm(2 * count), interleaved = spm(2 * count);
  auto output = at::empty({1, rows, 6 * width}, points.options());
  RpuKernelGraph graph;
  graph.begin();
  try {
    for (const auto& owner : {points, frequencies, output}) graph.keep_alive(owner);
    rpu_launch_ddr_broadcast_spm_dma(points, 0, points.numel(), planes, 1);
    rpu_launch_ddr_broadcast_spm_dma(frequencies, 0, width, freq, 1);
    rpu_launch_slice_spm_kernel(planes, xyz, {rows, width}, {rows, 3}, {0, 0}, 1, true);
    rpu_launch_tile_spm_kernel(xyz, angles, coords, 1, 1, 1, 1, width);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(freq, angles, angles, coords, width,
                                                   c10::Half(1), ValuOpType::MUL, false, 1);
    rpu_launch_eltwise_unary_spm_kernel(angles, planes, count, ValuOpType::SIN, GeluMode::NONE, 1);
    rpu_launch_eltwise_unary_spm_kernel(angles, planes + count * sizeof(c10::Half), count, ValuOpType::COS, GeluMode::NONE, 1);
    rpu_launch_permute4d_0213_spm_kernel(planes, interleaved, 1, 2, coords, width, 1);
    rpu_launch_spm_copy_ddr_dma(interleaved, output, 0, 2 * count);
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static at::Tensor qwen_drive_planner_device_mlp(
    const at::Tensor& input, const at::Tensor& first, const at::Tensor& second,
    const at::Tensor& first_bias, const at::Tensor& second_bias) {
  constexpr int64_t h = 1024, cores = 8, tile_rows = 16;
  TORCH_CHECK(!RpuKernelGraph::has_active() && input.dim() == 2 &&
                  input.size(0) > 0 && input.size(0) <= 50 && input.size(1) > 0 &&
                  input.size(1) <= 7168 &&
                  (input.size(1) % 16 == 0 || (input.size(0) == 1 && input.size(1) == 8)),
              "Device Planner MLP input shape is unsupported");
  const auto rows = input.size(0), width = (input.size(1) + 15) / 16 * 16;
  for (const auto& tensor : {input, first, second, first_bias, second_bias}) {
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1 && tensor.device() == input.device() &&
                    tensor.is_contiguous() && tensor.scalar_type() == at::kHalf,
                "Device Planner MLP requires contiguous FP16 device operands");
  }
  TORCH_CHECK(first.sizes() == at::IntArrayRef({h, width}) &&
                  second.sizes() == at::IntArrayRef({h, h}) &&
                  first_bias.sizes() == at::IntArrayRef({h}) && second_bias.sizes() == first_bias.sizes(),
              "Device Planner MLP weight shape mismatch");
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  auto spm = [](int64_t elems) {
    return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elems * sizeof(c10::Half)));
  };
  // Reuse each weight across all waypoint rows when their activations fit together.
  auto bytes = [](int64_t elems) { return Align(elems * sizeof(c10::Half), SpmAllocator::ALIGN); };
  const size_t full_bytes = bytes(rows * width) + bytes(rows * h) + bytes(rows * h / cores) + 2 * bytes(h);
  const auto tile = full_bytes <= SPM_ALLOC.free_space() ? rows : std::min(tile_rows, rows);
  const auto input_spm = spm(tile * width), hidden_spm = spm(tile * h);
  const auto shard = spm(tile * h / cores), bias0 = spm(h), bias1 = spm(h);
  auto output = at::empty({rows, h}, input.options());
  auto project = [&](uint32_t x, const at::Tensor& weight, uint32_t bias, int64_t n, int64_t k) {
    rpu_launch_linear_spm_to_spm_kernel(x, weight, shard, n, h, k, 1, cores, 0);
    rpu_launch_all_gather_spm_kernel(shard, hidden_spm, n, h / cores, 2, cores,
                                    rpu_resolve_all_gather_schedule(h / cores, 2));
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
        bias, hidden_spm, hidden_spm, n, h, c10::Half(1), ValuOpType::ADD, false, cores);
  };
  RpuKernelGraph graph;
  graph.begin();
  try {
    for (const auto& tensor : {input, first, second, first_bias, second_bias, output}) graph.keep_alive(tensor);
    rpu_launch_ddr_broadcast_spm_dma(first_bias, 0, h, bias0, cores);
    rpu_launch_ddr_broadcast_spm_dma(second_bias, 0, h, bias1, cores);
    for (int64_t begin = 0; begin < rows; begin += tile) {
      const auto n = std::min(tile, rows - begin);
      // A single ego row can be padded directly in the projection graph.
      if (input.size(1) != width)
        rpu_launch_fill_spm_kernel(input_spm, width, c10::Half(0), cores);
      rpu_launch_ddr_broadcast_spm_dma(input, begin * width, n * input.size(1), input_spm, cores);
      project(input_spm, first, bias0, n, width);
      rpu_launch_eltwise_unary_spm_kernel(hidden_spm, hidden_spm, n * h, ValuOpType::SILU);
      project(hidden_spm, second, bias1, n, h);
      rpu_launch_spm_copy_ddr_dma(hidden_spm, output, begin * h, n * h);
    }
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static at::Tensor qwen_drive_planner_device_condition(
    const at::Tensor& input, at::TensorList weights, const at::Tensor& biases) {
  constexpr int64_t kHidden = 1024, kWidth = 6144, kCores = 8;
  const auto layers = static_cast<int64_t>(weights.size());
  TORCH_CHECK(!RpuKernelGraph::has_active() && layers == 32 &&
                  input.dim() == 2 && input.size(1) == kHidden &&
                  input.size(0) > 0 && input.size(0) <= 32,
              "Device Planner conditioning requires at most 32 timestep rows");
  auto check = [&](const at::Tensor& tensor, at::IntArrayRef shape) {
    TORCH_CHECK(tensor.device().type() == at::kPrivateUse1 &&
                    tensor.device() == input.device() && tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous() && tensor.sizes() == shape,
                "Invalid Device Planner conditioning operand");
  };
  const auto rows = input.size(0);
  check(input, {rows, kHidden});
  check(biases, {layers, kWidth});
  for (const auto& weight : weights) check(weight, {kWidth, kHidden});
  auto output = at::empty({layers, rows, kWidth}, input.options());
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  auto spm = [](int64_t elems) {
    return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elems * sizeof(c10::Half)));
  };
  const auto x = spm(rows * kHidden), shards = spm(rows * (kWidth / kCores));
  const auto assembled = spm(rows * kWidth), bias = spm(kWidth);
  RpuKernelGraph graph;
  graph.begin();
  try {
    for (const auto& owner : {input, biases, output}) graph.keep_alive(owner);
    rpu_launch_ddr_broadcast_spm_dma(input, 0, rows * kHidden, x, kCores);
    rpu_launch_eltwise_unary_spm_kernel(x, x, rows * kHidden, ValuOpType::SILU);
    for (int64_t layer = 0; layer < layers; ++layer) {
      graph.keep_alive(weights[layer]);
      rpu_launch_linear_spm_to_spm_kernel(
          x, weights[layer], shards, rows, kWidth, kHidden, 1, kCores, 0);
      rpu_launch_all_gather_spm_kernel(shards, assembled, rows, kWidth / kCores, 2, kCores,
                                      rpu_resolve_all_gather_schedule(kWidth / kCores, 2));
      rpu_launch_ddr_broadcast_spm_dma(biases, layer * kWidth, kWidth, bias, kCores);
      rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
          bias, assembled, assembled, rows, kWidth, c10::Half(1), ValuOpType::ADD, false, kCores);
      rpu_launch_spm_copy_ddr_dma(assembled, output, layer * rows * kWidth, rows * kWidth);
    }
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}

static at::Tensor run_planner_prefix(
    const at::Tensor& input, at::TensorList weights, const at::Tensor& parameters,
    const at::Tensor& modulation, const at::Tensor& cos, const at::Tensor& sin,
    at::TensorList keys, at::TensorList values, int64_t prefix, double epsilon,
    const c10::optional<at::Tensor>& out_weight, const c10::optional<at::Tensor>& out_params,
    const c10::optional<at::Tensor>& waypoints, double gain, int64_t step,
    RpuKernelGraph* retained = nullptr, const at::Tensor& pinned_output = {}) {
  constexpr int64_t m = 50, h = 1024, d = 256, cores = 8, a = 2 * d, f = 448;
  constexpr int64_t p = 2 * h + 2 * d, c = 6 * h, fused_qkv = 2 * a + 2 * d;
  const int64_t layers = keys.size();
  const bool full = out_weight.has_value();
  TORCH_CHECK(!RpuKernelGraph::has_active() &&
              (full ? layers == 32 : layers > 0 && layers <= 23) &&
              out_params.has_value() == full && waypoints.has_value() == full &&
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
  int64_t step_count = 1;
  if (full) {
    TORCH_CHECK(modulation.dim() == 3 && step >= 0 && step < modulation.size(1),
                "Invalid Device Planner conditioning step");
    step_count = modulation.size(1);
    check(modulation, {layers, step_count, c});
  } else {
    TORCH_CHECK(step == 0, "Resident prefix uses a single conditioning step");
    check(modulation, {layers, c});
  }
  check(cos, {m, 32});
  check(sin, {m, 32});
  if (full) {
    check(*out_weight, {128, h});
    check(*out_params, {h + 128});
    check(*waypoints, {m, 16});
    TORCH_CHECK(std::isfinite(gain) && gain > 0, "Resident Planner needs a positive Euler gain");
  }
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
  const auto output = retained ? pinned_output : at::empty({m, full ? 16 : h}, input.options());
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
  // RMSNorm removes the common residual scale. Keep both addends in the
  // same units across the two high-gain blocks of the released expert.
  auto attenuate = [&](uint32_t x, int shift) {
    rpu_launch_eltwise_binary_scalar_spm_kernel(x, c10::Half(std::ldexp(1.f, -shift)), x,
                                               m * h, ValuOpType::MUL, cores);
  };
  auto residual = [&](uint32_t scale, int64_t layer, bool ffn) {
    SpmAllocator::ScopedTemporary phase;
    const auto dense = absolute(allocate(m * h));
    rpu_launch_all_gather_spm_kernel(projected, dense, m, h / cores, 2, cores, rpu_resolve_all_gather_schedule(h / cores, 2));
    if (layer == 25 && ffn) {
      // The up and down projections already account for 14 + 7 bits.
      attenuate(state, 10);
      attenuate(state, 9);
      attenuate(dense, 5);
    } else if (layer > 25) {
      attenuate(dense, 13);
      attenuate(dense, 13);
    } else if (layer >= 23) {
      attenuate(dense, 7);
    }
    rpu_launch_eltwise_binary_scalar_spm_kernel(scale, c10::Half(1), scale, h, ValuOpType::ADD, cores);
    broadcast(scale, dense, dense, h, ValuOpType::MUL);
    rpu_launch_eltwise_add_spm_kernel(state, dense, state, m * h);
  };
  auto slice = [&](uint32_t qkv, uint32_t dst, int64_t offset, int64_t width) {
    rpu_launch_slice_spm_kernel(qkv, dst, {m, fused_qkv}, {m, width}, {0, offset}, cores, true);
  };
  const auto plan = rpu_resolve_kvinsert_segment_plan_auto(prefix, m, m, cores, cores, d,
      KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16 | KV_INSERT_CAP_HYBRID2 | KV_INSERT_CAP_HYBRID3);
  RpuKernelGraph fresh;
  auto& graph = retained ? *retained : fresh;
  if (retained) {
    GraphSignature signature;
    signature.op_id_str = "qwen_drive_planner_step";
    signature.op_id = 1;
    signature.shapes = {layers, prefix, state, affine, gamma, projected};
    graph.begin(signature);
  } else {
    graph.begin();
  }
  try {
    if (retained && graph.state() == RpuKernelGraph::State::REPLAYING) {
      graph.skip_op_stream_for_fast_replay();
      graph.end();
      return output;
    }
    for (const auto& owner : {input, parameters, modulation, cos, sin, output}) graph.keep_alive(owner);
    for (const auto& owner : weights) graph.keep_alive(owner);
    for (const auto& owner : keys) graph.keep_alive(owner);
    for (const auto& owner : values) graph.keep_alive(owner);
    if (full) {
      graph.keep_alive(*out_weight);
      graph.keep_alive(*out_params);
      graph.keep_alive(*waypoints);
    }
    rpu_launch_ddr_broadcast_spm_dma(input, 0, m * h, state, cores);
    for (int64_t layer = 0; layer < layers; ++layer) {
      rpu_launch_ddr_broadcast_spm_dma(parameters, layer * p, p, gamma, cores);
      rpu_launch_ddr_broadcast_spm_dma(modulation, (layer * step_count + step) * c, c, affine, cores);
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
      if (layer == 23) attenuate(state, 7);
      residual(affine + 4 * h, layer, false);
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
      residual(affine + 10 * h, layer, true);
    }
    if (full) {
      const auto normalized = absolute(allocate(m * h));
      const auto endpoint = absolute(allocate(m * 128));
      const auto update = absolute(allocate(m * 16));

      rpu_launch_ddr_broadcast_spm_dma(*out_params, 0, h + 128, gamma, cores);
      rms(state, normalized, gamma, m, h);
      rpu_launch_linear_spm_to_spm_kernel(normalized, *out_weight, projected, m, 128, h, 1, cores, 0);
      rpu_launch_all_gather_spm_kernel(projected, endpoint, m, 16, 2, cores,
                                      rpu_resolve_all_gather_schedule(16, 2));
      broadcast(gamma + 2 * h, endpoint, endpoint, 128, ValuOpType::ADD);
      rpu_launch_slice_spm_kernel(endpoint, update, {m, 128}, {m, 16}, {0, 0}, cores, true);
      // The final Euler step is the endpoint. Subtracting the current point
      // and adding it back in FP16 loses small displacements near the origin.
      if (c10::Half(gain) != c10::Half(1)) {
        const auto current = absolute(allocate(m * 16));
        rpu_launch_ddr_broadcast_spm_dma(*waypoints, 0, m * 16, current, cores);
        rpu_launch_eltwise_sub_spm_kernel(update, current, update, m * 16);
        rpu_launch_eltwise_binary_scalar_spm_kernel(update, c10::Half(gain), update, m * 16,
                                                   ValuOpType::MUL, cores);
        rpu_launch_eltwise_add_spm_kernel(current, update, update, m * 16);
      }
      rpu_launch_spm_copy_ddr_dma(update, output, 0, m * 16);
    } else {
      rpu_launch_spm_copy_ddr_dma(state, output, 0, m * h);
    }
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}
static at::Tensor qwen_drive_planner_resident_prefix(
    const at::Tensor& input, at::TensorList weights, const at::Tensor& parameters,
    const at::Tensor& modulation, const at::Tensor& cos, const at::Tensor& sin,
    at::TensorList keys, at::TensorList values, int64_t prefix, double epsilon,
    const c10::optional<at::Tensor>& out_weight, const c10::optional<at::Tensor>& out_params,
    const c10::optional<at::Tensor>& waypoints, double gain, int64_t step) {
  return run_planner_prefix(input, weights, parameters, modulation, cos, sin, keys, values,
                            prefix, epsilon, out_weight, out_params, waypoints, gain, step);
}

class DrivePlannerStep final : public torch::CustomClassHolder {
 public:
  DrivePlannerStep(std::vector<at::Tensor> weights, at::Tensor parameters,
                   at::Tensor cos, at::Tensor sin, std::vector<at::Tensor> keys,
                   std::vector<at::Tensor> values, int64_t prefix, double epsilon,
                   at::Tensor out_weight, at::Tensor out_params)
      : weights_(std::move(weights)), parameters_(std::move(parameters)),
        cos_(std::move(cos)), sin_(std::move(sin)), keys_(std::move(keys)),
        values_(std::move(values)), prefix_(prefix), epsilon_(epsilon),
        out_weight_(std::move(out_weight)), out_params_(std::move(out_params)) {
    TORCH_CHECK(cos_.device().type() == at::kPrivateUse1 && cos_.scalar_type() == at::kHalf,
                "Planner replay requires FP16 RPU operands");
    hidden_ = at::empty({50, 1024}, cos_.options());
    affine_ = at::empty({32, 1, 6144}, cos_.options());
    endpoint_ = at::empty({50, 16}, cos_.options());
  }

  at::Tensor run(const at::Tensor& hidden, const at::Tensor& modulation,
                 const at::Tensor& waypoints, int64_t step, double gain) {
    std::lock_guard<std::mutex> guard(mutex_);
    TORCH_CHECK(!RpuKernelGraph::has_active() && hidden.sizes() == hidden_.sizes() &&
                waypoints.sizes() == endpoint_.sizes() && modulation.dim() == 3 &&
                modulation.size(0) == 32 && modulation.size(2) == 6144 &&
                step >= 0 && step < modulation.size(1) && std::isfinite(gain) && gain > 0,
                "Invalid Planner replay step");
    for (const auto& operand : {hidden, modulation, waypoints}) {
      TORCH_CHECK(operand.device() == cos_.device() && operand.scalar_type() == at::kHalf &&
                  operand.is_contiguous(), "Planner replay expects contiguous FP16 device inputs");
    }

    // Only these two inputs change between steps. All recorded DDR operands belong to this request.
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    {
      SpmAllocator::ScopedTemporary scratch;
      const auto tmp = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(hidden_.nbytes()));
      RpuKernelGraph stage;
      stage.begin();
      try {
        rpu_launch_ddr_broadcast_spm_dma(hidden, 0, hidden.numel(), tmp, 1);
        rpu_launch_spm_copy_ddr_dma(tmp, hidden_, 0, hidden.numel());
        for (int layer = 0; layer < 32; ++layer) {
          const auto offset = (layer * modulation.size(1) + step) * 6144;
          rpu_launch_ddr_broadcast_spm_dma(modulation, offset, 6144, tmp, 1);
          rpu_launch_spm_copy_ddr_dma(tmp, affine_, layer * 6144, 6144);
        }
        stage.end();
      } catch (...) {
        stage.abort();
        throw;
      }
    }
    run_planner_prefix(hidden_, weights_, parameters_, affine_, cos_, sin_, keys_, values_,
                       prefix_, epsilon_, out_weight_, out_params_, endpoint_, 1., 0,
                       &graph_, endpoint_);
    // The last step publishes the endpoint directly, preserving the original FP16 rounding.
    const auto count = endpoint_.numel();
    auto result = at::empty_like(endpoint_);
    SpmAllocator::ScopedTemporary scratch;
    const auto update = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(endpoint_.nbytes()));
    RpuKernelGraph euler;
    euler.begin();
    try {
      rpu_launch_ddr_broadcast_spm_dma(endpoint_, 0, count, update, 1);
      if (c10::Half(gain) != c10::Half(1)) {
        const auto current = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(endpoint_.nbytes()));
        rpu_launch_ddr_broadcast_spm_dma(waypoints, 0, count, current, 1);
        rpu_launch_eltwise_sub_spm_kernel(update, current, update, count, 1);
        rpu_launch_eltwise_binary_scalar_spm_kernel(update, c10::Half(gain), update, count,
                                                   ValuOpType::MUL, 1);
        rpu_launch_eltwise_add_spm_kernel(current, update, update, count, 1);
      }
      rpu_launch_spm_copy_ddr_dma(update, result, 0, count);
      euler.end();
    } catch (...) {
      euler.abort();
      throw;
    }
    return result;
  }

 private:
  std::vector<at::Tensor> weights_;
  at::Tensor parameters_, cos_, sin_;
  std::vector<at::Tensor> keys_, values_;
  int64_t prefix_;
  double epsilon_;
  at::Tensor out_weight_, out_params_, hidden_, affine_, endpoint_;
  std::mutex mutex_;
  RpuKernelGraph graph_;
};

}  // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
  m.class_<DrivePlannerStep>("QwenDrivePlannerStep")
      .def(torch::init<std::vector<at::Tensor>, at::Tensor, at::Tensor, at::Tensor,
                       std::vector<at::Tensor>, std::vector<at::Tensor>, int64_t, double,
                       at::Tensor, at::Tensor>())
      .def("run", &DrivePlannerStep::run);
  m.def("qwen_drive_planner_fourier(Tensor points, Tensor frequencies) -> Tensor", TORCH_FN(qwen_drive_planner_fourier));
  m.def("qwen_drive_planner_pad_noise(Tensor noise, float scale=1.) -> Tensor", TORCH_FN(qwen_drive_planner_pad_noise));
  m.def("qwen_drive_planner_trajectory_units(Tensor poses, Tensor parameters, bool normalize_history) -> Tensor",
        TORCH_FN(qwen_drive_planner_trajectory_units));
  m.def("qwen_drive_planner_device_mlp(Tensor input, Tensor first, Tensor second, Tensor first_bias, Tensor second_bias) -> Tensor",
        TORCH_FN(qwen_drive_planner_device_mlp));
  m.def("qwen_drive_planner_device_condition(Tensor input, Tensor[] weights, Tensor biases) -> Tensor",
        TORCH_FN(qwen_drive_planner_device_condition));
  m.def("qwen_drive_planner_resident_prefix(Tensor input, Tensor[] weights, Tensor parameters, Tensor modulation, Tensor cos, Tensor sin, Tensor(a!)[] keys, Tensor(b!)[] values, int prefix, float epsilon, Tensor? out_weight=None, Tensor? out_params=None, Tensor? waypoints=None, float gain=0., int step=0) -> Tensor",
        TORCH_FN(qwen_drive_planner_resident_prefix));
}

static at::Tensor drive_waypoint_queries(at::TensorList parts) {
  // Five cores each arrange ten complete waypoint rows.
  constexpr int cores = 5, rows = 10, h = 1024, count = 7 * rows * h;
  TORCH_CHECK(!RpuKernelGraph::has_active() && parts.size() == 7, "Expected seven query parts");
  for (int i = 0; i < 7; ++i) {
    const auto& x = parts[i];
    const int n = (i == 0 || i == 1 || i == 4) ? 50 : 1;
    TORCH_CHECK(x.device().type() == at::kPrivateUse1 && x.device() == parts[0].device() &&
                x.scalar_type() == at::kHalf && x.is_contiguous() && x.numel() == n * h,
                "Invalid Planner waypoint query component ", i);
  }
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
  SpmAllocator::ScopedTemporary scratch;
  const auto a = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(count * 2));
  const auto b = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(count * 2));
  auto output = at::empty({1, 50, 7 * h}, parts[0].options());
  RpuKernelGraph graph;
  graph.begin();
  try {
    graph.keep_alive(output);
    for (int i = 0; i < 7; ++i) {
      const auto& x = parts[i];
      graph.keep_alive(x);
      const auto dst = a + i * rows * h * 2;
      if (x.numel() == h) {
        rpu_launch_ddr_broadcast_spm_dma(x, 0, h, b, cores);
        rpu_launch_tile_spm_kernel(b, dst, 1, 1, h, 1, rows, 1, cores);
      } else {
        rpu_launch_ddr_scatter_spm_dma(x, 0, rows * h, rows * h * 2, dst, cores);
      }
    }
    rpu_launch_permute4d_0213_spm_kernel(a, b, 1, 7, rows, h, cores);
    rpu_launch_spm_scatter_ddr_dma(b, output, 0, count, count * 2, cores);
    graph.end();
  } catch (...) {
    graph.abort();
    throw;
  }
  return output;
}
TORCH_LIBRARY_FRAGMENT(rpu, m) {
  m.def("qwen_drive_waypoint_queries(Tensor[] parts) -> Tensor", TORCH_FN(drive_waypoint_queries));
}
