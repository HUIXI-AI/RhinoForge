// Dispatcher schemas and implementations included by rpu_backend.cpp.
// This fragment must remain in that translation unit: it is source organization,
// not an independently compiled registration component.

TORCH_LIBRARY(rpu, m) {
  m.def("scaled_dot_product_attention_unified(Tensor query, Tensor key, Tensor value, Tensor? attn_mask=None, float dropout_p=0.0, bool is_causal=False, float? scale=None, bool enable_gqa=False) -> Tensor");
  m.def("linear_w4a16(Tensor input, Tensor weight, Tensor scale, Tensor? bias=None, int logical_out_features=-1) -> Tensor",
        TORCH_FN(rpu_linear_w4a16));
  m.def("linear_w8a16(Tensor input, Tensor weight, Tensor scale, Tensor? bias=None) -> Tensor",
        TORCH_FN(rpu_linear_w8a16));
  m.def("linear_with_accumulation(Tensor input, Tensor weight, Tensor? bias, int partition, int num_cores, bool linear_acc32, Tensor? scale=None, int logical_out_features=-1, bool gelu_erf=False) -> Tensor",
        TORCH_FN(rpu_linear_with_accumulation));
  m.def("w4_pgrp_prepare_metadata(Tensor weight, Tensor metadata, int num_cores=8) -> Tensor",
        TORCH_FN(rpu_retain_linear_quant_scale));
  m.def("zero_contiguous_tensor_blocks_sized(Tensor(a!)[] tensors, "
        "int block_index) -> ()");
}

// (v2 per-layer adarms wrapper deleted in v5-10; v3 path: adarms_create /
//  adarms_set_weights / adarms_forward — see src/fused/rpu_adarms_model.cpp.)

// Implementation for device
TORCH_LIBRARY_IMPL(rpu, PrivateUse1, m) {
  m.impl("scaled_dot_product_attention_unified", TORCH_FN(rpu_scaled_dot_product_attention_unified));
  m.impl("zero_contiguous_tensor_blocks_sized", TORCH_FN(rpu_zero_contiguous_tensor_blocks_sized));
}
TORCH_LIBRARY_IMPL(rpu, AutogradPrivateUse1, m) {
  m.impl("scaled_dot_product_attention_unified", torch::CppFunction::makeFallthrough());
  m.impl("zero_contiguous_tensor_blocks_sized", torch::CppFunction::makeFallthrough());
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // Register empty / creation ops
  m.impl("empty_strided", TORCH_FN(rpu_empty_strided));
  m.impl("empty.memory_format", TORCH_FN(rpu_empty));
  m.impl("view", at::native::view);
  m.impl("view.Tensor", at::native::view);

  // view operations
  m.impl("expand", TORCH_FN(rpu_expand));
  m.impl("unsqueeze", TORCH_FN(rpu_unsqueeze));

  // creation ops
  m.impl("arange", TORCH_FN(rpu_arange));
  m.impl("arange.start", TORCH_FN(rpu_arange_start));
  m.impl("arange.start_step", TORCH_FN(rpu_arange_start_step));

  // copy / helper
  m.impl("copy_", TORCH_FN(rpu_copy_));
  m.impl("contiguous", TORCH_FN(rpu_contiguous));
  m.impl("_to_copy", TORCH_FN(rpu_to_copy));
  m.impl("_copy_from_and_resize",
         TORCH_FN(
             rpu__copy_from_and_resize)); // internal op used in printing paths
  // add
  m.impl("add.Tensor", TORCH_FN(rpu_add));
  m.impl("add_.Tensor", TORCH_FN(rpu_add_));
  // add_.Scalar - 零拷贝优化
  m.impl("add_.Scalar",
         [](at::Tensor &self, const c10::Scalar &other,
           const c10::Scalar &alpha) -> at::Tensor & {
           auto cpu_self = rpu_to_cpu_zerocopy(self);
           cpu_self.add_(other, alpha);
           rpu_ddr_flush_force(self.data_ptr());
           // 无需 copy_ 回来，共享内存
           return self;
         });

  // sub
  m.impl("sub.Tensor", TORCH_FN(rpu_sub));
  m.impl("sub_.Tensor", TORCH_FN(rpu_sub_));
  m.impl("sub_.Scalar", TORCH_FN(rpu_sub_scalar_));

  // rsub — aten::rsub.Scalar has a CompositeExplicitAutograd decomposition
  // that rewrites `rsub(self, scalar)` into `sub(scalar_0d_cpu_tensor, self)`,
  // which then routes through our rpu_sub with a CPU scalar as operand `a` and
  // fails `binary_op: a not on device`. CompositeExplicitAutograd runs before the
  // `m.fallback(custom_cpu_fallback)` wrapper, so we must register rsub
  // explicitly for PrivateUse1.
  m.impl("rsub.Scalar", [](const at::Tensor &self, const c10::Scalar &other,
                           const c10::Scalar &alpha) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_result = at::rsub(cpu_self, other, alpha);
    return cpu_result.to(self.device());
  });
  m.impl("rsub.Tensor", [](const at::Tensor &self, const at::Tensor &other,
                           const c10::Scalar &alpha) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = (other.device().type() == c10::DeviceType::PrivateUse1)
                     ? rpu_to_cpu_zerocopy(other) : other;
    auto cpu_result = at::rsub(cpu_self, cpu_other, alpha);
    return cpu_result.to(self.device());
  });

  // Eager/non-fused GELU deliberately uses the graph-aware PrivateUse1 CPU
  // fallback.  Register it explicitly because aten::gelu has a Composite
  // default backend kernel that would otherwise decompose before reaching the
  // backend fallback. Fused models select formula-specific SPM TANH/ERF kernels.
  m.impl("gelu",
         torch::CppFunction::makeFromBoxedFunction<&custom_cpu_fallback>());
  m.impl("tanh", TORCH_FN(rpu_tanh));
  m.impl("isfinite", TORCH_FN(isfinite_fallback_to_cpu));
  m.impl("normal_", TORCH_FN(rpu_normal_));
  m.impl("matmul", TORCH_FN(rpu_matmul));
  m.impl("bmm", rpu_bmm);
  m.impl("softmax.int", rpu_softmax);
  m.impl("slice.Tensor", torch::CppFunction::makeFallthrough());
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  // m.impl("_softmax", rpu_softmax);
  // ne - 零拷贝优化
  m.impl("ne.Tensor", [](const Tensor &self, const Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::ne_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("ne.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::ne_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  // div
  m.impl("div.Tensor", TORCH_FN(rpu_div));
  m.impl("div_.Tensor", TORCH_FN(rpu_div_));
  m.impl("div.Scalar", TORCH_FN(rpu_div_scalar));
  // bitwise_and - 零拷贝优化
  m.impl("bitwise_and.Tensor", [](const at::Tensor &a, const at::Tensor &b) {
    auto cpu_a = rpu_to_cpu_zerocopy(a);
    auto cpu_b = rpu_to_cpu_zerocopy(b);
    auto result = at::empty_like(a);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::bitwise_and_out(cpu_result, cpu_a, cpu_b);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  // masked_select - 零拷贝输入优化（输出形状不定，需复制）
  m.impl("masked_select", [](const at::Tensor &self, const at::Tensor &mask) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_mask = rpu_to_cpu_zerocopy(mask);
    auto result = at::masked_select(cpu_self, cpu_mask);

    if (result.numel() == 0) {
      return at::empty({0}, self.options().device(self.device()));
    }
    return result.to(self.device());
  });
  // abs - 零拷贝优化
  m.impl("abs", [](const Tensor &self) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::abs_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });

  // min - 零拷贝输入优化（输出是标量）
  m.impl("min", [](const Tensor &self) {
    auto cpu = rpu_to_cpu_zerocopy(self);
    auto result = at::min(cpu);
    return result.to(self.device());
  });

  // max - 零拷贝输入优化（输出是标量）
  m.impl("max", [](const Tensor &self) {
    auto cpu = rpu_to_cpu_zerocopy(self);
    auto result = at::max(cpu);
    return result.to(self.device());
  });
  m.impl("transpose.int", rpu_transpose);
  // PyTorch layout, per the ATen schema — NOT the unified op. Sharing one
  // function between the two forced a head_dim==128 layout sniff that read
  // ordinary PyTorch-layout callers as unified and returned silent garbage.
  m.impl("scaled_dot_product_attention",
         TORCH_FN(rpu_scaled_dot_product_attention));
  m.impl("layer_norm", rpu_layernorm);
  m.impl("dropout", rpu_dropout);
  m.impl("broadcast_tensors", rpu_broadcast);
  m.impl("linear", TORCH_FN(rpu_linear));
  m.impl("reshape", TORCH_FN(reshape_fallback));
  m.impl("permute", torch::CppFunction::makeFallthrough());

  // ============ device Native & CPU Fallback implementations ============

  // mul - device native implementation
  m.impl("mul.Tensor", TORCH_FN(rpu_mul));
  m.impl("mul.Scalar", TORCH_FN(rpu_mul_scalar));
  m.impl("mul_.Tensor", TORCH_FN(rpu_mul_));
  m.impl("mul_.Scalar", TORCH_FN(rpu_mul_scalar_));

  // cat - 原生 memcpy 实现
  m.impl("cat", TORCH_FN(rpu_cat));

  // // neg - 零拷贝优化
  // m.impl("neg", [](const at::Tensor &self) {
  //   MANUAL_FALLBACK_LOG("neg");
  //   // 零拷贝将 device 输入转换为 CPU 视图
  //   auto cpu_self = rpu_to_cpu_zerocopy(self);
  //   // 在 device 上预分配输出（使用共享 DDR）
  //   auto result = at::empty_like(self);
  //   // 零拷贝将 device 输出转换为 CPU 视图
  //   auto cpu_result = rpu_to_cpu_zerocopy(result);
  //   // 使用 _out 版本直接写入共享内存
  //   at::neg_out(cpu_result, cpu_self);
  //   return result;
  // });

  // neg - device native implementation (neg(x) = -1 * x)
  m.impl("neg", TORCH_FN(rpu_neg));

  // embedding - 零拷贝输入优化
  m.impl("embedding", [](const at::Tensor &weight, const at::Tensor &indices,
                         int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
    MANUAL_FALLBACK_LOG("embedding");
    auto cpu_weight = rpu_to_cpu_zerocopy(weight, /*flush=*/false);
    // The gather runs on the host. CPU indices can be consumed directly;
    // public device indices still need their normal read boundary.
    auto cpu_indices = indices.device().is_cpu()
        ? indices : rpu_to_cpu_zerocopy(indices);
    auto cpu_out = at::embedding(cpu_weight, cpu_indices, padding_idx, scale_grad_by_freq, sparse);
    // 输出形状由 indices 决定，需要分配新内存并复制
    return cpu_out.to(weight.device());
  });

  // index_select - 零拷贝输入优化
  m.impl("index_select", [](const at::Tensor &self, int64_t dim, const at::Tensor &index) {
    MANUAL_FALLBACK_LOG("index_select");
    auto cpu_self = rpu_to_cpu_zerocopy(self, /*flush=*/false);
    auto cpu_index = rpu_to_cpu_zerocopy(index);
    auto cpu_out = at::index_select(cpu_self, dim, cpu_index);
    return cpu_out.to(self.device());
  });

  // mean - 零拷贝输入优化
  m.impl("mean", [](const at::Tensor &self, c10::optional<at::ScalarType> dtype) {
    MANUAL_FALLBACK_LOG("mean");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_out = at::mean(cpu_self, dtype);
    // 输出是标量，直接转换设备即可（很小，拷贝开销可忽略）
    return cpu_out.to(self.device());
  });

  m.impl("mean.dim", TORCH_FN(rpu_mean_dim));

  // argmax/argmin - device native
  // m.impl("argmax", TORCH_FN(rpu_argmax));
  m.impl("argmin", TORCH_FN(rpu_argmin));

  // pow - device native
  m.impl("pow.Tensor_Scalar", TORCH_FN(rpu_pow_tensor_scalar));
  m.impl("pow.Tensor_Tensor", TORCH_FN(rpu_pow_tensor_tensor));
  m.impl("pow.Scalar", TORCH_FN(rpu_pow_scalar_tensor));

  // rsqrt - device native
  m.impl("rsqrt", TORCH_FN(rpu_rsqrt));

  // rsqrt - device native
  m.impl("silu", TORCH_FN(rpu_silu));

  // // silu - CPU fallback (testing)
  // m.impl("silu", [](const at::Tensor &self) {
  //   auto cpu_self = self.to(at::kCPU);
  //   auto cpu_out = at::silu(cpu_self);
  //   return cpu_out.to(self.device());
  // });

  // // silu - CPU fallback (testing)
  // m.impl("rsqrt", [](const at::Tensor &self) {
  //   auto cpu_self = self.to(at::kCPU);
  //   auto cpu_out = at::rsqrt(cpu_self);
  //   return cpu_out.to(self.device());
  // });

  // sum - 零拷贝输入优化
  m.impl("sum", [](const at::Tensor &self, c10::optional<at::ScalarType> dtype) {
    MANUAL_FALLBACK_LOG("sum");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_out = at::sum(cpu_self, dtype);
    return cpu_out.to(self.device());
  });

  m.impl("sum.dim_IntList", [](const at::Tensor &self, at::OptionalIntArrayRef dim,
                               bool keepdim, c10::optional<at::ScalarType> dtype) {
    MANUAL_FALLBACK_LOG("sum.dim_IntList");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_out = at::sum(cpu_self, dim, keepdim, dtype);
    return cpu_out.to(self.device());
  });

  // div_ in-place - 已在前面使用 rpu_div_ 注册

  // fill_ - 零拷贝优化
  m.impl("fill_.Scalar", [](at::Tensor &self, const c10::Scalar &value) -> at::Tensor& {
    MANUAL_FALLBACK_LOG("fill_.Scalar");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    cpu_self.fill_(value);
    auto storage = self.storage();
    rpu_ddr_flush_force_sized(
        storage.data_ptr().get(), storage.nbytes());
    return self;
  });

  m.impl("fill_.Tensor", [](at::Tensor &self, const at::Tensor &value) -> at::Tensor& {
    MANUAL_FALLBACK_LOG("fill_.Tensor");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_value = rpu_to_cpu_zerocopy(value);
    cpu_self.fill_(cpu_value);
    auto storage = self.storage();
    rpu_ddr_flush_force_sized(
        storage.data_ptr().get(), storage.nbytes());
    return self;
  });

  // cos/sin - device native
  m.impl("cos", TORCH_FN(rpu_cos));
  m.impl("sin", TORCH_FN(rpu_sin));

  // all - 零拷贝输入优化
  m.impl("all", [](const at::Tensor &self) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_out = at::all(cpu_self);
    return cpu_out.to(self.device());
  });

  m.impl("all.dim", [](const at::Tensor &self, int64_t dim, bool keepdim) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_out = at::all(cpu_self, dim, keepdim);
    return cpu_out.to(self.device());
  });

  // sub - 已在前面使用 rpu_sub 注册

  // sqrt/exp/log - device native
  m.impl("sqrt", TORCH_FN(rpu_sqrt));
  m.impl("exp", TORCH_FN(rpu_exp));
  m.impl("log", TORCH_FN(rpu_log));

  // clamp - 零拷贝优化
  m.impl("clamp", [](const at::Tensor &self,
                     const c10::optional<c10::Scalar> &min,
                     const c10::optional<c10::Scalar> &max) {
    MANUAL_FALLBACK_LOG("clamp");
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::clamp_out(cpu_result, cpu_self, min, max);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });

  // where.self - use non-out variant to handle broadcast correctly
  // e.g. where(cond=[B,1,N,N], self=scalar, other=scalar) -> [B,1,N,N]
  m.impl("where.self", [](const at::Tensor &condition, const at::Tensor &self, const at::Tensor &other) {
    MANUAL_FALLBACK_LOG("where.self");
    auto cpu_cond = rpu_to_cpu_zerocopy(condition);
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto cpu_result = at::where(cpu_cond, cpu_self, cpu_other);
    return cpu_result.to(condition.device());
  });

  // Native views preserve inference state/version ownership from the base.
  // They also implement scalar squeezing and dimension validation consistently
  // with PyTorch's other devices.
  m.impl("squeeze", [](const at::Tensor &self) {
    return at::native::squeeze(self);
  });

  m.impl("squeeze.dim", [](const at::Tensor &self, int64_t dim) {
    return at::native::squeeze(self, dim);
  });

  // zeros_like / ones_like
  m.impl("zeros_like", [](const at::Tensor &self,
                          c10::optional<at::ScalarType> dtype,
                          c10::optional<at::Layout> layout,
                          c10::optional<at::Device> device,
                          c10::optional<bool> pin_memory,
                          c10::optional<at::MemoryFormat> memory_format) {
    auto target_device = device.value_or(self.device());
    auto target_dtype = dtype.value_or(self.scalar_type());
    auto result = at::empty(self.sizes(),
                            at::TensorOptions().dtype(target_dtype).device(target_device));
    result.zero_();
    return result;
  });

  m.impl("ones_like", [](const at::Tensor &self,
                         c10::optional<at::ScalarType> dtype,
                         c10::optional<at::Layout> layout,
                         c10::optional<at::Device> device,
                         c10::optional<bool> pin_memory,
                         c10::optional<at::MemoryFormat> memory_format) {
    auto target_device = device.value_or(self.device());
    auto target_dtype = dtype.value_or(self.scalar_type());
    auto result = at::empty(self.sizes(),
                            at::TensorOptions().dtype(target_dtype).device(target_device));
    result.fill_(1);
    return result;
  });

  // zero_ - 零拷贝优化
  m.impl("zero_", [](at::Tensor &self) -> at::Tensor& {
    // A complete overwrite does not read the old DDR contents. Views that
    // leave holes or neighbouring elements must still acquire the storage
    // before writing, since cache maintenance covers whole cache lines.
    const auto storage = self.storage();
    const bool empty = self.numel() == 0;
    const bool overwrites_storage = self.storage_offset() == 0 &&
        self.is_non_overlapping_and_dense() && self.nbytes() == storage.nbytes() &&
        // Logical storage can share edge cache lines with another allocation.
        // Only skip acquire for complete aligned blocks (SDK07C lines are 64 B).
        (reinterpret_cast<uintptr_t>(storage.data_ptr().get()) & 255u) == 0 &&
        (storage.nbytes() & 255u) == 0;
    // Keep the graph synchronization even when no pre-read flush is needed.
    auto cpu_self = rpu_to_cpu_zerocopy(
        self, /*flush=*/!empty && !overwrites_storage);
    cpu_self.zero_();
    if (!empty) {
      rpu_ddr_flush_force_sized(
          storage.data_ptr().get(), storage.nbytes());
    }
    return self;
  });

  // gt / lt / ge / le / eq comparisons - 零拷贝优化
  m.impl("gt.Tensor", [](const at::Tensor &self, const at::Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::gt_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("gt.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::gt_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("lt.Tensor", [](const at::Tensor &self, const at::Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto out_shape = at::infer_size(self.sizes(), other.sizes());
    auto result = at::empty(out_shape, self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::lt_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("lt.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::lt_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  // Note: .Tensor comparison ops use infer_size to compute broadcast output shape.
  // e.g. [B,1,N] <= [B,N,1] -> output [B,N,N]. Without this, at::*_out tries to
  // resize a non-resizable device storage and crashes.
  m.impl("ge.Tensor", [](const at::Tensor &self, const at::Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto out_shape = at::infer_size(self.sizes(), other.sizes());
    auto result = at::empty(out_shape, self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::ge_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("ge.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::ge_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("le.Tensor", [](const at::Tensor &self, const at::Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto out_shape = at::infer_size(self.sizes(), other.sizes());
    auto result = at::empty(out_shape, self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::le_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("le.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::le_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("eq.Tensor", [](const at::Tensor &self, const at::Tensor &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_other = rpu_to_cpu_zerocopy(other);
    auto out_shape = at::infer_size(self.sizes(), other.sizes());
    auto result = at::empty(out_shape, self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::eq_out(cpu_result, cpu_self, cpu_other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });
  m.impl("eq.Scalar", [](const at::Tensor &self, const c10::Scalar &other) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty(self.sizes(), self.options().dtype(at::kBool));
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::eq_out(cpu_result, cpu_self, other);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  });

  // convolution_overrideable - device native Conv2d with CPU fallback
  // Uses device SPM-based conv kernel when possible (fp16, cin/g%16==0, fits in SPM).
  // Falls back to CPU (fp32 compute) for unsupported cases.
  m.impl("convolution_overrideable", TORCH_FN(rpu_conv2d));
}

// 同 rpu:: namespace block:per-op fallthrough,让 FakeTensor / Dynamo trace
// 路径上 Autograd 不压住 Python key (FakeTensor 子类标准 __torch_dispatch__
// 内置处理 aten op)。真实部署:tensor.requires_grad=False,Autograd 不在
// keyset,直接 PrivateUse1 (block 2648) 走 rpu_linear / rpu_softmax 等
// 真 kernel,行为不变。训练路径:fallthrough → PrivateUse1 真 kernel,
// 不追踪 grad — 跟改前 TORCH_FN(rpu_linear) 一样不追 grad (rpu_linear 内部
// 没构造 backward node)。
//
// 注意:不能给 PrivateUse1 (block 2648) 加 fallthrough,那条是真实部署路径。
// 只对 AutogradPrivateUse1 做 fallthrough,让 FakeTensor 路径越过 Autograd
// 落到 Python (Python key 优先级 > PrivateUse1) 由 FakeTensorMode 接住。
TORCH_LIBRARY_IMPL(aten, AutogradPrivateUse1, m) {
  m.impl("isfinite", torch::CppFunction::makeFallthrough());
  m.impl("softmax.int", torch::CppFunction::makeFallthrough());
  m.impl("scaled_dot_product_attention",
         torch::CppFunction::makeFallthrough());
  m.impl("layer_norm", torch::CppFunction::makeFallthrough());
  m.impl("dropout", torch::CppFunction::makeFallthrough());
  m.impl("broadcast_tensors", torch::CppFunction::makeFallthrough());
  m.impl("linear", torch::CppFunction::makeFallthrough());
  m.impl("contiguous", torch::CppFunction::makeFallthrough());
  m.impl("reshape", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&custom_cpu_fallback>());
}
