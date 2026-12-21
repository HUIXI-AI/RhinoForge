// PrivateUse1 allocator, device guard, views, copies, and basic tensor fragment.
#include "rpu_tensor_ops.h"

#include <c10/core/Allocator.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/extension.h>

#include <ATen/EmptyTensor.h>
#include <ATen/native/TensorShape.h>
#include <ATen/native/UnaryOps.h>
#include <ATen/native/Resize.h>
#include <ATen/native/transformers/attention.h>

#include "rpu_ops.h"
#include "rpu_caching_allocator.h"
#include "rpu_dma_endpoint.h"
#include "rpu_spm_allocator.h"

#include <algorithm>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <cerrno>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <cstdint>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <cstdlib>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <cstring>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <fcntl.h>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#if defined(RHINOFORGE_QWEN4_RUNTIME)
#include <sys/stat.h>
#endif // RHINOFORGE_QWEN4_RUNTIME
#include <vector>
#include <unistd.h>

using namespace at;

// Implemented by graph_spm_reset_guard.cpp. Keep graph runtime details out of
// this storage bridge fragment.
bool graph_aware_rpu_to_cpu_zerocopy_sync();
void graph_require_vision_input_copy_passthrough(const char* operation);

// ------------------------ RPUAllocator ------------------------
// The process policy is frozen atomically by the first non-empty allocation,
// or earlier by an explicit cold declaration through set_caching_allocator.
bool rpu_caching_allocator_for_allocation();

bool rpu_device_nodes_accessible() {
  return ::access("/dev/rpu", R_OK | W_OK) == 0 &&
         ::access("/dev/mem", R_OK | W_OK) == 0;
}

static void* rpu_allocate_registered_ddr(size_t nbytes) {
  void* ptr = rhino_lkn::RpuDdrAlloc(nbytes);
  if (!ptr) {
    throw std::bad_alloc();
  }
  try {
    rpu_register_ddr_dma_allocation(ptr, nbytes);
  } catch (...) {
    // Registration is part of the direct-allocation transaction. A registry
    // invariant failure must not strand the physical HostDDR allocation.
    rhino_lkn::RpuDdrFree(ptr);
    throw;
  }
  return ptr;
}

struct RPUAllocator final : public c10::Allocator {
  at::DataPtr allocate(size_t nbytes) override {
    // Handle empty tensor allocation: return nullptr DataPtr
    if (nbytes == 0) {
      return {nullptr, nullptr, nullptr, at::Device(c10::DeviceType::PrivateUse1, 0)};
    }

    TORCH_CHECK(
        rpu_device_nodes_accessible(),
#if defined(RHINOFORGE_QWEN4_RUNTIME)
        "RPU device is unavailable to this process: require read/write access "
#else // RHINOFORGE_QWEN4_RUNTIME
        "device is unavailable to this process: require read/write access "
#endif // RHINOFORGE_QWEN4_RUNTIME
        "to /dev/rpu and /dev/mem");

#if defined(RHINOFORGE_QWEN4_RUNTIME)
    const auto allocate_once = [&]() -> at::DataPtr {
      return rpu_tensor_ddr_lifecycle().run_allocation([&]() -> at::DataPtr {
        if (rpu_caching_allocator_for_allocation()) {
          // 使用 caching allocator
          return rpu::RPUCachingAllocatorAdapter::get().allocate(nbytes);
        }
#else // RHINOFORGE_QWEN4_RUNTIME
    return rpu_tensor_ddr_lifecycle().run_allocation([&]() -> at::DataPtr {
      if (rpu_caching_allocator_for_allocation()) {
        // 使用 caching allocator
        return rpu::RPUCachingAllocatorAdapter::get().allocate(nbytes);
      }
#endif // RHINOFORGE_QWEN4_RUNTIME

#if defined(RHINOFORGE_QWEN4_RUNTIME)
        // 使用 direct allocator
        void* ptr = rpu_allocate_registered_ddr(nbytes);
        return {ptr, ptr, &rpu_free_registered_ddr,
                at::Device(c10::DeviceType::PrivateUse1, 0)};
      });
    };
    try {
      return allocate_once();
    } catch (const std::bad_alloc&) {
      // Frees deferred behind an asynchronously ended Graph still hold their
      // memory: complete it, release them, then retry once.
      if (!rpu_graph_async_end_pending()) throw;
    }
    rpu_graph_async_end_wait("allocation_retry");
    return allocate_once();
#else // RHINOFORGE_QWEN4_RUNTIME
      // 使用 direct allocator
      void* ptr = rpu_allocate_registered_ddr(nbytes);
      return {ptr, ptr, &rpu_free_registered_ddr,
              at::Device(c10::DeviceType::PrivateUse1, 0)};
    });
#endif // RHINOFORGE_QWEN4_RUNTIME
  }
  void copy_data(void *dest, const void *src,
                 std::size_t count) const override {
    std::memcpy(dest, src, count);
  }
};

// ------------------------ DeviceGuardImpl ------------------------
class RPUDeviceGuardImpl : public c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override { return c10::DeviceType::PrivateUse1; }
  c10::Device exchangeDevice(c10::Device d) const override { return d; }
  c10::Device getDevice() const override {
    return {c10::DeviceType::PrivateUse1, 0};
  }
  void setDevice(c10::Device d) const override {}
  void uncheckedSetDevice(c10::Device d) const noexcept override {}
  c10::Stream getStream(c10::Device d) const noexcept override {
    return c10::Stream(c10::Stream::DEFAULT, d);
  }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }
  c10::DeviceIndex deviceCount() const noexcept override { return 1; }
};

void initialize_rpu_tensor_runtime() {
  static std::once_flag registration_once;
  std::call_once(registration_once, [] {
    // PyTorch registries keep raw pointers for process lifetime and expose no
    // safe unregister operation. Deliberately leak these two tiny objects so
    // shared-library/static destruction order cannot invalidate the pointers.
    auto* allocator = new RPUAllocator();
    c10::SetAllocator(c10::DeviceType::PrivateUse1, allocator);

    auto* device_guard = new RPUDeviceGuardImpl();
    c10::impl::registerDeviceGuard(
        c10::DeviceType::PrivateUse1, device_guard);
  });
}

// ------------------------ Helpers ------------------------
std::vector<int64_t> compute_contiguous_strides(c10::IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t acc = 1;
  for (int i = (int)sizes.size() - 1; i >= 0; --i) {
    strides[i] = acc;
    acc *= sizes[i];
  }
  return strides;
}

at::Tensor make_tensor_from_data_ptr(c10::DataPtr &&dp, at::IntArrayRef sizes,
                                     at::IntArrayRef strides,
                                     c10::TensorOptions options) {
  TORCH_CHECK(options.has_dtype(), "make_tensor_from_data_ptr requires dtype");
  // only float support in minimal demo
  TORCH_CHECK(options.dtype() == at::kFloat,
              "only float supported in minimal demo");

  // compute byte size
  int64_t numel = 1;
  for (auto s : sizes)
    numel *= s;
  size_t byte_size =
      numel * c10::elementSize(c10::typeMetaToScalarType(options.dtype()));

  auto storage_impl = c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), static_cast<int64_t>(byte_size),
      std::move(dp),
      /* allocator */ nullptr,
      /* resizable */ false);

  // Create TensorImpl that shares this storage_impl and has PrivateUse1
  // dispatch key
  auto tensor_impl = c10::make_intrusive<at::TensorImpl>(
      c10::Storage(storage_impl),
      c10::DispatchKeySet{c10::DispatchKey::PrivateUse1}, options.dtype());

  tensor_impl->set_sizes_and_strides(sizes, strides);
  return at::Tensor(std::move(tensor_impl));
}

// // ------------------------ empty_strided ------------------------
at::Tensor rpu_empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride,
                             std::optional<c10::ScalarType> dtype_opt,
                             std::optional<c10::Layout> layout_opt,
                             std::optional<c10::Device> device_opt,
                             std::optional<bool> pin_memory_opt) {
  auto pin_memory = pinned_memory_or_default(pin_memory_opt);
  auto dtype = dtype_or_default(dtype_opt);
  constexpr c10::DispatchKeySet privateuse1_ks(c10::DispatchKey::PrivateUse1);
  return at::detail::empty_strided_generic(
      size, stride, GetAllocator(DeviceType::PrivateUse1), privateuse1_ks,
      dtype);
}

// ------------------------ empty ------------------------
at::Tensor rpu_empty(c10::IntArrayRef size,
                     std::optional<c10::ScalarType> dtype_opt,
                     std::optional<c10::Layout> layout_opt,
                     std::optional<c10::Device> device_opt,
                     std::optional<bool> pin_memory_opt,
                     std::optional<c10::MemoryFormat> memory_format_opt) {
  // Compute contiguous strides
  auto strides = compute_contiguous_strides(size);
  return rpu_empty_strided(size, strides, dtype_opt, layout_opt, device_opt, pin_memory_opt);
}

// ------------------------ view (zero-copy) ------------------------
at::Tensor rpu_view(const at::Tensor &self, at::IntArrayRef new_sizes) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "rpu_view: self must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "rpu_view: self must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME
  // validate numel matches
  int64_t old_numel = self.numel();
  int64_t new_numel = 1;
  for (auto s : new_sizes)
    new_numel *= s;
  TORCH_CHECK(old_numel == new_numel, "rpu_view: numel mismatch");

  // compute new strides as contiguous for simplicity
  std::vector<int64_t> new_strides = compute_contiguous_strides(new_sizes);

  // A view inherits the base tensor's inference state, independently of the
  // caller's current InferenceMode. A fresh TensorImpl incorrectly follows
  // the caller and cannot inherit a normal base's version counter.
  return at::native::as_strided_tensorimpl(
      self, new_sizes, new_strides, self.storage_offset());
}

at::Tensor rpu_as_strided(const at::Tensor &self, at::IntArrayRef size,
                          at::IntArrayRef stride,
                          c10::optional<int64_t> storage_offset) {
  return at::native::as_strided_tensorimpl(self, size, stride, storage_offset);
}

// at::Tensor rpu_transpose(const at::Tensor &self, int64_t dim0, int64_t dim1)
// {
//   auto transposed = self.cpu().transpose(dim0, dim1).contiguous();
//   return transposed.to(self.device());
// }

at::Tensor rpu_transpose(const at::Tensor &self, int64_t dim0, int64_t dim1) {
  auto sizes = self.sizes().vec();
  std::swap(sizes[dim0], sizes[dim1]);

  // 对 contiguous tensor 来说，只需交换 stride
  auto strides = self.strides().vec();
  std::swap(strides[dim0], strides[dim1]);

  // return at::as_strided(self, sizes, strides, self.storage_offset());

  // // This creates a Tensor that aliases the same storage and
  // // properly registers aliasing with autograd.
  // return self.alias_with_sizes_and_strides(sizes, strides);

  return at::native::as_strided_tensorimpl(
      self, sizes, strides, self.storage_offset());
}

// ------------------------ expand (view operation) ------------------------
at::Tensor rpu_expand(const at::Tensor &self, at::IntArrayRef size, bool implicit) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "rpu_expand: self must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "rpu_expand: self must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME

  auto self_sizes = self.sizes();
  auto self_strides = self.strides();
  int64_t self_dim = self.dim();
  int64_t target_dim = size.size();

  // Validate: target_dim must be >= self_dim
  TORCH_CHECK(target_dim >= self_dim,
              "rpu_expand: the number of sizes provided (", target_dim,
              ") must be greater or equal to the number of dimensions in the tensor (",
              self_dim, ")");

  // Compute new sizes and strides
  std::vector<int64_t> new_sizes(target_dim);
  std::vector<int64_t> new_strides(target_dim);

  // Fill from the back (align to the right)
  for (int64_t i = target_dim - 1; i >= 0; --i) {
    int64_t offset = self_dim - (target_dim - i);

    if (offset < 0) {
      // New dimension added at the front
      new_sizes[i] = size[i];
      new_strides[i] = 0;  // Broadcast stride
    } else {
      // Existing dimension
      int64_t self_size = self_sizes[offset];
      int64_t target_size = size[i];

      if (target_size == -1) {
        // Keep original size
        new_sizes[i] = self_size;
        new_strides[i] = self_strides[offset];
      } else if (self_size == 1) {
        // Expand dimension of size 1
        new_sizes[i] = target_size;
        new_strides[i] = 0;  // Broadcast: stride becomes 0
      } else if (self_size == target_size) {
        // Size matches, keep stride
        new_sizes[i] = target_size;
        new_strides[i] = self_strides[offset];
      } else {
        TORCH_CHECK(false,
                    "rpu_expand: the expanded size of the tensor (", target_size,
                    ") must match the existing size (", self_size,
                    ") at non-singleton dimension ", i);
      }
    }
  }

  return at::native::as_strided_tensorimpl(
      self, new_sizes, new_strides, self.storage_offset());
}

// ------------------------ unsqueeze (view operation) ------------------------
at::Tensor rpu_unsqueeze(const at::Tensor &self, int64_t dim) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "rpu_unsqueeze: self must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "rpu_unsqueeze: self must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME

  int64_t ndim = self.dim();
  // Normalize dim: allow negative indexing
  if (dim < 0) {
    dim = dim + ndim + 1;
  }

  TORCH_CHECK(dim >= 0 && dim <= ndim,
              "rpu_unsqueeze: dimension out of range (expected to be in range of [",
              -ndim - 1, ", ", ndim, "], but got ", dim, ")");

  // Compute new sizes and strides
  auto old_sizes = self.sizes();
  auto old_strides = self.strides();

  std::vector<int64_t> new_sizes;
  std::vector<int64_t> new_strides;

  new_sizes.reserve(ndim + 1);
  new_strides.reserve(ndim + 1);

  for (int64_t i = 0; i < dim; ++i) {
    new_sizes.push_back(old_sizes[i]);
    new_strides.push_back(old_strides[i]);
  }

  // Insert size=1 dimension
  new_sizes.push_back(1);
  // Stride for size-1 dimension can be anything, use 1
  new_strides.push_back(ndim > 0 ? old_strides[std::min(dim, ndim - 1)] : 1);

  for (int64_t i = dim; i < ndim; ++i) {
    new_sizes.push_back(old_sizes[i]);
    new_strides.push_back(old_strides[i]);
  }

  return at::native::as_strided_tensorimpl(
      self, new_sizes, new_strides, self.storage_offset());
}

// ------------------------ arange (creation op, fallback to CPU) ------------------------
at::Tensor rpu_arange(const c10::Scalar &end,
                      c10::optional<c10::ScalarType> dtype,
                      c10::optional<c10::Layout> layout,
                      c10::optional<c10::Device> device,
                      c10::optional<bool> pin_memory) {
  // Generate on CPU then move to device
  // Note: we force device to CPU to avoid infinite recursion
  auto cpu_result = at::arange(end,
                                dtype.value_or(at::kLong),
                                layout.value_or(at::kStrided),
                                at::kCPU,
                                pin_memory.value_or(false));
  return cpu_result.to(c10::Device(c10::DeviceType::PrivateUse1, 0));
}

at::Tensor rpu_arange_start(const c10::Scalar &start,
                            const c10::Scalar &end,
                            c10::optional<c10::ScalarType> dtype,
                            c10::optional<c10::Layout> layout,
                            c10::optional<c10::Device> device,
                            c10::optional<bool> pin_memory) {
  // Generate on CPU then move to device
  auto cpu_result = at::arange(start, end,
                                dtype.value_or(at::kLong),
                                layout.value_or(at::kStrided),
                                at::kCPU,
                                pin_memory.value_or(false));
  return cpu_result.to(c10::Device(c10::DeviceType::PrivateUse1, 0));
}

at::Tensor rpu_arange_start_step(const c10::Scalar &start,
                                 const c10::Scalar &end,
                                 const c10::Scalar &step,
                                 c10::optional<c10::ScalarType> dtype,
                                 c10::optional<c10::Layout> layout,
                                 c10::optional<c10::Device> device,
                                 c10::optional<bool> pin_memory) {
  // Generate on CPU then move to device
  auto cpu_result = at::arange(start, end, step,
                                dtype.value_or(at::kLong),
                                layout.value_or(at::kStrided),
                                at::kCPU,
                                pin_memory.value_or(false));
  return cpu_result.to(c10::Device(c10::DeviceType::PrivateUse1, 0));
}

// ======================== Zero-Copy Device Conversion ========================
// 由于 CPU 和 device 共享 DDR，可以在不复制数据的情况下转换设备类型
// 这些函数创建一个新的 tensor，使用相同的存储但不同的 device 类型

// device tensor -> CPU tensor (零拷贝)
// 注意: 返回的 CPU tensor 与原 device tensor 共享存储，修改一个会影响另一个
// 通过持有原始 Storage 的副本来保证生命周期安全（Storage 内部使用引用计数）
static at::Tensor rpu_to_cpu_zerocopy_impl(const at::Tensor &rpu_tensor,
                                           bool flush,
                                           bool graph_sync) {
  TORCH_CHECK(rpu_tensor.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "rpu_to_cpu_zerocopy: input must be on RPU device");
  // An asynchronously ended Graph may still write this storage.
  rpu_graph_async_end_wait("zerocopy_to_cpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "rpu_to_cpu_zerocopy: input must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME
  // Q2 (task #63):defensive sync — 内部直接调本函数的 op (e.g.
  // rpu_linear CPU fallback / rpu_eltwise_binary CPU fallback) 期望立即拿到
  // 有效 DDR data。RECORDING + pending nodes 时 sync_point() 把已录前缀 oneshot
  // 落地。注意:PyTorch `tensor.to('cpu')` 的 Composite 分解走 CPU side memcpy
  // 完全不经过本函数;那条主路径靠 spm_alloc_reset_temporary 的 sync hook 覆盖
  // (Pi0.5 adapter 子系统出口模式)。本钩子是兜底,捕获 op-internal device→CPU。
  if (graph_sync) {
    graph_aware_rpu_to_cpu_zerocopy_sync();
  }

  // 获取原始存储
  auto original_storage = rpu_tensor.storage();
  void* data_ptr = original_storage.data_ptr().get();

  // Cache 一致性: device(DDR) → CPU 读之前,必须 flush,确保 CPU 读到的是 device
  // kernel 最新写入的数据。集中在边界处理,op 内部不再各自 flush。
  if (flush) {
    rpu_ddr_flush_force_sized(data_ptr, original_storage.nbytes());
  }

  // 复制 Storage 对象到堆上（这会自动增加 StorageImpl 的引用计数）
  // 当 deleter 删除它时，引用计数会减少
  auto* storage_holder = new c10::Storage(original_storage);

  // 创建 deleter: 当零拷贝 tensor 被释放时，删除持有的 Storage 副本
  auto release_storage = [](void* ctx) {
    if (ctx) {
      delete static_cast<c10::Storage*>(ctx);
    }
  };

  // 创建一个 CPU storage，共享同一块内存
  auto cpu_storage = c10::Storage(
      c10::Storage::use_byte_size_t(),
      original_storage.nbytes(),
      c10::DataPtr(data_ptr, storage_holder, release_storage, at::Device(at::kCPU)),
      nullptr,  // allocator = nullptr
      false     // resizable = false
  );

  // 创建 CPU TensorImpl
  auto tensor_impl = c10::make_intrusive<at::TensorImpl>(
      std::move(cpu_storage),
      c10::DispatchKeySet{c10::DispatchKey::CPU},
      rpu_tensor.dtype());

  tensor_impl->set_storage_offset(rpu_tensor.storage_offset());
  tensor_impl->set_sizes_and_strides(rpu_tensor.sizes(), rpu_tensor.strides());

  return at::Tensor(std::move(tensor_impl));
}

at::Tensor rpu_to_cpu_zerocopy(const at::Tensor &rpu_tensor, bool flush) {
  return rpu_to_cpu_zerocopy_impl(rpu_tensor, flush, /*graph_sync=*/true);
}

at::Tensor rpu_to_cpu_zerocopy_no_graph_sync(
    const at::Tensor &rpu_tensor, bool flush) {
  return rpu_to_cpu_zerocopy_impl(rpu_tensor, flush, /*graph_sync=*/false);
}

namespace {
constexpr int64_t kVisionInputRows = 768;
constexpr int64_t kVisionInputColumns = 1536;
constexpr const char* kVisionInputCopyOperation =
    "vision_input_fp32_to_fp16_into";

size_t vision_input_checked_bytes(int64_t elements, size_t element_bytes) {
  TORCH_CHECK(elements > 0 &&
                  static_cast<uint64_t>(elements) <=
                      std::numeric_limits<size_t>::max() / element_bytes,
              kVisionInputCopyOperation, ": invalid or overflowing element span");
  return static_cast<size_t>(elements) * element_bytes;
}

uintptr_t vision_input_checked_end(const void* pointer, size_t bytes) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(pointer);
  TORCH_CHECK(pointer != nullptr && bytes > 0 &&
                  bytes <= std::numeric_limits<uintptr_t>::max() - begin,
              kVisionInputCopyOperation,
              ": null or overflowing CPU address span");
  return begin + bytes;
}
} // namespace

at::Tensor rpu_vision_input_fp32_to_fp16_into(
    const at::Tensor& destination, const at::Tensor& source) {
  // The no-sync view is used only outside Graph and physical-arena execution.
  RpuExecutionCoordinator::check_current_thread_execution_allowed(
      kVisionInputCopyOperation);
  RpuExecutionCoordinator::require_graph_quiescent(kVisionInputCopyOperation);
  RpuExecutionCoordinator::require_no_physical_claim(kVisionInputCopyOperation);
  graph_require_vision_input_copy_passthrough(kVisionInputCopyOperation);
  TORCH_CHECK(source.defined() && destination.defined(),
              kVisionInputCopyOperation, ": undefined operand");
  const bool exact_shape =
      (source.dim() == 2 && source.size(0) == kVisionInputRows &&
       source.size(1) == kVisionInputColumns) ||
      (source.dim() == 3 && source.size(0) == 3 && source.size(1) == 256 &&
       source.size(2) == kVisionInputColumns);
  TORCH_CHECK(
      source.device().is_cpu() && source.scalar_type() == at::kFloat &&
          destination.device().type() == at::kPrivateUse1 &&
          destination.scalar_type() == at::kHalf &&
          source.layout() == at::kStrided && destination.layout() == at::kStrided &&
          source.is_contiguous() && destination.is_contiguous() && exact_shape &&
          source.sizes() == destination.sizes(),
      kVisionInputCopyOperation,
      ": requires contiguous CPU Float [768,1536] or [3,256,1536] and matching device Half");
  const size_t source_bytes =
      vision_input_checked_bytes(source.numel(), sizeof(float));
  const size_t destination_bytes =
      vision_input_checked_bytes(destination.numel(), sizeof(c10::Half));
  TORCH_CHECK(source.nbytes() == source_bytes &&
                  destination.nbytes() == destination_bytes,
              kVisionInputCopyOperation,
              ": tensor byte counts disagree with the exact shape");

  // The lease retires before both strong view/storage anchors on every exit.
  auto storage_holder = destination.storage();
  at::Tensor cpu_view;
  TORCH_CHECK(destination.storage_offset() == 0 &&
                  storage_holder.nbytes() == destination_bytes &&
                  storage_holder.data_ptr().get() == destination.data_ptr(),
              kVisionInputCopyOperation,
              ": destination must be the complete zero-offset logical storage");
  const uintptr_t source_begin =
      reinterpret_cast<uintptr_t>(source.data_ptr());
  const uintptr_t destination_begin =
      reinterpret_cast<uintptr_t>(destination.data_ptr());
  const uintptr_t source_end =
      vision_input_checked_end(source.data_ptr(), source_bytes);
  const uintptr_t destination_end =
      vision_input_checked_end(destination.data_ptr(), destination_bytes);
  TORCH_CHECK(source_end <= destination_begin || destination_end <= source_begin,
              kVisionInputCopyOperation,
              ": Float source and Half destination byte spans alias");

  const RpuCpuDmaEndpointRequest request{
      destination.data_ptr(), destination_bytes, kVisionInputCopyOperation};
  RpuDmaEndpoint endpoint;
  auto lease = rpu_resolve_cpu_dma_endpoints(&request, 1, &endpoint);
  TORCH_CHECK(endpoint.owner != nullptr && endpoint.allocation_id != 0 &&
                  endpoint.owner->get_memory_type() == rhino_lkn::rpu_ddr_memory,
              kVisionInputCopyOperation,
              ": destination has no fresh registered DDR allocation");
  const size_t owner_bytes = endpoint.owner->get_memory_size();
  const uintptr_t owner_begin =
      reinterpret_cast<uintptr_t>(endpoint.owner->get_cpu_ptr());
  TORCH_CHECK(endpoint.offset <= owner_bytes &&
                  destination_bytes <= owner_bytes - endpoint.offset &&
                  destination_begin >= owner_begin &&
                  destination_begin - owner_begin == endpoint.offset,
              kVisionInputCopyOperation,
              ": destination does not fit its fresh HostDDR owner");
  const uint64_t owner_device = endpoint.owner->get_rpu_addr();
  const uint64_t limit = UINT64_C(1) << 40;
  TORCH_CHECK(owner_device < limit && endpoint.offset <= limit - owner_device &&
                  owner_device + endpoint.offset < limit &&
                  destination_bytes <= limit - owner_device - endpoint.offset &&
                  rhino_lkn::RpuGetDevAddr(destination.data_ptr()) ==
                      owner_device + endpoint.offset,
              kVisionInputCopyOperation,
              ": destination device interval or mapping is invalid");

  cpu_view = rpu_to_cpu_zerocopy_no_graph_sync(destination, false);
  TORCH_CHECK(cpu_view.device().is_cpu() && cpu_view.scalar_type() == at::kHalf &&
                  cpu_view.is_contiguous() &&
                  cpu_view.sizes() == destination.sizes() &&
                  cpu_view.storage_offset() == 0 &&
                  cpu_view.nbytes() == destination_bytes &&
                  cpu_view.data_ptr() == destination.data_ptr(),
              kVisionInputCopyOperation,
              ": exported CPU view differs from the full destination");
  // Preserve ATen's CPU Float->Half conversion and the original single flush.
  cpu_view.copy_(source, false);
  rpu_ddr_flush_force_sized(destination.data_ptr(), destination_bytes);
  return destination;
}

// CPU tensor -> device tensor (零拷贝)
// 注意: 仅适用于通过 RpuDdrAlloc 分配的内存（即原本就在共享 DDR 上的数据）
// 通过持有原始 Storage 的副本来保证生命周期安全（Storage 内部使用引用计数）
at::Tensor cpu_to_rpu_zerocopy(const at::Tensor &cpu_tensor) {
  TORCH_CHECK(cpu_tensor.device().is_cpu(),
              "cpu_to_rpu_zerocopy: input must be on CPU device");

  // 获取原始存储
  auto original_storage = cpu_tensor.storage();
  void* data_ptr = original_storage.data_ptr().get();
  rpu_ddr_flush_force_sized(data_ptr, original_storage.nbytes());

  // 复制 Storage 对象到堆上（这会自动增加 StorageImpl 的引用计数）
  auto* storage_holder = new c10::Storage(original_storage);

  // 创建 deleter
  auto release_storage = [](void* ctx) {
    if (ctx) {
      delete static_cast<c10::Storage*>(ctx);
    }
  };

  // 创建一个 device storage，共享同一块内存
  auto rpu_storage = c10::Storage(
      c10::Storage::use_byte_size_t(),
      original_storage.nbytes(),
      c10::DataPtr(data_ptr, storage_holder, release_storage, at::Device(c10::DeviceType::PrivateUse1, 0)),
      nullptr,
      false
  );

  // 创建 device TensorImpl
  auto tensor_impl = c10::make_intrusive<at::TensorImpl>(
      std::move(rpu_storage),
      c10::DispatchKeySet{c10::DispatchKey::PrivateUse1},
      cpu_tensor.dtype());

  tensor_impl->set_storage_offset(cpu_tensor.storage_offset());
  tensor_impl->set_sizes_and_strides(cpu_tensor.sizes(), cpu_tensor.strides());

  return at::Tensor(std::move(tensor_impl));
}

// 便捷宏：用于 CPU fallback 场景
// 将 device tensors 零拷贝转换为 CPU，执行 CPU 操作，再将结果零拷贝转回 device
#define RPU_TO_CPU_ZEROCOPY(tensor) rpu_to_cpu_zerocopy(tensor)
#define CPU_TO_RPU_ZEROCOPY(tensor) cpu_to_rpu_zerocopy(tensor)

// ------------------------ copy_ (CPU <-> device, device <-> device)
// ------------------------

// Helper: compute element offset given multi-index and strides (element units)
static inline int64_t offset_from_index(const int64_t *idx,
                                        const int64_t *strides, int64_t dim) {
  int64_t off = 0;
  for (int64_t d = 0; d < dim; ++d)
    off += idx[d] * strides[d];
  return off;
}

// Generic elementwise copy for arbitrary strides on same device.
// Assumes src.numel() == dst.numel() and same sizes (but strides may differ).
template <typename scalar_t>
static void elementwise_copy_same_device(const Tensor &dst, const Tensor &src) {

  const int64_t dim = src.dim();
  const auto sizes = src.sizes();
  const auto src_strides = src.strides();
  const auto dst_strides = dst.strides();

  const scalar_t *src_ptr = src.data_ptr<scalar_t>();
  scalar_t *dst_ptr = dst.data_ptr<scalar_t>();

  const int64_t total = src.numel();
  if (total == 0)
    return;

  // Multi-index initialized to zeros.
  std::vector<int64_t> idx(dim, 0);

  for (int64_t i = 0; i < total; ++i) {
    // compute offsets (element offsets)
    int64_t s_off = 0;
    int64_t d_off = 0;
    for (int64_t d = 0; d < dim; ++d) {
      s_off += idx[d] * src_strides[d];
      d_off += idx[d] * dst_strides[d];
    }
    dst_ptr[d_off] = src_ptr[s_off];

    // increment multi-index
    for (int64_t d = dim - 1; d >= 0; --d) {
      idx[d] += 1;
      if (idx[d] < sizes[d])
        break;
      idx[d] = 0;
    }
  }
}


// 优化：检查是否可以用块拷贝代替逐元素拷贝
// 对于最后几个维度是连续的情况，可以用 memcpy 拷贝连续块
template <typename scalar_t>
static void optimized_strided_copy(const Tensor &dst, const Tensor &src) {
  const int64_t dim = src.dim();
  const auto sizes = src.sizes();
  const auto src_strides = src.strides();
  const auto dst_strides = dst.strides();

  const scalar_t *src_ptr = src.data_ptr<scalar_t>();
  scalar_t *dst_ptr = dst.data_ptr<scalar_t>();

  const int64_t total = src.numel();
  if (total == 0) return;

  // 找出从最后一个维度开始，有多少个维度是连续的
  // 连续的定义：stride[d] == sizes[d+1] * stride[d+1]
  int64_t contig_dims = 0;
  int64_t contig_size = 1;

  for (int64_t d = dim - 1; d >= 0; --d) {
    // 检查 src 和 dst 在这个维度是否都是连续的
    bool src_contig = (src_strides[d] == contig_size);
    bool dst_contig = (dst_strides[d] == contig_size);

    if (src_contig && dst_contig) {
      contig_dims++;
      contig_size *= sizes[d];
    } else {
      break;
    }
  }

  // 如果最后 contig_dims 个维度是连续的，可以用 memcpy 拷贝
  if (contig_dims > 0 && contig_size > 1) {
    // 外层循环的维度数
    int64_t outer_dims = dim - contig_dims;
    int64_t outer_total = total / contig_size;
    size_t copy_bytes = contig_size * sizeof(scalar_t);

    if (outer_dims == 0) {
      // 整个 tensor 都是连续的，直接 memcpy
      std::memcpy(dst_ptr, src_ptr, copy_bytes);
      return;
    }

    // 获取外层维度的 sizes 和 strides
    std::vector<int64_t> outer_sizes(sizes.begin(), sizes.begin() + outer_dims);
    std::vector<int64_t> outer_src_strides(src_strides.begin(), src_strides.begin() + outer_dims);
    std::vector<int64_t> outer_dst_strides(dst_strides.begin(), dst_strides.begin() + outer_dims);

    std::vector<int64_t> idx(outer_dims, 0);

    for (int64_t i = 0; i < outer_total; ++i) {
      // 计算外层偏移
      int64_t s_off = 0, d_off = 0;
      for (int64_t d = 0; d < outer_dims; ++d) {
        s_off += idx[d] * outer_src_strides[d];
        d_off += idx[d] * outer_dst_strides[d];
      }

      // 拷贝连续块
      std::memcpy(dst_ptr + d_off, src_ptr + s_off, copy_bytes);

      // 递增索引
      for (int64_t d = outer_dims - 1; d >= 0; --d) {
        idx[d] += 1;
        if (idx[d] < outer_sizes[d]) break;
        idx[d] = 0;
      }
    }
    return;
  }

  // Fallback: 逐元素拷贝
  elementwise_copy_same_device<scalar_t>(dst, src);
}

// Wrapper that dispatches by dtype
static void rpu_elementwise_copy_impl(const Tensor &dst, const Tensor &src) {
  TORCH_CHECK(dst.numel() == src.numel(),
              "rpu_elementwise_copy: numel mismatch");
  TORCH_CHECK(dst.sizes() == src.sizes(),
              "rpu_elementwise_copy: sizes mismatch (use as_strided/reshape as "
              "needed)");

  AT_DISPATCH_ALL_TYPES_AND3(
      at::ScalarType::Half, at::ScalarType::BFloat16, at::ScalarType::Bool,
      src.scalar_type(), "rpu_elementwise_copy",
      [&] { optimized_strided_copy<scalar_t>(dst, src); });
}

// Helper: Cross-device elementwise copy (device -> CPU or CPU -> device)
// Avoids creating temporary contiguous tensor on source device
template <typename SrcT, typename DstT>
static void cross_device_elementwise_copy(const Tensor &dst, const Tensor &src) {
  const int64_t dim = src.dim();
  const auto sizes = src.sizes();
  const auto src_strides = src.strides();
  const auto dst_strides = dst.strides();

  const SrcT *src_ptr = src.data_ptr<SrcT>();
  DstT *dst_ptr = dst.data_ptr<DstT>();

  const int64_t total = src.numel();
  if (total == 0) return;

  std::vector<int64_t> idx(dim, 0);

  for (int64_t i = 0; i < total; ++i) {
    int64_t s_off = 0, d_off = 0;
    for (int64_t d = 0; d < dim; ++d) {
      s_off += idx[d] * src_strides[d];
      d_off += idx[d] * dst_strides[d];
    }
    dst_ptr[d_off] = static_cast<DstT>(src_ptr[s_off]);

    // Increment multi-index
    for (int64_t d = dim - 1; d >= 0; --d) {
      idx[d] += 1;
      if (idx[d] < sizes[d]) break;
      idx[d] = 0;
    }
  }
}

// Unified copy implementation that supports:
// 1. Cross-device copy (CPU <-> device, device <-> device)
// 2. Cross-dtype copy (via CPU intermediate conversion)
// 3. Contiguous handling (optimized to avoid temporary allocations)
at::Tensor &rpu_copy_impl(at::Tensor &self, const at::Tensor &src,
                          bool non_blocking) {
  // Empty tensor - nothing to do
  if (src.numel() == 0) {
    return self;
  }

  // Check sizes match
  TORCH_CHECK(self.sizes() == src.sizes(),
              "rpu_copy: size mismatch, dst=", self.sizes(), " src=", src.sizes());

  // Early exit: same underlying data
  if (self.is_same(src)) {
    return self;
#if defined(RHINOFORGE_QWEN4_RUNTIME)
  }

  // An asynchronously ended Graph may still read or write either side.  The
  // one exception is a same-dtype host write into a contiguous RPU storage
  // its owner marked independent of the pending Graph (graph_async_end.h):
  // Case 3 below is a memcpy plus a ranged flush of the destination only.
  if (rpu_graph_async_end_pending()) {
    const bool independent_write =
        src.device().is_cpu() &&
        self.device().type() == c10::DeviceType::PrivateUse1 &&
        self.dtype() == src.dtype() && self.is_contiguous() &&
        rpu_graph_async_end_independent_write(
            self.data_ptr(), self.nbytes(), src.storage());
    if (!independent_write) {
      rpu_graph_async_end_wait(
          src.device().type() == c10::DeviceType::PrivateUse1 ? "copy_from_rpu"
                                                               : "copy_to_rpu");
    }
#endif // RHINOFORGE_QWEN4_RUNTIME
  }

  const bool same_dtype = (self.dtype() == src.dtype());
  const bool same_device = (self.device() == src.device());

  // Fast path: Same device + Same dtype
  if (same_device && same_dtype) {
    const bool is_rpu = (src.device().type() == c10::DeviceType::PrivateUse1);

    if (is_rpu) {
      // device -> device
      if (self.is_contiguous() && src.is_contiguous()) {
        rpu_ddr_flush_force_sized(src.data_ptr(), src.nbytes());
        std::memcpy(self.data_ptr(), src.data_ptr(), src.nbytes());
        rpu_ddr_flush_force_sized(self.data_ptr(), self.nbytes());
      } else {
        rpu_elementwise_copy_impl(self, src);
        const auto storage = self.storage();
        rpu_ddr_flush_force_sized(
            storage.data_ptr().get(), storage.nbytes());
      }
    } else {
      // CPU -> CPU (fallback to native)
      if (self.is_contiguous() && src.is_contiguous()) {
        std::memcpy(self.data_ptr(), src.data_ptr(), src.nbytes());
      } else {
        self.copy_(src, non_blocking);
      }
    }
    return self;
  }

  const bool is_src_rpu = (src.device().type() == c10::DeviceType::PrivateUse1);
  const bool is_dst_rpu = (self.device().type() == c10::DeviceType::PrivateUse1);
  const bool is_src_cpu = src.device().is_cpu();
  const bool is_dst_cpu = self.device().is_cpu();

  // Case 2: Cross-dtype (must go through CPU for conversion)
  if (!same_dtype) {
    Tensor src_cpu;

    if (is_src_cpu) {
      // Already on CPU
      src_cpu = src.is_contiguous() ? src : src.contiguous();
    } else {
      // device -> CPU: Optimize for non-contiguous case
      src_cpu = at::empty(src.sizes(),
                          at::TensorOptions()
                              .dtype(src.dtype())
                              .device(at::kCPU));

      if (src.is_contiguous()) {
        // Fast path: direct memcpy
        rpu_ddr_flush_force_sized(src.data_ptr(), src.nbytes());
        std::memcpy(src_cpu.data_ptr(), src.data_ptr(), src.nbytes());
      } else {
        // Optimized: cross-device elementwise copy (avoids device temp allocation)
        const auto storage = src.storage();
        rpu_ddr_flush_force_sized(
            storage.data_ptr().get(), storage.nbytes());
        AT_DISPATCH_ALL_TYPES_AND(
            at::ScalarType::Half,
            src.scalar_type(), "cross_device_copy_rpu_to_cpu",
            [&] {
              cross_device_elementwise_copy<scalar_t, scalar_t>(src_cpu, src);
            });
      }
    }

    // Convert dtype on CPU
    Tensor converted_cpu = src_cpu.to(self.dtype());

    // Copy to destination
    if (is_dst_cpu) {
      if (self.is_contiguous()) {
        std::memcpy(self.data_ptr(), converted_cpu.data_ptr(), converted_cpu.nbytes());
      } else {
        self.copy_(converted_cpu);
      }
    } else {
      // CPU -> device
      TORCH_CHECK(self.is_contiguous(),
                  "rpu_copy: dst must be contiguous for CPU->device dtype conversion");
      std::memcpy(self.data_ptr(), converted_cpu.data_ptr(), converted_cpu.nbytes());
      rpu_ddr_flush_force_sized(self.data_ptr(), self.nbytes());
    }
    return self;
  }

  // Case 3: Cross-device + Same dtype
  TORCH_CHECK(self.is_contiguous(),
              "rpu_copy: dst must be contiguous for cross-device copy");

  if (is_src_rpu && is_dst_cpu) {
    if (src.is_contiguous()) {
      rpu_ddr_flush_force_sized(src.data_ptr(), src.nbytes());
    } else {
      const auto storage = src.storage();
      rpu_ddr_flush_force_sized(
          storage.data_ptr().get(), storage.nbytes());
    }
  }

  if (src.is_contiguous()) {
    // Fast path: both contiguous
    std::memcpy(self.data_ptr(), src.data_ptr(), src.nbytes());
  } else {
    // Optimized: cross-device elementwise copy
    AT_DISPATCH_ALL_TYPES_AND(
        at::ScalarType::Half,
        src.scalar_type(), "cross_device_copy",
        [&] {
          cross_device_elementwise_copy<scalar_t, scalar_t>(self, src);
        });
  }

  if (is_src_cpu && is_dst_rpu) {
    rpu_ddr_flush_force_sized(self.data_ptr(), self.nbytes());
  }

  return self;
}

// rpu_copy_: in-place copy src -> self. Signature matches aten::copy_
Tensor &rpu_copy_(Tensor &self, const Tensor &src, bool non_blocking = false) {
  // If src and self are same storage and same tensor, nothing to do.
  if (&self == &src)
    return self;

  // Use unified copy implementation (handles all cases)
  return rpu_copy_impl(self, src, non_blocking);
}

// Device contiguous implementation
Tensor rpu_contiguous(const Tensor &self, c10::MemoryFormat memory_format) {
  // 如果已经是 contiguous（按照给定 memory_format），直接返回 self
  if (self.is_contiguous(memory_format)) {
    return self;
  }

  // allocate new contiguous tensor on same device/dtype/options
  Tensor out =
      at::empty(self.sizes(), self.options().memory_format(memory_format));
  // copy data src -> out using copy_
  out.copy_(self);
  return out;
}

  // Tensor rpu_contiguous(const Tensor &self, c10::MemoryFormat memory_format) {
  //   if (self.is_contiguous(memory_format)) {
  //     return self;
  //   }

  //   // 预分配连续的 device tensor
  //   Tensor out = at::empty(self.sizes(), self.options().memory_format(memory_format));

  //   // 零拷贝：让 CPU 来做 strided copy（更高效）
  //   auto self_cpu = rpu_to_cpu_zerocopy(self);
  //   auto out_cpu = rpu_to_cpu_zerocopy(out);
  //   out_cpu.copy_(self_cpu);

  //   return out;
  // }

// ------------------------ _to_copy (dtype conversion support) ------------------------
// 仅对 device -> CPU 启用零拷贝（device 内存一定在共享 DDR 上）
// CPU -> device 不能零拷贝，因为普通 CPU tensor 的内存可能不在共享 DDR 上
Tensor rpu_to_copy(const Tensor &self,
                   c10::optional<c10::ScalarType> dtype,
                   c10::optional<c10::Layout> layout,
                   c10::optional<c10::Device> device,
                   c10::optional<bool> pin_memory,
                   bool non_blocking,
                   c10::optional<c10::MemoryFormat> memory_format) {

  auto target_dtype = dtype.value_or(self.scalar_type());
  auto target_device = device.value_or(self.device());
  auto target_layout = layout.value_or(self.layout());

  const bool is_src_rpu = (self.device().type() == c10::DeviceType::PrivateUse1);
  const bool is_dst_cpu = target_device.is_cpu();
  const bool same_dtype = (target_dtype == self.scalar_type());

  // Zero-copy optimization: 仅 device -> CPU 且 dtype 相同
  // device 内存一定在共享 DDR 上，所以这是安全的
  //
  // Q2 (task #63):graph RECORDING 期 zero-copy 不安全 — 此刻 device kernels 还在
  // nodes_ 没跑,直接返回 DDR view 让 CPU 读到 stale 数据。Pi0.5 denoise loop
  // 内 adapters/pi05/adarms.py:399 触发本路径 → action_out_proj CPU fp32 读
  // stale fp16 → Euler `x_t += dt*v_t` 累积放大成 0.6 量级偏差。
  // 调 graph_aware_rpu_to_cpu_zerocopy_sync() 在 RECORDING + pending nodes
  // 时 sync_point() 把已录前缀 oneshot 落地,kernels 真正写完 DDR 再 zerocopy。
  if (same_dtype && self.is_contiguous() && is_src_rpu && is_dst_cpu) {
    graph_aware_rpu_to_cpu_zerocopy_sync();
    return rpu_to_cpu_zerocopy(self);
  }

  // Create result tensor with target dtype/device/layout
  Tensor result;
  if (target_device.type() == c10::DeviceType::PrivateUse1) {
    // Target is device
    result = rpu_empty_strided(self.sizes(),
                              compute_contiguous_strides(self.sizes()),
                              target_dtype,
                              target_layout,
                              target_device,
                              pin_memory.value_or(false));
  } else {
    // Target is CPU or other device
    result = at::empty(self.sizes(),
                      at::TensorOptions()
                          .dtype(target_dtype)
                          .layout(target_layout)
                          .device(target_device)
                          .pinned_memory(pin_memory.value_or(false)));
  }

  // Use unified copy (handles cross-device + cross-dtype + contiguous)
  rpu_copy_impl(result, self, non_blocking);

  return result;
}

// ------------------------ _copy_from_and_resize ------------------------
at::Tensor rpu__copy_from_and_resize(const at::Tensor &self,
                                     const at::Tensor &src) {
  auto tmp = rpu_empty_strided(src.sizes(), src.strides(), src.scalar_type(),
                               src.layout(), src.device(), false);

  // copy src -> tmp (handles CPU->device or device->device)
  return rpu_copy_(tmp, src, /*non_blocking=*/false);
}

// Note: add/mul/pow operations moved to rpu_eltwise_binary.cpp

// ------------------------ silu ------------------------
at::Tensor rpu_silu(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_silu: self must be on device");

  // Only Half is supported by device kernel - 零拷贝优化
  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::silu_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto result = rpu_empty_strided(self.sizes(), self.strides(), self.scalar_type(),
                                  self.layout(), self.device(), false);

  rpu_launch_eltwise_unary_kernel(self.contiguous(), result, ValuOpType::SILU);

  return result;
}

// ------------------------ sqrt ------------------------
at::Tensor rpu_sqrt(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_sqrt: self must be on device");

  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::sqrt_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto result = rpu_empty_strided(self.sizes(), self.strides(), self.scalar_type(),
                                  self.layout(), self.device(), false);

  rpu_launch_eltwise_unary_kernel(self.contiguous(), result, ValuOpType::SQRT);

  return result;
}

// ------------------------ exp ------------------------
at::Tensor rpu_exp(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_exp: self must be on device");

  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::exp_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto result = rpu_empty_strided(self.sizes(), self.strides(), self.scalar_type(),
                                  self.layout(), self.device(), false);

  rpu_launch_eltwise_unary_kernel(self.contiguous(), result, ValuOpType::EXP);

  return result;
}

// ------------------------ log ------------------------
at::Tensor rpu_log(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_log: self must be on device");

  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::log_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto result = rpu_empty_strided(self.sizes(), self.strides(), self.scalar_type(),
                                  self.layout(), self.device(), false);

  rpu_launch_eltwise_unary_kernel(self.contiguous(), result, ValuOpType::LOG);

  return result;
}

// ------------------------ sin ------------------------
at::Tensor rpu_sin(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_sin: self must be on device");

  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::sin_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto input = self.contiguous();
  auto result = rpu_empty_strided(input.sizes(), input.strides(), input.scalar_type(),
                                  input.layout(), input.device(), false);

  rpu_launch_eltwise_unary_kernel(input, result, ValuOpType::SIN);

  return result;
}

// ------------------------ cos ------------------------
at::Tensor rpu_cos(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_cos: self must be on device");

  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::cos_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto input = self.contiguous();
  auto result = rpu_empty_strided(input.sizes(), input.strides(), input.scalar_type(),
                                  input.layout(), input.device(), false);

  rpu_launch_eltwise_unary_kernel(input, result, ValuOpType::COS);

  return result;
}

// ------------------------ rsqrt ------------------------
at::Tensor rpu_rsqrt(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_rsqrt: self must be on device");

  // Only Half is supported by device kernel - 零拷贝优化
  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::rsqrt_out(cpu_result, cpu_self);
    rpu_ddr_flush_force(result.data_ptr());
    return result;
  }

  auto input = self.contiguous();
  auto result = rpu_empty_strided(input.sizes(), input.strides(), input.scalar_type(),
                                  input.layout(), input.device(), false);

  rpu_launch_eltwise_unary_kernel(input, result, ValuOpType::SQRT_RECIPROCAL);

  return result;
}

// at::Tensor &rpu_add_Scalar_(at::Tensor &self, const c10::Scalar &other,
//                             const c10::Scalar &alpha)
// {
//   TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
//               "a not on device");
//   TORCH_CHECK(other.device().type() == c10::DeviceType::PrivateUse1,
//               "b not on device");
//   TORCH_CHECK(self.sizes() == other.sizes(), "size mismatch");

//   const c10::Half alpha_f = alpha.to<c10::Half>();
//   rpu_launch_eltwise_binary_sameshape_kernel(self, other, alpha_f, self,
//                                              ValuOpType::ADD);

//   return self;
// }

// at::Tensor rpu_div(
//     const at::Tensor& a,
//     const at::Tensor& b,
//     const c10::Scalar& alpha) {
//   TORCH_CHECK(
//       a.device().type() == c10::DeviceType::PrivateUse1, "a not on device");
//   TORCH_CHECK(
//       b.device().type() == c10::DeviceType::PrivateUse1, "b not on device");
//   TORCH_CHECK(a.sizes() == b.sizes(), "size mismatch");

//   auto result = rpu_empty_strided(
//       a.sizes(), a.strides(), a.scalar_type(), a.layout(), a.device(),
//       false);

//   const c10::Half alpha_f = alpha.to<c10::Half>();
//   // const c10::Half* ap = a.data_ptr<c10::Half>();
//   // const c10::Half* bp = b.data_ptr<c10::Half>();
//   // c10::Half* out = result.data_ptr<c10::Half>();

//   rpu_launch_add_kernel(a, b, alpha_f, result, ValuOpType::DIV);

//   return result;
// }

at::Tensor rpu_tanh(const Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "self not on device");
  auto result =
      rpu_empty_strided(self.sizes(), self.strides(), self.scalar_type(),
                        self.layout(), self.device(), false);

  rpu_launch_eltwise_unary_kernel(self, result, ValuOpType::TANH);

  return result;
}

// 零拷贝优化
Tensor &rpu_normal_(Tensor &self, double mean, double std,
                    optional<Generator> gen) {
  auto cpu_tensor = rpu_to_cpu_zerocopy(self);
  cpu_tensor.normal_(mean, std, gen);
  rpu_ddr_flush_force(self.data_ptr());
  // 无需 copy_ 回来，因为共享内存
  return self;
}

// 零拷贝优化
Tensor rpu_matmul(const Tensor &tensor1, const Tensor &tensor2) {
  auto cpu_tensor1 = rpu_to_cpu_zerocopy(tensor1);
  auto cpu_tensor2 = rpu_to_cpu_zerocopy(tensor2);
  // matmul 输出形状可能变化，先计算 CPU 结果
  auto cpu_result = at::matmul(cpu_tensor1, cpu_tensor2);
  // 分配 device 输出并复制
  auto result = rpu_empty_strided(cpu_result.sizes(), cpu_result.strides(),
                                  cpu_result.scalar_type(), cpu_result.layout(),
                                  tensor1.device(), false);
  auto cpu_result_view = rpu_to_cpu_zerocopy(result);
  cpu_result_view.copy_(cpu_result);
  rpu_ddr_flush_force(result.data_ptr());
  return result;
}

// 零拷贝优化
at::Tensor rpu_bmm_fallback(const at::Tensor &self, const at::Tensor &mat2) {
  auto a_cpu = rpu_to_cpu_zerocopy(self);
  auto b_cpu = rpu_to_cpu_zerocopy(mat2);
  // 预分配输出: [B, M, N] = [B, M, K] @ [B, K, N]
  auto result = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
  auto c_cpu = rpu_to_cpu_zerocopy(result);
  at::bmm_out(c_cpu, a_cpu, b_cpu);
  rpu_ddr_flush_force(result.data_ptr());
  return result;
}

at::Tensor rpu_softmax(const at::Tensor &self, int64_t dim,
                       c10::optional<at::ScalarType> dtype_opt) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "rpu_softmax: tensor must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "rpu_softmax: tensor must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME

  // The native kernel is a narrow [1,N,C] FP16 fast path. It ignores B, uses
  // 16-element DMA blocks, and allocates both input and output in core-0 SPM;
  // route every shape outside that proven envelope through the CPU fallback.
  const bool is_last_dim = self.dim() > 0
      && (dim == self.dim() - 1 || dim == -1);
  const bool keeps_fp16 = !dtype_opt.has_value()
      || dtype_opt.value() == at::kHalf;
  const bool shape_supported = self.dim() == 3
      && self.size(0) == 1
      && self.size(1) > 0
      && self.size(1) <= UINT16_MAX
      && self.size(2) > 0
      && self.size(2) % 16 == 0
      && self.size(2) <= 2048;
  const uint64_t spm_bytes = shape_supported
      ? static_cast<uint64_t>(self.size(1))
            * static_cast<uint64_t>(self.size(2)) * sizeof(c10::Half) * 2
      : 0;

  if (!is_last_dim || !keeps_fp16 || !shape_supported
      || self.scalar_type() != at::kHalf
      || spm_bytes > SpmAllocator::SPM_PLANNING_BUDGET) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_result = at::softmax(cpu_self, dim, dtype_opt);
    return cpu_result.to(self.device());
  }

  Tensor a_contig = self.contiguous();
  auto batch = a_contig.size(0);
  auto n = a_contig.size(1);
  auto c = a_contig.size(2);
  auto result = at::empty({batch, n, c}, self.options());

  rpu_launch_softmax_c16_kernel(a_contig, result);
  return result;
}

at::Tensor rpu_bmm(const at::Tensor &self, const at::Tensor &mat2) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "self must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "self must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME
  TORCH_CHECK(mat2.device().type() == c10::DeviceType::PrivateUse1,
#if defined(RHINOFORGE_QWEN4_RUNTIME)
              "mat2 must be on rpu");
#else // RHINOFORGE_QWEN4_RUNTIME
              "mat2 must be on device");
#endif // RHINOFORGE_QWEN4_RUNTIME
  TORCH_CHECK(self.dim() == 3 && mat2.dim() == 3,
              "rpu_bmm: bmm expects 3D tensors");
  TORCH_CHECK(self.options().dtype() == at::kHalf,
              "rpu_bmm: only half supported");

  Tensor a_contig = self.contiguous();
  Tensor b_contig = mat2.contiguous();

  auto batch = a_contig.size(0);
  auto m = a_contig.size(1);
  auto k = a_contig.size(2);
  auto n = b_contig.size(2);
  TORCH_CHECK(k == b_contig.size(1), "matmul dim mismatch");

  auto result = at::empty({batch, m, n}, self.options());
  c10::Half *out = result.data_ptr<c10::Half>();

  rpu_launch_bmm_kernel(a_contig, b_contig, result);

  return result;
}

// Unified-layout SDPA accepts [batch, seq_len, num_heads, head_dim].
// Dimensions 1 and 2 are swapped relative to PyTorch's SDPA layout.
// This eager entry point runs on CPU and preserves attn_mask, dropout_p and
// enable_gqa. Fused decoders use the separate SPM SDPA launcher.
namespace {

// Shared CPU body. `unified` says how to READ the caller's tensors; it is the
// entry point's contract, never a guess about the shapes (see below).
Tensor sdpa_on_cpu(
    const Tensor &query, const Tensor &key, const Tensor &value,
    const optional<Tensor> &attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale, bool enable_gqa, bool unified
) {
  auto to_cpu_f32 = [](const Tensor &t) {
    return rpu_to_cpu_zerocopy(t).to(at::kFloat);
  };

  c10::optional<at::Tensor> mask_cpu;
  if (attn_mask.has_value() && attn_mask->defined()) {
    mask_cpu = to_cpu_f32(*attn_mask);
  }

  if (!unified) {
    auto out_cpu = at::scaled_dot_product_attention(
        to_cpu_f32(query), to_cpu_f32(key), to_cpu_f32(value), mask_cpu,
        dropout_p, is_causal, scale, enable_gqa);
    return out_cpu.to(query.scalar_type()).to(query.device());
  }

  // Unified [batch, seq, heads, dim] -> PyTorch [batch, heads, seq, dim].
  auto out_cpu = at::scaled_dot_product_attention(
      to_cpu_f32(query).transpose(1, 2).contiguous(),
      to_cpu_f32(key).transpose(1, 2).contiguous(),
      to_cpu_f32(value).transpose(1, 2).contiguous(),
      mask_cpu, dropout_p, is_causal, scale, enable_gqa);

  return out_cpu.transpose(1, 2).contiguous()
      .to(query.scalar_type()).to(query.device());
}

}  // namespace

// aten::scaled_dot_product_attention always uses PyTorch's
// [batch, heads, seq, dim] layout. Keep it separate from the unified-layout
// entry point: dimensions cannot be inferred from head_dim without ambiguity.
// See tests/ops/test_sdpa_entry_point_layouts.py.
Tensor rpu_scaled_dot_product_attention(
    const Tensor &query, const Tensor &key, const Tensor &value,
    const optional<Tensor> &attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale,
    bool enable_gqa
) {
  return sdpa_on_cpu(query, key, value, attn_mask, dropout_p, is_causal, scale,
                     enable_gqa, /*unified=*/false);
}

Tensor rpu_scaled_dot_product_attention_unified(
    const Tensor &query, const Tensor &key, const Tensor &value,
    const optional<Tensor> &attn_mask, double dropout_p, bool is_causal,
    std::optional<double> scale,
    bool enable_gqa
) {
  TORCH_CHECK(query.dim() == 4,
              "rpu_scaled_dot_product_attention_unified expects 4D input "
              "[batch, seq_len, heads, head_dim], got ", query.dim(), "D");

  // Unified layout, unconditionally — it is this op's name and its contract.
  // The old head_dim==128 sniff also broke this direction: a genuine unified
  // caller with head_dim 64 (Llama-3.2-1B geometry) was read as PyTorch layout.
  return sdpa_on_cpu(query, key, value, attn_mask, dropout_p, is_causal, scale,
                     enable_gqa, /*unified=*/true);
}

Tensor rpu_layernorm(const at::Tensor &input, c10::IntArrayRef normalized_shape,
                     const c10::optional<at::Tensor> &weight, // gamma
                     const c10::optional<at::Tensor> &bias,   // beta
                     double eps, bool cudnn_enable = false) {
  // auto rpu_w = weight.value_or(at::ones(normalized_shape, input.options()));

  // auto rpu_b = bias.value_or(at::zeros(normalized_shape, input.options()));

  auto rpu_w = weight.value();

  auto rpu_b = bias.value();

  auto result =
      rpu_empty_strided(input.sizes(), input.strides(), input.scalar_type(),
                        input.layout(), input.device(), false);
  rpu_launch_layernorm_kernel(input, result, normalized_shape, rpu_w, rpu_b,
                              eps);
  return result;
}

// 零拷贝优化
Tensor rpu_dropout(const Tensor &input, double p, bool training) {
  if (input.device().type() != at::DeviceType::PrivateUse1) {
    return at::native::dropout(input, p, training);
  }

  // 如果不是训练模式或 p=0，直接返回输入的副本
  if (!training || p == 0) {
    return input.clone();
  }

  auto cpu_in = rpu_to_cpu_zerocopy(input);
  // dropout 会创建新的 tensor，无法预分配
  auto cpu_out = at::native::dropout(cpu_in, p, training);
  return cpu_out.to(input.device());
}

std::vector<at::Tensor> rpu_broadcast(c10::ArrayRef<at::Tensor> tensors) {
    if (tensors.size() < 2) {
        throw std::runtime_error("Need at least 2 tensors to broadcast");
    }

    // 1️⃣ 计算最终 broadcast shape
    std::vector<int64_t> out_shape(tensors[0].sizes().begin(), tensors[0].sizes().end());
    for (size_t i = 1; i < tensors.size(); ++i) {
        const auto& sizes = tensors[i].sizes();
        size_t ndim = std::max(out_shape.size(), sizes.size());
        std::vector<int64_t> new_shape(ndim);

        for (size_t d = 0; d < ndim; ++d) {
            int64_t dim1 = (d < ndim - out_shape.size()) ? 1 : out_shape[d - (ndim - out_shape.size())];
            int64_t dim2 = (d < ndim - sizes.size()) ? 1 : sizes[d - (ndim - sizes.size())];
            if (dim1 != dim2 && dim1 != 1 && dim2 != 1)
                throw std::runtime_error("Shapes cannot be broadcasted at dim " + std::to_string(d));
            new_shape[d] = std::max(dim1, dim2);
        }
        out_shape = std::move(new_shape);
    }

    // 2️⃣ 对每个 tensor 做 expand（view，无拷贝）
    std::vector<at::Tensor> result;
    result.reserve(tensors.size());
    for (const auto& t : tensors) {
        // 如果已经 match out_shape，就直接复用 tensor
        if (t.sizes() == out_shape) {
            result.push_back(t);
        } else {
            // 调用 rpu_expand 或 at::Tensor::expand
            result.push_back(t.expand(out_shape));
        }
    }

    return result;
}

// Tensor rpu_linear(const Tensor &input, const Tensor &weight,
//                   const c10::optional<Tensor> &bias_opt) {
//   // // fallback 到 CPU
//   // auto cpu_input = input.to(at::kCPU);
//   // auto cpu_weight = weight.to(at::kCPU);
//   // Tensor cpu_bias;
//   // if (bias_opt.has_value()) {
//   //   cpu_bias = bias_opt->to(at::kCPU);
//   // }

//   // Tensor out_cpu;
//   // if (bias_opt.has_value()) {
//   //   out_cpu = at::linear(cpu_input, cpu_weight, cpu_bias);
//   // } else {
//   //   out_cpu = at::linear(cpu_input, cpu_weight, Tensor());
//   // }

//   // // 返回到原设备
//   // return out_cpu.to(input.device());

//   TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1,
//               "input must be on device");
//   TORCH_CHECK(weight.device().type() == c10::DeviceType::PrivateUse1,
//               "weight must be on device");
//   TORCH_CHECK(input.options().dtype() == at::kHalf,
//               "rpu_linear: only half supported");
//   std::cout << input.sizes() << std::endl;
//   std::cout << weight.sizes() << std::endl;
//   Tensor input_contig = input.contiguous();
//   // auto weightT = rpu_transpose(weight, 1, 0);
//   // // Tensor weight_contig = weightT.contiguous().to(at::kCPU).unsqueeze(0).to(input.device());
//   // Tensor weight_contig = weightT.contiguous();

//   int64_t m = 1;
//   for (size_t i = 0; i + 1 < input_contig.dim(); ++i) {
//     m *= input_contig.size(i);
//   }
//   auto n = weight.size(0);
//   auto k = weight.size(1);

//   bool has_bias = false;
//   Tensor bias;
//   if (bias_opt.has_value()) {
//     has_bias = true;
//     bias = bias_opt.value();
//   }

//   auto result = at::empty({m, n}, input.options());
//   rpu_launch_linear_kernel(input, weight, result, bias, has_bias);
//   return result;
//   // auto bmm_res = at::empty({1, input.size(1), weight.size(0)}, input.options());

//   // bmm_res = rpu_bmm(input_contig, weight_contig);
//   // std::cout << bmm_res.to(at::kCPU)
//   //         .reshape({input.size(1), weight.size(0)})
//   //         .to(input.device()).sizes() << std::endl;
//   // std::cout << bias.to(at::kCPU).reshape({1, weight.size(0)}).to(input.device()).sizes() << std::endl;
//   // auto result =
//   //     bmm_res.to(at::kCPU)
//   //         .reshape({input.size(1), weight.size(0)})
//   //          +
//   //     broadcast_to(bias.to(at::kCPU).reshape({1, weight.size(0)}), {input.size(1), weight.size(0)});
//   // result = result.to(input.device());
//   // const c10::Scalar alpha = 1.0;
//   // auto result = at::empty({bias.size(0)}, input.options());
//   // auto bias_broadcast = at::
//   // result = rpu_add(bmm_res, bias, alpha);
//   // bool has_bias = false;
//   // if (bias_opt.has_value()) {
//   //   has_bias = true;
//   //   bias = bias_opt.value();
//   // }

//   // int64_t m = 1;
//   // for (size_t i = 0; i + 1 < input_contig.dim(); ++i) {
//   //   m *= input_contig.size(i);
//   // }
//   // auto m = input.size(0);
//   // auto n = weight.size(0) * weight.size(3);
//   // auto result = at::empty({m, n}, input.options());
//   // rpu_launch_linear_kernel(input, weight, result, bias, has_bias);
//   // return result;
// }
#if defined(RHINOFORGE_QWEN4_RUNTIME)

namespace {

struct PrecarvedSlot {
  at::DataPtr pending;
  size_t expected_bytes{0};
  bool active{false};
};

thread_local PrecarvedSlot g_precarved_slot;

struct PrecarvedRpuAllocator final : public c10::Allocator {
  at::DataPtr allocate(size_t nbytes) override {
    if (g_precarved_slot.active) {
      TORCH_CHECK(
          nbytes == g_precarved_slot.expected_bytes,
          "PrecarvedRpuAllocator: expected ",
          g_precarved_slot.expected_bytes,
          " bytes, got ",
          nbytes);
      g_precarved_slot.active = false;
      g_precarved_slot.expected_bytes = 0;
      return std::move(g_precarved_slot.pending);
    }
    return c10::GetAllocator(c10::DeviceType::PrivateUse1)->allocate(nbytes);
  }
  void copy_data(void* dest, const void* src, std::size_t count) const override {
    std::memcpy(dest, src, count);
  }
};

c10::Allocator* precarved_rpu_allocator() {
  static auto* const allocator = new PrecarvedRpuAllocator();
  return allocator;
}

struct ScopedPrecarvedSlot {
  ScopedPrecarvedSlot(at::DataPtr&& dp, size_t nbytes) {
    g_precarved_slot.pending = std::move(dp);
    g_precarved_slot.expected_bytes = nbytes;
    g_precarved_slot.active = true;
  }
  ~ScopedPrecarvedSlot() {
    g_precarved_slot.pending = at::DataPtr{};
    g_precarved_slot.expected_bytes = 0;
    g_precarved_slot.active = false;
  }
};

struct ScopedReadOnlyFd {
  int fd{-1};
  explicit ScopedReadOnlyFd(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    TORCH_CHECK(
        fd >= 0,
        "load_rpubin_tensors: failed to open '",
        path,
        "': ",
        std::strerror(errno));
  }
  ~ScopedReadOnlyFd() {
    if (fd >= 0) {
      ::close(fd);
    }
  }
  ScopedReadOnlyFd(const ScopedReadOnlyFd&) = delete;
  ScopedReadOnlyFd& operator=(const ScopedReadOnlyFd&) = delete;
};

struct RpubinIoSlice {
  uint8_t* dst{nullptr};
  uint64_t file_offset{0};
  size_t nbytes{0};
  size_t zero_tail_bytes{0};
};

void pread_exact(int fd, uint8_t* dst, size_t nbytes, uint64_t file_offset) {
  size_t done = 0;
  while (done < nbytes) {
    const size_t chunk = std::min<size_t>(nbytes - done, 1ULL << 26);
    const ssize_t rc = ::pread(
        fd,
        dst + done,
        chunk,
        static_cast<off_t>(file_offset + done));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      TORCH_CHECK(
          false,
          "load_rpubin_tensors: pread failed at offset ",
          file_offset + done,
          ": ",
          std::strerror(errno));
    }
    TORCH_CHECK(
        rc > 0,
        "load_rpubin_tensors: unexpected EOF at offset ",
        file_offset + done,
        " while reading ",
        nbytes,
        " bytes");
    done += static_cast<size_t>(rc);
  }
}

bool parse_rpubin_segment_mode(const std::string& override_mode) {
  TORCH_CHECK(
      override_mode.empty() || override_mode == "segment" ||
          override_mode == "per_tensor",
      "load_rpubin_tensors: loader_mode must be 'segment' or 'per_tensor', got '",
      override_mode,
      "'");
  return override_mode != "per_tensor";
}

void caching_rpubin_deleter(void* ptr) {
  rpu::RPUCachingAllocator::get().free(ptr);
}

}  // namespace

RpubinLoadResult rpu_load_rpubin_tensors(
    const std::string& path,
    const std::vector<RpubinStorageSpec>& storages,
    const std::vector<RpubinTensorSpec>& tensors,
    int64_t max_segment_bytes,
    int64_t requested_threads,
    const std::string& loader_mode_override) {
  TORCH_CHECK(
      rpu_device_nodes_accessible(),
      "RPU device is unavailable to this process: require read/write access "
      "to /dev/rpu and /dev/mem");
  TORCH_CHECK(
      max_segment_bytes >= 0,
      "load_rpubin_tensors: max_segment_bytes must be >= 0, got ",
      max_segment_bytes);
  TORCH_CHECK(
      requested_threads >= 0,
      "load_rpubin_tensors: requested_threads must be >= 0, got ",
      requested_threads);

  const bool want_segment = parse_rpubin_segment_mode(loader_mode_override);
  ScopedReadOnlyFd file(path);
  struct stat st {};
  TORCH_CHECK(
      ::fstat(file.fd, &st) == 0,
      "load_rpubin_tensors: fstat failed for '",
      path,
      "': ",
      std::strerror(errno));
  TORCH_CHECK(
      S_ISREG(st.st_mode) && st.st_size >= 0,
      "load_rpubin_tensors: '",
      path,
      "' must be a regular file");
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);

  const size_t num_storages = storages.size();
  const size_t num_tensors = tensors.size();
  std::vector<size_t> orig_sizes(num_storages, 0);
  std::vector<size_t> storage_ref_counts(num_storages, 0);
  std::vector<int64_t> direct_single_tensor(num_storages, -1);
  size_t total_payload_bytes = 0;

  for (size_t g = 0; g < num_storages; ++g) {
    const auto& s = storages[g];
    const size_t itemsize = c10::elementSize(s.base_dtype);
    TORCH_CHECK(itemsize > 0, "load_rpubin_tensors: invalid storage base_dtype");
    TORCH_CHECK(
        s.file_offset <= file_size && s.nbytes <= file_size - s.file_offset,
        "load_rpubin_tensors: storage ",
        g,
        " range [",
        s.file_offset,
        ", +",
        s.nbytes,
        ") exceeds file size ",
        file_size);
    TORCH_CHECK(
        s.nbytes % itemsize == 0,
        "load_rpubin_tensors: storage ",
        g,
        " byte size ",
        s.nbytes,
        " is not divisible by dtype itemsize ",
        itemsize);
    TORCH_CHECK(
        s.nbytes <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()) &&
            s.nbytes / itemsize <=
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        "load_rpubin_tensors: storage ",
        g,
        " size overflows host limits");
    orig_sizes[g] = static_cast<size_t>(s.nbytes);
    TORCH_CHECK(
        total_payload_bytes <= std::numeric_limits<size_t>::max() - orig_sizes[g],
        "load_rpubin_tensors: total payload size overflows");
    total_payload_bytes += orig_sizes[g];
  }

  std::vector<size_t> tensor_required_bytes(num_tensors, 0);
  for (size_t t = 0; t < num_tensors; ++t) {
    const auto& spec = tensors[t];
    TORCH_CHECK(
        spec.storage_index >= 0 &&
            static_cast<size_t>(spec.storage_index) < num_storages,
        "load_rpubin_tensors: tensor ",
        t,
        " references invalid storage_index ",
        spec.storage_index);
    const size_t g = static_cast<size_t>(spec.storage_index);
    TORCH_CHECK(
        spec.sizes.size() == spec.strides.size(),
        "load_rpubin_tensors: tensor ",
        t,
        " sizes/strides rank mismatch");
    TORCH_CHECK(
        spec.storage_offset >= 0,
        "load_rpubin_tensors: tensor ",
        t,
        " has negative storage_offset ",
        spec.storage_offset);
    for (size_t d = 0; d < spec.sizes.size(); ++d) {
      TORCH_CHECK(
          spec.sizes[d] >= 0 && spec.strides[d] >= 0,
          "load_rpubin_tensors: tensor ",
          t,
          " has negative size or stride at dim ",
          d);
    }
    TORCH_CHECK(
        spec.dtype == storages[g].base_dtype,
        "load_rpubin_tensors: tensor ",
        t,
        " dtype ",
        spec.dtype,
        " mismatches storage base_dtype ",
        storages[g].base_dtype);
    const size_t itemsize = c10::elementSize(spec.dtype);
    const size_t req_bytes = at::detail::computeStorageNbytes(
        spec.sizes,
        spec.strides,
        itemsize,
        static_cast<size_t>(spec.storage_offset));
    TORCH_CHECK(
        req_bytes <= orig_sizes[g],
        "load_rpubin_tensors: tensor ",
        t,
        " requires ",
        req_bytes,
        " bytes, exceeding storage ",
        g,
        " capacity ",
        orig_sizes[g]);
    tensor_required_bytes[t] = req_bytes;
    storage_ref_counts[g] += 1;
    direct_single_tensor[g] = static_cast<int64_t>(t);
  }

  for (size_t g = 0; g < num_storages; ++g) {
    if (storage_ref_counts[g] != 1) {
      direct_single_tensor[g] = -1;
      continue;
    }
    const size_t t = static_cast<size_t>(direct_single_tensor[g]);
    if (tensors[t].storage_offset != 0 ||
        tensor_required_bytes[t] != orig_sizes[g]) {
      direct_single_tensor[g] = -1;
    }
  }

  bool use_segment = false;
  if (want_segment && total_payload_bytes > 0) {
    const auto claim = g_rpu_tensor_allocator_policy.claim(true);
    if (claim != RpuTensorAllocatorPolicy::ClaimResult::kConflict) {
      use_segment = true;
    }
  }

  constexpr c10::DispatchKeySet privateuse1_ks(c10::DispatchKey::PrivateUse1);
  const at::Device rpu_device(c10::DeviceType::PrivateUse1, 0);
  rpu::SegmentBatchReservation reservation;
  std::vector<at::Tensor> out_tensors(num_tensors);
  std::vector<uint8_t*> dst_ptrs(num_storages, nullptr);

  if (use_segment) {
    const size_t seg_cap = max_segment_bytes > 0
        ? static_cast<size_t>(max_segment_bytes)
        : rpu::kDefaultSnapshotSegmentBytes;
    auto try_reserve = [&]() -> bool {
      return rpu_tensor_ddr_lifecycle().run_allocation([&]() -> bool {
        return rpu::RPUCachingAllocator::get().allocate_segment_batch(
            orig_sizes, seg_cap, &reservation);
      });
    };
    bool reserved = false;
    try {
      reserved = try_reserve();
    } catch (const std::bad_alloc&) {
      if (!rpu_graph_async_end_pending()) {
        throw;
      }
    }
    if (!reserved && rpu_graph_async_end_pending()) {
      rpu_graph_async_end_wait("rpubin_segment_retry");
      reserved = try_reserve();
    }
    if (!reserved) {
      use_segment = false;
    } else {
      // Transfer ownership immediately into RAII DataPtrs before building
      // TensorImpl/StorageImpl wrappers so any exception releases all blocks.
      std::vector<at::DataPtr> owned_ptrs;
      owned_ptrs.reserve(num_storages);
      for (size_t g = 0; g < num_storages; ++g) {
        void* ptr = reservation.ptrs[g];
        dst_ptrs[g] = static_cast<uint8_t*>(ptr);
        if (ptr != nullptr) {
          owned_ptrs.emplace_back(
              ptr, ptr, &caching_rpubin_deleter, rpu_device);
        } else {
          owned_ptrs.emplace_back(nullptr, nullptr, nullptr, rpu_device);
        }
      }
      std::vector<at::Tensor> shared_bases(num_storages);
      for (size_t g = 0; g < num_storages; ++g) {
        if (orig_sizes[g] == 0) {
          const size_t itemsize = c10::elementSize(storages[g].base_dtype);
          shared_bases[g] = rpu_empty(
              {static_cast<int64_t>(orig_sizes[g] / itemsize)},
              storages[g].base_dtype,
              std::nullopt,
              std::nullopt,
              std::nullopt,
              std::nullopt);
          continue;
        }
        if (direct_single_tensor[g] >= 0) {
          const size_t t = static_cast<size_t>(direct_single_tensor[g]);
          ScopedPrecarvedSlot guard(std::move(owned_ptrs[g]), orig_sizes[g]);
          out_tensors[t] = at::Tensor(at::detail::empty_strided_generic(
              tensors[t].sizes,
              tensors[t].strides,
              precarved_rpu_allocator(),
              privateuse1_ks,
              tensors[t].dtype));
        } else {
          const size_t itemsize = c10::elementSize(storages[g].base_dtype);
          const int64_t elems = static_cast<int64_t>(orig_sizes[g] / itemsize);
          ScopedPrecarvedSlot guard(std::move(owned_ptrs[g]), orig_sizes[g]);
          shared_bases[g] = at::Tensor(at::detail::empty_strided_generic(
              {elems},
              {1},
              precarved_rpu_allocator(),
              privateuse1_ks,
              storages[g].base_dtype));
        }
      }
      for (size_t t = 0; t < num_tensors; ++t) {
        const size_t g = static_cast<size_t>(tensors[t].storage_index);
        if (orig_sizes[g] > 0 && direct_single_tensor[g] == static_cast<int64_t>(t)) {
          continue;
        }
        out_tensors[t] = at::native::as_strided_tensorimpl(
            shared_bases[g],
            tensors[t].sizes,
            tensors[t].strides,
            tensors[t].storage_offset);
      }
    }
  }

  if (!use_segment) {
    std::vector<at::Tensor> shared_bases(num_storages);
    for (size_t g = 0; g < num_storages; ++g) {
      if (direct_single_tensor[g] >= 0) {
        const size_t t = static_cast<size_t>(direct_single_tensor[g]);
        out_tensors[t] = rpu_empty_strided(
            tensors[t].sizes,
            tensors[t].strides,
            tensors[t].dtype,
            std::nullopt,
            std::nullopt,
            std::nullopt);
        dst_ptrs[g] = static_cast<uint8_t*>(out_tensors[t].data_ptr());
      } else {
        const size_t itemsize = c10::elementSize(storages[g].base_dtype);
        const int64_t elems = static_cast<int64_t>(orig_sizes[g] / itemsize);
        shared_bases[g] = rpu_empty(
            {elems},
            storages[g].base_dtype,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt);
        dst_ptrs[g] = static_cast<uint8_t*>(shared_bases[g].data_ptr());
      }
    }
    for (size_t t = 0; t < num_tensors; ++t) {
      const size_t g = static_cast<size_t>(tensors[t].storage_index);
      if (direct_single_tensor[g] == static_cast<int64_t>(t)) {
        continue;
      }
      out_tensors[t] = at::native::as_strided_tensorimpl(
          shared_bases[g],
          tensors[t].sizes,
          tensors[t].strides,
          tensors[t].storage_offset);
    }
  }

  constexpr size_t kIoSliceBytes = 4ULL * 1024 * 1024;
  std::vector<RpubinIoSlice> io_slices;
  io_slices.reserve(num_storages + total_payload_bytes / kIoSliceBytes);
  for (size_t g = 0; g < num_storages; ++g) {
    const size_t nbytes = orig_sizes[g];
    if (nbytes == 0) {
      continue;
    }
    uint8_t* base = dst_ptrs[g];
    TORCH_CHECK(base != nullptr, "load_rpubin_tensors: null destination pointer");
    size_t zero_tail = 0;
    if (use_segment) {
      const size_t rounded = ((nbytes + rpu::kMinBlockSize - 1) / rpu::kMinBlockSize) *
          rpu::kMinBlockSize;
      zero_tail = rounded - nbytes;
    }
    size_t offset_in_storage = 0;
    while (offset_in_storage < nbytes) {
      const size_t chunk = std::min<size_t>(kIoSliceBytes, nbytes - offset_in_storage);
      const bool is_last = (offset_in_storage + chunk == nbytes);
      io_slices.push_back(RpubinIoSlice{
          base + offset_in_storage,
          storages[g].file_offset + offset_in_storage,
          chunk,
          is_last ? zero_tail : 0,
      });
      offset_in_storage += chunk;
    }
  }

  const int io_threads = rpu::resolve_rpubin_io_threads(
      requested_threads, total_payload_bytes, /*online_cpus=*/0);

  auto run_io_and_flush = [&]() {
    rpu_workers::parallel_steps(
        io_slices.size(),
        io_threads,
        [&](size_t idx) {
          const auto& s = io_slices[idx];
          pread_exact(file.fd, s.dst, s.nbytes, s.file_offset);
          if (s.zero_tail_bytes > 0) {
            std::memset(s.dst + s.nbytes, 0, s.zero_tail_bytes);
          }
        });

    if (use_segment) {
      for (const auto& seg : reservation.segments) {
        if (seg.used_bytes > 0) {
          rpu_ddr_flush_force_sized(seg.cpu_base, seg.used_bytes);
        }
      }
    } else {
      for (size_t g = 0; g < num_storages; ++g) {
        if (orig_sizes[g] > 0) {
          rpu_ddr_flush_force_sized(dst_ptrs[g], orig_sizes[g]);
        }
      }
    }
  };

  if (Py_IsInitialized() && PyGILState_Check()) {
    pybind11::gil_scoped_release release;
    run_io_and_flush();
  } else {
    run_io_and_flush();
  }

  RpubinLoadResult result;
  result.tensors = std::move(out_tensors);
  result.active_loader = use_segment ? "segment" : "per_tensor";
  result.io_threads = io_threads;
  result.segment_count = use_segment
      ? static_cast<int64_t>(reservation.segments.size())
      : 0;
  return result;
}
#endif // RHINOFORGE_QWEN4_RUNTIME
