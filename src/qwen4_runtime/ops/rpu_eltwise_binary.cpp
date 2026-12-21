// rpu_eltwise_binary.cpp - Elementwise binary operations for RPU backend
#include "rhino_launch_buffer.h"
#include "rhino_launch_queue.h"


#include "rpu_ops.h"
#include "rpu_spm_allocator.h" // for SPM_ALLOC (bx1xc isolated test)
#include <c10/util/Half.h>
#include <stdlib.h> // for uint16_t, setenv, unsetenv
#include <string.h> // for memcpy
#include <string>   // for string
#include <vector>   // for vector
#include <utility>

using namespace ::rhino_lkn;
using namespace at;

// ===== Legacy profiling variables for SPM version (deprecated) =====
static thread_local int sameshape_spm_call_count = 0;
static thread_local double sameshape_spm_total_preprocess_time = 0;
static thread_local double sameshape_spm_total_copy_to_time = 0;
static thread_local double sameshape_spm_total_set_regs_time = 0;
static thread_local double sameshape_spm_total_kernel_time = 0;
static thread_local double sameshape_spm_total_copy_back_time = 0;

// ======================== Common Binary Op Wrapper ========================

// 统一的二元操作实现
// out_opt: nullptr = 分配新 tensor, 非 nullptr = inplace 模式使用该 tensor 作为输出
// is_commutative: 仅非 inplace 模式需要，用于处理 Nx1 op NxC 等情况
// Dispatch overhead profiling
static thread_local int dispatch_profile_count = 0;
static thread_local double dispatch_total_entry_to_kernel = 0;

// Can the DDR broadcast kernel actually address this (N, C)? Defined next to
// the launchers, from the same geometry helper they use. False means the fast
// path would compute the WRONG rows, so binary_op_impl must demote the pattern
// and let the sameshape kernel materialise the broadcast instead.
static bool eltwise_1xC_NxC_ddr_launchable(int64_t n, int64_t c);
static bool eltwise_Nx1_NxC_ddr_launchable(int64_t n, int64_t c);

static at::Tensor binary_op_impl(
    const at::Tensor &a,
    const at::Tensor &b,
    const c10::Scalar &alpha,
    ValuOpType op_type,
    bool is_commutative,
    at::Tensor* out_opt) {

#if RPU_PROFILE_ENABLED
  auto entry_time = std::chrono::high_resolution_clock::now();
#endif

  const bool inplace = (out_opt != nullptr);

  TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1,
              "binary_op: a not on RPU");

  // 1. 非 Half dtype: fallback to CPU (零拷贝)
  // Note: must handle broadcast correctly — a and b may have different shapes
  // (e.g. [B,1,N] * [B,N,1] -> [B,N,N]), so we cannot use at::*_out with
  // at::empty_like(a) which would allocate wrong shape and trigger resize error.
  //
  // The gate is the PROMOTED type, not a's type. Testing only `a` made the op
  // dtype-ORDER-dependent and silently wrong: with fp16 `a` and fp32 `b` this
  // fell through to step 3, which does `b.to(a.scalar_type())` — downcasting
  // the fp32 operand and returning fp16, where PyTorch promotion says fp32.
  // Measured on the dev host, [1024] * [1,128,1024]: `w_fp16 * x_fp32` gave
  // cos 0.705944 / max_abs 9.51, while the SAME product written the other way
  // round (`x_fp32 * w_fp16`, where `a` is fp32 so step 1 caught it) gave
  // cos 1.000010. at::result_type keeps the fast path for Half op Half and for
  // step 2's 0-dim/scalar operands, which do not promote. In-place keeps a's
  // dtype by definition (`a *= b` stays fp16), so it still gates on `a`.
  //
  // BOTH conditions are load-bearing. The promoted type alone is not enough:
  // result_type(int8, half) and result_type(bool, half) are both HALF, so an
  // integer or bool `a` passed the gate, step 3 then did `b.to(a.scalar_type())`
  // and the launcher's `input_a.data_ptr<c10::Half>()` threw
  // "expected scalar type Half but found Char" on what used to be a CPU
  // fallback — reachable from a W8A16 int8 weight that stays on device, or any
  // bool mask on the left. `a` must itself be fp16 for the device path, which
  // was the original gate; the promoted type is the extra condition the
  // ordering fix added, not a replacement for it.
  // Gate: tests/ops/test_eltwise_dtype_promotion.py.
  const auto gate_dtype = inplace ? a.scalar_type() : at::result_type(a, b);
  if (gate_dtype != at::kHalf || a.scalar_type() != at::kHalf) {
    auto a_cpu = rpu_to_cpu_zerocopy(a);
    auto b_cpu = (b.device().type() == c10::DeviceType::PrivateUse1)
                 ? rpu_to_cpu_zerocopy(b) : b;

    if (inplace) {
      switch (op_type) {
        case ValuOpType::ADD: a_cpu.add_(b_cpu, alpha); break;
        case ValuOpType::MUL: a_cpu.mul_(b_cpu); break;
        case ValuOpType::SUB: a_cpu.sub_(b_cpu, alpha); break;
        case ValuOpType::DIV: a_cpu.div_(b_cpu); break;
        default: TORCH_CHECK(false, "Unsupported op type");
      }
      return *out_opt;
    } else {
      // Use non-out variants to let CPU handle broadcast shape inference
      at::Tensor cpu_result;
      switch (op_type) {
        case ValuOpType::ADD: cpu_result = at::add(a_cpu, b_cpu, alpha); break;
        case ValuOpType::MUL: cpu_result = at::mul(a_cpu, b_cpu); break;
        case ValuOpType::SUB: cpu_result = at::sub(a_cpu, b_cpu, alpha); break;
        case ValuOpType::DIV: cpu_result = at::div(a_cpu, b_cpu); break;
        default: TORCH_CHECK(false, "Unsupported op type");
      }
      return cpu_result.to(a.device());
    }
  }

  // 2. Scalar tensor 优化: 直接提取值避免 _to_copy 开销
  if (b.dim() == 0 || b.numel() == 1) {
    auto a_contig = a.contiguous();
    at::Tensor result = inplace ? *out_opt
                                : rpu_empty_strided(a_contig.sizes(),
                                                    compute_contiguous_strides(a_contig.sizes()),
                                                    a_contig.scalar_type(),
                                                    a_contig.layout(), a_contig.device(), false);
    const c10::Half scalar_val = c10::Half(static_cast<float>(b.item<double>()));
    const c10::Half alpha_f = (op_type == ValuOpType::ADD || op_type == ValuOpType::SUB)
                              ? alpha.to<c10::Half>() : c10::Half(1.0f);
    rpu_launch_eltwise_binary_scalar_kernel(a_contig, scalar_val, alpha_f, result, op_type);
    return result;
  }

  // 3. 非 scalar: 处理设备和 dtype 转换
  Tensor b_rpu = b;
  if (b.device() != a.device()) {
    b_rpu = b.to(a.device());
  }
  if (b_rpu.scalar_type() != a.scalar_type()) {
    b_rpu = b_rpu.to(a.scalar_type());
  }

  // 4. 确保 contiguous (避免 reshape 时的隐式拷贝)
#if RPU_PROFILE_ENABLED
  auto contig_start = std::chrono::high_resolution_clock::now();
#endif

  Tensor a_contig = a.is_contiguous() ? a : a.contiguous();
  Tensor b_contig = b_rpu.is_contiguous() ? b_rpu : b_rpu.contiguous();

#if RPU_PROFILE_ENABLED
  double early_contig_ms = PROFILE_ELAPSED_MS(contig_start);
  static thread_local int contig_copy_count = 0;
  static thread_local double total_contig_ms = 0;
  if (!a.is_contiguous() || !b_rpu.is_contiguous()) {
    contig_copy_count++;
    total_contig_ms += early_contig_ms;
    if (contig_copy_count <= 3 || contig_copy_count % 100 == 0) {
      std::cout << "[EARLY_CONTIG #" << contig_copy_count << "] "
                << "a_contig=" << a.is_contiguous() << " b_contig=" << b_rpu.is_contiguous()
                << " time=" << early_contig_ms << "ms avg=" << total_contig_ms/contig_copy_count << "ms"
                << std::endl;
    }
  }
#endif

  const c10::Half alpha_f = (op_type == ValuOpType::ADD || op_type == ValuOpType::SUB)
                            ? alpha.to<c10::Half>() : c10::Half(1.0f);

  // 5. Broadcast pattern matching (分两阶段：先检测 pattern，再执行 kernel)
  // 使用 a_contig 和 b_contig 替代 a 和 b_rpu
  // 支持的 pattern:
  //   - PATTERN_1xC_NxC: a 的非最后维全为 1，最后维相同
  //   - PATTERN_NxC_1xC: b 的非最后维全为 1，最后维相同
  //   - PATTERN_Nx1_NxC: 非最后维相同，a 的最后维为 1
  //   - PATTERN_NxC_Nx1: 非最后维相同，b 的最后维为 1
  enum class BroadcastPattern {
    NONE,           // 无法匹配，fallback 到 sameshape
    SAMESHAPE,      // 形状完全相同
    PATTERN_1xC_NxC,
    PATTERN_NxC_1xC,
    PATTERN_Nx1_NxC,
    PATTERN_NxC_Nx1
  };

  BroadcastPattern pattern = BroadcastPattern::NONE;
  int64_t N_a = 0, N_b = 0, C = 0;
  std::vector<int64_t> out_sizes;

#if RPU_PROFILE_ENABLED
  auto phase1_start = std::chrono::high_resolution_clock::now();
  double entry_to_phase1_ms = std::chrono::duration<double, std::milli>(phase1_start - entry_time).count();
#endif

  // ========== Phase 1: Pattern Matching ==========
  // 使用 a_contig 和 b_contig 进行 pattern matching
  {
    // 先检查是否是 sameshape (不需要 broadcast)
    if (a_contig.sizes() == b_contig.sizes()) {
      pattern = BroadcastPattern::SAMESHAPE;
      // sameshape 直接 fallthrough 到后面的 sameshape kernel
    }

    int a_dim = a_contig.dim();
    int b_dim = b_contig.dim();
    int max_dim = std::max(a_dim, b_dim);

    if (pattern == BroadcastPattern::NONE && max_dim >= 1) {
      // 构建对齐后的 sizes（短的在前面补 1）
      std::vector<int64_t> a_aligned(max_dim), b_aligned(max_dim);
      for (int i = 0; i < max_dim; i++) {
        a_aligned[i] = (i < max_dim - a_dim) ? 1 : a_contig.size(i - (max_dim - a_dim));
        b_aligned[i] = (i < max_dim - b_dim) ? 1 : b_contig.size(i - (max_dim - b_dim));
      }

      int64_t a_last = a_aligned[max_dim - 1];
      int64_t b_last = b_aligned[max_dim - 1];

      // 检查 a 的非最后维是否全为 1
      bool a_prefix_all_one = true;
      for (int i = 0; i < max_dim - 1; i++) {
        if (a_aligned[i] != 1) { a_prefix_all_one = false; break; }
      }

      // 检查 b 的非最后维是否全为 1
      bool b_prefix_all_one = true;
      for (int i = 0; i < max_dim - 1; i++) {
        if (b_aligned[i] != 1) { b_prefix_all_one = false; break; }
      }

      // 检查非最后维是否都相同
      bool prefix_same = true;
      for (int i = 0; i < max_dim - 1; i++) {
        if (a_aligned[i] != b_aligned[i]) { prefix_same = false; break; }
      }

      // 计算 N (非最后维的乘积)
      auto compute_N = [&](const std::vector<int64_t>& aligned) {
        int64_t N = 1;
        for (int i = 0; i < max_dim - 1; i++) N *= aligned[i];
        return N;
      };

      // 计算输出 shape
      auto compute_out_sizes = [&]() {
        std::vector<int64_t> sizes(max_dim);
        for (int i = 0; i < max_dim; i++) {
          sizes[i] = std::max(a_aligned[i], b_aligned[i]);
        }
        return sizes;
      };

      // Case 1: 1xC op NxC
      if (a_prefix_all_one && a_last == b_last && !b_prefix_all_one) {
        pattern = BroadcastPattern::PATTERN_1xC_NxC;
        N_a = 1;
        N_b = compute_N(b_aligned);
        C = a_last;
        out_sizes = compute_out_sizes();
      }
      // Case 2: NxC op 1xC
      else if (b_prefix_all_one && a_last == b_last && !a_prefix_all_one) {
        pattern = BroadcastPattern::PATTERN_NxC_1xC;
        N_a = compute_N(a_aligned);
        N_b = 1;
        C = a_last;
        out_sizes = compute_out_sizes();
      }
      // Case 3: Nx1 op NxC
      else if (prefix_same && a_last == 1 && b_last > 1) {
        pattern = BroadcastPattern::PATTERN_Nx1_NxC;
        N_a = compute_N(a_aligned);
        N_b = N_a;
        C = b_last;
        out_sizes = compute_out_sizes();
      }
      // Case 4: NxC op Nx1
      else if (prefix_same && b_last == 1 && a_last > 1) {
        pattern = BroadcastPattern::PATTERN_NxC_Nx1;
        N_a = compute_N(a_aligned);
        N_b = N_a;
        C = a_last;
        out_sizes = compute_out_sizes();
      }
      // Case 5: 单个 broadcast 维度在非最后维
      else {
        int broadcast_dim = -1;
        int broadcast_count = 0;
        for (int i = 0; i < max_dim - 1; i++) {
          if (a_aligned[i] != b_aligned[i]) {
            if (a_aligned[i] != 1 && b_aligned[i] != 1) {
              broadcast_dim = -1;
              break;
            }
            broadcast_dim = i;
            broadcast_count++;
          }
        }

        if (broadcast_count == 1 && broadcast_dim != -1 && a_last == b_last) {
          N_a = 1; N_b = 1; C = 1;
          for (int i = 0; i <= broadcast_dim; i++) {
            N_a *= a_aligned[i];
            N_b *= b_aligned[i];
          }
          for (int i = broadcast_dim + 1; i < max_dim; i++) {
            C *= a_aligned[i];
          }
          out_sizes = compute_out_sizes();

          if (N_a == 1 && N_b > 1) {
            pattern = BroadcastPattern::PATTERN_1xC_NxC;
          } else if (N_a > 1 && N_b == 1) {
            pattern = BroadcastPattern::PATTERN_NxC_1xC;
          }
        }
      }
    }

    // A matched pattern is not automatically a LAUNCHABLE one: the DDR batch
    // kernels cannot address every (N, C) — see the geometry helpers next to
    // the launchers. Demote what they cannot express back to NONE so it falls
    // through to the sameshape kernel below, which materialises the broadcast
    // and is correct for any shape. Silently computing the wrong rows is worse
    // than one extra copy on a path no fused model takes.
    if (pattern != BroadcastPattern::NONE && pattern != BroadcastPattern::SAMESHAPE) {
      const int64_t kern_n = std::max(N_a, N_b);
      const bool launchable =
          (pattern == BroadcastPattern::PATTERN_1xC_NxC ||
           pattern == BroadcastPattern::PATTERN_NxC_1xC)
              ? eltwise_1xC_NxC_ddr_launchable(kern_n, C)
              : eltwise_Nx1_NxC_ddr_launchable(kern_n, C);
      if (!launchable) pattern = BroadcastPattern::NONE;
    }
  }

  // ========== Phase 2: Kernel Dispatch ==========
  // 只有 broadcast pattern 才进入这里，SAMESHAPE 和 NONE 都 fallthrough 到 sameshape kernel
  if (pattern != BroadcastPattern::NONE && pattern != BroadcastPattern::SAMESHAPE) {
#if RPU_PROFILE_ENABLED
    double phase1_ms = PROFILE_ELAPSED_MS(phase1_start);
    auto alloc_start = std::chrono::high_resolution_clock::now();
#endif

    int64_t out_N = std::max(N_a, N_b);

    // 根据 pattern 确定 kernel 参数
    // small_2d: 小的那个 tensor (1xC 或 Nx1)
    // large_2d: 大的那个 tensor (NxC)
    // is_bopa: 是否需要交换操作数顺序 (对于非交换操作如 sub, div)
    at::Tensor small_2d, large_2d;
    bool use_1xC_kernel = false;  // true: 1xC_NxC kernel, false: Nx1_NxC kernel
    bool is_bopa = false;
    const bool alpha_is_one = (alpha.to<double>() == 1.0);

    // 使用 a_contig 和 b_contig - 已经是 contiguous，view 是零拷贝
    switch (pattern) {
      case BroadcastPattern::PATTERN_1xC_NxC:
        small_2d = a_contig.view({1, C});
        large_2d = b_contig.view({N_b, C});
        use_1xC_kernel = true;
        is_bopa = false;  // a op b = small op large
        TORCH_CHECK(!inplace, "inplace 1xC op NxC not supported");
        break;

      case BroadcastPattern::PATTERN_NxC_1xC:
        small_2d = b_contig.view({1, C});
        large_2d = a_contig.view({N_a, C});
        use_1xC_kernel = true;
        // Defect B (2026-08-10): `scale_b` binds alpha to the kernel's SECOND
        // operand, so swapping is only valid when alpha is 1. a + 2.5*b is not
        // b + 2.5*a (measured cos +0.713017 against the correct answer).
        is_bopa = !(is_commutative && alpha_is_one);  // a op b = large op small
        break;

      case BroadcastPattern::PATTERN_Nx1_NxC:
        small_2d = a_contig.view({N_a, 1});
        large_2d = b_contig.view({N_b, C});
        use_1xC_kernel = false;
        is_bopa = false;  // a op b = small op large
        TORCH_CHECK(!inplace, "inplace Nx1 op NxC not supported");
        break;

      case BroadcastPattern::PATTERN_NxC_Nx1:
        small_2d = b_contig.view({N_b, 1});
        large_2d = a_contig.view({N_a, C});
        use_1xC_kernel = false;
        // Defect B (2026-08-10): `scale_b` binds alpha to the kernel's SECOND
        // operand, so swapping is only valid when alpha is 1. a + 2.5*b is not
        // b + 2.5*a (measured cos +0.713017 against the correct answer).
        is_bopa = !(is_commutative && alpha_is_one);  // a op b = large op small
        break;

      default:
        break;
    }

#if RPU_PROFILE_ENABLED
    double reshape_ms = PROFILE_ELAPSED_MS(alloc_start);
    auto real_alloc_start = std::chrono::high_resolution_clock::now();
#endif

    // 分配输出 tensor
    at::Tensor result = inplace ? *out_opt
                                : rpu_empty_strided(out_sizes, compute_contiguous_strides(out_sizes),
                                                    a.scalar_type(), a.layout(), a.device(), false);
    // at::Tensor result_2d = result.reshape({out_N, C});
    at::Tensor result_2d = result;

#if RPU_PROFILE_ENABLED
    double alloc_ms = PROFILE_ELAPSED_MS(real_alloc_start);
    auto kernel_start = std::chrono::high_resolution_clock::now();
#endif

    // 调用对应的 kernel
    if (use_1xC_kernel) {
      rpu_launch_eltwise_binary_1xC_NxC_kernel(small_2d, large_2d, alpha_f, result_2d, op_type, is_bopa);
    } else {
      rpu_launch_eltwise_binary_Nx1_NxC_kernel(small_2d, large_2d, alpha_f, result_2d, op_type, is_bopa);
    }

#if RPU_PROFILE_ENABLED
    double kernel_ms = PROFILE_ELAPSED_MS(kernel_start);
    double total_ms = phase1_ms + alloc_ms + kernel_ms;

    // Build WrapperProfileData
    WrapperProfileData wp;
    wp.preprocess_ms = entry_to_phase1_ms + early_contig_ms + phase1_ms + reshape_ms;
    wp.alloc_ms = alloc_ms;
    wp.contiguous_ms = 0;  // contiguous 已移到 preprocess 阶段
    wp.kernel_ms = kernel_ms;
    wp.total_ms = early_contig_ms + phase1_ms + reshape_ms + alloc_ms + kernel_ms;

    // Get kernel profile data
    const KernelProfileData& kp = g_last_kernel_profile;

    // Use standard profile macro (use 1xC or Nx1 accumulator based on pattern)
    if (use_1xC_kernel) {
      PROFILE_RECORD_AND_PRINT("binary_1xC_NxC", g_profile_binary_1xC_NxC, wp, kp);
    } else {
      PROFILE_RECORD_AND_PRINT("binary_Nx1_NxC", g_profile_binary_Nx1_NxC, wp, kp);
    }
#endif

    return inplace ? *out_opt : result;
  }

  // 6. Sameshape kernel (用于 SAMESHAPE pattern 或无法匹配的 broadcast)
  // 使用已经 contiguous 的 a_contig 和 b_contig
#if RPU_PROFILE_ENABLED
  double phase1_ms = PROFILE_ELAPSED_MS(phase1_start);
  auto preprocess_start = std::chrono::high_resolution_clock::now();
#endif

  Tensor a_final = a_contig;
  Tensor b_final = b_contig;

  if (a_contig.sizes() != b_contig.sizes()) {
    if (inplace) {
      b_final = b_contig.expand(a_contig.sizes());
    } else {
      try {
        auto broadcasted = at::broadcast_tensors({a_contig, b_contig});
        a_final = broadcasted[0];
        b_final = broadcasted[1];
      } catch (...) {
        auto a_cpu = rpu_to_cpu_zerocopy(a_contig);
        auto b_cpu = rpu_to_cpu_zerocopy(b_contig);
        at::Tensor cpu_result;
        switch (op_type) {
          case ValuOpType::ADD: cpu_result = at::add(a_cpu, b_cpu, alpha); break;
          case ValuOpType::MUL: cpu_result = at::mul(a_cpu, b_cpu); break;
          case ValuOpType::SUB: cpu_result = at::sub(a_cpu, b_cpu, alpha); break;
          case ValuOpType::DIV: cpu_result = at::div(a_cpu, b_cpu); break;
          default: cpu_result = at::add(a_cpu, b_cpu);
        }
        return cpu_result.to(a_contig.device());
      }
    }
  }

#if RPU_PROFILE_ENABLED
  double preprocess_ms = PROFILE_ELAPSED_MS(preprocess_start);
  auto alloc_start = std::chrono::high_resolution_clock::now();
#endif

  at::Tensor result = inplace ? *out_opt
                              : rpu_empty_strided(a_final.sizes(),
                                                  c10::contiguous_strides(a_final.sizes()),
                                                  a_contig.scalar_type(), a_contig.layout(), a_contig.device(), false);

#if RPU_PROFILE_ENABLED
  double alloc_ms = PROFILE_ELAPSED_MS(alloc_start);
  auto kernel_start = std::chrono::high_resolution_clock::now();
#endif

  // a_final 和 b_final 可能来自 broadcast_tensors，需要再次确保 contiguous
  auto a_kernel = a_final.is_contiguous() ? a_final : a_final.contiguous();
  auto b_kernel = b_final.is_contiguous() ? b_final : b_final.contiguous();

  rpu_launch_eltwise_binary_sameshape_kernel(a_kernel, b_kernel, alpha_f, result, op_type);

#if RPU_PROFILE_ENABLED
  double kernel_ms = PROFILE_ELAPSED_MS(kernel_start);
  // early_contig_ms 在函数开头已计算，这里 contiguous 已经在预处理阶段完成
  double total_ms = phase1_ms + preprocess_ms + alloc_ms + kernel_ms;

  // Build WrapperProfileData
  WrapperProfileData wp;
  wp.preprocess_ms = entry_to_phase1_ms + early_contig_ms + phase1_ms + preprocess_ms;
  wp.alloc_ms = alloc_ms;
  wp.contiguous_ms = 0;  // contiguous 已移到 preprocess 阶段
  wp.kernel_ms = kernel_ms;
  wp.total_ms = total_ms;

  // Get kernel profile data
  const KernelProfileData& kp = g_last_kernel_profile;

  // Use standard profile macro
  PROFILE_RECORD_AND_PRINT("binary_sameshape", g_profile_binary_sameshape, wp, kp);
#endif

  return result;
}

// 公开接口: 普通模式
at::Tensor binary_op_common_wrapper(
    const at::Tensor &a,
    const at::Tensor &b,
    const c10::Scalar &alpha,
    ValuOpType op_type,
    bool is_commutative) {
  return binary_op_impl(a, b, alpha, op_type, is_commutative, nullptr);
}

// 公开接口: inplace 模式
at::Tensor& binary_op_inplace_wrapper(
    at::Tensor &self,
    const at::Tensor &other,
    const c10::Scalar &alpha,
    ValuOpType op_type) {
  // Defect A (2026-08-10): this passed `true` for EVERY op, so `is_bopa =
  // !is_commutative` was always false and the two "small operand second"
  // patterns handed the kernel its operands backwards — `a.sub_(b)` computed
  // b-a on the launchable fast path (measured cos +0.999992 against b-a).
  // Out-of-place was already correct; only in-place was wrong.
  const bool is_commutative =
      (op_type == ValuOpType::ADD || op_type == ValuOpType::MUL);
  binary_op_impl(self, other, alpha, op_type, is_commutative, &self);
  return self;
}

// ======================== Wrapper Functions ========================

void print_tensor_info(const at::Tensor &t, const std::string &name) {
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

void rpu_launch_eltwise_binary_sameshape_kernel_spm(const at::Tensor &input_a,
                                         const at::Tensor &input_b,
                                         const c10::Half alpha_f,
                                         at::Tensor &output,
                                         ValuOpType op_type) {
  RpuKernelGraph::check_direct_immediate_dma_allowed(
      "eltwise_binary_sameshape_kernel_spm CopyToDevice");
  auto t_start = std::chrono::high_resolution_clock::now();
  auto t_prev = t_start;


  size_t dwidth = sizeof(c10::Half);
  size_t n = 1;
  for (auto s : input_a.sizes())
    n *= s;
  uint64_t a_bytes = n * dwidth;
  uint64_t b_bytes = n * dwidth;
  uint64_t r_bytes = n * dwidth;
  size_t normal_blk_n = 100 * 256;
  size_t blk_cnt = CeilDiv(n, normal_blk_n);
  size_t last_blk_n = n - (blk_cnt - 1) * normal_blk_n;

  // 从缓存获取 Kernel (O(1) 数组索引)
  Kernel_t* kernel = GET_KERNEL(KernelId::BINARY_SAMESHAPE);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_sameshape kernel from cache");
  // clear_kernel_regs(kernel);
  kernel->reset_regs();
  auto* wq = GET_QUEUE(1);

  LocalSPM_t spm_core0_input_a(a_bytes, read_write, kStride32B, 2, 0);
  RPU_CHECK_SPM(spm_core0_input_a, a_bytes);
  LocalSPM_t spm_core0_input_b(b_bytes, read_write, kStride32B, 2, 0);
  RPU_CHECK_SPM(spm_core0_input_b, b_bytes);
  LocalSPM_t spm_core0_output(r_bytes, read_write, kStride32B, 2, 0);
  RPU_CHECK_SPM(spm_core0_output, r_bytes);

  auto t_now = std::chrono::high_resolution_clock::now();
  double this_preprocess_time = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
  sameshape_spm_total_preprocess_time += this_preprocess_time;
  t_prev = t_now;

  c10::Half *ap = input_a.data_ptr<c10::Half>();
  c10::Half *bp = input_b.data_ptr<c10::Half>();
  rpu_ddr_flush(ap);
  rpu_ddr_flush(bp);
  const int32_t copy_a_rc = CopyToDevice(spm_core0_input_a, ap, a_bytes);
  TORCH_CHECK(copy_a_rc == 0,
              "eltwise_binary_sameshape_kernel_spm: CopyToDevice(A) SDK rc=",
              copy_a_rc);
  const int32_t copy_b_rc = CopyToDevice(spm_core0_input_b, bp, b_bytes);
  TORCH_CHECK(copy_b_rc == 0,
              "eltwise_binary_sameshape_kernel_spm: CopyToDevice(B) SDK rc=",
              copy_b_rc);

  t_now = std::chrono::high_resolution_clock::now();
  double this_copy_to_time = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
  sameshape_spm_total_copy_to_time += this_copy_to_time;
  t_prev = t_now;

  kernel->set_regs(0, (uint16_t)normal_blk_n);
  kernel->set_regs(1, (uint16_t)last_blk_n);
  kernel->set_regs(4, (uint16_t)(spm_core0_input_a.get_rpu_addr() & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(spm_core0_input_a.get_rpu_addr() >> 16));
  kernel->set_regs(6, (uint16_t)(spm_core0_input_b.get_rpu_addr() & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(spm_core0_input_b.get_rpu_addr() >> 16));
  kernel->set_regs(8, (uint16_t)(spm_core0_output.get_rpu_addr() & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(spm_core0_output.get_rpu_addr() >> 16));
  uint32_t block_data_stride = normal_blk_n * dwidth;
  kernel->set_regs(10, (uint16_t)(block_data_stride & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride >> 16));

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f; // torch.add: out = input + alpha * other
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, (scale_a.x));
  kernel->set_regs(57, (scale_b.x));
  kernel->set_regs(58, (scale_r.x));
  kernel->set_regs(59, (clip_max.x));
  kernel->set_regs(60, (clip_min.x));
  kernel->set_regs(61, (uint16_t)0x1);

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

  t_now = std::chrono::high_resolution_clock::now();
  double this_set_regs_time = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
  sameshape_spm_total_set_regs_time += this_set_regs_time;
  t_prev = t_now;

  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, {0});

  t_now = std::chrono::high_resolution_clock::now();
  double this_kernel_time = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
  sameshape_spm_total_kernel_time += this_kernel_time;
  t_prev = t_now;

  // kernel.print_kernel_info();
  c10::Half *out = output.data_ptr<c10::Half>();
  spm_to_ddr(out, spm_core0_output.get_cpu_ptr(), r_bytes);

  t_now = std::chrono::high_resolution_clock::now();
  double this_copy_back_time = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
  sameshape_spm_total_copy_back_time += this_copy_back_time;

  // Profile output
  sameshape_spm_call_count++;
  double this_total_time = std::chrono::duration<double, std::milli>(t_now - t_start).count();

  // 计算带宽: 读 A + 读 B + 写 Out = 3 * n * sizeof(half)
  size_t total_bytes = 3 * n * dwidth;
  double bw_gbps = (this_kernel_time > 0) ? (total_bytes / (this_kernel_time * 1e-3) / 1e9) : 0;

  if (g_rpu_profile_enabled && (sameshape_spm_call_count <= 3 || sameshape_spm_call_count % 100 == 0)) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "[sameshape_spm #" << sameshape_spm_call_count << "] "
              << "n=" << n << " blk=" << blk_cnt
              << " | preproc=" << this_preprocess_time << "ms"
              << " copy_to=" << this_copy_to_time << "ms"
              << " regs=" << this_set_regs_time << "ms"
              << " kernel=" << this_kernel_time << "ms"
              << " copy_back=" << this_copy_back_time << "ms"
              << " total=" << this_total_time << "ms"
              << " | BW=" << bw_gbps << "GB/s"
              << " | avg: preproc=" << sameshape_spm_total_preprocess_time / sameshape_spm_call_count
              << " copy_to=" << sameshape_spm_total_copy_to_time / sameshape_spm_call_count
              << " regs=" << sameshape_spm_total_set_regs_time / sameshape_spm_call_count
              << " kernel=" << sameshape_spm_total_kernel_time / sameshape_spm_call_count
              << " copy_back=" << sameshape_spm_total_copy_back_time / sameshape_spm_call_count
              << std::endl;
  }
}

void rpu_launch_eltwise_binary_sameshape_kernel(const at::Tensor &input_a,
                                         const at::Tensor &input_b,
                                         const c10::Half alpha_f,
                                         at::Tensor &output,
                                         ValuOpType op_type) {
#if RPU_PROFILE_ENABLED
  KernelProfileData kp;
  PROFILE_START();
#endif

  size_t dwidth = sizeof(c10::Half);
  size_t n = 1;
  for (auto s : input_a.sizes())
    n *= s;
  size_t normal_blk_n = 100 * 256;
  size_t blk_cnt = CeilDiv(n, normal_blk_n);
  size_t last_blk_n = n - (blk_cnt - 1) * normal_blk_n;

  // 从缓存获取 DDR 版本 Kernel (O(1) 数组索引)
  Kernel_t* kernel = GET_KERNEL(KernelId::BINARY_SAMESHAPE_DDR);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_sameshape_ddr kernel from cache");
  kernel->reset_regs();
  auto* wq = GET_QUEUE(1);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.preprocess_ms);
#endif

  // 直接使用 tensor 指针 (已在 DDR)
  c10::Half *ap = input_a.data_ptr<c10::Half>();
  c10::Half *bp = input_b.data_ptr<c10::Half>();
  c10::Half *out = output.data_ptr<c10::Half>();

  // Flush 输入数据到 DDR
  rpu_ddr_flush(ap);
  rpu_ddr_flush(bp);
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.flush_ms);
#endif

  // 获取 DDR 设备地址 (v128 = 256B 单位)
  uint64_t a_addr_v128 = RpuGetDevAddr(ap) >> 8;
  uint64_t b_addr_v128 = RpuGetDevAddr(bp) >> 8;
  uint64_t out_addr_v128 = RpuGetDevAddr(out) >> 8;

  kernel->set_regs(0, (uint16_t)normal_blk_n);
  kernel->set_regs(1, (uint16_t)last_blk_n);
  kernel->set_regs(4, (uint16_t)(a_addr_v128 & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_addr_v128 >> 16));
  kernel->set_regs(6, (uint16_t)(b_addr_v128 & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(b_addr_v128 >> 16));
  kernel->set_regs(8, (uint16_t)(out_addr_v128 & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(out_addr_v128 >> 16));
  uint32_t block_data_stride_v128 = (normal_blk_n * dwidth) >> 8;
  kernel->set_regs(10, (uint16_t)(block_data_stride_v128 & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride_v128 >> 16));

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, (scale_a.x));
  kernel->set_regs(57, (scale_b.x));
  kernel->set_regs(58, (scale_r.x));
  kernel->set_regs(59, (clip_max.x));
  kernel->set_regs(60, (clip_min.x));
  kernel->set_regs(61, (uint16_t)0x3);

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.set_regs_ms);
#endif

  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, {0});

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.enqueue_ms);
#endif

  // Flush 输出缓存以读取结果
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.postflush_ms);
  kp.total_ms = kp.preprocess_ms + kp.flush_ms + kp.set_regs_ms + kp.enqueue_ms + kp.postflush_ms;
  g_last_kernel_profile = kp;
#endif
}

void rpu_launch_eltwise_binary_scalar_kernel(const at::Tensor &input_a,
                                             const c10::Half scalar_val,
                                             const c10::Half alpha_f,
                                             at::Tensor &output,
                                             ValuOpType op_type) {

  size_t dwidth = sizeof(c10::Half);
  size_t n = 1;
  for (auto s : input_a.sizes())
    n *= s;
  size_t normal_blk_n = 100 * 256;
  size_t blk_cnt = CeilDiv(n, normal_blk_n);
  size_t last_blk_n = n - (blk_cnt - 1) * normal_blk_n;

  // 从缓存获取 DDR 版本 Kernel (O(1) 数组索引)
  Kernel_t* kernel = (op_type == ValuOpType::POW)
      ? GET_KERNEL(KernelId::BINARY_SCALAR_POWER_DDR)
      : GET_KERNEL(KernelId::BINARY_SCALAR_DDR);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_scalar kernel from cache");
  kernel->reset_regs();

  auto* wq = GET_QUEUE(1);

  // 直接使用 tensor 指针 (已在 DDR)
  c10::Half *ap = input_a.data_ptr<c10::Half>();
  c10::Half *out = output.data_ptr<c10::Half>();

  // Flush 输入数据到 DDR
  rpu_ddr_flush(ap);
  rpu_ddr_flush(out);

  // 获取 DDR 设备地址 (v128 = 256B 单位)
  uint64_t a_addr_v128 = RpuGetDevAddr(ap) >> 8;
  uint64_t out_addr_v128 = RpuGetDevAddr(out) >> 8;

  kernel->set_regs(0, (uint16_t)normal_blk_n);
  kernel->set_regs(1, (uint16_t)last_blk_n);

  // For scalar kernel: scalar value goes to reg[2], scaled by alpha_f
  c10::Half scaled_scalar = c10::Half(float(scalar_val) * float(alpha_f));
  kernel->set_regs(2, scaled_scalar.x);

  kernel->set_regs(4, (uint16_t)(a_addr_v128 & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_addr_v128 >> 16));
  // reg[6,7] are not used for scalar kernel (no input_b address)
  kernel->set_regs(8, (uint16_t)(out_addr_v128 & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(out_addr_v128 >> 16));
  // block_data_stride 也要转换为 v128 单位
  uint32_t block_data_stride_v128 = (normal_blk_n * dwidth) >> 8;
  kernel->set_regs(10, (uint16_t)(block_data_stride_v128 & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride_v128 >> 16));

  c10::Half scale_a = 1.0;
  c10::Half scale_b = 1.0;  // scalar already scaled above
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, (scale_a.x));
  kernel->set_regs(57, (scale_b.x));
  kernel->set_regs(58, (scale_r.x));
  kernel->set_regs(59, (clip_max.x));
  kernel->set_regs(60, (clip_min.x));
  kernel->set_regs(61, (uint16_t)0x3);

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, {0});

  // Flush 输出缓存以读取结果
  rpu_ddr_flush(out);
}

// Constants from rpudef.py
#define VLM_ENTRIES 384
#define WARP_VECTOR_SIZE 256
#define THD_VECTOR_SIZE 16
#define WARP_SIZE 16

// ===================== DDR batch broadcast geometry =====================
//
// Both DDR "batch" broadcast kernels below split N over gridDim.x and derive
// each block's base addresses from parameter slot 10/11. That slot is NOT a
// byte stride: it is in the same 256-byte (v128) DDR address units as the base
// addresses in parameter slots 4..9, and the kernel multiplies it by C for the
// two NxC operands:
//
//     row_v128_off = param10_32 * blockIdx.x
//     col_width = param12 * {16,256}    // c_loopcnt * vector width == C
//     block256_off = row_v128_off * col_width
//     b_base = param6 + block256_off ;  out_base = param8 + block256_off
//
// So the value the launcher must supply is rows_per_block * sizeof(fp16) / 256
// EXACTLY — an integer only when rows_per_block is a multiple of 128. Below
// that the shift truncates, and at rows_per_block <= 127 it truncates to ZERO,
// which makes every block after the first recompute block 0's rows.
//
// Measured on the dev host (fp16 mul vs CPU), before this was guarded:
//   [1,128,1024]*[1,1,1024]  blk_cnt 2, rows/blk 64,  stride 0   cos 0.706753
//   [1,256,1024]*[1,1,1024]  blk_cnt 4, rows/blk 64,  stride 0   cos 0.498905
//   [1,704,256] *[1,1,256]   blk_cnt 2, rows/blk 352, stride 2    cos 0.928764
//   [1,512,256] *[1,1,256]   blk_cnt 2, rows/blk 256, stride 2    cos 0.999995 (exact)
//   [1,352,256] *[1,1,256]   blk_cnt 1 (stride unused)            cos 0.999994
// i.e. the error tracks stride exactness, not the pattern or the op.
//
// The kernels also step C in whole v16 vectors (c_loopcnt = C/16 or C/256), so
// a C that is not v16-aligned drops its tail columns: measured C=100 cos
// 0.851449, C=24 cos 0.769591. C > 1024 is fine here (measured C=2048/4096 cos
// 0.999998) even though rhino-runtime's ConvertEltwiseBinary routes it to the
// V2 tile kernels, so it is NOT part of the guard.
//
// The SPM twins further down are unaffected: their stride is a plain byte count
// with no >> 8.
struct EltwiseDdrBatchGeom {
  bool C256;
  size_t c_loopcnt;
  size_t vlm_b;
  size_t normal_blk_loopcnt;
  size_t blk_cnt;
  size_t last_blk_loopcnt;
  int64_t rows_per_block;               // rows of the NxC operand one block owns
  uint32_t block_data_stride_v128;      // reg10/11
  bool stride_exact;                    // false => reg10/11 cannot address block > 0
  bool degenerate;                      // true => no usable geometry AT ALL (see below)
  uint16_t thread_params[WARP_SIZE];    // v16 kernels only (SCM regs 4096+)
};

// Both geometries divide by a VLM budget that SHRINKS as C grows, because VLM
// is a fixed 384 entries and the kernel reserves a share of them per v16 column
// vector. The budget reaches zero at a finite C — 3072 for 1xC_NxC, 6144 for
// Nx1_NxC — and CeilDiv is a signed int64 macro (src/core/rpu_profile.h:275),
// so dividing anyway went one of two ways, and BOTH ended in the same place:
//   C exactly at the zero point : NOT a SIGFPE on this aarch64 host — SDIV
//                                 returns 0 for a zero divisor instead of
//                                 trapping — so blk_cnt came back 0.
//   C beyond it                 : divisor NEGATIVE => blk_cnt negative, which
//                                 casts to a huge size_t.
// Either way rows_per_block truncated to 0, stride_bytes was 0, and
// `0 % 256 == 0` made finish_geom report the stride EXACT: the predicate whose
// only job is to say "demote this" CERTIFIED a geometry that addresses nothing,
// and the caller got back its untouched `at::empty` output. Measured on the dev host
// (fp16 mul vs CPU, before this guard):
//   [1,100,3072]*[1,1,3072]  blk_cnt 0                     rows/blk 0  launchable TRUE  cos nan
//   [1,100,4304]*[1,1,4304]  blk_cnt 18446744073709551607  rows/blk 0  launchable TRUE  cos nan
//   [1,100,6144]*[1,100,1]   blk_cnt 0                     rows/blk 0  launchable TRUE  cos nan
// (4304 = SigLIP-so400m / Qwen3.5-vision intermediate.)
// So mark the geometry degenerate instead of dividing. `degenerate` is what the
// _launchable predicates below reject; a rejected pattern is demoted to the
// sameshape kernel, which is correct for any shape. The arithmetic itself is
// pre-existing; the predicates are the contract that says "false means demote",
// so this is where it is enforced.
static void finish_geom(EltwiseDdrBatchGeom &g) {
  if (g.rows_per_block <= 0) {  // nothing to address per block
    g.degenerate = true;
    return;                     // leaves stride_exact false
  }
  const int64_t stride_bytes = g.rows_per_block * (int64_t)sizeof(c10::Half);
  g.block_data_stride_v128 = (uint32_t)(stride_bytes >> 8);
  g.stride_exact = (g.blk_cnt == 1) || (stride_bytes % 256 == 0);
}

static void fill_thread_params(EltwiseDdrBatchGeom &g, int64_t remain_data) {
  g.last_blk_loopcnt = remain_data / WARP_SIZE;
  const int64_t rmd_threads = remain_data % WARP_SIZE;
  for (int i = 0; i < WARP_SIZE; i++) {
    g.thread_params[i] = (uint16_t)g.last_blk_loopcnt + (i < rmd_threads ? 1 : 0);
  }
}

// input_a is (1, C), input_b is (N, C).
static EltwiseDdrBatchGeom eltwise_1xC_NxC_ddr_geom(int64_t n, int64_t c) {
  EltwiseDdrBatchGeom g{};
  g.C256 = (c % 256 == 0);
  // 0 at c == 3072, negative above it — see finish_geom.
  const int64_t vlm_budget =
      (VLM_ENTRIES - 2 * CeilDiv(c, THD_VECTOR_SIZE)) * WARP_VECTOR_SIZE;
  if (vlm_budget <= 0) { g.degenerate = true; return g; }
  const int64_t blk_cnt = CeilDiv(n * c, vlm_budget);
  if (blk_cnt < 1) { g.degenerate = true; return g; }
  g.blk_cnt = (size_t)blk_cnt;

  if (g.C256) {
    g.c_loopcnt = c / WARP_VECTOR_SIZE;
    g.vlm_b = g.c_loopcnt;
    g.normal_blk_loopcnt = CeilDiv(n, (int64_t)g.blk_cnt);
    g.last_blk_loopcnt = n - g.normal_blk_loopcnt * (g.blk_cnt - 1);
    g.rows_per_block = (int64_t)g.normal_blk_loopcnt;
  } else {
    g.c_loopcnt = c / THD_VECTOR_SIZE;
    g.vlm_b = g.c_loopcnt;
    g.normal_blk_loopcnt = CeilDiv(n, (int64_t)(WARP_SIZE * g.blk_cnt));
    g.rows_per_block = (int64_t)(g.normal_blk_loopcnt * WARP_SIZE);
    fill_thread_params(g, n - g.rows_per_block * (int64_t)(g.blk_cnt - 1));
  }
  finish_geom(g);
  return g;
}

// input_a is (N, 1), input_b is (N, C).
static EltwiseDdrBatchGeom eltwise_Nx1_NxC_ddr_geom(int64_t n, int64_t c) {
  EltwiseDdrBatchGeom g{};
  g.C256 = (c == 256);

  if (g.C256) {
    g.c_loopcnt = 1;
    g.vlm_b = 1;
    g.normal_blk_loopcnt = 256;
    g.blk_cnt = CeilDiv(n, (int64_t)g.normal_blk_loopcnt);
    g.last_blk_loopcnt = n - g.normal_blk_loopcnt * (g.blk_cnt - 1);
    g.rows_per_block = (int64_t)g.normal_blk_loopcnt;
  } else {
    // 0 from c == 6144 up, which made this CeilDiv(n, 0) — see finish_geom.
    const int64_t max_possible_loopcnt = VLM_ENTRIES / (c / THD_VECTOR_SIZE + 1);
    const int64_t rows_budget = max_possible_loopcnt * WARP_SIZE;
    if (rows_budget <= 0) { g.degenerate = true; return g; }
    const int64_t blk_cnt = CeilDiv(n, rows_budget);
    if (blk_cnt < 1) { g.degenerate = true; return g; }
    g.blk_cnt = (size_t)blk_cnt;
    g.c_loopcnt = c / THD_VECTOR_SIZE;
    g.vlm_b = (size_t)max_possible_loopcnt;
    g.normal_blk_loopcnt = CeilDiv(n, (int64_t)(WARP_SIZE * g.blk_cnt));
    g.rows_per_block = (int64_t)(g.normal_blk_loopcnt * WARP_SIZE);
    fill_thread_params(g, n - g.rows_per_block * (int64_t)(g.blk_cnt - 1));
  }
  finish_geom(g);
  return g;
}

static bool eltwise_1xC_NxC_ddr_launchable(int64_t n, int64_t c) {
  if (c % THD_VECTOR_SIZE != 0) return false;
  const EltwiseDdrBatchGeom g = eltwise_1xC_NxC_ddr_geom(n, c);
  return !g.degenerate && g.stride_exact;
}

static bool eltwise_Nx1_NxC_ddr_launchable(int64_t n, int64_t c) {
  if (c % THD_VECTOR_SIZE != 0) return false;
  const EltwiseDdrBatchGeom g = eltwise_Nx1_NxC_ddr_geom(n, c);
  return !g.degenerate && g.stride_exact;
}

// Nx1_NxC kernel: input_a is (N, 1), input_b is (N, C), output is (N, C)
// When is_bopa=false: computes A op B (small op large)
// When is_bopa=true:  computes B op A (large op small), used for non-commutative ops
void rpu_launch_eltwise_binary_Nx1_NxC_kernel(const at::Tensor &input_a,
                                              const at::Tensor &input_b,
                                              const c10::Half alpha_f,
                                              at::Tensor &output,
                                              ValuOpType op_type,
                                              bool is_bopa) {
#if RPU_PROFILE_ENABLED
  KernelProfileData kp;
  PROFILE_START();
#endif

  // Get dimensions - input_a is (N, 1), input_b is (N, C)
  int64_t n = input_b.size(0);
  int64_t c = input_b.size(1);

  const EltwiseDdrBatchGeom geom = eltwise_Nx1_NxC_ddr_geom(n, c);
  TORCH_CHECK(eltwise_Nx1_NxC_ddr_launchable(n, c),
              "binary_Nx1_NxC DDR kernel cannot address [", n, ",", c, "]; "
              "binary_op_impl must demote this pattern (see EltwiseDdrBatchGeom)");
  const bool C256 = geom.C256;
  const size_t normal_blk_loopcnt = geom.normal_blk_loopcnt;
  const size_t blk_cnt = geom.blk_cnt;
  const size_t last_blk_loopcnt = geom.last_blk_loopcnt;
  const uint32_t block_data_stride_v128 = geom.block_data_stride_v128;

  // 从缓存获取 DDR 版本 Kernel (O(1) 数组索引)
  Kernel_t* kernel;
  if (is_bopa) {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_NX1_NXC256_BATCH_BOPA_DDR)
        : GET_KERNEL(KernelId::BINARY_NX1_NXC_V16_BATCH_BOPA_DDR);
  } else {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_NX1_NXC256_BATCH_DDR)
        : GET_KERNEL(KernelId::BINARY_NX1_NXC_V16_BATCH_DDR);
  }
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_Nx1_NxC kernel from cache");
  kernel->reset_regs();

  auto* wq = GET_QUEUE(1);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.preprocess_ms);
#endif

  // 直接使用 tensor 指针 (已在 DDR)
  c10::Half *ap = input_a.data_ptr<c10::Half>();
  c10::Half *bp = input_b.data_ptr<c10::Half>();
  c10::Half *out = output.data_ptr<c10::Half>();

  // Flush 输入数据到 DDR
  rpu_ddr_flush(ap);
  rpu_ddr_flush(bp);
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.flush_ms);
#endif

  // 获取 DDR 设备地址 (v128 = 256B 单位)
  uint64_t a_addr_v128 = RpuGetDevAddr(ap) >> 8;
  uint64_t b_addr_v128 = RpuGetDevAddr(bp) >> 8;
  uint64_t out_addr_v128 = RpuGetDevAddr(out) >> 8;

  kernel->set_regs(0, (uint16_t)normal_blk_loopcnt);
  if (C256) {
    kernel->set_regs(2, (uint16_t)last_blk_loopcnt);
  }
  kernel->set_regs(4, (uint16_t)(a_addr_v128 & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_addr_v128 >> 16));
  kernel->set_regs(6, (uint16_t)(b_addr_v128 & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(b_addr_v128 >> 16));
  kernel->set_regs(8, (uint16_t)(out_addr_v128 & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(out_addr_v128 >> 16));
  kernel->set_regs(10, (uint16_t)(block_data_stride_v128 & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride_v128 >> 16));
  kernel->set_regs(12, (uint16_t)geom.c_loopcnt);
  kernel->set_regs(13, (uint16_t)geom.vlm_b);

  // For v16 kernel, set SCM args with per-thread loop counts
  if (!C256) {
    for (int i = 0; i < WARP_SIZE; i++) {
      rpu_set_legacy_scm_u16_checked(
          kernel, (uint32_t)i + 4096, geom.thread_params[i],
          "eltwise binary DDR");
    }
  }

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, scale_a.x);
  kernel->set_regs(57, scale_b.x);
  kernel->set_regs(58, scale_r.x);
  kernel->set_regs(59, clip_max.x);
  kernel->set_regs(60, clip_min.x);
  kernel->set_regs(61, (uint16_t)0x3);

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.set_regs_ms);
#endif

  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, {0});

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.enqueue_ms);
#endif

  // Flush 输出缓存以读取结果
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.postflush_ms);
  kp.total_ms = kp.preprocess_ms + kp.flush_ms + kp.set_regs_ms + kp.enqueue_ms + kp.postflush_ms;
  g_last_kernel_profile = kp;
#endif
}

// 1xC_NxC kernel: input_a is (1, C), input_b is (N, C), output is (N, C)
// When is_bopa=false: computes A op B (small op large)
// When is_bopa=true:  computes B op A (large op small), used for non-commutative ops
void rpu_launch_eltwise_binary_1xC_NxC_kernel(const at::Tensor &input_a,
                                              const at::Tensor &input_b,
                                              const c10::Half alpha_f,
                                              at::Tensor &output,
                                              ValuOpType op_type,
                                              bool is_bopa) {
#if RPU_PROFILE_ENABLED
  KernelProfileData kp;
  PROFILE_START();
#endif

  // Get dimensions - input_a is (1, C), input_b is (N, C)
  int64_t n = input_b.size(0);
  int64_t c = input_b.size(1);

  const EltwiseDdrBatchGeom geom = eltwise_1xC_NxC_ddr_geom(n, c);
  TORCH_CHECK(eltwise_1xC_NxC_ddr_launchable(n, c),
              "binary_1xC_NxC DDR kernel cannot address [", n, ",", c, "]; "
              "binary_op_impl must demote this pattern (see EltwiseDdrBatchGeom)");
  const bool C256 = geom.C256;
  const size_t normal_blk_loopcnt = geom.normal_blk_loopcnt;
  const size_t blk_cnt = geom.blk_cnt;
  const size_t last_blk_loopcnt = geom.last_blk_loopcnt;
  const uint32_t block_data_stride_v128 = geom.block_data_stride_v128;

  // 从缓存获取 DDR 版本 Kernel (O(1) 数组索引)
  Kernel_t* kernel;
  if (is_bopa) {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_1XC_NXC_V256_BATCH_BOPA_DDR)
        : GET_KERNEL(KernelId::BINARY_1XC_NXC_V16_BATCH_BOPA_DDR);
  } else {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_1XC_NXC_V256_BATCH_DDR)
        : GET_KERNEL(KernelId::BINARY_1XC_NXC_V16_BATCH_DDR);
  }
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_1xC_NxC kernel from cache");
  kernel->reset_regs();

  auto* wq = GET_QUEUE(1);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.preprocess_ms);
#endif

  // 直接使用 tensor 指针 (已在 DDR)
  c10::Half *ap = input_a.data_ptr<c10::Half>();
  c10::Half *bp = input_b.data_ptr<c10::Half>();
  c10::Half *out = output.data_ptr<c10::Half>();

  // Flush 输入数据到 DDR
  rpu_ddr_flush(ap);
  rpu_ddr_flush(bp);
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.flush_ms);
#endif

  // 获取 DDR 设备地址 (v128 = 256B 单位)
  uint64_t a_addr_v128 = RpuGetDevAddr(ap) >> 8;
  uint64_t b_addr_v128 = RpuGetDevAddr(bp) >> 8;
  uint64_t out_addr_v128 = RpuGetDevAddr(out) >> 8;

  kernel->set_regs(0, (uint16_t)normal_blk_loopcnt);
  if (C256) {
    kernel->set_regs(2, (uint16_t)last_blk_loopcnt);
  }
  kernel->set_regs(4, (uint16_t)(a_addr_v128 & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_addr_v128 >> 16));
  kernel->set_regs(6, (uint16_t)(b_addr_v128 & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(b_addr_v128 >> 16));
  kernel->set_regs(8, (uint16_t)(out_addr_v128 & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(out_addr_v128 >> 16));
  kernel->set_regs(10, (uint16_t)(block_data_stride_v128 & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride_v128 >> 16));
  kernel->set_regs(12, (uint16_t)geom.c_loopcnt);
  kernel->set_regs(13, (uint16_t)geom.vlm_b);

  // For v16 kernel, set SCM args with per-thread loop counts
  if (!C256) {
    for (int i = 0; i < WARP_SIZE; i++) {
      rpu_set_legacy_scm_u16_checked(
          kernel, (uint32_t)i + 4096, geom.thread_params[i],
          "eltwise binary DDR inplace");
    }
  }

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, scale_a.x);
  kernel->set_regs(57, scale_b.x);
  kernel->set_regs(58, scale_r.x);
  kernel->set_regs(59, clip_max.x);
  kernel->set_regs(60, clip_min.x);
  kernel->set_regs(61, (uint16_t)0x3);

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.set_regs_ms);
#endif

  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, {0});

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.enqueue_ms);
#endif

  // Flush 输出缓存以读取结果
  rpu_ddr_flush(out);

#if RPU_PROFILE_ENABLED
  PROFILE_CHECKPOINT(kp.postflush_ms);
  kp.total_ms = kp.preprocess_ms + kp.flush_ms + kp.set_regs_ms + kp.enqueue_ms + kp.postflush_ms;
  g_last_kernel_profile = kp;
#endif
}

// ------------------------ add.Tensor ------------------------
at::Tensor rpu_add(const at::Tensor &a, const at::Tensor &b,
                   const c10::Scalar &alpha) {
  return binary_op_common_wrapper(a, b, alpha, ValuOpType::ADD, /*is_commutative=*/true);
}


at::Tensor &rpu_add_(at::Tensor &self, const at::Tensor &other,
                     const c10::Scalar &alpha) {
  return binary_op_inplace_wrapper(self, other, alpha, ValuOpType::ADD);
}

// ------------------------ sub.Tensor ------------------------
at::Tensor rpu_sub(const at::Tensor &a, const at::Tensor &b,
                   const c10::Scalar &alpha) {
  return binary_op_common_wrapper(a, b, alpha, ValuOpType::SUB, /*is_commutative=*/false);
}

at::Tensor &rpu_sub_(at::Tensor &self, const at::Tensor &other,
                     const c10::Scalar &alpha) {
  return binary_op_inplace_wrapper(self, other, alpha, ValuOpType::SUB);
}

at::Tensor &rpu_sub_scalar_(at::Tensor &self, const c10::Scalar &other,
                            const c10::Scalar &alpha) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_sub_scalar_: self not on RPU");

  if (self.scalar_type() != at::kHalf) {
    auto self_cpu = rpu_to_cpu_zerocopy(self);
    self_cpu.sub_(other, alpha);
    return self;
  }

  // scalar_val = other * alpha
  const c10::Half scalar_val = c10::Half(other.toFloat() * alpha.toFloat());
  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_scalar_kernel(self.contiguous(), scalar_val,
                                          alpha_f, self, ValuOpType::SUB);
  return self;
}

// ------------------------ div.Tensor ------------------------
at::Tensor rpu_div(const at::Tensor &a, const at::Tensor &b) {
  return binary_op_common_wrapper(a, b, /*alpha=*/1, ValuOpType::DIV, /*is_commutative=*/false);
}

at::Tensor &rpu_div_(at::Tensor &self, const at::Tensor &other) {
  return binary_op_inplace_wrapper(self, other, /*alpha=*/1, ValuOpType::DIV);
}

at::Tensor rpu_div_scalar(const at::Tensor &a, const c10::Scalar &b) {
  TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_div_scalar: a not on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (a.scalar_type() != at::kHalf) {
    auto a_cpu = rpu_to_cpu_zerocopy(a);
    auto result = at::empty_like(a);
    auto result_cpu = rpu_to_cpu_zerocopy(result);
    at::div_out(result_cpu, a_cpu, b);
    return result;
  }

  // 获取连续版本的输入
  auto a_contig = a.contiguous();

  // 输出必须是连续的，与 kernel 写入布局匹配
  auto result = rpu_empty_strided(a_contig.sizes(),
                                  compute_contiguous_strides(a_contig.sizes()),
                                  a_contig.scalar_type(),
                                  a_contig.layout(), a_contig.device(), false);

  const c10::Half scalar_val = c10::Half(b.toFloat());
  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_scalar_kernel(a_contig, scalar_val,
                                          alpha_f, result, ValuOpType::DIV);

  return result;
}

// ------------------------ mul.Tensor ------------------------
at::Tensor rpu_mul(const at::Tensor &a, const at::Tensor &b) {
  return binary_op_common_wrapper(a, b, /*alpha=*/1, ValuOpType::MUL, /*is_commutative=*/true);
}

at::Tensor rpu_mul_scalar(const at::Tensor &a, const c10::Scalar &b) {
  TORCH_CHECK(a.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_mul_scalar: a not on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (a.scalar_type() != at::kHalf) {
    auto a_cpu = rpu_to_cpu_zerocopy(a);
    auto result = at::empty_like(a);
    auto result_cpu = rpu_to_cpu_zerocopy(result);
    at::mul_out(result_cpu, a_cpu, b);
    return result;
  }

  // 获取连续版本的输入
  auto a_contig = a.contiguous();

  // 输出必须是连续的，与 kernel 写入布局匹配
  auto result = rpu_empty_strided(a_contig.sizes(),
                                  compute_contiguous_strides(a_contig.sizes()),
                                  a_contig.scalar_type(),
                                  a_contig.layout(), a_contig.device(), false);

  const c10::Half scalar_val = c10::Half(b.toFloat());
  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_scalar_kernel(a_contig, scalar_val,
                                          alpha_f, result, ValuOpType::MUL);

  return result;
}

at::Tensor &rpu_mul_(at::Tensor &self, const at::Tensor &other) {
  return binary_op_inplace_wrapper(self, other, /*alpha=*/1, ValuOpType::MUL);
}

at::Tensor &rpu_mul_scalar_(at::Tensor &self, const c10::Scalar &other) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_mul_scalar_: self not on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (self.scalar_type() != at::kHalf) {
    auto self_cpu = rpu_to_cpu_zerocopy(self);
    self_cpu.mul_(other);
    // 无需 copy_ 回来
    return self;
  }

  const c10::Half scalar_val = c10::Half(other.toFloat());
  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_scalar_kernel(self.contiguous(), scalar_val,
                                          alpha_f, self, ValuOpType::MUL);

  return self;
}

// ------------------------ neg ------------------------
at::Tensor rpu_neg(const at::Tensor &self) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_neg: self must be on RPU");

  // neg(x) = -1 * x
  return rpu_mul_scalar(self, c10::Scalar(-1.0f));
}

// ------------------------ pow ------------------------
at::Tensor rpu_pow_tensor_scalar(const at::Tensor &self, const c10::Scalar &exponent) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_pow: self must be on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::pow_out(cpu_result, cpu_self, exponent);
    return result;
  }

  // 获取连续版本的输入
  auto self_contig = self.contiguous();

  // 输出必须是连续的，与 kernel 写入布局匹配
  auto result = rpu_empty_strided(self_contig.sizes(),
                                  compute_contiguous_strides(self_contig.sizes()),
                                  self_contig.scalar_type(),
                                  self_contig.layout(), self_contig.device(), false);

  const c10::Half scalar_val = c10::Half(exponent.toFloat());
  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_scalar_kernel(self_contig, scalar_val,
                                          alpha_f, result, ValuOpType::POW);

  return result;
}

at::Tensor rpu_pow_tensor_tensor(const at::Tensor &self, const at::Tensor &exponent) {
  TORCH_CHECK(self.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_pow: self must be on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (self.scalar_type() != at::kHalf) {
    auto cpu_self = rpu_to_cpu_zerocopy(self);
    auto cpu_exp = (exponent.device().type() == c10::DeviceType::PrivateUse1)
                   ? rpu_to_cpu_zerocopy(exponent) : exponent;
    auto result = at::empty_like(self);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::pow_out(cpu_result, cpu_self, cpu_exp);
    return result;
  }

  // Handle tensor from different device
  Tensor exp_rpu = exponent;
  if (exponent.device() != self.device()) {
    exp_rpu = exponent.to(self.device());
  }

  if (exp_rpu.scalar_type() != self.scalar_type()) {
    exp_rpu = exp_rpu.to(self.scalar_type());
  }

  // Handle broadcasting
  Tensor self_broadcasted = self;
  Tensor exp_broadcasted = exp_rpu;
  if (self.sizes() != exp_rpu.sizes()) {
    try {
      auto broadcasted = at::broadcast_tensors({self, exp_rpu});
      self_broadcasted = broadcasted[0];
      exp_broadcasted = broadcasted[1];
    } catch (...) {
      // Fallback - 使用零拷贝优化
      auto cpu_self = rpu_to_cpu_zerocopy(self);
      auto cpu_exp = (exponent.device().type() == c10::DeviceType::PrivateUse1)
                     ? rpu_to_cpu_zerocopy(exponent) : exponent;
      auto cpu_out = at::pow(cpu_self, cpu_exp);
      return cpu_out.to(self.device());
    }
  }

  auto result = rpu_empty_strided(self_broadcasted.sizes(),
                                  compute_contiguous_strides(self_broadcasted.sizes()),
                                  self.scalar_type(), self.layout(), self.device(), false);

  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_sameshape_kernel(self_broadcasted.contiguous(), exp_broadcasted.contiguous(),
                                             alpha_f, result, ValuOpType::POW);

  return result;
}

at::Tensor rpu_pow_scalar_tensor(const c10::Scalar &self, const at::Tensor &exponent) {
  TORCH_CHECK(exponent.device().type() == c10::DeviceType::PrivateUse1,
              "rpu_pow: exponent must be on RPU");

  // Only Half is supported by RPU kernel - 使用零拷贝优化
  if (exponent.scalar_type() != at::kHalf) {
    auto cpu_exp = rpu_to_cpu_zerocopy(exponent);
    auto result = at::empty_like(exponent);
    auto cpu_result = rpu_to_cpu_zerocopy(result);
    at::pow_out(cpu_result, self, cpu_exp);
    return result;
  }

  // 获取连续版本的输入
  auto exp_contig = exponent.contiguous();

  // Create base tensor and broadcast to exponent's shape
  auto base_tensor = at::full({}, self, exp_contig.options()).expand(exp_contig.sizes()).contiguous();

  // 输出必须是连续的，与 kernel 写入布局匹配
  auto result = rpu_empty_strided(exp_contig.sizes(),
                                  compute_contiguous_strides(exp_contig.sizes()),
                                  exp_contig.scalar_type(),
                                  exp_contig.layout(), exp_contig.device(), false);

  const c10::Half alpha_f = 1.0;
  rpu_launch_eltwise_binary_sameshape_kernel(base_tensor, exp_contig,
                                             alpha_f, result, ValuOpType::POW);

  return result;
}

// =============================================================================
// SPM Binary Kernels (for fused decoder layer MLP)
// =============================================================================
// Input/Output data in SPM, runs on all 8 cores.
// Each core processes its own portion of the data.
//
// Differences from DDR version:
//   - reg[61] = 0x1 (SPM mode) instead of 0x3 (DDR mode)
//   - Addresses are 32-bit SPM addresses (not v128 units)
//   - block_data_stride is in bytes (not v128 units)
//
// Supported patterns:
//   1. sameshape: A[N] op B[N] -> Out[N] (generic binary)
//   2. scalar: A[N] op scalar -> Out[N]
//   3. Nx1_NxC: A[N,1] op B[N,C] -> Out[N,C] (broadcast along C)
//   4. 1xC_NxC: A[1,C] op B[N,C] -> Out[N,C] (broadcast along N)
//
// All operations (ADD, SUB, MUL, DIV, POW) are supported.
// In-place operations are supported (output can be same as input A).
// =============================================================================

#define NUM_CORES_BINARY 8

void rpu_launch_pi05_gated_residual_spm_kernel(
    uint32_t input_spm, uint32_t residual_spm, uint32_t gate_spm,
    uint32_t output_spm, int64_t rows, int cores) {
  TORCH_CHECK(rows >= 1 && rows <= 64 &&
                  (cores == 1 || cores == 4 || cores == 6 || cores == 8),
              "Pi0.5 gated residual requires H1024, M1..64, cores1/4/6/8");
  TORCH_CHECK(SPM_ALLOC.is_initialized(), "Pi0.5 gated residual requires live SPM");
  constexpr uint64_t row_bytes = 2048;
  const uint64_t bytes = rows * row_bytes, base = SPM_ALLOC.addr(0, 0);
  auto checked = [base](uint32_t address, uint64_t size) {
    return address % 256 == 0 && address >= base &&
        uint64_t(address) - base + size <= SpmAllocator::SPM_USABLE;
  };
  TORCH_CHECK(checked(input_spm, bytes) && checked(residual_spm, bytes) &&
                  checked(output_spm, bytes) && checked(gate_spm, row_bytes),
              "Pi0.5 gated residual requires complete aligned absolute SPM operands");
  auto disjoint = [](uint32_t a, uint64_t as, uint32_t b, uint64_t bs) {
    return uint64_t(a) + as <= b || uint64_t(b) + bs <= a;
  };
  TORCH_CHECK((output_spm == input_spm || disjoint(output_spm, bytes, input_spm, bytes)) &&
                  (output_spm == residual_spm || disjoint(output_spm, bytes, residual_spm, bytes)) &&
                  disjoint(output_spm, bytes, gate_spm, row_bytes),
              "Pi0.5 gated residual rejects partial output alias or gate overwrite");
  // Balance <=16-row tiles: M50 uses 13/13/13/11 rows and four warps.
  const int64_t blocks = CeilDiv(rows, int64_t(16));
  const int64_t normal_rows = CeilDiv(rows, blocks);
  const int64_t last_rows = rows - normal_rows * (blocks - 1);
  auto* kernel = GET_KERNEL(KernelId::PI05_GATED_RESIDUAL_H1024);
  TORCH_CHECK(kernel, "Pi0.5 gated-residual expansion kernel is unavailable");
  kernel->reset_regs();
  kernel->set_regs(0, uint16_t(normal_rows));
  kernel->set_regs(2, uint16_t(last_rows));
  for (auto entry : {std::pair<uint32_t, uint32_t>{4, gate_spm},
                     {6, input_spm}, {8, output_spm}, {14, residual_spm}}) {
    kernel->set_regs(entry.first, uint16_t(entry.second & 0xffff));
    kernel->set_regs(entry.first + 1, uint16_t(entry.second >> 16));
  }
  kernel->set_regs(10, uint16_t(normal_rows * 2));
  kernel->set_regs(11, uint16_t(0));
  kernel->set_regs(12, uint16_t(4));  // 1024 / 256 elements per VLM entry
  kernel->set_regs(13, uint16_t(64)); // matrix VLM, disjoint from residual[0,64)
  for (int reg : {56, 57, 58}) kernel->set_regs(reg, uint16_t(0x3c00));
  kernel->set_regs(59, uint16_t(0));
  kernel->set_regs(60, uint16_t(0));
  kernel->set_regs(61, uint16_t(1));
  kernel->set_regs(62, uint16_t(0x0492)); // FP16 MUL, alpha=1, no custom op
  kernel->set_regs(63, uint16_t(0));
  auto* queue = GET_QUEUE(cores);
  queue->set_broadcast_mode(true);
  std::vector<uint8_t> core_ids;
  for (int core = 0; core < cores; ++core) core_ids.push_back(core);
  queue->enqueu_kernel(*kernel, {uint16_t(blocks), 1, 1}, core_ids);
}

// Exact FP16 round(sub) -> round(mul) -> add; original Pi gate/ADD arithmetic.
void rpu_launch_g05_sub_gated_residual_spm_kernel(
    uint32_t input_spm, uint32_t residual_spm, uint32_t gate_spm,
    uint32_t output_spm, int64_t rows, int cores) {
  TORCH_CHECK(rows >= 1 && rows <= 64 && (cores == 1 || cores == 8),
              "G05 SUB-gated residual requires H1024, M1..64, cores1/8");
  TORCH_CHECK(SPM_ALLOC.is_initialized(), "G05 SUB-gated residual requires live SPM");
  constexpr uint64_t row_bytes = 2048;
  const uint64_t bytes = rows * row_bytes, base = SPM_ALLOC.addr(0, 0);
  auto checked = [base](uint32_t address, uint64_t size) {
    return address % 256 == 0 && address >= base &&
        uint64_t(address) - base + size <= SpmAllocator::SPM_USABLE;
  };
  TORCH_CHECK(checked(input_spm, bytes) && checked(residual_spm, bytes) &&
                  checked(output_spm, bytes) && checked(gate_spm, row_bytes),
              "G05 SUB-gated residual requires complete aligned absolute SPM operands");
  auto disjoint = [](uint32_t a, uint64_t as, uint32_t b, uint64_t bs) {
    return uint64_t(a) + as <= b || uint64_t(b) + bs <= a;
  };
  TORCH_CHECK((output_spm == input_spm || disjoint(output_spm, bytes, input_spm, bytes)) &&
                  (output_spm == residual_spm || disjoint(output_spm, bytes, residual_spm, bytes)) &&
                  disjoint(output_spm, bytes, gate_spm, row_bytes),
              "G05 SUB-gated residual rejects partial output alias or gate overwrite");
  // Balance <=16-row tiles: M50 uses 13/13/13/11 rows and four warps.
  const int64_t blocks = CeilDiv(rows, int64_t(16));
  const int64_t normal_rows = CeilDiv(rows, blocks);
  const int64_t last_rows = rows - normal_rows * (blocks - 1);
  TORCH_CHECK(KernelCache::instance().has_loaded(KernelId::G05_SUB_GATED_RESIDUAL_H1024),
              "G05 SUB-gated-residual optional payload is unavailable");
  auto* kernel = GET_KERNEL(KernelId::G05_SUB_GATED_RESIDUAL_H1024);
  TORCH_CHECK(kernel, "G05 SUB-gated-residual expansion kernel is unavailable");
  kernel->reset_regs();
  kernel->set_regs(0, uint16_t(normal_rows));
  kernel->set_regs(2, uint16_t(last_rows));
  for (auto entry : {std::pair<uint32_t, uint32_t>{4, gate_spm},
                     {6, input_spm}, {8, output_spm}, {14, residual_spm}}) {
    kernel->set_regs(entry.first, uint16_t(entry.second & 0xffff));
    kernel->set_regs(entry.first + 1, uint16_t(entry.second >> 16));
  }
  kernel->set_regs(10, uint16_t(normal_rows * 2));
  kernel->set_regs(11, uint16_t(0));
  kernel->set_regs(12, uint16_t(4));  // 1024 / 256 elements per VLM entry
  kernel->set_regs(13, uint16_t(64)); // matrix VLM, disjoint from residual[0,64)
  for (int reg : {56, 57, 58}) kernel->set_regs(reg, uint16_t(0x3c00));
  kernel->set_regs(59, uint16_t(0));
  kernel->set_regs(60, uint16_t(0));
  kernel->set_regs(61, uint16_t(1));
  kernel->set_regs(62, uint16_t(0x0492)); // FP16 MUL, alpha=1, no custom op
  kernel->set_regs(63, uint16_t(0));
  auto* queue = GET_QUEUE(cores);
  queue->set_broadcast_mode(true);
  std::vector<uint8_t> core_ids;
  for (int core = 0; core < cores; ++core) core_ids.push_back(core);
  queue->enqueu_kernel(*kernel, {uint16_t(blocks), 1, 1}, core_ids);
}

// ==================== Sameshape SPM Kernel ====================
// Generic sameshape SPM binary kernel
// Supports: ADD, SUB, MUL, DIV, POW
// Supports in-place: output_spm_addr can be same as a_spm_addr
void rpu_launch_eltwise_binary_spm_kernel(
    uint32_t a_spm_addr,               // SPM input A address (core 0 base)
    uint32_t b_spm_addr,               // SPM input B address (core 0 base)
    uint32_t output_spm_addr,          // SPM output address (core 0 base), can be same as A for in-place
    int64_t num_elements,              // Total elements per core
    ValuOpType op_type,
    c10::Half alpha,                   // Scale factor for B (used in add/sub: out = A + alpha*B)
    int num_cores)                     // number of cores
{
  size_t dwidth = sizeof(c10::Half);
  size_t n = num_elements;
  size_t normal_blk_n = 100 * 256;
  size_t blk_cnt = CeilDiv(n, normal_blk_n);
  size_t last_blk_n = n - (blk_cnt - 1) * normal_blk_n;

  // block_data_stride in bytes for SPM (NOT shifted like DDR)
  uint32_t block_data_stride = normal_blk_n * dwidth;

  // Scale parameters
  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha;  // For add/sub: out = A + alpha * B
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;

  const auto& op_info = get_valu_op_info(op_type);

  // 定义寄存器配置 lambda
  auto setup_regs = [=](Kernel_t* kernel) {
    // SPM addresses (32-bit, NOT shifted like DDR v128 addresses)
    kernel->set_regs(0, (uint16_t)normal_blk_n);
    kernel->set_regs(1, (uint16_t)last_blk_n);
    kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
    kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
    kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
    kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
    kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
    kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));

    kernel->set_regs(10, (uint16_t)(block_data_stride & 0xFFFF));
    kernel->set_regs(11, (uint16_t)(block_data_stride >> 16));

    kernel->set_regs(56, (scale_a.x));
    kernel->set_regs(57, (scale_b.x));
    kernel->set_regs(58, (scale_r.x));
    kernel->set_regs(59, (clip_max.x));
    kernel->set_regs(60, (clip_min.x));
    kernel->set_regs(61, (uint16_t)0x1);  // SPM mode flag (vs 0x3 for DDR)

    kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
    kernel->set_regs(63, (uint16_t)(op_info.custom_op));
  };

  // 普通模式：立即执行
  Kernel_t* kernel = GET_KERNEL(KernelId::BINARY_SAMESHAPE);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary SPM kernel from cache");
  kernel->reset_regs();
  setup_regs(kernel);

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i) core_list.push_back(i);
  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1},
                    core_list);
}

// ==================== Scalar SPM Kernel ====================
// Tensor op scalar, where tensor is in SPM
// Supports in-place: output_spm_addr can be same as a_spm_addr
void rpu_launch_eltwise_binary_scalar_spm_kernel(
    uint32_t a_spm_addr,               // SPM input address (core 0 base)
    c10::Half scalar_val,              // Scalar value
    uint32_t output_spm_addr,          // SPM output address (core 0 base)
    int64_t num_elements,              // Total elements per core
    ValuOpType op_type,
    int num_cores)
{
  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES_BINARY,
              "SPM binary: num_cores must be in [1,8], got ", num_cores);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i)
    core_list.push_back(static_cast<uint8_t>(i));
  size_t dwidth = sizeof(c10::Half);
  size_t n = num_elements;
  size_t normal_blk_n = 100 * 256;
  size_t blk_cnt = CeilDiv(n, normal_blk_n);
  size_t last_blk_n = n - (blk_cnt - 1) * normal_blk_n;

  // SPM byte-addressed block_data_stride (NOT shifted, unlike DDR)
  uint32_t block_data_stride = normal_blk_n * dwidth;

  c10::Half scale_a = 1.0;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;

  const auto& op_info = get_valu_op_info(op_type);

  auto setup_regs = [=](Kernel_t* kernel) {
    kernel->set_regs(0, (uint16_t)normal_blk_n);
    kernel->set_regs(1, (uint16_t)last_blk_n);
    // reg[2] = scalar value (same as DDR version)
    kernel->set_regs(2, scalar_val.x);
    kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
    kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
    kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
    kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));
    kernel->set_regs(10, (uint16_t)(block_data_stride & 0xFFFF));
    kernel->set_regs(11, (uint16_t)(block_data_stride >> 16));
    kernel->set_regs(56, (scale_a.x));
    kernel->set_regs(57, (c10::Half(1.0).x));  // scale_b
    kernel->set_regs(58, (scale_r.x));
    kernel->set_regs(59, (clip_max.x));
    kernel->set_regs(60, (clip_min.x));
    kernel->set_regs(61, (uint16_t)0x1);  // SPM mode flag
    kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
    kernel->set_regs(63, (uint16_t)(op_info.custom_op));
  };

  Kernel_t* kernel = GET_KERNEL(KernelId::BINARY_SCALAR);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_scalar SPM kernel");
  kernel->reset_regs();
  setup_regs(kernel);

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1},
                    core_list);
}

// Exact, in-place 27B TP8 GDN broadcasts. The shared head program can select
// only FP16 ADD or MUL, and both other programs have fixed FP16 arithmetic.
void rpu_launch_q3527_gdn_arithmetic_spm_kernel(
    Q3527GdnArithmetic op, uint32_t broadcast_spm, uint32_t inplace_spm) {
  KernelId id;
  uint16_t n, c, grid_x = 1, p10 = 0, p11 = 0, p12 = 0, p13 = 0, alu;
  switch (op) {
    case Q3527GdnArithmetic::HeadBias:
    case Q3527GdnArithmetic::HeadScale:
      id = KernelId::Q3527_GDN_HEAD_BIAS_OR_SCALE;
      n = 256; c = 6; p10 = n * c * 2; p12 = n; p13 = n;
      alu = op == Q3527GdnArithmetic::HeadBias ? 0 : 2;
      break;
    case Q3527GdnArithmetic::DecayDifference:
      id = KernelId::Q3527_GDN_DECAY_SUB;
      n = 64; c = 64; grid_x = 24; p10 = 1024; p11 = n; alu = 1;
      break;
    case Q3527GdnArithmetic::StateScale:
      id = KernelId::Q3527_GDN_STATE_SCALE;
      n = 6; c = 16384; grid_x = c / 256; p10 = n; p11 = 256; alu = 2;
      break;
    default:
      TORCH_CHECK(false, "Invalid 27B GDN arithmetic operation");
  }
  auto* kernel = GET_KERNEL(id);
  TORCH_CHECK(kernel, "27B direct GDN arithmetic program is unavailable");
  kernel->reset_regs();
  // The SDK chooses the GP write width from the C++ value type. These
  // consecutive GP registers hold individual 16-bit operands.
  const auto set_gp = [kernel](uint16_t index, uint16_t value) {
    TORCH_CHECK(kernel->set_regs(index, value) == kKernelRegOk,
                "27B direct GDN: SDK rejected GP register ", index);
  };
  set_gp(0, n);
  set_gp(1, uint16_t{0});
  set_gp(2, c);
  set_gp(3, uint16_t{0});
  for (const auto& [base, address] : {std::pair<int, uint32_t>{4, broadcast_spm},
                                     {6, inplace_spm}, {8, inplace_spm}}) {
    set_gp(base, static_cast<uint16_t>(address));
    set_gp(base + 1, static_cast<uint16_t>(address >> 16));
  }
  set_gp(10, p10);
  set_gp(11, p11);
  if (id == KernelId::Q3527_GDN_HEAD_BIAS_OR_SCALE) {
    set_gp(12, p12);
    set_gp(13, p13);
  }
  for (int reg = 56; reg <= 60; ++reg) set_gp(reg, uint16_t{0x3c00});
  set_gp(61, uint16_t{1});
  set_gp(62, static_cast<uint16_t>((alu << 9) | FP16_RAB_DATA_TYPE_CFG));
  set_gp(63, uint16_t{0});
  set_gp(64, grid_x);
  set_gp(65, uint16_t{1});
  set_gp(66, uint16_t{1});
  auto* queue = GET_QUEUE(8);
  queue->set_broadcast_mode(true);
  queue->enqueu_kernel(*kernel, {grid_x, 1, 1}, {0, 1, 2, 3, 4, 5, 6, 7});
}

// ==================== Nx1_NxC SPM Kernel ====================
// input_a is (N, 1), input_b is (N, C), output is (N, C)
// When is_bopa=false: computes A op B (small op large)
// When is_bopa=true:  computes B op A (large op small), used for non-commutative ops
// Supports in-place: output_spm_addr can be same as b_spm_addr
void rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
    uint32_t a_spm_addr,               // SPM input A address [N, 1]
    uint32_t b_spm_addr,               // SPM input B address [N, C]
    uint32_t output_spm_addr,          // SPM output address [N, C]
    int64_t n,                         // N dimension
    int64_t c,                         // C dimension
    c10::Half alpha_f,
    ValuOpType op_type,
    bool is_bopa,
    int num_cores)                     // participating cores (default 8)
{
  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES_BINARY,
              "Nx1_NxC spm: num_cores must be in [1,", NUM_CORES_BINARY,
              "], got ", num_cores);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i) core_list.push_back((uint8_t)i);
  // ---- V2 tile-based path (C not v16-aligned, or C>1024, or N>8192) ----
  // Mirror the runtime dispatch (ConvertEltwiseBinary, Nx1_NxC branch): the v16/v256 "batch"
  // path below packs C into VLM (max_possible_loopcnt = VLM_ENTRIES/(c/16+1)); for large C
  // (e.g. GDN recurrent `state *= exp(g_last)` with c=Dk·Dv=16384) that goes to 0 → div-by-zero
  // → garbage regs → corrupt output. The runtime routes such shapes to ConvertEltwiseBinary_
  // Nx1_NxC_V2 (binary_Nx1_NxC_tileN/tileC), which tiles both N and C. reg0-1=n, reg2-3=c (u32);
  // reg10=last_blk_n, reg11=last_blk_c (u16); grid {blk_cnt_x=⌈c/256⌉, blk_cnt_y=⌈n/256⌉, 1}.
  if (c % 16 != 0 || c > 1024 || n > 8192) {
    const bool tile_c = (c >= 256);
    std::string kname = std::string("binary_Nx1_NxC_") +
                        (tile_c ? "tileC" : "tileN") + (is_bopa ? "_bopa" : "");
    if (tile_c && !is_bopa) {
      TORCH_CHECK(supports_binary_tile_comparison_dispatch(op_type),
                  kname, ": unsupported binary operation ", static_cast<int>(op_type));
    }
    Kernel_t* kernel = RpuKernelGraph::active().get_kernel_reset(kname);
    TORCH_CHECK(kernel != nullptr, "Failed to get ", kname, " kernel");

    int64_t blk_cnt_x, blk_cnt_y;
    if (tile_c) {
      blk_cnt_x = CeilDiv(c, (int64_t)256);
      blk_cnt_y = CeilDiv(n, (int64_t)256);
      const int64_t last_blk_n = n - (blk_cnt_y - 1) * 256;
      const int64_t last_blk_c = c - (blk_cnt_x - 1) * 256;
      kernel->set_regs(10, (uint16_t)last_blk_n);
      kernel->set_regs(11, (uint16_t)last_blk_c);
    } else {  // tileN
      blk_cnt_x = 1;
      blk_cnt_y = CeilDiv(n, (int64_t)256);
      const int64_t last_blk_n = n - (blk_cnt_y - 1) * 256;
      kernel->set_regs(10, (uint16_t)last_blk_n);
      kernel->set_regs(11, (uint16_t)0);
    }
    kernel->set_regs(0, (uint16_t)(n & 0xFFFF));
    kernel->set_regs(1, (uint16_t)((n >> 16) & 0xFFFF));
    kernel->set_regs(2, (uint16_t)(c & 0xFFFF));
    kernel->set_regs(3, (uint16_t)((c >> 16) & 0xFFFF));
    kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
    kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
    kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
    kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
    kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
    kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));
    // eltwise common (regs 56-63) — imm3/imm4 = 1.0 per runtime COMMON_ELTWISE_BINARY_INIT.
    c10::Half scale_a = 1.0, scale_b = alpha_f, scale_r = 1.0, imm3 = 1.0, imm4 = 1.0;
    kernel->set_regs(56, scale_a.x);
    kernel->set_regs(57, scale_b.x);
    kernel->set_regs(58, scale_r.x);
    kernel->set_regs(59, imm3.x);
    kernel->set_regs(60, imm4.x);
    kernel->set_regs(61, (uint16_t)0x1);
    const auto& op_info = get_valu_op_info(op_type);
    kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
    kernel->set_regs(63, (uint16_t)(op_info.custom_op));
    kernel->set_regs(64, (uint16_t)blk_cnt_x);
    kernel->set_regs(65, (uint16_t)blk_cnt_y);
    kernel->set_regs(66, (uint16_t)1);

    auto* wq = GET_QUEUE(num_cores);
    wq->set_broadcast_mode(true);
    wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt_x, (uint16_t)blk_cnt_y, (uint16_t)1},
                      core_list);
    return;
  }

  size_t dwidth = sizeof(c10::Half);

  bool C256 = (c == 256);

  size_t c_loopcnt, vlm_b, normal_blk_loopcnt, blk_cnt, last_blk_loopcnt;
  uint32_t block_data_stride;

  // For v16 kernel: thread_params stores per-thread loop counts
  uint16_t thread_params[WARP_SIZE] = {0};
  int64_t rmd_threads = 0;

  if (C256) {
    c_loopcnt = 1;
    vlm_b = 1;
    normal_blk_loopcnt = 256;
    blk_cnt = CeilDiv(n, normal_blk_loopcnt);
    last_blk_loopcnt = n - normal_blk_loopcnt * (blk_cnt - 1);
    block_data_stride = normal_blk_loopcnt * dwidth;  // SPM: not shifted
  } else {
    size_t max_possible_loopcnt = VLM_ENTRIES / (c / THD_VECTOR_SIZE + 1);
    blk_cnt = CeilDiv(n, max_possible_loopcnt * WARP_SIZE);
    c_loopcnt = c / THD_VECTOR_SIZE;
    vlm_b = max_possible_loopcnt;
    normal_blk_loopcnt = CeilDiv(n, WARP_SIZE * blk_cnt);
    block_data_stride = normal_blk_loopcnt * WARP_SIZE * dwidth;  // SPM: not shifted

    int64_t remain_data = n - normal_blk_loopcnt * WARP_SIZE * (blk_cnt - 1);
    last_blk_loopcnt = remain_data / WARP_SIZE;
    rmd_threads = remain_data % WARP_SIZE;

    for (int i = 0; i < WARP_SIZE; i++) {
      thread_params[i] = (uint16_t)last_blk_loopcnt;
      if (i < rmd_threads) {
        thread_params[i] += 1;
      }
    }
  }

  // Get SPM kernel (no _DDR suffix)
  Kernel_t* kernel;
  if (is_bopa) {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_NX1_NXC256_BATCH_BOPA)
        : GET_KERNEL(KernelId::BINARY_NX1_NXC_V16_BATCH_BOPA);
  } else {
    kernel = C256
        ? GET_KERNEL(KernelId::BINARY_NX1_NXC256_BATCH)
        : GET_KERNEL(KernelId::BINARY_NX1_NXC_V16_BATCH);
  }
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_Nx1_NxC SPM kernel from cache");
  kernel->reset_regs();

  auto* wq = GET_QUEUE(num_cores);

  // SPM addresses (32-bit, NOT shifted)
  kernel->set_regs(0, (uint16_t)normal_blk_loopcnt);
  if (C256) {
    kernel->set_regs(2, (uint16_t)last_blk_loopcnt);
  }
  kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
  kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
  kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));
  kernel->set_regs(10, (uint16_t)(block_data_stride & 0xFFFF));
  kernel->set_regs(11, (uint16_t)(block_data_stride >> 16));
  kernel->set_regs(12, (uint16_t)c_loopcnt);
  kernel->set_regs(13, (uint16_t)vlm_b);

  // For v16 kernel, set SCM args with per-thread loop counts
  if (!C256) {
    for (int i = 0; i < WARP_SIZE; i++) {
      rpu_set_legacy_scm_u16_checked(
          kernel, (uint32_t)i + 4096, thread_params[i],
          "eltwise binary SPM");
    }
  }

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  kernel->set_regs(56, scale_a.x);
  kernel->set_regs(57, scale_b.x);
  kernel->set_regs(58, scale_r.x);
  kernel->set_regs(59, clip_max.x);
  kernel->set_regs(60, clip_min.x);
  kernel->set_regs(61, (uint16_t)0x1);  // SPM mode flag

  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

  // Broadcast mode over the requested cores (每核在自己的 SPM 切片上跑同一段指令)。
  wq->set_broadcast_mode(true);
  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1},
                    core_list);
}

// ==================== 1xC_NxC SPM Kernel ====================
// input_a is (1, C), input_b is (N, C), output is (N, C)
// When is_bopa=false: computes A op B (small op large)
// When is_bopa=true:  computes B op A (large op small), used for non-commutative ops
// Supports in-place: output_spm_addr can be same as b_spm_addr
//
// DISPATCH (mirrors rhino-runtime ConvertEltwiseBinary, 1xC_NxC branch,
// schemas/src/kernel_wrapper/r1/eltwise_binary.cc:726-733): the v16/v256 "batch"
// kernels below iterate C in whole v16 vectors (c_loopcnt = c/16 or c/256), so
// they REQUIRE c%16==0 and SILENTLY NO-OP when c<16 (c_loopcnt truncates to 0,
// leaving in-place output == input). For c not v16-aligned, or c>1024, or
// n>8192, the runtime instead routes to the tile-based V2 kernel
// (binary_1xC_NxC_tileN/tileC = ConvertEltwiseBinary_1xC_NxC_V2), which passes C
// as a RAW element count and tiles only over N. GDN prep's dt_bias +/ neg_exp_A
// EWa is [1,vg_c] op [L,vg_c] with vg_c=4 -> hits this V2 path.
void rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
    uint32_t a_spm_addr,               // SPM input A address [1, C]
    uint32_t b_spm_addr,               // SPM input B address [N, C]
    uint32_t output_spm_addr,          // SPM output address [N, C]
    int64_t n,                         // N dimension
    int64_t c,                         // C dimension
    c10::Half alpha_f,
    ValuOpType op_type,
    bool is_bopa,
    int num_cores)
{
  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES_BINARY,
              "SPM binary: num_cores must be in [1,8], got ", num_cores);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i)
    core_list.push_back(static_cast<uint8_t>(i));
  // ---- V2 tile-based path (C not v16-aligned, or C>1024, or N>8192) ----
  // 1:1 port of ConvertEltwiseBinary_1xC_NxC_V2. Reg layout follows the runtime:
  // reg0-1 = n (u32), reg2-3 = c (u32), reg10-11 = blk_stride (u32),
  // reg12 = normal_blk_n, reg13 = last_blk_n (tileN only), reg4-9 = a/b/out addrs,
  // reg56-63 = eltwise_common_init. tile_c = c>=256 -> tileC (tile over C), else
  // tileN (tile over N). a is always the [1,C] operand, b the [N,C] (is_bopa only
  // selects the op-order kernel variant, matching the v16/v256 branch below).
  if (c % 16 != 0 || c > 1024 || n > 8192) {
    const bool tile_c = (c >= 256);
    std::string kname = std::string("binary_1xC_NxC_") +
                        (tile_c ? "tileC" : "tileN") + (is_bopa ? "_bopa" : "");
    if (!tile_c && !is_bopa) {
      TORCH_CHECK(supports_binary_tile_comparison_dispatch(op_type),
                  kname, ": unsupported binary operation ", static_cast<int>(op_type));
    }
    // Graph-aware fetch (NOT raw KernelCache::get_kernel) so the launch records
    // into the fused graph. See [[spm-kernel-graph-recordable-fetch]].
    Kernel_t* kernel = RpuKernelGraph::active().get_kernel_reset(kname);
    TORCH_CHECK(kernel != nullptr, "Failed to get ", kname, " kernel");

    int64_t blk_cnt;
    if (tile_c) {
      blk_cnt = CeilDiv(c, (int64_t)256);
      const uint32_t blk_stride = (uint32_t)(256 * sizeof(c10::Half));
      kernel->set_regs(10, (uint16_t)(blk_stride & 0xFFFF));
      kernel->set_regs(11, (uint16_t)(blk_stride >> 16));
    } else {
      blk_cnt = std::min<int64_t>(CeilDiv(n, (int64_t)256), 32);
      const int64_t normal_blk_n = n / blk_cnt;
      const int64_t last_blk_n   = n - (blk_cnt - 1) * normal_blk_n;
      const uint32_t blk_stride  = (uint32_t)(normal_blk_n * c * sizeof(c10::Half));
      kernel->set_regs(10, (uint16_t)(blk_stride & 0xFFFF));
      kernel->set_regs(11, (uint16_t)(blk_stride >> 16));
      kernel->set_regs(12, (uint16_t)normal_blk_n);
      kernel->set_regs(13, (uint16_t)last_blk_n);
    }
    kernel->set_regs(0, (uint16_t)(n & 0xFFFF));
    kernel->set_regs(1, (uint16_t)((n >> 16) & 0xFFFF));
    kernel->set_regs(2, (uint16_t)(c & 0xFFFF));
    kernel->set_regs(3, (uint16_t)((c >> 16) & 0xFFFF));
    kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
    kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
    kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
    kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
    kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
    kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));
    // eltwise common (regs 56-63) — ported EXACTLY from the runtime COMMON_ELTWISE_BINARY_INIT
    // (wrapper_util.h), NOT the other backend launchers' hand-rolled version. KEY DIFFERENCE:
    // reg59/60 are imm3/imm4 = 1.0 in the runtime macro, whereas the Bx1xC/Nx1/v16 launchers
    // set them to clip_max/clip_min = 0.0. The tile kernels read imm3/imm4 in their VALU config;
    // feeding 0.0 makes the MUL produce garbage (decay tril-mul: ±691 instead of the masked diff).
    c10::Half scale_a = 1.0, scale_b = alpha_f, scale_r = 1.0, imm3 = 1.0, imm4 = 1.0;
    kernel->set_regs(56, scale_a.x);
    kernel->set_regs(57, scale_b.x);
    kernel->set_regs(58, scale_r.x);
    kernel->set_regs(59, imm3.x);
    kernel->set_regs(60, imm4.x);
    kernel->set_regs(61, (uint16_t)0x1);
    const auto& op_info = get_valu_op_info(op_type);
    kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
    kernel->set_regs(63, (uint16_t)(op_info.custom_op));
    // reg64-66 = grid dims (param[64]=blk_cnt in eltwise_common_init / COMMON_ELTWISE_BINARY_INIT).
    // The V2 tile kernels READ blk_cnt from reg64 (NOT just the enqueu grid); leaving it 0 runs
    // ZERO blocks → the op silently no-ops. This is what broke the decay tril-mul (tileC, blk_cnt=16
    // → upper triangle unmasked → exp overflow). Mirror the Bx1xC launcher which sets these.
    kernel->set_regs(64, (uint16_t)blk_cnt);
    kernel->set_regs(65, (uint16_t)1);
    kernel->set_regs(66, (uint16_t)1);

    auto* wq = GET_QUEUE(num_cores);
    wq->set_broadcast_mode(true);
    wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1},
                      core_list);
    return;
  }

  size_t dwidth = sizeof(c10::Half);

  bool C256 = (c % 256 == 0);

  size_t c_loopcnt, vlm_b, normal_blk_loopcnt, blk_cnt, last_blk_loopcnt;
  uint32_t block_data_stride;

  // For v16 kernel: thread_params stores per-thread loop counts
  uint16_t thread_params[WARP_SIZE] = {0};
  int64_t rmd_threads = 0;

  blk_cnt = CeilDiv(n * c, (VLM_ENTRIES - 2 * CeilDiv(c, THD_VECTOR_SIZE)) * WARP_VECTOR_SIZE);

  if (C256) {
    c_loopcnt = c / WARP_VECTOR_SIZE;
    vlm_b = c_loopcnt;
    normal_blk_loopcnt = CeilDiv(n, blk_cnt);
    last_blk_loopcnt = n - normal_blk_loopcnt * (blk_cnt - 1);
    block_data_stride = normal_blk_loopcnt * dwidth;  // SPM: not shifted
  } else {
    c_loopcnt = c / THD_VECTOR_SIZE;
    vlm_b = c_loopcnt;
    normal_blk_loopcnt = CeilDiv(n, WARP_SIZE * blk_cnt);
    block_data_stride = normal_blk_loopcnt * WARP_SIZE * dwidth;  // SPM: not shifted

    int64_t remain_data = n - normal_blk_loopcnt * WARP_SIZE * (blk_cnt - 1);
    last_blk_loopcnt = remain_data / WARP_SIZE;
    rmd_threads = remain_data % WARP_SIZE;

    for (int i = 0; i < WARP_SIZE; i++) {
      thread_params[i] = (uint16_t)last_blk_loopcnt;
      if (i < rmd_threads) {
        thread_params[i] += 1;
      }
    }
  }

  // Determine kernel ID
  KernelId kid;
  if (is_bopa) {
    kid = C256 ? KernelId::BINARY_1XC_NXC_V256_BATCH_BOPA
               : KernelId::BINARY_1XC_NXC_V16_BATCH_BOPA;
  } else {
    kid = C256 ? KernelId::BINARY_1XC_NXC_V256_BATCH
               : KernelId::BINARY_1XC_NXC_V16_BATCH;
  }

  c10::Half scale_a = 1.0;
  c10::Half scale_b = alpha_f;
  c10::Half scale_r = 1.0;
  c10::Half clip_min = 0.0;
  c10::Half clip_max = 0.0;
  const auto& op_info = get_valu_op_info(op_type);

  // Copy thread_params for lambda capture (v16 kernel only)
  std::array<uint16_t, 32> tp_arr{};
  if (!C256) {
    for (int i = 0; i < WARP_SIZE; i++) tp_arr[i] = thread_params[i];
  }

  auto setup_regs = [=](Kernel_t* kernel) {
    kernel->set_regs(0, (uint16_t)normal_blk_loopcnt);
    if (C256) {
      kernel->set_regs(2, (uint16_t)last_blk_loopcnt);
    }
    kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
    kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
    kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
    kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
    kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
    kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));
    kernel->set_regs(10, (uint16_t)(block_data_stride & 0xFFFF));
    kernel->set_regs(11, (uint16_t)(block_data_stride >> 16));
    kernel->set_regs(12, (uint16_t)c_loopcnt);
    kernel->set_regs(13, (uint16_t)vlm_b);
    if (!C256) {
      for (int i = 0; i < WARP_SIZE; i++) {
        rpu_set_legacy_scm_u16_checked(
            kernel, (uint32_t)i + 4096, tp_arr[i],
            "eltwise binary 1xC SPM");
      }
    }
    kernel->set_regs(56, scale_a.x);
    kernel->set_regs(57, scale_b.x);
    kernel->set_regs(58, scale_r.x);
    kernel->set_regs(59, clip_max.x);
    kernel->set_regs(60, clip_min.x);
    kernel->set_regs(61, (uint16_t)0x1);
    kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
    kernel->set_regs(63, (uint16_t)(op_info.custom_op));
  };

  Kernel_t* kernel = GET_KERNEL(kid);
  TORCH_CHECK(kernel != nullptr, "Failed to get binary_1xC_NxC SPM kernel");
  kernel->reset_regs();
  setup_regs(kernel);

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1},
                    core_list);
}

// ==================== Bx1xC_BxNxC middle-broadcast SPM Kernel ====================
// A = [B, 1, C] broadcasts across the MIDDLE axis against B_in = [B, N, C]:
//   out[g, i, j] = A[g, 0, j] op B_in[g, i, j]   (the i-axis is broadcast)
// is_bopa=false → A op B_in ; is_bopa=true → B_in op A (for non-commutative ops).
// This is the one broadcast shape the Nx1_NxC / 1xC_NxC launchers cannot express
// (a "1" sandwiched in a non-leading, non-last axis). Needed by the GDN prefill
// chunk decay-mask step (gdn_graph.cc:270): decay_mask[H,N,C,C] - g_cumsum[H,N,1,C]
// → fold the leading H,N into the batch ⇒ [HN, C, C] op [HN, 1, C].
// Kernel "binary_Bx1xC_BxNxC_tileN/tileC(_bopa)" (default ref, lazy-loaded).
// Register layout transliterated 1:1 from
// EltwiseBinaryV2Generator.get_config_Bx1xC_BxNxC (+ eltwise_common_init regs 56-63).
void rpu_launch_eltwise_binary_Bx1xC_BxNxC_spm_kernel(
    uint32_t a_spm_addr,       // [B, 1, C]
    uint32_t b_spm_addr,       // [B, N, C]
    uint32_t output_spm_addr,  // [B, N, C]
    int64_t bsz, int64_t n, int64_t c,
    c10::Half alpha_f, ValuOpType op_type, bool is_bopa,
    int num_cores)
{
  TORCH_CHECK(num_cores >= 1 && num_cores <= NUM_CORES_BINARY,
              "SPM binary: num_cores must be in [1,8], got ", num_cores);
  std::vector<uint8_t> core_list;
  for (int i = 0; i < num_cores; ++i)
    core_list.push_back(static_cast<uint8_t>(i));
  // tile_method: tileN valid when c<=1024, tileC valid when n<=1024 (generator).
  const bool use_tileN = (c <= 1024);
  TORCH_CHECK(use_tileN || n <= 1024,
              "Bx1xC: need c<=1024 (tileN) or n<=1024 (tileC); got n=", n, " c=", c);
  std::string kname = std::string("binary_Bx1xC_BxNxC_") +
                      (use_tileN ? "tileN" : "tileC") + (is_bopa ? "_bopa" : "");
  if (use_tileN && is_bopa) {
    TORCH_CHECK(supports_binary_tile_comparison_dispatch(op_type),
                kname, ": unsupported binary operation ", static_cast<int>(op_type));
  }
  // Graph-aware fetch (NOT raw KernelCache::get_kernel) so the launch records into the
  // fused graph; the raw fetch breaks recording -> "kernel launched without KernelId
  // or kernel_name path" -> PASSTHROUGH fallback. See [[spm-kernel-graph-recordable-fetch]].
  Kernel_t* kernel = RpuKernelGraph::active().get_kernel_reset(kname);
  TORCH_CHECK(kernel != nullptr, "Failed to get ", kname, " kernel");

  int64_t blk_cnt_n, blk_cnt_c;
  if (use_tileN) {
    const int64_t normal_blk_n = 1024;
    blk_cnt_n = CeilDiv(n, normal_blk_n);
    blk_cnt_c = 1;
    const int64_t last_blk_n = n - normal_blk_n * (blk_cnt_n - 1);
    kernel->set_regs(10, (uint16_t)normal_blk_n);
    kernel->set_regs(11, (uint16_t)last_blk_n);
  } else {  // tileC
    blk_cnt_n = 1;
    blk_cnt_c = CeilDiv(c, 256);
  }

  kernel->set_regs(0, (uint16_t)(n & 0xFFFF));
  kernel->set_regs(1, (uint16_t)((n >> 16) & 0xFFFF));
  kernel->set_regs(2, (uint16_t)(c & 0xFFFF));
  kernel->set_regs(3, (uint16_t)((c >> 16) & 0xFFFF));
  kernel->set_regs(4, (uint16_t)(a_spm_addr & 0xFFFF));
  kernel->set_regs(5, (uint16_t)(a_spm_addr >> 16));
  kernel->set_regs(6, (uint16_t)(b_spm_addr & 0xFFFF));
  kernel->set_regs(7, (uint16_t)(b_spm_addr >> 16));
  kernel->set_regs(8, (uint16_t)(output_spm_addr & 0xFFFF));
  kernel->set_regs(9, (uint16_t)(output_spm_addr >> 16));

  // eltwise common (mirror the runtime COMMON_ELTWISE_BINARY_INIT macro).
  // The tile kernels consume regs 59/60 as imm3/imm4, whose neutral runtime
  // values are 1.0; treating them as zero-valued clip bounds corrupts MUL.
  c10::Half scale_a = 1.0, scale_b = alpha_f, scale_r = 1.0;
  c10::Half imm3 = 1.0, imm4 = 1.0;
  kernel->set_regs(56, scale_a.x);
  kernel->set_regs(57, scale_b.x);
  kernel->set_regs(58, scale_r.x);
  kernel->set_regs(59, imm3.x);
  kernel->set_regs(60, imm4.x);
  kernel->set_regs(61, (uint16_t)0x1);  // SPM / 2-byte element flag
  const auto& op_info = get_valu_op_info(op_type);
  kernel->set_regs(62, (uint16_t)((op_info.op << 9) | FP16_RAB_DATA_TYPE_CFG));
  kernel->set_regs(63, (uint16_t)(op_info.custom_op));

  kernel->set_regs(64, (uint16_t)bsz);        // gridDim.x = B (batch)
  kernel->set_regs(65, (uint16_t)blk_cnt_n);  // gridDim.y
  kernel->set_regs(66, (uint16_t)blk_cnt_c);  // gridDim.z

  auto* wq = GET_QUEUE(num_cores);
  wq->set_broadcast_mode(true);
  wq->enqueu_kernel(*kernel, {(uint16_t)bsz, (uint16_t)blk_cnt_n, (uint16_t)blk_cnt_c},
                    core_list);
}

// Isolated test: a=[B,1,C], b=[B,N,C]. Broadcast both to all 8 cores' SPM, run
// the 8-core kernel, read core 0 back (all cores hold identical data → core 0 is
// golden). Returns a op b (is_bopa=false) or b op a (is_bopa=true), broadcast on
// the middle axis.
at::Tensor rpu_eltwise_bx1xc_test(const at::Tensor& a, const at::Tensor& b,
                                  c10::string_view op, bool is_bopa) {
  TORCH_CHECK(a.scalar_type() == at::kHalf && b.scalar_type() == at::kHalf,
              "bx1xc_test: a/b must be fp16");
  TORCH_CHECK(a.device().type() == at::kPrivateUse1 &&
                  b.device().type() == at::kPrivateUse1,
              "bx1xc_test: tensors must be on RPU");
  TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) &&
                  a.size(1) == 1 && a.size(2) == b.size(2),
              "bx1xc_test: need a=[B,1,C], b=[B,N,C]");
  const int64_t B = b.size(0), N = b.size(1), C = b.size(2);
  auto it = str_to_enum.find(std::string(op));
  TORCH_CHECK(it != str_to_enum.end(), "bx1xc_test: unknown op ", std::string(op));
  const ValuOpType op_type = it->second;
  if (C <= 1024 && is_bopa) {
    TORCH_CHECK(supports_binary_tile_comparison_dispatch(op_type),
                "bx1xc_test: unsupported binary operation ", std::string(op));
  }
  if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();

  auto a_c = a.contiguous();
  auto b_c = b.contiguous();
  const int64_t a_bytes = a_c.numel() * 2;
  const int64_t b_bytes = b_c.numel() * 2;
  using AR = SpmAllocator::AllocRequest;
  auto offsets = SPM_ALLOC.alloc_temporary_aliased({
      AR{a_bytes, 1, 2},  // a [B,1,C]
      AR{b_bytes, 1, 2},  // b [B,N,C]
      AR{b_bytes, 2, 3},  // out [B,N,C]
  });
  const uint32_t a_addr   = SPM_ALLOC.addr(0, offsets[0]);
  const uint32_t b_addr   = SPM_ALLOC.addr(0, offsets[1]);
  const uint32_t out_addr = SPM_ALLOC.addr(0, offsets[2]);

  // broadcast inputs to all 8 cores (the kernel runs 8-core broadcast)
  rpu_launch_ddr_broadcast_spm_dma_immediate(
      const_cast<c10::Half*>(a_c.data_ptr<c10::Half>()), a_c.numel(), a_addr, 8);
  rpu_launch_ddr_broadcast_spm_dma_immediate(
      const_cast<c10::Half*>(b_c.data_ptr<c10::Half>()), b_c.numel(), b_addr, 8);
  rpu_launch_eltwise_binary_Bx1xC_BxNxC_spm_kernel(
      a_addr, b_addr, out_addr, B, N, C, c10::Half(1.0f), op_type, is_bopa);

  auto output = at::empty_like(b_c);
  rpu_launch_spm_copy_ddr_dma_immediate(out_addr, output.data_ptr<c10::Half>(),
                                        b_c.numel());
  SPM_ALLOC.reset_temporary();
  return output;
}

// ==================== Convenience Wrappers ====================

// Convenience wrapper for element-wise multiply (used in MLP: gate * up)
void rpu_launch_eltwise_mul_spm_kernel(
    uint32_t a_spm_addr,               // First operand SPM address
    uint32_t b_spm_addr,               // Second operand SPM address
    uint32_t output_spm_addr,          // Output SPM address
    int64_t num_elements,              // Total elements per core
    int num_cores)                     // Participating core prefix
{
  rpu_launch_eltwise_binary_spm_kernel(
      a_spm_addr, b_spm_addr, output_spm_addr,
      num_elements, ValuOpType::MUL, c10::Half(1.0), num_cores);
}

// Convenience wrapper for element-wise add (used in residual connections)
void rpu_launch_eltwise_add_spm_kernel(
    uint32_t a_spm_addr,               // First operand SPM address
    uint32_t b_spm_addr,               // Second operand SPM address
    uint32_t output_spm_addr,          // Output SPM address
    int64_t num_elements,              // Total elements per core
    c10::Half alpha,                   // Scale for B: out = A + alpha * B
    int num_cores)                     // Participating core prefix
{
  rpu_launch_eltwise_binary_spm_kernel(
      a_spm_addr, b_spm_addr, output_spm_addr,
      num_elements, ValuOpType::ADD, alpha, num_cores);
}

// Convenience wrapper for element-wise sub
void rpu_launch_eltwise_sub_spm_kernel(
    uint32_t a_spm_addr,
    uint32_t b_spm_addr,
    uint32_t output_spm_addr,
    int64_t num_elements,
    c10::Half alpha,
    int num_cores)
{
  rpu_launch_eltwise_binary_spm_kernel(
      a_spm_addr, b_spm_addr, output_spm_addr,
      num_elements, ValuOpType::SUB, alpha, num_cores);
}

// Convenience wrapper for element-wise div
void rpu_launch_eltwise_div_spm_kernel(
    uint32_t a_spm_addr,
    uint32_t b_spm_addr,
    uint32_t output_spm_addr,
    int64_t num_elements)
{
  rpu_launch_eltwise_binary_spm_kernel(
      a_spm_addr, b_spm_addr, output_spm_addr,
      num_elements, ValuOpType::DIV, c10::Half(1.0));
}

// Convenience wrapper for element-wise pow
void rpu_launch_eltwise_pow_spm_kernel(
    uint32_t a_spm_addr,
    uint32_t b_spm_addr,
    uint32_t output_spm_addr,
    int64_t num_elements)
{
  rpu_launch_eltwise_binary_spm_kernel(
      a_spm_addr, b_spm_addr, output_spm_addr,
      num_elements, ValuOpType::POW, c10::Half(1.0));
}
