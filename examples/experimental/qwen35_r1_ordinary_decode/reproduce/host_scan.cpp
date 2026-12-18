#include <ATen/ATen.h>
#include <torch/library.h>

#include "rpu_helpers.h"
#include "head_scan.h"

namespace {

at::Tensor qwen35_m1_exact_top1(const at::Tensor& logits) {
    TORCH_CHECK(logits.dim() == 2 && logits.size(0) == 1 && logits.size(1) == 248320 &&
                    logits.scalar_type() == at::kHalf && logits.is_contiguous(),
                "Qwen3.5 host scan expects one full FP16 vocabulary");
    const auto cpu = logits.device().is_cpu() ? logits : rpu_to_cpu_zerocopy(logits, /*flush=*/true);
    const auto index = qwen_m1::exact_top1(cpu.data_ptr<c10::Half>(), 248320);
    TORCH_CHECK(index >= 0, "FP16 vocabulary scan returned no maximum");
    auto out = at::empty({1}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
    *out.data_ptr<int64_t>() = index;
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.def("qwen35_m1_exact_top1(Tensor logits) -> Tensor", TORCH_FN(qwen35_m1_exact_top1));
}
