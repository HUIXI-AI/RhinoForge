#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>
#include <optional>
#include <vector>

namespace qwen4 {
// Internal entry points on the existing decoder. Private greedy calls can
// pass tensors directly instead of building JIT lists for every token. The
// same implementations and graph locks serve both this API and TorchScript.
struct TypedDecode {
    using T = at::Tensor;
    using List = std::vector<T>;
    virtual ~TypedDecode() = default;
    virtual List stack_ple(const T&, const T&, const List&, int64_t, const T&, bool) = 0;
    virtual List stack_update_gdn_(const T&, int64_t, int64_t, int64_t, List) = 0;
    // Internal only. A successful full-request lease has no outgoing GDN tensors.
    virtual T stack_resident(const T&, int64_t, List) = 0;
    virtual List hc_spm(const T&, const T&, const T&, const T&, const std::optional<T>&) = 0;
    virtual T choose(const T&, const List&, const List&) = 0;
};
} // namespace qwen4
