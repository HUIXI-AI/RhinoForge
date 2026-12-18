// Qwen4 target GDN on the R1 host. The recurrent state stays in FP32.
// Each worker owns complete heads. Only the first token reads the caller's
// state, so reusing a prefix never mutates the saved snapshot.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/library.h>

at::Tensor qwen4_gate_cpu(const at::Tensor& x, const at::Tensor& weight);

namespace {
constexpr int heads = 32, dim = 128, tile = 32;

void check(const at::Tensor& value, at::IntArrayRef shape) {
    TORCH_CHECK(value.device().is_cpu() && value.scalar_type() == at::kFloat && value.is_contiguous() &&
                value.sizes().equals(shape), "Qwen4 GDN expects contiguous CPU FP32 operands");
}

// Each tile carries a set of output columns through every input token. The
// inner key dimension stays in canonical order for FP32 accumulation.
void update_gdn_tile(const float* input, float* state, const float* key, const float* query,
                     const float* value, float decay, float beta, float* output) {
    alignas(64) float prediction[tile]{}, residual[tile], projected[tile]{};
    for (int k = 0; k < dim; ++k) {
        const float* source = input + k * dim;
        float* destination = state + k * dim;
        const float coeff = key[k];
        #pragma omp simd
        for (int col = 0; col < tile; ++col) {
            destination[col] = source[col] * decay;
            prediction[col] += coeff * destination[col];
        }
    }
    for (int col = 0; col < tile; ++col) residual[col] = beta * (value[col] - prediction[col]);
    for (int k = 0; k < dim; ++k) {
        float* row = state + k * dim;
        const float coeff = key[k], q = query[k];
        #pragma omp simd
        for (int col = 0; col < tile; ++col) {
            row[col] += coeff * residual[col];
            projected[col] += q * row[col];
        }
    }
    std::copy_n(projected, tile, output);
}

std::tuple<at::Tensor, at::Tensor> qwen4_gdn_cpu(
        const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
        const at::Tensor& decay, const at::Tensor& beta, const at::Tensor& carry) {
    const int64_t n = q.size(0);
    TORCH_CHECK(n > 0 && n <= 64, "Qwen4 GDN supports 1..64 rows");
    for (auto t : {&q, &k, &v}) check(*t, {n, heads, dim});
    for (auto t : {&decay, &beta}) check(*t, {n, heads});
    check(carry, {heads, dim, dim});
    auto out = at::empty_like(q);
    auto next = at::empty_like(carry);
    const auto *qp = q.data_ptr<float>(), *kp = k.data_ptr<float>();
    const auto *vp = v.data_ptr<float>(), *dp = decay.data_ptr<float>();
    const auto *bp = beta.data_ptr<float>(), *prev = carry.data_ptr<float>();
    auto *yp = out.data_ptr<float>(), *state = next.data_ptr<float>();
    at::parallel_for(0, heads, 1, [&](int64_t begin, int64_t end) {
        for (auto h = begin; h < end; ++h) {
            for (int col = 0; col < dim; col += tile) {
                const int state_offset = h * dim * dim + col;
                float* writable = state + state_offset;
                const float* readable = prev + state_offset;
                for (int64_t token = 0; token < n; ++token) {
                    const auto head = token * heads + h;
                    const auto offset = head * dim;
                    update_gdn_tile(readable, writable, kp + offset, qp + offset, vp + offset + col,
                                    dp[head], bp[head], yp + offset + col);
                    readable = writable;
                }
            }
        }
    });
    return {out, next};
}

// One continuing decode step. Coefficients are transposed once at weight
// preparation. Neither the input history nor the state may alias a new prefix.
std::tuple<at::Tensor, at::Tensor, at::Tensor> qwen4_gdn_step_cpu(
        const at::Tensor& x, const at::Tensor& projected, const at::Tensor& history,
        const at::Tensor& carry, const at::Tensor& conv, const at::Tensor& ab,
        const at::Tensor& rate, const at::Tensor& bias, const at::Tensor& norm) {
    check(x, {1, 2048});
    check(projected, {1, 12288});
    check(history, {3, 8192});
    check(carry, {heads, dim, dim});
    check(conv, {4, 8192});
    check(ab, {2048, 64});
    check(rate, {heads});
    check(bias, {heads});
    check(norm, {dim});

    const auto current = projected.narrow(1, 0, 8192).reshape({1,8192});
    const auto z = projected.narrow(1, 8192, 4096);
    const auto next_history = at::cat({history.narrow(0, 1, 2), current}, 0);
    auto filtered = history[0] * conv[0];
    for (int i = 1; i <= 3; ++i) {
        const auto data = i == 3 ? current[0] : history[i];
        filtered.add_(data * conv[i]);
    }
    auto rows = at::silu_(filtered).view({64, dim});
    auto normalize_pair = [&](int begin) {
        const auto raw = rows.narrow(0, begin, 16);
        auto normalized = raw * raw.square().sum(-1, true).add_(1e-6).rsqrt_();
        return normalized.unsqueeze(1).expand({16, 2, dim}).contiguous().view({1, heads, dim});
    };
    auto q = normalize_pair(0).div_(std::sqrt(128.0)), k = normalize_pair(16);
    auto v = rows.narrow(0, 32, heads).unsqueeze(0);
    auto gates = qwen4_gate_cpu(x, ab);
    auto decay = at::softplus(gates.narrow(1, 0, heads).add_(bias)).mul_(rate).exp_();
    auto beta = gates.narrow(1, heads, heads).sigmoid_();
    auto [y, state] = qwen4_gdn_cpu(q, k, v, decay, beta, carry);
    auto inv = y.square().mean(-1, true).add_(1e-6).rsqrt_();
    auto result = y.mul_(inv).mul_(norm).view({1, 4096}).mul_(z.sigmoid());
    return {result, next_history, state};
}
} // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.def("qwen4_gdn_cpu(Tensor q, Tensor k, Tensor v, Tensor decay, Tensor beta, Tensor carry) -> (Tensor, Tensor)",
          TORCH_FN(qwen4_gdn_cpu));
    m.def("qwen4_gdn_step_cpu(Tensor x, Tensor projected, Tensor history, Tensor carry, "
          "Tensor conv, Tensor ab, Tensor rate, Tensor bias, Tensor norm) -> (Tensor, Tensor, Tensor)",
          TORCH_FN(qwen4_gdn_step_cpu));
}
