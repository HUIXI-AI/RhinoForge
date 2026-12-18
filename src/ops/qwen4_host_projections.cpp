// Host-only single-row helpers for the Qwen4 TP8 decoder.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace {
using Tensor = at::Tensor;
constexpr int channels = 2048, streams = 4, row_width = streams * channels;

void check_fp32(const Tensor& t, at::IntArrayRef shape) {
    TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kFloat && t.is_contiguous() &&
                t.sizes().equals(shape), "expected a contiguous CPU FP32 tensor of shape ", shape);
}

#ifdef __aarch64__
template<int Columns>
void gate_tile(const float* inputs, const float* weight, float* output, int depth, int stride) {
    float32x4_t pieces[Columns / 4]{};
    for (int k = 0; k != depth; ++k, weight += stride) {
        const float activation = inputs[k];
        for (int j = 0; j < Columns / 4; ++j)
            pieces[j] = vfmaq_n_f32(pieces[j], vld1q_f32(weight + 4 * j), activation);
    }
    for (int j = 0; j < Columns / 4; ++j) vst1q_f32(output + j * 4, pieces[j]);
}
#endif

Tensor inverse_rms(const Tensor& t) {
    return t.square().mean(-1, true).add_(1e-6).rsqrt_();
}
}

// Final HC on the single-row target. Keep the four ATen reductions,
// then reuse their private square buffer for the normalized output.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
#endif
at::Tensor qwen4_hc_norm_m1_cpu(const Tensor& x, const Tensor& gain) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    check_fp32(x, {1, streams, channels});
    check_fp32(gain, {streams, channels});
    auto result = at::empty_like(x);
    const auto* input = x.data_ptr<float>();
    const auto* weight = gain.data_ptr<float>();
    auto* dst = result.data_ptr<float>();
    for (int i = 0; i < row_width; ++i)
        dst[i] = input[i] * input[i];
    const auto scale = result.mean(-1, true).add_(1e-6).rsqrt_();
    for (int h = 0; h < streams; ++h) {
        const float inv = scale.data_ptr<float>()[h];
        for (int i = h * channels; i < (h + 1) * channels; ++i)
            dst[i] = (input[i] * inv) * weight[i];
    }
    return result.view({1, row_width});
}

at::Tensor qwen4_gate_cpu(const Tensor& x, const Tensor& weight) {
    const bool striped = weight.dim() == 3;
    TORCH_CHECK(striped || weight.dim() == 2, "expected a K by N gate matrix");
    const int depth = striped ? channels : weight.size(0);
    const int outputs = striped ? 256 : weight.size(1);
    if (striped) {
        check_fp32(weight, {4, channels, 64});
    } else {
        TORCH_CHECK((depth == row_width && outputs == 4) ||
                    (depth == channels && (outputs == 64 || outputs == 256)), "unexpected Qwen4 gate shape");
        check_fp32(weight, {depth, outputs});
    }
    check_fp32(x, {1, depth});
#ifdef __aarch64__
    auto y = at::empty({1, outputs}, x.options());
    const float* a = x.data_ptr<float>();
    const float* w = weight.data_ptr<float>();
    float* dst = y.data_ptr<float>();
    if (outputs == 4) {
        gate_tile<4>(a, w, dst, depth, outputs);
        return y;
    }
    const int tile = striped ? 64 : 32;
    at::parallel_for(0, outputs / tile, striped ? 1 : 2, [&](int64_t first, int64_t limit) {
        for (auto t = first; t < limit; ++t) {
            const int col = tile * t;
            if (striped) gate_tile<64>(a, w + col * depth, dst + col, depth, tile);
            else gate_tile<32>(a, w + col, dst + col, depth, outputs);
        }
    });
    return y;
#else
    return at::mm(x, striped ? weight.transpose(0, 1).reshape({depth, outputs}) : weight);
#endif
}

namespace {
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
#endif
std::tuple<Tensor, Tensor> mix_ple(const Tensor& x, const Tensor& key, const Tensor& value,
                                     const Tensor& gains, const Tensor& taps, const Tensor& history, int slot) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int64_t n = x.size(0);
    TORCH_CHECK(n == 1 || n == 2 || n == 4, "invalid Qwen4 PLE rows");
    check_fp32(x, {n, streams, channels});
    check_fp32(gains, {3, streams, channels});
    check_fp32(history, {9, row_width});
    check_fp32(taps, {4, row_width});
    for (const auto* tensor : {&key, &value}) {
        TORCH_CHECK(tensor->device().is_cpu() && tensor->scalar_type() == at::kFloat &&
                    tensor->dim() == 2 && tensor->stride(1) == 1, "invalid Qwen4 PLE layout");
    }
    TORCH_CHECK(key.sizes() == at::IntArrayRef({n, row_width}) &&
                value.sizes() == at::IntArrayRef({n, channels}), "invalid Qwen4 PLE rows");

    Tensor qscale, kscale, scratch;
    if (slot >= 0) {
        TORCH_CHECK(n == 1 && slot < 9, "invalid single-row Qwen4 PLE cursor");
        // The channel dimension stays contiguous even when the projection
        // rows are slices of a larger result. Preserve ATen's reduction order.
        auto squares = at::empty({2, streams, channels}, x.options());
        const auto* q = x.data_ptr<float>();
        const auto* k = key.data_ptr<float>();
        auto* sq = squares.data_ptr<float>();
        for (int i = 0; i < row_width; ++i) {
            sq[i] = q[i] * q[i];
            sq[row_width + i] = k[i] * k[i];
        }
        auto scales = squares.mean(-1, true).add_(1e-6);
        // Preserve the previous four-lane rsqrt geometry on every CPU.
        qscale = scales.narrow(0, 0, 1).rsqrt_();
        kscale = scales.narrow(0, 1, 1).rsqrt_();
        scratch = squares.narrow(0, 0, 1);
    } else {
        qscale = inverse_rms(x);
        kscale = inverse_rms(key.view_as(x));
        scratch = at::empty_like(x);
    }
    auto* work = scratch.data_ptr<float>();
    const float* g = gains.data_ptr<float>();
    for (int sample = 0; sample < n; ++sample) {
        for (int h = 0; h < streams; ++h) {
            const int head = sample * streams + h, part = h * channels;
            const auto* q = x.data_ptr<float>() + head * channels;
            const auto* k = key.data_ptr<float>() + sample * key.stride(0) + part;
            const float qi = qscale.data_ptr<float>()[head], ki = kscale.data_ptr<float>()[head];
            for (int j = 0; j < channels; ++j) {
                const float qn = (q[j] * qi) * g[row_width + part + j];
                const float kn = (k[j] * ki) * g[part + j];
                work[head * channels + j] = qn * kn;
            }
        }
    }
    auto scores = scratch.sum(-1, true).div_(std::sqrt(double(channels)));
    Tensor gate;
    if (slot >= 0) {
        auto sign = scores.sign();
        gate = scores.abs_().clamp_min_(1e-6).sqrt_().mul_(sign).sigmoid_();
    } else {
        gate = scores.abs().clamp_min_(1e-6).sqrt_().mul_(scores.sign());
        // Sigmoid uses the same four-lane geometry for every verification row.
        for (auto group : gate.unbind(0)) group.sigmoid_();
    }
    auto branch = gate * value.unsqueeze(1);
    Tensor norm;
    if (slot >= 0) {
        const float* values = branch.data_ptr<float>();
        for (int i = 0; i < row_width; ++i)
            work[i] = values[i] * values[i];
        norm = scratch.mean(-1, true).add_(1e-6).rsqrt_();
    } else {
        norm = inverse_rms(branch);
    }
    const float* old = history.data_ptr<float>();
    const float* kernel = taps.data_ptr<float>();
    if (slot >= 0) {
        // Native M1 owns the complete ring. Read tap -9 before replacing
        // its slot. Keep separate FP32 products and the original tap order.
        auto* dst = history.data_ptr<float>() + slot * row_width;
        const auto* b = old + (slot + 3) % 9 * row_width;
        const auto* c = old + (slot + 6) % 9 * row_width;
        const auto* activations = branch.data_ptr<float>();
        for (int h = 0; h < streams; ++h) {
            const float scale = norm.data_ptr<float>()[h];
            for (int j = h * channels; j < (h + 1) * channels; ++j) {
                const float d = (activations[j] * scale) * g[2 * row_width + j];
                const float ab = dst[j] * kernel[j] + b[j] * kernel[row_width + j];
                const float abc = ab + c[j] * kernel[2 * row_width + j];
                work[j] = abc + d * kernel[3 * row_width + j];
                dst[j] = d;
            }
        }
        return {branch.add_(at::silu_(scratch)).add_(x), history};
    }
    auto next = at::empty_like(history);
    auto* saved = next.data_ptr<float>();
    auto* appended = saved + (9 - n) * row_width;
    std::copy_n(old + n * row_width, (9 - n) * row_width, saved);
    for (int head = 0; head < n * streams; ++head) {
        const int offset = head * channels;
        const float scale = norm.data_ptr<float>()[head];
        const float* gain = g + 2 * row_width + (head % streams) * channels;
        const float* b = branch.data_ptr<float>() + offset;
        for (int j = 0; j < channels; ++j) appended[offset + j] = (b[j] * scale) * gain[j];
    }
    // Tap offsets are -9, -6, -3, 0. Resolve the input row once per tap so
    // the fourth verification token can see its first newly appended row.
    auto history_at = [&](int sample) { return sample < 0 ? old + (sample + 9) * row_width
                                                        : static_cast<const float*>(appended + sample * row_width); };
    for (int sample = 0; sample < n; ++sample) {
        const auto* a = history_at(sample - 9);
        const auto* b = history_at(sample - 6);
        const auto* c = history_at(sample - 3);
        const auto* d = history_at(sample);
        for (int j = 0; j < row_width; ++j) {
            const float ab = a[j] * kernel[j] + b[j] * kernel[row_width + j];
            const float abc = ab + c[j] * kernel[2 * row_width + j];
            work[sample * row_width + j] = abc + d[j] * kernel[3 * row_width + j];
        }
    }
    return {branch.add_(at::silu_(scratch)).add_(x), next};
}

std::tuple<Tensor, Tensor> short_ple(const Tensor& x, const Tensor& key, const Tensor& value,
                                     const Tensor& gains, const Tensor& taps, const Tensor& history) {
    return mix_ple(x, key, value, gains, taps, history, -1);
}

class Qwen4Attention : public torch::CustomClassHolder {
    static constexpr int dim = 256, groups = 2, history_rows = 2048, capacity = history_rows + 3;
    Tensor storage_ = at::empty({2, groups * capacity * dim}, at::kFloat);
    std::mutex mutex_;
public:
    Tensor run(const Tensor& query, const Tensor& keys, const Tensor& values, const Tensor& positions) {
        const auto length = keys.size(0);
        TORCH_CHECK(keys.dim() == 3 && length > capacity && length <= 262144,
                    "expected a sparse Qwen4 key history");
        check_fp32(query, {1, 16, dim});
        check_fp32(keys, {length, groups, dim});
        check_fp32(values, keys.sizes());
        const auto rows = history_rows + length % 4;
        TORCH_CHECK(positions.device().is_cpu() && positions.scalar_type() == at::kLong &&
                    positions.is_contiguous() && positions.sizes() == at::IntArrayRef({rows}), "bad QSA position vector");
        const auto* ids = positions.data_ptr<int64_t>();
        int64_t previous = -1;
        for (int64_t r = 0; r < rows; ++r) {
            TORCH_CHECK(previous < ids[r] && ids[r] < length, "invalid QSA position");
            previous = ids[r];
        }
        std::lock_guard<std::mutex> use(mutex_);
        auto slice = [&](int i) { return storage_[i].narrow(0, 0, groups * rows * dim).view({groups, rows, dim}); };
        auto k = slice(0), v = slice(1);
        const float* from_k = keys.data_ptr<float>();
        const float* from_v = values.data_ptr<float>();
        float* to_k = k.data_ptr<float>();
        float* to_v = v.data_ptr<float>();
        at::parallel_for(0, rows, 128, [&](int64_t first, int64_t limit) {
            for (int64_t row = first; row < limit; ++row) {
                for (int h = 0; h < groups; ++h) {
                    const auto from = (ids[row] * groups + h) * dim;
                    const auto to = (h * rows + row) * dim;
                    std::copy_n(from_k + from, dim, to_k + to);
                    std::copy_n(from_v + from, dim, to_v + to);
                }
            }
        });
        auto score = at::bmm(query.view({groups, 8, dim}), k.transpose(1, 2)).div_(16);
        auto weights = at::softmax(score.view({groups, 8, 1, rows}), -1).view({groups, 8, rows});
        return at::bmm(weights, v).view_as(query);
    }
};
}
// Internal only. The public op below always returns a fresh chronological history.
at::Tensor qwen4_ple_m1_cpu_(const Tensor& x, const Tensor& key, const Tensor& value,
                            const Tensor& gains, const Tensor& taps, const Tensor& history, int slot) {
    TORCH_CHECK(slot >= 0, "negative Qwen4 PLE cursor");
    return std::get<0>(mix_ple(x, key, value, gains, taps, history, slot));
}

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.def("qwen4_ple_mix(Tensor x, Tensor key, Tensor value, Tensor gains, Tensor taps, "
          "Tensor history) -> (Tensor, Tensor)", TORCH_FN(short_ple));
    m.def("qwen4_gate_cpu(Tensor x, Tensor weight) -> Tensor", TORCH_FN(qwen4_gate_cpu));
    m.class_<Qwen4Attention>("Qwen4Attention")
        .def(torch::init<>())
        .def("run", &Qwen4Attention::run);
}
