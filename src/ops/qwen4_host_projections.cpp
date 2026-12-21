// Host-only single-row helpers for the Qwen4 TP8 decoder.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/custom_class.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstring>
#include <mutex>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace {
using Tensor = at::Tensor;
constexpr int channels = 2048, streams = 4, row_width = streams * channels;

#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__FAST_MATH__)
#pragma GCC push_options
#pragma GCC optimize ("O3", "fp-contract=off")
using Four = float __attribute__((vector_size(16)));

static inline Four load4(const float* p) {
    Four v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// For 2048 FP32 channels ATen on this target accumulates four
// vectors independently, in blocks of 16 iterations. Do not combine
// the final four partial sums early or contract any multiply/add.
template<class Products>
float reduce_row(const Products& term) {
    static_assert(channels == 2048);
    Four total[4]{};
    for (int at = 0; at < channels; at += 256) {
        Four chunk[4]{};
        for (int j = at; j < at + 256; j += 16) {
            for (int u = 0; u < 4; ++u)
                chunk[u] += term(j + u * 4);
        }
        for (int u = 0; u < 4; ++u) total[u] += chunk[u];
    }
    Four v = total[0];
    for (int i = 1; i < 4; ++i) v += total[i];
    float sum = 0.f;
    for (int i = 0; i < 4; ++i) sum += v[i];
    return sum;
}

// Only use the fused reductions if this CPU kernel has the expected
// summation order for both the single and paired sets of four streams.
bool matching_row_sums() {
    auto t = at::empty({2, streams, channels}, at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
    auto* data = t.data_ptr<float>();
    uint32_t state = 1;
    for (int i = 0; i < 2 * row_width; ++i) {
        state = state * 1664525u + 1013904223u;
        const auto bits = (state & 0x807fffffu) | ((116u + (state >> 27)) << 23);
        std::memcpy(data + i, &bits, sizeof(bits));
    }
    for (int n : {1, 2}) {
        auto x = t.narrow(0, 0, n);
        auto sums = x.sum(-1, true);
        auto squares = x.square().sum(-1, true);
        auto divided = sums.div(std::sqrt(double(channels)));
        for (int i = 0; i < n * streams; ++i) {
            const auto* p = data + i * channels;
            const float sum = reduce_row([&](int j) { return load4(p + j); });
            const float sq = reduce_row([&](int j) {
                const Four v = load4(p + j);
                return v * v;
            });
            if (sum != sums.data_ptr<float>()[i] || sq != squares.data_ptr<float>()[i] ||
                sum / float(std::sqrt(double(channels))) != divided.data_ptr<float>()[i]) return false;
        }
    }
    return true;
}

bool fused_rows_available() {
    if (!c10::InferenceMode::is_enabled() || __builtin_aarch64_get_fpcr() != 0) return false;
    static const bool matches = matching_row_sums();
    return matches;
}

static inline float sq_stat(const float* x) {
    float sum = reduce_row([&](int i) {
        const Four v = load4(x + i);
        return v * v;
    });
    return sum * (1.f / channels) + 1.e-6f;
}

static inline Tensor scales_m1(const Tensor& x) {
    auto scale = at::empty({1, streams, 1}, x.options());
    const auto* p = x.data_ptr<float>();
    auto* dst = scale.data_ptr<float>();
    for (int h = 0; h < streams; ++h)
        dst[h] = sq_stat(p + h * channels);
    return scale.rsqrt_();
}

// Inputs are validated by the caller. Store each half of the PLE
// projection only at the point where the original expression uses it.
std::pair<Tensor, Tensor> ple_scales(
        const Tensor& x, const Tensor& key, const Tensor& value,
        const Tensor& gains) {
    const auto* q = x.data_ptr<float>();
    const auto* k = key.data_ptr<float>();
    const auto* g = gains.data_ptr<float>();
    const auto* a = value.data_ptr<float>();
    auto scores = scales_m1(x);
    auto norm = scales_m1(key);
    auto* score = scores.data_ptr<float>();
    auto* scale = norm.data_ptr<float>();
    for (int h = 0; h < streams; ++h) {
        const float iq = score[h], ik = scale[h];
        const int first = h * channels;
        score[h] = reduce_row([&](int c) {
            const int j = first + c;
            const Four qv = (load4(q + j) * iq) * load4(g + row_width + j);
            const Four kv = (load4(k + j) * ik) * load4(g + j);
            return qv * kv;
        });
    }
    for (int h = 0; h < streams; ++h)
        score[h] /= float(std::sqrt(double(channels)));
    float sign[streams];
    for (int h = 0; h < streams; ++h) {
        const float raw = score[h];
        sign[h] = float((raw > 0.f) - (raw < 0.f));
        score[h] = std::max(std::abs(raw), 1.e-6f);
    }
    scores.sqrt_();
    for (int h = 0; h < streams; ++h) score[h] *= sign[h];
    scores.sigmoid_();
    auto branch = at::empty_like(x);
    auto* dst = branch.data_ptr<float>();
    for (int h = 0; h < streams; ++h) {
        const float w = score[h];
        const float sum = reduce_row([&](int i) {
            const Four v = w * load4(a + i);
            std::memcpy(dst + h * channels + i, &v, sizeof(v));
            return v * v;
        });
        scale[h] = sum * (1.f / channels) + 1.e-6f;
    }
    norm.rsqrt_();
    return {branch, norm};
}
#pragma GCC pop_options
#endif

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

// ATen's FP32 mean of 2048 contiguous channels is a sum followed
// by a power-of-two division. Keep the ATen sum and four-lane rsqrt,
// combining the two intervening pointwise passes on 4 or 8 values.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
#endif
Tensor mean_square_eps_m1(const Tensor& squares) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    auto stats = squares.sum(-1, true);
    auto* data = stats.data_ptr<float>();
    for (int64_t i = 0; i < stats.numel(); ++i)
        data[i] = data[i] * (1.f / channels) + 1.e-6f;
    return stats;
}

Tensor inverse_rms(const Tensor& t) {
    return t.square().mean(-1, true).add_(1e-6).rsqrt_();
}
}

// Final HC on the single-row target. Retain the four-element ATen rsqrt.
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
    Tensor scale;
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__FAST_MATH__)
    if (!x.is_neg() && !gain.is_neg() && fused_rows_available()) {
        scale = scales_m1(x);
    } else
#endif
    {
        for (int i = 0; i < row_width; ++i)
            dst[i] = input[i] * input[i];
        scale = mean_square_eps_m1(result).rsqrt_();
    }
    for (int h = 0; h < streams; ++h) {
        const float inv = scale.data_ptr<float>()[h];
        for (int i = h * channels; i < (h + 1) * channels; ++i)
            dst[i] = (input[i] * inv) * weight[i];
    }
    return result.view({1, row_width});
}

// The final HC output folds exactly four FP32 streams. Keep ATen's
// reduction order starting from +0 and round each product before adding.
// The result owns its storage and neither input is modified.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
#endif
at::Tensor qwen4_hc_fold_m1_cpu(const Tensor& normalized, const Tensor& sigmoid) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    check_fp32(normalized, {1, row_width});
    check_fp32(sigmoid, {1, row_width});
    auto output = at::empty({1, channels}, normalized.options());
    const auto* a = normalized.data_ptr<float>();
    const auto* b = sigmoid.data_ptr<float>();
    auto* dst = output.data_ptr<float>();
    for (int i = 0; i < channels; ++i) {
        float sum = 0.f;
        for (int h = 0; h < streams; ++h) {
            const int pos = h * channels + i;
            sum += a[pos] * b[pos];
        }
        dst[i] = sum * 0.25f;
    }
    return output;
}

// The SPM projection is FP16. Apply the same FP32 CPU sigmoid to each
// possible input once per model, in the same 8192-element batches.
at::Tensor qwen4_hc_sigmoid_cpu() {
    auto table = at::empty({65536}, at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
    auto raw = at::empty({1, row_width}, table.options().dtype(at::kHalf));
    // The lookup visits NaNs and extreme codes even on finite inputs.
    // Suppress exceptions from those unused lanes and restore the caller's flags.
    struct Scope {
        std::fenv_t saved;
        Scope() { TORCH_CHECK(std::feholdexcept(&saved) == 0, "cannot save floating-point environment"); }
        ~Scope() { std::fesetenv(&saved); }
    } scope;
    auto* codes = raw.data_ptr<c10::Half>();
    for (int base = 0; base < 65536; base += row_width) {
        for (int i = 0; i < row_width; ++i)
            codes[i] = c10::Half(static_cast<uint16_t>(base + i), c10::Half::from_bits());
        auto row = table.narrow(0, base, row_width).view({1, row_width});
        row.copy_(raw);
        row.sigmoid_();
    }
    return table;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
#endif
at::Tensor qwen4_hc_fold_half_cpu(const Tensor& normalized, const Tensor& half, const Tensor& lookup) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    check_fp32(normalized, {1, row_width});
    TORCH_CHECK(half.device().is_cpu() && half.scalar_type() == at::kHalf &&
                half.sizes() == at::IntArrayRef({1, row_width}) && half.is_contiguous() &&
                !half.is_neg(), "expected a contiguous CPU FP16 HC row");
    check_fp32(lookup, {65536});
    TORCH_CHECK(!lookup.is_neg() && !normalized.is_neg(), "invalid HC lookup view");
    auto output = at::empty({1, channels}, normalized.options());
    const auto* z = normalized.data_ptr<float>();
    const auto* gate = half.data_ptr<c10::Half>();
    const auto* weights = lookup.data_ptr<float>();
    auto* dst = output.data_ptr<float>();
    for (int i = 0; i < channels; ++i) {
        float sum = 0.f;
        for (int j = 0; j < streams; ++j) {
            const int pos = j * channels + i;
            sum += z[pos] * weights[gate[pos].x];
        }
        dst[i] = sum * 0.25f;
    }
    return output;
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
std::pair<Tensor, Tensor> ple_reference_scales(
        const Tensor& x, const Tensor& key, const Tensor& value, const Tensor& gains,
        int slot, Tensor& scratch) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const auto n = x.size(0);
    Tensor qscale, kscale;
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
        auto scales = mean_square_eps_m1(squares);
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
        // Keep ATen's four-element sqrt and sigmoid implementations.
        float sign[streams];
        auto* lanes = scores.data_ptr<float>();
        for (int h = 0; h < streams; ++h) {
            const float v = lanes[h];
            sign[h] = float((v > 0.f) - (v < 0.f));
            lanes[h] = std::max(std::abs(v), 1.e-6f);
        }
        scores.sqrt_();
        for (int h = 0; h < streams; ++h) lanes[h] *= sign[h];
        gate = scores.sigmoid_();
    } else {
        gate = scores.abs().clamp_min_(1e-6).sqrt_().mul_(scores.sign());
        // Sigmoid uses the same four-lane geometry for every verification row.
        for (auto group : gate.unbind(0)) group.sigmoid_();
    }
    Tensor branch, norm;
    if (slot >= 0 && !value.is_neg()) {
        branch = at::empty_like(x);
        const auto* weights = gate.data_ptr<float>();
        const auto* in = value.data_ptr<float>();
        auto* values = branch.data_ptr<float>();
        for (int h = 0; h < streams; ++h)
            for (int j = 0; j < channels; ++j) {
                const float v = weights[h] * in[j];
                values[h * channels + j] = v;
                work[h * channels + j] = v * v;
            }
        norm = mean_square_eps_m1(scratch).rsqrt_();
    } else {
        branch = gate * value.unsqueeze(1);
        norm = inverse_rms(branch);
    }
    return {branch, norm};
}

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

    Tensor scratch, branch, norm;
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__FAST_MATH__)
    if (n == 1 && slot >= 0 && slot < 9 && !x.is_neg() && !key.is_neg() && !value.is_neg() &&
        !gains.is_neg() && !taps.is_neg() && !history.is_neg() && fused_rows_available()) {
        scratch = at::empty_like(x);
        std::tie(branch, norm) = ple_scales(x, key, value, gains);
    } else
#endif
    {
        std::tie(branch, norm) = ple_reference_scales(x, key, value, gains, slot, scratch);
    }
    auto* work = scratch.data_ptr<float>();
    const float* g = gains.data_ptr<float>();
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
#if defined(__aarch64__)
            static_assert(channels % 4 == 0);
            for (int j = h * channels; j < (h + 1) * channels; j += 4) {
                const auto d = vmulq_f32(vmulq_n_f32(vld1q_f32(activations + j), scale),
                                         vld1q_f32(g + 2 * row_width + j));
                const auto a0 = vmulq_f32(vld1q_f32(dst + j), vld1q_f32(kernel + j));
                const auto a1 = vmulq_f32(vld1q_f32(b + j), vld1q_f32(kernel + row_width + j));
                const auto a2 = vmulq_f32(vld1q_f32(c + j), vld1q_f32(kernel + 2 * row_width + j));
                const auto a3 = vmulq_f32(d, vld1q_f32(kernel + 3 * row_width + j));
                const auto abc = vaddq_f32(vaddq_f32(a0, a1), a2);
                vst1q_f32(work + j, vaddq_f32(abc, a3));
                vst1q_f32(dst + j, d);
            }
#else
            for (int j = h * channels; j < (h + 1) * channels; ++j) {
                const float d = (activations[j] * scale) * g[2 * row_width + j];
                const float ab = dst[j] * kernel[j] + b[j] * kernel[row_width + j];
                const float abc = ab + c[j] * kernel[2 * row_width + j];
                work[j] = abc + d * kernel[3 * row_width + j];
                dst[j] = d;
            }
#endif
        }
        if (x.is_neg()) return {branch.add_(at::silu_(scratch)).add_(x), history};
        at::silu_(scratch);
        auto* output = branch.data_ptr<float>();
        const auto* residual = x.data_ptr<float>();
        for (int i = 0; i < row_width; ++i)
            output[i] = (output[i] + work[i]) + residual[i];
        return {branch, history};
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
