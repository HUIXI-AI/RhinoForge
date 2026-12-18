#pragma once

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwen_m1 {

inline uint16x8_t read_half(const void* base, size_t offset) {
    uint16x8_t raw;
    std::memcpy(&raw, static_cast<const char*>(base) + offset * 2, sizeof(raw));
    return raw;
}

__attribute__((target("arch=armv8.2-a+fp16")))
inline int64_t exact_top1(const void* base, size_t n) {
    const auto neginf = vdupq_n_f16(static_cast<__fp16>(__builtin_inff() * -1.0f));
    auto m0 = neginf;
    auto m1 = neginf;
    auto m2 = neginf;
    auto m3 = neginf;
    for (size_t i = 0; i < n; i += 32) {
        m0 = vmaxq_f16(m0, vreinterpretq_f16_u16(read_half(base, i)));
        m1 = vmaxq_f16(m1, vreinterpretq_f16_u16(read_half(base, i + 8)));
        m2 = vmaxq_f16(m2, vreinterpretq_f16_u16(read_half(base, i + 16)));
        m3 = vmaxq_f16(m3, vreinterpretq_f16_u16(read_half(base, i + 24)));
    }
    const __fp16 best = vmaxvq_f16(vmaxq_f16(vmaxq_f16(m0, m1), vmaxq_f16(m2, m3)));
    const bool nan = __builtin_isnan(static_cast<float>(best));
    const auto target = vdupq_n_f16(best);
    const auto magnitude = vdupq_n_u16(0x7fff);
    const auto infinity = vdupq_n_u16(0x7c00);
    for (size_t i = 0; i < n; i += 8) {
        const auto bits = read_half(base, i);
        const auto hit = nan
            ? vcgtq_u16(vandq_u16(bits, magnitude), infinity)
            : vceqq_f16(vreinterpretq_f16_u16(bits), target);
        if (vmaxvq_u16(hit)) {
            uint16_t lanes[8];
            vst1q_u16(lanes, hit);
            for (int lane = 0; lane < 8; ++lane) {
                if (lanes[lane]) return static_cast<int64_t>(i + lane);
            }
        }
    }
    return -1;
}

}  // namespace qwen_m1
