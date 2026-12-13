#include <torch/library.h>

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

namespace {
void require_fp16(const at::Tensor& t) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == at::kHalf &&
                t.is_contiguous() && t.numel() > 0 && t.numel() % 16 == 0,
                "FastWAM VAE requires aligned contiguous FP16 RPU storage");
}
uint32_t alloc(int64_t elements) {
    return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elements * sizeof(c10::Half)));
}
void load(const at::Tensor& input, uint32_t address, int64_t begin = 0, int64_t count = 0) {
    rpu_launch_ddr_broadcast_spm_dma(input, begin, count ? count : input.numel(), address, 1);
}
void clear(uint32_t address, int64_t elements) {
    rpu_launch_fill_spm_kernel(address, elements, c10::Half(0.f), 1);
}

void convolution_into(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                      at::Tensor& output, int64_t stride, int64_t top, int64_t bottom,
                      int64_t left, int64_t right) {
    for (const auto* t : {&x, &weight, &bias, static_cast<const at::Tensor*>(&output)}) require_fp16(*t);
    TORCH_CHECK(graph_dma::active() && x.dim() == 3 && weight.dim() == 4 && output.dim() == 3 &&
                x.size(2) == weight.size(3) && weight.size(0) + 16 == output.size(2) &&
                bias.numel() == output.size(2) && (stride == 1 || stride == 2) &&
                weight.size(1) == weight.size(2) && weight.size(1) >= 1 && weight.size(1) <= 3 &&
                top >= 0 && top <= 1 && bottom >= 0 && bottom <= 1 &&
                left >= 0 && left <= 1 && right >= 0 && right <= 1,
                "Unsupported FastWAM first-frame convolution layout");
    const auto h = x.size(0), w = x.size(1), cin = x.size(2) - 16;
    const auto kh = weight.size(1), cout = weight.size(0);
    const auto oh = output.size(0), ow = output.size(1);
    TORCH_CHECK(oh == (h + top + bottom - kh) / stride + 1 &&
                ow == (w + left + right - kh) / stride + 1 && cin > 0,
                "FastWAM convolution output has inconsistent dimensions");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto weights = alloc(weight.numel()), biases = alloc(bias.numel());
    const int64_t in_row = w * x.size(2), out_row = ow * output.size(2);
    const auto slack = (kh + stride) * in_row * 2 + 4096;
    const auto room = static_cast<int64_t>(SPM_ALLOC.free_space()) - slack;
    const auto rows = std::min(oh, room / (2 * (stride * in_row + out_row)));
    TORCH_CHECK(rows > 0, "FastWAM convolution weights leave insufficient SPM for a tile: ",
                x.sizes(), " -> ", output.sizes());
    const auto in = alloc(std::min(h, rows * stride + kh) * in_row);
    const auto out = alloc(rows * out_row);
    load(weight, weights);
    load(bias, biases);
    for (int64_t y = 0; y < oh; y += rows) {
        const auto current = std::min(rows, oh - y);
        const auto start = y * stride - top, end = (y + current - 1) * stride - top + kh;
        const auto in_first = std::max<int64_t>(0, start), in_end = std::min(h, end);
        load(x, in, in_first * in_row, (in_end - in_first) * in_row);
        clear(out, current * out_row);
        rpu_launch_conv2d_spm_kernel(in / 32, weights / 32, out / 32, biases / 32,
            1, cin, in_end - in_first, w, cout, kh, kh,
            in_first - start, end - in_end, left, right, stride, stride, 1, 1, 1, true);
        rpu_launch_spm_copy_ddr_dma(out, output, y * out_row, current * out_row);
    }
}

void middle_attention_into(const at::Tensor& qkv, const at::Tensor& mask, at::Tensor& out) {
    constexpr int64_t visible = 392, physical = 400, width = 640, qkv_pitch = 1936, out_pitch = 656;
    for (const auto* t : {&qkv, &mask, static_cast<const at::Tensor*>(&out)}) require_fp16(*t);
    TORCH_CHECK(graph_dma::active() && qkv.sizes() == at::IntArrayRef({14, 28, qkv_pitch}) &&
                mask.numel() == physical && out.sizes() == at::IntArrayRef({14, 28, out_pitch}),
                "Unsupported FastWAM middle-attention geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto ingress = alloc(qkv.numel()), q = alloc(physical * width), k = alloc(physical * width);
    const auto v = alloc(physical * width), kt = alloc(physical * width), y = alloc(physical * width);
    const auto logits = alloc(physical * physical), work = alloc(physical * physical);
    const auto mask_addr = alloc(physical), result = alloc(out.numel());
    load(qkv, ingress);
    load(mask, mask_addr);
    for (const auto& region : {std::pair<uint32_t, int64_t>{q, 0}, {k, width}, {v, 2 * width}}) {
        clear(region.first, physical * width);
        rpu_launch_slice_spm_kernel(ingress, region.first, {visible, qkv_pitch},
                                    {visible, width}, {0, region.second}, 1);
    }
    rpu_launch_permute3d_spm_kernel(k, kt, 1, physical, width, {0, 2, 1}, 1);
    rpu_launch_bmm_spm_kernel(q, kt, logits, physical, physical, width, 1, 1);
    rpu_launch_eltwise_binary_scalar_spm_kernel(logits, c10::Half(1.0 / std::sqrt(width)),
                                              work, physical * physical, ValuOpType::MUL, 1);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(mask_addr, work, logits, physical, physical,
                                               c10::Half(1.f), ValuOpType::ADD, false, 1);
    rpu_launch_softmax_c16_spm_kernel(logits, work, physical, physical);
    rpu_launch_bmm_spm_kernel(work, v, y, physical, width, physical, 1, 1);
    clear(result, out.numel());
    for (int64_t row = 0; row < visible; ++row) {
        rpu_launch_spm_local_copy_dma(y + row * width * 2, width, result + row * out_pitch * 2, 1);
    }
    rpu_launch_spm_copy_ddr_dma(result, out, 0, out.numel());
}

void latent_patch_layout_into(const at::Tensor& input, at::Tensor& output) {
    require_fp16(input);
    require_fp16(output);
    TORCH_CHECK(graph_dma::active() && input.sizes() == at::IntArrayRef({14, 28, 112}) &&
                output.sizes() == at::IntArrayRef({112, 192}), "Invalid FastWAM latent patch layout");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto in = alloc(input.numel()), out = alloc(output.numel());
    load(input, in);
    clear(out, output.numel());
    // The four spatial positions are contiguous blocks of 48 while the
    // projected weight has the matching [dy, dx, channel] column order.
    for (int py = 0; py < 7; ++py) {
        for (int px = 0; px < 14; ++px) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const auto src = ((py * 2 + dy) * 28 + px * 2 + dx) * 112;
                    const auto dst = (py * 14 + px) * 192 + (dy * 2 + dx) * 48;
                    rpu_launch_spm_local_copy_dma(in + src * 2, 48, out + dst * 2, 1);
                }
            }
        }
    }
    rpu_launch_spm_copy_ddr_dma(out, output, 0, output.numel());
}

void install_state_token(const at::Tensor& state, at::Tensor& context) {
    require_fp16(state);
    require_fp16(context);
    TORCH_CHECK(graph_dma::active() && state.sizes() == at::IntArrayRef({16, 4096}) &&
                context.sizes() == at::IntArrayRef({144, 4096}), "Invalid FastWAM condition layout");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto row = alloc(4096);
    load(state, row, 0, 4096);
    rpu_launch_spm_copy_ddr_dma(row, context, 128 * 4096, 4096);
}
} // namespace

TORCH_LIBRARY_FRAGMENT(fastwam_r1, m) {
    m.def("vae_convolution_into(Tensor input, Tensor weight, Tensor bias, Tensor(a!) out, int stride, int top, int bottom, int left, int right) -> ()",
          TORCH_FN(convolution_into));
    m.def("vae_attention_into(Tensor qkv, Tensor mask, Tensor(a!) out) -> ()", TORCH_FN(middle_attention_into));
    m.def("latent_patch_layout_into(Tensor input, Tensor(a!) output) -> ()", TORCH_FN(latent_patch_layout_into));
    m.def("install_state_token(Tensor state, Tensor(a!) context) -> ()", TORCH_FN(install_state_token));
}
