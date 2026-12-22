// FastWAM first-frame VAE, UMT5 and graph boundary operations.
#include <torch/library.h>
#include <rhino_launch_buffer.h>

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int kCores = 8;
constexpr int kBytes = sizeof(c10::Half);
constexpr int64_t align16(int64_t n) { return (n + 15) / 16 * 16; }

void require_device(const at::Tensor& t) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == at::kHalf &&
                t.is_contiguous() && t.numel() > 0 && t.numel() % 16 == 0,
                "FastWAM operation requires contiguous aligned FP16 device storage");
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

// Normalize each spatial position before the convolution and add its
// residual afterwards. Reuse the other activation buffer at both ends.
void norm_silu(uint32_t input, uint32_t tmp, uint32_t gamma, int64_t pixels, int64_t pitch, int cores) {
    const auto route = rpu_snapshot_rmsnorm_spm_contract().resolve(pixels, pitch);
    rpu_launch_rmsnorm_spm_kernel(input, tmp, gamma, pixels, pitch, 1e-10, route, cores);
    rpu_launch_eltwise_unary_spm_kernel(tmp, input, pixels * pitch, ValuOpType::SILU, GeluMode::NONE, cores);
}

void finish_conv(uint32_t out, uint32_t tmp, at::Tensor& output, const std::optional<at::Tensor>& skip,
                 int64_t begin, int64_t count, int cores) {
    if (skip) {
        rpu_launch_ddr_scatter_spm_dma(*skip, begin, count, count * kBytes, tmp, cores);
        rpu_launch_eltwise_binary_spm_kernel(out, tmp, out, count, ValuOpType::ADD, c10::Half(1), cores);
    }
    rpu_launch_spm_scatter_ddr_dma(out, output, begin, count, count * kBytes, cores);
}

// Shard large filters by output channels. Tile the input with one row of
// overlap on each interior edge. Gather channel shards before NHWC padding.
void channel_convolution(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                         at::Tensor& output, uint32_t gamma, const std::optional<at::Tensor>& skip) {
    constexpr int64_t tile = 128;
    const int64_t h = output.size(0), w = output.size(1), channels = weight.size(0);
    const int cores = channels / tile;
    const auto in_row = w * x.size(2), per_filter = weight.numel() / cores;
    const auto filters = alloc(per_filter), biases = alloc(tile + 16);
    rpu_launch_ddr_scatter_spm_dma(weight, 0, per_filter, per_filter * kBytes, filters, cores);
    rpu_launch_ddr_scatter_spm_dma(bias, 0, tile + 16, tile * kBytes, biases, cores);
    const int64_t room = static_cast<int64_t>(SPM_ALLOC.free_space()) / kBytes - 1024;
    for (int64_t y = 0; y < h;) {
        SpmAllocator::ScopedTemporary tile_scope;
        int64_t rows = h - y, height = 0;
        int writers = 1;
        for (; rows > 0; --rows) {
            height = rows + (y > 0) + (y + rows < h);
            writers = std::min(cores, 4);
            while (rows * w % writers) --writers;
            const auto footprint = 2 * height * in_row + rows * w * (2 * tile + 16 + channels / writers);
            if (footprint <= room) break;
        }
        TORCH_CHECK(rows > 0, "FastWAM channel tile exceeds available SPM");
        const auto pixels = rows * w, per_writer = pixels / writers;
        const auto in = alloc(height * in_row), out = alloc(pixels * (tile + 16));
        const auto dense = alloc(pixels * tile), gathered = alloc(height * in_row);
        const auto block = alloc(per_writer * channels);
        const auto base = SPM_ALLOC.addr(0, 0);
        rpu_launch_ddr_broadcast_spm_dma(x, (y + (y == 0)) * in_row, height * in_row, in, cores);
        if (gamma) norm_silu(in, gathered, gamma, height * w, x.size(2), cores);
        rpu_launch_conv2d_spm_kernel(in / 32, filters / 32, out / 32, biases / 32,
            1, channels, height, w, tile, 3, 3, y == 0, y + rows == h, 1, 1, 1, 1, 1, 1, 1, true, cores);
        rpu_launch_slice_spm_kernel(out, dense, {pixels, tile + 16}, {pixels, tile}, {0, 0}, cores, true);
        rpu_launch_all_gather_spm_kernel(dense, gathered, pixels, tile, kBytes, cores,
                                        rpu_resolve_all_gather_schedule(tile, kBytes));
        rpu_launch_spm_local_shard_copy_kernel(gathered, per_writer * channels,
                                               per_writer * channels * kBytes, block, writers);
        rpu_launch_pad_channel_spm(block - base, in - base, per_writer, channels, 0, 16, writers);
        finish_conv(in, gathered, output, skip, y * in_row, per_writer * (channels + 16), writers);
        y += rows;
    }
}

void convolution_into(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias,
                      at::Tensor& output, int64_t stride, int64_t top, int64_t bottom,
                      int64_t left, int64_t right, const std::optional<at::Tensor>& gamma,
                      const std::optional<at::Tensor>& skip) {
    for (const auto* t : {&x, &weight, &bias, static_cast<const at::Tensor*>(&output)}) require_device(*t);
    TORCH_CHECK(graph_dma::active() && x.dim() == 3 && weight.dim() == 4 && output.dim() == 3 &&
                x.size(2) == weight.size(3) && weight.size(0) + 16 == output.size(2) &&
                bias.numel() == output.size(2) && (stride == 1 || stride == 2) &&
                weight.size(1) == weight.size(2) && weight.size(1) >= 1 && weight.size(1) <= 3 &&
                top >= 0 && top <= 1 && bottom >= 0 && bottom <= 1 &&
                left >= 0 && left <= 1 && right >= 0 && right <= 1,
                "Unsupported FastWAM first-frame convolution layout");
    const auto h = x.size(0) - 2, w = x.size(1), cin = x.size(2) - 16;
    const auto kh = weight.size(1), cout = weight.size(0);
    const auto oh = output.size(0), ow = output.size(1);
    TORCH_CHECK(oh == (h + top + bottom - kh) / stride + 1 &&
                ow == (w + left + right - kh) / stride + 1 && cin > 0,
                "FastWAM convolution output has inconsistent dimensions");

    TORCH_CHECK(h > 0 && w > 0 && cin % 16 == 0 && cout % 16 == 0 && x.storage_offset() == 0,
                "Invalid FastWAM VAE activation or channel alignment");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    if (skip) {
        require_device(*skip);
        TORCH_CHECK(skip->sizes() == output.sizes(), "Invalid FastWAM convolution residual");
    }
    uint32_t affine = 0;
    if (gamma) {
        require_device(*gamma);
        TORCH_CHECK(gamma->numel() == x.size(2), "Invalid FastWAM convolution gamma");
        affine = alloc(x.size(2));
        rpu_launch_ddr_broadcast_spm_dma(*gamma, 0, x.size(2), affine, kCores);
    }
    if (cin == 640 && cout == cin && kh == 3 && stride == 1 &&
        top == 1 && bottom == 1 && left == 1 && right == 1) {
        return channel_convolution(x, weight, bias, output, affine, skip);
    }

    const auto weights = alloc(weight.numel()), biases = alloc(bias.numel());
    const int64_t in_row = w * x.size(2), out_row = ow * output.size(2);
    const auto input_step = stride * in_row;
    const auto data_step = skip ? std::max(input_step, out_row) : input_step;
    const auto temp_step = gamma ? std::max(input_step, out_row) : out_row;
    const auto halo = std::max<int64_t>(0, kh - stride) * in_row;
    const int64_t room = static_cast<int64_t>(SPM_ALLOC.free_space()) / kBytes - 512;
    const auto limit = (room - halo * (gamma ? 2 : 1)) / (data_step + temp_step);
    TORCH_CHECK(limit > 0, "FastWAM convolution needs more SPM for ", x.sizes(), " -> ", output.sizes());
    // Prefer one uniform launch. Otherwise process full stripes on all
    // cores, then issue a smaller launch for the remaining output rows.
    int active = std::min<int64_t>(kCores, oh);
    if (active > 1 && oh % active && oh % (active - 1) == 0 && oh / (active - 1) <= limit)
        --active;
    rpu_launch_ddr_broadcast_spm_dma(weight, 0, weight.numel(), weights, active);
    rpu_launch_ddr_broadcast_spm_dma(bias, 0, bias.numel(), biases, active);
    for (int64_t y = 0; y < oh;) {
        SpmAllocator::ScopedTemporary tile_scope;
        const int cores = std::min<int64_t>(active, oh - y);
        const auto rows = std::min(limit, (oh - y) / cores);
        const auto height = (rows - 1) * stride + kh;
        const auto begin = y * stride - top;
        const auto end = begin + (cores * rows - 1) * stride + kh;
        TORCH_CHECK(begin >= -1 && end <= h + 1, "FastWAM convolution halo exceeds storage");
        const auto in = alloc(rows * data_step + halo);
        const auto out = alloc(rows * temp_step + (gamma ? halo : 0));
        rpu_launch_ddr_scatter_spm_dma(x, (1 + begin) * in_row, height * in_row,
                                      rows * stride * in_row * kBytes, in, cores);
        if (gamma) norm_silu(in, out, affine, height * w, x.size(2), cores);
        if (begin < 0) clear(in, in_row);
        if (end > h)
            rpu_launch_fill_spm_kernel(in + (height - 1) * in_row * kBytes, in_row,
                                       c10::Half(0), 1, cores - 1);
        rpu_launch_fill_spm_kernel(out, rows * out_row, c10::Half(0), cores);
        rpu_launch_conv2d_spm_kernel(in / 32, weights / 32, out / 32, biases / 32,
            1, cin, height, w, cout, kh, kh, 0, 0, left, right, stride, stride, 1, 1, 1, true, cores);
        finish_conv(out, in, output, skip, y * out_row, rows * out_row, cores);
        y += cores * rows;
    }
}

void middle_attention_into(const at::Tensor& qkv, const at::Tensor& mask, at::Tensor& out) {
    for (const auto* t : {&qkv, &mask, static_cast<const at::Tensor*>(&out)}) require_device(*t);
    TORCH_CHECK(graph_dma::active() && qkv.dim() == 3 && out.dim() == 3 &&
                qkv.size(0) == out.size(0) && qkv.size(1) == out.size(1),
                "Invalid FastWAM VAE attention layout");
    const auto visible = out.size(0) * out.size(1), physical = align16(visible);
    const auto width = out.size(2) - 16, qkv_pitch = qkv.size(2);
    TORCH_CHECK(width > 0 && width % 16 == 0 && qkv_pitch == 3 * width + 16 &&
                mask.numel() == physical, "Invalid VAE attention channel or mask size");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    // Keep K/V and their reduction order identical on each core. Only the
    // independent query rows are split. Never publish a padded query row.
    int cores = kCores;
    while (visible % cores) --cores;
    const auto valid = visible / cores, rows = align16(valid);
    const auto q = alloc(rows * width), v = alloc(physical * width), kt = alloc(physical * width);
    {
        SpmAllocator::ScopedTemporary ingress_scope;
        const auto all_q = alloc(visible * width), k = alloc(physical * width);
        const auto room = static_cast<int64_t>(SPM_ALLOC.free_space()) / kBytes - 128;
        const auto chunk = std::min(visible, room / qkv_pitch);
        TORCH_CHECK(chunk > 0, "Insufficient FastWAM SPM for VAE attention");
        const auto ingress = alloc(chunk * qkv_pitch);
        if (visible < physical) {
            for (auto address : {k, v})
                rpu_launch_fill_spm_kernel(address + visible * width * kBytes, (physical - visible) * width,
                                           c10::Half(0), cores);
        }
        for (int64_t first = 0; first < visible; first += chunk) {
            const auto n = std::min(chunk, visible - first);
            rpu_launch_ddr_broadcast_spm_dma(qkv, first * qkv_pitch, n * qkv_pitch, ingress, cores);
            for (const auto& region : {std::pair<uint32_t, int64_t>{all_q, 0}, {k, width}, {v, 2 * width}}) {
                rpu_launch_slice_spm_kernel(ingress, region.first + first * width * kBytes,
                    {n, qkv_pitch}, {n, width}, {0, region.second}, cores, true);
            }
        }
        rpu_launch_spm_local_shard_copy_kernel(all_q, valid * width, valid * width * kBytes, q, cores);
        if (valid < rows)
            rpu_launch_fill_spm_kernel(q + valid * width * kBytes, (rows - valid) * width, c10::Half(0), cores);
        rpu_launch_permute3d_spm_kernel(k, kt, 1, physical, width, {0, 2, 1}, cores);
    }
    const auto mask_addr = alloc(physical);
    rpu_launch_ddr_broadcast_spm_dma(mask, 0, physical, mask_addr, cores);
    const auto y = alloc(rows * width), result = alloc(rows * (width + 16));
    const auto logits = alloc(rows * physical), work = alloc(rows * physical);
    rpu_launch_bmm_spm_kernel(q, kt, logits, rows, physical, width, 1, cores);
    rpu_launch_eltwise_binary_scalar_spm_kernel(logits, c10::Half(1.0 / std::sqrt(width)),
                                               work, rows * physical, ValuOpType::MUL, cores);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(mask_addr, work, logits, rows, physical,
                                                c10::Half(1.f), ValuOpType::ADD, false, cores);
    rpu_launch_softmax_c16_spm_kernel(logits, work, rows, physical, cores);
    rpu_launch_bmm_spm_kernel(work, v, y, rows, width, physical, 1, cores);
    const auto base = SPM_ALLOC.addr(0, 0);
    rpu_launch_pad_channel_spm(y - base, result - base, valid, width, 0, 16, cores);
    rpu_launch_spm_scatter_ddr_dma(result, out, 0, valid * (width + 16), valid * (width + 16) * kBytes, cores);
}

void latent_patch_layout_into(const at::Tensor& input, const at::Tensor& shift, const at::Tensor& scale,
                              at::Tensor& latents, at::Tensor& output) {
    for (const auto* t : std::array<const at::Tensor*, 5>{&input, &shift, &scale, &latents, &output})
        require_device(*t);
    TORCH_CHECK(graph_dma::active() && input.dim() == 3 && output.dim() == 2 &&
                input.size(0) % 2 == 0 && input.size(1) % 2 == 0 && output.size(1) % 64 == 0,
                "Invalid FastWAM latent layout");
    const auto h = input.size(0), w = input.size(1), tokens = h * w / 4, channels = output.size(1) / 4;
    const auto pitch = input.size(2);
    TORCH_CHECK(pitch == channels * 2 + 16 && output.size(0) == align16(tokens) &&
                input.sizes() == latents.sizes() && shift.numel() == pitch && scale.numel() == pitch,
                "FastWAM latent patch dimensions do not match output");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    // A pair of input rows is independent. Prefer a uniform partition
    // and submit a shorter stripe when the patch grid has a prime height.
    int active = std::min<int64_t>(kCores, h / 2);
    while (active > 1 && h / 2 % active) --active;
    if (active == 1) active = std::min<int64_t>(kCores, h / 2);
    const auto offset = alloc(pitch), factor = alloc(pitch);
    rpu_launch_ddr_broadcast_spm_dma(shift, 0, pitch, offset, active);
    rpu_launch_ddr_broadcast_spm_dma(scale, 0, pitch, factor, active);
    for (int64_t y = 0; y < h / 2;) {
        SpmAllocator::ScopedTemporary stripe;
        const int cores = std::min<int64_t>(active, h / 2 - y);
        const auto rows = (h / 2 - y) / cores;
        const auto pixels = rows * 2 * w, source = pixels * pitch, count = pixels * channels;
        const auto in = alloc(source), centered = alloc(source), packed = alloc(count), out = alloc(count);
        const auto begin = y * 2 * w * pitch;
        rpu_launch_ddr_scatter_spm_dma(input, begin, source, source * kBytes, in, cores);
        // Preserve the two FP16 roundings while keeping centered and
        // normalized latents local through patch construction.
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(offset, in, centered, pixels, pitch, c10::Half(1),
                                                   ValuOpType::ADD, false, cores);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(factor, centered, in, pixels, pitch, c10::Half(1),
                                                   ValuOpType::MUL, false, cores);
        rpu_launch_spm_scatter_ddr_dma(in, latents, begin, source, source * kBytes, cores);
        rpu_launch_slice_spm_kernel(in, packed, {pixels, pitch}, {pixels, channels}, {0, 0}, cores, true);
        rpu_launch_permute4d_0213_spm_kernel(packed, out, rows, 2, w / 2, 2 * channels, cores);
        rpu_launch_spm_scatter_ddr_dma(out, output, y * 2 * w * channels, count, count * kBytes, cores);
        y += rows * cores;
    }
    const auto live = tokens * output.size(1), pad = output.numel() - live;
    if (pad) {
        const auto zeros = alloc(pad);
        clear(zeros, pad);
        rpu_launch_spm_copy_ddr_dma(zeros, output, live, pad);
    }
}

void install_state_token(const at::Tensor& state, at::Tensor& context, int64_t row) {
    require_device(state);
    require_device(context);
    TORCH_CHECK(graph_dma::active() && state.dim() == 2 && context.dim() == 2 &&
                state.size(1) == context.size(1) && row >= 0 && row < context.size(0),
                "Invalid FastWAM condition layout");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto width = context.size(1);
    const auto tmp = alloc(width);
    load(state, tmp, 0, width);
    rpu_launch_spm_copy_ddr_dma(tmp, context, row * width, width);
}

void load_rows(const at::Tensor& src, uint32_t dst, int cores) {
    if (cores == 1) return load(src, dst);
    const auto elements = src.numel() / cores;
    rpu_launch_ddr_scatter_spm_dma(src, 0, elements, elements * sizeof(c10::Half), dst, cores);
}

void store_rows(uint32_t src, at::Tensor& dst, int cores) {
    if (cores == 1) {
        rpu_launch_spm_copy_ddr_dma(src, dst, 0, dst.numel());
    } else {
        const auto elements = dst.numel() / cores;
        rpu_launch_spm_scatter_ddr_dma(src, dst, 0, elements, elements * sizeof(c10::Half), cores);
    }
}

void math_into(const at::Tensor& x, const std::optional<at::Tensor>& rhs,
               at::Tensor& out, const std::string& op, double scalar, bool shard_rows) {
    require_device(x);
    require_device(out);
    TORCH_CHECK(x.dim() == 2 && x.size(1) % 16 == 0 && x.sizes() == out.sizes() && graph_dma::active(),
                "Unsupported FastWAM math geometry or capture state: ", op, " ", x.sizes());
    const int cores = shard_rows && x.size(0) % kCores == 0 ? kCores : 1;
    const auto rows = x.size(0) / cores, cols = x.size(1), elements = rows * cols;
    TORCH_CHECK(rows <= 2048 && cols <= 14336 && elements <= 512 * 1024,
                "Unsupported per-core FastWAM math geometry: ", op, " ", x.sizes());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto source = alloc(elements), dest = alloc(elements);
    const auto load_operand = [&](const at::Tensor& operand, uint32_t destination, bool sharded) {
        if (sharded) {
            load_rows(operand, destination, cores);
        } else {
            rpu_launch_ddr_broadcast_spm_dma(operand, 0, operand.numel(), destination, cores);
        }
    };
    load_operand(x, source, true);

    if (op == "gelu" || op == "silu") {
        rpu_launch_eltwise_unary_spm_kernel(
            source, dest, elements, op == "gelu" ? ValuOpType::ADD : ValuOpType::SILU,
            op == "gelu" ? GeluMode::TANH : GeluMode::NONE, cores);
    } else if (op == "add_scalar" || op == "mul_scalar") {
        rpu_launch_eltwise_binary_scalar_spm_kernel(
            source, c10::Half(scalar), dest, elements,
            op == "add_scalar" ? ValuOpType::ADD : ValuOpType::MUL, cores);
    } else {
        TORCH_CHECK(rhs.has_value(), "Missing FastWAM math operand");
        require_device(*rhs);
        const bool sharded_rhs = x.sizes() == rhs->sizes();
        const auto other = alloc(sharded_rhs ? elements : rhs->numel());
        load_operand(*rhs, other, sharded_rhs);
        if (op == "rms" || op == "rms_silu") {
            TORCH_CHECK(rhs->numel() == cols, "FastWAM normalization affine width mismatch");
            rpu_launch_rmsnorm_spm_kernel(source, dest, other, rows, cols, scalar, RpuRmsNormSpmRoute::BASE, cores);
            if (op == "rms_silu") {
                rpu_launch_eltwise_unary_spm_kernel(dest, source, elements, ValuOpType::SILU, GeluMode::NONE, cores);
                return store_rows(source, out, cores);
            }
        } else {
            TORCH_CHECK(op == "add" || op == "mul", "Unsupported FastWAM binary operation");
            const auto kind = op == "add" ? ValuOpType::ADD : ValuOpType::MUL;
            if (sharded_rhs) {
                rpu_launch_eltwise_binary_spm_kernel(source, other, dest, elements, kind, c10::Half(1.f), cores);
            } else {
                TORCH_CHECK(rhs->numel() == cols, "FastWAM broadcast requires one row");
                rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(other, source, dest, rows, cols,
                                                           c10::Half(1.f), kind, false, cores);
            }
        }
    }
    store_rows(dest, out, cores);
}

void umt5_attention_spm(uint32_t qs, uint32_t ks, uint32_t vpad, const at::Tensor& relative,
                        const at::Tensor& keep, const at::Tensor& mask) {
    constexpr int rows = 128, dim = 64, local_heads = 8, head_rows = local_heads * rows;
    constexpr int qkv_count = head_rows * dim, score_count = head_rows * rows;
    SpmAllocator::ScopedTemporary scope;
    const auto kt = alloc(qkv_count), vs = alloc(score_count);
    const auto logits = alloc(score_count), bias = alloc(score_count), data = alloc(score_count);
    const auto keep_spm = alloc(rows), mask_spm = alloc(rows);
    rpu_launch_fill_spm_kernel(vpad + qkv_count * sizeof(c10::Half), qkv_count, c10::Half(0.f), kCores);
    rpu_launch_permute3d_spm_kernel(vpad, vs, 2, head_rows, dim, {1, 0, 2}, kCores);
    rpu_launch_permute3d_spm_kernel(ks, kt, local_heads, rows, dim, {0, 2, 1}, kCores);
    rpu_launch_bmm_spm_kernel(qs, kt, logits, rows, rows, dim, local_heads, kCores);
    rpu_launch_ddr_scatter_spm_dma(relative, 0, score_count, score_count * sizeof(c10::Half), bias, kCores);
    rpu_launch_ddr_broadcast_spm_dma(keep, 0, rows, keep_spm, kCores);
    rpu_launch_ddr_broadcast_spm_dma(mask, 0, rows, mask_spm, kCores);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(keep_spm, bias, data, head_rows, rows,
                                               c10::Half(1.f), ValuOpType::MUL, false, kCores);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(mask_spm, data, bias, head_rows, rows,
                                               c10::Half(1.f), ValuOpType::ADD, false, kCores);
    rpu_launch_eltwise_binary_spm_kernel(logits, bias, data, score_count, ValuOpType::ADD, c10::Half(1.f), kCores);
    rpu_launch_softmax_c16_spm_kernel(data, logits, head_rows, rows, kCores);
    rpu_launch_bmm_spm_kernel(logits, vs, data, rows, rows, rows, local_heads, kCores);
    rpu_launch_permute3d_spm_kernel(data, vpad, head_rows, 2, dim, {1, 0, 2}, kCores);
}

void umt5_layer_into(const at::Tensor& input, at::TensorList weights, const at::Tensor& norm1,
                     const at::Tensor& norm2, double eps, const at::Tensor& relative,
                     const at::Tensor& keep, const at::Tensor& mask, double ffn_scale, at::Tensor& output) {
    constexpr int rows = 128, width = 4096, hidden = 10240, heads = 8, dim = 64;
    constexpr int local = width / kCores, local_ffn = hidden / kCores, elements = rows * width;
    for (const auto* t : std::array<const at::Tensor*, 7>{
             &input, &norm1, &norm2, &relative, &keep, &mask, &output}) require_device(*t);
    TORCH_CHECK(graph_dma::active() && weights.size() == 7 && input.sizes() == at::IntArrayRef({rows, width}) &&
                output.sizes() == input.sizes() && input.data_ptr() != output.data_ptr() &&
                ffn_scale > 0 && ffn_scale <= 1 && norm1.numel() == width && norm2.numel() == width &&
                relative.sizes() == at::IntArrayRef({kCores, heads, rows, rows}) &&
                keep.numel() == rows && mask.numel() == rows, "Unsupported FastWAM UMT5 layer");
    for (size_t i = 0; i < weights.size(); ++i) {
        const int n = i == 4 || i == 5 ? hidden : width, k = i == 6 ? hidden : width;
        require_device(weights[i]);
        TORCH_CHECK(weights[i].sizes() == at::IntArrayRef({n, k}) && !weights[i].storage_offset(),
                    "Invalid FastWAM UMT5 weight ", i);
    }
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto residual = alloc(elements), x = alloc(elements), y = alloc(elements);
    const auto gamma = alloc(width), zero = alloc(local_ffn);
    const auto normalize = [&](const at::Tensor& t, uint32_t source) {
        rpu_launch_ddr_broadcast_spm_dma(t, 0, width, gamma, kCores);
        rpu_launch_rmsnorm_spm_kernel(source, x, gamma, rows, width, eps, RpuRmsNormSpmRoute::BASE, kCores);
    };
    const auto project = [&](int i, uint32_t source, uint32_t dest) {
        const auto& w = weights[i];
        // Match the stable FP16 linear path, including ACC32 and its zero bias.
        rpu_launch_linear_spm_to_spm_acc16_kernel(source, w, dest, rows, w.size(0), w.size(1),
                                                 1, kCores, zero, {}, 0, 0, true);
    };
    const auto gather = [&](uint32_t source, uint32_t dest, int cols) {
        constexpr int bytes = sizeof(c10::Half);
        rpu_launch_all_gather_spm_kernel(source, dest, rows, cols, bytes, kCores,
                                        rpu_resolve_all_gather_schedule(cols, bytes));
    };
    rpu_launch_ddr_broadcast_spm_dma(input, 0, elements, residual, kCores);
    rpu_launch_fill_spm_kernel(zero, local_ffn, c10::Half(0), kCores);
    normalize(norm1, residual);
    {
        SpmAllocator::ScopedTemporary inner;
        const auto shard = alloc(rows * local);
        const auto q = alloc(rows * local), k = alloc(rows * local), v = alloc(2 * rows * local);
        const auto by_head = [&](int i, uint32_t dest) {
            project(i, x, shard);
            rpu_launch_permute3d_spm_kernel(shard, dest, rows, heads, dim, {1, 0, 2}, kCores);
        };
        by_head(0, q);
        by_head(1, k);
        by_head(2, v);
        umt5_attention_spm(q, k, v, relative, keep, mask);
        rpu_launch_permute3d_spm_kernel(v, shard, heads, rows, dim, {1, 0, 2}, kCores);
        gather(shard, x, local);
        project(3, x, shard);
        gather(shard, x, local);
    }
    rpu_launch_eltwise_binary_spm_kernel(residual, x, y, elements, ValuOpType::ADD, c10::Half(1), kCores);
    normalize(norm2, y);
    {
        SpmAllocator::ScopedTemporary inner;
        const auto gate = alloc(rows * local_ffn), up = alloc(rows * local_ffn), product = alloc(rows * hidden);
        project(4, x, gate);
        rpu_launch_eltwise_unary_spm_kernel(gate, gate, rows * local_ffn, ValuOpType::ADD, GeluMode::TANH, kCores);
        project(5, x, up);
        rpu_launch_eltwise_binary_spm_kernel(up, gate, gate, rows * local_ffn, ValuOpType::MUL, c10::Half(1), kCores);
        // At the scale transition the FFN down projection itself can
        // exceed FP16. Scale its input and the skip *after* computing
        // norm2. Both branches then enter the residual add at equal scale.
        if (ffn_scale != 1.0) {
            rpu_launch_eltwise_binary_scalar_spm_kernel(gate, c10::Half(ffn_scale), gate, rows * local_ffn,
                                                       ValuOpType::MUL, kCores);
            rpu_launch_eltwise_binary_scalar_spm_kernel(y, c10::Half(ffn_scale), y, elements,
                                                       ValuOpType::MUL, kCores);
        }
        gather(gate, product, local_ffn);
        project(6, product, up);
        gather(up, x, local);
    }
    rpu_launch_eltwise_binary_spm_kernel(y, x, residual, elements, ValuOpType::ADD, c10::Half(1), kCores);
    rpu_launch_spm_copy_ddr_dma(residual, output, 0, elements);
}

void linear_into_stable(const at::Tensor& input, const at::Tensor& weight,
                        const at::Tensor& bias, at::Tensor& output, at::Tensor& address_slot) {
    const std::array<const at::Tensor*, 4> operands{&output, &input, &weight, &bias};
    for (const auto* operand : operands) {
        TORCH_CHECK(operand->device().type() == at::kPrivateUse1 && operand->scalar_type() == at::kHalf &&
                    operand->is_contiguous() && operand->storage_offset() == 0,
                    "FastWAM stable Linear requires contiguous, owned FP16 RPU buffers");
    }
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 && output.dim() == 2 && bias.dim() == 1,
                "FastWAM stable Linear expects [M,K], [N,K], [M,N], [N]");
    const auto m = input.size(0), k = input.size(1), n = weight.size(0);
    TORCH_CHECK(m > 0 && m % 16 == 0 && k > 0 && k % 16 == 0 && n > 0 && n % 128 == 0 &&
                weight.size(1) == k && output.size(0) == m && output.size(1) == n && bias.size(0) == n,
                "FastWAM stable Linear requires an eight-core column-partition geometry");
    TORCH_CHECK(address_slot.device().is_cpu() && address_slot.scalar_type() == at::kLong &&
                address_slot.is_contiguous() && address_slot.numel() == operands.size(),
                "FastWAM stable Linear requires four persistent host address slots");

    auto* addresses = reinterpret_cast<uint64_t*>(address_slot.data_ptr<int64_t>());
    std::array<uint64_t, 4> current{};
    for (size_t index = 0; index < operands.size(); ++index) {
        current[index] = rhino_lkn::RpuGetDevAddr(operands[index]->data_ptr());
        TORCH_CHECK(current[index] != 0, "FastWAM stable Linear could not resolve a device buffer");
        for (size_t prior = 0; prior < index; ++prior) {
            TORCH_CHECK(current[index] != current[prior], "FastWAM stable Linear buffers must be distinct");
        }
        TORCH_CHECK(addresses[index] == 0 || addresses[index] == current[index],
                    "FastWAM stable Linear buffer changed after preparation");
    }
    for (size_t index = 0; index < operands.size(); ++index) {
        addresses[index] = current[index];
    }
    if (graph_dma::active()) {
        auto& graph = RpuKernelGraph::active();
        if (graph.state() == RpuKernelGraph::State::RECORDING) {
            graph.keep_alive(address_slot);
            for (const auto* operand : operands) {
                graph.keep_alive(*operand);
            }
        }
    }
    rpu_launch_linear_ddr_kernel(input, weight, output, bias, true, 1, addresses,
                                 0, nullptr, 8, {}, true);
}

void replay_fixed_graph() {
    RpuKernelGraph::active().skip_op_stream_for_fast_replay();
}
}  // namespace

void register_fastwam_ops(torch::Library& m) {
    m.def("fastwam_vae_conv(Tensor input, Tensor weight, Tensor bias, Tensor(a!) out, int stride, "
          "int top, int bottom, int left, int right, Tensor? gamma=None, Tensor? skip=None) -> ()",
          TORCH_FN(convolution_into));
    m.def("fastwam_vae_attention(Tensor qkv, Tensor mask, Tensor(a!) out) -> ()", TORCH_FN(middle_attention_into));
    m.def("fastwam_latent_patches(Tensor input, Tensor shift, Tensor scale, Tensor(a!) latents, "
          "Tensor(b!) output) -> ()", TORCH_FN(latent_patch_layout_into));
    m.def("fastwam_state_token(Tensor state, Tensor(a!) context, int row) -> ()", TORCH_FN(install_state_token));
    m.def("fastwam_math(Tensor input, Tensor? rhs, Tensor(a!) output, str op, "
          "float scalar=0.0, bool shard_rows=False) -> ()", TORCH_FN(math_into));
    m.def("fastwam_linear(Tensor input, Tensor weight, Tensor bias, Tensor(a!) output, Tensor(b!) address_slot) -> ()",
          TORCH_FN(linear_into_stable));
    m.def("fastwam_umt5_layer(Tensor input, Tensor[] weights, Tensor norm1, Tensor norm2, float eps, "
          "Tensor relative, Tensor keep, Tensor mask, float ffn_scale, Tensor(a!) output) -> ()",
          TORCH_FN(umt5_layer_into));
    m.def("fastwam_replay() -> ()", TORCH_FN(replay_fixed_graph));
}
