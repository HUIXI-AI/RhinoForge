#include <torch/library.h>

#include <array>

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

namespace {
constexpr int kWidth = 3072, kHeads = 24, kCores = 8, kHeadSize = 128;
constexpr int kLocalWidth = kWidth / kCores;

void require_device(const at::Tensor& t) {
    TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == at::kHalf &&
                t.is_contiguous() && t.numel() > 0 && t.numel() % 16 == 0,
                "FastWAM operation requires contiguous aligned FP16 device storage");
}

uint32_t alloc(int64_t elements) {
    return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elements * sizeof(c10::Half)));
}

void load(const at::Tensor& source, uint32_t target, int64_t elements = 0) {
    rpu_launch_ddr_broadcast_spm_dma(source, 0, elements ? elements : source.numel(), target, 1);
}

void distribute_heads(uint32_t source, uint32_t scratch, int64_t rows, uint32_t target) {
    rpu_launch_permute3d_spm_kernel(source, scratch, rows, kCores, kLocalWidth, {1, 0, 2}, 1);
    rpu_launch_spm_scatter_spm_dma(scratch, rows * kLocalWidth,
                                 rows * kLocalWidth * sizeof(c10::Half), target, kCores);
}

void check_cache(const at::Tensor& key, const at::Tensor& value) {
    require_device(key);
    require_device(value);
    TORCH_CHECK(key.sizes() == at::IntArrayRef({1, 9, 3, 8, 8, 16, 16}) && value.sizes() == key.sizes(),
                "Unsupported FastWAM action KV layout");
}

void insert_kv(const at::Tensor& key, const at::Tensor& value, at::Tensor& key_cache,
               at::Tensor& value_cache, int64_t rows, int64_t position,
               const at::Tensor* cos = nullptr, const at::Tensor* sin = nullptr) {
    SpmAllocator::ScopedTemporary scope;
    const auto dense = alloc(rows * kWidth), scratch = alloc(rows * kWidth);
    const auto k = alloc(rows * kLocalWidth), v = alloc(rows * kLocalWidth);
    load(key, dense, rows * kWidth);
    if (cos) {
        rpu_launch_rope_spm_kernel(dense, cos->data_ptr<c10::Half>(), sin->data_ptr<c10::Half>(),
                                   rows, kHeads, kHeadSize, 0, 1);
    }
    distribute_heads(dense, scratch, rows, k);
    load(value, dense, rows * kWidth);
    distribute_heads(dense, scratch, rows, v);
    const auto plan = rpu_resolve_kvinsert_segment_plan_auto(
        position, rows, rows, kCores, kHeads, kHeadSize, KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16);
    const auto base = SPM_ALLOC.addr(0, 0);
    rpu_launch_insert_kvcache_spm_unified_with_plan(key_cache, value_cache, k - base, v - base,
                                                  kHeads, kHeadSize, kCores, 0, 0, rows, plan);
}

void prepare_action_kv(const at::Tensor& key, const at::Tensor& value, at::Tensor& key_cache,
                       at::Tensor& value_cache) {
    require_device(key);
    require_device(value);
    check_cache(key_cache, value_cache);
    const bool visual = key.size(0) == 98;
    TORCH_CHECK(graph_dma::active() && key.sizes() == at::IntArrayRef({visual ? 98 : 144, kWidth}) &&
                value.sizes() == key.sizes(), "Unsupported FastWAM fixed prefix");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    insert_kv(key, value, key_cache, value_cache, visual ? 98 : 129, 0);
}

void cached_action_attention(const at::Tensor& query, const std::optional<at::Tensor>& key,
                             const std::optional<at::Tensor>& value, const std::optional<at::Tensor>& cos,
                             const std::optional<at::Tensor>& sin, at::Tensor& out,
                             at::Tensor& key_cache, at::Tensor& value_cache) {
    constexpr int rows = 32;
    require_device(query);
    require_device(out);
    check_cache(key_cache, value_cache);
    const bool self = key.has_value();
    TORCH_CHECK(graph_dma::active() && query.sizes() == at::IntArrayRef({rows, kWidth}) &&
                out.sizes() == query.sizes() && self == value.has_value() && self == cos.has_value() &&
                self == sin.has_value(), "Unsupported FastWAM cached action attention");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    if (self) {
        for (const auto* tensor : {&*key, &*value, &*cos, &*sin}) require_device(*tensor);
        TORCH_CHECK(key->sizes() == query.sizes() && value->sizes() == query.sizes() &&
                    cos->sizes() == at::IntArrayRef({rows, 64}) && sin->sizes() == cos->sizes(),
                    "Invalid FastWAM action tail and RoPE layout");
        if (RpuKernelGraph::active().state() == RpuKernelGraph::State::RECORDING) {
            RpuKernelGraph::active().keep_alive(*cos);
            RpuKernelGraph::active().keep_alive(*sin);
        }
        insert_kv(*key, *value, key_cache, value_cache, rows, 98, &*cos, &*sin);
    }
    SpmAllocator::ScopedTemporary scope;
    const auto dense = alloc(rows * kWidth), scratch = alloc(rows * kWidth);
    const auto q = alloc(rows * kLocalWidth), y = alloc(rows * kLocalWidth);
    const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, kHeadSize, kHeads, kHeads, kCores, 0};
    const auto tmp = alloc(sdpa_compute_tmp_v16_size(cfg, rows) * 16);
    const auto base = SPM_ALLOC.addr(0, 0);
    load(query, dense);
    if (self) {
        rpu_launch_rope_spm_kernel(dense, cos->data_ptr<c10::Half>(), sin->data_ptr<c10::Half>(),
                                   rows, kHeads, kHeadSize, 0, 1);
    }
    distribute_heads(dense, scratch, rows, q);
    rpu_launch_sdpa_spm_unified_kernel_v2(key_cache, value_cache, 0, std::nullopt,
        q - base, y - base, tmp - base, 0, rows, kHeads, kHeads, kHeadSize, self ? 130 : 129, kCores, kCores);
    rpu_launch_spm_gather_spm_dma(y, rows * kLocalWidth, scratch, kCores);
    rpu_launch_permute3d_spm_kernel(scratch, dense, kCores, rows, kLocalWidth, {1, 0, 2}, 1);
    rpu_launch_spm_copy_ddr_dma(dense, out, 0, out.numel());
}

void math_into(const at::Tensor& x, const std::optional<at::Tensor>& rhs,
               const std::optional<at::Tensor>& beta, at::Tensor& out,
               const std::string& op, double scalar, bool shard_rows) {
    require_device(x);
    require_device(out);
    TORCH_CHECK(x.dim() == 2 && x.sizes() == out.sizes() && x.size(0) <= 2048 &&
                x.size(1) <= 14336 && x.numel() <= 512 * 1024 && graph_dma::active(),
                "Unsupported FastWAM math geometry or capture state: ", op, " ", x.sizes());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const int cores = shard_rows && x.size(0) % kCores == 0 ? kCores : 1;
    const auto rows = x.size(0) / cores, cols = x.size(1), elements = rows * cols;
    const auto source = alloc(elements), dest = alloc(elements);
    const auto load_operand = [&](const at::Tensor& operand, uint32_t destination, bool sharded) {
        if (sharded && cores > 1) {
            rpu_launch_ddr_scatter_spm_dma(operand, 0, elements, elements * sizeof(c10::Half), destination, cores);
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
        if (op == "ln" || op == "rms") {
            TORCH_CHECK(rhs->numel() == cols, "FastWAM normalization affine width mismatch");
            if (op == "ln") {
                TORCH_CHECK(beta.has_value() && beta->numel() == cols, "Missing FastWAM LayerNorm bias");
                require_device(*beta);
                const auto bias = alloc(cols);
                load_operand(*beta, bias, false);
                rpu_launch_layernorm_spm_kernel(source, dest, other, bias, rows, cols, scalar, false, 0, cores);
            } else {
                rpu_launch_rmsnorm_spm_kernel(source, dest, other, rows, cols, scalar,
                                              RpuRmsNormSpmRoute::BASE, cores);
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
    if (cores == 1) {
        rpu_launch_spm_copy_ddr_dma(dest, out, 0, out.numel());
    } else {
        rpu_launch_spm_scatter_ddr_dma(dest, out, 0, elements, elements * sizeof(c10::Half), cores);
    }
}

void norm_modulate_into(const at::Tensor& input, const at::Tensor& gamma,
                        const at::Tensor& beta, const at::Tensor& scale,
                        const at::Tensor& shift, at::Tensor& output) {
    for (const auto* t : std::array<const at::Tensor*, 6>{&input, &gamma, &beta, &scale, &shift, &output}) {
        require_device(*t);
    }
    const auto rows = input.size(0), cols = input.size(1);
    TORCH_CHECK(graph_dma::active() && input.sizes() == at::IntArrayRef({rows, cols}) &&
                ((rows == 32 && cols == 1024) || (rows == 112 && cols == 3072)) &&
                output.sizes() == input.sizes() && gamma.numel() == cols && beta.numel() == cols &&
                scale.numel() == cols && shift.numel() == cols, "Unsupported FastWAM norm/modulation geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto x = alloc(input.numel()), y = alloc(input.numel());
    const auto a = alloc(cols), b = alloc(cols);
    load(input, x);
    load(gamma, a);
    load(beta, b);
    rpu_launch_layernorm_spm_kernel(x, y, a, b, rows, cols, 1e-6, false, 0, 1);
    load(scale, a);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(a, y, x, rows, cols, c10::Half(1), ValuOpType::MUL, false, 1);
    load(shift, b);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(b, x, y, rows, cols, c10::Half(1), ValuOpType::ADD, false, 1);
    rpu_launch_spm_copy_ddr_dma(y, output, 0, output.numel());
}

void gated_residual_into(const at::Tensor& base, const at::Tensor& gate,
                         const at::Tensor& residual, at::Tensor& output) {
    for (const auto* t : std::array<const at::Tensor*, 4>{&base, &gate, &residual, &output}) require_device(*t);
    const auto rows = base.size(0), cols = base.size(1);
    TORCH_CHECK(graph_dma::active() && base.sizes() == at::IntArrayRef({rows, cols}) &&
                ((rows == 32 && cols == 1024) || (rows == 112 && cols == 3072)) &&
                residual.sizes() == base.sizes() && output.sizes() == base.sizes() && gate.numel() == cols,
                "Unsupported FastWAM gated residual geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto x = alloc(base.numel()), y = alloc(base.numel()), z = alloc(base.numel()), g = alloc(cols);
    load(residual, x);
    load(gate, g);
    rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(g, x, y, rows, cols, c10::Half(1), ValuOpType::MUL, false, 1);
    load(base, z);
    rpu_launch_eltwise_binary_spm_kernel(z, y, x, base.numel(), ValuOpType::ADD, c10::Half(1), 1);
    rpu_launch_spm_copy_ddr_dma(x, output, 0, output.numel());
}

void dense_attention_into(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                          const std::optional<at::Tensor>& pre_k, const std::optional<at::Tensor>& pre_v,
                          const std::optional<at::Tensor>& cos, const std::optional<at::Tensor>& sin,
                          at::Tensor& out, at::Tensor& k_cache, at::Tensor& v_cache,
                          const std::optional<at::Tensor>& key_export) {
    for (const auto* t : {&q, &k, &v, static_cast<const at::Tensor*>(&out),
                         static_cast<const at::Tensor*>(&k_cache), static_cast<const at::Tensor*>(&v_cache)}) {
        require_device(*t);
    }
    const bool video = q.size(0) == 112, prefix = pre_k.has_value(), rotary = cos.has_value();
    const int64_t m = video ? 98 : 32, physical = video ? 112 : 32;
    const int64_t lengths = prefix ? 130 : rotary ? 98 : 129;
    TORCH_CHECK(graph_dma::active() && q.sizes() == at::IntArrayRef({physical, kWidth}) &&
                k.sizes() == at::IntArrayRef({rotary ? physical : 144, kWidth}) && v.sizes() == k.sizes() &&
                out.sizes() == q.sizes() && k_cache.sizes() == at::IntArrayRef({1, 9, 3, 8, 8, 16, 16}) &&
                v_cache.sizes() == k_cache.sizes(), "Unsupported FastWAM dense attention geometry");
    TORCH_CHECK(prefix == pre_v.has_value() && rotary == sin.has_value() &&
                (!prefix || (!video && rotary)) && (video || rotary == prefix) &&
                key_export.has_value() == (video && rotary), "Invalid FastWAM attention mode");
    if (prefix) {
        TORCH_CHECK(pre_k->sizes() == at::IntArrayRef({98, kWidth}) &&
                    pre_v->sizes() == pre_k->sizes(), "Invalid FastWAM visual prefix");
        require_device(*pre_k);
        require_device(*pre_v);
    }
    if (rotary) {
        TORCH_CHECK(cos->sizes() == at::IntArrayRef({m, 64}) && sin->sizes() == cos->sizes(),
                    "Invalid FastWAM RoPE tables");
        require_device(*cos);
        require_device(*sin);
        if (RpuKernelGraph::active().state() == RpuKernelGraph::State::RECORDING) {
            RpuKernelGraph::active().keep_alive(*cos);
            RpuKernelGraph::active().keep_alive(*sin);
        }
    }

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto raw = alloc(lengths * kWidth), permuted = alloc(lengths * kWidth);
    const auto q_local = alloc(m * kLocalWidth);
    const auto k_local = alloc(lengths * kLocalWidth), v_local = alloc(lengths * kLocalWidth);
    const auto out_local = alloc(m * kLocalWidth);
    const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, kHeadSize, kHeads, kHeads, kCores, 0};
    const auto sdpa_tmp = alloc(sdpa_compute_tmp_v16_size(cfg, m) * 16);
    const auto distribute = [&](int64_t rows, uint32_t dst) {
        rpu_launch_permute3d_spm_kernel(raw, permuted, rows, kCores, kLocalWidth, {1, 0, 2}, 1);
        rpu_launch_spm_scatter_spm_dma(permuted, rows * kLocalWidth,
                                     rows * kLocalWidth * sizeof(c10::Half), dst, kCores);
    };
    const auto rotate = [&](uint32_t address) {
        rpu_launch_rope_spm_kernel(address, cos->data_ptr<c10::Half>(), sin->data_ptr<c10::Half>(),
                                   m, kHeads, kHeadSize, 0, 1);
    };
    load(q, raw, m * kWidth);
    if (rotary) rotate(raw);
    distribute(m, q_local);
    if (prefix) {
        const auto tail = raw + 98 * kWidth * sizeof(c10::Half);
        load(*pre_k, raw);
        load(k, tail);
        rotate(tail);
    } else {
        load(k, raw, lengths * kWidth);
        if (rotary) {
            rotate(raw);
            require_device(*key_export);
            TORCH_CHECK(key_export->sizes() == at::IntArrayRef({m, kWidth}), "Invalid FastWAM video key export");
            rpu_launch_spm_copy_ddr_dma(raw, *key_export, 0, m * kWidth);
        }
    }
    distribute(lengths, k_local);
    if (prefix) {
        load(*pre_v, raw);
        load(v, raw + 98 * kWidth * sizeof(c10::Half));
    } else {
        load(v, raw, lengths * kWidth);
    }
    distribute(lengths, v_local);
    const auto plan = rpu_resolve_kvinsert_segment_plan_auto(
        0, lengths, lengths, kCores, kHeads, kHeadSize, KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16);
    const auto base = SPM_ALLOC.addr(0, 0);
    rpu_launch_insert_kvcache_spm_unified_with_plan(k_cache, v_cache, k_local - base, v_local - base,
                                                  kHeads, kHeadSize, kCores, 0, 0, lengths, plan);
    rpu_launch_sdpa_spm_unified_kernel_v2(k_cache, v_cache, 0, std::nullopt,
        q_local - base, out_local - base, sdpa_tmp - base, 0, m, kHeads, kHeads,
        kHeadSize, lengths, kCores, kCores);
    rpu_launch_spm_gather_spm_dma(out_local, m * kLocalWidth, permuted, kCores);
    rpu_launch_permute3d_spm_kernel(permuted, raw, kCores, m, kLocalWidth, {1, 0, 2}, 1);
    rpu_launch_spm_copy_ddr_dma(raw, out, 0, m * kWidth);
}

void text_attention_into(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const at::Tensor& bias, at::Tensor& out) {
    constexpr int rows = 128, dim = 64, local_heads = 8;
    constexpr int qkv_count = local_heads * rows * dim, scores_count = local_heads * rows * rows;
    for (const auto* t : {&q, &k, &v, &bias, static_cast<const at::Tensor*>(&out)}) require_device(*t);
    TORCH_CHECK(graph_dma::active() && q.sizes() == at::IntArrayRef({kCores, local_heads, rows, dim}) &&
                k.sizes() == q.sizes() && v.sizes() == at::IntArrayRef({kCores, local_heads, rows, rows}) &&
                out.sizes() == v.sizes() &&
                bias.sizes() == at::IntArrayRef({kCores, local_heads, rows, rows}),
                "Unsupported FastWAM UMT5 biased attention geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto qs = alloc(qkv_count), ks = alloc(qkv_count), kt = alloc(qkv_count);
    const auto vs = alloc(scores_count), output = alloc(scores_count);
    const auto logits = alloc(scores_count), relative_bias = alloc(scores_count), weights = alloc(scores_count);
    const auto shard = [](const at::Tensor& src, int64_t count, uint32_t dst) {
        rpu_launch_ddr_scatter_spm_dma(src, 0, count, count * sizeof(c10::Half), dst, kCores);
    };
    shard(q, qkv_count, qs);
    shard(k, qkv_count, ks);
    shard(v, scores_count, vs);
    shard(bias, scores_count, relative_bias);
    rpu_launch_permute3d_spm_kernel(ks, kt, local_heads, rows, dim, {0, 2, 1}, kCores);
    rpu_launch_bmm_spm_kernel(qs, kt, logits, rows, rows, dim, local_heads, kCores);
    rpu_launch_eltwise_binary_spm_kernel(logits, relative_bias, weights, scores_count,
                                        ValuOpType::ADD, c10::Half(1.f), kCores);
    rpu_launch_softmax_c16_spm_kernel(weights, logits, local_heads * rows, rows, kCores);
    rpu_launch_bmm_spm_kernel(logits, vs, output, rows, rows, rows, local_heads, kCores);
    rpu_launch_spm_scatter_ddr_dma(output, out, 0, scores_count, scores_count * sizeof(c10::Half), kCores);
}

void dense_text_attention_into(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                               const at::Tensor& relative, const at::Tensor& keep,
                               const at::Tensor& mask, at::Tensor& out) {
    constexpr int rows = 128, dim = 64, heads = 64, local_heads = 8;
    constexpr int head_rows = local_heads * rows;
    constexpr int qkv_count = head_rows * dim, score_count = head_rows * rows;
    for (const auto* t : {&q, &k, &v, &relative, &keep, &mask, static_cast<const at::Tensor*>(&out)}) {
        require_device(*t);
    }
    TORCH_CHECK(graph_dma::active() && q.sizes() == at::IntArrayRef({rows, heads * dim}) &&
                k.sizes() == q.sizes() && v.sizes() == q.sizes() && out.sizes() == q.sizes() &&
                relative.sizes() == at::IntArrayRef({kCores, local_heads, rows, rows}) &&
                keep.numel() == rows && mask.numel() == rows,
                "Unsupported FastWAM UMT5 dense attention geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto raw = alloc(q.numel()), layout = alloc(q.numel());
    const auto qs = alloc(qkv_count), ks = alloc(qkv_count), kt = alloc(qkv_count);
    const auto vpad = alloc(score_count), vs = alloc(score_count);
    const auto logits = alloc(score_count), bias = alloc(score_count), data = alloc(score_count);
    const auto keep_spm = alloc(rows), mask_spm = alloc(rows);
    const auto ingest = [&](const at::Tensor& input, uint32_t dst) {
        load(input, raw);
        rpu_launch_permute3d_spm_kernel(raw, layout, rows, heads, dim, {1, 0, 2}, 1);
        rpu_launch_spm_scatter_spm_dma(layout, qkv_count, qkv_count * sizeof(c10::Half), dst, kCores);
    };
    ingest(q, qs);
    ingest(k, ks);
    ingest(v, vpad);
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
    rpu_launch_spm_gather_spm_dma(vpad, qkv_count, layout, kCores);
    rpu_launch_permute3d_spm_kernel(layout, raw, heads, rows, dim, {1, 0, 2}, 1);
    rpu_launch_spm_copy_ddr_dma(raw, out, 0, out.numel());
}

void vae_conv_tile_into(const at::Tensor& image, const at::Tensor& weight,
                        const at::Tensor& bias, at::Tensor& out) {
    for (const auto* t : {&image, &weight, &bias, static_cast<const at::Tensor*>(&out)}) require_device(*t);
    const int height = image.size(0), width = image.size(1);
    TORCH_CHECK(graph_dma::active() && height == 30 && width == 226 &&
                image.sizes() == at::IntArrayRef({height, width, 32}) &&
                weight.sizes() == at::IntArrayRef({160, 3, 3, 32}) &&
                bias.sizes() == at::IntArrayRef({176}) &&
                out.sizes() == at::IntArrayRef({height - 2, width - 2, 176}),
                "Unsupported FastWAM VAE convolution tile geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto in = alloc(image.numel()), w = alloc(weight.numel());
    const auto b = alloc(bias.numel()), dst = alloc(out.numel());
    load(image, in);
    load(weight, w);
    load(bias, b);
    rpu_launch_conv2d_spm_kernel(in / 32, w / 32, dst / 32, b / 32, 1, 16, height, width,
                                160, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, 1, true);
    rpu_launch_spm_copy_ddr_dma(dst, out, 0, out.numel());
}

void replay_fixed_action_graph() {
    // Only used by the task-local ActionGraph with immutable topology and
    // owner-held DDR operands. The runtime also checks its replay admission.
    RpuKernelGraph::active().skip_op_stream_for_fast_replay();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(fastwam_r1, m) {
    m.def("norm_modulate_into(Tensor input, Tensor gamma, Tensor beta, Tensor scale, Tensor shift, Tensor(a!) output) -> ()",
          TORCH_FN(norm_modulate_into));
    m.def("gated_residual_into(Tensor base, Tensor gate, Tensor residual, Tensor(a!) output) -> ()",
          TORCH_FN(gated_residual_into));
    m.def("prepare_action_kv(Tensor key, Tensor value, Tensor(a!) key_cache, Tensor(b!) value_cache) -> ()",
          TORCH_FN(prepare_action_kv));
    m.def("cached_action_attention(Tensor query, Tensor? key, Tensor? value, Tensor? cos, Tensor? sin, Tensor(a!) out, Tensor(b!) key_cache, Tensor(c!) value_cache) -> ()",
          TORCH_FN(cached_action_attention));
    m.def("math_into(Tensor input, Tensor? rhs, Tensor? beta, Tensor(a!) output, str op, float scalar=0.0, bool shard_rows=False) -> ()",
          TORCH_FN(math_into));
    m.def("dense_attention_into(Tensor q, Tensor k, Tensor v, Tensor? pre_k, Tensor? pre_v, Tensor? cos, Tensor? sin, Tensor(a!) out, Tensor(b!) k_cache, Tensor(c!) v_cache, Tensor(d!)? key_export=None) -> ()",
          TORCH_FN(dense_attention_into));
    m.def("text_attention_into(Tensor q, Tensor k, Tensor v, Tensor bias, Tensor(a!) out) -> ()", TORCH_FN(text_attention_into));
    m.def("dense_text_attention_into(Tensor q, Tensor k, Tensor v, Tensor relative, Tensor keep, Tensor mask, Tensor(a!) output) -> ()",
          TORCH_FN(dense_text_attention_into));
    m.def("vae_conv_tile_into(Tensor image, Tensor weight, Tensor bias, Tensor(a!) out) -> ()", TORCH_FN(vae_conv_tile_into));
    m.def("replay_fixed_action_graph() -> ()", TORCH_FN(replay_fixed_action_graph));
}
