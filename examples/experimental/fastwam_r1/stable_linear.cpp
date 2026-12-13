#include <torch/library.h>
#include <rhino_launch_buffer.h>

#include "graph/graph_runtime.h"
#include "rpu_kernel_decls.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <array>
#include <cstdint>

namespace {

// DDR ingress for the same head-sharded SPM SDPA used by fused policies.
// Logical K/V lengths are preserved by the packed cache; padded tail entries
// are not visible to the attention kernel.
void attention_into(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                    at::Tensor& out, at::Tensor& k_cache, at::Tensor& v_cache) {
    constexpr int cores = 8, heads = 24, local_heads = 3, head_dim = 128;
    const auto q_rows = q.size(1), kv_rows = k.size(1);
    TORCH_CHECK((q_rows == 32 && (kv_rows == 129 || kv_rows == 130)) ||
                (q_rows == 98 && (kv_rows == 98 || kv_rows == 129)),
                "Unsupported FastWAM unmasked attention geometry");
    for (const at::Tensor* operand : std::array<const at::Tensor*, 6>{&q, &k, &v, &out, &k_cache, &v_cache}) {
        TORCH_CHECK(operand->device() == q.device() && operand->device().type() == at::kPrivateUse1 &&
                    operand->scalar_type() == at::kHalf && operand->is_contiguous() && operand->storage_offset() == 0,
                    "FastWAM attention requires owned contiguous FP16 RPU buffers");
    }
    TORCH_CHECK(q.sizes() == at::IntArrayRef({cores, q_rows, local_heads, head_dim}) &&
                k.sizes() == at::IntArrayRef({cores, kv_rows, local_heads, head_dim}) &&
                v.sizes() == k.sizes() && out.sizes() == q.sizes() &&
                k_cache.sizes() == at::IntArrayRef({1, (kv_rows + 15) / 16, local_heads, 8, cores, 16, 16}) &&
                v_cache.sizes() == k_cache.sizes(),
                "FastWAM attention operand layout mismatch");
    TORCH_CHECK(graph_dma::active(),
                "FastWAM attention requires a recorded device Graph");

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    constexpr int mask_none = 0;
    const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, head_dim, heads, heads, cores, mask_none};
    const auto q_elements = q.numel() / cores, kv_elements = k.numel() / cores;
    const auto q_bytes = q_elements * sizeof(c10::Half), kv_bytes = kv_elements * sizeof(c10::Half);
    const auto q_off = SPM_ALLOC.alloc_temporary(q_bytes);
    const auto k_off = SPM_ALLOC.alloc_temporary(kv_bytes);
    const auto v_off = SPM_ALLOC.alloc_temporary(kv_bytes);
    const auto out_off = SPM_ALLOC.alloc_temporary(q_bytes);
    const auto tmp_off = SPM_ALLOC.alloc_temporary(sdpa_compute_tmp_v16_size(cfg, q_rows) * 32);

    rpu_launch_ddr_scatter_spm_dma(q, 0, q_elements, q_bytes, SPM_ALLOC.addr(0, q_off), cores);
    rpu_launch_ddr_scatter_spm_dma(k, 0, kv_elements, kv_bytes, SPM_ALLOC.addr(0, k_off), cores);
    rpu_launch_ddr_scatter_spm_dma(v, 0, kv_elements, kv_bytes, SPM_ALLOC.addr(0, v_off), cores);
    const auto plan = rpu_resolve_kvinsert_segment_plan_auto(
        0, kv_rows, kv_rows, cores, heads, head_dim, KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16);
    rpu_launch_insert_kvcache_spm_unified_with_plan(
        k_cache, v_cache, k_off, v_off, heads, head_dim, cores, 0, 0, kv_rows, plan);
    rpu_launch_sdpa_spm_unified_kernel_v2(
        k_cache, v_cache, mask_none, std::nullopt, q_off, out_off, tmp_off, 0,
        q_rows, heads, heads, head_dim, kv_rows, cores, cores);
    rpu_launch_spm_scatter_ddr_dma(SPM_ALLOC.addr(0, out_off), out, 0, q_elements, q_bytes, cores);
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

void linear_w8_into(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& scale,
                    const at::Tensor& bias, at::Tensor& output) {
    for (const auto* tensor : std::array<const at::Tensor*, 5>{&input, &weight, &scale, &bias, &output}) {
        TORCH_CHECK(tensor->device().type() == at::kPrivateUse1 && tensor->is_contiguous() &&
                    tensor->storage_offset() == 0, "FastWAM W8A16 requires owned contiguous RPU operands");
    }
    TORCH_CHECK(graph_dma::active() && input.dim() == 2 && weight.dim() == 2 && output.dim() == 2 &&
                input.scalar_type() == at::kHalf && output.scalar_type() == at::kHalf &&
                weight.scalar_type() == at::kChar && scale.scalar_type() == at::kHalf && bias.scalar_type() == at::kHalf,
                "FastWAM W8A16 requires a captured INT8 weight and FP16 activations, scales and bias");
    constexpr int cores = 8;
    constexpr int bytes = sizeof(c10::Half);
    const auto m = input.size(0), k = input.size(1), n = weight.size(0), local_n = n / cores;
    TORCH_CHECK(m > 0 && m % 16 == 0 && k > 0 && k % 32 == 0 && n > 0 && n % 256 == 0 &&
                weight.size(1) == k && output.sizes() == at::IntArrayRef({m, n}) &&
                scale.sizes() == at::IntArrayRef({n}) && bias.sizes() == scale.sizes(), "Invalid FastWAM W8A16 geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto allocate = [](int64_t elements) {
        return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elements * bytes));
    };
    const auto x = allocate(m * k), y = allocate(m * local_n), gathered = allocate(m * n), b = allocate(local_n);
    rpu_launch_ddr_broadcast_spm_dma(input, 0, m * k, x, cores);
    rpu_launch_ddr_scatter_spm_dma(bias, 0, local_n, local_n * bytes, b, cores);
    rpu_launch_linear_spm_to_spm_acc16_kernel(x, weight, y, m, n, k, 1, cores, b, scale);
    rpu_launch_all_gather_spm_kernel(y, gathered, m, local_n, bytes, cores,
                                    rpu_resolve_all_gather_schedule(local_n, bytes));
    rpu_launch_spm_copy_ddr_dma(gathered, output, 0, m * n);
}

void project_qkv_w8_into(const at::Tensor& input, at::TensorList weights, at::TensorList scales,
                         at::TensorList biases, at::TensorList gammas, at::TensorList outputs) {
    constexpr int cores = 8;
    constexpr int bytes = sizeof(c10::Half);
    constexpr int64_t width = 3072, local_width = width / cores;
    const auto require = [](const at::Tensor& t, at::ScalarType dtype) {
        TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == dtype && t.is_contiguous() &&
                    t.storage_offset() == 0, "FastWAM QKV requires contiguous RPU operands");
    };
    require(input, at::kHalf);
    const auto m = input.size(0), k = input.size(1);
    TORCH_CHECK(graph_dma::active() && input.sizes() == at::IntArrayRef({m, k}) &&
                (m == 32 || m == 112 || m == 144) && (k == 1024 || k == 3072) &&
                !weights.empty() && weights.size() <= 3 && scales.size() == weights.size() &&
                biases.size() == weights.size() && outputs.size() == weights.size() &&
                gammas.size() <= 2 && gammas.size() <= weights.size(), "Unsupported FastWAM QKV geometry");
    for (size_t index = 0; index < weights.size(); ++index) {
        require(weights[index], at::kChar);
        require(scales[index], at::kHalf);
        require(biases[index], at::kHalf);
        require(outputs[index], at::kHalf);
        TORCH_CHECK(weights[index].sizes() == at::IntArrayRef({width, k}) &&
                    scales[index].sizes() == at::IntArrayRef({width}) && biases[index].sizes() == scales[index].sizes() &&
                    outputs[index].sizes() == at::IntArrayRef({m, width}), "Invalid FastWAM QKV operands");
        if (index < gammas.size()) {
            require(gammas[index], at::kHalf);
            TORCH_CHECK(gammas[index].numel() == width, "Invalid FastWAM QKV gamma");
        }
    }
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto allocate = [](int64_t elements) {
        return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elements * bytes));
    };
    const auto input_spm = allocate(m * k), local = allocate(m * local_width), gathered = allocate(m * width);
    const auto bias = allocate(local_width), gamma = allocate(width);
    const auto normalized = gammas.empty() ? gathered : allocate(m * width);
    rpu_launch_ddr_broadcast_spm_dma(input, 0, m * k, input_spm, cores);
    for (size_t index = 0; index < weights.size(); ++index) {
        rpu_launch_ddr_scatter_spm_dma(biases[index], 0, local_width, local_width * bytes, bias, cores);
        rpu_launch_linear_spm_to_spm_acc16_kernel(input_spm, weights[index], local, m, width, k, 1, cores, bias, scales[index]);
        rpu_launch_all_gather_spm_kernel(local, gathered, m, local_width, bytes, cores,
                                        rpu_resolve_all_gather_schedule(local_width, bytes));
        if (index < gammas.size()) {
            rpu_launch_ddr_broadcast_spm_dma(gammas[index], 0, width, gamma, 1);
            rpu_launch_rmsnorm_spm_kernel(gathered, normalized, gamma, m, width, 1e-6, RpuRmsNormSpmRoute::BASE, 1);
        }
        rpu_launch_spm_copy_ddr_dma(index < gammas.size() ? normalized : gathered, outputs[index], 0, m * width);
    }
}

void ffn_w8_into(const at::Tensor& input, const at::Tensor& up, const at::Tensor& up_scale,
                 const at::Tensor& up_bias, const at::Tensor& down, const at::Tensor& down_scale,
                 const at::Tensor& down_bias, at::Tensor& output) {
    for (const auto* tensor : std::array<const at::Tensor*, 8>{
             &input, &up, &up_scale, &up_bias, &down, &down_scale, &down_bias, &output}) {
        TORCH_CHECK(tensor->device().type() == at::kPrivateUse1 && tensor->is_contiguous() &&
                    tensor->storage_offset() == 0, "FastWAM fused FFN requires owned contiguous RPU operands");
        TORCH_CHECK(tensor->scalar_type() == ((tensor == &up || tensor == &down) ? at::kChar : at::kHalf),
                    "FastWAM fused FFN requires W8A16 operands");
    }
    constexpr int cores = 8;
    constexpr int bytes = sizeof(c10::Half);
    const auto rows = input.size(0), hidden = input.size(1), ffn = up.size(0);
    TORCH_CHECK(graph_dma::active() &&
                ((rows == 32 && hidden == 1024 && ffn == 4096) ||
                 (rows == 112 && hidden == 3072 && ffn == 14336)) &&
                input.sizes() == at::IntArrayRef({rows, hidden}) && output.sizes() == input.sizes() &&
                up.sizes() == at::IntArrayRef({ffn, hidden}) && down.sizes() == at::IntArrayRef({hidden, ffn}) &&
                up_scale.sizes() == at::IntArrayRef({ffn}) && up_bias.sizes() == up_scale.sizes() &&
                down_scale.sizes() == at::IntArrayRef({hidden}) && down_bias.sizes() == down_scale.sizes(),
                "Unsupported FastWAM fused FFN geometry");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    const auto allocate = [](int64_t elements) {
        return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(elements * bytes));
    };
    const auto local_ffn = ffn / cores, local_hidden = hidden / cores;
    const auto x = allocate(rows * hidden), local = allocate(rows * local_ffn);
    const auto activated = allocate(rows * ffn), bias = allocate(local_ffn);
    rpu_launch_ddr_broadcast_spm_dma(input, 0, rows * hidden, x, cores);
    rpu_launch_ddr_scatter_spm_dma(up_bias, 0, local_ffn, local_ffn * bytes, bias, cores);
    rpu_launch_linear_spm_to_spm_acc16_kernel(x, up, local, rows, ffn, hidden, 1, cores, bias, up_scale);
    rpu_launch_eltwise_unary_spm_kernel(local, local, rows * local_ffn, ValuOpType::ADD, GeluMode::TANH, cores);
    rpu_launch_all_gather_spm_kernel(local, activated, rows, local_ffn, bytes, cores,
                                    rpu_resolve_all_gather_schedule(local_ffn, bytes));
    rpu_launch_ddr_scatter_spm_dma(down_bias, 0, local_hidden, local_hidden * bytes, bias, cores);
    rpu_launch_linear_spm_to_spm_acc16_kernel(activated, down, local, rows, hidden, ffn, 1, cores, bias, down_scale);
    rpu_launch_all_gather_spm_kernel(local, x, rows, local_hidden, bytes, cores,
                                    rpu_resolve_all_gather_schedule(local_hidden, bytes));
    rpu_launch_spm_copy_ddr_dma(x, output, 0, rows * hidden);
}

void bandwidth_copy_into(const at::Tensor& input, at::Tensor& output) {
    constexpr int cores = 8;
    constexpr int64_t per_core = 2 * 1024 * 1024;
    constexpr int64_t chunk = cores * per_core;
    TORCH_CHECK(graph_dma::active() && input.device().type() == at::kPrivateUse1 && input.dim() == 1 &&
                output.device() == input.device() && input.scalar_type() == at::kHalf &&
                output.scalar_type() == at::kHalf && input.is_contiguous() && output.is_contiguous() &&
                input.sizes() == output.sizes() && input.numel() > 0 && input.numel() % chunk == 0 &&
                input.data_ptr() != output.data_ptr(), "Invalid FastWAM DDR bandwidth fixture");
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scope;
    constexpr int64_t bytes = per_core * sizeof(c10::Half);
    const auto scratch = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(bytes));
    // Anchor the fixed DMA sequence in a native Graph segment.
    rpu_launch_fill_spm_kernel(scratch, 16, c10::Half(0), cores);
    for (int64_t first = 0; first < input.numel(); first += chunk) {
        rpu_launch_ddr_scatter_spm_dma(input, first, per_core, bytes, scratch, cores);
        rpu_launch_spm_scatter_ddr_dma(scratch, output, first, per_core, bytes, cores);
    }
}

}  // namespace

TORCH_LIBRARY(fastwam_r1, m) {
    m.def("project_qkv_w8_into(Tensor input, Tensor[] weights, Tensor[] scales, Tensor[] biases, Tensor[] gammas, Tensor(a!)[] outputs) -> ()",
          TORCH_FN(project_qkv_w8_into));
    m.def("bandwidth_copy_into(Tensor input, Tensor(a!) output) -> ()", TORCH_FN(bandwidth_copy_into));
    m.def("ffn_w8_into(Tensor input, Tensor up, Tensor up_scale, Tensor up_bias, Tensor down, Tensor down_scale, Tensor down_bias, Tensor(a!) output) -> ()",
          TORCH_FN(ffn_w8_into));
    m.def("linear_w8_into(Tensor input, Tensor weight, Tensor scale, Tensor bias, Tensor(a!) output) -> ()",
          TORCH_FN(linear_w8_into));
    m.def("linear_into_stable(Tensor input, Tensor weight, Tensor bias, Tensor(a!) output, Tensor(b!) address_slot) -> ()",
          TORCH_FN(linear_into_stable));
    m.def("attention_into(Tensor q, Tensor k, Tensor v, Tensor(a!) out, Tensor(b!) k_cache, Tensor(c!) v_cache) -> ()",
          TORCH_FN(attention_into));
}
