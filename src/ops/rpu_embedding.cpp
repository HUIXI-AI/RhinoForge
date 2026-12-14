// rpu_embedding.cpp — on-device embedding gather (llama_gather_embedding).
//
// Hardware kernel: `llama_gather_embedding`, fetched by name via KernelCache.
// Gather num_ids fp16 rows from the DDR vocabulary without embedding scaling.
// Output must be SPM with a 32-bit byte address; copy it to DDR after the gather.
// DDR input addresses use 256-byte units.
// Register contract; a u32 occupies two consecutive u16 slots:
//     param0 (reg0/1): ids_count   param2 (reg2): blk=32   param3 (reg3): last_blk
//     param4 (reg4/5): ids>>8      param6 (reg6/7): vocab>>8
//     param8 (reg8/9): output addr param10 (reg10): hidden  param21 (reg21): tp
//     grid (reg64-66): {ceil(ids/32),1,1}
// The CPU-vs-device cos-gate (tests/ops/test_embedding_gather_isolated.py) is the
// oracle that this packing is correct.

#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <c10/util/Half.h>
#include <torch/library.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

using namespace ::rhino_lkn;

// Gather num_ids fp16 rows from vocab (DDR) into out_spm_addr (core-0 SPM).
static void launch_gather_embedding(
    c10::Half *vocab_ptr,   // [V, H] fp16 DDR (256B aligned)
    int32_t *ids_ptr,       // [num_ids] int32 DDR (256B aligned)
    uint32_t out_spm_addr,  // [num_ids, H] fp16 SPM (32-bit core-0 byte address)
    int64_t num_ids,
    int64_t hidden_size,
    int num_cores, bool record)
{
    TORCH_CHECK(vocab_ptr != nullptr && ids_ptr != nullptr,
                "rpu_launch_gather_embedding_kernel: null pointer");
    TORCH_CHECK(num_ids > 0 && hidden_size > 0,
                "rpu_launch_gather_embedding_kernel: num_ids/hidden must be positive (",
                num_ids, "/", hidden_size, ")");

    const uint64_t ids_addr_raw = RpuGetDevAddr(ids_ptr);
    const uint64_t vocab_addr_raw = RpuGetDevAddr(vocab_ptr);
    // ids + vocab are read via glarge (>>8) → require 256B alignment. Fail loud
    // (silent low-bit truncation would give deterministically wrong rows = P3).
    TORCH_CHECK((ids_addr_raw & 0xFFu) == 0,
                "gather_embedding: ids must be 256B aligned (got ", ids_addr_raw, ")");
    TORCH_CHECK((vocab_addr_raw & 0xFFu) == 0,
                "gather_embedding: vocab must be 256B aligned (got ", vocab_addr_raw, ")");

    const uint64_t ids_addr = ids_addr_raw >> 8;     // glarge
    const uint64_t vocab_addr = vocab_addr_raw >> 8; // glarge
    const uint32_t out_addr = out_spm_addr;          // g1b byte address (SPM, < 4 GB)

    const int normal_blk = 32;
    const int blk_cnt = static_cast<int>((num_ids + normal_blk - 1) / normal_blk);
    const int last_blk = static_cast<int>(num_ids - static_cast<int64_t>(normal_blk) * (blk_cnt - 1));
    const int tp = num_cores;

    Kernel_t *kernel = record
        ? RpuKernelGraph::active().get_kernel_reset(std::string("llama_gather_embedding"))
        : KernelCache::instance().get_kernel("llama_gather_embedding");
    TORCH_CHECK(kernel != nullptr, "Failed to get llama_gather_embedding kernel from .ref");

    kernel->set_regs(0, (uint16_t)(num_ids & 0xFFFF));          // param0 lo: ids_count
    kernel->set_regs(1, (uint16_t)((num_ids >> 16) & 0xFFFF));  // param0 hi
    kernel->set_regs(2, (uint16_t)normal_blk);                  // param2: ids/block
    kernel->set_regs(3, (uint16_t)last_blk);                    // param3: last block ids
    kernel->set_regs(4, (uint16_t)(ids_addr & 0xFFFF));         // param4 lo: ids addr>>8
    kernel->set_regs(5, (uint16_t)(ids_addr >> 16));            // param4 hi
    kernel->set_regs(6, (uint16_t)(vocab_addr & 0xFFFF));       // param6 lo: vocab addr>>8
    kernel->set_regs(7, (uint16_t)(vocab_addr >> 16));          // param6 hi
    kernel->set_regs(8, (uint16_t)(out_addr & 0xFFFF));         // param8 lo: out SPM addr
    kernel->set_regs(9, (uint16_t)((out_addr >> 16) & 0xFFFF)); // param9 hi
    kernel->set_regs(10, (uint16_t)hidden_size);                // param10: hidden_size
    kernel->set_regs(21, (uint16_t)tp);                         // param21: tp
    kernel->set_regs(64, (uint16_t)blk_cnt);                    // grid.x
    kernel->set_regs(65, (uint16_t)1);                          // grid.y
    kernel->set_regs(66, (uint16_t)1);                          // grid.z

    auto *wq = GET_QUEUE(num_cores);
    wq->set_broadcast_mode(true);
    std::vector<uint8_t> core_list;
    for (int i = 0; i < num_cores; ++i) core_list.push_back((uint8_t)i);
    wq->enqueu_kernel(*kernel, {(uint16_t)blk_cnt, (uint16_t)1, (uint16_t)1}, core_list);
}

void rpu_launch_gather_embedding_kernel(c10::Half* vocab_ptr, int32_t* ids_ptr,
                                        uint32_t out_spm_addr, int64_t num_ids,
                                        int64_t hidden_size, int num_cores) {
    launch_gather_embedding(vocab_ptr, ids_ptr, out_spm_addr, num_ids, hidden_size, num_cores, false);
}

// Vision fusion writes the image rows. Gather just the compact text tokens
// on the device and place them into their final hidden tensor in one batch.
static at::Tensor qwen_drive_gather_text(const at::Tensor& vocab, const at::Tensor& token_ids,
                                       int64_t image_token) {
    TORCH_CHECK(!RpuKernelGraph::has_active() && vocab.dim() == 2 &&
                    vocab.device().type() == at::kPrivateUse1 && vocab.scalar_type() == at::kHalf &&
                    vocab.is_contiguous() && vocab.size(0) <= INT32_MAX &&
                    vocab.size(1) > 0 && vocab.size(1) <= 8192 && vocab.size(1) % 16 == 0 &&
                    token_ids.device().is_cpu() && token_ids.scalar_type() == at::kLong &&
                    token_ids.dim() == 2 && token_ids.size(0) == 1 && token_ids.is_contiguous() &&
                    token_ids.size(1) > 0 && token_ids.size(1) <= 8192,
                "Qwen-Drive requires CPU token metadata and an FP16 device vocabulary");
    const auto width = vocab.size(1);
    const auto length = token_ids.size(1);
    auto hidden = at::empty({1, length, width}, vocab.options());
    std::vector<int32_t> text;
    std::vector<int64_t> positions;
    const auto* tokens = token_ids.const_data_ptr<int64_t>();
    for (int64_t row = 0; row < length; ++row) {
        if (image_token >= 0 && tokens[row] == image_token) continue;
        TORCH_CHECK(tokens[row] >= 0 && tokens[row] < vocab.size(0), "Qwen-Drive token ID out of range");
        text.push_back(static_cast<int32_t>(tokens[row]));
        positions.push_back(row);
    }
    if (text.empty()) return hidden;
    const auto count = static_cast<int64_t>(text.size());
    auto ids = at::from_blob(text.data(), {count}, at::TensorOptions().dtype(at::kInt)).to(vocab.device());
    auto& kernels = KernelCache::instance();
    if (kernels.get_program("llama_gather_embedding") == nullptr) {
        TORCH_CHECK(kernels.get_kernel("llama_gather_embedding") != nullptr,
                    "Device Qwen-Drive embedding payload is unavailable");
    }
    constexpr int64_t chunk = 64;  // Int32 chunk boundaries preserve the 256-byte DDR alignment.
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scratch;
    const auto spm = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(std::min(count, chunk) * width * 2));
    RpuKernelGraph graph;
    graph.begin();
    try {
        for (const auto& owner : {vocab, ids, hidden}) graph.keep_alive(owner);
        for (int64_t start = 0; start < count; start += chunk) {
            const auto end = std::min(count, start + chunk);
            launch_gather_embedding(vocab.data_ptr<c10::Half>(), ids.data_ptr<int32_t>() + start,
                                    spm, end - start, width, 1, true);
            for (auto first = start; first < end;) {
                auto last = first + 1;
                while (last < end && positions[last] == positions[last - 1] + 1) ++last;
                rpu_launch_spm_copy_ddr_dma(spm + (first - start) * width * 2, hidden,
                                           positions[first] * width, (last - first) * width);
                first = last;
            }
        }
        graph.end();
    } catch (...) {
        graph.abort();
        throw;
    }
    return hidden;
}

// The two BEV taps have different norms but share the same camera-row DMA.
static at::Tensor qwen_drive_bev_norm(const at::Tensor& input, const at::Tensor& weight,
                                      const c10::optional<at::Tensor>& bias,
                                      at::IntArrayRef starts, double eps) {
    constexpr int cores = 8;
    const int64_t rows = bias ? 896 : 448, per_core = rows / cores;
    const int64_t width = bias ? 1024 : 2560;
    auto valid = [&](const at::Tensor& x) {
        return x.device() == input.device() && x.is_contiguous() && x.scalar_type() == at::kHalf;
    };
    TORCH_CHECK(!RpuKernelGraph::has_active() && input.device().type() == at::kPrivateUse1 &&
                valid(input) && input.dim() == 2 && input.size(1) == width &&
                valid(weight) && weight.numel() == width &&
                (!bias || (valid(*bias) && bias->numel() == width)) &&
                !starts.empty() && starts.size() <= 8 && std::isfinite(eps) && eps > 0,
                "Invalid Qwen-Drive BEV feature layout");
    for (auto start : starts)
        TORCH_CHECK(start >= 0 && start <= input.size(0) - rows, "BEV camera rows out of range");
    auto output = at::empty({static_cast<int64_t>(starts.size()) * rows, width}, input.options());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scratch;
    auto alloc = [](int64_t n) { return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(n * 2)); };
    const auto count = per_core * width;
    const auto x = alloc(count), y = alloc(count), gamma = alloc(width), beta = alloc(width);
    RpuKernelGraph graph;
    graph.begin();
    try {
        for (const auto& owner : {input, weight, output}) graph.keep_alive(owner);
        rpu_launch_ddr_broadcast_spm_dma(weight, 0, width, gamma, cores);
        if (bias) {
            graph.keep_alive(*bias);
            rpu_launch_ddr_broadcast_spm_dma(*bias, 0, width, beta, cores);
        }
        int64_t offset = 0;
        for (auto start : starts) {
            rpu_launch_ddr_scatter_spm_dma(input, start * width, count, count * 2, x, cores);
            if (bias)
                rpu_launch_layernorm_spm_kernel(x, y, gamma, beta, per_core, width, eps, false, 0, cores);
            else
                rpu_launch_rmsnorm_spm_kernel(x, y, gamma, per_core, width, eps,
                                              RpuRmsNormSpmRoute::NEWTON, cores);
            // Each vision shard covers two image rows in 2x2 merger order.
            if (bias)
                rpu_launch_permute4d_0213_spm_kernel(y, x, 1, 28, 2, 2 * width, cores);
            rpu_launch_spm_scatter_ddr_dma(bias ? x : y, output, offset, count, count * 2, cores);
            offset += rows * width;
        }
        graph.end();
    } catch (...) {
        graph.abort();
        throw;
    }
    return output;
}

// Each core handles a 32-row RGB strip (two 16-pixel patch rows).
static at::Tensor qwen_drive_patchify(const at::Tensor& input, at::IntArrayRef grids) {
    constexpr int64_t patch_width = 3 * 2 * 16 * 16;
    TORCH_CHECK(!RpuKernelGraph::has_active() && input.device().type() == at::kPrivateUse1 &&
                input.scalar_type() == at::kHalf && input.is_contiguous() && input.dim() == 1 &&
                !grids.empty() && grids.size() % 2 == 0 && grids.size() <= 24,
                "Qwen-Drive requires flattened FP16 camera planes and grid pairs");
    int64_t patches = 0, max_strip = 0;
    for (size_t i = 0; i < grids.size(); i += 2) {
        const auto h = grids[i], w = grids[i + 1];
        TORCH_CHECK(h >= 2 && h <= 64 && w >= 2 && w <= 64 && !(h % 2 || w % 2),
                    "Invalid Qwen-Drive camera grid");
        patches += h * w;
        max_strip = std::max(max_strip, 32 * 16 * w);
    }
    TORCH_CHECK(input.numel() == patches * 3 * 256, "Qwen-Drive input size disagrees with camera grids");
    auto output = at::empty({patches, patch_width}, input.options());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary scratch;
    const auto a = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(max_strip * 6 * 2));
    const auto b = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(max_strip * 3 * 2));
    RpuKernelGraph graph;
    graph.begin();
    try {
        graph.keep_alive(input);
        graph.keep_alive(output);
        int64_t base = 0;
        for (size_t i = 0; i < grids.size(); i += 2) {
            const auto strips = grids[i] / 2, cols = grids[i + 1], strip = 32 * 16 * cols;
            for (int64_t j = 0; j < strips; j += 8) {
                const int cores = std::min<int64_t>(8, strips - j);
                for (int c = 0; c < 3; ++c)
                    rpu_launch_ddr_scatter_spm_dma(input, base + (c * strips + j) * strip,
                                                   strip, strip * 2, a + c * strip * 2, cores);
                rpu_launch_eltwise_binary_scalar_spm_kernel(a, c10::Half(-127.5), a, 3 * strip,
                                                           ValuOpType::ADD, cores);
                rpu_launch_eltwise_binary_scalar_spm_kernel(a, c10::Half(2.f / 255), a, 3 * strip,
                                                           ValuOpType::MUL, cores);
                rpu_launch_permute4d_0213_spm_kernel(a, b, 6, 16, cols, 16, cores);
                rpu_launch_permute4d_0213_spm_kernel(b, a, 1, 3, 2 * cols, 256, cores);
                rpu_launch_permute4d_0213_spm_kernel(a, b, 1, 2, cols / 2, 6 * 256, cores);
                rpu_launch_tile_spm_kernel(b, a, 6 * cols, 1, 256, 1, 2, 1, cores);
                rpu_launch_spm_scatter_ddr_dma(a, output, base * 2 + j * 6 * strip,
                                               6 * strip, 12 * strip, cores);
            }
            base += 3 * strips * strip;
        }
        graph.end();
    } catch (...) {
        graph.abort();
        throw;
    }
    return output;
}

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.def("qwen_drive_patchify(Tensor input, int[] grids) -> Tensor", TORCH_FN(qwen_drive_patchify));
    m.def("qwen_drive_bev_norm(Tensor input, Tensor weight, Tensor? bias, int[] starts, float eps) -> Tensor",
          TORCH_FN(qwen_drive_bev_norm));
    m.def("qwen_drive_gather_text(Tensor vocab, Tensor token_ids, int image_token) -> Tensor",
          TORCH_FN(qwen_drive_gather_text));
}

// torch op: gather_embedding(vocab[V,H] fp16, ids[N] int32) -> [N,H] fp16, all device.
// Stages through SPM (gather writes SPM, then DMA SPM→DDR) — see the file header
// for why a direct >4 GB DDR output can't work with this kernel's g1b store.
at::Tensor rpu_gather_embedding(const at::Tensor &vocab, const at::Tensor &ids)
{
    RECORD_FUNCTION("rpu::gather_embedding", {});
    TORCH_CHECK(vocab.dim() == 2 && vocab.scalar_type() == at::kHalf,
                "gather_embedding: vocab must be [V,H] fp16, got dim=", vocab.dim(),
                " dtype=", vocab.scalar_type());
    TORCH_CHECK(ids.dim() == 1 && ids.scalar_type() == at::kInt,
                "gather_embedding: ids must be [N] int32, got dim=", ids.dim(),
                " dtype=", ids.scalar_type());
    TORCH_CHECK(vocab.is_contiguous() && ids.is_contiguous(),
                "gather_embedding: vocab and ids must be contiguous");
    TORCH_CHECK(vocab.device().type() == at::kPrivateUse1
                && ids.device().type() == at::kPrivateUse1,
                "gather_embedding: vocab and ids must be on device");

    const int64_t H = vocab.size(1);
    const int64_t N = ids.size(0);
    TORCH_CHECK(H % 16 == 0, "gather_embedding: hidden_size must be a multiple of 16, got ", H);

    auto out = at::empty({N, H}, vocab.options());
    const int64_t n_elem = N * H;
    const int64_t out_bytes = n_elem * 2;

    // No flushes here. Flushes are CPU<->device cache-coherency ops, needed only at host
    // boundaries — this op is pure device→device (kernel reads vocab/ids from DDR,
    // writes SPM, DMAs SPM→DDR). Coherency contract: (1) vocab + ids were flushed by
    // their .to('rpu') upload (rpu_copy_ flushes CPU→device) and the CPU never rewrites
    // them; (2) the output is consumed on-device by the next kernel (no CPU read) — or,
    // if a caller reads it back, the .cpu() copy (rpu_copy_ device→CPU) flushes it.
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    using AR = SpmAllocator::AllocRequest;
    auto offsets = SPM_ALLOC.alloc_temporary_aliased({
        AR{out_bytes, 1, 2},   // gather output (phase 1: kernel-write → phase 2: DMA-out)
    });
    const uint32_t out_spm_addr = SPM_ALLOC.addr(0, offsets[0]);

    rpu_launch_gather_embedding_kernel(
        const_cast<c10::Half *>(vocab.data_ptr<c10::Half>()),
        const_cast<int32_t *>(ids.data_ptr<int32_t>()),
        out_spm_addr, N, H, /*num_cores=*/1);

    // SPM → DDR (core-0 SPM holds the full [N,H] gathered rows).
    rpu_launch_spm_copy_ddr_dma_immediate(out_spm_addr, out.data_ptr<c10::Half>(), n_elem);

    SPM_ALLOC.reset_temporary();
    return out;
}

// torch op: assemble_inputs_embeds(vocab[V,H] fp16, ids[N] int32, merged[M,H] fp16,
// img_start) -> [N,H] fp16, all device. Fully on-device inputs_embeds composition for a
// SINGLE contiguous image-token block: gather token embeddings into an SPM scratch,
// scatter the M vision rows into [img_start, img_start+M) via a DDR→SPM DMA, then one
// SPM→DDR copy. NO host memcpy and NO coherency flushes — every step is device→device
// (kernel + DMA). ids must be pre-padded by the caller to the final N (= padded_len),
// so pad rows gather vocab[0] (masked out downstream). The coherency contract is the
// same as gather_embedding (vocab/ids/merged flushed by their .to('rpu') uploads;
// output consumed on-device).
at::Tensor rpu_assemble_inputs_embeds(const at::Tensor &vocab, const at::Tensor &ids,
                                      const at::Tensor &merged, int64_t img_start)
{
    RECORD_FUNCTION("rpu::assemble_inputs_embeds", {});
    TORCH_CHECK(vocab.dim() == 2 && vocab.scalar_type() == at::kHalf,
                "assemble_inputs_embeds: vocab must be [V,H] fp16");
    TORCH_CHECK(ids.dim() == 1 && ids.scalar_type() == at::kInt,
                "assemble_inputs_embeds: ids must be [N] int32");
    TORCH_CHECK(merged.dim() == 2 && merged.scalar_type() == at::kHalf,
                "assemble_inputs_embeds: merged must be [M,H] fp16");
    TORCH_CHECK(vocab.is_contiguous() && ids.is_contiguous() && merged.is_contiguous(),
                "assemble_inputs_embeds: inputs must be contiguous");
    TORCH_CHECK(vocab.device().type() == at::kPrivateUse1
                && ids.device().type() == at::kPrivateUse1
                && merged.device().type() == at::kPrivateUse1,
                "assemble_inputs_embeds: inputs must be on device");
    const int64_t H = vocab.size(1);
    const int64_t N = ids.size(0);
    const int64_t M = merged.size(0);
    TORCH_CHECK(merged.size(1) == H, "assemble_inputs_embeds: merged hidden ", merged.size(1),
                " != vocab hidden ", H);
    TORCH_CHECK(H % 16 == 0, "assemble_inputs_embeds: hidden must be mult of 16, got ", H);
    TORCH_CHECK(img_start >= 0 && img_start + M <= N,
                "assemble_inputs_embeds: image block [", img_start, ",", img_start + M,
                ") out of range [0,", N, ")");

    auto out = at::empty({N, H}, vocab.options());
    const int64_t n_elem = N * H;

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    using AR = SpmAllocator::AllocRequest;
    auto offsets = SPM_ALLOC.alloc_temporary_aliased({
        AR{n_elem * 2, 1, 3},   // composition scratch (gather-write → merge-write → DMA-out)
    });
    const uint32_t spm = SPM_ALLOC.addr(0, offsets[0]);

    // 1. gather all N token embeddings → SPM (image rows get vocab[image_pad], overwritten next).
    rpu_launch_gather_embedding_kernel(
        const_cast<c10::Half *>(vocab.data_ptr<c10::Half>()),
        const_cast<int32_t *>(ids.data_ptr<int32_t>()),
        spm, N, H, /*num_cores=*/1);
    // 2. scatter the M vision rows into the contiguous image block (DDR→SPM, core 0).
    rpu_launch_ddr_broadcast_spm_dma_immediate(
        const_cast<c10::Half *>(merged.data_ptr<c10::Half>()),
        M * H, spm + (uint32_t)(img_start * H * 2), /*num_cores=*/1);
    // 3. SPM → DDR output.
    rpu_launch_spm_copy_ddr_dma_immediate(spm, out.data_ptr<c10::Half>(), n_elem);

    SPM_ALLOC.reset_temporary();
    return out;
}

// Internal synchronous DMA helper implemented in rpu_memcpy.cpp. All input
// owners and the caller's ScopedTemporary remain live until its batch completes;
// this is not a public operator or a replayable Graph API.
void rpu_launch_assembled_prefix_parts_dma_immediate(
    const at::Tensor& prefix, at::TensorList parts, const at::Tensor& runs,
    const at::Tensor& output, uint32_t spm, int64_t chunk_rows);

// Multi-run counterpart of assemble_inputs_embeds. Each published vision part
// has its own DDR owner; a row slice may share that owner without a host copy.
// Token IDs keep gather_embedding's caller-owned in-range-value contract.
at::Tensor rpu_assemble_inputs_embeds_parts(
    const at::Tensor& vocab, const at::Tensor& ids,
    at::TensorList merged_parts, const at::Tensor& runs,
    bool prefix_is_embeddings)
{
    RECORD_FUNCTION("rpu::assemble_inputs_embeds_parts", {});
    TORCH_CHECK(vocab.dim() == 2 && vocab.scalar_type() == at::kHalf &&
                vocab.device().type() == at::kPrivateUse1 && vocab.is_contiguous(),
                "assemble_inputs_embeds_parts: vocab must be contiguous device fp16 [V,H]");
    TORCH_CHECK(ids.dim() == 1 && ids.scalar_type() == at::kInt &&
                ids.device() == vocab.device() && ids.is_contiguous(),
                "assemble_inputs_embeds_parts: ids must be contiguous device int32 [N] on the vocab device");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 2 &&
                runs.scalar_type() == at::kLong && runs.device().is_cpu() &&
                runs.is_contiguous(),
                "assemble_inputs_embeds_parts: runs must be contiguous CPU int64 [n_parts,2]");
    TORCH_CHECK(!vocab.requires_grad() && !ids.requires_grad(),
                "assemble_inputs_embeds_parts: inference tensors only");
    TORCH_CHECK(static_cast<uint64_t>(runs.size(0)) == merged_parts.size(),
                "assemble_inputs_embeds_parts: parts and runs must have equal lengths");
    const int64_t H = vocab.size(1);
    const int64_t N = ids.size(0);
    TORCH_CHECK(!prefix_is_embeddings || vocab.size(0) == N,
                "assemble_inputs_embeds_parts: preassembled prefix rows must equal the ids length");
    TORCH_CHECK(vocab.size(0) > 0 && H > 0 && H % 16 == 0 &&
                H <= std::numeric_limits<uint16_t>::max() && N > 0,
                "assemble_inputs_embeds_parts: positive V/N and 16-aligned H within the gather register range required");
    const int64_t row_bytes = H * static_cast<int64_t>(sizeof(c10::Half));
    TORCH_CHECK(N <= std::numeric_limits<int64_t>::max() / row_bytes,
                "assemble_inputs_embeds_parts: assembled tensor byte count overflows");
    TORCH_CHECK(prefix_is_embeddings ||
                N <= static_cast<int64_t>(SpmAllocator::SPM_PLANNING_BUDGET) / row_bytes,
                "assemble_inputs_embeds_parts: assembled tensor exceeds the SPM planning budget");
    const int64_t out_bytes = N * row_bytes;
    const int64_t n_elem = N * H;
    const int64_t* run_data = runs.data_ptr<int64_t>();
    std::vector<std::pair<int64_t, int64_t>> intervals;
    intervals.reserve(merged_parts.size());
    for (size_t index = 0; index < merged_parts.size(); ++index) {
        const auto& part = merged_parts[index];
        TORCH_CHECK(part.dim() == 2 && part.scalar_type() == at::kHalf &&
                    part.device() == vocab.device() && part.is_contiguous() &&
                    !part.requires_grad(),
                    "assemble_inputs_embeds_parts: every part must be contiguous inference device fp16 [rows,H]");
        const int64_t start = run_data[2 * index];
        const int64_t length = run_data[2 * index + 1];
        TORCH_CHECK(start >= 0 && start <= N && length > 0 && length <= N - start,
                    "assemble_inputs_embeds_parts: run outside token rows");
        TORCH_CHECK(part.size(0) == length && part.size(1) == H,
                    "assemble_inputs_embeds_parts: part shape must match its run length and vocab hidden size");
        intervals.emplace_back(start, start + length);
    }
    std::sort(intervals.begin(), intervals.end());
    for (size_t index = 1; index < intervals.size(); ++index) {
        TORCH_CHECK(intervals[index - 1].second <= intervals[index].first,
                    "assemble_inputs_embeds_parts: image runs must not overlap");
    }
    TORCH_CHECK((RpuGetDevAddr(vocab.data_ptr()) & 255u) == 0 &&
                (RpuGetDevAddr(ids.data_ptr()) & 255u) == 0,
                "assemble_inputs_embeds_parts: vocab and ids must be 256-byte aligned");
    for (const auto& part : merged_parts) {
        TORCH_CHECK((RpuGetDevAddr(part.data_ptr()) & 15u) == 0,
                    "assemble_inputs_embeds_parts: part DMA source must be 16-byte aligned");
    }
    RpuKernelGraph::check_direct_immediate_dma_allowed("assemble_inputs_embeds_parts");
    const size_t aligned_bytes = (static_cast<size_t>(out_bytes) + SpmAllocator::ALIGN - 1)
                                / SpmAllocator::ALIGN * SpmAllocator::ALIGN;
    int64_t chunk_rows = N;
    if (prefix_is_embeddings) {
        const size_t aligned_free = std::min(SPM_ALLOC.free_space(),
                                            SpmAllocator::SPM_PLANNING_BUDGET) / SpmAllocator::ALIGN
                                    * SpmAllocator::ALIGN;
        chunk_rows = std::min(N, static_cast<int64_t>(aligned_free / row_bytes));
        TORCH_CHECK(chunk_rows > 0,
                    "assemble_inputs_embeds_parts: insufficient free SPM for one assembly row");
    } else {
        TORCH_CHECK(aligned_bytes <= SPM_ALLOC.free_space(),
                    "assemble_inputs_embeds_parts: insufficient free SPM for assembly");
    }

    // All data/geometry admission precedes allocation and the first device work.
    auto out = at::empty({N, H}, vocab.options());
    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    SpmAllocator::ScopedTemporary temporary;
    using AR = SpmAllocator::AllocRequest;
    auto offsets = SPM_ALLOC.alloc_temporary_aliased({AR{chunk_rows * row_bytes, 1, 3}});
    const uint32_t spm = SPM_ALLOC.addr(0, offsets[0]);
    if (prefix_is_embeddings) {
        // Reuse one bounded scratch region across row chunks. All chunks and
        // their part intersections remain one ordered synchronous core-0 batch.
        rpu_launch_assembled_prefix_parts_dma_immediate(
            vocab, merged_parts, runs, out, spm, chunk_rows);
        return out;
    } else {
        rpu_launch_gather_embedding_kernel(
            const_cast<c10::Half*>(vocab.data_ptr<c10::Half>()),
            const_cast<int32_t*>(ids.data_ptr<int32_t>()), spm, N, H, /*num_cores=*/1);
    }
    for (size_t index = 0; index < merged_parts.size(); ++index) {
        const int64_t start = run_data[2 * index];
        const int64_t length = run_data[2 * index + 1];
        rpu_launch_ddr_broadcast_spm_dma_immediate(
            const_cast<c10::Half*>(merged_parts[index].data_ptr<c10::Half>()),
            length * H, spm + static_cast<uint32_t>(start * row_bytes), /*num_cores=*/1);
    }
    rpu_launch_spm_copy_ddr_dma_immediate(spm, out.data_ptr<c10::Half>(), n_elem);
    return out;
}

// torch op: assemble_inputs_embeds_rev(vocab[V,H], ids[N], merged_window[M,H],
//   rev_idx[M] int32, runs[n_runs,2] int64 CPU) -> [N,H] fp16, all-device.
// Folds the vision window-REVERSE into the embed composition: gather token embeddings
// into SPM, then for each image run gather merged_window[rev_idx[off:off+len]]
// DIRECTLY into that run's SPM slot (off accumulates across runs). This replaces the
// separate vision reverse-gather (gather_embedding(merged_window, rev_idx) → a merged
// DDR round-trip) + the per-run scatter copies with ONE op — the two gathers seen in
// the trace collapse to (token-gather + per-run reverse-gather), no intermediate DDR
// buffer. `rev_idx[k]` = the window-order row of the k-th spatial-order vision token;
// `runs[r] = (token_start, len)` of image-pad run r (len rows of merged go there).
// merged_window is the RAW vision output (window order, NOT reverse-applied).
at::Tensor rpu_assemble_inputs_embeds_rev(const at::Tensor &vocab, const at::Tensor &ids,
                                          const at::Tensor &merged_window,
                                          const at::Tensor &rev_idx, const at::Tensor &runs)
{
    RECORD_FUNCTION("rpu::assemble_inputs_embeds_rev", {});
    TORCH_CHECK(vocab.dim() == 2 && vocab.scalar_type() == at::kHalf,
                "assemble_inputs_embeds_rev: vocab must be [V,H] fp16");
    TORCH_CHECK(ids.dim() == 1 && ids.scalar_type() == at::kInt,
                "assemble_inputs_embeds_rev: ids must be [N] int32");
    TORCH_CHECK(merged_window.dim() == 2 && merged_window.scalar_type() == at::kHalf,
                "assemble_inputs_embeds_rev: merged_window must be [M,H] fp16");
    TORCH_CHECK(rev_idx.dim() == 1 && rev_idx.scalar_type() == at::kInt,
                "assemble_inputs_embeds_rev: rev_idx must be [M] int32");
    TORCH_CHECK(vocab.is_contiguous() && ids.is_contiguous() && merged_window.is_contiguous()
                && rev_idx.is_contiguous(), "assemble_inputs_embeds_rev: device inputs must be contiguous");
    TORCH_CHECK(vocab.device().type() == at::kPrivateUse1 && ids.device().type() == at::kPrivateUse1
                && merged_window.device().type() == at::kPrivateUse1
                && rev_idx.device().type() == at::kPrivateUse1,
                "assemble_inputs_embeds_rev: vocab/ids/merged_window/rev_idx must be on device");
    TORCH_CHECK(runs.dim() == 2 && runs.size(1) == 2 && runs.scalar_type() == at::kLong
                && runs.device().type() == at::kCPU && runs.is_contiguous(),
                "assemble_inputs_embeds_rev: runs must be a contiguous CPU int64 [n_runs,2]");
    const int64_t H = vocab.size(1);
    const int64_t N = ids.size(0);
    const int64_t M = merged_window.size(0);
    TORCH_CHECK(merged_window.size(1) == H && rev_idx.size(0) == M,
                "assemble_inputs_embeds_rev: shape mismatch (H/M)");
    TORCH_CHECK(H % 16 == 0, "assemble_inputs_embeds_rev: hidden must be mult of 16, got ", H);

    auto out = at::empty({N, H}, vocab.options());
    const int64_t n_elem = N * H;

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    using AR = SpmAllocator::AllocRequest;
    auto offsets = SPM_ALLOC.alloc_temporary_aliased({
        AR{n_elem * 2, 1, 3},   // composition scratch (token-gather → per-run reverse-gather → DMA-out)
    });
    const uint32_t spm = SPM_ALLOC.addr(0, offsets[0]);

    // 1. gather all N token embeddings → SPM (image rows get vocab[image_pad], overwritten next).
    rpu_launch_gather_embedding_kernel(
        const_cast<c10::Half *>(vocab.data_ptr<c10::Half>()),
        const_cast<int32_t *>(ids.data_ptr<int32_t>()),
        spm, N, H, /*num_cores=*/1);
    // 2. per-run: gather merged_window[rev_idx[off:off+len]] → spm[run_start, ...].
    int32_t *rev_base = const_cast<int32_t *>(rev_idx.data_ptr<int32_t>());
    const int64_t *runs_p = runs.data_ptr<int64_t>();
    const int64_t n_runs = runs.size(0);
    int64_t off = 0;
    for (int64_t r = 0; r < n_runs; ++r) {
        const int64_t rs = runs_p[2 * r];
        const int64_t rl = runs_p[2 * r + 1];
        TORCH_CHECK(rs >= 0 && rs + rl <= N, "assemble_inputs_embeds_rev: run [", rs, ",", rs + rl,
                    ") out of [0,", N, ")");
        // rev_idx slice ptr must be 256B aligned for the gather (ids read via glarge>>8).
        // int32 → 256B/4 = 64-element granularity. Wall-OSS runs are 64-token merge blocks.
        TORCH_CHECK((off % 64) == 0,
                    "assemble_inputs_embeds_rev: rev_idx run offset ", off, " not 64-aligned (256B)");
        rpu_launch_gather_embedding_kernel(
            const_cast<c10::Half *>(merged_window.data_ptr<c10::Half>()),
            rev_base + off,
            spm + (uint32_t)(rs * H * 2),
            rl, H, /*num_cores=*/1);
        off += rl;
    }
    TORCH_CHECK(off == M, "assemble_inputs_embeds_rev: sum(run_lens) ", off, " != merged rows ", M);
    // 3. SPM → DDR output.
    rpu_launch_spm_copy_ddr_dma_immediate(spm, out.data_ptr<c10::Half>(), n_elem);

    SPM_ALLOC.reset_temporary();
    return out;
}
