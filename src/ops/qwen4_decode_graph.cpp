// Qwen4 TP8 decode and 64/128-row prefill. Shape-specific slots use stable DMA
// endpoints. Only immutable layer groups with verified live KV bindings can
// skip the host op walk. Returned tensors never alias staging DDR.
#include <torch/custom_class.h>
#include <torch/library.h>
#include <ATen/Parallel.h>
#include <c10/util/ScopeExit.h>
#include <algorithm>
#include <array>
#include <functional>
#include <cstring>
#include <cmath>
#include <cstdlib>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include "rhino_launch_buffer.h"
#include <limits>
#include <mutex>
#include <optional>
#include "qwen4_hc_fused.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"
#include "rpu_runtime_state.h"
#include "qwen4_spm_launch.h"
#include "rpu_linear_tiling.h"
#include "core/rpu_graph_program_contracts.h"

at::Tensor qwen4_hc_norm_m1_cpu(const at::Tensor& x, const at::Tensor& scale);
at::Tensor qwen4_gate_cpu(const at::Tensor& x, const at::Tensor& weight);

namespace {
constexpr int tp = 8;
constexpr int hidden = 2048;
constexpr int experts = 256;
constexpr int routes = 8;

#include "qwen4_graph_replay.inc"

// Select directly from the completed FP16 vocabulary buffer. Map finite
// sign-magnitude bit patterns into unsigned order, treating both zeros as
// equal. The second pass returns the first occurrence, like torch.argmax.
at::Tensor pick_rows(const at::Tensor& logits, int rows) {
    TORCH_CHECK(rows > 0 && logits.is_contiguous(), "invalid Qwen4 head result");
    const auto width = logits.numel() / rows;
    TORCH_CHECK(width * rows == logits.numel() && width > 0 && width <= 248320 &&
                width % 128 == 0, "invalid Qwen4 head result");
#ifdef __aarch64__
    auto result = at::empty({rows}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    const auto* values = reinterpret_cast<const uint16_t*>(logits.data_ptr<c10::Half>());
    auto* output = result.data_ptr<int64_t>();
    const auto sign = vdupq_n_u16(0x8000);
    const auto magnitude = vdupq_n_u16(0x7fff);
    auto sortable = [&](uint16x8_t bits) {
        auto abs = vandq_u16(bits, magnitude);
        return vbslq_u16(vcgeq_u16(bits, sign), vsubq_u16(sign, abs), vaddq_u16(sign, abs));
    };
    for (int row = 0; row < rows; ++row, values += width) {
        auto maximum = vdupq_n_u16(0);
        auto largest_magnitude = maximum;
        for (int i = 0; i < width; i += 16) {
            const auto lo = vld1q_u16(values + i);
            const auto hi = vld1q_u16(values + i + 8);
            maximum = vmaxq_u16(maximum, vmaxq_u16(sortable(lo), sortable(hi)));
            largest_magnitude = vmaxq_u16(largest_magnitude,
                vmaxq_u16(vandq_u16(lo, magnitude), vandq_u16(hi, magnitude)));
        }
        TORCH_CHECK(vmaxvq_u16(largest_magnitude) < 0x7c00, "nonfinite Qwen4 logits");
        const auto target = vdupq_n_u16(vmaxvq_u16(maximum));
        for (int i = 0; i < width; i += 8) {
            uint16x8_t matches = vceqq_u16(target, sortable(vld1q_u16(values + i)));
            if (!vmaxvq_u16(matches)) continue;
            uint16_t lanes[8];
            vst1q_u16(lanes, matches);
            output[row] = i + (std::find_if(lanes, lanes + 8, [](uint16_t v) { return v != 0; }) - lanes);
            break;
        }
    }
    return result;
#else
    TORCH_CHECK(at::isfinite(logits).all().item<bool>(), "nonfinite Qwen4 logits");
    return logits.view({rows, width}).argmax(1);
#endif
}

bool compact_head_enabled() {
    constexpr bool enabled = true;
    return enabled;
}

// Rank-local projections are concatenated in [part, row, column] order.
// Visit candidates in vocabulary order to resolve cross-rank ties.
at::Tensor pick_compact(const at::Tensor& pairs, int rows, int columns, int tile_width = 16) {
    auto ids = at::empty({rows}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    const auto* candidates = reinterpret_cast<const uint16_t*>(pairs.data_ptr<c10::Half>());
    const auto rank_stride = pairs.numel() / tp;
    auto* selected = ids.data_ptr<int64_t>();
    std::vector<uint16_t> best(rows);
    std::fill_n(selected, rows, 0);
    size_t tiles_before = 0;
    for (int base = 0; base < columns; base += 32768) {
        const int shard = std::min(32768, columns - base) / tp;
        const int tiles = (shard + tile_width - 1) / tile_width;
        for (int rank = 0; rank < tp; ++rank) {
            const auto* input = candidates + rank * rank_stride + 2 * tiles_before;
            for (int row = 0; row < rows; ++row) {
                const auto* pair = input + 2 * row * tiles;
                int tile = 0;
#ifdef __aarch64__
                // Compare the sortable U16 scores, visiting equal maxima in
                // vocabulary order just as the scalar path does.
                for (; tile + 8 <= tiles; tile += 8, pair += 16) {
                    const auto scores = vld2q_u16(pair).val[0];
                    const auto maximum = vmaxvq_u16(scores);
                    if (maximum <= best[row]) continue;
                    int lane = 0;
                    while (pair[2 * lane] != maximum) ++lane;
                    best[row] = maximum;
                    selected[row] = base + rank * shard + tile_width * (tile + lane) + pair[2 * lane + 1];
                }
#endif
                for (; tile < tiles; ++tile, pair += 2) {
                    if (pair[0] > best[row]) {
                        best[row] = pair[0];
                        selected[row] = base + rank * shard + tile_width * tile + pair[1];
                    }
                }
            }
        }
        tiles_before += rows * tiles;
    }
    for (auto score : best) TORCH_CHECK(score != 0 && score != 65535, "invalid or nonfinite Qwen4 logits");
    return ids;
}

constexpr int target_layers = 40;
constexpr int attention_period = 4;

bool cpu_float(const at::Tensor& tensor) {
    return tensor.device().is_cpu() && tensor.scalar_type() == at::kFloat;
}

// SPM offsets are bytes; the tensor offsets passed here are FP16 elements.
uint64_t devaddr(const at::Tensor& tensor, int64_t element = 0) {
    const auto base = rhino_lkn::RpuGetDevAddr(tensor.data_ptr<c10::Half>());
    return base + element * sizeof(c10::Half);
}

void sync_host_dma(const at::Tensor& tensor) {
    rpu_ddr_flush_force_sized(tensor.data_ptr(), tensor.nbytes());
#ifdef __aarch64__
    __asm__ volatile("dsb sy" ::: "memory");
#endif
}

GraphSignature graph_key(int id, const char* name, std::initializer_list<int64_t> shape) {
    GraphSignature key;
    key.op_id = id;
    key.op_id_str = name;
    key.shapes = shape;
    return key;
}

struct Buffers {
    at::Tensor x, y, counts;
    // Storage-owning CPU views stay private and die before the DMA tensors.
    at::Tensor input_view, output_view;
    at::Tensor mask, index_keys;
    uint64_t mask_input = 0;
    int paged_bias_length = 0;
    std::array<uint64_t,2> kv_write{};
    uint64_t stream_input = 0, stream_output = 0;
    at::Tensor device_result;
    int compact_columns = 0, compact_tile = 16;
    std::unique_ptr<qwen4::HcMixFused> hc;

    void finish_stream(uint32_t streams) {
        const auto elements = y.numel();
        if (!stream_output) {
            rpu_launch_spm_copy_ddr_dma(streams, y, 0, elements);
            return;
        }
        rpu_launch_spm_copy_ddr_dma_mutable(streams, &stream_output, 0, elements);
    }
    StackReplay replay;
    uint64_t last_use = 0;
    std::array<uint64_t, 3> live{};
    std::array<std::array<uint64_t, 40>, 40> bindings{};

    // The private TP8 slots have no other CPU readers during publication.
    // Use the same FP16 conversion as the ARM vector path on contiguous rows.
    static bool pack_row(const at::Tensor& row, c10::Half* dst, int64_t n) {
#ifdef __aarch64__
        if (c10::InferenceMode::is_enabled() && cpu_float(row) && !row.is_neg() &&
            row.is_contiguous() && row.dim() == 2 && row.size(0) == 1 &&
            row.size(1) == n && n % 8 == 0) {
            const auto* src = row.data_ptr<float>();
            for (int64_t i = 0; i < n; i += 8) {
                const auto v = vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                                            vcvt_f16_f32(vld1q_f32(src + i + 4)));
                std::memcpy(dst + i, &v, sizeof(v));
            }
            return true;
        }
#endif
        return false;
    }

    static at::Tensor unpack_row(const at::Tensor& row) {
#ifdef __aarch64__
        const auto n = row.numel();
        if (c10::InferenceMode::is_enabled() && row.is_contiguous() && !row.is_neg() &&
            n % 8 == 0 && (n == 4 * hidden || n == 9 * hidden)) {
            auto out = at::empty(row.sizes(), row.options().dtype(at::kFloat));
            const auto* src = row.data_ptr<c10::Half>();
            auto* dst = out.data_ptr<float>();
            for (int64_t i = 0; i < n; i += 8) {
                float16x8_t v;
                std::memcpy(&v, src + i, sizeof(v));
                vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(v)));
                vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
            }
            return out;
        }
#endif
        return row.to(at::kFloat);
    }

    // Four HC streams start with the same embedding. Convert it once
    // in the private CPU view before publishing the whole DMA input.
    void publish_ple(const at::Tensor& embedding, const at::Tensor& lexical) {
        TORCH_CHECK(x.numel() == 5 * hidden && !counts.defined() && input_view.is_contiguous(),
                    "inconsistent Qwen4 lexical input slot");
        auto* data = input_view.data_ptr<c10::Half>();
        if (!pack_row(embedding, data, hidden))
            input_view.narrow(1, 0, hidden).copy_(embedding);
        if (!pack_row(lexical, data + 4 * hidden, hidden))
            input_view.narrow(1, 4 * hidden, hidden).copy_(lexical);
        for (int i = 1; i < 4; ++i)
            std::memcpy(data + i * hidden, data, hidden * sizeof(*data));
        sync_host_dma(x);
    }

    void publish(const at::Tensor& row, const int16_t* sizes = nullptr, bool expand = false) {
        TORCH_CHECK(x.size(1) == row.size(1) && counts.defined() == bool(sizes),
                    "inconsistent Qwen4 input slot");
        if (row.device().type() != c10::kPrivateUse1) {
            if (sizes || x.size(0) != 1 || !input_view.is_contiguous() ||
                !pack_row(row, input_view.data_ptr<c10::Half>(), x.size(1)))
                input_view.copy_(row);
            if (sizes) {
                const size_t bytes = counts.nbytes();
                std::memcpy(counts.data_ptr(), sizes, bytes);
                rpu_ddr_flush_force_sized(counts.data_ptr(), bytes);
            }
            sync_host_dma(x);
            return;
        }
        TORCH_CHECK(row.device() == x.device() && row.scalar_type() == at::kHalf &&
                    row.sizes() == x.sizes() && row.is_contiguous() &&
                    !row.storage_offset() && !sizes, "invalid Qwen4 device-resident stream");
        stream_input = devaddr(row);
        if (!expand && y.numel() != x.numel()) return;
        device_result = expand ? at::empty({x.size(0), hidden * 4}, x.options()) : at::empty_like(x);
        rpu_ddr_flush(device_result.data_ptr());
        stream_output = devaddr(device_result);
    }

    at::Tensor read(int top_rows = 0) const {
        if (stream_output != 0) return device_result;
        sync_host_dma(y);
        if (!top_rows) return unpack_row(output_view);
        return compact_columns ? pick_compact(output_view, top_rows, compact_columns, compact_tile)
                               : pick_rows(output_view, top_rows);
    }
};

class Qwen4Decode : public torch::CustomClassHolder {
    // Destruction order matters: release graphs before their DMA owners.
    // Weights are bound once per owner. Stable arrays in each slot carry
    // the changing state addresses across replays.
    struct StackLayer {
        std::vector<at::Tensor> mixer, before, after, experts_w;
        at::Tensor router, gu, down, gate;
        std::vector<at::Tensor> shared;
    };

    at::Tensor boundary_rows_;
    int boundary_offset_ = 0, boundary_begin_ = 0, boundary_end_ = 0;
    bool boundaries_enabled_ = false;
    void key_boundaries(GraphSignature& sig, int layer) const {
        if (boundaries_enabled_) {
            for (int v : {1000,layer,boundary_offset_,boundary_begin_,boundary_end_}) sig.shapes.push_back(v);
        }
    }
    void record_boundary(int layer, uint32_t u, int rows, int local_offset = 0) {
        if (!boundaries_enabled_ || layer < 20 || layer > 36 || layer % 4) return;
        const int start = local_offset + boundary_offset_;
        const int lo = std::max(start, boundary_begin_), hi = std::min(start+rows,boundary_end_);
        if (lo >= hi) return;
        const int output = ((layer-20)/4*2048 + lo-boundary_begin_) * 2048;
        rpu_launch_spm_copy_ddr_dma(u+(lo-start)*2048*sizeof(c10::Half),boundary_rows_,output,(hi-lo)*2048);
    }
public:
    void boundary_offset(int64_t offset) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(offset >= 0 && offset < 4096, "invalid block offset");
        boundary_offset_ = offset;
    }
    void arm_boundaries(int64_t rows, int64_t skip) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(rows >= 0 && rows <= 4096 && skip >= 0 && skip <= rows && rows-skip <= 2048,
                    "invalid folded feature window");
        boundary_begin_ = skip; boundary_end_ = rows; boundary_offset_ = 0;
        boundaries_enabled_ = rows != skip;
        if (!boundaries_enabled_) return;
        if (!boundary_rows_.defined()) boundary_rows_ = at::empty({5,2048,2048},expert_ids_.options());
    }
private:
    std::vector<StackLayer> stack_;
    at::Tensor draft_embedding_, draft_hidden_;
    at::Tensor expert_ids_;
    bool identity_expert_ids_ = false;
    std::vector<at::Tensor> chunk_weights_;
    at::Tensor chunk_ids_, token_ids_, lower_, strict_lower_;
    std::vector<at::Tensor> indexed_qkv_, index_weights_, index_history_;
    at::Tensor cosine_, sine_, block_ids_, m1_block_ids_;
    std::vector<at::Tensor> index_norms_;
    std::array<at::Tensor, 16> aligned_masks_;
    using Projections = std::vector<at::Tensor>;
    std::vector<Projections> stack_w8_;

    static void decode_projection(uint32_t in, const at::Tensor& base, uint32_t out, int64_t rows,
                                  int n, int k, const Projections* quant, int offset) {
        if (quant == nullptr) {
            rpu_launch_linear_spm_to_spm_kernel(in, base, out, rows, n, k, 1, tp);
            return;
        }
        const auto& packed = quant->at(offset);
        const auto& scale = quant->at(offset + 1);
        rpu_launch_linear_spm_to_spm_acc16_kernel(in, packed, out, rows, n, k, 1, tp, 0, scale, 0, 0, true);
    }
    std::mutex mu_;
    std::unordered_map<GraphSignature, Buffers, GraphSignatureHash> slots_;
    // Allow the expert variants and the optional QSA indexer. Leave
    // space for the eager prefill queue and other transient SDK submissions.
    static size_t graph_slots(bool wide_fast, bool mtp) {
        const size_t target = wide_fast ? 20 : 13;
        const size_t draft_extra = mtp ? (wide_fast ? 14 : 9) : 0;
        return target + draft_extra + static_cast<size_t>(compact_head_enabled());
    }
    static GraphRuntimePolicy policy(size_t slots) {
        GraphRuntimePolicy runtime;
        const auto batch = rpu_lkn_batch_config_at_load();
        runtime.graph_arena_count = slots + tp;
        runtime.lkn_instr_buf_mb = batch.instr_buf_mb;
        runtime.lkn_kd_buf_mb = batch.kd_buf_mb;
        runtime.lkn_max_batch_entries = batch.max_entries;
        TORCH_CHECK(prepare_graph_runtime_arenas(runtime), "Qwen4 requires an accessible RPU");
        return runtime;
    }
    RpuGraphCache cache_;
    bool fused_hc_ = false;
    bool indexed_m1_ = false;
    bool reduce_vocab_m1_ = false;
    bool hc_gate4_m1_ = false;
    bool verify_k256_ = false;
    struct {
        bool enabled = false;
        int64_t hits = 0;
    } fast_replay_;
    uint64_t clock_ = 0;
    int64_t retired_replays_ = 0, retired_recaptures_ = 0;
    // Count a fresh BUILD even when an earlier copy of its signature was evicted.
    int64_t builds_ = 0, evictions_ = 0;
    size_t native_spm_peak_ = 0, stack_spm_peak_ = 0;

    static void check_input(const at::Tensor& x) {
        TORCH_CHECK(!RpuKernelGraph::has_active(), "Qwen4 decode cannot nest graph captures");
        TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && cpu_float(x), "expected one CPU FP32 input row");
    }

    static void check_weight(const at::Tensor& t, c10::Device device, at::ScalarType dtype) {
        const bool on_rank_device = device.type() == c10::kPrivateUse1 && t.device() == device;
        TORCH_CHECK(on_rank_device && t.is_contiguous() && t.scalar_type() == dtype,
                    "expected a contiguous TP8 device weight");
    }

    template<class... Detail>
    static void check_layout(const at::Tensor& value, c10::Device device, at::ScalarType type,
                             at::IntArrayRef shape, const char* message, const Detail&... detail) {
        check_weight(value, device, type);
        TORCH_CHECK(!value.storage_offset() && value.sizes() == shape,
                    message, detail...);
    }

    static int64_t matrix_rows(const at::Tensor& x) {
        return x.dim() == 2 ? x.size(0) : 0;
    }

    Buffers& buffers(const GraphSignature& sig, const at::Tensor& w, int64_t rows,
                     int64_t k, int64_t width, bool routed, bool reduce = false) {
        auto it = slots_.find(sig);
        if (it != slots_.end()) {
            TORCH_CHECK(it->second.x.device() == w.device(), "Qwen4 graph device changed");
            it->second.last_use = ++clock_;
            return it->second;
        }
        // Transitions between 64-row prefill, tails and decode can exceed
        // the SDK arena budget. Retire an idle graph before its DMA owners.
        if (slots_.size() >= cache_.max_entries()) {
            auto old = std::min_element(slots_.begin(), slots_.end(), [](const auto& a, const auto& b) {
                return a.second.last_use < b.second.last_use;
            });
            for (const auto& entry : cache_.snapshot()) {
                if (entry.signature == old->first) {
                    retired_replays_ += entry.replay_count;
                    retired_recaptures_ += entry.recapture_count;
                }
            }
            cache_.evict(old->first);
            slots_.erase(old);
            ++evictions_;
        }
        const auto options = w.options().dtype(at::kHalf);
        Buffers b;
        b.x = at::empty({rows, k}, options);
        b.last_use = ++clock_;
        b.input_view = rpu_to_cpu_zerocopy(b.x, false);
        if (width) {  // FMB supplies its own shape-stable output after the first capture.
            b.y = at::empty({1, width}, options);
            b.output_view = rpu_to_cpu_zerocopy(b.y, false);
        }
        if (routed) b.counts = at::empty({experts + (reduce ? 128 : 0)}, options);
        return slots_.emplace(sig, std::move(b)).first->second;
    }

    template<class Alloc>
    static uint32_t stage_input(Buffers& slots, Alloc allocate, bool expand) {
        const auto count = slots.x.numel();
        const auto output = allocate(count * (expand ? 4 : 1));
        if (expand) {
            SpmAllocator::ScopedTemporary staging;
            const auto compact = allocate(count);
            rpu_launch_ddr_broadcast_spm_dma_mutable(&slots.stream_input, 0, count, compact, tp);
            rpu_launch_tile_spm_kernel(compact, output, slots.x.size(0), 1, hidden, 1, 4, 1, tp);
        } else if (slots.stream_input == 0) {
            rpu_launch_ddr_broadcast_spm_dma(slots.x, 0, count, output, tp);
        } else {
            rpu_launch_ddr_broadcast_spm_dma_mutable(&slots.stream_input, 0, count, output, tp);
        }
        return output;
    }

    template<class Emit>
    at::Tensor execute(const GraphSignature& sig, Buffers& b, Emit emit,
                       const StackReplay::Request* request = nullptr, int top_rows = 0,
                       bool cache_only = false, bool expand = false, bool stage = true) {
        auto& g = cache_.get_or_create(sig);
        g.begin(sig);
        const bool replay = g.state() == RpuKernelGraph::State::REPLAYING;
        try {
            if (request && replay && fast_replay_.enabled && b.replay.replay(g, *request)) {
                g.end();
                ++fast_replay_.hits;
                cache_.touch_entry(sig, true);
                return cache_only ? at::Tensor() : b.read(top_rows);
            }
            if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
            SpmAllocator::ScopedTemporary scope;
            auto alloc = [&](int64_t elements) {
                constexpr auto budget = SpmAllocator::SPM_PLANNING_BUDGET;
                TORCH_CHECK(elements >= 0 && static_cast<uint64_t>(elements) <= budget / sizeof(c10::Half),
                            sig.op_id_str, ": invalid native SPM extent ", elements);
                const auto offset = SPM_ALLOC.alloc_temporary(elements * sizeof(c10::Half));
                // The allocator's physical limit exceeds the shared planning
                // ceiling. Check aligned usage including the outer live scope.
                const auto used = SPM_ALLOC.total_used();
                TORCH_CHECK(used <= budget, sig.op_id_str, ": native SPM usage ", used,
                            " B/core exceeds planning budget ", budget);
                native_spm_peak_ = std::max(native_spm_peak_, used);
                if (sig.op_id == 15) stack_spm_peak_ = std::max(stack_spm_peak_, used);
                return SPM_ALLOC.addr(0, offset);
            };
            const auto in = stage ? stage_input(b, alloc, expand) : 0u;
            emit(in, alloc);
            g.end();
        } catch (...) {
            g.abort();
            throw;
        }
        TORCH_CHECK(g.state() == RpuKernelGraph::State::BUILT && g.replayable(),
                    "Qwen4 decode graph was not retained");
        if (!replay) ++builds_;
        if (request) b.replay.bind(g, *request);
        cache_.touch_entry(sig, replay);
        return cache_only ? at::Tensor() : b.read(top_rows);
    }

    enum class Projection { Linear, Quantized, TargetHead, DraftHead };

    static RpuGraphCache make_cache(bool wide_fast, bool mtp) {
        const auto slots = graph_slots(wide_fast, mtp);
        return RpuGraphCache(slots, policy(slots));
    }

public:
    explicit Qwen4Decode(bool wide_fast, bool mtp)
        : cache_(make_cache(wide_fast, mtp)) {
        slots_.reserve(cache_.max_entries());
    }

    at::Tensor linear(const at::Tensor& x, const std::vector<at::Tensor>& weights) {
        return project(x, weights, {}, Projection::Linear);
    }

    at::Tensor quantized(const at::Tensor& x, const std::vector<at::Tensor>& weights,
                         const std::vector<at::Tensor>& scales) {
        return project(x, weights, scales, Projection::Quantized);
    }

    at::Tensor choose(const at::Tensor& x, const std::vector<at::Tensor>& weights,
                      const std::vector<at::Tensor>& scales) {
        return project(x, weights, scales, Projection::TargetHead);
    }

    at::Tensor choose_draft(const at::Tensor& x, const std::vector<at::Tensor>& weights,
                            const std::vector<at::Tensor>& scales) {
        return project(x, weights, scales, Projection::DraftHead);
    }

private:
    at::Tensor project(const at::Tensor& x, const std::vector<at::Tensor>& weights,
                       const std::vector<at::Tensor>& scales, Projection purpose) {
        const bool draft = purpose == Projection::DraftHead;
        const bool choose_only = draft || purpose == Projection::TargetHead;
        if (purpose == Projection::Quantized)
            TORCH_CHECK(!scales.empty(), "missing Qwen4 projection scales");
        if (purpose == Projection::TargetHead)
            TORCH_CHECK(weights.size() == 8 || weights.size() == 16, "Qwen4 selection requires the complete head");
        if (draft)
            TORCH_CHECK(!weights.empty() && weights.size() <= 7 && matrix_rows(x) == 1,
                        "expected a single-row Qwen4 draft head");
        std::lock_guard<std::mutex> guard(mu_);
        const bool head = draft || weights.size() == 16 || weights.size() == 8;
        const bool block = x.dim() == 2 && (x.size(0) == 2 || x.size(0) == 4);
        if (block) {
            TORCH_CHECK(!RpuKernelGraph::has_active() && x.device().is_cpu() &&
                        x.scalar_type() == at::kFloat, "expected CPU FP32 rows for verification");
        } else {
            check_input(x);
        }
        const int rows = block ? x.size(0) : 1;
        TORCH_CHECK(weights.size() == 1 || head,
                    "expected one projection or the complete split output head");
        const auto k = x.size(1);
        TORCH_CHECK(k == 256 || k == 512 || k == hidden || k == 4096 || k == 8192,
                    "unsupported Qwen4 projection input width");
        const bool quant = !scales.empty();
        const bool fixed = head || (fast_replay_.enabled && quant && weights.size() == 1);
        const bool w4 = quant && weights.front().scalar_type() == at::kByte;
        const auto dtype = quant ? (w4 ? at::kByte : at::kChar) : at::kHalf;
        TORCH_CHECK(weights.size() != 8 || w4, "wide Qwen4 head requires W4A16");
        TORCH_CHECK(!draft || (w4 && k == hidden), "draft shortlist requires W4A16");
        const int tile = (draft || weights.size() == 8) ? 32768 : 16384;
        TORCH_CHECK(!quant || (scales.size() == weights.size() &&
                    (k == hidden || k == 4096)), "invalid Qwen4 quantized projections");
        GraphSignature sig;
        sig.op_id = quant ? (w4 ? 5 : 4) : 1;
        sig.op_id_str = quant ? (w4 ? "qwen4.decode.w4" : "qwen4.decode.w8")
                              : "qwen4.decode.linear";
        sig.shapes = {rows, k};
        if (draft) sig.shapes.push_back(-32);
        int64_t width = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& w = weights[i];
            check_weight(w, weights.front().device(), dtype);
            TORCH_CHECK(w.dim() == 2 && w.size(1) == (w4 ? k / 2 : k) && w.size(0) > 0 &&
                        w.size(0) <= tile && w.size(0) % 128 == 0,
                        "invalid packed Qwen4 projection");
            if (quant) {
                const auto& s = scales[i];
                check_weight(s, w.device(), at::kHalf);
                const auto n = w.size(0);
                const auto padded = ((n + 511) / 512) * 512;
                TORCH_CHECK(w4 ? (devaddr(s) % (tp * 512) == 0 && s.dim() == 2 && s.size(0) == 32 &&
                                  s.numel() == padded * (k / 32))
                               : (s.dim() == 1 && s.numel() == n),
                            "invalid Qwen4 projection scales");
            }
            sig.shapes.push_back(w.size(0));
            // Fixed projections can replay only with the same weight and scale addresses.
            if (fixed) {
                sig.shapes.push_back(rhino_lkn::RpuGetDevAddr(w.data_ptr()));
                if (quant) sig.shapes.push_back(rhino_lkn::RpuGetDevAddr(scales[i].data_ptr()));
            }
            width += w.size(0);
        }
        TORCH_CHECK(draft || weights.size() == 1 || (k == hidden && width == 248320),
                    "invalid Qwen4 output head");
        const StackReplay::Request request{0, 0, {}, false};
        const bool compact = choose_only && (draft || weights.size() == 8) && compact_head_enabled() &&
                             std::all_of(weights.begin(), weights.end()-1, [](const auto& w) {
                                 return w.size(0) == 32768;
                             });
        const int groups = width * rows / (16 * tp);
        // One 16-lane group writes two u16 fields per lane.
        const int pair_stride = ((groups + 15) / 16) * 32;
        // The seven full 4096-element shards align to group boundaries.
        // Only the final 2368-element shard needs right padding.
        const bool reduce = compact && reduce_vocab_m1_ && !draft && rows == 1 && width == 248320;
        const int stride = reduce ? ((groups + 255) / 256) * 32 : pair_stride;
        if (compact) sig.shapes.push_back(reduce ? -256 : -16);
        auto& b = buffers(sig, weights.front(), rows, k, compact ? tp * stride : width * rows, false);
        b.compact_columns = compact ? width : 0;
        b.compact_tile = reduce ? 256 : 16;
        b.publish(x);
        return execute(sig, b, [&](uint32_t in, auto alloc) {
            const auto logits = alloc(rows * (compact ? width : tile) / tp);
            int64_t offset = 0;
            for (size_t i = 0; i < weights.size(); ++i) {
                const auto out = compact ? logits + 2 * rows * offset / tp : logits;
                const auto& w = weights[i];
                const auto n = w.size(0);
                if (quant) {
                    // All projections split N, so local K equals global K.
                    rpu_launch_linear_spm_to_spm_acc16_kernel(
                        in, w, out, rows, n, k, 1, tp, 0, scales[i], 0, 0, true);
                } else {
                    rpu_launch_linear_spm_to_spm_kernel(in, w, out, rows, n, k, 1, tp);
                }
                if (!compact) {
                    for (int r = 0; r < rows; ++r)
                        rpu_launch_spm_scatter_ddr_dma(out + 2 * r * (n / tp), b.y,
                                                       r * width + offset, n / tp, n / tp * 2, tp);
                }
                offset += n;
            }
            if (compact) {
                const auto pairs = alloc(pair_stride);
                auto* kernel = RpuKernelGraph::active().get_kernel_reset("qwen4_vocab_argmax16");
                TORCH_CHECK(kernel, "requested qwen4_vocab_argmax16 missing from the unified RPU operator library");
                const auto base = SPM_ALLOC.addr(0, 0);
                kernel->set_regs(0, logits - base);
                kernel->set_regs(2, pairs - base);
                kernel->set_regs(4, groups);
                auto* queue = GET_QUEUE(tp);
                queue->set_broadcast_mode(true);
                static const std::vector<uint8_t> cores{0,1,2,3,4,5,6,7};
                queue->enqueu_kernel(*kernel, {static_cast<uint16_t>((groups+15)/16),1,1}, cores);
                auto output = pairs;
                if (reduce) {
                    output = alloc(stride);
                    auto* second = RpuKernelGraph::active().get_kernel_reset("qwen4_vocab_reduce16_m1");
                    TORCH_CHECK(second, "Qwen4 vocabulary candidate reducer missing from its audited REF");
                    second->set_regs(0, pairs - base);
                    second->set_regs(2, output - base);
                    second->set_regs(4, groups);
                    auto* next_queue = GET_QUEUE(tp);
                    next_queue->set_broadcast_mode(true);
                    next_queue->enqueu_kernel(*second, {static_cast<uint16_t>((groups+255)/256),1,1}, cores);
                }
                rpu_launch_spm_scatter_ddr_dma(output, b.y, 0, stride, stride * 2, tp);
            }
        }, fixed ? &request : nullptr, choose_only ? rows : 0).view(choose_only ? at::IntArrayRef({rows})
                                                          : at::IntArrayRef({rows, width}));
    }

    enum class MixPath { Host, Scratchpad };
    enum class ExpertPath { Host, Device, Reduce };
    struct MixerPages {
        at::Tensor keys, values;
        int64_t position = 0;
    };

    static void scatter_projection(uint32_t part, at::Tensor& output, int offset, int shard) {
        rpu_launch_spm_scatter_ddr_dma(part, output, offset, shard, shard * sizeof(c10::Half), tp);
    }

    static at::Tensor normalize_host_streams(const at::Tensor& x, const at::Tensor& scale) {
        auto inv = x.square().mean(-1, true).add_(1e-6).rsqrt_();
        return x.mul(inv).mul_(scale).view({x.size(0), 4 * hidden});
    }

    static at::Tensor host_injection(const at::Tensor& row, const at::Tensor& weights) {
        return qwen4_gate_cpu(row, weights).mul_(0.25).sigmoid_().mul_(2).unsqueeze(-1);
    }

    template<class Alloc>
    static uint32_t emit_mix(uint32_t in, const at::Tensor& down, const at::Tensor& up, Alloc alloc, int rows = 1) {
        constexpr int bottleneck = 256, streams = 4 * hidden, shard = bottleneck / tp;
        const int elements = rows * bottleneck;
        const auto local = alloc(elements), joined = alloc(elements);
        const auto scaled = alloc(elements), activated = alloc(elements);
        const auto output = alloc(rows * streams / tp);
        decode_projection(in, down, local, rows, bottleneck, streams, nullptr, 0);
        rpu_launch_all_gather_spm_kernel(local, joined, rows, shard, 2, tp, rpu_resolve_all_gather_schedule(shard, 2));
        rpu_launch_eltwise_binary_scalar_spm_kernel(joined, c10::Half(0.25f), scaled, elements, ValuOpType::MUL, tp);
        rpu_launch_eltwise_unary_spm_kernel(scaled, activated, elements, ValuOpType::SILU,
                                           GeluMode::NONE, tp, RpuUnaryPrecision::HIGH);
        decode_projection(activated, up, output, rows, streams, bottleneck, nullptr, 0);
        return output;
    }

    // Indexed by physical rows. Plans outlive every replay for this owner.
    std::array<std::optional<qwen4::HcMixPlan>, 5> hc_plans_;

public:
    std::vector<int64_t> hc_physical_plan(int64_t rows) const {
        return qwen4::HcMixPlan::physical_plan(rows);
    }

    void install_hc_plan(int64_t rows, std::vector<int64_t> descriptor, std::vector<int64_t> words) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(slots_.empty() && !fused_hc_, "install Qwen4 HC plans before enabling the mixer");
        qwen4::HcMixPlan plan(rows, std::move(descriptor), std::move(words));
        auto& current = hc_plans_.at(rows);
        TORCH_CHECK(!current, "Qwen4 HC plan already installed for ", rows, " rows");
        current = std::move(plan);
    }

private:
    at::Tensor mix_fused(const at::Tensor& z, const at::Tensor& down, const at::Tensor& up) {
        const int rows = z.size(0), width = 4 * hidden;
        const auto& plan = hc_plans_.at(rows);
        TORCH_CHECK(plan, "missing fixed Qwen4 HC execution plan for ", rows, " rows");
        auto key = graph_key(25, "qwen4.decode.hc_fused", {rows, width, 256, width});
        key.dyn_dims = plan->graph_key_words();
        // Target and draft can share geometry, never weights or replay state.
        key.shapes.push_back(devaddr(down));
        key.shapes.push_back(devaddr(up));
        auto& slot = buffers(key, down, rows, width, 0, false);
        if (!slot.hc) {
            auto owner = std::make_unique<qwen4::HcMixFused>();
            owner->set_weights(down, up);
            slot.hc = std::move(owner);
        }
        slot.publish(z);
        auto input = slot.x.view({1, rows, width});
        at::Tensor output;
        // FMB manages all SPM and both DMA endpoints. Keep this slot under
        // the same LRU, graph capture and abort policy as the layer stack.
        execute(key, slot, [&](uint32_t, auto) {
            output = slot.hc->forward(input, *plan);
        }, nullptr, 0, /*cache_only=*/true, /*expand=*/false, /*stage=*/false);
        if (!slot.y.defined()) {
            slot.y = output;
            slot.output_view = rpu_to_cpu_zerocopy(slot.y, false);
        }
        TORCH_CHECK(slot.y.data_ptr() == output.data_ptr(), "Qwen4 HC output owner changed");
        return slot.read().view({rows, width});
    }

    // The only inter-core exchange is the 256-element bottleneck. Move
    // scale, activation, gather and the second projection inside one graph.
    at::Tensor mix_spm(const at::Tensor& z, const at::Tensor& down, const at::Tensor& up) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(!RpuKernelGraph::has_active(), "cannot nest Qwen4 mixer captures");
        if (fused_hc_) return mix_fused(z, down, up);
        const int rows = z.size(0), width = 4 * hidden;
        auto key = graph_key(6, "qwen4.decode.hc_spm", {rows, width, 256, width});
        const StackReplay::Request replay{0, 0, {}, false};
        if (fast_replay_.enabled) {
            for (const auto& weight : {down, up})
                key.shapes.push_back(rhino_lkn::RpuGetDevAddr(weight.data_ptr()));
        }
        auto& slot = buffers(key, down, rows, width, rows * width, false);
        slot.publish(z);
        auto output = execute(key, slot, [&](uint32_t input, auto allocate) {
            auto part = emit_mix(input, down, up, allocate, rows);
            for (int row = 0; row < rows; ++row) {
                scatter_projection(part, slot.y, row * width, width / tp);
                part += width / tp * sizeof(c10::Half);
            }
        }, fast_replay_.enabled ? &replay : nullptr);
        return output.view({rows, width});
    }

public:
    // Preserve the original FP32 host nonlinearity unless SPM is requested.
    std::vector<at::Tensor> hc(const at::Tensor& x, const at::Tensor& scale,
                               const at::Tensor& down, const at::Tensor& up,
                               const std::optional<at::Tensor>& injection) {
        return hc_impl(x, scale, down, up, injection, MixPath::Host);
    }

    std::vector<at::Tensor> hc_spm(const at::Tensor& x, const at::Tensor& scale,
                                   const at::Tensor& down, const at::Tensor& up,
                                   const std::optional<at::Tensor>& injection) {
        return hc_impl(x, scale, down, up, injection, MixPath::Scratchpad);
    }

private:
    std::vector<at::Tensor> hc_impl(const at::Tensor& x, const at::Tensor& scale,
                                    const at::Tensor& down, const at::Tensor& up,
                                    const std::optional<at::Tensor>& injection, MixPath path) {
        const bool device_mix = path == MixPath::Scratchpad;
        const auto rows = x.dim() == 3 ? x.size(0) : 0;
        const bool verification = device_mix && !injection && (rows == 2 || rows == 4);
        TORCH_CHECK((rows == 1 || verification) && cpu_float(x) && x.size(1) == 4 && x.size(2) == hidden &&
                    cpu_float(scale) && scale.sizes() == at::IntArrayRef({4, hidden}), "invalid Qwen4 hyper-connection input");
        TORCH_CHECK(down.sizes() == at::IntArrayRef({256, 4 * hidden}) && up.sizes() == at::IntArrayRef({4 * hidden, 256}),
                    "invalid Qwen4 hyper-connection projection");
        for (const auto* weight : {&down, &up}) check_weight(*weight, down.device(), at::kHalf);
        const bool native = device_mix && !injection && rows == 1 && c10::InferenceMode::is_enabled() &&
                            x.is_contiguous() && scale.is_contiguous() && !x.is_neg() && !scale.is_neg();
        auto normalized = native ? qwen4_hc_norm_m1_cpu(x, scale) : normalize_host_streams(x, scale);
        auto gain = injection ? host_injection(normalized, *injection) : at::Tensor{};
        auto blend = device_mix ? mix_spm(normalized, down, up)
                                : linear(at::silu(linear(normalized, {down}).mul_(0.25)), {up});
        auto folded = normalized.mul_(blend.sigmoid_()).view_as(x).mean(1);
        std::vector<at::Tensor> result{folded};
        if (injection) result.push_back(gain);
        return result;
    }

    // Fixed SPM steps for reductions of 4 HC streams or 8 routed rows.
    template<class Alloc>
    static uint32_t reduce_rows(uint32_t src, int rows, Alloc alloc, int width = hidden) {
        while (rows > 1) {
            rows /= 2;
            const int pairs = rows * width;
            const auto sum = alloc(pairs);
            rpu_launch_eltwise_binary_spm_kernel(src, src + pairs * sizeof(c10::Half), sum,
                                                 pairs, ValuOpType::ADD, c10::Half(1.f), tp);
            src = sum;
        }
        return src;
    }

    // The first barrier publishes each producer's shard. The second allows
    // its scratch slot to be reused after all peer reads complete.
    static void peer_read(const char* name, int blocks, std::initializer_list<uint32_t> addresses,
                          std::optional<uint32_t> parameter = std::nullopt) {
        graph_dma::emit_barrier(0, 0);
        qwen4::launch_local(name, blocks, addresses, parameter);
        graph_dma::emit_barrier(0, 0);
    }

    // Static projection helpers share this policy only during one graph emission.
    inline static thread_local bool gather_m1_ = false;

    static void gather(uint32_t src, uint32_t dst, int shard, int rows = 1) {
        constexpr bool fast_pull = true;
        const bool short_tile = rows <= 2 && (shard == 32 || shard == 128 || shard == 256 || shard == 512);
        if (short_tile && fast_pull) {
            const unsigned column_bits = __builtin_ctz(static_cast<unsigned>(shard));
            const bool small = gather_m1_ && rows == 1 && ((src | dst) & 31u) == 0;
            peer_read(small ? "qwen4_gather_tp8_m1" : "qwen4_gather_tp_shards",
                      rows * shard * tp / 256, {src, dst}, column_bits);
            return;
        }
        rpu_launch_all_gather_spm_kernel(
            src, dst, rows, shard, 2, tp, rpu_resolve_all_gather_schedule(shard, 2));
    }

    template<class Alloc>
    static uint32_t fold_streams(uint32_t z, const std::vector<at::Tensor>& hc, Alloc alloc,
                                 uint32_t projected = 0) {
        const auto piece = projected ? projected : emit_mix(z, hc[1], hc[2], alloc);
        if (hc.size() == 6 && qwen4::vector_enabled()) {
            const auto folded = alloc(hidden / tp), out = alloc(hidden);
            qwen4::launch_local("qwen4_hc_blend_streams", 1, {z, piece, folded});
            gather(folded, out, hidden / tp);
            return out;
        }
        const auto all = alloc(8192);
        const auto product = alloc(8192);
        const auto mixed = alloc(hidden);
        // At one token, a four-row gather restores stream-major order
        // without loading an index table or submitting a local permutation.
        rpu_launch_eltwise_unary_spm_kernel(piece, piece, 1024, ValuOpType::SIGMOID, false, tp);
        if (hc.size() == 6) gather(piece, all, hidden / tp, 4);
        else gather(piece, all, 1024);
        rpu_launch_eltwise_binary_spm_kernel(z, all, product, 8192, ValuOpType::MUL);
        rpu_launch_eltwise_binary_scalar_spm_kernel(
            reduce_rows(product, 4, alloc), c10::Half(0.25f), mixed, hidden, ValuOpType::MUL, tp);
        return mixed;
    }

    // Per-core state is [four rows of QKV history | four 128x128 delta states].
    // Only the first three history rows are needed by the next convolution.
    static constexpr int history_size = 4 * 1024;
    static constexpr int state_size = 4 * 128 * 128;
    static constexpr int bank_size = history_size + state_size;

    // Four 128-wide heads per rank. A, B and dt occupy separate padded
    // vectors. Keep their layout and the optional programs local to Qwen4.
    template<class Alloc>
    static void vector_step(uint32_t act, uint32_t q, uint32_t k, uint32_t v, uint32_t state,
                            uint32_t aux, uint32_t a, uint32_t b, uint32_t out, Alloc alloc, bool m1, bool normalized) {
        constexpr int splat_size = 4 * 128 * 16;
        const auto decay = alloc(16), beta = alloc(16);
        constexpr bool recurrent = true;
        const bool fused = recurrent && qwen4::fused_gdn();
        // The M1 prepare program consumes normalized Q/K and updates only the four live A lanes.
        const bool prepare = m1 && fused && ((act | aux | a | b | decay | beta) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_prepare_m1");
        if (!prepare) {
            rpu_launch_eltwise_binary_spm_kernel(a, aux + 256, a, 4, ValuOpType::ADD);
            rpu_launch_eltwise_unary_spm_kernel(a, a, 4, ValuOpType::SOFTPLUS, false, tp);
        }
        if (fused) {
            const auto key_columns = alloc(splat_size), query_columns = alloc(splat_size);
            if (!normalized) rpu_launch_l2norm_spm_kernel(act, act, 4, 128, 1e-6, tp);
            qwen4::launch_local(prepare ? "qwen4_gdn_prepare_m1" : "qwen4_gdn_prepare_decode", 17,
                                {act, key_columns, query_columns, aux, a, b, decay, beta});
            qwen4::launch_local("qwen4_gdn_recurrent_step", 2,
                                {state, key_columns, query_columns, v, decay, beta, out});
            return;
        }
        const auto zero = alloc(splat_size), splat = alloc(splat_size);
        const auto delta = alloc(512), scratch = alloc(state_size);
        qwen4::launch_local("qwen4_gdn_decay_beta", 1, {aux, a, b, decay, beta});
        if (qwen4::fused_gdn()) {
            // Q and K are adjacent. Normalize each unique head once before replication.
            rpu_launch_l2norm_spm_kernel(act, act, 4, 128, 1e-6, tp);
            qwen4::launch_local("qwen4_gdn_broadcast_qk", 1, {act, q, k});
        } else {
            rpu_launch_l2norm_spm_kernel(k, k, 4, 128, 1e-6, tp);
            rpu_launch_l2norm_spm_kernel(q, q, 4, 128, 1e-6, tp);
            rpu_launch_eltwise_binary_scalar_spm_kernel(
                q, c10::Half(1.f / std::sqrt(128.f)), q, 512, ValuOpType::MUL, tp);
        }
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
            decay, state, state, 4, 128 * 128, c10::Half(1.f), ValuOpType::MUL, false, tp);
        rpu_launch_fill_spm_kernel(zero, splat_size, c10::Half(0.f), tp);
        auto read = [&](uint32_t x) {
            rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
                x, zero, splat, 512, 16, c10::Half(1.f), ValuOpType::ADD, false, tp);
            rpu_launch_qwen3_5_mul_reduce_rows(state, out, splat, scratch, 4, 128, 128, tp);
        };
        read(k);
        rpu_launch_eltwise_binary_spm_kernel(v, out, delta, 512, ValuOpType::SUB);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
            beta, delta, delta, 4, 128, c10::Half(1.f), ValuOpType::MUL, false, tp);
        // Reuse the key readout's 16-column tile across all eight stripes.
        qwen4::launch_local("qwen4_gdn_rank_one_update", 8, {state, splat, delta});
        read(q);
    }

    template<class Alloc>
    static void emit_gdn(Buffers& b, uint32_t x, const std::vector<at::Tensor>& w, Alloc alloc,
                         uint32_t dst = 0, uint64_t* live = nullptr,
                         const Projections* quant = nullptr, int rows = 1, bool fixed_weights = false,
                         uint32_t staged_bank = 0, bool shard_only = false) {
        if (!live) live = b.live.data();
        const auto bank = staged_bank ? staged_bank : alloc(bank_size);
        const auto carry = bank + history_size * 2;
        const auto aux = alloc(384);
        if (!staged_bank)
            rpu_launch_ddr_scatter_spm_dma_mutable(&live[0], 0, bank_size, bank_size * 2, bank, tp);
        if (fixed_weights)
            rpu_launch_ddr_scatter_spm_dma(w[3], 0, 384, 768, aux, tp);
        else
            rpu_launch_ddr_scatter_spm_dma_mutable(&live[1], 0, 384, 768, aux, tp);

        // The optional projection lays out local Q,K,V,Z,A,B together. A
        // and B occupy separate 16-lane vectors in the final 64 channels.
        const bool direct = quant && (*quant)[0].size(0) == 12800;
        const int width = direct ? 1600 : 1536;
        const auto projected = alloc(rows * width);
        const auto joined = alloc(rows * 512);
        if (direct && fixed_weights && rows == 1 && (*quant)[0].scalar_type() == at::kByte &&
            !RpuKernelGraph::active().kernel_register_census_active() &&
            ((x | projected) & 31u) == 0 &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_in_m1"))
            launch_k2048(x, *quant, projected, 12800);
        else
            decode_projection(x, w[0], projected, rows, tp * width, hidden, quant, 0);
        // The convolution and delta state progress in strict token order.
        // Each snapshot is independently owned for O(1) prefix selection.
        for (int r = 0; r < rows; ++r) {
            SpmAllocator::ScopedTemporary step;
            const auto local = projected + 2 * r * width;
            const auto raw = direct ? local : alloc(1024);
            const auto z = direct ? local + 2 * 1024 : alloc(512);
            const auto ab = direct ? local + 2 * 1536 : alloc(128);
            if (!direct) {
                const auto all = alloc(12288);
                rpu_launch_linear_spm_to_spm_kernel(x, w[1], ab, 1, 1024, hidden, 1, tp);
                gather(local, all, 1536);
                rpu_launch_spm_local_shard_copy_kernel(all, 256, 512, raw, tp);
                rpu_launch_spm_local_shard_copy_kernel(all + 2048 * 2, 256, 512, raw + 256 * 2, tp);
                rpu_launch_spm_local_shard_copy_kernel(all + 4096 * 2, 512, 1024, raw + 512 * 2, tp);
                rpu_launch_spm_local_shard_copy_kernel(all + 8192 * 2, 512, 1024, z, tp);
            }

            const auto act = alloc(1024);
            const auto q = alloc(512);
            const auto k = alloc(512);
            const uint32_t convolved = bank + 3 * 1024 * 2;
            const bool normalize = fixed_weights && rows == 1 && direct &&
                qwen4::vector_enabled() && qwen4::fused_gdn() && ((convolved | act) & 31u) == 0 &&
                !RpuKernelGraph::active().kernel_register_census_active() &&
                rpu_graph_program_contracts::audited_contracts(
                    KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_silu_l2_m1");
            // Fixed TP8 convolution weights belong to this stack. The fused
            // program consumes the original input and advances the same bank.
            auto* weight_ddr = w[2].data_ptr<c10::Half>();
            const auto weight_addr = normalize ? rhino_lkn::RpuGetDevAddr(weight_ddr) : uint64_t{0};
            const bool fuse_conv = normalize && ((bank | raw) & 31u) == 0 &&
                (weight_addr & 255u) == 0 && (weight_addr >> 40) == 0 &&
                rpu_graph_program_contracts::audited_contracts(
                    KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_conv_silu_l2_m1");
            if (fuse_conv) {
                rpu_ddr_flush(weight_ddr);
                qwen4::launch_local("qwen4_gdn_conv_silu_l2_m1", 1, {bank, raw, act},
                                    static_cast<uint32_t>(weight_addr >> 8));
            } else {
                rpu_launch_fla_conv1d_spm_kernel(bank, raw, weight_ddr, 1, 1024, 4, tp);
                if (normalize)
                    qwen4::launch_local("qwen4_gdn_silu_l2_m1", 1, {convolved, act});
                else
                    rpu_launch_eltwise_unary_spm_kernel(convolved, act, 1024, ValuOpType::SILU,
                                                       GeluMode::NONE, tp, RpuUnaryPrecision::HIGH);
            }
            if (!qwen4::fused_gdn()) {
                rpu_launch_tile_spm_kernel(act, q, 2, 1, 128, 1, 2, 1, tp);
                rpu_launch_tile_spm_kernel(act + 256 * 2, k, 2, 1, 128, 1, 2, 1, tp);
            }
            const auto vout = alloc(512);
            const auto b_gate = ab + (direct ? 16 : 64) * 2;
            if (qwen4::vector_enabled()) {
                vector_step(act, q, k, act + 512 * 2, carry, aux, ab, b_gate, vout, alloc,
                            fixed_weights && rows == 1 && direct, normalize);
            } else {
                const auto zero = alloc(128 * 128);
                const auto p = alloc(state_size), scratch = alloc(state_size);
                const auto delta = alloc(512), decay = alloc(128), beta = alloc(128), gs = alloc(128);
                rpu_launch_fill_spm_kernel(zero, 128 * 128, c10::Half(0.f), tp);
                rpu_emit_gdn_recurrent_multihead_seq(
                    q, k, act + 512 * 2, carry, p, scratch, delta, zero,
                    aux, ab, b_gate, aux + 128 * 2, decay, beta, gs, vout,
                    4, 128, 128, tp);
            }
            rpu_launch_spm_scatter_ddr_dma_mutable(bank, &live[rows == 1 ? 2 : 10 + r], 0, bank_size, bank_size * 2, tp);

            // Qwen4 uses sigmoid(z), unlike the SiLU gate in the Qwen3.5 fused tail.
            const auto gated = joined + r * 512 * 2;
            const auto gamma = aux + 256 * 2;
            if (fixed_weights && rows == 1 && qwen4::fused_gdn() &&
                ((vout | z | gamma | gated) & 31u) == 0 &&
                !RpuKernelGraph::active().kernel_register_census_active() &&
                rpu_graph_program_contracts::audited_contracts(
                    KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_norm_gate_m1")) {
                qwen4::launch_local("qwen4_gdn_norm_gate_m1", 4, {vout, z, gamma, gated});
                continue;
            }
            const auto norm = alloc(512);
            rpu_launch_rmsnorm_spm_kernel(vout, norm, gamma, 4, 128, 1e-6,
                                         RpuRmsNormSpmRoute::NEWTON, tp);
            if (qwen4::fused_gdn()) {
                qwen4::launch_local("qwen4_gdn_output_gate", 2, {norm, z, gated});
            } else {
                const auto gate = alloc(512);
                rpu_launch_eltwise_unary_spm_kernel(z, gate, 512, ValuOpType::SIGMOID, false, tp);
                rpu_launch_eltwise_binary_spm_kernel(norm, gate, gated, 512, ValuOpType::MUL);
            }
        }
        const auto full = alloc(rows * 4096);
        const auto result = shard_only ? dst : alloc(rows * hidden / tp);
        gather(joined, full, 512, rows);
        decode_projection(full, w[4], result, rows, hidden, 4096, quant, 2);
        if (shard_only) return;
        if (dst) gather(result, dst, hidden / tp, rows);
        else rpu_launch_spm_scatter_ddr_dma(result, b.y, 0, hidden / tp, hidden / tp * 2, tp);
    }

    // Only the packed stack uses rank-local Q/gates with a 128-wide KV
    // shard. The legacy 9216-wide projection has a different column order.
    static bool shared_kv(const Projections* weights) {
        if (!weights || weights->size() != 16) return false;
        const auto& matrix = weights->front();
        return matrix.dim() == 2 && matrix.size(0) == tp * (512 + 512 + 128);
    }

    static void exchange_kv(uint32_t packed, uint32_t q, uint32_t gate,
                            uint32_t k, uint32_t v, int rows) {
        peer_read("qwen4_unpack_shared_qkv", rows, {packed, q, gate, k, v});
    }

    // TP8 stores [A,A,A,A,B,B,B,B]. Start in the middle to read both
    // groups without changing the physical page or feature-tile stride.
    static at::Tensor slot_window(const at::Tensor& cache, int readers) {
        constexpr int64_t tile = 16 * 16;
        const int64_t skip = (tp - readers) / 2 * tile;
        TORCH_CHECK(cache.is_contiguous() && cache.dim() == 7 && cache.stride(4) == tile &&
                    cache.size(4) == tp && !cache.storage_offset(), "invalid TP8 KV slot layout");
        auto view = cache.view({-1}).narrow(0, skip, cache.numel() - skip);
        TORCH_CHECK(devaddr(view) == devaddr(cache, skip), "unexpected TP8 KV slot device address");
        return view;
    }

    // Each merge core owns eight query heads. Scatter its four head pairs
    // directly to their TP8 consumers after the merge publication barrier.
    static void scatter_merged_heads(uint32_t rows, uint32_t y) {
        constexpr uint32_t bytes = 2 * 256 * sizeof(c10::Half);
        const auto base = SPM_ALLOC.addr(0, 0);
        for (int c = 1; c < tp; ++c) graph_dma::emit_barrier(2 * c, 0);
        for (int c = 0; c < tp; ++c) {
            const auto src = SPM_ALLOC.addr(c / 4, rows - base + (c % 4) * bytes);
            const auto dst = SPM_ALLOC.addr(c, y - base);
            graph_dma::emit_fixed(src, dst, bytes, c);
        }
        for (int c = 1; c < tp; ++c) graph_dma::emit_barrier(0, 2 * c);
    }

    // Dense GQA, single query. Each rank projects two consecutive query heads.
    template<class Alloc>
    void emit_attention(Buffers& b, uint32_t u, const std::vector<at::Tensor>& w,
                               at::Tensor& kc, at::Tensor& vc, int64_t pos, Alloc alloc,
                         uint32_t dst = 0, uint64_t* live = nullptr,
                         const Projections* quant = nullptr, uint32_t additive = 0,
                         bool cache_only = false, uint32_t compact = 0,
                         bool paired_heads = false, int kv_readers = tp, bool fixed_weights = false,
                         bool shard_only = false) {
        if (!live) live = b.live.data();
        const bool draft_kv = cache_only && quant && quant->size() == 18;
        const bool share = shared_kv(quant);
        const bool direct = quant && quant->size() > 6 && !share;
        const auto local = alloc(direct ? 1536 : 9216 / tp);
        const auto scale = alloc(512);
        const auto q = direct ? local : alloc(512);
        const auto gate = direct ? local + 1024 : alloc(512);
        const auto k = direct ? local + 2048 : alloc(256);
        const auto v = direct ? local + 2560 : alloc(256);
        const auto active = alloc(512);
        const auto y = alloc(512);
        const auto gated = alloc(512);
        const auto gathered = alloc(4096);
        const auto out = shard_only ? dst : alloc(hidden / tp);
        // Consecutive Q heads share K/V and the QSA mask. Only SDPA
        // interprets them as query rows. RoPE and KV inserts remain M1.
        TORCH_CHECK(!paired_heads || (additive && !compact && !cache_only && pos >= 2051 && pos < context),
                    "invalid Qwen4 paired attention");
        TORCH_CHECK(kv_readers == tp ||
                    (paired_heads && share && kv_readers == 2),
                    "invalid Qwen4 grouped KV readers");
        const int query_rows = paired_heads ? 16 / kv_readers : 1;
        const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, 256, 16 / query_rows, kv_readers, kv_readers,
                             paired_heads ? 5 : (additive ? 4 : 0)};
        const auto tmp = alloc(sdpa_compute_tmp_v16_size(cfg, query_rows) * 16);
        const auto base = SPM_ALLOC.addr(0, 0);
        if (fixed_weights)
            rpu_launch_ddr_broadcast_spm_dma(w[2], 0, 512, scale, tp);
        else
            rpu_launch_ddr_broadcast_spm_dma_mutable(&live[0], 0, 512, scale, tp);
        if (draft_kv) {
            const auto pairs = alloc(1024), replicas = alloc(4096);
            decode_projection(u, w[0], local, 1, 1024, hidden, quant, 16);
            gather(local, pairs, 128);
            rpu_launch_tile_spm_kernel(pairs, replicas, 2, 1, 512, 1, 4, 1, tp);
            rpu_launch_spm_local_shard_copy_kernel(replicas, 512, 1024, k, tp);
        } else if (share && !cache_only && fixed_weights && (*quant)[0].scalar_type() == at::kByte &&
                   ((u | local) & 31u) == 0 && !RpuKernelGraph::active().kernel_register_census_active() &&
                   rpu_graph_program_contracts::audited_contracts(
                       KernelCache::instance().active_oplib_sha256(), "qwen4_gdn_in_m1")) {
            launch_k2048(u, *quant, local, 9216);
        } else {
            decode_projection(u, w[0], local, 1, direct ? 12288 : 9216, hidden, quant, 0);
        }
        if (share) {
            exchange_kv(local, q, gate, k, v, 1);
        } else if (!direct) {
            const auto all = alloc(9216);
            const auto rep = alloc(8 * 256);
            gather(local, all, 9216 / tp);
            for (int h = 0; h < 2; ++h) {
                const auto src = all + h * 512 * 2;
                rpu_launch_spm_local_shard_copy_kernel(src, 256, 2048, q + h * 512, tp);
                rpu_launch_spm_local_shard_copy_kernel(src + 512, 256, 2048, gate + h * 512, tp);
            }
            int offset = 8192;
            for (const auto dst_head : {k, v}) {
                rpu_launch_tile_spm_kernel(all + 2 * offset, rep, 2, 1, 256, 1, 4, 1, tp);
                rpu_launch_spm_local_shard_copy_kernel(rep, 256, 512, dst_head, tp);
                offset += 512;
            }
        }
        const bool installed_rope = additive || cache_only || compact;
        const auto& cosine = installed_rope ? cosine_ : w[3];
        const auto& sine = installed_rope ? sine_ : w[4];
        auto normalize = [&](uint32_t row, uint32_t gamma, int heads) {
            rpu_launch_rmsnorm_spm_kernel(row, row, gamma, heads, 256, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
        };
        auto rotate = [&](uint32_t row, int heads) {
            rpu_launch_partial_mrope_spm_kernel(row, row, cosine, sine, pos, 1, heads, 256, 64, tp);
        };
        if (!cache_only) normalize(q, scale, 2);
        normalize(k, scale + 512, 1);
        if (!cache_only) rotate(q, 2);
        rotate(k, 1);
        if (cache_only && kc.dim() == 3) {
            write_compact(live + 1, 1, k, v, alloc);
            return;
        }
        if (compact) {
            sparse_heads(live + 1, 1, q, gate, k, v, gathered, compact, alloc);
        } else {
            rpu_launch_insert_kvcache_spm_unified(kc, vc, pos, k - base, v - base, 1, tp, 256, tp);
            if (cache_only) return;
            // Position, length and both cache addresses are refreshed on every replay.
            bool mixed = false;
            if (kv_readers == tp) {
                rpu_launch_sdpa_spm_dispatch(cfg.kernel, kc, vc, cfg.attn_mask_type, 0.0625, q - base, y - base,
                                             tmp - base, additive ? additive - base : 0,
                                             query_rows, cfg.num_q_heads, tp, 256, pos + 1, tp, tp);
            } else {
                // Each selected reader consumes consecutive Q heads with a
                // single shared MASK_1D and a single K/V slot. Gate on the
                // original TP8 ranks, after restoring their two output rows.
                const int width = query_rows * 256;
                auto& kernels = KernelCache::instance();
                const auto digest = kernels.active_oplib_sha256();
                const auto allowed = [&](const char* name) {
                    return rpu_graph_program_contracts::audited_contracts(digest, name) != 0;
                };
                const bool custom = kv_readers == 2 && !RpuKernelGraph::active().kernel_register_census_active();
                const bool split = custom && allowed("qwen4_sdpa_m1_split") && allowed("qwen4_sdpa_m1_merge");
                const auto q_rows = split ? gathered : alloc(width), y_rows = alloc(width);
                const auto k_slots = split ? kc : slot_window(kc, kv_readers);
                const auto v_slots = split ? vc : slot_window(vc, kv_readers);
                gather(q, gathered, 512);
                if (!split)
                    rpu_launch_spm_local_shard_copy_kernel(gathered, width, width * 2, q_rows, kv_readers);
                if (split || (custom && allowed("qwen4_sdpa_m1_tp2"))) {
                    rpu_launch_qwen4_sdpa_m1_tp2(k_slots, v_slots, q_rows - base, y_rows - base,
                                                 tmp - base, additive - base, pos + 1, split);
                } else {
                    rpu_launch_sdpa_spm_dispatch(cfg.kernel, k_slots, v_slots, cfg.attn_mask_type, 0.0625,
                                                 q_rows - base, y_rows - base, tmp - base, additive - base,
                                                 query_rows, kv_readers, kv_readers, 256, pos + 1, kv_readers, tp);
                }
                if (split) {
                    scatter_merged_heads(y_rows, y);
                    // The GDN gate uses the same separately rounded FP16 sigmoid and multiply.
                    qwen4::launch_local("qwen4_gdn_output_gate", 2, {y, gate, gated});
                    mixed = true;
                } else {
                    rpu_launch_spm_gather_spm_dma(y_rows, width, gathered, kv_readers);
                    rpu_launch_spm_scatter_spm_dma(gathered, 512, 1024, y, tp);
                }
            }
            if (!mixed) {
                rpu_launch_eltwise_unary_spm_kernel(gate, active, 512, ValuOpType::SIGMOID, false, tp);
                rpu_launch_eltwise_binary_spm_kernel(y, active, gated, 512, ValuOpType::MUL);
            }
            gather(gated, gathered, 512);
        }
        decode_projection(gathered, w[1], out, 1, hidden, 4096, quant, 2);
        if (shard_only) return;
        if (dst || compact) gather(out, dst, hidden / tp);
        else scatter_projection(out, b.y, 0, hidden / tp);
    }


public:
    std::vector<at::Tensor> mixer_spm(const at::Tensor& x, const std::vector<at::Tensor>& w,
                                      const std::optional<at::Tensor>& state,
                                      const std::vector<at::Tensor>& hc) {
        return mixer_impl(x, w, state, hc, {});
    }

    std::vector<at::Tensor> attention_spm(const at::Tensor& x, const std::vector<at::Tensor>& w,
                                          const std::vector<at::Tensor>& hc, at::Tensor kc,
                                          at::Tensor vc, int64_t pos) {
        TORCH_CHECK(kc.defined() && vc.defined(), "missing Qwen4 KV cache");
        return mixer_impl(x, w, std::nullopt, hc, {std::move(kc), std::move(vc), pos});
    }

private:
    std::vector<at::Tensor> mixer_impl(const at::Tensor& x, const std::vector<at::Tensor>& w,
                                       const std::optional<at::Tensor>& state,
                                       const std::vector<at::Tensor>& hc, MixerPages pages) {
        std::lock_guard<std::mutex> guard(mu_);
        auto& kc = pages.keys;
        auto& vc = pages.values;
        const auto pos = pages.position;
        const bool gdn = state.has_value();
        const bool dense = kc.defined();
        const bool indexed = !gdn && !dense && w.size() == 2;
        const bool folded = !hc.empty();
        TORCH_CHECK(w.size() == (gdn || dense ? 5 : (indexed ? 2 : 1)) && (gdn || folded),
                    "invalid Qwen4 mixer path");
        const auto dev = w[0].device();
        auto validate = [&](const at::Tensor& t, at::IntArrayRef shape) {
            check_layout(t, dev, at::kHalf, shape, "invalid Qwen4 TP8 mixer layout");
        };
        validate(w[0], {gdn ? 12288 : 9216, hidden});
        if (gdn) {
            validate(w[1], {1024, hidden});
            validate(w[2], {tp, 4, 1024});
            validate(w[3], {tp, 384});
            validate(w[4], {hidden, 4096});
            validate(*state, {tp, bank_size});
        } else if (indexed) {
            validate(w[1], {640, hidden});
        } else if (dense) {
            validate(w[1], {hidden, 4096});
            validate(w[2], {512});
            validate(w[3], {2064, 32});
            validate(w[4], {2064, 32});
            TORCH_CHECK(kc.dim() == 7 && pos >= 0 && pos < 2051 && kc.size(1) <= 129 &&
                        kc.size(1) > pos / 16 && !kc.is_alias_of(vc), "invalid Qwen4 KV position");
            validate(kc, {1, kc.size(1), 1, 16, 8, 16, 16});
            validate(vc, kc.sizes());
            for (const auto& t : w)
                TORCH_CHECK(!kc.is_alias_of(t) && !vc.is_alias_of(t), "KV cache aliases weight");
        }
        at::Tensor row = x, inject;
        if (folded) {
            TORCH_CHECK(hc.size() == 4 && x.device().is_cpu() && x.scalar_type() == at::kFloat &&
                        x.sizes() == at::IntArrayRef({1, 4, hidden}) &&
                        hc[0].device().is_cpu() && hc[0].scalar_type() == at::kFloat &&
                        hc[0].sizes() == at::IntArrayRef({4, hidden}) &&
                        hc[3].sizes() == at::IntArrayRef({8192, 4}), "invalid Qwen4 mixer HC");
            validate(hc[1], {256, 8192});
            validate(hc[2], {8192, 256});
            row = normalize_host_streams(x, hc.front());
            inject = host_injection(row, hc.back());
        }
        check_input(row);
        TORCH_CHECK(row.size(1) == (folded ? 8192 : hidden), "invalid Qwen4 mixer input");
        const int width = gdn || dense ? hidden : (indexed ? 9856 : 9216);
        const int id = gdn ? (folded ? 10 : 9) : (dense ? 12 : (indexed ? 13 : 11));
        constexpr std::array<const char*, 5> names{
            "qwen4.decode.gdn", "qwen4.decode.hc_gdn", "qwen4.decode.hc_qkv",
            "qwen4.decode.attention", "qwen4.decode.hc_qkv_index"};
        const auto sig = graph_key(id, names[id - 9], {1, row.size(1), w[0].size(0), tp, width});
        auto& b = buffers(sig, w[0], 1, row.size(1), width, false);
        b.publish(row);
        at::Tensor next;
        if (gdn) {
            // Distinct input and output banks keep every retained prefix branchable.
            // Both banks stay in RPU DDR. The graph holds stable addresses of the
            // mutable slots, and these tensor owners live through synchronous end().
            next = at::empty_like(*state);
            b.live = {devaddr(*state), devaddr(w[3]), devaddr(next)};
            rpu_ddr_flush(next.data_ptr());
        } else if (dense) {
            b.live.front() = devaddr(w[2]);
        }
        auto output = execute(sig, b, [&](uint32_t in, auto alloc) {
            const auto u = folded ? fold_streams(in, hc, alloc) : in;
            if (gdn) {
                emit_gdn(b, u, w, alloc);
            } else if (dense) {
                emit_attention(b, u, w, kc, vc, pos, alloc);
            } else {
                int first = 0;
                for (const auto& weight : w) {
                    const int columns = weight.size(0);
                    const auto part = alloc(columns / tp);
                    decode_projection(u, weight, part, 1, columns, hidden, nullptr, 0);
                    scatter_projection(part, b.y, first, columns / tp);
                    first += columns;
                }
            }
        });
        std::vector<at::Tensor> result{output};
        if (gdn) result.push_back(next);
        if (folded) result.push_back(inject);
        return result;
    }

    static constexpr int64_t expert_width = tp * routes * hidden;
    static constexpr int64_t shared_width = 1024;

    static void check_expert_weights(const Projections& w, at::Device dev, bool whole) {
        TORCH_CHECK(w.size() == 6, "invalid Qwen4 grouped expert layout");
        auto validate = [&](const at::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
            if (type == at::kHalf) {
                check_weight(t, dev, type);
                TORCH_CHECK(t.sizes() == shape && devaddr(t) % (tp * 512) == 0,
                            "invalid Qwen4 TP8 expert metadata shape or alignment");
            } else if (whole) {
                check_layout(t, dev, type, shape, "invalid Qwen4 stack tensor, expected ", shape, ", got ", t.sizes());
            } else {
                check_weight(t, dev, type);
                TORCH_CHECK(t.sizes() == shape, "invalid Qwen4 grouped expert layout");
            }
        };
        for (int first : {0, 3}) {
            const bool up = first == 0;
            validate(w[first], at::kByte, {experts, (up ? 1024 : 512) * 1024});
            for (int j : {first + 1, first + 2})
                validate(w[j], at::kHalf, {experts, up ? 4 : 1, up ? 2 : 32, tp, 4, 64});
        }
    }

    static at::Tensor sum_expert_partials(const at::Tensor& output) {
        return output.narrow(1, 0, expert_width).view({tp, routes, hidden}).sum(0);
    }

    at::Tensor run_experts(const at::Tensor& x, const at::Tensor& ids,
                           const std::vector<at::Tensor>& w, const at::Tensor& shared,
                           const at::Tensor& shared_down = {},
                           const at::Tensor& sorted_probs = {}, const at::Tensor& gate = {}) {
        std::lock_guard<std::mutex> guard(mu_);
        check_input(x);
        TORCH_CHECK(x.size(1) == hidden && ids.device().is_cpu() && ids.scalar_type() == at::kLong &&
                    ids.dim() == 1 && ids.numel() == routes && ids.is_contiguous() && w.size() == 6,
                    "expected one Qwen4 row and 8 sorted expert IDs");
        check_expert_weights(w, w.front().device(), false);
        const bool joint = shared.defined();
        if (joint) {
            check_weight(shared, w[0].device(), at::kHalf);
            TORCH_CHECK(shared.sizes() == at::IntArrayRef({shared_width, hidden}),
                        "expected packed Qwen4 shared gate/up");
        }
        const bool spm = shared_down.defined();
        if (spm) {
            check_weight(shared_down, w[0].device(), at::kHalf);
            TORCH_CHECK(joint && shared_down.sizes() == at::IntArrayRef({hidden, shared_width / 2}),
                        "expected packed Qwen4 shared down projection");
        }
        const bool reduce = sorted_probs.defined();
        std::array<int16_t, experts + 128> counts{};
        if (reduce) {
            TORCH_CHECK(spm && sorted_probs.numel() == routes && gate.numel() == 1,
                        "invalid Qwen4 reduction metadata");
            // Keep the counts in integer format. The two following aligned
            // vectors carry sorted expert probabilities and the shared gate.
            auto probs = sorted_probs.contiguous().to(at::kHalf);
            auto scalar = gate.to(at::kHalf);
            std::memcpy(counts.data() + experts, probs.data_ptr(), routes * sizeof(c10::Half));
            std::memcpy(counts.data() + experts + 64, scalar.data_ptr(), sizeof(c10::Half));
        }
        const auto* ptr = ids.data_ptr<int64_t>();
        for (int i = 0; i < routes; ++i) {
            TORCH_CHECK(ptr[i] >= 0 && ptr[i] < experts && (!i || ptr[i] > ptr[i-1]),
                        "invalid or duplicate Qwen4 expert");
            counts[ptr[i]] = 1;
        }
        const int width = reduce ? hidden : expert_width + (spm ? hidden : (joint ? shared_width : 0));
        const int id = reduce ? 8 : (spm ? 7 : (joint ? 3 : 2));
        const char* name = reduce ? "qwen4.decode.moe_reduce" : (spm ? "qwen4.decode.moe_spm" :
                           (joint ? "qwen4.decode.moe" : "qwen4.decode.routed"));
        const auto sig = graph_key(id, name, {routes, hidden, experts, tp, width});
        auto& b = buffers(sig, w[0], routes, hidden, width, true, reduce);
        b.publish(x, counts.data());
        return execute(sig, b, [&](uint32_t in, auto alloc) {
            // All routed inputs are the same row. Run the shared projection
            // on row zero before reusing the broadcast for grouped experts.
            auto shared_branch = [&]() -> uint32_t {
                if (!joint) return 0;
                constexpr int shard = shared_width / tp;
                const auto gu = alloc(16384 / tp);
                decode_projection(in, shared, gu, 1, shared_width, hidden, nullptr, 0);
                if (!spm) {
                    scatter_projection(gu, b.y, expert_width, shard);
                    return 0;
                }
                const auto packed = alloc(shared_width), act = alloc(shared_width / 2);
                const auto part = alloc(hidden / tp);
                rpu_launch_all_gather_spm_kernel(gu, packed, 1, shard, 2, tp, rpu_resolve_all_gather_schedule(shard, 2));
                rpu_launch_silu_mul_exact_strided_spm_kernel(packed, act, 1, shared_width / 2, tp);
                decode_projection(act, shared_down, part, 1, hidden, shared_width / 2, nullptr, 0);
                if (!reduce) {
                    scatter_projection(part, b.y, expert_width, hidden / tp);
                    return 0;
                }
                const auto full = alloc(hidden);
                gather(part, full, hidden / tp);
                return full;
            };
            const auto shared_result = shared_branch();
            const auto sizes = alloc(b.counts.numel());
            const auto gu = alloc(routes * 128);
            const auto product = alloc(routes * 64);
            const auto down = alloc(routes * hidden);
            rpu_launch_ddr_broadcast_spm_dma(b.counts, 0, b.counts.numel(), sizes, tp);
            grouped_expert_mlp(w, sizes, routes, in, gu, product, down);
            if (reduce) {
                const auto weighted = alloc(routes * hidden);
                const auto residual = alloc(hidden);
                const auto out = alloc(hidden);
                rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
                    sizes + experts * 2, down, weighted, routes, hidden, c10::Half(1.f),
                    ValuOpType::MUL, false, tp);
                rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(
                    sizes + (experts + 64) * 2, shared_result, residual, 1, hidden,
                    c10::Half(1.f), ValuOpType::MUL, false, tp);
                const auto partial = reduce_rows(weighted, routes, alloc);
                rpu_launch_all_reduce_sum_residual_kernel(partial, residual, out, 1, hidden, tp, tp);
                rpu_launch_spm_copy_ddr_dma(out, b.y, 0, hidden);
            } else {
                scatter_projection(down, b.y, 0, routes * hidden);
            }
        });
    }

public:
    at::Tensor routed(const at::Tensor& x, const at::Tensor& ids,
                      const std::vector<at::Tensor>& w) {
        return sum_expert_partials(run_experts(x, ids, w, {}));
    }

    std::tuple<at::Tensor, at::Tensor> routed_shared(
            const at::Tensor& x, const at::Tensor& ids,
            const std::vector<at::Tensor>& w, const at::Tensor& shared) {
        TORCH_CHECK(shared.defined(), "missing shared expert weight");
        auto output = run_experts(x, ids, w, shared);
        return {sum_expert_partials(output), output.narrow(1, expert_width, shared_width)};
    }

    // Keep routing, TP reduction and shared branch in one native call.
    // The reduction order is part of the FP32 routing contract.
    at::Tensor moe(const at::Tensor& x, const at::Tensor& router,
                   const std::vector<at::Tensor>& experts_w,
                   const at::Tensor& shared, const at::Tensor& down,
                   const at::Tensor& scalar_gate) {
        return moe_impl(x, router, experts_w, shared, down, scalar_gate, ExpertPath::Host);
    }

    at::Tensor moe_spm(const at::Tensor& x, const at::Tensor& router,
                       const std::vector<at::Tensor>& experts_w,
                       const at::Tensor& shared, const at::Tensor& down,
                       const at::Tensor& scalar_gate) {
        return moe_impl(x, router, experts_w, shared, down, scalar_gate, ExpertPath::Device);
    }

    at::Tensor moe_reduce(const at::Tensor& x, const at::Tensor& router,
                          const std::vector<at::Tensor>& experts_w,
                          const at::Tensor& shared, const at::Tensor& down,
                          const at::Tensor& scalar_gate) {
        return moe_impl(x, router, experts_w, shared, down, scalar_gate, ExpertPath::Reduce);
    }

private:
    at::Tensor moe_impl(const at::Tensor& x, const at::Tensor& router,
                        const std::vector<at::Tensor>& experts_w,
                        const at::Tensor& shared, const at::Tensor& down,
                        const at::Tensor& scalar_gate, ExpertPath path) {
        check_input(x);
        const bool spm = path != ExpertPath::Host;
        TORCH_CHECK(shared.defined(), "missing shared expert weight");
        TORCH_CHECK(x.size(1) == hidden &&
                    (router.sizes() == at::IntArrayRef({hidden, 256}) ||
                     router.sizes() == at::IntArrayRef({4, hidden, 64})) &&
                    down.sizes() == at::IntArrayRef({hidden, 512}) &&
                    scalar_gate.device().is_cpu() && scalar_gate.scalar_type() == at::kFloat &&
                    scalar_gate.sizes() == at::IntArrayRef({1, hidden}),
                    "invalid Qwen4 MoE tensors");
        check_weight(down, shared.device(), at::kHalf);
        auto [scores, top] = qwen4_gate_cpu(x, router).topk(routes, 1);
        auto probs = scores.softmax(-1).view({routes, 1});
        auto [ids, order] = top.view({routes}).sort();
        auto shared_gain = [&] { return at::linear(x, scalar_gate).sigmoid_(); };
        if (path == ExpertPath::Reduce) {
            const auto gate = shared_gain();
            return run_experts(x, ids, experts_w, shared, down, probs.index_select(0, order), gate);
        }
        auto out = run_experts(x, ids, experts_w, shared, spm ? down : at::Tensor{});
        auto partials = sum_expert_partials(out);
        auto ordered = at::empty_like(partials);
        ordered.index_copy_(0, order, partials);
        auto y = ordered.mul_(probs).sum(0, true);
        auto branch = out.narrow(1, expert_width, spm ? hidden : shared_width);
        if (!spm) {
            auto h = at::silu(branch.narrow(1, 0, 512)).mul_(branch.narrow(1, 512, 512));
            branch = linear(h, {down});
        }
        return y.add_(branch.mul_(shared_gain()));
    }

#include "qwen4_decode_group_selection.inc"
#include "qwen4_tp_layer_stack.inc"
#include "qwen4_gdn_prefill.inc"
#include "qwen4_merged_expert_prefill.inc"
#include "qwen4_sparse_kv_pages.inc"
#include "qwen4_prefill_group_selection.inc"
#include "qwen4_indexed_attention.inc"
#include "qwen4_verify_draft_rows.inc"


public:
    void set_verify_k256(bool enabled) {
        std::lock_guard<std::mutex> guard(mu_);
        TORCH_CHECK(slots_.empty(), "choose Qwen4 verification tiles before the first graph");
        verify_k256_ = enabled;
    }

    void set_indexed_m1(bool enabled) {
        std::lock_guard<std::mutex> guard(mu_);
        TORCH_CHECK(slots_.empty(), "choose Qwen4 expert routing before the first graph");
        if (enabled) {
            auto& kernels = KernelCache::instance();
            const auto digest = kernels.active_oplib_sha256();
            for (auto name : {"qwen4_grouped_w4a16_m1_gate_up", "qwen4_grouped_w4a16_m1_down"}) {
                TORCH_CHECK(rpu_graph_program_contracts::audited_contracts(digest, name) &&
                                kernels.get_kernel(name),
                            "Qwen4 M1 indexed expert program or contract missing: ", name);
            }
        }
        constexpr auto reducer = "qwen4_vocab_reduce16_m1";
        auto& cache = KernelCache::instance();
        reduce_vocab_m1_ = enabled &&
            rpu_graph_program_contracts::audited_contracts(cache.active_oplib_sha256(), reducer);
        TORCH_CHECK(!reduce_vocab_m1_ || cache.get_kernel(reducer),
                    "Qwen4 vocabulary candidate reducer missing from its audited REF");
        constexpr auto hc = "qwen4_hc_w4a16_m1_gate4";
        hc_gate4_m1_ = enabled &&
            rpu_graph_program_contracts::audited_contracts(cache.active_oplib_sha256(), hc);
        TORCH_CHECK(!hc_gate4_m1_ || cache.get_kernel(hc),
                    "Qwen4 HC program missing from its audited REF");
        indexed_m1_ = enabled;
    }

    void set_fused_hc(bool enabled) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(slots_.empty(), "choose the Qwen4 HC implementation before the first graph");
        fused_hc_ = enabled;
    }

    int64_t set_fast_stack(bool enabled) {
        std::lock_guard<std::mutex> lock(mu_);
        fast_replay_.enabled = enabled;
        return fast_replay_.hits;
    }

    std::vector<int64_t> stats() {
        std::lock_guard<std::mutex> lock(mu_);
        std::vector<int64_t> values{static_cast<int64_t>(cache_.size()), retired_replays_,
                                    retired_recaptures_, 0, 0, builds_, evictions_, fast_replay_.hits,
                                    static_cast<int64_t>(native_spm_peak_),
                                    static_cast<int64_t>(stack_spm_peak_)};
        for (const auto& slot : cache_.snapshot()) {
            values[1] += slot.replay_count;
            values[2] += slot.recapture_count;
            values[3] += slot.segment_count;
        }
        values[4] = cache_.cache_invariant_ok() && slots_.size() == cache_.size();
        return values;
    }
};
} // namespace

TORCH_LIBRARY_FRAGMENT(rpu, m) {
    m.class_<Qwen4Decode>("Qwen4Decode")
        .def(torch::init<bool, bool>())
        .def("linear", &Qwen4Decode::linear)
        .def("hc", &Qwen4Decode::hc)
        .def("hc_spm", &Qwen4Decode::hc_spm)
        .def("install_selection", &Qwen4Decode::install_selection)
        .def("install_stack", &Qwen4Decode::install_stack)
        .def("install_packed_stack", &Qwen4Decode::install_packed_stack)
        .def("install_sharded_stack", &Qwen4Decode::install_sharded_stack)
        .def("install_w8", &Qwen4Decode::install_w8)
        .def("boundary_offset",&Qwen4Decode::boundary_offset)
        .def("arm_boundaries", &Qwen4Decode::arm_boundaries)
        .def("stack", &Qwen4Decode::stack)
        .def("stack_ple", &Qwen4Decode::stack_ple)
        .def("stack_update_gdn_", &Qwen4Decode::stack_update_gdn_)
        .def("install_draft_fc", &Qwen4Decode::install_draft_fc)
        .def("correct_draft", &Qwen4Decode::correct_draft)
        .def("draft_history", &Qwen4Decode::draft_history)
        .def("install_chunk", &Qwen4Decode::install_chunk)
        .def("chunk", &Qwen4Decode::chunk)
        .def("chunk_tail", &Qwen4Decode::chunk_tail)
        .def("install_index", &Qwen4Decode::install_index)
        .def("write_rotary_prefix", &Qwen4Decode::write_rotary_prefix)
        .def("index_rows", &Qwen4Decode::index_rows)
        .def("clear_pages", &Qwen4Decode::clear_pages)
        .def("expand_pages", &Qwen4Decode::expand_pages)
        .def("compact_pages", &Qwen4Decode::compact_pages)
        .def("compact_copy", &Qwen4Decode::compact_copy)
        .def("prompt_groups", &Qwen4Decode::prompt_groups)
        .def("indexed", &Qwen4Decode::indexed)
        .def("causal_block", &Qwen4Decode::causal_block)
        .def("window_block", &Qwen4Decode::window_block)
        .def("window_attention", &Qwen4Decode::window_attention)
        .def("merged_window", &Qwen4Decode::merged_window)
        .def("quantized", &Qwen4Decode::quantized)
        .def("choose", &Qwen4Decode::choose)
        .def("choose_draft", &Qwen4Decode::choose_draft)
        .def("moe", &Qwen4Decode::moe)
        .def("moe_reduce", &Qwen4Decode::moe_reduce)
        .def("attention_spm", &Qwen4Decode::attention_spm)
        .def("mixer_spm", &Qwen4Decode::mixer_spm)
        .def("moe_spm", &Qwen4Decode::moe_spm)
        .def("routed", &Qwen4Decode::routed)
        .def("routed_shared", &Qwen4Decode::routed_shared)
        .def("set_fast_stack", &Qwen4Decode::set_fast_stack)
        .def("hc_physical_plan", &Qwen4Decode::hc_physical_plan)
        .def("install_hc_plan", &Qwen4Decode::install_hc_plan)
        .def("set_fused_hc", &Qwen4Decode::set_fused_hc)
        .def("set_indexed_m1", &Qwen4Decode::set_indexed_m1)
        .def("set_verify_k256", &Qwen4Decode::set_verify_k256)
        .def("stats", &Qwen4Decode::stats);
}

// Fail before converting weights or allocating graph slots. Use the same frozen
// payload digest and audited contracts as graph replay, never a second REF.
void qwen4_check_programs() {
    auto& kernels = KernelCache::instance();
    const auto digest = kernels.active_oplib_sha256();
    static constexpr const char* programs[] = {
#define RPU_QWEN4_GRAPH_PROGRAM(name) name,
#include "core/qwen4_graph_programs.inc"
#undef RPU_QWEN4_GRAPH_PROGRAM
    };
    for (const char* name : programs) {
        TORCH_CHECK(rpu_graph_program_contracts::audited_contracts(digest, name) != 0,
                    "Qwen4 requires a matching unified REF and graph contract for ", name);
        TORCH_CHECK(kernels.get_kernel(name), "Qwen4 program unavailable: ", name);
    }
}
