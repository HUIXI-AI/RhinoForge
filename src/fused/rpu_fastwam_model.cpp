// FastWAM MoT. One handle owns a consecutive group of video or action
// blocks. Its residual and scratch live in SPM only during that group.
// Group boundaries, visual prefixes and conditioning caches live in DDR.
#include "fused_model_base.h"
#include "model_handle_registry.h"
#include "rpu_ops.h"
#include "rpu_spm_allocator.h"

#include <torch/library.h>

#include <algorithm>
#include <vector>

namespace v3 {
namespace {

constexpr int64_t kLayers = 30, kHeads = 24, kHeadSize = 128, kCores = 8;
constexpr int64_t kWidth = kHeads * kHeadSize, kLocal = kWidth / kCores;
constexpr int64_t kVideoFFN = 14336, kActionWidth = 1024, kActionFFN = 4096;
constexpr int64_t kBytes = sizeof(c10::Half);
constexpr int64_t kPitch = kBytes * kLocal;
constexpr int64_t align16(int64_t n) { return (n + 15) / 16 * 16; }

void check_tensor(const at::Tensor& t, at::IntArrayRef shape, at::ScalarType dtype = at::kHalf) {
    TORCH_CHECK(t.defined() && t.device().type() == at::kPrivateUse1 && t.is_contiguous() &&
                t.scalar_type() == dtype && t.storage_offset() == 0 && t.sizes() == shape,
                "Expected FastWAM contiguous RPU tensor ", shape, " of type ", dtype,
                ", got ", t.sizes(), " ", t.scalar_type(), " on ", t.device());
}

void check_cache(const at::Tensor& t, int64_t length) {
    check_tensor(t, {1, align16(length) / 16, kHeads / kCores, kHeadSize / 16, kCores, 16, 16});
}

// Each layer group transfers its constant vectors once. Projection
// offsets refer to one core's row of biases. Normalization offsets
// refer to the replicated vector. Both use byte addresses in SPM.
struct Constants {
    uint32_t biases;
    uint32_t vectors;
};

struct Projection {
    at::Tensor weight, scale;
    uint32_t bias;

    void check(int64_t out, int64_t in) const {
        check_tensor(weight, {out, in}, at::kChar);
        check_tensor(scale, {out});
    }

    // Measured TP8 column tiles for short action and mid-size vision
    // projections. Keep the library selector for every other geometry.
    int column_tile(int64_t rows) const {
        const auto in = weight.size(1), out = weight.size(0);
        if (rows == 32 && in == kActionWidth) {
            if (out == 3 * kWidth) return 64;
            if (out == kActionFFN) return 128;
        }
        if (rows >= 96 && rows <= 128 && (in == kWidth || in == kVideoFFN)) {
            if (out == kWidth) return 32;
            if (out == 3 * kWidth || out == kVideoFFN) return 64;
        }
        return 0;
    }

    void launch(uint32_t x, uint32_t y, int64_t rows, Constants constants) const {
        rpu_launch_linear_spm_to_spm_acc16_kernel(
            x, weight, y, rows, weight.size(0), weight.size(1), 1, kCores, constants.biases + bias, scale,
            0, 0, false, false, false, false, {}, column_tile(rows));
    }
};

struct Block {
    // The last video block only projects its K and V.
    Projection self_in, self_out, cross_q, cross_out, up, down, cross_kv;
    uint32_t self_q_norm, self_k_norm, cross_q_norm, cross_k_norm, weight, bias;
};

void gather(uint32_t source, uint32_t dest, int64_t rows, int64_t local) {
    rpu_launch_all_gather_spm_kernel(source, dest, rows, local, kBytes, kCores,
                                    rpu_resolve_all_gather_schedule(local, kBytes));
}

// One allocation per stage. Planning and emission share the same offsets.
// Stages execute sequentially and may reuse the whole scratch allocation.
struct Layout {
    int64_t bytes = 0;
    uint32_t reserve(int64_t elements) {
        const auto offset = bytes;
        const auto alignment = SpmAllocator::ALIGN;
        bytes += (elements * kBytes + alignment - 1) / alignment * alignment;
        return static_cast<uint32_t>(offset);
    }
};

enum class Stage { Self, Cross, Condition, Prefix };

struct AttentionLayout : Layout {
    uint32_t x, shard, gathered, normalized, q, k, v;
    int64_t tile, rows, physical, tail, position, length, query_tile = 0;
    bool joint, compact;

    AttentionLayout(Stage stage, bool video, int64_t tokens, int64_t prefix, int64_t context,
                    int64_t hidden, int64_t chunk, int64_t context_rows, int64_t context_start = 0) {
        const bool condition = stage == Stage::Condition;
        const bool with_output = stage == Stage::Self || stage == Stage::Cross;
        joint = stage == Stage::Self;
        const bool append = joint && !video;
        tail = prefix % 16;
        position = condition ? context_start : (append ? prefix - tail : 0);
        rows = condition ? context_rows : tokens;
        tile = std::min(rows, chunk);
        compact = condition && rows < context - position;
        length = condition || stage == Stage::Cross ? context : tokens + (append ? prefix : 0);
        physical = align16(condition ? context - position : tokens + (append ? tail : 0));
        const auto projected = (joint ? 2 : 1) * tile;
        int64_t sdpa_tmp = 0;
        if (with_output) {
            // Noncausal queries are independent. The FlashAttention ABI
            // requires Q <= K even for cross attention. Split only Q and
            // let every tile attend to the entire logical key sequence.
            const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, kHeadSize, kHeads, kHeads, kCores, 0};
            query_tile = std::min(tokens, length);
            if (query_tile < tokens && query_tile >= 16) query_tile -= query_tile % 16;
            while (query_tile > 0 && (!sdpa_call_valid(cfg, query_tile, 0) ||
                   (tokens % query_tile && !sdpa_call_valid(cfg, tokens % query_tile, 0))))
                --query_tile;
            TORCH_CHECK(query_tile > 0, "No valid FastWAM attention tile");
            sdpa_tmp = sdpa_compute_tmp_v16_size(cfg, query_tile) * 16;
            if (tokens % query_tile)
                sdpa_tmp = std::max(sdpa_tmp, sdpa_compute_tmp_v16_size(cfg, tokens % query_tile) * 16);
        }

        x = condition ? reserve(rows * hidden) : 0;
        shard = reserve(((joint ? 2 * tile : condition ? rows : 0) + physical) * kLocal);
        gathered = reserve(std::max(projected, rows) * kWidth);
        normalized = reserve(std::max<int64_t>(projected * kWidth, sdpa_tmp));
        q = with_output ? reserve((joint ? tokens + align16(tokens) : tokens) * kLocal) : 0;
        if (append && tail) {
            // K and V are appended directly in the group's tail buffers.
            k = v = 0;
            return;
        }
        k = joint ? q + tokens * kPitch : reserve(physical * kLocal);
        // V already follows Q,K in an untiled QKV shard. Tiled projections
        // need a separate destination while the next shard overwrites it.
        if (joint)
            v = tile == rows ? shard + 2 * rows * kPitch : reserve(physical * kLocal);
        else
            v = condition ? shard + rows * kPitch : shard;
    }
};

struct FfnLayout : Layout {
    uint32_t local, activated;
    int64_t tile;
    FfnLayout(int64_t rows, int64_t width) : tile(rows) {
        local = reserve(tile * width / kCores);
        activated = reserve(tile * width);
    }
};

struct SharedKV {
    at::Tensor key, value, tail;
    int64_t slot = 0;
    uint32_t append_k = 0, append_v = 0;

    void insert(uint32_t k, uint32_t v, const AttentionLayout& a, int64_t logical,
                bool rotary, bool append) {
        const auto base = SPM_ALLOC.addr(0, 0);
        const auto tail_words = a.tail * kLocal;
        for (int i = 0; i < 2; ++i) {
            const auto data = i == 0 ? k : v;
            if (a.compact) {
                // The final projected row is the state. All skipped text
                // rows were exactly zero before the text MLP, so their K/V
                // are equal to the penultimate projected row.
                rpu_launch_spm_local_copy_dma(data + (a.rows - 1) * kPitch, kLocal,
                                             data + (logical - 1) * kPitch, kCores);
                rpu_launch_tile_spm_kernel(data + (a.rows - 2) * kPitch,
                                           data + (a.rows - 1) * kPitch,
                                           1, kLocal / 16, 16, logical - a.rows, 1, 1, kCores);
            }
            if (rotary && !append && tail_words) {
                const auto stride = tail.size(2) * tail_words;
                const auto start = i * kCores * stride + slot * tail_words;
                rpu_launch_spm_scatter_ddr_dma(data + (logical - a.tail) * kPitch, tail, start,
                                              tail_words, stride * kBytes, kCores);
            }
            if (logical < a.physical)
                rpu_launch_fill_spm_kernel(data + logical * kPitch, (a.physical - logical) * kLocal,
                                           c10::Half(0), kCores);
        }
        const auto plan = rpu_resolve_kvinsert_segment_plan_auto(
            a.position, logical, a.physical, kCores, kHeads, kHeadSize,
            KV_INSERT_CAP_V2 | KV_INSERT_CAP_V16 | KV_INSERT_CAP_PAD16);
        rpu_launch_insert_kvcache_spm_unified_with_plan(key, value, k - base, v - base,
                                                       kHeads, kHeadSize, kCores, 0, 0, a.physical, plan);
    }
};

struct Attention {
    const AttentionLayout& plan;
    uint32_t scratch;
    Constants constants;
    const RpuRmsNormSpmContract& rms;

    void run(Stage stage, const Block& block, uint32_t input, int64_t hidden, SharedKV& kv,
             const at::Tensor& cosine, const at::Tensor& sine, bool video) const {
        const auto& a = plan;
        const bool condition = stage == Stage::Condition, prefix = stage == Stage::Prefix;
        const bool rotary = a.joint || prefix, append = a.joint && !video;
        const auto x = condition ? scratch + a.x : input;
        const auto shard = scratch + a.shard, gathered = scratch + a.gathered;
        const auto normalized = scratch + a.normalized;
        const auto q = scratch + a.q;
        const auto k = append && a.tail ? kv.append_k : scratch + a.k;
        const auto v = append && a.tail ? kv.append_v : scratch + a.v;
        const int64_t batches = a.joint ? 2 : 1;
        for (int64_t first = 0; first < a.rows; first += a.tile) {
            const auto rows = std::min(a.tile, a.rows - first), projected = batches * rows;
            const auto source = x + first * hidden * kBytes;
            if (a.joint) {
                block.self_in.launch(source, gathered, rows, constants);
                rpu_launch_permute3d_spm_kernel(gathered, shard, rows, 3, kLocal, {1, 0, 2}, kCores);
            } else if (condition) {
                block.cross_kv.launch(source, rows == 1 ? shard : gathered, rows, constants);
                if (rows > 1)
                    rpu_launch_permute3d_spm_kernel(gathered, shard, rows, 2, kLocal, {1, 0, 2}, kCores);
            } else {
                (prefix ? block.self_in : block.cross_q).launch(source, shard, rows, constants);
            }
            if (condition && projected == 1) {
                // A lone state row is already in head order. Only core 0
                // needs the full RMS input. Return each normalized shard
                // to its owner while V stays local.
                rpu_launch_spm_gather_spm_dma(shard, kLocal, gathered, kCores);
                rpu_launch_rmsnorm_spm_kernel(gathered, normalized, constants.vectors + block.cross_k_norm,
                                             1, kWidth, 1e-6, RpuRmsNormSpmRoute::BASE, 1);
                rpu_launch_spm_scatter_spm_dma(normalized, kLocal, kPitch, k, kCores);
                continue;
            }
            gather(shard, gathered, projected, kLocal);
            // Q and K share communication and RoPE, but have distinct RMS
            // reduction domains and scale vectors.
            for (int i = 0; i < batches; ++i) {
                const auto offset = i * rows * kWidth * kBytes;
                const auto norm = rotary ? (i || prefix ? block.self_k_norm : block.self_q_norm)
                                         : (condition ? block.cross_k_norm : block.cross_q_norm);
                rpu_launch_rmsnorm_spm_kernel(gathered + offset, normalized + offset, constants.vectors + norm,
                                             rows, kWidth, 1e-6, rms.resolve(rows, kWidth), kCores);
            }
            const auto target = (condition || prefix) ? k : q;
            // Each core consumes only its own heads after full-width RMS.
            // Read those columns directly with the local SPM row stride.
            if (a.tile == a.rows) {
                rpu_launch_spm_local_columns_kernel(normalized, target, projected, kLocal, kCores);
            } else {
                for (int i = 0; i < batches; ++i)
                    rpu_launch_spm_local_columns_kernel(normalized + i * rows * kWidth * kBytes,
                        target + (i * a.rows + first) * kPitch, rows, kLocal, kCores);
            }
            if (a.joint) {
                const auto src = shard + projected * kPitch;
                const auto dst = v + (first + (append ? a.tail : 0)) * kPitch;
                if (src != dst)
                    rpu_launch_spm_local_shard_copy_kernel(src, rows * kLocal, 0, dst, kCores);
            }
        }
        if (rotary) {
            rpu_launch_rope_spm_kernel(prefix ? k : q, cosine.data_ptr<c10::Half>(), sine.data_ptr<c10::Half>(),
                                       batches * a.rows, kHeads / kCores, kHeadSize, 0, kCores);
            if (append && a.tail)
                rpu_launch_spm_local_shard_copy_kernel(q + a.rows * kPitch, a.rows * kLocal, 0,
                                                       k + a.tail * kPitch, kCores);
        }
        if (prefix) block.self_out.launch(x, v, a.rows, constants);
        if (rotary || condition) kv.insert(k, v, a, a.length - a.position, rotary, append);
        if (prefix || condition) return;

        // The normalization workspace is dead for SDPA. The packed cache
        // capacity includes padding, while attention sees only live rows.
        const auto base = SPM_ALLOC.addr(0, 0);
        for (int64_t first = 0; first < a.rows; first += a.query_tile) {
            const auto count = std::min(a.query_tile, a.rows - first);
            const auto offset = first * kPitch;
            rpu_launch_sdpa_spm_unified_kernel_v2(kv.key, kv.value, 0, std::nullopt,
                q - base + offset, shard - base + offset, normalized - base, 0, count,
                kHeads, kHeads, kHeadSize, a.length, kCores, kCores);
        }
        gather(shard, gathered, a.rows, kLocal);
        (a.joint ? block.self_out : block.cross_out).launch(gathered, shard, a.rows, constants);
        gather(shard, x, a.rows, hidden / kCores);
    }
};

class FastWAMExpert final : public FusedModelBase {
public:
    FastWAMExpert(bool video, bool last, int64_t count, int64_t prefix, int64_t horizon,
                  int64_t context, at::TensorList weights, at::TensorList scales, const at::Tensor& biases,
                  const at::Tensor& vectors, const at::Tensor& cos, const at::Tensor& sin)
        : video_(video), last_(last), prefix_(prefix), horizon_(horizon), context_(context),
          rows_(video ? prefix : horizon), width_(video ? kWidth : kActionWidth),
          ffn_(video ? kVideoFFN : kActionFFN),
          cos_(cos), sin_(sin), biases_(biases), vectors_(vectors) {
        TORCH_CHECK(count > 0 && count <= kLayers && (!last || video) && prefix > 0 && prefix <= 256 &&
                    horizon > 0 && horizon <= 256 && context > 1 && context <= 129,
                    "Unsupported FastWAM expert geometry");
        const auto full = count - last;
        TORCH_CHECK(static_cast<int64_t>(weights.size()) == 7 * full + 2 * last &&
                    scales.size() == weights.size(), "Invalid FastWAM block count");
        check_tensor(cos_, {2 * rows_, kHeadSize / 2});
        check_tensor(sin_, cos_.sizes());
        const auto gammas = (3 * full + last) * kWidth;
        vector_count_ = gammas + (2 + 2 * full) * width_;
        check_tensor(vectors_, {vector_count_ + full * kWidth});
        const auto gamma = [](int64_t i) { return static_cast<uint32_t>(i * kWidth * kBytes); };
        const auto norm = [&](int64_t i) { return static_cast<uint32_t>((gammas + i * width_) * kBytes); };
        one_ = norm(0);
        zero_ = norm(1);
        int64_t bias_elements = 0;
        size_t index = 0;
        const auto take = [&](int64_t n, int64_t k) {
            Projection p{weights[index], scales[index], static_cast<uint32_t>(bias_elements * kBytes)};
            ++index;
            p.check(n, k);
            bias_elements += n / kCores;
            return p;
        };
        blocks_.resize(count);
        for (int64_t i = 0; i < count; ++i) {
            auto& b = blocks_[i];
            if (i == full) {
                b.self_in = take(kWidth, width_);
                b.self_out = take(kWidth, width_);
                b.self_k_norm = gamma(3 * i);
                continue;
            }
            b.self_in = take(3 * kWidth, width_);
            b.self_out = take(width_, kWidth);
            b.cross_q = take(kWidth, width_);
            b.cross_out = take(width_, kWidth);
            b.up = take(ffn_, width_);
            b.down = take(width_, ffn_);
            b.self_q_norm = gamma(3 * i);
            b.self_k_norm = gamma(3 * i + 1);
            b.cross_q_norm = gamma(3 * i + 2);
            b.weight = norm(2 + 2 * i);
            b.bias = norm(3 + 2 * i);
        }
        // Condition projections use a separate, compact SPM layout.
        bias_count_ = bias_elements;
        bias_elements = 0;
        for (int64_t i = 0; i < full; ++i) {
            blocks_[i].cross_kv = take(2 * kWidth, width_);
            blocks_[i].cross_k_norm = gamma(i);
        }
        check_tensor(biases_, {kCores, bias_count_ + bias_elements});
        set_model_params(kHeads, kHeads, kHeadSize, width_, ffn_);
        set_num_layers(count);
        plan_tiles();
        invalidate_model_state();
    }

    // Both experts keep a packed cross-attention cache per active layer.
    // The terminal video block emits self K/V only and has no cross-attention.
    void prepare_condition(const at::Tensor& context, int64_t rows, at::TensorList condition, bool tail) {
        TORCH_CHECK(graph_dma::active(), "FastWAM conditioning requires an active graph");
        const int64_t start = tail ? (context_ - 1) / 16 * 16 : 0;
        const auto physical = align16(context_ - start);
        check_tensor(context, {physical, width_});
        TORCH_CHECK(rows >= 16 && rows % 16 == 0 && rows <= physical, "Invalid FastWAM projection bucket");
        // The cache insertion still owns a complete 16-row block. There
        // is no work after the logical end of the state row.
        if (tail) rows = context_ - start;
        bind_caches(condition);
        if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
        SpmAllocator::ScopedTemporary scope;
        const AttentionLayout layout(Stage::Condition, video_, rows_, prefix_, context_, width_, rows, rows, start);
        const auto biases = biases_.size(1) - bias_count_, vectors = vectors_.numel() - vector_count_;
        const Constants constants{SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(biases * kBytes)),
                                  SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(vectors * kBytes))};
        rpu_launch_ddr_scatter_spm_dma(biases_, bias_count_, biases, biases_.size(1) * kBytes,
                                        constants.biases, kCores);
        rpu_launch_ddr_broadcast_spm_dma(vectors_, vector_count_, vectors, constants.vectors, kCores);
        const auto scratch = SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(layout.bytes));
        // All layers in this group read the same projected text/state rows.
        const auto x = scratch + layout.x;
        if (layout.compact) {
            const auto count = (rows - 1) * width_;
            rpu_launch_ddr_broadcast_spm_dma(context, 0, count, x, kCores);
            rpu_launch_ddr_broadcast_spm_dma(context, (context_ - 1) * width_, width_, x + count * kBytes, kCores);
        } else {
            rpu_launch_ddr_broadcast_spm_dma(context, 0, rows * width_, x, kCores);
        }
        for (size_t i = 0; i < condition_.size(); ++i)
            Attention{layout, scratch, constants, rms_}.run(Stage::Condition, blocks_[i], 0, width_, condition_[i],
                                                            cos_, sin_, video_);
    }

    at::Tensor forward(const at::Tensor& input, const at::Tensor& modulation, at::TensorList prefix,
                       const at::Tensor& tails, int64_t first, at::TensorList condition) {
        const auto physical = align16(rows_);
        check_tensor(input, {physical, width_});
        check_tensor(modulation, {num_layers(), 6, width_});
        check_tensor(tails, {2, kCores, kLayers, std::max<int64_t>(1, prefix_ % 16), kLocal});
        TORCH_CHECK(graph_dma::active() && first >= 0 && first <= tails.size(2) - num_layers() &&
                    prefix.size() == 2 * blocks_.size(), "Invalid FastWAM group operands or capture state");
        bind_caches(condition);
        input_ = input;
        modulation_ = modulation;
        prefix_cache_.clear();
        std::vector<at::Tensor> keys, values;
        for (size_t i = 0; i < blocks_.size(); ++i) {
            auto k = prefix[2 * i], v = prefix[2 * i + 1];
            check_cache(k, prefix_ + horizon_);
            check_cache(v, prefix_ + horizon_);
            prefix_cache_.push_back({k, v, tails, tails.size(2) - first - 1 - static_cast<int64_t>(i)});
            keys.push_back(k);
            values.push_back(v);
        }
        // Each standalone group ends with a DDR store. No SPM address
        // survives into the next graph (which may be a non-FMB segment).
        // Invalidate the layout generation as well as its high-water mark.
        SpmAllocator::ScopedTemporary rollback_on_error;
        auto output = run_all_layers(input.view({1, physical, width_}), keys, values, std::nullopt,
                                     0, false, physical);
        SPM_ALLOC.reset_temporary();
        return output.view({physical, width_});
    }

private:
    void bind_caches(at::TensorList condition) {
        const size_t caches = blocks_.size() - last_;
        TORCH_CHECK(condition.size() == 2 * caches, "Invalid FastWAM context cache count");
        condition_.clear();
        for (size_t i = 0; i < caches; ++i) {
            check_cache(condition[2 * i], context_);
            check_cache(condition[2 * i + 1], context_);
            condition_.push_back({condition[2 * i], condition[2 * i + 1], {}});
        }
    }

    AttentionLayout attention_layout(Stage stage, int64_t tile) const {
        return {stage, video_, rows_, prefix_, context_, width_, tile, 0};
    }

    void load_constants(Constants dest) const {
        rpu_launch_ddr_scatter_spm_dma(biases_, 0, bias_count_, biases_.size(1) * kBytes, dest.biases, kCores);
        rpu_launch_ddr_broadcast_spm_dma(vectors_, 0, vector_count_, dest.vectors, kCores);
    }

    void load_tails() {
        if (!plane_bytes_) return;
        // Reverse layer order leaves only consumed rows above each
        // live tail. The aligned action suffix can overwrite them, so
        // one pair of staging buffers serves the whole group.
        const auto& tails = prefix_cache_.back().tail;
        const auto words = prefix_ % 16 * kLocal;
        const auto stride = tails.size(2) * words;
        const auto start = prefix_cache_.back().slot * words;
        const auto keys = addr(0, "tails");
        for (int i = 0; i < 2; ++i)
            rpu_launch_ddr_scatter_spm_dma(tails, start + i * kCores * stride, num_layers() * words,
                                         stride * kBytes, keys + i * plane_bytes_, kCores);
        for (int i = 0; i < num_layers(); ++i) {
            auto& entry = prefix_cache_[i];
            entry.append_k = keys + (num_layers() - i - 1) * words * kBytes;
            entry.append_v = entry.append_k + plane_bytes_;
        }
    }

    void plan_tiles() {
        // Stage a complete group when it fits alongside an untiled pass.
        // Larger video grids retain the single-layer staging buffer.
        const auto tail = prefix_ % 16;
        if (!video_ && tail)
            plane_bytes_ = ((num_layers() - 1) * tail + align16(rows_ + tail)) * kPitch;
        const auto fixed = (3 * align16(rows_) * width_ + bias_count_ + vector_count_) * kBytes + 2 * plane_bytes_;
        const auto peak = std::max({attention_layout(Stage::Self, rows_).bytes,
                                    attention_layout(Stage::Cross, rows_).bytes,
                                    FfnLayout(rows_, ffn_).bytes});
        const auto available = static_cast<int64_t>(SpmAllocator::SPM_PLANNING_BUDGET) - fixed - peak;
        mod_layers_ = std::clamp<int64_t>(available / (6 * width_ * kBytes), 1, num_layers());
        const auto resident = fixed + mod_layers_ * 6 * width_ * kBytes;
        const int64_t budget = static_cast<int64_t>(SpmAllocator::SPM_PLANNING_BUDGET) - resident;
        scratch_bytes_ = 0;
        for (attn_tile_ = rows_; attn_tile_ > 0; attn_tile_ = (attn_tile_ - 1) / 16 * 16) {
            const auto peak = std::max({attention_layout(Stage::Self, attn_tile_).bytes,
                                        attention_layout(Stage::Cross, attn_tile_).bytes,
                                        last_ ? attention_layout(Stage::Prefix, attn_tile_).bytes : int64_t{0}});
            if (peak <= budget) {
                scratch_bytes_ = std::max(scratch_bytes_, peak);
                break;
            }
        }
        for (ffn_tile_ = rows_; ffn_tile_ > 0; ffn_tile_ = (ffn_tile_ - 1) / 16 * 16) {
            const auto peak = FfnLayout(ffn_tile_, ffn_).bytes;
            if (peak <= budget) {
                scratch_bytes_ = std::max(scratch_bytes_, peak);
                break;
            }
        }
        TORCH_CHECK(attn_tile_ && ffn_tile_ && scratch_bytes_ <= budget,
                    "FastWAM expert exceeds per-core SPM capacity for ", rows_, " tokens");
    }

    std::vector<BufferDecl> declare_buffers(const LayoutContext&) override {
        const auto vector = width_ * kBytes, matrix = align16(rows_) * vector;
        std::vector<BufferDecl> buffers{
            {"residual", matrix, 0, 1}, {"x", matrix, 0, 1}, {"tmp", matrix, 0, 1},
            {"biases", bias_count_ * kBytes, 0, 1}, {"vectors", vector_count_ * kBytes, 0, 1},
            {"modulation", mod_layers_ * 6 * vector, 0, 1}, {"scratch", scratch_bytes_, 0, 1}};
        if (plane_bytes_) buffers.push_back({"tails", 2 * plane_bytes_, 0, 1});
        return buffers;
    }

    ModelStaticConfig static_config() override {
        ModelStaticConfig cfg;
        cfg.num_layers = num_layers();
        cfg.cross_layer_batch_size = num_layers();
        return cfg;
    }

    ModelDynamicConfig dynamic_config(const ChunkPlan&) override {
        ModelDynamicConfig cfg;
        cfg.inter_layer_io = InterLayerIO::SPM_RESIDENT;
        return cfg;
    }

    bool subclass_chunk_size_valid(int64_t chunk, int64_t seq, int64_t position) const override {
        return position == 0 && seq == align16(rows_) && chunk == seq;
    }

    int64_t subclass_layout_hash() const override {
        auto h = detail::layout_mix(prefix_, horizon_);
        for (auto value : {context_, rows_, mod_layers_, attn_tile_, ffn_tile_, scratch_bytes_})
            h = detail::layout_mix(h, value);
        return h;
    }

    void feed_forward(const Block& b, uint32_t x, uint32_t scratch, Constants constants) const {
        const FfnLayout layout(ffn_tile_, ffn_);
        const auto local = scratch + layout.local, full = scratch + layout.activated;
        for (int64_t first = 0; first < rows_; first += ffn_tile_) {
            const auto rows = std::min(ffn_tile_, rows_ - first);
            const auto io = x + first * width_ * kBytes;
            b.up.launch(io, local, rows, constants);
            rpu_launch_eltwise_unary_spm_kernel(local, local, rows * (ffn_ / kCores), ValuOpType::ADD,
                                               GeluMode::TANH, kCores);
            gather(local, full, rows, ffn_ / kCores);
            b.down.launch(full, local, rows, constants);
            gather(local, io, rows, width_ / kCores);
        }
    }

    void build_layer_subgraph(int i, const ChunkInfo& chunk) override {
        TORCH_CHECK(chunk.offset == 0 && chunk.len == align16(rows_), "Invalid FastWAM group traversal");
        const auto& block = blocks_[i];
        auto& kv = prefix_cache_[i];
        const Constants constants{addr(0, "biases"), addr(0, "vectors")};
        const auto scratch = addr(0, "scratch");
        const auto mod = addr(0, "modulation") + (i % mod_layers_) * 6 * width_ * kBytes;
        const auto rows = rows_, width = width_, elements = rows * width;
        auto& residual = residual_;
        auto& x = x_;
        auto& tmp = tmp_;
        const auto normalize = [&](uint32_t gamma, uint32_t beta) {
            rpu_launch_layernorm_spm_kernel(residual, x, constants.vectors + gamma, constants.vectors + beta,
                                           rows, width, 1e-6, false, 0, kCores);
        };
        const auto row = [&](int pos) { return mod + pos * width * kBytes; };
        const auto affine = [&](int pos, uint32_t src, uint32_t dest, ValuOpType op) {
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(row(pos), src, dest, rows, width, c10::Half(1),
                                                       op, false, kCores);
        };
        const bool gated = !video_ && rows <= 64 &&
            KernelCache::instance().has_loaded(KernelId::PI05_GATED_RESIDUAL_H1024);
        const auto modulate = [&](int pos) {
            normalize(one_, zero_);
            if (gated) {
                // Keep both FP16 roundings. Folding the scale into
                // LayerNorm changes small, but observable, residuals.
                rpu_launch_tile_spm_kernel(row(pos), scratch, 1, width / 16, 16, rows, 1, 1, kCores);
                rpu_launch_pi05_gated_residual_spm_kernel(x, scratch, row(pos + 1), tmp, rows, kCores);
                std::swap(x, tmp);
            } else {
                affine(pos + 1, x, tmp, ValuOpType::MUL);
                affine(pos, tmp, x, ValuOpType::ADD);
            }
        };
        const auto add = [&](uint32_t src, uint32_t& dest) {
            rpu_launch_eltwise_binary_spm_kernel(residual, src, dest, elements, ValuOpType::ADD,
                                                c10::Half(1), kCores);
            std::swap(residual, dest);
        };
        const auto gated_add = [&](int pos) {
            if (gated) {
                rpu_launch_pi05_gated_residual_spm_kernel(x, residual, row(pos), tmp, rows, kCores);
                std::swap(residual, tmp);
            } else {
                affine(pos, x, tmp, ValuOpType::MUL);
                add(tmp, x);
            }
        };

        if (i == 0) {
            residual = addr(0, "residual");
            x = addr(0, "x");
            tmp = addr(0, "tmp");
            rpu_launch_ddr_broadcast_spm_dma(input_, 0, elements, residual, kCores);
            load_constants(constants);
            load_tails();
        }
        const bool end = i + 1 == num_layers();
        const bool prefix_only = last_ && end;
        if (i % mod_layers_ == 0) {
            const auto count = std::min<int64_t>(mod_layers_, num_layers() - i);
            rpu_launch_ddr_broadcast_spm_dma(modulation_, i * 6 * width, count * 6 * width, mod, kCores);
        }
        modulate(0);
        const auto stage = prefix_only ? Stage::Prefix : Stage::Self;
        Attention{attention_layout(stage, attn_tile_), scratch, constants, rms_}.run(
            stage, block, x, width, kv, cos_, sin_, video_);
        if (!prefix_only) {
            gated_add(2);
            normalize(block.weight, block.bias);
            Attention{attention_layout(Stage::Cross, attn_tile_), scratch, constants, rms_}.run(
                Stage::Cross, block, x, width, condition_[i], cos_, sin_, video_);
            add(x, tmp);
            modulate(3);
            feed_forward(block, x, scratch, constants);
            gated_add(5);
        }
        if (end) {
            const auto padding = (align16(rows) - rows) * width;
            if (padding)
                rpu_launch_fill_spm_kernel(residual + elements * kBytes, padding, c10::Half(0), 1);
            rpu_launch_spm_copy_ddr_dma(residual, output_tensor(), 0, elements + padding);
        }
    }

    bool video_, last_;
    int64_t prefix_, horizon_, context_, rows_, width_, ffn_;
    int64_t bias_count_, vector_count_, plane_bytes_ = 0;
    int64_t mod_layers_ = 1, scratch_bytes_ = 0, attn_tile_ = 0, ffn_tile_ = 0;
    const RpuRmsNormSpmContract rms_ = rpu_snapshot_rmsnorm_spm_contract();
    at::Tensor cos_, sin_, biases_, vectors_, input_;
    uint32_t one_, zero_;
    std::vector<Block> blocks_;
    at::Tensor modulation_;
    std::vector<SharedKV> prefix_cache_, condition_;
    uint32_t residual_ = 0, x_ = 0, tmp_ = 0;
};

using Experts = ModelHandleRegistry<FastWAMExpert>;

int64_t create_expert(bool video, bool last, int64_t count, int64_t prefix, int64_t horizon, int64_t context,
                      at::TensorList weights, at::TensorList scales, const at::Tensor& biases,
                      const at::Tensor& vectors, const at::Tensor& cos, const at::Tensor& sin) {
    return Experts::create(video, last, count, prefix, horizon, context, weights, scales, biases, vectors,
                           cos, sin);
}

void destroy_expert(int64_t handle) {
    Experts::destroy(handle, "fastwam_destroy");
}

void prepare_condition(int64_t handle, const at::Tensor& context, int64_t rows,
                       at::TensorList condition, bool tail) {
    Experts::get(handle, "fastwam_condition")->prepare_condition(context, rows, condition, tail);
}

at::Tensor forward_expert(int64_t handle, const at::Tensor& input, const at::Tensor& modulation,
                          at::TensorList prefix, const at::Tensor& tails, int64_t first, at::TensorList condition) {
    return Experts::get(handle, "fastwam_forward")->forward(input, modulation, prefix, tails, first, condition);
}
}  // namespace
}  // namespace v3

void register_fastwam_model(torch::Library& m) {
    m.def("fastwam_create", TORCH_FN(v3::create_expert));
    m.def("fastwam_destroy", TORCH_FN(v3::destroy_expert));
    m.def("fastwam_condition(int handle, Tensor context, int rows, Tensor(a!)[] condition, bool tail) -> ()",
          TORCH_FN(v3::prepare_condition));
    m.def("fastwam_forward(int handle, Tensor input, Tensor modulation, Tensor(a!)[] prefix, "
          "Tensor(b!) tails, int first, Tensor[] condition) -> Tensor", TORCH_FN(v3::forward_expert));
}
