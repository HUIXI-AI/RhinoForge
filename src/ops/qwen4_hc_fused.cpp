#include "qwen4_hc_fused.h"
#include "rpu_ops.h"

#include <algorithm>
#include <array>

namespace qwen4 {
using v3::FmbRouteFamily;

namespace {
constexpr int cores = 8;
constexpr int streams = 4 * 2048;
constexpr int rank = 256;
constexpr int shard = rank / cores;
constexpr int local_width = streams / cores;
constexpr int capacity = 16;
constexpr int64_t auto_tile = static_cast<int64_t>(v3::FmbLinearRouteSelector::AUTO_TILE);
constexpr auto gather = rpu_resolve_all_gather_schedule(shard, 2);
constexpr auto precision = RpuUnaryPrecision::HIGH;
constexpr int stride = local_width * sizeof(c10::Half);

// Canonical rpu-fmb-route-site-v1 IDs for fmb-qwen4-hc / text / decode.
constexpr int64_t HC_DOWN_SITE = 4639672779650912589LL;
constexpr int64_t HC_UP_SITE = 6471016150656932060LL;
constexpr int64_t HC_GATHER_SITE = 7965093569464224952LL;
constexpr int64_t HC_SCALE_SITE = 6552524504651044603LL;
constexpr int64_t HC_SILU_SITE = 3101380015247180137LL;
constexpr int64_t HC_SCATTER_SITE = 5034613943633352742LL;
constexpr int64_t HC_LAYOUT_SITE = 8173243564477576613LL;

std::vector<v3::BufferDecl> hc_buffers(int64_t rows) {
    auto bytes = [&](int columns) {
        return Align(rows * columns * int64_t{2}, int64_t{256});
    };
    // Inclusive phases: input, down, gather, scale, SiLU, up, output.
    return {
        {"residual1", bytes(streams), 0, 1},
        {"down", bytes(rank), 1, 2},
        {"joined", bytes(rank), 2, 3},
        {"scaled", bytes(rank), 3, 4},
        {"activated", bytes(rank), 4, 5},
        {"up", bytes(local_width), 5, 6},
    };
}

int64_t hc_spm_bytes(int64_t rows) {
    // Compute the physical peak with the same first-fit planner as FMB.
    // Admission probes the 16-row capacity but allocates only live rows.
    static const auto sizes = [] {
        std::array<int64_t, capacity + 1> result{};
        for (int n : {1, 2, 4, capacity})
            result[n] = v3::detail::estimate_temporary_total(hc_buffers(n));
        return result;
    }();
    return sizes.at(rows);
}
}  // namespace

std::vector<int64_t> HcMixPlan::physical_plan(int64_t rows) {
    TORCH_CHECK(rows == 1 || rows == 2 || rows == 4, "Qwen4 HC supports 1, 2 or 4 rows");
    v3::LayoutContext layout;
    layout.chunk_size = capacity;
    layout.num_layers = 1;
    layout.is_causal = false;
    v3::FmbPrefillStageCandidate candidate;
    candidate.input_chunk_size = candidate.qkv_chunk_size = candidate.compute_chunk_size = capacity;
    candidate.stage_plan = v3::compose_fmb_default_three_stage_chunk_plan(
        layout, rows, 0, v3::ChunkMode::SEQUENTIAL);
    auto& manifest = candidate.physical_manifest;
    manifest.state = v3::FmbPhysicalManifestState::COMPLETE;
    manifest.logical_length = manifest.physical_length = rows;
    // FMB's wire requires the logical span here even for a layer with no KV site.
    manifest.kv_logical_length = manifest.kv_insert_physical_rows = rows;
    manifest.graph_lifecycle = v3::FmbGraphLifecycle::RETAINED_CACHE;
    manifest.linear_accumulation = v3::FmbLinearAccumulationPolicy::ACC32;
    manifest.routes = {
        {HC_LAYOUT_SITE, FmbRouteFamily::GRAPH_SCHEDULE, 1, 0,
         {rows, capacity, hc_spm_bytes(rows), hc_spm_bytes(capacity)}},
        {HC_DOWN_SITE, FmbRouteFamily::LINEAR, auto_tile, 0, {rows, rank, streams, cores, 1}},
        {HC_GATHER_SITE, FmbRouteFamily::COLLECTIVE, static_cast<int64_t>(gather), 0,
         {rows, shard, 2, cores}},
        {HC_SCALE_SITE, FmbRouteFamily::ACTIVATION, 1, 0, {rows * rank, 0x3400, cores}},
        {HC_SILU_SITE, FmbRouteFamily::ACTIVATION, 1, 0,
         {rows * rank, static_cast<int64_t>(precision), cores}},
        {HC_UP_SITE, FmbRouteFamily::LINEAR, auto_tile, 0, {rows, streams, rank, cores, 1}},
    };
    for (int row = 0; row < rows; ++row)
        manifest.routes.push_back({HC_SCATTER_SITE, FmbRouteFamily::GRAPH_SCHEDULE, 1, 0,
                                   {row * streams, local_width, stride, cores}, row});
    // Adds the shared mutable input site and sorts every (family, site, invocation).
    v3::append_fmb_shared_runtime_routes(manifest, candidate.stage_plan, streams,
                                        v3::FMB_SHARED_LAYER_INPUT_DMA, 1, cores, cores);
    return v3::encode_fmb_prefill_stage_candidate(candidate);
}

HcMixPlan::HcMixPlan(int64_t rows, std::vector<int64_t> descriptor, std::vector<int64_t> key_words)
    : descriptor_(std::move(descriptor)), key_words_(std::move(key_words)) {
    TORCH_CHECK(descriptor_ == physical_plan(rows), "Qwen4 HC physical plan mismatch");
    TORCH_CHECK(key_words_.size() == 8 &&
                    std::all_of(key_words_.begin(), key_words_.end(),
                                [](int64_t word) { return word >= 0 && word <= UINT32_MAX; }),
                "Qwen4 HC expects eight uint32 graph key words");
}

void HcMixFused::set_weights(const at::Tensor& down, const at::Tensor& up) {
    TORCH_CHECK(!down_.defined() && !RpuKernelGraph::has_active(),
                "Qwen4 HC weights must be installed once, outside capture");
    TORCH_CHECK(down.device().type() == c10::kPrivateUse1 && down.device() == up.device() &&
                    down.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf &&
                    down.is_contiguous() && up.is_contiguous() &&
                    down.sizes() == at::IntArrayRef({rank, streams}) &&
                    up.sizes() == at::IntArrayRef({streams, rank}),
                "Qwen4 HC requires packed FP16 TP8 down and up weights");
    set_execution_core_count(cores);
    // Keep Qwen4's head geometry in the model identity. HC has no attention
    // sites. FMB still validates one defined K/V entry per layer, so use a
    // zero-row view with no allocation, no reads and no writes.
    set_model_params(16, 2, 256, streams, rank);
    set_num_layers(1);
    down_ = down;
    up_ = up;
    no_kv_ = {down_.narrow(0, 0, 0)};
    invalidate_model_state();
}

at::Tensor HcMixFused::forward(const at::Tensor& input, const HcMixPlan& plan) {
    TORCH_CHECK(down_.defined() && RpuKernelGraph::has_active() &&
                    input.device() == down_.device() && input.dim() == 3 &&
                    input.size(0) == 1 && input.size(2) == streams &&
                    (input.size(1) == 1 || input.size(1) == 2 || input.size(1) == 4),
                "Qwen4 HC expects [1,1|2|4,8192] in the caller's graph");
    // FMB binds the descriptor's FmbPhysicalManifestConsumer, records its
    // fingerprint and calls require_all_consumed() before returning.
    return run_all_layers(input, no_kv_, no_kv_, std::nullopt, 0, false, 0, plan.descriptor());
}

v3::FmbPhysicalManifestForwardCapability HcMixFused::physical_manifest_forward_capability(
    const v3::FmbPhysicalExecutionManifest&) const {
    return {true, v3::FmbGraphLifecycle::RETAINED_CACHE};
}

v3::ModelStaticConfig HcMixFused::static_config() {
    v3::ModelStaticConfig config;
    config.num_layers = config.cross_layer_batch_size = 1;
    // This retained graph owns one fixed HC body, its weights, and its
    // output slot. FMB refreshes the input and checks the physical manifest
    // before inheriting the matching BUILD receipts on replay.
    config.fast_replay_skip_layer_loop = true;
    return config;
}

v3::ModelDynamicConfig HcMixFused::dynamic_config(const v3::ChunkPlan& plan) {
    TORCH_CHECK(plan.num_chunks == 1, "Qwen4 HC requires a single chunk");
    v3::ModelDynamicConfig config;
    config.chunk_mode = v3::ChunkMode::SEQUENTIAL;
    config.inter_layer_io = v3::InterLayerIO::SPM_RESIDENT;
    config.attention_policy = v3::AttentionExecutionPolicy::DDR_KV;
    return config;
}

std::vector<v3::BufferDecl> HcMixFused::declare_buffers(const v3::LayoutContext& layout) {
    return hc_buffers(layout.chunk_size);
}

void HcMixFused::build_layer_subgraph(int layer, const v3::ChunkInfo& chunk) {
    const int64_t rows = chunk.len;
    TORCH_INTERNAL_ASSERT(layer == 0 && chunk.offset == 0 && rows == ctx().seq_len &&
                          !ctx().input_in_spm && !ctx().output_to_spm);
    ctx().consume_physical_route(FmbRouteFamily::GRAPH_SCHEDULE, HC_LAYOUT_SITE, 1, 0,
                                 {rows, capacity, hc_spm_bytes(rows), hc_spm_bytes(capacity)});
    emit_layer_input_dma(layer, chunk);
    ctx().consume_physical_route(FmbRouteFamily::LINEAR, HC_DOWN_SITE, auto_tile, 0,
                                 {rows, down_.size(0), down_.size(1), cores, 1});
    rpu_launch_linear_spm_to_spm_kernel(
        addr(0, "residual1"), down_, addr(0, "down"), rows, rank, streams, 1, cores);
    ctx().consume_physical_route(FmbRouteFamily::COLLECTIVE, HC_GATHER_SITE,
                                 static_cast<int64_t>(gather), 0, {rows, shard, 2, cores});
    rpu_launch_all_gather_spm_kernel(
        addr(0, "down"), addr(0, "joined"), rows, shard, 2, cores, gather);
    const c10::Half scale(0.25f);
    ctx().consume_physical_route(FmbRouteFamily::ACTIVATION, HC_SCALE_SITE, 1, 0,
                                 {rows * rank, scale.x, cores});
    rpu_launch_eltwise_binary_scalar_spm_kernel(
        addr(0, "joined"), scale, addr(0, "scaled"), rows * rank, ValuOpType::MUL, cores);
    ctx().consume_physical_route(FmbRouteFamily::ACTIVATION, HC_SILU_SITE, 1, 0,
                                 {rows * rank, static_cast<int64_t>(precision), cores});
    rpu_launch_eltwise_unary_spm_kernel(
        addr(0, "scaled"), addr(0, "activated"), rows * rank,
        ValuOpType::SILU, GeluMode::NONE, cores, precision);
    ctx().consume_physical_route(FmbRouteFamily::LINEAR, HC_UP_SITE, auto_tile, 0,
                                 {rows, up_.size(0), up_.size(1), cores, 1});
    rpu_launch_linear_spm_to_spm_kernel(
        addr(0, "activated"), up_, addr(0, "up"), rows, streams, rank, 1, cores);
    // Each rank produced one contiguous shard. Scatter straight into FMB's
    // shape-stable output instead of adding an all-gather and another DMA.
    const auto local = addr(0, "up");
    for (int row = 0; row < rows; ++row) {
        ctx().consume_physical_route(FmbRouteFamily::GRAPH_SCHEDULE, HC_SCATTER_SITE,
                                     1, 0, {row * streams, local_width, stride, cores}, row);
        rpu_launch_spm_scatter_ddr_dma(local + row * stride, output_tensor(),
                                       row * streams, local_width, stride, cores);
    }
}

}  // namespace qwen4
