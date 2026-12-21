#pragma once

#include "fused_model_base.h"

namespace qwen4 {

// The Python fixed-component planner returns its eight SHA-256 words with
// the exact native descriptor. Neither depends on a weight/device address.
class HcMixPlan {
public:
    static std::vector<int64_t> physical_plan(int64_t rows);
    HcMixPlan(int64_t rows, std::vector<int64_t> descriptor, std::vector<int64_t> key_words);
    const std::vector<int64_t>& graph_key_words() const { return key_words_; }
    const std::vector<int64_t>& descriptor() const { return descriptor_; }

private:
    std::vector<int64_t> descriptor_, key_words_;
};

// One final HC mixer, owned by its decode Graph slot. Input normalization and
// the final sigmoid/fold stay FP32 on the host for both paths.
class HcMixFused final : public v3::FusedModelBase {
public:
    void set_weights(const at::Tensor& down, const at::Tensor& up);
    // The returned DDR slot is private. Read/copy it only after Graph end().
    at::Tensor forward(const at::Tensor& input, const HcMixPlan& plan);

private:
    v3::FmbPhysicalManifestForwardCapability physical_manifest_forward_capability(
        const v3::FmbPhysicalExecutionManifest&) const override;
    v3::ModelStaticConfig static_config() override;
    v3::ModelDynamicConfig dynamic_config(const v3::ChunkPlan& plan) override;
    std::vector<v3::BufferDecl> declare_buffers(const v3::LayoutContext& ctx) override;
    void build_layer_subgraph(int layer, const v3::ChunkInfo& chunk) override;

    at::Tensor down_, up_;
    std::vector<at::Tensor> no_kv_;
};

}  // namespace qwen4
