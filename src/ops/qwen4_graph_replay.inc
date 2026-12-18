struct StackReplay {
    struct Request {
        int64_t first;
        uint32_t position;
        std::vector<uint64_t> kv;
        bool sparse;
        int rows = 1;
        int write_rows = 1;
        bool compact = false;
        int compact_layers = 0;
        bool history_only = false;
        bool keys_only = false;
        bool paired_heads = false;
        uint32_t kv_readers = 8;
    };

    void bind(RpuKernelGraph& graph, const Request& request) {
        const auto build = graph.build_generation();
        if (ready && generation == build && same_layout(request)) return;
        layout = request;
        generation = build;
        ready = false;
        rotations.clear();
        writes_k.clear();
        writes_v.clear();
        reads.clear();
        merges.clear();
        bool need_merge = false;

        const auto plan = graph.replay_plan();
        if (!plan.steps || plan.segments_size() != 1) return;
        if (direct()) {
            ready = true;
            return;
        }
        if (layout.rows <= 0 || layout.write_rows <= 0) return;
        for (const auto& node : *plan.steps) {
            if (node.kind != GraphNodeKind::Kernel) continue;
            const auto& op = node.as_kernel();
            if (!op.kernel_id) {
                if (op.kernel_name == "qwen4_sdpa_m1_tp2" || op.kernel_name == "qwen4_sdpa_m1_split") {
                    if (need_merge || !layout.paired_heads || layout.kv_readers != 2) return;
                    reads.push_back(op.kernel_idx);
                    need_merge = op.kernel_name == "qwen4_sdpa_m1_split";
                } else if (op.kernel_name == "qwen4_sdpa_m1_merge") {
                    if (!need_merge) return;
                    merges.push_back(op.kernel_idx);
                    need_merge = false;
                }
                continue;
            }
            switch (*op.kernel_id) {
            case KernelId::PARTIAL_MROPE: rotations.push_back(op.kernel_idx); break;
            case KernelId::SDPA_FLASH_ATTN_SPM: reads.push_back(op.kernel_idx); break;
            case KernelId::LLAMA_INSERT_KCACHE: writes_k.push_back(op.kernel_idx); break;
            case KernelId::LLAMA_INSERT_VCACHE: writes_v.push_back(op.kernel_idx); break;
            case KernelId::LLAMA_INSERT_KCACHE_V16:
                if (layout.write_rows == 128) writes_k.push_back(op.kernel_idx);
                break;
            case KernelId::LLAMA_INSERT_VCACHE_V16:
                if (layout.write_rows == 128) writes_v.push_back(op.kernel_idx);
                break;
            default: break;
            }
        }
        ready = !need_merge && (merges.empty() || merges.size() == reads.size()) && valid_counts();
    }

    bool replay(RpuKernelGraph& graph, const Request& request) {
        if (!ready || generation != graph.build_generation() || graph.kernel_register_census_active() ||
            !same_layout(request)) return false;
        if (direct()) {
            graph.skip_op_stream_for_fast_replay();
            return true;
        }
        changes.clear();
        const uint32_t start = request.position;
        if (layout.history_only) {
            rotate(0, pooled(start));
            rotate(1, start);
            if (!layout.compact) write_at(0, start);
        } else if (layout.compact) {
            for (size_t index = 0; index < rotations.size(); ++index) {
                const uint32_t position = start + (index / 4) % layout.rows;
                rotate(index, layout.sparse && index % 4 == 1 ? pooled(position) : position);
            }
        } else {
            const size_t n = rotations_per_row();
            const size_t pooled_slot = layout.keys_only ? 0 : 1;
            for (size_t layer = 0; layer < reads.size(); ++layer) {
                for (int row = 0; row < layout.rows; ++row) {
                    const size_t slot = layer * layout.rows + row;
                    const uint32_t position = start + row;
                    for (size_t rot = 0; rot < n; ++rot) {
                        rotate(slot * n + rot, layout.sparse && rot == pooled_slot ? pooled(position) : position);
                    }
                    write_at(slot, position);
                    if (row == 0) {
                        patch_attention(reads[layer], start);
                        if (!merges.empty()) patch_attention(merges[layer], start);
                    }
                }
            }
        }
        graph.skip_op_stream_with_patches(changes, {});
        return true;
    }

private:
    Request layout{};
    uint64_t generation = 0;
    bool ready = false;
    std::vector<size_t> rotations, writes_k, writes_v, reads, merges;
    std::vector<RegisterPatch> changes;

    bool same_layout(const Request& r) const {
        return layout.first == r.first && layout.rows == r.rows && layout.write_rows == r.write_rows &&
               layout.sparse == r.sparse && layout.compact == r.compact && layout.keys_only == r.keys_only &&
               layout.paired_heads == r.paired_heads && layout.kv_readers == r.kv_readers &&
               layout.compact_layers == r.compact_layers && layout.history_only == r.history_only &&
               layout.kv == r.kv;
    }
    bool direct() const { return !layout.compact && layout.kv.empty(); }
    size_t rotations_per_row() const { return layout.keys_only ? 3 : (layout.sparse ? 4 : 2); }
    static uint32_t pooled(uint32_t token) { return token & ~uint32_t(3); }

    bool valid_counts() const {
        if (layout.history_only) {
            const size_t inserts = layout.compact ? 0 : 1;
            return layout.first == 40 && layout.sparse && layout.rows == 1 && rotations.size() == 2 &&
                   writes_k.size() == inserts && writes_v.size() == inserts && reads.empty();
        }
        if (layout.compact) {
            if (!layout.sparse) return rotations.size() == 2;
            return layout.compact_layers > 0 &&
                   rotations.size() == size_t(layout.compact_layers) * layout.rows * 4;
        }
        const size_t layers = layout.kv.size() / 2;
        const size_t slots = layers * layout.rows;
        return reads.size() == layers && writes_k.size() == slots && writes_v.size() == slots &&
               rotations.size() == slots * rotations_per_row();
    }

    void rotate(size_t slot, uint32_t offset) { changes.push_back({rotations[slot], 8, offset, 4}); }
    void write_at(size_t slot, uint32_t offset) {
        changes.push_back({writes_k[slot], 0, offset, 4});
        changes.push_back({writes_v[slot], 0, offset, 4});
    }
    void patch_attention(size_t op, uint32_t start) {
        constexpr uint32_t page_width = 16;
        const uint32_t length = start + layout.rows * layout.write_rows;
        const auto pages = [](uint32_t rows) { return (rows + page_width - 1) / page_width; };
        // Rows are independent Q heads, not new tokens. KV inserts still advance once.
        const uint32_t prefix = layout.paired_heads ? length - 16 / layout.kv_readers : start;
        const uint32_t current = pages(length);
        changes.push_back({op, 0, length, 4});
        changes.push_back({op, 4, current | (pages(prefix) << 16), 4});
        changes.push_back({op, 16, prefix, 4});
        const uint32_t shape = (current << 16) | page_width;
        for (uint32_t reg : {28u, 30u}) changes.push_back({op, reg, shape, 4});
    }
};
