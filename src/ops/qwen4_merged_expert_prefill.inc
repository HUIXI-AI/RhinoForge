// Merge only independent expert rows. The recurrent sub-blocks still advance
// one bank in causal order, each consuming the output of the preceding one.
private:
    struct MergeShape {
        static constexpr int block_rows = 2 * T;
        static constexpr int block_slots = block_rows * routes;
        int blocks, tokens, assignments, window;
        explicit MergeShape(int count) : blocks(count), tokens(count * block_rows),
            assignments(count * block_slots), window(count == 4 ? block_slots / 2 : count == 3 ? 768 : block_slots) {}
    };
    struct MergeMap {
        uint32_t token_ids, inverse, gates, counts, offsets;
    };

    template<class Alloc>
    void merge_schedule(uint32_t input, uint32_t joint, const StackLayer& layer,
                        const MergeShape& m, const MergeMap& out, Alloc alloc) {
        SpmAllocator::ScopedTemporary temps;
        const auto expert_ids = alloc(m.block_rows * experts), lane_logits = alloc(m.tokens * 32);
        const auto logits = alloc(m.tokens * experts), probs = alloc(m.tokens * experts);
        const auto top = alloc(m.tokens * 16), selected = alloc(m.tokens * 16);
        const auto sorted_ids = alloc(m.assignments), within = alloc(m.assignments);
        constexpr int bins = 8192;
        const auto hist = alloc(m.blocks * bins), block_counts = alloc(m.blocks * experts);
        const auto sums = alloc(16), total = alloc(16);
        rpu_launch_ddr_broadcast_spm_dma(chunk_ids_, 0, m.block_rows * experts, expert_ids, tp);
        rpu_launch_fill_spm_kernel(hist, m.blocks * bins, c10::Half(0.f), tp);
        moe_select(input, layer, expert_ids, joint, lane_logits, logits, probs, top, selected, m.tokens, alloc);
        for (int block = 0; block < m.blocks; ++block) {
            const uint32_t slot_offset = 2 * block * m.block_slots;
            const auto histogram = hist + 2 * block * bins;
            qwen4::launch_local("qwen4_moe_stripe_histogram", 2, {selected + slot_offset, histogram, within + slot_offset});
            qwen4::launch_local("qwen4_moe_prefix_scan", 16, {histogram, histogram, block_counts + 2 * block * experts}, experts);
            qwen4::launch_local("qwen4_moe_order_token_routes", m.block_slots / 16, {selected + slot_offset, sorted_ids + slot_offset});
        }
        rpu_launch_moe_topk_prob_norm_fp16_spm_kernel(probs, top, probs, m.tokens, experts, routes, tp);
        qwen4::launch_local("qwen4_moe_scan_block_counts", 16, {block_counts, out.counts}, m.blocks);
        qwen4::launch_local("qwen4_moe_prefix_scan", 1, {out.counts, out.offsets, sums}, 16);
        qwen4::launch_local("qwen4_moe_prefix_scan", 1, {sums, out.offsets + 2 * experts, total}, 1);
        qwen4::launch_local("qwen4_moe_scatter_merged_routes", m.assignments / 16,
                            {sorted_ids, within, hist, block_counts, out.offsets, probs, out.token_ids, out.inverse, out.gates});
    }

    template<class Alloc>
    void merge_experts(uint32_t input, const StackLayer& layer, int blocks, Alloc alloc) {
        SpmAllocator::ScopedTemporary lifetime;
        const MergeShape shape(blocks);
        const auto sum = alloc(shape.tokens * hidden), joint = alloc(shape.tokens * 48);
        {
            SpmAllocator::ScopedTemporary routed_scratch;
            const MergeMap map{alloc(2 * shape.assignments), alloc(shape.assignments), alloc(shape.assignments),
                               alloc(experts), alloc(experts + 16)};
            merge_schedule(input, joint, layer, shape, map, alloc);
            const int windows = shape.assignments / shape.window;
            const auto runs = alloc(windows * shape.tokens);
            rpu_launch_fill_spm_kernel(runs, windows * shape.tokens, c10::Half(0.f), tp);
            qwen4::launch_local("qwen4_moe_find_tile_runs", shape.tokens / 16, {map.inverse, runs}, shape.window);
            const auto expanded = alloc(shape.window * hidden), fused = alloc(shape.window * 128);
            const auto product = alloc(shape.window * 64), counts = alloc(experts);
            const auto& packed = layer.experts_w;
            for (int window = 0; window < windows; ++window) {
                const uint32_t first = window * shape.window;
                const uint32_t span = uint32_t(shape.window) << 16 | first;
                qwen4::launch_local("qwen4_moe_clip_expert_counts", experts / 16, {map.offsets, map.counts, counts}, span);
                rpu_launch_gather_fp16_spm_kernel(input, map.token_ids + 4 * first, expanded,
                                                  shape.tokens, hidden, 0, shape.window, tp);
                grouped_expert_mlp(packed, counts, shape.window, expanded, fused, product);
                const auto range = runs + 2 * window * shape.tokens;
                qwen4::launch_local("qwen4_moe_reduce_tile_rows", shape.tokens,
                                    {expanded, map.inverse, map.gates, sum, range}, first);
            }
        }
        const auto shared = alloc(2 * shape.block_rows * hidden);
        for (int row = 0; row < shape.tokens; row += 2 * shape.block_rows) {
            const int count = std::min(2 * shape.block_rows, shape.tokens - row);
            const int offset = 2 * row * hidden;
            moe_shared(input + offset, layer, joint + 2 * row * 48, shared, count, alloc);
            rpu_launch_all_reduce_sum_residual_kernel(sum + offset, shared, input + offset, count, hidden, tp, tp);
        }
    }

public:
    // Start with the PLE output, or finish the MoE after an attention
    // residual. Reuse the graph for the subsequent recurrent layers.
    std::vector<at::Tensor> merged_window(const std::vector<at::Tensor>& inputs, int64_t first,
                                          const std::vector<at::Tensor>& state) {
        std::lock_guard<std::mutex> lock(mu_);
        constexpr int rows = MergeShape::block_rows, streams = 4;
        constexpr int width = streams * hidden, elements = rows * width, stripe = elements / tp;
        const bool initial = first == 1;
        const bool attention = first >= 3 && first < 40 && first % 4 == 3;
        const int n = static_cast<int>(inputs.size());
        TORCH_CHECK(!RpuKernelGraph::has_active() && chunk_ids_.defined() && qwen4::vector_enabled()
                    && stack_.size() >= 40 && (initial || attention) && n >= 2 && n <= 4
                    && !stack_[first].shared.empty() && stack_[first].after.size() == 6
                    && state.size() == (initial ? 2u : first == 39 ? 0u : 3u),
                    "invalid Qwen4 merged prefill window");
        const int recurrent_start = initial ? 0 : 1;
        const int layers = recurrent_start + static_cast<int>(state.size());
        for (const auto& block : inputs) {
            check_weight(block, expert_ids_.device(), at::kHalf);
            TORCH_CHECK(block.storage_offset() == 0 && block.sizes() == at::IntArrayRef({rows,width}),
                        "expected contiguous Qwen4 residual blocks");
        }

        auto banks = prefill_outputs(state);
        GraphSignature signature;
        signature.op_id = 25;
        signature.op_id_str = "qwen4.merged_window";
        signature.shapes = {n,layers,tp};
        key_experts(signature, first, layers);
        key_boundaries(signature,first);
        auto& graph = buffers(signature, expert_ids_, 1, 16, 16, false);
        std::vector<at::Tensor> output;
        output.reserve(n + state.size());
        auto bindings = [&](int layer, int block) { return graph.bindings[layer * n + block].data(); };
        for (int block = 0; block < n; ++block) {
            auto& dest = output.emplace_back(at::empty_like(inputs[block]));
            rpu_ddr_flush(dest.data_ptr());
            auto* io = bindings(0,block);
            io[5] = devaddr(inputs[block]);
            io[6] = devaddr(dest);
            for (int stage = 0; stage < layers; ++stage) {
                const auto& layer = stack_[first + stage];
                auto* row = bindings(stage,block);
                row[4] = devaddr(layer.after[0]);
                if (stage < recurrent_start) continue;
                const int bank = stage - recurrent_start;
                const auto& dest_state = banks[bank + 1];
                row[0] = devaddr(block == 0 ? state[bank] : dest_state);
                row[1] = devaddr(layer.mixer[3]);
                row[2] = devaddr(dest_state);
                row[3] = devaddr(layer.before[0]);
            }
        }

        const StackReplay::Request replay{first,0,{},false};
        execute(signature, graph, [&](uint32_t, auto allocate) {
            const auto hidden_rows = allocate(n * rows * hidden);
            const auto alphas = allocate(n * rows * streams);
            const auto shards = allocate(n * stripe);
            auto block_address = [](uint32_t base, int block, int span) {
                return base + block * span * sizeof(c10::Half);
            };
            for (int stage = 0; stage < layers; ++stage) {
                const int index = first + stage;
                const auto& layer = stack_[index];
                for (int block = 0; block < n; ++block) {
                    SpmAllocator::ScopedTemporary local;
                    const auto full = allocate(elements);
                    const uint32_t shard = block_address(shards,block,stripe);
                    const uint32_t x = block_address(hidden_rows,block,rows * hidden);
                    const uint32_t a = block_address(alphas,block,rows * streams);
                    auto* args = bindings(stage,block);
                    if (stage) gather(shard, full, stripe);
                    else rpu_launch_ddr_broadcast_spm_dma_mutable(args+5, 0, elements, full, tp);
                    if (stage >= recurrent_start) {
                        SpmAllocator::ScopedTemporary carry;
                        auto product = allocate(rows * hidden);
                        recurrent_block(full, x, product, a, index, args, rows, allocate, 0,block*rows);
                    }
                    rpu_launch_spm_local_shard_copy_kernel(full, stripe, sizeof(c10::Half) * stripe, shard, tp);
                    chunk_hc(full, layer.after, x, a, args+4, allocate, rows);
                }
                merge_experts(hidden_rows, layer, n, allocate);
                for (int block = 0; block < n; ++block) {
                    const uint32_t shard = block_address(shards,block,stripe);
                    const uint32_t x = block_address(hidden_rows,block,rows * hidden);
                    const uint32_t a = block_address(alphas,block,rows * streams);
                    qwen4::launch_local("qwen4_hc_add_sharded_rows", rows/tp, {shard,x,a});
                    if (stage == layers-1)
                        rpu_launch_spm_scatter_ddr_dma_mutable(shard, bindings(0,block)+6, 0,
                                                              stripe, sizeof(c10::Half) * stripe, tp);
                }
            }
        }, &replay, 0, true, false, false);
        output.insert(output.end(), std::next(banks.begin()), banks.end());
        return output;
    }
