private:
    struct PromptIndex {
        static constexpr int query_tile = 32;
        static constexpr int selections = 512;
        static constexpr int lanes = 16;
        static constexpr int key_width = 128;
        static constexpr int heads = 4;
        static constexpr int tokens_per_group = 4;

        int rows, stripe, headers, id_offset;
        bool exchange;

        PromptIndex(int n, int end_token, bool direct)
            : rows(n), stripe(selections), headers(n / query_tile * lanes),
              id_offset(headers + (lanes + 1) * lanes), exchange(direct) {
            // A group contains four consecutive tokens. Each rank owns a whole
            // power-of-two stripe so that the score BMM uses 128-column tiles.
            while (end_token > tokens_per_group * tp * stripe) stripe *= 2;
        }

        void prepare(at::Tensor& tensor, const at::TensorOptions& options, int start) const {
            if (!tensor.defined()) {
                tensor = at::zeros({id_offset + tp * stripe}, options);
                auto* masks = tensor.data_ptr<c10::Half>() + headers;
                for (int count = 0; count <= lanes; ++count) {
                    auto* line = masks + lanes * count;
                    std::fill(line, line + count, c10::Half(0.f));
                    std::fill(line + count, line + lanes, c10::Half(-65504.f));
                }
                auto* ids = static_cast<uint16_t*>(tensor.data_ptr()) + id_offset;
                for (int index = 0; index < tp * stripe; ++index) ids[index] = index;
                rpu_ddr_flush_force_sized(tensor.data_ptr(), tensor.nbytes());
            }
            auto* header = static_cast<int32_t*>(tensor.data_ptr());
            for (int row = 0; row < rows; row += query_tile, header += lanes / 2) {
                header[0] = stripe;
                header[1] = start + row;
            }
            rpu_ddr_flush_force_sized(tensor.data_ptr(), headers * sizeof(uint16_t));
        }
    };

    static at::Tensor sorted_prompt_groups(const at::Tensor& packed, const at::TensorOptions& host,
                                          int rows, int start) {
        constexpr int keep = PromptIndex::selections;
        rpu_ddr_flush_force_sized(packed.data_ptr(), packed.nbytes());
#ifdef __aarch64__
        __asm__ volatile("dsb sy" ::: "memory");
#endif
        auto result = at::empty({rows, keep}, host.dtype(at::kInt));
        const auto* selected = static_cast<const uint16_t*>(packed.data_ptr());
        auto* result_ids = result.data_ptr<int32_t>();
        at::parallel_for(0, rows, 8, [&](int64_t first, int64_t end) {
            // The high ten bits identify a word holding 64 group IDs. Track
            // occupied words separately to skip empty stretches of long history.
            std::array<uint64_t, 1024> groups{};
            for (auto row = first; row < end; ++row) {
                std::array<uint64_t, 16> words{};
                const int available = (start + row + 1) / 4;
                const auto* source = selected + row * keep;
                for (int k = 0; k < keep; ++k) {
                    const unsigned id = source[k];
                    TORCH_CHECK(id < static_cast<unsigned>(available), "future Qwen4 prompt group");
                    const unsigned word = id / 64;
                    groups[word] |= uint64_t{1} << (id % 64);
                    words[word / 64] |= uint64_t{1} << (word % 64);
                }
                auto* output = result_ids + row * keep;
                auto* next = output;
                for (int page = 0; page * 4096 < available; ++page) {
                    for (auto occupied = words[page]; occupied; occupied &= occupied - 1) {
                        const int word = page * 64 + __builtin_ctzll(occupied);
                        for (auto ids = groups[word]; ids; ids &= ids - 1)
                            *next++ = 64 * word + __builtin_ctzll(ids);
                        groups[word] = 0;
                    }
                }
                TORCH_CHECK(next == output + keep, "duplicate Qwen4 prompt group");
            }
        });
        return result;
    }

    template<class Allocate>
    static void record_prompt_index(const PromptIndex& p, Buffers& slot, uint32_t queries,
                                    Allocate alloc) {
        constexpr int tile = PromptIndex::query_tile, keep = PromptIndex::selections;
        constexpr int width = PromptIndex::key_width, heads = PromptIndex::heads;
        constexpr int rank_rows = tile / tp;
        const auto keys = alloc(p.stripe * width);
        const auto metadata = alloc(p.id_offset);
        const auto stripe_ids = alloc(p.stripe);
        const auto row_ids = alloc(tile * p.stripe);
        rpu_launch_ddr_scatter_spm_dma_mutable(&slot.live[0], 0, p.stripe * width,
                                               2 * p.stripe * width, keys, tp);
        rpu_launch_ddr_broadcast_spm_dma(slot.mask, 0, p.id_offset, metadata, tp);
        rpu_launch_ddr_scatter_spm_dma(slot.mask, p.id_offset, p.stripe,
                                       2 * p.stripe, stripe_ids, tp);
        rpu_launch_tile_spm_kernel(stripe_ids, row_ids, 1, 1, p.stripe, tile, 1, 1, tp);

        const auto scores = alloc(tile * p.stripe);
        const auto best_scores = alloc(tile * keep), best_ids = alloc(tile * keep);
        const auto sort_keys = alloc(tile * 2 * keep), sort_values = alloc(tile * 2 * keep);
        for (int row = 0; row < p.rows; row += tile) {
            SpmAllocator::ScopedTemporary tile_storage;
            {
                SpmAllocator::ScopedTemporary dot_storage;
                const auto dots = alloc(tile * heads * p.stripe);
                rpu_launch_bmm_spm_kernel(queries + 2 * row * heads * width, keys, dots,
                                          tile * heads, p.stripe, width, 1, tp, BmmMode::RowByRow);
                qwen4::launch_local("qwen4_qsa_mask_group_scores", tile * p.stripe / 256,
                                    {dots, scores, metadata + row, metadata + 2 * p.headers});
            }
            rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(scores, row_ids, best_scores, best_ids,
                                                          sort_keys, sort_values, tile, p.stripe,
                                                          keep, true, tp);
            const auto union_scores = alloc(tile * keep), union_ids = alloc(tile * keep);
            if (p.exchange) {
                graph_dma::emit_barrier(0, 0);
                qwen4::launch_local("qwen4_qsa_gather_ranked_groups", tile * keep / 256,
                                    {best_scores, best_ids, union_scores, union_ids});
                graph_dma::emit_barrier(0, 0);
            } else {
                const auto all = alloc(tp * tile * keep);
                auto receive = [&](uint32_t source, uint32_t dest) {
                    gather(source, all, keep, tile);
                    rpu_launch_spm_local_shard_copy_kernel(all, tile * keep, 2 * tile * keep, dest, tp);
                };
                receive(best_scores, union_scores);
                receive(best_ids, union_ids);
            }
            rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(union_scores, union_ids, best_scores, best_ids,
                                                          0, 0, rank_rows, tp * keep, keep, true, tp);
            rpu_launch_spm_scatter_ddr_dma(best_ids, slot.y, row * keep, rank_rows * keep,
                                           2 * rank_rows * keep, tp);
        }
    }

public:
    at::Tensor prompt_groups(const at::Tensor& queries, const at::Tensor& fresh,
                             at::Tensor pool, int64_t pos) {
        std::lock_guard<std::mutex> lock(mu_);
        const int n = queries.size(0);
        TORCH_CHECK(!RpuKernelGraph::has_active() && !index_weights_.empty() &&
                    (n == T || n == 2 * T) && pos >= 2048 && pos <= 262144 - n && pos % 4 == 0 &&
                    queries.device().is_cpu() && queries.scalar_type() == at::kFloat &&
                    queries.sizes() == at::IntArrayRef({n, 512}) && fresh.device().is_cpu() &&
                    fresh.scalar_type() == at::kHalf && fresh.is_contiguous() &&
                    fresh.sizes() == at::IntArrayRef({n / 4, 128}), "invalid Qwen4 prompt query or pooled key");
        check_weight(pool, expert_ids_.device(), at::kHalf);
        constexpr bool direct = true;
        const PromptIndex shape(n, pos + n, direct);
        TORCH_CHECK(pool.dim() == 2 && pool.size(1) == PromptIndex::key_width &&
                    pool.storage_offset() == 0 && pool.size(0) >= tp * shape.stripe &&
                    pool.size(0) <= 65536, "invalid Qwen4 prompt index arena");

        GraphSignature signature;
        signature.op_id = 19;
        signature.op_id_str = "qwen4.prompt_groups";
        signature.shapes = {n, shape.stripe, tp, shape.exchange};
        auto& slot = buffers(signature, expert_ids_, n, 512, n * PromptIndex::selections, false);
        shape.prepare(slot.mask, expert_ids_.options(), pos);
        auto* append = pool.data_ptr<c10::Half>() + (pos / 4) * PromptIndex::key_width;
        std::memcpy(append, fresh.data_ptr(), fresh.nbytes());
        rpu_ddr_flush_force_sized(append, fresh.nbytes());
        slot.live[0] = devaddr(pool);
        slot.publish(queries);
        const StackReplay::Request request{0, 0, {}, false};
        execute(signature, slot, [&](uint32_t q, auto alloc) {
            record_prompt_index(shape, slot, q, alloc);
        }, &request, 0, true);
        return sorted_prompt_groups(slot.y, queries.options(), n, pos);
    }
