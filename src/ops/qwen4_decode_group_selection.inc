// An index entry represents four consecutive keys. Blocks beyond the
// committed prefix cannot compete for the 512 slots. Partial tails remain
// visible independently of the block ranking.
public:
    void install_selection(const std::vector<at::Tensor>& norms, const at::Tensor& ids) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t heads = index_head_count();
        TORCH_CHECK(!RpuKernelGraph::has_active() && index_norms_.empty() && norms.size() == heads &&
                    (index_weights_.size() == heads || index_weights_.size() == heads * 2), "invalid QSA owner");
        for (const auto& scale : norms)
            check_layout(scale, expert_ids_.device(), at::kHalf, {2 * index_width}, "invalid QSA index scales");
        check_layout(ids, expert_ids_.device(), at::kHalf, {pool_size}, "invalid QSA block IDs");
        // Bind the optional route once, using the same REF as the rest of
        // the stack. An older REF keeps the existing full-payload sort.
        auto& kernels = KernelCache::instance();
        constexpr auto program = "qwen4_qsa_top512_m1";
        if (rpu_graph_program_contracts::audited_contracts(kernels.active_oplib_sha256(), program)) {
            TORCH_CHECK(kernels.get_kernel(program), "Qwen4 QSA Top512 missing from its audited REF");
            // Add an exponent tag so ID 0..2047 are always normal FP16 values.
            // qwen4_qsa_unmask_token_groups consumes the low 11 bits.
            m1_block_ids_ = at::empty_like(ids);
            auto* table = m1_block_ids_.data_ptr<c10::Half>();
            for (int id = 0; id < pool_size; ++id)
                table[id].x = static_cast<uint16_t>(0x3800 | id);
            rpu_ddr_flush_force_sized(table, m1_block_ids_.nbytes());
        }
        index_norms_ = norms;
        block_ids_ = ids;
    }

private:
    static constexpr int index_width = 128;
    size_t index_head_count() const {
        return target_layers / attention_period + (stack_.size() == target_layers + 1);
    }

    template<class Alloc>
    uint32_t append_index_row(uint32_t input, int layer, int pos, uint64_t* bindings,
                              Alloc allocate, bool history_only, bool fixed_weights,
                              const uint64_t* replacement = nullptr, bool pool_q = false,
                              uint32_t kept_scale = 0, bool load_scale = false) {
        const auto projection = allocate((history_only ? 1 : 5) * index_width);
        const auto scales = kept_scale ? kept_scale : allocate(2 * index_width);
        const auto query = history_only ? 0u : allocate(16 * index_width);
        if (!kept_scale || load_scale) {
            if (fixed_weights)
                rpu_launch_ddr_broadcast_spm_dma(index_norms_[layer / 4], 0, 2 * index_width, scales, tp);
            else
                rpu_launch_ddr_broadcast_spm_dma_mutable(bindings + 5, 0, 2 * index_width, scales, tp);
        }
        index_projection(input, projection, 1, layer, history_only, allocate);
        if (!history_only && !pool_q) rpu_launch_fill_spm_kernel(query, 16 * index_width, c10::Half(0.f), tp);
        advance_index(projection, scales, query, pos, bindings, allocate, replacement, pool_q);
        return query;
    }

    static constexpr int pool_size = 2048;
    static constexpr int context = 4 * pool_size;

    template<class Alloc>
    void index_projection(uint32_t input, uint32_t output, int rows, int layer, bool keys_only, Alloc allocate) {
        SpmAllocator::ScopedTemporary scratch;
        const int required = keys_only ? 128 : 640;
        const bool use_packed_columns = !index_history_.empty();
        const auto& table = keys_only && use_packed_columns ? index_history_ : index_weights_;
        const auto matrix = layer / 4;
        const int projected = use_packed_columns ? required : 1024;
        const auto local = allocate(rows * projected/tp);
        const auto joined = use_packed_columns ? output : allocate(rows * projected);
        decode_projection(input, table[matrix], local, rows, projected, hidden,
                          table.size() < 20 ? nullptr : &table, 2*matrix);
        gather(local, joined, projected/tp, rows);
        if (use_packed_columns) return;
        const int first_column = keys_only ? 512 : 0;
        rpu_launch_slice_spm_kernel(joined, output, {rows,projected}, {rows,required}, {0,first_column}, tp, true);
    }

    void publish_bias(Buffers& b, int length, int rows = 1) {
        const int stride = pool_size + context;
        const int entries = rows * stride;
        const int max_pages = context / 16;
        const int table_words = rows > 1 ? rows * max_pages : 0;
        if (!b.mask.defined())
            b.mask = at::empty({entries + table_words * 2}, expert_ids_.options());
        auto* mask = b.mask.data_ptr<c10::Half>();
        // A private graph slot holds the read-only DDR source. Only the
        // SPM copy is unmasked by the ten attention layers. A contiguous
        // step changes a single four-key group and at most one pool bit.
        const int previous = b.paged_bias_length;
        b.paged_bias_length = 0;
        if (rows == 1 && previous > 0 && previous + 1 == length && length <= context &&
            g_rpu_ddr_flush_force_enabled) {
            constexpr int line = 64 / sizeof(c10::Half);
            const auto publish = [&](int index) {
                rpu_ddr_flush_force_sized(mask + (index / line) * line, line * sizeof(c10::Half));
            };
            const int tail = pool_size + previous;
            if (length % 4) {
                mask[tail] = c10::Half(0.f);
            } else {
                std::fill_n(mask + tail - 3, 4, c10::Half(-65504.f));
                mask[previous / 4] = c10::Half(0.f);
                publish(previous / 4);
            }
            publish(tail);
            b.paged_bias_length = length;
            return;
        }
        if (table_words) {
            auto* pages = reinterpret_cast<int32_t*>(mask + entries);
            const int live_pages = (length + rows + 14) / 16;
            for (int row = 0; row < rows; ++row)
                for (int page = 0; page < live_pages; ++page)
                    pages[row * live_pages + page] = row * max_pages + page;
            std::fill(pages + rows * live_pages, pages + table_words, 0);
        }
        for (int row = 0; row < rows; ++row) {
            auto* bias = mask + row * stride;
            const int visible = length + row;
            const int full_groups = visible / 4;
            std::fill_n(bias, full_groups, c10::Half(0.f));
            std::fill(bias + full_groups, bias + stride, c10::Half(-65504.f));
            std::fill(bias + pool_size + full_groups * 4, bias + pool_size + visible, c10::Half(0.f));
        }
        rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
        if (rows == 1 && g_rpu_ddr_flush_force_enabled) b.paged_bias_length = length;
    }

    // Advance raw and pooled history in row order. A later query may
    // finish a group, but the earlier row's bias still masks that group.
    template<class Alloc>
    void advance_index(uint32_t raw, uint32_t scales, uint32_t q, int pos,
                       uint64_t* live, Alloc alloc, const uint64_t* replacement = nullptr,
                       bool pool_q = false) {
        SpmAllocator::ScopedTemporary scratch;
        const auto pooled = alloc(4 * index_width);
        const auto key = raw + (q ? 4 * index_width * sizeof(c10::Half) : 0);
        rpu_launch_spm_copy_ddr_dma_mutable(key, live + 6, 0, index_width);
        rpu_launch_ddr_broadcast_spm_dma_mutable(live + 7, 0, 4 * index_width, pooled, tp);
        if (pool_q) {
            // Five CTAs normalize the four query rows and the pooled key.
            // The other twelve BMM rows are zeroed by the query CTAs.
            static_assert(tp == 8 && index_width == 128);
            TORCH_CHECK(q && ((raw | pooled | scales | q) & 31u) == 0);
            qwen4::launch_local("r27_pool_q", 5, {raw, pooled, scales, q});
        } else {
            // Sum rows (0+2) and (1+3) before combining the two partials.
            for (int pairs : {2, 1}) {
                const int span = pairs * index_width;
                rpu_launch_eltwise_binary_spm_kernel(pooled, pooled + span * sizeof(c10::Half),
                                                     pooled, span, ValuOpType::ADD);
            }
            rpu_launch_eltwise_binary_scalar_spm_kernel(pooled, c10::Half(0.25f), pooled, index_width, ValuOpType::MUL, tp);
            rpu_launch_rmsnorm_spm_kernel(pooled, pooled, scales + index_width * sizeof(c10::Half),
                                          1, index_width, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
            if (q)
                rpu_launch_rmsnorm_spm_kernel(raw, q, scales, 4, index_width, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
        }
        if (q) {
            rpu_launch_partial_mrope_spm_kernel(q, q, cosine_, sine_, pos, 1, 4, index_width, 64, tp);
        }
        const int group_start = pos - (pos & 3);
        rpu_launch_partial_mrope_spm_kernel(pooled, pooled, cosine_, sine_, group_start, 1, 1, index_width, 64, tp);
        rpu_launch_spm_copy_ddr_dma_mutable(pooled, live + 8, 0, index_width);
        // Publish the same rank-zero bits to the prefetched bank before
        // scratch reuse. Both copies are ordered on stream zero.
        if (replacement)
            graph_dma::emit_mutable_dst(pooled, replacement, 0, index_width * sizeof(c10::Half), 0);
    }

    template<class Alloc>
    void select_blocks(uint32_t x, int i, int pos, uint64_t* live, uint32_t bias,
                       uint32_t ids, uint32_t additive, Alloc alloc, bool cache_only = false,
                       bool shard_index = false, bool fixed_weights = false, bool compare = false,
                       uint32_t kept_scale = 0, bool load_scale = false) {
        SpmAllocator::ScopedTemporary scratch;
        const auto query = append_index_row(x, i, pos, live, alloc, cache_only, fixed_weights,
                                            nullptr, false, kept_scale, load_scale);
        if (query) score_blocks(query, pos, live, bias, ids, additive, alloc, shard_index, compare);
    }

    template<class Alloc>
    void score_blocks(uint32_t q, int pos, uint64_t* live, uint32_t bias,
                      uint32_t ids, uint32_t additive, Alloc alloc, bool shard_index = false, bool compare = false) {
        SpmAllocator::ScopedTemporary scope;
        // Keep the sort width fixed so tied scores retain their ranks.
        const int B = pos < 5120 ? 1280 : pool_size;
        uint32_t scores;
        if (shard_index) {
            // M1 has the same query on all ranks. Each reads 256 distinct
            // groups. Pad in SPM to keep the audited 64x128 K128 BMM and
            // discard the 64 padding scores before the global sort.
            constexpr int shard = pool_size / tp;
            scores = alloc(pool_size);
            SpmAllocator::ScopedTemporary local;
            const auto partial = index_dot(q, live, 320, true, alloc, shard);
            gather(partial, scores, shard);
        } else {
            // Verification may carry a different query on each rank.
            scores = index_dot(q, live, B, false, alloc);
        }
        rpu_launch_eltwise_binary_spm_kernel(scores, bias, scores, B, ValuOpType::ADD);
        if (B < pool_size)
            rpu_launch_fill_spm_kernel(scores + 2 * B, pool_size - B, c10::Half(-65504.f), tp);
        const auto selected = alloc(pool_size), top = alloc(pool_size);
        if (shard_index && m1_block_ids_.defined()) {
            // The low 11 bits contain the original block ID.
            static_assert(pool_size == 2048 && tp == 8);
            // The table contains 0x3800 | group. Preserve these normal FP16
            // values all the way through the sort, including score ties.
            if (compare)
                tagged_sort27(pool_size, scores, ids, top, selected, true);
            else
                rpu_launch_qwen4_qsa_top512_m1_spm_kernel(scores, ids, top, selected);
        } else {
            rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(
                scores, ids, top, selected, 0, 0, 1, pool_size, 512, true, tp);
        }
        constexpr bool mark = true;
        if (mark) {
            const auto causal_tail = bias + 2 * pool_size;
            rpu_launch_eltwise_binary_spm_kernel(causal_tail, causal_tail, additive, context, ValuOpType::MAX);
            const bool packed = shard_index && ((selected | additive) & 31u) == 0 &&
                !RpuKernelGraph::active().kernel_register_census_active() &&
                rpu_graph_program_contracts::audited_contracts(
                    KernelCache::instance().active_oplib_sha256(), "qwen4_qsa_unmask_m1");
            if (packed)
                qwen4::launch_local("qwen4_qsa_unmask_m1", 32, {selected, additive});
            else
                qwen4::launch_local("qwen4_qsa_unmask_token_groups", 128, {selected, additive});
            return;
        }
        const auto marks = alloc(pool_size * 16), set = alloc(512 * 16);
        rpu_launch_fill_spm_kernel(marks, pool_size * 16, c10::Half(0.f), tp);
        rpu_launch_fill_spm_kernel(set, 512 * 16, c10::Half(65504.f), tp);
        rpu_launch_scatternd_add_u16_fp16_spm_kernel(marks, selected, set, pool_size, 512, 16, tp);
        rpu_launch_slice_spm_kernel(marks, additive, {pool_size,16}, {pool_size,4}, {0,0}, tp, true);
        rpu_launch_eltwise_binary_spm_kernel(
            additive, bias + 2 * pool_size, additive, context, ValuOpType::ADD);
    }

    // Early reads include the stale row. The previous join finishes
    // before the next index projection. advance_index then overwrites
    // exactly that row in DDR and in the staged SPM copy before BMM.
    struct IndexRead27 {
        static constexpr int bytes = index_width * sizeof(c10::Half);
        uint32_t bank;
        const uint64_t* next;
        int width, lanes;
        bool prior;
        const uint64_t* replacement;
        uint32_t next_bank = 0;
        bool weighted = false;

        static uint64_t destination(uint32_t start, int width, int pos) {
            const auto base = SPM_ALLOC.addr(0, 0);
            TORCH_CHECK(start >= base && (start-base)%32 == 0 && width > 0 && width <= 8192 &&
                        start-base + width * bytes <= SpmAllocator::SPM_USABLE &&
                        pos >= 0 && pos / 4 < tp * width);
            const int row = pos / 4;
            return SPM_ALLOC.addr(row / width, start-base + (row % width) * bytes);
        }

        void copy(const uint64_t* pool, int row, int n, int ch) const {
            const auto base = SPM_ALLOC.addr(0, 0);
            const auto target = next_bank ? next_bank : bank;
            TORCH_CHECK(pool && target >= base && (target - base) % 32 == 0 &&
                        target - base + width * bytes <= SpmAllocator::SPM_USABLE &&
                        row >= 0 && row < tp * width && n > 0 && row % width + n <= width);
            graph_dma::emit_mutable_src(pool, row * bytes,
                SPM_ALLOC.addr(row / width, target - base + (row % width) * bytes),
                n * bytes, ch);
        }

        void start() const {
            static_assert(tp == 8 && bytes == 256);
            TORCH_CHECK(width > 0 && width % 128 == 0 && (lanes == 4 || lanes == 7));
            // The fourth lane has the lowest latency for these three
            // shapes. Keep two spans per lane and account for every row.
            const int outer = width == 2176 ? 2408 : width == 4352 ? 4816 :
                              width == 8192 ? 9136 : 0;
            TORCH_CHECK(!weighted || (outer && lanes == 7));
            const int center = tp * width - 6 * outer;
            int row = 0;
            for (int ch = 1; ch <= lanes; ++ch) {
                graph_dma::emit_barrier(2 * ch, 0);
                const int end = weighted ? row + (ch == 4 ? center : outer)
                                         : ch * tp * width / lanes;
                while (row < end) {
                    const int n = std::min(end - row, width - row % width);
                    copy(next, row, n, ch);
                    row += n;
                }
            }
        }

        void join() const {
            for (int ch = 1; ch <= lanes; ++ch) graph_dma::emit_barrier(0, 2 * ch);
        }
    };

    template<class Alloc>
    uint32_t index_dot(uint32_t q, uint64_t* live, int B, bool stripe, Alloc alloc,
                       int stripe_rows = 0, const IndexRead27* ahead = nullptr, bool products_only = false) {
        const int keys = B * index_width;
        const auto bank = ahead ? ahead->bank : alloc(keys);
        TORCH_CHECK(!ahead || (stripe && !stripe_rows && ahead->width == B));
        const auto products = alloc(16 * B);
        const auto zeros = products_only ? 0 : alloc(4 * B);
        if (ahead && ahead->prior) {
            TORCH_CHECK(ahead->replacement, "missing live Qwen4 index row");
        } else if (stripe) {
            const int loaded = stripe_rows ? stripe_rows * index_width : keys;
            TORCH_CHECK(loaded > 0 && loaded <= keys, "invalid Qwen4 index stripe");
            rpu_launch_ddr_scatter_spm_dma_mutable(live + 9, 0, loaded, loaded * sizeof(c10::Half), bank, tp);
            if (loaded < keys)
                rpu_launch_fill_spm_kernel(bank + 2 * loaded, keys - loaded, c10::Half(0.f), tp);
        } else {
            rpu_launch_ddr_broadcast_spm_dma_mutable(live + 9, 0, keys, bank, tp);
        }
        rpu_launch_bmm_spm_kernel(q, bank, products, 16, B, index_width, 1, tp, BmmMode::RowByRow);
        if (products_only) return products;
        rpu_launch_fill_spm_kernel(zeros, 4 * B, c10::Half(0.f), tp);
        rpu_launch_eltwise_binary_spm_kernel(products, zeros, products, 4 * B, ValuOpType::MAX);
        for (const int span : {2 * B, B}) {
            rpu_launch_eltwise_binary_spm_kernel(products, products + span * sizeof(c10::Half),
                                                 products, span, ValuOpType::ADD);
        }
        return products;
    }

    template<class Alloc>
    uint32_t balanced_scores(uint32_t q, uint64_t* live, int B, Alloc alloc, int width,
                             const IndexRead27* ahead) {
        static_assert(tp == 8);
        TORCH_CHECK((B == 2048 || B == 4096 || B == 8192) &&
                    width > 0 && width < B && width % 128 == 0 && width % 192 &&
                    a2_mode24_ && long23_ == 3 && graph_dma::active());
        const auto output = alloc(B);
        SpmAllocator::ScopedTemporary scratch;
        const auto src = index_dot(q, live, width, true, alloc, 0, ahead);
        const uint32_t base = SPM_ALLOC.addr(0, 0);
        TORCH_CHECK(src >= base && output >= base && ((src | output) & 31u) == 0);
        const auto src_off = src - base, dst_off = output - base;
        TORCH_CHECK(src_off + 2*width <= SpmAllocator::SPM_USABLE &&
                    dst_off + 2*B <= SpmAllocator::SPM_USABLE &&
                    (src_off + 2*width <= dst_off || dst_off + 2*B <= src_off));
        rpu_launch_fill_spm_kernel(output, B, c10::Half(0.f), tp);
        for (int c = 1; c < tp; ++c) graph_dma::emit_barrier(2*c, 0);
        for (int c = 0; c < tp; ++c) {
            // Redistribute every computed score into the original sort stripes.
            // Separate writers always target disjoint, aligned ranges.
            for (int j = 0; j < width;) {
                const int group = c * width + j;
                const int block = std::min(B - group % B, width - j);
                const auto from = SPM_ALLOC.addr(c, src_off + 2*j);
                const auto to = SPM_ALLOC.addr(group / B, dst_off + 2*(group % B));
                graph_dma::emit_fixed(from, to, 2*block, c);
                j += block;
            }
        }
        for (int c = 1; c < tp; ++c) graph_dma::emit_barrier(0, 2*c);
        return output;
    }

    // Each rank owns a contiguous stripe of the pooled index. A block
    // outside its stripe's best 512 cannot enter the global best 512.
    template<class Alloc>
    void long_selection(uint32_t u, int i, int pos, int B, uint64_t* live,
                        uint32_t plan, uint32_t ids, uint32_t bias, Alloc alloc,
                        bool fixed_weights, bool raw_top512, bool use_slots23, int index_rows,
                        const IndexRead27* ahead, bool compare, bool fold = false, bool pool_q = false,
                        uint32_t kept_scale = 0, bool load_scale = false) {
        SpmAllocator::ScopedTemporary scratch;
        const auto query = append_index_row(u, i, pos, live, alloc, false, fixed_weights,
                                            ahead && ahead->prior ? ahead->replacement : nullptr, pool_q,
                                            kept_scale, load_scale);
        rank_stripes(query, live, B, plan, ids, bias, alloc, raw_top512, use_slots23, index_rows, ahead, compare, fold);
    }

    static void tagged_sort27(int width, uint32_t input, uint32_t tags, uint32_t out,
                              uint32_t indices, bool compare) {
        TORCH_CHECK(((input | tags | out | indices) & 31u) == 0);
        const bool supplied = tags != 0;
        TORCH_CHECK(supplied ? (width == 1024 || (compare && (width == 512 || width == 2048 || width == 4096)))
                             : (width == 4096 || width == 8192));
        const char* name = supplied ? (compare ? "r27_qsa_payload" : "qwen4_qsa_top512_m1") :
                           width == 4096 ? (compare ? "r27_qsa_slots" : "r22_qsa_make_slots") :
                                           (compare ? "r27_qsa_dual" : "r23_qsa_local_tags");
        auto* sort = RpuKernelGraph::active().get_kernel_reset(name);
        TORCH_CHECK(sort);
        sort->set_regs(0, input >> 5);
        sort->set_regs(2, tags >> 5);
        sort->set_regs(4, out >> 5);
        sort->set_regs(6, indices >> 5);
        sort->set_regs(8, uint32_t(width));
        sort->set_regs(10, uint32_t(width));
        for (int j = 12; j <= 13; ++j) sort->set_regs(j, uint16_t(width / 16));
        constexpr uint16_t shape[] = {256,16,4,16,4,8,1,32};
        constexpr uint16_t order[] = {0xa92,0x892,0x3c12,0x3a12,0xfc00,512,32};
        for (int j = 0; j < 8; ++j) sort->set_regs(14+j, shape[j]);
        for (int j = 0; j < 7; ++j) sort->set_regs(25+j, order[j]);
        const uint16_t count = width == 8192 ? 2 : 1;
        sort->set_regs(64, count);
        for (int j = 65; j <= 66; ++j) sort->set_regs(j, uint16_t(1));
        auto* queue = GET_QUEUE(8);
        queue->set_broadcast_mode(true);
        queue->enqueu_kernel(*sort, {count,1,1}, qwen4::ranks(8));
    }

    template<class Alloc>
    void rank_stripes(uint32_t q, uint64_t* live, int B, uint32_t plan, uint32_t ids,
                      uint32_t bias, Alloc alloc, bool raw_top512 = false, bool use_slots23 = false,
                      int index_rows = 0, const IndexRead27* ahead = nullptr, bool compare = false,
                      bool fold = false) {
        SpmAllocator::ScopedTemporary scratch;
        constexpr int kept = 512;
        TORCH_CHECK(!index_rows || use_slots23 || raw_top512);
        uint32_t scores;
        const bool issued_early = fold && ahead && ahead->next && ahead->weighted;
        if (fold) {
            // Each owner reads four products from the producing rank, folds
            // (0+2)+(1+3) after ReLU and adds its local stripe bias. No peer writes.
            const int width = index_rows ? index_rows : B;
            TORCH_CHECK(compare && graph_dma::active() && tp == 8 && width > 0 && width <= B &&
                        width % 128 == 0 && B >= 512 && B <= 8192 && !(B & (B - 1)));
            scores = alloc(B);
            SpmAllocator::ScopedTemporary temporary;
            const auto products = index_dot(q, live, width, true, alloc, 0, ahead, true);
            TORCH_CHECK(((products | bias | scores) & 31u) == 0);
            // BMM is the last reader of the current index bank. The fold
            // uses an independent product tile. Start still orders each
            // channel after stream zero, and join remains after both sorts.
            if (issued_early) ahead->start();
            peer_read("r27_fold_pull", B / 256, {products, bias, scores},
                      uint32_t(width) | (uint32_t(__builtin_ctz(unsigned(B))) << 16));
        } else {
            scores = index_rows ? balanced_scores(q, live, B, alloc, index_rows, ahead)
                                : index_dot(q, live, B, true, alloc, 0, ahead);
            rpu_launch_eltwise_binary_spm_kernel(scores, bias, scores, B, ValuOpType::ADD);
        }
        if (ahead && ahead->next && !issued_early) ahead->start();
        const auto local_scores = alloc(kept), local_ids = alloc(kept);
        const auto sort_keys = alloc(2 * kept), sort_values = alloc(2 * kept);
        const bool joint = use_slots23 && long23_ == 3;
        if (use_slots23) {
            TORCH_CHECK((long23_ == 2 || joint) && !raw_top512 && (B == 4096 || B == 8192) &&
                        tp == 8 && gather_m1_ && !RpuKernelGraph::active().kernel_register_census_active());
            TORCH_CHECK(((scores | local_scores | local_ids | sort_keys | sort_values | plan) & 31u) == 0);
        }
        // For stripes through width 2048 the original IDs are finite FP16 bit patterns
        // (0..16383). Wider stripes carry local tags or generate positions.
        TORCH_CHECK(!compare || joint || (raw_top512 && (B == 512 || B == 1024 || B == 2048)));
        // The producer stores consecutive global IDs, in TP rank order.
        // Leave the original DDR table and DMA intact for a paired trial.
        if (joint && B == 4096) {
            tagged_sort27(B, scores, 0, local_scores, local_ids, compare);
        } else if (joint) {
            tagged_sort27(B, scores, 0, sort_keys, sort_values, compare);
            tagged_sort27(1024, sort_keys, sort_values, local_scores, local_ids, compare);
        } else if (compare) {
            tagged_sort27(B, scores, ids, local_scores, local_ids, compare);
        } else if (raw_top512)
            rpu_launch_qwen4_qsa_raw_top512_spm_kernel(scores, ids, local_scores, local_ids, B, false);
        else
            rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(
                scores, ids, local_scores, local_ids, sort_keys, sort_values, 1, B, kept, true, tp);
        // Candidates from every rank must be present before the global ranking.
        const int combined = tp * kept;
        const auto all_scores = alloc(combined), all_ids = alloc(combined);
        gather(local_scores, all_scores, kept);
        gather(local_ids, all_ids, kept);
        if (use_slots23) {
            TORCH_CHECK((all_ids & 31u) == 0);
            tagged_sort27(combined, all_scores, 0, local_scores, local_ids, compare);
            if (joint) {
                qwen4::launch_local("r23_qsa_restore_groups", 32,
                                    {local_ids, all_ids, plan + 64}, B == 4096 ? 3 : 4);
            } else {
                qwen4::launch_local("r22_qsa_lookup_slots", 32, {local_ids, all_ids, plan + 64});
            }
            if (ahead && ahead->next) ahead->join();
            return;
        }
        if (compare)
            tagged_sort27(combined, all_scores, all_ids, local_scores, plan + 64, compare);
        else if (raw_top512)
            rpu_launch_qwen4_qsa_raw_top512_spm_kernel(all_scores, all_ids, local_scores, plan + 64, B, true);
        else
            rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(
                all_scores, all_ids, local_scores, plan + 64, 0, 0, 1, combined, kept, true, tp);
        if (ahead && ahead->next) ahead->join();
    }
