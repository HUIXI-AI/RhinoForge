// Compact QSA history. Two distinct KV heads live in [token, head, 256]
// layout. Only selected 4-token blocks enter the per-core scratchpad.
private:
    static constexpr int picked_rows = 2064;
    static constexpr int plan_words = 16 + 512;

    static void plan_header(uint32_t* plan, uint64_t key, uint64_t value, int length, int mode) {
        TORCH_CHECK(!((key | value) & 255) && ((key | value) >> 40) == 0,
                    "compact KV requires aligned device storage");
        const std::array<uint32_t, 5> fields{
            uint32_t(key / 256), uint32_t(value / 256), uint32_t(length / 4 * 4),
            uint32_t(length % 4), uint32_t(mode)};
        std::fill(std::copy(fields.begin(), fields.end(), plan), plan + 16, 0u);
    }

    void bind_sparse(Buffers& b, const at::Tensor& kc, const at::Tensor& vc,
                     const at::Tensor& groups, int pos, int n) {
        TORCH_CHECK(pos >= 2048 && kc.sizes() == vc.sizes() && kc.dim() == 3 &&
                    kc.size(0) >= pos+n && kc.size(0) <= 262144 && kc.size(1) == 2 &&
                    kc.size(2) == 256 && groups.device().is_cpu() && groups.is_contiguous() &&
                    groups.scalar_type() == at::kInt &&
                    groups.sizes() == at::IntArrayRef({n,512}), "invalid compact Qwen4 history");
        const uint64_t key = devaddr(kc), value = devaddr(vc);
        if (!b.mask.defined()) b.mask = at::empty({n,plan_words*2}, expert_ids_.options());
        auto* plan = reinterpret_cast<uint32_t*>(b.mask.data_ptr());
        for (int row = 0; row < n; ++row) {
            uint32_t* header = plan + row * plan_words;
            const auto* chosen = groups.data_ptr<int32_t>() + row * 512;
            const int through = pos + row + 1;
            plan_header(header, key, value, through, n == 1);
            TORCH_CHECK(chosen[0] >= 0 && chosen[511] < through / 4 &&
                        std::adjacent_find(chosen, chosen + 512, std::greater_equal<int32_t>()) == chosen + 512,
                        "invalid Qwen4 compact block selection");
            std::copy_n(chosen, 512, header + 16);
        }
        rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
        b.mask_input = devaddr(b.mask);
        b.kv_write = {key + pos * 1024ull, value + pos * 1024ull};
        rpu_ddr_flush(kc.data_ptr());
        rpu_ddr_flush(vc.data_ptr());
    }

    static constexpr const char* guarded_qk = "qwen4_qsa_m1_qk_center64";
    static constexpr const char* guarded_softmax = "qwen4_qsa_m1_softmax_split";
    static constexpr const char* guarded_pv = "qwen4_qsa_m1_pv_acc32";

    // Fixed 16 x 256 queries and 512 complete four-token groups with a
    // padded causal suffix. The guarded softmax needs at least one live key.
    bool use_guarded_qsa(int rows, int active = tp) const {
        static_assert(tp == 8 && picked_rows == 2064);
        return guarded_qsa_ && rows == 1 && active == tp;
    }

    static void guarded_product(const char* name, uint32_t a, uint32_t b, uint32_t y) {
        auto* kernel = GET_KERNEL(name);
        TORCH_CHECK(kernel, "Qwen4 compact QSA product unavailable: ", name);
        const uint32_t base = SPM_ALLOC.addr(0, 0);
        TORCH_CHECK(!((a | b | y) & 31) && a >= base && b >= base && y >= base,
                    "Qwen4 compact QSA requires aligned SPM inputs and output");
        for (int j = 64; j <= 66; ++j) kernel->set_regs(j, static_cast<uint16_t>(1));
        for (int i = 0; i < tp; ++i) {
            const int reg = 4096 + i * 8;
            rpu_set_scm_u32_checked(kernel, reg, SPM_ALLOC.addr(i, a - base) >> 5, "QSA A");
            rpu_set_scm_u32_checked(kernel, reg + 2, SPM_ALLOC.addr(i, b - base) >> 5, "QSA B");
            rpu_set_scm_u32_checked(kernel, reg + 6, SPM_ALLOC.addr(i, y - base) >> 5, "QSA Y");
        }
        auto* queue = GET_QUEUE(tp);
        queue->set_broadcast_mode(true);
        queue->set_flush_icache(true);
        queue->enqueu_kernel(*kernel, {1, 1, 1}, qwen4::ranks(tp));
    }

    // Each of the 16 rows has 129 vectors, including the causal suffix.
    static void compact_softmax(uint32_t scores, uint32_t prob, int active, bool guarded) {
        TORCH_CHECK(!guarded || !((scores | prob) & 31), "unaligned Qwen4 compact softmax");
        auto* kernel = guarded ? GET_KERNEL(guarded_softmax) : GET_KERNEL(KernelId::SOFTMAX_C16_GAUTO);
        TORCH_CHECK(kernel, "Qwen4 compact softmax unavailable");
        kernel->reset_regs();
        kernel->set_regs(0, scores / 32);
        kernel->set_regs(2, prob / 32);
        constexpr uint16_t dims[] = {16,picked_rows,129,9,129,picked_rows,1};
        for (int j = 0; j < 7; ++j) kernel->set_regs(4+j, dims[j]);
        for (int j = 64; j <= 66; ++j) kernel->set_regs(j, static_cast<uint16_t>(1));
        auto* queue = GET_QUEUE(tp);
        queue->set_broadcast_mode(true);
        queue->enqueu_kernel(*kernel, {1, 1, 1}, qwen4::ranks(active));
    }

    static constexpr int kv_heads = 2, head_width = 256;
    static constexpr int compact_width = kv_heads * head_width, page_rows = 8192;
    static void select_first_replica(uint32_t source, uint32_t dest, int rows) {
        const int heads = rows * kv_heads;
        rpu_launch_slice_spm_kernel(source, dest, {heads, head_width * tp / kv_heads},
                                    {heads, head_width}, {0, 0}, tp, true);
    }

    // At m=1, gather + slice retains exactly the first rank of
    // each four-rank head. Use the same mutable row bases as before.
    // Both sources stay live through the four ordered stream-zero DMAs.
    static void append_compact27(uint64_t* write, uint32_t k, uint32_t v) {
        static_assert(tp == 8 && kv_heads == 2 && head_width == 256);
        constexpr uint32_t bytes = head_width * sizeof(c10::Half);
        const auto base = SPM_ALLOC.addr(0, 0);
        TORCH_CHECK(write && graph_dma::active());
        for (const auto input : {k, v}) {
            TORCH_CHECK(input >= base && (input - base) % 32 == 0 &&
                        input - base <= SpmAllocator::SPM_USABLE - bytes);
            graph_dma::emit_mutable_dst(input, write, 0, bytes, 0);
            graph_dma::emit_mutable_dst(SPM_ALLOC.addr(4, input - base), write, bytes, bytes, 0);
            ++write;
        }
    }

    template<class Alloc>
    static void write_compact(uint64_t* write, int n, uint32_t k, uint32_t v, Alloc alloc) {
        SpmAllocator::ScopedTemporary scratch;
        const int count = n * compact_width;
        const auto replicated = alloc(n * tp * head_width);
        const auto packed = alloc(count);
        for (const auto input : {k, v}) {
            gather(input, replicated, head_width, n);
            select_first_replica(replicated, packed, n);
            rpu_launch_spm_copy_ddr_dma_mutable(packed, write++, 0, count);
        }
    }

    static bool compact_four_cores(int n, int pos) {
        if (n != 2 || pos < page_rows || pos > 2 * page_rows - n) return false;
        return true;
    }

    // Single-token indexed TP8 only. Preserve the old Q * 1, including its
    // FP16 special-value behaviour. The peer copy fills all unused query rows.
    template<class Alloc>
    static void column_heads25(uint32_t plan, uint32_t q, uint32_t gate, uint32_t full, Alloc alloc,
                               bool four, bool direct_v) {
        static_assert(tp == 8 && picked_rows == 2064);
        // The fused reader multiplies Q by one before packing. Only the
        // last 16 bias entries are live. The 2048-row prefix always adds +0.
        const bool fuse = direct_v;
        const auto local_q = fuse ? q : alloc(512);
        const auto packed_k = alloc(528 * 256);
        const uint32_t selected_v = direct_v ? 0 : alloc(picked_rows * 256);
        const auto bias = alloc(picked_rows), query = alloc(16 * 256);
        const auto part_qk = alloc(16 * 528), scores = alloc(16 * picked_rows);
        const auto prob = alloc(16 * picked_rows), columns = alloc(picked_rows * 64);
        const auto part_pv = alloc(16 * 64), result = fuse ? 0 : alloc(16 * 256);
        if (!fuse) {
            rpu_launch_eltwise_binary_scalar_spm_kernel(q, c10::Half(1.f), local_q, 512, ValuOpType::MUL, tp);
            rpu_launch_fill_spm_kernel(bias, 2048, c10::Half(0.f), tp);
        }
        // The first barrier releases earlier users of all peer buffers.
        // Each reader fills a disjoint V row range on four sibling ranks.
        // The barrier before query packing publishes the packed columns.
        if (direct_v) {
            TORCH_CHECK(four && ((plan | packed_k | columns | bias) & 31u) == 0,
                        "Invalid Qwen4 direct V layout");
            graph_dma::emit_barrier(0, 0);
            qwen4::launch_local("r27_qsa_direct_v", 33, {plan, packed_k, columns, bias}, 4);
        } else {
            qwen4::launch_local(four ? "r26_qsa_read_four" : "r24_qsa_read_packed_k",
                                33, {plan, packed_k, selected_v, bias}, 4);
        }
        peer_read(fuse ? "r27_query" : "peer_q", 1, {local_q, query});
        rpu_launch_bmm_spm_kernel(query, packed_k, part_qk, 16, 528, 256, 1, tp, BmmMode::RowByRow);
        if (fuse) {
            peer_read("r27_scores", 9, {part_qk, bias, scores});
        } else {
            peer_read("peer_qk", 1, {part_qk, scores});
            rpu_launch_eltwise_binary_scalar_spm_kernel(
                scores, c10::Half(0.0625f), scores, 16*picked_rows, ValuOpType::MUL, tp);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                bias, scores, scores, 16, picked_rows, c10::Half(1.f), ValuOpType::ADD, false, tp);
        }
        compact_softmax(scores, prob, tp, false);
        if (!direct_v) peer_read("r24_qsa_exchange_v64", 17, {selected_v, columns});
        rpu_launch_bmm_spm_kernel(prob, columns, part_pv, 16, 64, picked_rows, 1, tp);
        if (fuse) {
            peer_read("r27_gated", 1, {part_pv, gate, full});
            return;
        }
        peer_read("peer_pv", 1, {part_pv, result});
        rpu_launch_eltwise_unary_spm_kernel(gate, gate, 512, ValuOpType::SIGMOID, false, tp);
        rpu_launch_eltwise_binary_spm_kernel(result, gate, result, 512, ValuOpType::MUL, c10::Half(1.f), tp);
        gather(result, full, 512);
    }

    template<class Alloc>
    void sparse_heads(uint64_t* write, int n, uint32_t q, uint32_t gate, uint32_t k, uint32_t v,
                      uint32_t full, uint32_t plans, Alloc alloc, bool pack_heads = false, bool columns = false,
                      bool direct_v = false) {
        SpmAllocator::ScopedTemporary scope;
        if (direct_v) {
            TORCH_CHECK(n == 1 && columns && four26_ && !pack_heads);
            append_compact27(write, k, v);
        } else {
            write_compact(write, n, k, v, alloc);
        }
        if (columns) {
            TORCH_CHECK(n == 1 && !pack_heads && !guarded_qsa_ && columns25_ && plans);
            column_heads25(plans, q, gate, full, alloc, four26_, direct_v);
            return;
        }
        const int step = n <= 2 ? n : 4;
        const int active = pack_heads ? 4 : tp;
        const bool guarded = use_guarded_qsa(n, active);
        const int local = step * 512 * tp / active;
        const auto selected_k = alloc(picked_rows * 256), selected_v = alloc(picked_rows * 256);
        const auto bias = alloc(picked_rows);
        const bool prompt = n == T || n == 2*T;
        const int groups = n / step;
        const auto query = prompt ? full : alloc(16*256);
        const auto gates = prompt ? full + 2 * groups * 4096 : alloc(local);
        const auto result = alloc(16*256);
        const auto span = prompt ? 0 : alloc(active * local);
        const auto scores = alloc(16*picked_rows), prob = alloc(16*picked_rows);
        rpu_launch_fill_spm_kernel(query, (prompt ? groups : 1) * 16*256, c10::Half(0.f), tp);
        // The output-projection buffer is unused until all attention groups finish.
        // Reuse it for the rank-local queries and gates, then join the results once.
        const auto prompt_output = q;
        if (prompt)
            peer_read("qwen4_stage_prompt_heads", groups * 8, {q, gate, query, gates});
        if (step == 1)
            rpu_launch_eltwise_binary_scalar_spm_kernel(q, c10::Half(1.f), query, local, ValuOpType::MUL, active);
        for (int row = 0; row < n; row += step) {
            // The row-major rank order puts 2, 4 or 8 adjacent query
            // heads on each core. Only the live heads enter the output.
            if (!prompt && step > 1) {
                gather(q, span, 512, step);
                rpu_launch_spm_local_shard_copy_kernel(span, local, 2*local, query, active);
                gather(gate, span, 512, step);
                rpu_launch_spm_local_shard_copy_kernel(span, local, 2*local, gates, active);
            }
            const auto plan = plans + 4 * row * plan_words;
            if (active == tp && n <= 2) {
                const unsigned copies = n == 1 ? 4 : 2;
                const int shard = 2048 / copies;
                qwen4::launch_local("qwen4_read_kv_partition", shard / 16 + 1,
                                    {plan, selected_k, selected_v, bias}, copies);
                graph_dma::emit_barrier(0, 0);
                qwen4::launch_local("qwen4_fill_kv_replicas", (2048 - shard) / 8,
                                    {selected_k, selected_v, bias}, copies);
                graph_dma::emit_barrier(0, 0);
            } else {
                const auto* pull = n == 2 || n == 4 ? "qwen4_gather_verify_kv" : "qwen4_gather_sparse_kv";
                qwen4::launch_local(pull, picked_rows / 16, {plan, selected_k, selected_v, bias},
                                    std::nullopt, active);
            }
            const int group = row / step;
            const auto query_rows = prompt ? query + 2 * group * 4096 : query;
            if (guarded) {
                // Centered QK already includes the 1/16 attention scale.
                guarded_product(guarded_qk, query_rows, selected_k, scores);
            } else {
                rpu_launch_bmm_spm_kernel(query_rows, selected_k, scores, 16, picked_rows, 256,
                                          1, active, BmmMode::RowByRow);
                rpu_launch_eltwise_binary_scalar_spm_kernel(
                    scores, c10::Half(0.0625f), scores, 16*picked_rows, ValuOpType::MUL, active);
            }
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                bias, scores, scores, 16, picked_rows, c10::Half(1.f), ValuOpType::ADD, false, active);
            compact_softmax(scores, prob, active, guarded);
            if (guarded) {
                guarded_product(guarded_pv, prob, selected_v, result);
                ++guarded_qsa_count_;
            } else {
                rpu_launch_bmm_spm_kernel(prob, selected_v, result, 16, 256, picked_rows, 1, active);
            }
            const auto scale = prompt ? gates + 2 * group * local : (step > 1 ? gates : gate);
            rpu_launch_eltwise_unary_spm_kernel(scale, scale, local, ValuOpType::SIGMOID, false, active);
            const auto gated = prompt ? prompt_output + 2 * group * local : result;
            rpu_launch_eltwise_binary_spm_kernel(result, scale, gated, local, ValuOpType::MUL, c10::Half(1.f), active);
            if (active == 4) {
                rpu_launch_all_gather_spm_kernel(result, full, 1, local, 2, active,
                                                  rpu_resolve_all_gather_schedule(local, 2));
                const auto offset = full - SPM_ALLOC.addr(0, 0);
                for (int ch=1; ch<active; ++ch) graph_dma::emit_barrier(2*ch, 0);
                for (int ch=0; ch<active; ++ch)
                    graph_dma::emit_fixed(SPM_ALLOC.addr(ch, offset), SPM_ALLOC.addr(ch+active, offset),
                                          2 * active * local, ch);
                for (int ch=1; ch<active; ++ch) graph_dma::emit_barrier(0, 2*ch);
            } else if (!prompt) {
                gather(result, full + 2*row*4096, local);
            }
            q += 2 * local;
            gate += 2 * local;
        }
        if (prompt) gather(prompt_output, full, local, groups);
    }

private:
    static bool paged_kv_shape(const at::Tensor& page) {
        return page.dim() == 7 && page.size(1) <= 512 &&
               page.sizes() == at::IntArrayRef({1,page.size(1),1,16,tp,16,16});
    }

    using PageFields = std::array<const at::Tensor*, 4>;

    void check_page_fields(const PageFields& fields, const char* pair_error, bool copy = false) const {
        TORCH_CHECK(!RpuKernelGraph::has_active() && expert_ids_.defined(),
                    copy ? "invalid Qwen4 compact copy length" : "compact KV conversion requires the installed Qwen4 stack");
        for (const auto* t : fields) {
            check_weight(*t, expert_ids_.device(), at::kHalf);
            TORCH_CHECK(t->storage_offset() == 0, copy ? "invalid Qwen4 compact copy buffer" :
                        "Qwen4 page conversion requires whole buffers");
        }
        for (int out = 2; out < 4; ++out) {
            for (int i = 0; i < out; ++i)
                TORCH_CHECK(!fields[out]->is_alias_of(*fields[i]), pair_error);
        }
        TORCH_CHECK(fields[0]->sizes() == fields[1]->sizes() && fields[2]->sizes() == fields[3]->sizes(),
                    pair_error);
    }

    static void bind_page_fields(uint64_t* slot, const PageFields& fields, int64_t first = 0) {
        for (size_t i = 0; i < fields.size(); ++i) slot[i] = devaddr(*fields[i], first * compact_width);
    }

    template<class Emit>
    void transfer_pages(const GraphSignature& key, Buffers& slot, Emit emit) {
        slot.publish(at::zeros({1,16}, at::TensorOptions().dtype(at::kFloat)));
        const StackReplay::Request replay{0, 0, {}, false};
        execute(key, slot, [&](uint32_t, auto allocate) { emit(allocate); }, &replay, 0, true);
    }

    template<class Alloc>
    static void emit_expanded_pages(uint64_t* slot, int rows, Alloc allocate) {
        constexpr int width = 256, heads = 2, copies = tp/heads;
        const int compact = rows*heads*width, physical = compact*copies;
        const auto input = allocate(compact), permuted = allocate(compact), output = allocate(physical);
        for (int field = 0; field != 2; ++field) {
            rpu_launch_ddr_scatter_spm_dma_mutable(slot+field, 0, compact, 2*compact, input, tp);
            rpu_launch_permute4d_0213_spm_kernel(input, permuted, rows, heads, 16, 16, tp);
            rpu_launch_permute4d_0213_spm_kernel(permuted, input, rows/16, 16, 32, 16, tp);
            auto source = input;
            if (field == 1) {
                rpu_launch_permute3d_spm_kernel(input, permuted, rows*heads, 16, 16, {0,2,1}, tp);
                source = permuted;
            }
            rpu_launch_tile_spm_kernel(source, output, rows*heads, 1, width, 1, copies, 1, tp);
            rpu_launch_spm_scatter_ddr_dma_mutable(output, slot+2+field, 0, physical, 2*physical, tp);
        }
    }

public:
    void clear_pages(at::Tensor keys, at::Tensor values, int64_t start) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(!RpuKernelGraph::has_active() && expert_ids_.defined(),
                    "page initialization requires the installed Qwen4 stack");
        for (auto* field : {&keys,&values}) check_weight(*field, expert_ids_.device(), at::kHalf);
        TORCH_CHECK(paged_kv_shape(keys) && values.sizes() == keys.sizes() && !keys.is_alias_of(values)
                    && !keys.storage_offset() && !values.storage_offset() && start >= 0 && start % 16 == 0
                    && start < 16*keys.size(1), "invalid Qwen4 page suffix");
        constexpr int width = 256;
        const int elements = (16*keys.size(1)-start)*width;
        GraphSignature sig;
        sig.op_id = 24;
        sig.op_id_str = "qwen4.clear_pages";
        sig.shapes = {tp,elements};
        auto& slots = buffers(sig, expert_ids_, 1, 16, 16, false);
        auto* endpoints = slots.bindings.front().data();
        const auto first = start * width * tp;
        endpoints[0] = devaddr(keys, first);
        endpoints[1] = devaddr(values, first);
        slots.publish(at::zeros({1,16},at::TensorOptions().dtype(at::kFloat)));
        const StackReplay::Request replay{0,0,{},false};
        execute(sig, slots, [&](uint32_t, auto allocate) {
            const int tile = std::min(elements, 256*1024);
            const auto zero = allocate(tile);
            rpu_launch_fill_spm_kernel(zero, tile, c10::Half(0.f), tp);
            for (auto* target : {endpoints, endpoints+1}) {
                for (int begin = 0; begin < elements; begin += tile) {
                    const int count = std::min(elements-begin, tile);
                    const auto offset = begin * sizeof(c10::Half);
                    rpu_launch_spm_scatter_ddr_dma_mutable(zero, target, offset, count,
                                                           elements * sizeof(c10::Half), tp);
                }
            }
        }, &replay, 0, true);
    }

    void expand_pages(const at::Tensor& keys, const at::Tensor& values, at::Tensor out_k, at::Tensor out_v) {
        std::lock_guard<std::mutex> lock(mu_);
        const PageFields fields{&keys, &values, &out_k, &out_v};
        check_page_fields(fields, "invalid Qwen4 KV page expansion");
        const auto rows = keys.size(0);
        TORCH_CHECK(keys.sizes() == at::IntArrayRef({rows, kv_heads, head_width}) &&
                    rows >= 128 && rows <= page_rows && rows % 128 == 0 &&
                    paged_kv_shape(out_k) && out_k.size(1) * 16 >= rows, "invalid Qwen4 KV page expansion");
        const auto key = graph_key(23, "qwen4.expand_pages", {tp, rows});
        auto& slot = buffers(key, expert_ids_, 1, 16, 16, false);
        auto* endpoints = slot.bindings.front().data();
        bind_page_fields(endpoints, fields);
        transfer_pages(key, slot, [&](auto allocate) { emit_expanded_pages(endpoints, rows / tp, allocate); });
    }

    // Convert 512 full pages once at the dense/compact boundary. Each rank
    // handles 1024 positions, selecting replica 0 of each logical KV head.
    void compact_pages(const at::Tensor& k, const at::Tensor& v, at::Tensor nk, at::Tensor nv) {
        std::lock_guard<std::mutex> lock(mu_);
        const PageFields fields{&k, &v, &nk, &nv};
        check_page_fields(fields, "invalid Qwen4 page conversion");
        TORCH_CHECK(paged_kv_shape(k) && k.size(1) * 16 == page_rows &&
                    nk.dim() == 3 && nk.size(0) >= page_rows && nk.size(0) <= 262144 &&
                    nk.size(1) == kv_heads && nk.size(2) == head_width, "invalid Qwen4 page conversion");
        const bool direct = import27_ && compare27_ && tp == 8 &&
                            !RpuKernelGraph::active().kernel_register_census_active();
        auto key = graph_key(20, "qwen4.compact_pages", {tp, page_rows});
        if (direct) key.shapes.push_back(272827);
        auto& slot = buffers(key, expert_ids_, 1, 16, 16, false);
        auto* endpoints = slot.bindings.front().data();
        bind_page_fields(endpoints, fields);
        transfer_pages(key, slot, [&](auto allocate) {
            constexpr int rows = page_rows / tp;
            constexpr int packed = rows * compact_width, physical = rows * tp * head_width;
            const auto page = allocate(physical), pair = allocate(packed);
            for (int field = 0; field < 2; ++field) {
                rpu_launch_ddr_scatter_spm_dma_mutable(endpoints + field, 0, physical, 2 * physical, page, tp);
                if (direct) {
                    // Each CTA keeps copies 0 and 4 of a 16-token page. K and V
                    // differ only in the orientation of their 16x16 tiles.
                    TORCH_CHECK(((page | pair) & 31u) == 0);
                    qwen4::launch_local(field ? "r27_import_v" : "r27_import_k", rows / 16, {page, pair});
                    rpu_launch_spm_scatter_ddr_dma_mutable(pair, endpoints + 2 + field, 0, packed, 2 * packed, tp);
                    continue;
                }
                select_first_replica(page, pair, rows);
                const auto source = field == 0 ? pair : page;
                const auto scratch = field == 0 ? page : pair;
                if (field == 1)
                    rpu_launch_permute3d_spm_kernel(pair, page, rows * kv_heads, 16, 16, {0,2,1}, tp);
                rpu_launch_permute4d_0213_spm_kernel(source, scratch, rows / 16, 32, 16, 16, tp);
                rpu_launch_permute4d_0213_spm_kernel(scratch, source, rows, 16, kv_heads, 16, tp);
                rpu_launch_spm_scatter_ddr_dma_mutable(source, endpoints + 2 + field, 0, packed, 2 * packed, tp);
            }
        });
    }

    // A live branch or capacity change needs a private copy of the visible
    // prefix. Keep the transfer in DDR/SPM, without unpacking replicated KV.
    void compact_copy(const at::Tensor& k, const at::Tensor& v, at::Tensor nk, at::Tensor nv,
                      int64_t length) {
        std::lock_guard<std::mutex> lock(mu_);
        const PageFields fields{&k, &v, &nk, &nv};
        check_page_fields(fields, "aliased Qwen4 compact copy", true);
        TORCH_CHECK(length >= page_rows && length <= 262144, "invalid Qwen4 compact copy length");
        for (const auto* field : {fields[0], fields[2]})
            TORCH_CHECK(field->dim() == 3 && field->size(0) >= length && field->size(0) <= 262144 &&
                        field->size(1) == kv_heads && field->size(2) == head_width, "invalid Qwen4 compact copy buffer");
        const int blocks = (length + page_rows - 1) / page_rows;
        const auto key = graph_key(21, "qwen4.compact_copy", {tp, blocks});
        auto& slot = buffers(key, expert_ids_, 1, 16, 16, false);
        for (int block = 0; block < blocks; ++block) {
            // Overlap the last block to avoid reading beyond the visible prefix.
            const auto first = std::min<int64_t>(block * page_rows, length - page_rows);
            bind_page_fields(slot.bindings[block].data(), fields, first);
        }
        transfer_pages(key, slot, [&](auto allocate) {
            constexpr int shard = (page_rows / tp) * compact_width;
            const auto staging = allocate(shard);
            for (int block = 0; block < blocks; ++block) {
                auto* endpoints = slot.bindings[block].data();
                for (int field = 0; field < 2; ++field) {
                    rpu_launch_ddr_scatter_spm_dma_mutable(endpoints + field, 0, shard, 2 * shard, staging, tp);
                    rpu_launch_spm_scatter_ddr_dma_mutable(staging, endpoints + 2 + field, 0, shard, 2 * shard, tp);
                }
            }
        });
    }
