// The ten dense prefix layers share a causal mask. The host needs only
// raw keys for the subsequent sparse attention history. Later queries use
// a host-selected FP16 mask with a 16-column-aligned stride.
public:
    void install_index(const std::vector<at::Tensor>& qkv, const std::vector<at::Tensor>& index,
                       const at::Tensor& cosine, const at::Tensor& sine) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t heads = index_head_count();
        TORCH_CHECK(!stack_.empty() && index_weights_.empty() && !RpuKernelGraph::has_active(),
                    "invalid Qwen4 indexed weights");
        const auto device = expert_ids_.device();
        const bool packed = index.size() == 2 * heads || index.size() == 4 * heads;
        const size_t history_offset = std::min(index.size(), 2 * heads);
        TORCH_CHECK((packed || index.size() == heads) &&
                    qkv.size() == (stack_.front().shared.empty() ? target_layers / attention_period : 0),
                    "invalid Qwen4 indexed weights");
        for (const auto& weight : qkv) check_layout(weight, device, at::kHalf, {12288, hidden}, "invalid Qwen4 index projection");
        if (!packed) {
            for (const auto& weight : index) check_layout(weight, device, at::kHalf, {1024, hidden}, "invalid Qwen4 index projection");
        } else {
            for (size_t j = 0; j < index.size(); j += 2) {
                const int width = index.size() == 2 * heads ? 1024 : (j < history_offset ? 640 : index_width);
                check_layout(index[j], device, at::kChar, {width, hidden}, "invalid Qwen4 W8 index projection");
                check_layout(index[j + 1], device, at::kHalf, {width}, "invalid Qwen4 W8 index projection");
            }
        }
        const int64_t positions = matrix_rows(cosine);
        TORCH_CHECK(positions >= 32768 && positions <= 262144, "invalid Qwen4 rotary table length");
        for (const auto* table : {&cosine, &sine}) check_layout(*table, device, at::kHalf, {positions, 32}, "invalid Qwen4 index projection");
        const auto split = index.begin() + history_offset;
        indexed_qkv_ = qkv;
        index_weights_.assign(index.begin(), split);
        index_history_.assign(split, index.end());
        cosine_ = cosine;
        sine_ = sine;
    }

    // Cached graphs retain the addresses of both dense and indexed tables.
    // Update those allocations between requests, without recapturing the graph.
    void write_rotary_prefix(const at::Tensor& cos_short, const at::Tensor& sin_short,
                             const at::Tensor& rows) {
        std::lock_guard<std::mutex> guard(mu_);
        TORCH_CHECK(!RpuKernelGraph::has_active() && cosine_.defined() && sine_.defined(),
                    "rotary update requires an installed, idle graph");
        TORCH_CHECK(rows.device().is_cpu() && rows.scalar_type() == at::kHalf &&
                    rows.is_contiguous() && rows.dim() == 3 && rows.size(0) == 2 &&
                    rows.size(1) > 0 && rows.size(1) <= cosine_.size(0) && rows.size(2) == 32,
                    "expected contiguous CPU FP16 rotary rows [2, tokens, 32]");
        auto write = [&](const at::Tensor& table, int plane) {
            check_weight(table, cosine_.device(), at::kHalf);
            TORCH_CHECK(table.dim() == 2 && table.size(1) == 32 && !table.storage_offset(),
                        "invalid rotary table layout");
            const size_t bytes = std::min(table.size(0), rows.size(1)) * 32 * sizeof(c10::Half);
            std::memcpy(table.data_ptr(), rows[plane].data_ptr(), bytes);
            rpu_ddr_flush_force_sized(table.data_ptr(), bytes);
        };
        write(cos_short, 0);
        write(sin_short, 1);
        write(cosine_, 0);
        write(sine_, 1);
#ifdef __aarch64__
        __asm__ volatile("dsb sy" ::: "memory");
#endif
    }

private:
    int64_t check_index(const at::Tensor& x, int64_t i) {
        const int64_t rows = matrix_rows(x);
        const bool device_rows = (rows == T || rows == 2 * T) && x.device() == expert_ids_.device();
        const bool host_rows = (rows == 1 || rows == T) && cpu_float(x);
        TORCH_CHECK((device_rows || host_rows) && x.size(1) == 4 * hidden &&
                    !RpuKernelGraph::has_active() && !index_weights_.empty() &&
                    i >= 0 && i < target_layers && full_attention(i) &&
                    (rows == 1 || chunk_ids_.defined()), "invalid Qwen4 indexed attention input");
        return rows;
    }

    template<class Alloc>
    void emit_index(uint32_t x, Alloc alloc, int n, int i, uint64_t* live, at::Tensor& index) {
        SpmAllocator::ScopedTemporary scratch;
        const auto& hyper = stack_[i].before;
        const auto alpha = alloc(n * 16);
        const auto input = n == 1 ? stack_hc(x, hyper, alpha, live, alloc) : alloc(n * hidden);
        if (n != 1) chunk_hc(x, hyper, input, alpha, live, alloc, n);
        constexpr int projection_width = 5 * index_width;
        const auto projected = alloc(n * projection_width);
        index_projection(input, projected, n, i, false, alloc);
        rpu_launch_spm_copy_ddr_dma(projected, index, 0, n * projection_width);
        const int hidden_elements = n * hidden;
        rpu_launch_spm_copy_ddr_dma_mutable(input, live + 1, 0, hidden_elements);
        rpu_launch_spm_copy_ddr_dma_mutable(alpha, live + 1, hidden_elements * sizeof(c10::Half),
                                           n == 1 ? 16 : n * 4);
    }

public:
    std::vector<at::Tensor> index_rows(const at::Tensor& x, int64_t i) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto rows = check_index(x, i);
        const int width = 5 * index_width;
        const auto signature = graph_key(17, "qwen4.index", {rows, tp, x.device().is_cpu()});
        auto& slot = buffers(signature, expert_ids_, rows, 4 * hidden, rows * width, false);
        slot.publish(x);
        auto saved = at::empty({rows, hidden + 16}, expert_ids_.options());
        rpu_ddr_flush(saved.data_ptr());
        slot.live[0] = devaddr(stack_[i].before.front());
        slot.live[1] = devaddr(saved);
        const StackReplay::Request replay{i, 0, {}, false};
        auto projection = execute(signature, slot, [&](uint32_t input, auto allocate) {
            emit_index(input, allocate, rows, i, slot.live.data(), slot.y);
        }, rows == 2 * T ? &replay : nullptr);
        return {projection.view({rows, width}), saved};
    }

    at::Tensor indexed(const at::Tensor& x, const at::Tensor& saved, const at::Tensor& mask,
                       at::Tensor kc, at::Tensor vc, int64_t pos, int64_t i) {
        TORCH_CHECK(mask.defined() && saved.defined(), "indexed attention requires a mask");
        return indexed_impl(x, saved, mask, kc, vc, pos, i);
    }

    std::vector<at::Tensor> causal_block(const at::Tensor& x, at::Tensor kc, at::Tensor vc,
                                         int64_t pos, int64_t i, bool keep_history) {
        return run_attention_window(x, {}, kc, vc, pos, i, keep_history, nullptr, false);
    }

private:
    static bool valid_window(const at::Tensor& x, const std::vector<at::Tensor>& sparse, bool history) {
        if (x.dim() != 2 || x.size(0) != 2 * T) return false;
        return sparse.empty() || (sparse.size() == 2 && !history && sparse[0].defined() && sparse[1].defined());
    }

    std::vector<at::Tensor> run_attention_window(const at::Tensor& x, const std::vector<at::Tensor>& sparse,
            at::Tensor kc, at::Tensor vc, int64_t pos, int64_t layer, bool history,
            const std::vector<at::Tensor>* banks, bool defer_moe = true) {
        const auto empty = at::Tensor{};
        const auto& saved = sparse.empty() ? empty : sparse.front();
        const auto& mask = sparse.empty() ? empty : sparse.back();
        at::Tensor keys;
        std::vector<at::Tensor> next;
        auto y = indexed_impl(x, saved, mask, kc, vc, pos, layer, history ? &keys : nullptr,
                              banks, banks ? &next : nullptr, !banks && defer_moe);
        if (banks) next.front() = y;
        else next.push_back(y);
        if (history) next.push_back(keys);
        return next;
    }

public:
    std::vector<at::Tensor> window_block(const at::Tensor& x, const std::vector<at::Tensor>& sparse,
            at::Tensor kc, at::Tensor vc, int64_t pos, int64_t i, bool keep_history,
            const std::vector<at::Tensor>& state) {
        TORCH_CHECK(i >= 3 && i <= 35 && i % 4 == 3 && state.size() == 3 && valid_window(x, sparse, keep_history),
                    "invalid Qwen4 attention and GDN window");
        return run_attention_window(x, sparse, kc, vc, pos, i, keep_history, &state);
    }

    std::vector<at::Tensor> window_attention(const at::Tensor& x, const std::vector<at::Tensor>& sparse,
            at::Tensor kc, at::Tensor vc, int64_t pos, int64_t i, bool keep_history) {
        TORCH_CHECK(valid_window(x, sparse, keep_history), "invalid Qwen4 prefill attention block");
        return run_attention_window(x, sparse, kc, vc, pos, i, keep_history, nullptr);
    }

private:
    at::Tensor indexed_impl(const at::Tensor& x, const at::Tensor& saved, const at::Tensor& mask,
                            at::Tensor& kc, at::Tensor& vc, int64_t pos, int64_t i, at::Tensor* raw = nullptr,
                            const std::vector<at::Tensor>* state = nullptr,
                            std::vector<at::Tensor>* next = nullptr, bool defer_moe = false) {
        std::lock_guard<std::mutex> guard(mu_);
        const auto n = check_index(x, i);
        const bool compact = kc.dim() == 3;
        TORCH_CHECK(pos >= 0 && pos <= cosine_.size(0) - n &&
                    (n == 1 || pos % (compact ? 4 : 16) == 0),
                    "invalid Qwen4 indexed attention position");
        const auto len = pos + n;
        const auto pitch = (len + 15) / 16 * 16;
        TORCH_CHECK(compact || len <= (n == 2*T ? 8192 : 32768),
                    "Qwen4 requires compact KV for this attention length");
        const bool causal = !saved.defined();
        const bool grouped_mask = !causal && !compact && n == 2*T && pos >= 2048 && len <= 8192 &&
                                  mask.device().is_cpu() && mask.scalar_type() == at::kShort &&
                                  mask.is_contiguous() && mask.sizes() == at::IntArrayRef({n,512});

        const int cap = compact ? 2*plan_words :
                        (causal ? 2048 : (len <= 4096 ? 4096 : (len <= 8192 ? 8192 : 32768)));
        const auto dev = expert_ids_.device();
        if (causal) {
            TORCH_CHECK(!compact && (n == T || n == 2*T) && len <= 2048, "invalid Qwen4 dense prompt block");
        } else {
            check_weight(saved, dev, at::kHalf);
            TORCH_CHECK(!saved.storage_offset() && saved.sizes() == at::IntArrayRef({n,hidden+16}) &&
                        (compact || grouped_mask || (mask.device().is_cpu() && mask.scalar_type() == at::kHalf &&
                         mask.is_contiguous() && mask.sizes() == at::IntArrayRef({n,pitch}))),
                        "invalid Qwen4 indexed input or additive mask");
        }
        check_weight(kc, dev, at::kHalf);
        check_weight(vc, dev, at::kHalf);
        TORCH_CHECK(kc.storage_offset() == 0 && vc.storage_offset() == 0 && !kc.is_alias_of(vc) &&
                    (compact || (kc.dim() == 7 && kc.size(1) <= 2048 && kc.size(1) * 16 >= len &&
                    kc.sizes() == at::IntArrayRef({1,kc.size(1),1,16,8,16,16}) &&
                    kc.sizes() == vc.sizes())), "invalid Qwen4 indexed attention cache");
        const auto& layer = stack_[i];
        GraphSignature sig;
        sig.op_id = 18;
        sig.op_id_str = "qwen4.indexed";
        const auto* quant = (n == 1 || !layer.shared.empty()) && !stack_w8_.empty() ? &stack_w8_[i] : nullptr;
        sig.shapes = {n,cap,tp,quant != nullptr,raw != nullptr,x.device().is_cpu()};
        key_attention_precision(sig, quant);
        key_experts(sig, i, state ? 4 : 1);
        if (grouped_mask) sig.shapes.push_back(-512);
        if (compact && use_guarded_qsa(n)) sig.shapes.push_back(1008);
        key_boundaries(sig,i);
        if (defer_moe) sig.shapes.push_back(0);
        if (state) {
            TORCH_CHECK(quant && !layer.shared.empty(), "window continuation requires packed layers");
            *next = prefill_outputs(*state);
            sig.shapes.push_back(3);
        }
        auto& b = buffers(sig, expert_ids_, n, 8192, n * 8192, false);
        if (state) bind_chunk(b, i+1, 3, *state, *next);
        const bool ahead = state && !causal;
        if (ahead) {
            if (!b.index_keys.defined())
                b.index_keys = at::empty({n,640}, expert_ids_.options());
            auto carry = at::empty({n,hidden + 16}, expert_ids_.options());
            rpu_ddr_flush(carry.data_ptr());
            b.bindings[3][0] = devaddr(stack_[i+4].before[0]);
            b.bindings[3][1] = devaddr(carry);
            next->emplace_back();
            next->push_back(carry);
        }
        if (compact) {
            bind_sparse(b, kc, vc, mask, pos, n);
        } else if (grouped_mask) {
            constexpr int header = 16;
            if (!b.mask.defined()) b.mask = at::empty({header+n*512}, expert_ids_.options());
            auto* group_data = static_cast<uint16_t*>(b.mask.data_ptr());
            group_data[0] = static_cast<uint16_t>(pos);
            group_data[1] = static_cast<uint16_t>(pitch);
            const auto* ids = mask.data_ptr<int16_t>();
            for (int row=0; row<n; ++row) {
                const auto limit = (pos + row + 1) / 4;
                TORCH_CHECK(std::none_of(ids + row * 512, ids + (row+1) * 512,
                                         [limit](int v) { return v < 0 || v >= limit; }),
                            "invalid Qwen4 sparse prefill group");
            }
            std::memcpy(group_data + header, mask.data_ptr(), mask.nbytes());
            rpu_ddr_flush_force_sized(group_data, b.mask.nbytes());
            b.mask_input = devaddr(b.mask);
        } else if (!causal) {
            if (!b.mask.defined()) b.mask = at::empty({n,cap}, expert_ids_.options());
            std::memcpy(b.mask.data_ptr(), mask.data_ptr(), mask.nbytes());
            rpu_ddr_flush_force_sized(b.mask.data_ptr(), mask.nbytes());
            b.mask_input = devaddr(b.mask);
        } else {
            // All ten layers use the same additive triangle at a given
            // pitch. Aligned slots are immutable and shared across graphs.
            // Shifted prefixes use just one transient slot per graph.
            const bool aligned = n == 2*T && pos % n == 0;
            auto& triangle = aligned ? aligned_masks_[pos/n] : b.mask;
            const bool fresh = !triangle.defined();
            if (fresh) triangle = at::empty({n,cap}, expert_ids_.options());
            if (!aligned || fresh) {
                auto* dst = triangle.data_ptr<c10::Half>();
                for (int r = 0; r < n; ++r, dst += pitch) {
                    std::fill_n(dst, pos + r + 1, c10::Half(0.f));
                    std::fill(dst + pos + r + 1, dst + pitch,
                              c10::Half(-std::numeric_limits<float>::infinity()));
                }
                rpu_ddr_flush_force_sized(triangle.data_ptr(), n * pitch * sizeof(c10::Half));
            }
            b.mask_input = devaddr(triangle);
            if (raw && !b.index_keys.defined())
                b.index_keys = at::empty({n,128}, expert_ids_.options());
        }
        b.publish(x);
        b.live[0] = devaddr(causal ? layer.before[0] : saved);
        b.live[1] = devaddr(layer.mixer[2]);
        b.live[2] = devaddr(layer.after[0]);
        StackReplay::Request request{i, static_cast<uint32_t>(pos), {}, false, 1, 128, compact};
        if (n == 2*T && !compact) {
            request.kv = {devaddr(kc), devaddr(vc)};
            if (fast_replay_.enabled) {
                rpu_ddr_flush(kc.data_ptr());
                rpu_ddr_flush(vc.data_ptr());
            }
        }
        auto result = execute(sig, b, [&](uint32_t streams, auto alloc) {
            {
                SpmAllocator::ScopedTemporary scope;
                const auto u = alloc(n * hidden), alpha = alloc(n * 16);
                if (causal) {
                    chunk_hc(streams, layer.before, u, alpha, b.live.data(), alloc, n);
                    if (raw) {
                        SpmAllocator::ScopedTemporary index;
                        const auto part = alloc(n * 128);
                        index_projection(u, part, n, i, true, alloc);
                        rpu_launch_spm_copy_ddr_dma(part, b.index_keys, 0, n * 128);
                    }
                } else {
                    rpu_launch_ddr_broadcast_spm_dma_mutable(&b.live[0], 0, n * hidden, u, tp);
                    rpu_launch_ddr_broadcast_spm_dma_mutable(
                        &b.live[0], n * hidden * 2, n == 1 ? 16 : n * 4, alpha, tp);
                }
                const auto y = alloc(n * hidden);
                {
                    SpmAllocator::ScopedTemporary attn;
                    const bool share = shared_kv(quant);
                    const auto scale = alloc(512), local = alloc(n * (share ? 1152 : 1536));
                    const auto q = alloc(n * 512), gate = alloc(n * 512);
                    const auto k = alloc(n * 256), v = alloc(n * 256);
                    const auto mixed = alloc(n * 512), full = alloc(n * 4096);
                    const auto out = alloc(n * hidden / tp);
                    const auto additive = alloc(n * cap);
                    const auto base = SPM_ALLOC.addr(0, 0);
                    const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, 256, 16, 8, tp, 4};
                    const auto tmp = compact ? 0 : alloc(sdpa_compute_tmp_v16_size(cfg, n) * 16);
                    rpu_launch_ddr_broadcast_spm_dma_mutable(&b.live[1], 0, 512, scale, tp);
                    if (grouped_mask) {
                        SpmAllocator::ScopedTemporary scratch;
                        const unsigned words = 16 + n * 512;
                        const auto group_data = alloc(words);
                        rpu_launch_ddr_broadcast_spm_dma_mutable(&b.mask_input, 0, words, group_data, tp);
                        rpu_launch_fill_spm_kernel(additive, n * cap,
                            c10::Half(-std::numeric_limits<float>::infinity()), tp);
                        qwen4::launch_local("qwen4_expand_group_bias", n * 4, {group_data, additive});
                    } else {
                        rpu_launch_ddr_broadcast_spm_dma_mutable(&b.mask_input, 0, n * cap, additive, tp);
                    }
                    const int offset = layer.shared.empty() ? 4 : 0;
                    const auto& qkv = quant ? quant->at(offset) : indexed_qkv_[i/4];
                    decode_projection(u, qkv, local, n, share ? 9216 : 12288, hidden, quant, offset);
                    if (share) {
                        exchange_kv(local, q, gate, k, v, n);
                    } else {
                        auto slice = [&](uint32_t dst, int offset, int width) {
                            rpu_launch_slice_spm_kernel(
                                local, dst, {n,1536}, {n,width}, {0,offset}, tp, true);
                        };
                        slice(q, 0, 512);
                        slice(gate, 512, 512);
                        slice(k, 1024, 256);
                        slice(v, 1280, 256);
                    }
                    rpu_launch_rmsnorm_spm_kernel(
                        q, q, scale, 2*n, 256, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
                    rpu_launch_rmsnorm_spm_kernel(
                        k, k, scale + 512, n, 256, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
                    rpu_launch_partial_mrope_spm_kernel(q, q, cosine_, sine_, pos, n, 2, 256, 64, tp);
                    rpu_launch_partial_mrope_spm_kernel(k, k, cosine_, sine_, pos, n, 1, 256, 64, tp);
                    if (compact) {
                        sparse_heads(b.kv_write.data(), n, q, gate, k, v, full, additive, alloc);
                    } else {
                        rpu_launch_insert_kvcache_spm_unified(kc, vc, pos, k-base, v-base, n, tp, 256, tp);
                        rpu_launch_sdpa_spm_dispatch(
                            cfg.kernel, kc, vc, cfg.attn_mask_type, 0.0625, q-base, mixed-base,
                            tmp-base, additive-base, n, 16, tp, 256, len, tp, tp);
                        rpu_launch_eltwise_unary_spm_kernel(
                            gate, gate, n * 512, ValuOpType::SIGMOID, false, tp);
                        rpu_launch_eltwise_binary_spm_kernel(mixed, gate, mixed, n * 512, ValuOpType::MUL);
                        gather(mixed, full, 512, n);
                    }
                    decode_projection(full, layer.mixer[1], out, n, hidden, 4096, quant, 2);
                    gather(out, y, hidden / tp, n);
                }
                inject_streams(streams, y, alpha, alloc, n);
            }
            if (!defer_moe) {
                SpmAllocator::ScopedTemporary mlp;
                const auto alpha = alloc(n * 16), y = alloc(n * hidden);
                uint32_t u;
                if (n == 1) {
                    u = stack_hc(streams, layer.after, alpha, &b.live[2], alloc);
                } else {
                    u = alloc(n * hidden);
                    chunk_hc(streams, layer.after, u, alpha, &b.live[2], alloc, n);
                }
                {
                    SpmAllocator::ScopedTemporary scope;
                    const auto ids = alloc(n * experts);
                    const auto tokens = alloc(n * routes);
                    rpu_launch_ddr_broadcast_spm_dma(n == 1 ? expert_ids_ : chunk_ids_, 0, n * experts, ids, tp);
                    if (n > 1 && !qwen4::vector_enabled())
                        rpu_launch_ddr_broadcast_spm_dma(token_ids_, 0, n * routes, tokens, tp);
                    stack_moe(u, y, ids, layer, alloc, n, tokens);
                }
                inject_streams(streams, y, alpha, alloc, n);
            }
            if (state) emit_chunk(b, streams, i+1, 3, n, alloc);
            // Compute the next sparse query and key while the residual
            // is still resident. The next attention layer will use its own
            // positions and masks when it consumes the saved normalization.
            if (ahead) emit_index(streams, alloc, n, i+4, b.bindings[3].data(), b.index_keys);
            b.finish_stream(streams);
        }, (request.kv.empty() && !compact) ? nullptr : &request);
        if (ahead) raw = &next->at(4);
        if (raw) {
            // The next layer immediately reuses this staging tensor.
            rpu_ddr_flush_force_sized(b.index_keys.data_ptr(), b.index_keys.nbytes());
            *raw = rpu_to_cpu_zerocopy(b.index_keys, false).to(at::kFloat);
        }
        return result;
    }
