// One 64-token causal block. Residuals are [token,stream,hidden] on all ranks.
// Keep the HC scratch out of the routed expert and delta-rule workspaces.
private:
    static constexpr int T = 64;

    static bool wide_norm() {
        constexpr bool enabled = true;
        return enabled;
    }

    static void injection_gates(uint32_t logits, uint32_t gain, int count) {
        rpu_launch_eltwise_binary_scalar_spm_kernel(logits, c10::Half(0.25f), logits, count, ValuOpType::MUL, tp);
        rpu_launch_eltwise_unary_spm_kernel(logits, logits, count, ValuOpType::SIGMOID, false, tp);
        rpu_launch_eltwise_binary_scalar_spm_kernel(logits, c10::Half(2.f), gain, count, ValuOpType::MUL, tp);
    }

    template<class Alloc>
    static void normalize_stream_tile(uint32_t x, uint32_t z, uint32_t gamma, uint64_t* live,
                                      int rows, Alloc alloc) {
        if (hc_four(x, z, gamma, live, alloc, rows)) return;
        constexpr int width = 4 * hidden;
        rpu_launch_ddr_broadcast_spm_dma_mutable(live, 0, width, gamma, tp);
        if (rows > 4) {
            const auto route = wide_norm() && rows % 8 == 0 ? RpuRmsNormSpmRoute::V32_GRID8
                                                            : RpuRmsNormSpmRoute::BASE;
            rpu_launch_rmsnorm_nogamma_spm_kernel(x, z, rows * 4, hidden, 1e-6, route, tp);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                gamma, z, z, rows, width, c10::Half(1.f), ValuOpType::MUL, false, tp);
            return;
        }
        const auto transposed = alloc(rows * width);
        rpu_launch_permute3d_spm_kernel(x, transposed, rows, 4, hidden, {1,0,2}, tp);
        for (int stream = 0; stream < 4; ++stream) {
            const int offset = stream * hidden * sizeof(c10::Half);
            const auto data = transposed + rows * offset;
            rpu_launch_rmsnorm_spm_kernel(data, data, gamma + offset, rows, hidden, 1e-6,
                                         RpuRmsNormSpmRoute::NEWTON, tp);
        }
        rpu_launch_permute3d_spm_kernel(transposed, z, 4, rows, hidden, {1,0,2}, tp);
    }

    template<class Alloc>
    static void hc_tile(uint32_t x, const std::vector<at::Tensor>& hc,
                         uint32_t u, uint32_t alpha, uint64_t* live, Alloc alloc, int T = 64) {
        SpmAllocator::ScopedTemporary scratch;
        constexpr int width = 4 * hidden;
        const auto gamma = alloc(width), normalized = alloc(T * width);
        normalize_stream_tile(x, normalized, gamma, live, T, alloc);
        uint32_t mix;
        if (hc.size() <= 4) {
            const auto logits = alloc(T * 16);
            rpu_launch_linear_spm_to_spm_kernel(normalized, hc[3], logits, T, tp * 16, width, 1, tp);
            rpu_launch_slice_spm_kernel(logits, alpha, {T,16}, {T,4}, {0,0}, tp, true);
            injection_gates(alpha, alpha, T * 4);
            mix = emit_mix(normalized, hc[1], hc[2], alloc, T);
        } else {
            mix = packed_mix(normalized, hc, alpha, alloc, T);
            if (hc.size() == 6) {
                shard_fold(normalized, mix, u, hc[5], alloc, T);
                return;
            }
        }
        const int span = T * hidden;
        const auto stream_major = alloc(4 * span);
        gather(mix, stream_major, width / tp, T);
        rpu_launch_eltwise_unary_spm_kernel(stream_major, stream_major, 4 * span, ValuOpType::SIGMOID, false, tp);
        rpu_launch_eltwise_binary_spm_kernel(normalized, stream_major, normalized, 4 * span, ValuOpType::MUL);
        rpu_launch_permute3d_spm_kernel(normalized, stream_major, T, 4, hidden, {1,0,2}, tp);
        // Keep the two FP16 sums (0+2) and (1+3) in their original lanes.
        rpu_launch_eltwise_binary_spm_kernel(stream_major, stream_major + 4 * span, stream_major, 2 * span, ValuOpType::ADD);
        rpu_launch_eltwise_binary_spm_kernel(stream_major, stream_major + 2 * span, u, span, ValuOpType::ADD);
        rpu_launch_eltwise_binary_scalar_spm_kernel(u, c10::Half(0.25f), u, span, ValuOpType::MUL, tp);
    }

    template<class Alloc>
    static void chunk_hc(uint32_t x, const std::vector<at::Tensor>& hc, uint32_t u,
                         uint32_t alpha, uint64_t* live, Alloc alloc, int n) {
        const int tile = n == 2 * T && hc.size() > 4 ? n : T;
        for (int row = 0; row < n; row += tile) {
            const auto offset = row * sizeof(c10::Half);
            hc_tile(x + offset * 4 * hidden, hc, u + offset * hidden, alpha + offset * 4, live, alloc, tile);
        }
    }

    template<class Alloc>
    void chunk_gdn(uint32_t x, uint32_t y, const std::vector<at::Tensor>& w,
                   const at::Tensor& qkvz, uint32_t bank, uint32_t aux, Alloc alloc,
                   const Projections* quant, uint32_t projected = 0, uint32_t joined = 0,
                   uint32_t tail = 0) {
        SpmAllocator::ScopedTemporary scope;
        const auto carry = bank + history_size * 2;

        const int width = quant ? 1600 : 1536;
        const auto local = projected ? projected : alloc(T * width);
        const auto padded = alloc((T + 3) * 1024);
        const auto z = alloc(T * 512);
        const auto ab = alloc(T * 128);
        const auto act = alloc(T * 1024);
        const auto q = alloc(T * 256), k = alloc(T * 256);
        const auto v = qwen4::fused_gdn() ? 0u : alloc(T * 512);
        if (!projected) decode_projection(x, qkvz, local, T, tp * width, hidden, quant, 0);
        if (!quant) rpu_launch_linear_spm_to_spm_kernel(x, w[1], ab, T, 1024, hidden, 1, tp);
        rpu_launch_eltwise_binary_spm_kernel(bank, bank, padded, 3 * 1024, ValuOpType::MAX);
        auto slice = [](uint32_t in, uint32_t out, int width, int off, int size) {
            rpu_launch_slice_spm_kernel(in, out, {T,width}, {T,size}, {0,off}, tp, true);
        };
        slice(local, padded + 3 * 1024 * 2, width, 0, 1024);
        slice(local, z, width, 1024, 512);
        rpu_launch_fla_conv1d_prefill_noinplace_spm_kernel(
            padded, act, bank, w[2].data_ptr<c10::Half>(), 1, 1024, 4, T, tp);
        rpu_launch_eltwise_unary_spm_kernel(act, act, T * 1024, ValuOpType::SILU,
                                           GeluMode::NONE, tp, RpuUnaryPrecision::HIGH);
        slice(act, q, 1024, 0, 256);
        slice(act, k, 1024, 256, 256);
        if (!qwen4::fused_gdn()) slice(act, v, 1024, 512, 512);
        const auto g = alloc(T * 4), beta = alloc(T * 4);
        slice(quant ? local : ab, g, quant ? width : 128, quant ? 1536 : 0, 4);
        slice(quant ? local : ab, beta, quant ? width : 128, quant ? 1552 : 64, 4);
        rpu_launch_eltwise_unary_spm_kernel(beta, beta, T * 4, ValuOpType::SIGMOID, false, tp);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
            aux + 256, g, g, T, 4, c10::Half(1.f), ValuOpType::ADD, false, tp);
        rpu_launch_eltwise_unary_spm_kernel(g, g, T * 4, ValuOpType::SOFTPLUS, false, tp);
        rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
            aux, g, g, T, 4, c10::Half(1.f), ValuOpType::MUL, false, tp);
        if (tail) qwen4::launch_local("qwen4_gdn_commit_tail_history", 16, {padded, bank, g, beta, tail});
        rpu_launch_l2norm_spm_kernel(q, q, T * 2, 128, 1e-6, tp);
        rpu_launch_l2norm_spm_kernel(k, k, T * 2, 128, 1e-6, tp);
        // Four value heads per rank. Solve the strict lower triangular system
        // once, then combine the incoming state and the intra-block update.
        constexpr int Hc = 4, C = T, Dk = 128, Dv = 128, HL = Hc * C, CC = C * C;
        const auto q_h = alloc(HL * Dk), k_h = alloc(HL * Dk), v_h = alloc(HL * Dv);
        const auto g_h = alloc(HL), gcumsum = alloc(HL), gexp = alloc(HL);
        const auto kbeta = alloc(HL * Dk), kcd = alloc(HL * Dk), vnew = alloc(HL * Dv);
        const auto decay = alloc(Hc * CC), attn = alloc(Hc * CC), attnc = alloc(Hc * CC);
        const auto coreout = alloc(HL * Dv), loop_b = alloc(state_size), glast = alloc(128);
        const auto ws = alloc(64 * 17 * 16), tril = alloc(CC), strict = alloc(CC);
        rpu_launch_ddr_broadcast_spm_dma(lower_, 0, CC, tril, tp);
        rpu_launch_ddr_broadcast_spm_dma(strict_lower_, 0, CC, strict, tp);
        rpu_launch_permute3d_spm_kernel(g, g_h, T, Hc, 1, {1,0,2}, tp);
        if (qwen4::fused_gdn()) {
            // The program reads V in the convolution layout and writes the
            // four head-major BMM operands with the original FP16 rounding.
            qwen4::launch_local("qwen4_gdn_pack_chunk_inputs", HL / 2, {q, k, act, beta, q_h, k_h, kbeta, v_h});
        } else {
            SpmAllocator::ScopedTemporary layout;
            const auto rq = alloc(T * 512), rk = alloc(T * 512);
            rpu_launch_tile_spm_kernel(q, rq, T * 2, 1, 128, 1, 2, 1, tp);
            rpu_launch_tile_spm_kernel(k, rk, T * 2, 1, 128, 1, 2, 1, tp);
            rpu_launch_permute3d_spm_kernel(rq, q_h, T, Hc, Dk, {1,0,2}, tp);
            rpu_launch_permute3d_spm_kernel(rk, k_h, T, Hc, Dk, {1,0,2}, tp);
            rpu_launch_permute3d_spm_kernel(v, v_h, T, Hc, Dv, {1,0,2}, tp);
            const auto beta_h = alloc(HL);
            rpu_launch_permute3d_spm_kernel(beta, beta_h, T, Hc, 1, {1,0,2}, tp);
            rpu_launch_eltwise_binary_scalar_spm_kernel(q_h, c10::Half(1.f / std::sqrt(128.f)), q_h, HL * Dk, ValuOpType::MUL, tp);
            rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(beta_h, k_h, kbeta, HL, Dk, c10::Half(1.0f), ValuOpType::MUL, false, tp);
            rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(beta_h, v_h, v_h, HL, Dv, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        }
        rpu_launch_cumsum_spm_kernel(g_h, gcumsum, ws, Hc, C, tp);
        rpu_launch_bmm_spm_kernel(kbeta, k_h, attn, C, C, Dk, Hc, tp, BmmMode::RowByRow);
        if (qwen4::fused_gdn()) {
            qwen4::launch_local("qwen4_gdn_causal_decay_mask", Hc * CC / 256, {gcumsum, tril, strict, decay, attn});
        } else {
            rpu_launch_fill_spm_kernel(decay, Hc * CC, c10::Half(0.0f), tp);
            rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(gcumsum, decay, decay, Hc * C, C, c10::Half(1.0f), ValuOpType::ADD, false, tp);
            rpu_launch_eltwise_binary_Bx1xC_BxNxC_spm_kernel(gcumsum, decay, decay, Hc, C, C, c10::Half(1.0f), ValuOpType::SUB, true, tp);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(tril, decay, decay, Hc, CC, c10::Half(1.0f), ValuOpType::MUL, false, tp);
            rpu_launch_eltwise_unary_spm_kernel(decay, decay, Hc * CC, ValuOpType::EXP, false, tp);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(tril, decay, decay, Hc, CC, c10::Half(1.0f), ValuOpType::MUL, false, tp);
            rpu_launch_eltwise_binary_scalar_spm_kernel(attn, c10::Half(-1.0f), attn, Hc * CC, ValuOpType::MUL, tp);
            rpu_launch_eltwise_binary_spm_kernel(attn, decay, attn, Hc * CC, ValuOpType::MUL, c10::Half(1.0f), tp);
            rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(strict, attn, attn, Hc, CC, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        }
        rpu_launch_unit_tril_inv_spm_kernel(attn, attn, Hc, tp);
        rpu_launch_bmm_spm_kernel(attn, v_h, vnew, C, Dv, C, Hc, tp);
        rpu_launch_eltwise_unary_spm_kernel(gcumsum, gexp, HL, ValuOpType::EXP, false, tp);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(gexp, kbeta, kbeta, HL, Dk, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        rpu_launch_bmm_spm_kernel(attn, kbeta, kcd, C, Dk, C, Hc, tp);
        rpu_launch_bmm_spm_kernel(q_h, k_h, attnc, C, C, Dk, Hc, tp, BmmMode::RowByRow);
        rpu_launch_eltwise_binary_spm_kernel(attnc, decay, attnc, Hc * C * C, ValuOpType::MUL, c10::Half(1.0f), tp);
        rpu_launch_bmm_spm_kernel(kcd, carry, coreout, C, Dv, Dk, Hc, tp);
        rpu_launch_eltwise_binary_spm_kernel(vnew, coreout, vnew, Hc * C * Dv, ValuOpType::SUB, c10::Half(1.0f), tp);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(gexp, q_h, q_h, Hc * C, Dk, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        rpu_launch_bmm_spm_kernel(q_h, carry, coreout, C, Dv, Dk, Hc, tp);
        rpu_launch_bmm_spm_kernel(attnc, vnew, loop_b, C, Dv, C, Hc, tp);
        rpu_launch_eltwise_binary_spm_kernel(coreout, loop_b, coreout, Hc * C * Dv, ValuOpType::ADD, c10::Half(1.0f), tp);
        rpu_launch_slice_spm_kernel(gexp, glast, {Hc,C}, {Hc,1}, {0,C-1}, tp, true);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(glast, carry, carry, Hc, Dk * Dv, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        rpu_launch_slice_spm_kernel(gcumsum, glast, {Hc,C}, {Hc,1}, {0,C-1}, tp, true);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(glast, gcumsum, gexp, Hc, C, c10::Half(1.0f), ValuOpType::SUB, false, tp);
        rpu_launch_eltwise_unary_spm_kernel(gexp, gexp, Hc * C, ValuOpType::EXP, false, tp);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(gexp, k_h, k_h, Hc * C, Dk, c10::Half(1.0f), ValuOpType::MUL, false, tp);
        rpu_launch_bmm_spm_kernel(k_h, vnew, loop_b, Dk, Dv, C, Hc, tp, BmmMode::ColByCol);
        rpu_launch_eltwise_binary_spm_kernel(carry, loop_b, carry, Hc * Dk * Dv, ValuOpType::ADD, c10::Half(1.0f), tp);
        const auto out = joined ? joined : alloc(T * 512);
        rpu_launch_permute3d_spm_kernel(coreout, out, Hc, C, Dv, {1,0,2}, tp);
        const auto route = wide_norm()
            ? RpuRmsNormSpmRoute::NEWTON_V32_GRID8 : RpuRmsNormSpmRoute::NEWTON;
        rpu_launch_rmsnorm_spm_kernel(out, out, aux + 512, HL, Dv, 1e-6, route, tp);
        if (qwen4::fused_gdn()) {
            qwen4::launch_local("qwen4_gdn_output_gate", T * 2, {out, z, out});
        } else {
            rpu_launch_eltwise_unary_spm_kernel(z, z, T * 512, ValuOpType::SIGMOID, false, tp);
            rpu_launch_eltwise_binary_spm_kernel(out, z, out, T * 512, ValuOpType::MUL);
        }
        if (joined) return;
        const auto all = alloc(T * 4096), part = alloc(T * hidden / tp);
        gather(out, all, 512, T);
        decode_projection(all, w[4], part, T, hidden, 4096, quant, 2);
        gather(part, y, hidden / tp, T);
    }

public:
    void install_chunk(const std::vector<at::Tensor>& qkvz, const at::Tensor& ids,
                       const at::Tensor& tokens, const at::Tensor& lower, const at::Tensor& strict) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(!RpuKernelGraph::has_active() && !stack_.empty() && !chunk_ids_.defined(),
                    "invalid Qwen4 prefill owner");
        const size_t recurrent_layers = target_layers - target_layers / attention_period;
        TORCH_CHECK(qkvz.size() == (stack_.front().shared.empty() ? recurrent_layers : 0), "invalid Qwen4 prefill owner");
        const auto dev = expert_ids_.device();
        auto half = [&](const at::Tensor& t, at::IntArrayRef shape) {
            check_layout(t, dev, at::kHalf, shape, "invalid Qwen4 prefill tensor, expected ", shape);
        };
        for (const auto& w : qkvz) half(w, {12288, hidden});
        half(ids, {2 * T, experts});
        half(tokens, {2 * T, routes});
        for (const auto* table : {&lower, &strict}) half(*table, {T, T});
        chunk_weights_ = qkvz;
        chunk_ids_ = ids;
        token_ids_ = tokens;
        lower_ = lower;
        strict_lower_ = strict;
    }

    // A group begins at a GDN layer or just after a full attention residual.
    std::vector<at::Tensor> chunk(const at::Tensor& x, int64_t first, int64_t count,
                                  const std::vector<at::Tensor>& state) {
        return chunk_tail(x, first, count, state, matrix_rows(x));
    }

    std::vector<at::Tensor> chunk_tail(const at::Tensor& x, int64_t first, int64_t count,
                                       const std::vector<at::Tensor>& state, int64_t valid) {
        std::lock_guard<std::mutex> guard(mu_);
        const int64_t n = x.dim() == 2 ? x.size(0) : 0;
        const bool partial = valid != n;
        const bool post = first % 4 == 3;
        const bool paired = n == 2 * T, single = n == T;
        if (partial) {
            const bool packed_pair = paired && !stack_.empty() && !stack_.front().shared.empty();
            TORCH_CHECK(!post && valid > n - T && valid < n && (single || packed_pair),
                        "expected a nonempty Qwen4 recurrent tail");
        }
        const bool direct = (paired || single) && x.device() == expert_ids_.device();
        const bool embed = direct && first == 0 && count == 1 && x.size(1) == hidden;
        const bool host_row = single && x.device().is_cpu() && x.scalar_type() == at::kFloat;
        TORCH_CHECK(!RpuKernelGraph::has_active() && chunk_ids_.defined() && (direct || host_row) &&
                    x.sizes() == at::IntArrayRef({n, embed ? hidden : 8192}) && first >= 0 && first < 40 &&
                    count >= 1 && count <= 3 && first % 4 + count <= 4, "invalid Qwen4 prefill group");
        const bool valid_banks = post ? state.empty() : first % 4 + count <= 3 && int64_t(state.size()) == count;
        TORCH_CHECK(valid_banks, "incorrect Qwen4 prefill state count");
        auto next = prefill_outputs(state);
        GraphSignature sig;
        sig.op_id = 16;
        sig.op_id_str = "qwen4.chunk";
        // A fixed layer group can skip the host op walk. The independent
        // device input/output and GDN banks use mutable DMA endpoints.
        const bool pin = n == 2 * T && direct && fast_replay_.enabled && !post && !stack_.front().shared.empty();
        sig.shapes = {count, post, n, tp, pin ? first : -1, partial, embed, direct};
        key_experts(sig, first, count);
        key_boundaries(sig,first);
        const StackReplay::Request request{first, 0, {}, false};
        auto& b = buffers(sig, expert_ids_, n, x.size(1), n * 8192, false);
        if (partial) {
            if (!b.mask.defined()) b.mask = at::zeros({16}, expert_ids_.options());
            reinterpret_cast<uint16_t*>(b.mask.data_ptr())[0] = valid - (n - T);
            rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
        }
        b.publish(x, nullptr, embed);
        bind_chunk(b, first, count, state, next);
        next[0] = execute(sig, b, [&](uint32_t streams, auto alloc) {
            const uint32_t tail = partial ? alloc(16) : 0;
            if (partial) rpu_launch_ddr_broadcast_spm_dma(b.mask, 0, 16, tail, tp);
            emit_chunk(b, streams, first, count, n, alloc, tail);
            b.finish_stream(streams);
        }, pin ? &request : nullptr, 0, false, embed);
        return next;
    }

private:
    std::vector<at::Tensor> prefill_outputs(const std::vector<at::Tensor>& state) const {
        std::vector<at::Tensor> outputs(state.size() + 1);
        const auto device = expert_ids_.device();
        for (size_t i = 0; i < state.size(); ++i) {
            const auto& bank = state[i];
            check_layout(bank, device, at::kHalf, {tp, bank_size}, "invalid Qwen4 prefill bank");
            auto& destination = outputs[i + 1];
            destination = at::empty_like(bank);
            rpu_ddr_flush(destination.data_ptr());
        }
        return outputs;
    }

    void bind_chunk(Buffers& b, int first, int count, const std::vector<at::Tensor>& state,
                    const std::vector<at::Tensor>& next) {
        const bool recurrent = first % attention_period != attention_period - 1;
        for (int j = 0; j < count; ++j) {
            const auto& layer = stack_[first + j];
            auto& slot = b.bindings[j];
            slot[4] = devaddr(layer.after.front());
            if (!recurrent) continue;
            const std::array<uint64_t, 4> fixed{devaddr(state[j]), devaddr(layer.mixer[3]),
                                                devaddr(next[j + 1]), devaddr(layer.before.front())};
            std::copy(fixed.begin(), fixed.end(), slot.begin());
        }
    }

    template<class Alloc>
    void recurrent_block(uint32_t streams, uint32_t input, uint32_t output, uint32_t alpha,
                         int index, uint64_t* slots, int rows, Alloc allocate, uint32_t tail = 0, int local_offset = 0) {
        SpmAllocator::ScopedTemporary scratch;
        const auto& layer = stack_[index];
        chunk_hc(streams, layer.before, input, alpha, slots+3, allocate, rows);
        record_boundary(index, input, rows,local_offset);
        const auto* packed = layer.shared.empty() ? nullptr : &stack_w8_[index];
        const auto& projection = packed ? packed->front() : chunk_weights_[index-index/4];
        const auto history = allocate(bank_size), parameters = allocate(384);
        rpu_launch_ddr_scatter_spm_dma_mutable(slots, 0, bank_size, 2*bank_size, history, tp);
        rpu_launch_ddr_scatter_spm_dma_mutable(slots+1, 0, 384, 2*384, parameters, tp);
        rpu_launch_eltwise_unary_spm_kernel(parameters, parameters, 128, ValuOpType::EXP, false, tp);
        rpu_launch_eltwise_binary_scalar_spm_kernel(parameters, c10::Half(-1.f), parameters,
                                                   128, ValuOpType::MUL, tp);
        if (packed && rows == 2*T) {
            // Share both independent linear projections; the two recurrent
            // tiles still consume the same history in chronological order.
            SpmAllocator::ScopedTemporary wide;
            constexpr int input_width = 1600, head_width = 512;
            const auto projected = allocate(rows*input_width);
            const auto heads = allocate(rows*head_width);
            decode_projection(input, projection, projected, rows, tp*input_width, hidden, packed, 0);
            for (int first = 0; first < rows; first += T) {
                chunk_gdn(input, output, layer.mixer, projection, history, parameters, allocate, packed,
                          projected + 2*first*input_width, heads + 2*first*head_width,
                          first == 0 ? 0 : tail);
            }
            const auto joined = allocate(rows*head_width*tp), local = allocate(rows*hidden/tp);
            gather(heads, joined, head_width, rows);
            decode_projection(joined, layer.mixer[4], local, rows, hidden, head_width*tp, packed, 2);
            gather(local, output, hidden/tp, rows);
        } else {
            const int tiles = rows == 2*T ? 2 : 1;
            for (int tile = 0; tile < tiles; ++tile) {
                const auto offset = 2 * tile * T * hidden;
                chunk_gdn(input+offset, output+offset, layer.mixer, projection,
                          history, parameters, allocate, packed, 0, 0, tile == 0 ? tail : 0);
            }
        }
        rpu_launch_spm_scatter_ddr_dma_mutable(history, slots+2, 0, bank_size, 2*bank_size, tp);
        inject_streams(streams, output, alpha, allocate, rows);
    }

    template<class Alloc>
    void emit_chunk(Buffers& b, uint32_t streams, int first, int count, int n, Alloc alloc,
                    uint32_t tail = 0) {
        SpmAllocator::ScopedTemporary scratch;
        const auto ids = alloc(n * experts), tokens = alloc(n * routes);
        rpu_launch_ddr_broadcast_spm_dma(chunk_ids_, 0, n * experts, ids, tp);
        if (!qwen4::vector_enabled()) rpu_launch_ddr_broadcast_spm_dma(token_ids_, 0, n * routes, tokens, tp);
        const auto gain = alloc(n * 4), input = alloc(n * hidden), output = alloc(n * hidden);
        auto add_experts = [&](const StackLayer& layer, uint64_t* norm) {
            chunk_hc(streams, layer.after, input, gain, norm, alloc, n);
            {
                SpmAllocator::ScopedTemporary experts_scratch;
                stack_moe(input, output, ids, layer, alloc, n, tokens);
            }
            SpmAllocator::ScopedTemporary residual;
            inject_streams(streams, output, gain, alloc, n);
        };
        for (int i = first; i < first + count; ++i) {
            auto* endpoints = b.bindings[i - first].data();
            if (first % attention_period != attention_period - 1)
                recurrent_block(streams, input, output, gain, i, endpoints, n, alloc, tail);
            add_experts(stack_[i], endpoints + 4);
        }
    }
