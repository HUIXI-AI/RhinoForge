// Two or four causal rows share projections and routing. K/V insertion and
// QSA see only the prefix through each row, even at a 16-token boundary.
private:
    void rotate_verified_pair(uint32_t query, uint32_t key, uint32_t scale, int token) {
        rpu_launch_rmsnorm_spm_kernel(query, query, scale, 2, 256, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
        rpu_launch_rmsnorm_spm_kernel(key, key, scale + 512, 1, 256, 1e-6, RpuRmsNormSpmRoute::NEWTON, tp);
        rpu_launch_partial_mrope_spm_kernel(query, query, cosine_, sine_, token, 1, 2, 256, 64, tp);
        rpu_launch_partial_mrope_spm_kernel(key, key, cosine_, sine_, token, 1, 1, 256, 64, tp);
    }

    template<class Alloc>
    void verify_layer(Buffers& b, uint32_t streams, const StackLayer& layer, int i,
                      int pos, std::vector<at::Tensor>& state, int idx, uint64_t* live,
                      const Projections& quant, uint32_t ids,
                      uint32_t blocks, uint32_t bias, int n, int stripe, int slot, Alloc alloc) {
        SpmAllocator::ScopedTemporary scope;
        const auto alpha = alloc(n * 4);
        const auto u = alloc(n * hidden), y = alloc(n * hidden);
        hc_tile(streams, layer.before, u, alpha, live+3, alloc, n);
        record_boundary(i, u, n);
        {
            SpmAllocator::ScopedTemporary attn;
            if (i % 4 != 3) {
                emit_gdn(b, u, layer.mixer, alloc, y, live, &quant, n);
            } else {
                const bool share = shared_kv(&quant);
                const auto qkv = alloc(n * (share ? 1152 : 1536));
                const auto keys = share || stripe ? alloc(n * 256) : 0;
                const auto values = share || stripe ? alloc(n * 256) : 0;
                const auto q = alloc(n * 512), gate = alloc(n * 512);
                const auto scale = alloc(512);
                const bool early = pos < 2051;
                const auto packed = stripe ? alloc(n * plan_words * 2) : (early ? bias : alloc(n * context));
                const int index_width = early ? 128 : 640;
                const auto raw = alloc(n * index_width), norms = alloc(256);
                const auto queries = early ? 0u : alloc(tp * 512);
                rpu_launch_ddr_broadcast_spm_dma_mutable(live + 5, 0, 256, norms, tp);
                index_projection(u, raw, n, i, early, alloc);
                const int filled = stripe ? 0 : n;
                if (!early) rpu_launch_fill_spm_kernel(queries + 2 * filled * 512, (tp-filled) * 512, c10::Half(0.f), tp);
                const auto base = SPM_ALLOC.addr(0, 0);
                const SdpaConfig cfg{SdpaKernelType::FLASH_ATTN_SPM, 256, 16, 8, tp, 4};
                rpu_launch_ddr_broadcast_spm_dma_mutable(live, 0, 512, scale, tp);
                const auto plan = [&](int row) { return packed + 4*row*plan_words; };
                const uint32_t projected_width = share ? 9216 : 12288;
                decode_projection(u, layer.mixer[0], qkv, n, projected_width, hidden, &quant, 0);
                if (!share) {
                    for (int field = 0; field < 2; ++field)
                        rpu_launch_slice_spm_kernel(qkv, field ? gate : q, {n,1536}, {n,512},
                                                   {0,512*field}, tp, true);
                } else {
                    exchange_kv(qkv, q, gate, keys, values, n);
                }
                for (int r = 0; r < n; ++r) {
                    SpmAllocator::ScopedTemporary row;
                    advance_index(raw + 2 * r * index_width, norms, early ? 0u : queries + 2 * r * 512,
                                  pos + r, live + 10 * r, alloc);
                    if (stripe) {
                        // Score against exactly this row's prefix before a
                        // later row can complete the next four-key group.
                        const auto row_plan = plan(r);
                        rpu_launch_ddr_broadcast_spm_dma(b.mask, (slot*n+r)*32, 32, row_plan, tp);
                        rank_stripes(queries + 2*r*512, live + 10*r, stripe, row_plan, blocks,
                                     bias + 2*r*stripe, alloc);
                    }
                    const auto query = q + 2 * r * 512;
                    const auto key = share ? keys + 512*r : qkv + 2 * (r * 1536 + 1024);
                    const auto value = share ? values + 512*r : key + 512;
                    rotate_verified_pair(query, key, scale, pos + r);
                    if (!stripe)
                        rpu_launch_insert_kvcache_spm_unified(state[idx], state[idx+1], pos+r,
                                                              key-base, value-base, 1, tp, 256, tp);
                }
                const auto all = alloc(n * 4096), part = alloc(n * hidden / tp);
                if (stripe) {
                    // Publish contiguous rows once. Per-query plans prevent
                    // any access to a later row, including the partial tail.
                    if (!share) {
                        for (int field = 0; field < 2; ++field)
                            rpu_launch_slice_spm_kernel(qkv, field ? values : keys, {n,1536}, {n,256},
                                                       {0,1024+256*field}, tp, true);
                    }
                    sparse_heads(live + 1, n, q, gate, keys, values, all, packed, alloc, compact_four_cores(n, pos));
                } else {
                    const auto gated = alloc(n * 512);
                    const auto tmp = alloc(sdpa_compute_tmp_v16_size(cfg, n) * 16);
                    if (!early) {
                        const auto masks = alloc(tp * context);
                        const auto offsets = bias + 2 * (pool_size + context);
                        // Only the first n ranks contribute a mask. The score and
                        // sort kernels keep the single-query geometry on every rank.
                        const auto query = alloc(16 * 128), mask = alloc(context);
                        rpu_launch_fill_spm_kernel(query, 16 * 128, c10::Half(0.f), tp);
                        rpu_launch_spm_local_shard_copy_kernel(queries, 512, 1024, query, tp);
                        score_blocks(query, pos + n - 1, live, bias, blocks, mask, alloc);
                        gather(mask, masks, context);
                        const int lines = n * context / 16;
                        rpu_launch_gather_fp16_spm_kernel(masks, offsets, packed, lines, 16, 0, lines, tp);
                    }
                    rpu_launch_sdpa_spm_dispatch(cfg.kernel, state[idx], state[idx+1], 4, 0.0625,
                                                 q-base, gated-base, tmp-base, packed-base,
                                                 n, 16, tp, 256, pos+n, tp, tp);
                    rpu_launch_eltwise_unary_spm_kernel(gate, gate, n*512, ValuOpType::SIGMOID, false, tp);
                    rpu_launch_eltwise_binary_spm_kernel(gated, gate, gated, n*512, ValuOpType::MUL);
                    gather(gated, all, 512, n);
                }
                decode_projection(all, layer.mixer[1], part, n, hidden, 4096, &quant, 2);
                gather(part, y, hidden / tp, n);
            }
        }
        inject_streams(streams, y, alpha, alloc, n);
        hc_tile(streams, layer.after, u, alpha, live+4, alloc, n);
        const int batch = custom_routes() ? n : 1;
        for (int first = 0; first < n; first += batch) {
            SpmAllocator::ScopedTemporary row;
            const int offset = first * hidden * 2;
            stack_moe(u + offset, y + offset, ids, layer, alloc, batch, 0, false,
                      verify_k256_ && batch == 2);
        }
        inject_streams(streams, y, alpha, alloc, n);
    }
