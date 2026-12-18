    template<class Kernel>
    static void set_hc_gate4_regs(Kernel* kernel, uint32_t input, uint32_t output) {
        rpu_pl_tiling::set_parallel_linear_w4_group_regs(*kernel, {
            {input, 0, output, 0, 1, 48, 8192, 0, 8, 16384, 96, 0, 1, 1},
            32, 256, 4096, 0, false});
        TORCH_CHECK(kernel->set_regs(64, uint16_t{2}) == 0 &&
                        kernel->set_regs(65, uint16_t{1}) == 0 &&
                        kernel->set_regs(66, uint16_t{1}) == 0,
                    "Qwen4 HC M1 grid register setup failed");
    }

    template<class Kernel>
    static void set_hc_up_regs(Kernel* kernel, uint32_t input, uint32_t output) {
        rpu_pl_tiling::set_parallel_linear_w4_group_regs(*kernel, {
            {input, 0, output, 0, 1, 1024, 256, 0, 8, 512, 2048, 0, 1, 1},
            32, 8, 65536, 0, false});
        TORCH_CHECK(kernel->set_regs(64, uint16_t{8}) == 0 &&
                        kernel->set_regs(65, uint16_t{1}) == 0 &&
                        kernel->set_regs(66, uint16_t{1}) == 0,
                    "Qwen4 HC up M1 grid register setup failed");
    }

    template<class Kernel>
    static void set_k2048_regs(Kernel* kernel, uint32_t input, uint32_t output, bool qkv) {
        const uint16_t width = qkv ? 1152 : 1600;
        const uint16_t tiles = width / 64;
        rpu_pl_tiling::set_parallel_linear_w4_group_regs(*kernel, {
            {input, 0, output, 0, 1, width, 2048, 0, 8, 4096, 2u * width, 0, 1, 1},
            32, 64, 4096u * tiles, 0, false});
        TORCH_CHECK(kernel->set_regs(64, tiles) == 0 &&
                        kernel->set_regs(65, uint16_t{1}) == 0 &&
                        kernel->set_regs(66, uint16_t{1}) == 0,
                    "Qwen4 K2048 projection grid register setup failed");
    }

    // All specializations use the signed G32 graph address slots. Census
    // is handled by the regular projection path. Keep both DDR owners live.
    enum class M1Projection { Gate, Up, K2048 };
    static void launch_m1_projection(const at::Tensor& w, const at::Tensor& s,
                                     uint32_t input, uint32_t output, M1Projection op,
                                     std::optional<uint32_t> alpha = std::nullopt) {
        const bool up = op == M1Projection::Up, k2048 = op == M1Projection::K2048;
        const auto id = k2048 ? KernelId::PL_U_INT4_ACC32_M32N64K768
                           : up ? KernelId::PL_U_INT4_ACC32_M112N128K256
                                : KernelId::PL_U_INT4_ACC32_M64N32K768;
        auto& graph = RpuKernelGraph::active();
        auto writer = graph.stage_kernel_ddr_registers(id, {
            {{GraphDdrRegisterRole::PackedInt4ModelWeight, GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3}, w},
            {{GraphDdrRegisterRole::PerGroupScale, GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21}, s},
        });
        TORCH_CHECK(rhino_lkn::RpuGetDevAddr(w.data_ptr()) % 256 == 0 &&
                        rhino_lkn::RpuGetDevAddr(s.data_ptr()) % 4096 == 0,
                    "Unaligned Qwen4 W4 operands");
        rpu_ddr_flush(w.data_ptr());
        rpu_ddr_flush(s.data_ptr());
        auto* kernel = graph.get_kernel_reset(alpha ? "qwen4_hc_silu_up_m1" :
                                              k2048 ? "qwen4_gdn_in_m1" :
                                              up ? "qwen4_hc_up_m1" : "qwen4_hc_w4a16_m1_gate4");
        TORCH_CHECK(kernel, "Missing Qwen4 W4 M1 kernel");
        if (k2048)
            set_k2048_regs(kernel, input, output, w.size(0) == 9216);
        else if (up)
            set_hc_up_regs(kernel, input, output);
        else
            set_hc_gate4_regs(kernel, input, output);
        // The fused HC program uses the unused bias pair for the local gates.
        if (alpha) rpu_pl_tiling::set_u32_reg_pair(*kernel, 6, *alpha);
        writer.write(*kernel);
        auto* queue = GET_QUEUE(tp);
        queue->set_broadcast_mode(true);
        queue->enqueu_kernel(*kernel, {static_cast<uint16_t>(k2048 ? w.size(0) / (tp * 64) : up ? 8 : 2), 1, 1}, qwen4::ranks(tp));
    }

    // GDN and shared-KV QKV have 25 and 18 full N64 tiles per rank.
    static void launch_k2048(uint32_t input, const Projections& q, uint32_t output, int n) {
        const auto& w = q.at(0);
        const auto& s = q.at(1);
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.dim() == 2 &&
                        w.is_contiguous() && w.scalar_type() == at::kByte &&
                        (n == 12800 || n == 9216) && w.size(0) == n && w.size(1) == 1024 &&
                        s.device() == w.device() && s.dim() == 2 && s.is_contiguous() &&
                        s.scalar_type() == at::kHalf && s.size(0) == 32 && s.size(1) == 2 * n,
                    "Invalid Qwen4 W4 G32 K2048 matrix or scales");
        launch_m1_projection(w, s, input, output, M1Projection::K2048);
    }

    // The HC matrix has 32 bottleneck channels and four gate channels per
    // rank. Its last 28 physical rows are padding. The M1-only kernel reads
    // the first four threads of the second N32 block, producing one gate
    // vector at offset 32. Keep both packed owners and their DDR steps.
    static void launch_hc_gate4(uint32_t input, const Projections& hc, uint32_t output) {
        const auto& w = hc[1];
        const auto& s = hc[2];
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.dim() == 2 &&
                        w.is_contiguous() && w.scalar_type() == at::kByte &&
                        w.size(0) == 512 && w.size(1) == 4096 &&
                        s.device() == w.device() && s.dim() == 2 && s.is_contiguous() &&
                        s.scalar_type() == at::kHalf && s.size(0) == 32 && s.size(1) == 4096,
                    "Invalid Qwen4 W4 G32 HC matrix or scales");
        launch_m1_projection(w, s, input, output, M1Projection::Gate);
    }

    // Each rank owns 1024 outputs. Eight full N128 tiles consume one
    // contiguous K256 row. Scale groups advance by 65536 bytes after K128.
    static void launch_hc_up(uint32_t input, const Projections& hc, uint32_t output,
                             std::optional<uint32_t> alpha = std::nullopt) {
        const auto& w = hc[3];
        const auto& s = hc[4];
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.dim() == 2 &&
                        w.is_contiguous() && w.scalar_type() == at::kByte &&
                        w.size(0) == 8192 && w.size(1) == 128 &&
                        s.device() == w.device() && s.dim() == 2 && s.is_contiguous() &&
                        s.scalar_type() == at::kHalf && s.size(0) == 32 && s.size(1) == 2048,
                    "Invalid Qwen4 W4 G32 HC up matrix or scales");
        launch_m1_projection(w, s, input, output, M1Projection::Up, alpha);
    }

    // The two independent projections of the normalized streams share one
    // read. Each rank emits its 32 bottleneck channels and a 16-wide gate tile.
    template<class Alloc>
    static uint32_t packed_mix(uint32_t z, const Projections& hc, uint32_t alpha,
                               Alloc alloc, int rows, bool gate4_m1 = false) {
        const int stride = hc[1].size(0) / tp;
        const auto joined = alloc(rows * stride);
        const auto all = alloc(rows * 256), out = alloc(rows * 1024);
        if (gate4_m1 && rows == 1 && stride == 64 && hc[1].scalar_type() == at::kByte)
            launch_hc_gate4(z, hc, joined);
        else
            decode_projection(z, hc[1], joined, rows, tp * stride, 8192, &hc, 1);
        // Keep peer shards live until every receiver has gathered all 256
        // channels. Only CTA zero writes the receiver's four gate values.
        const bool silu_up = gate4_m1 && rows == 1 && stride == 64 &&
            hc[1].scalar_type() == at::kByte && hc[3].scalar_type() == at::kByte &&
            ((joined | out | alpha) & 31u) == 0 &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_silu_up_m1");
        if (silu_up) {
            graph_dma::emit_barrier(0, 0);
            launch_hc_up(joined, hc, out, alpha);
            graph_dma::emit_barrier(0, 0);
            return out;
        }
        constexpr bool fuse = true;
        const bool hc_silu = gate4_m1 && rows == 1 && stride == 64 &&
            ((joined | all | alpha) & 31u) == 0 &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_silu_m1");
        if (hc_silu) {
            // Keep the 256 gathered values in VLM through all HIGH SiLU stages.
            peer_read("qwen4_hc_silu_m1", 1, {joined, all, alpha}, stride);
        } else if (fuse && rows <= 4) {
            // Fetch the 32 useful columns directly from the projected
            // shards. Reuse the wait for the independent local gate.
            const auto gain = rows == 1 ? alpha : alloc(rows * 16);
            peer_read("qwen4_hc_gather_projection_gates", rows, {joined, all, gain}, stride);
            if (rows > 1)
                rpu_launch_slice_spm_kernel(gain, alpha, {rows,16}, {rows,4}, {0,0}, tp, true);
        } else {
            const auto part = rows == 1 ? joined : alloc(rows * 32);
            const auto gates = rows == 1 ? joined + 64 : alpha;
            if (rows > 1) {
                rpu_launch_slice_spm_kernel(joined, part, {rows,stride}, {rows,32}, {0,0}, tp, true);
                rpu_launch_slice_spm_kernel(joined, alpha, {rows,stride}, {rows,4}, {0,32}, tp, true);
            }
            const auto n = rows == 1 ? 16 : rows * 4;
            // The common 1/4 multiplier is folded into the joined weights.
            rpu_launch_eltwise_unary_spm_kernel(gates, alpha, n, ValuOpType::SIGMOID, false, tp);
            rpu_launch_eltwise_binary_scalar_spm_kernel(alpha, c10::Half(2.f), alpha, n, ValuOpType::MUL, tp);
            gather(part, all, 32, rows);
        }
        if (!hc_silu)
            rpu_launch_eltwise_unary_spm_kernel(all, all, rows * 256, ValuOpType::SILU,
                                                GeluMode::NONE, tp, RpuUnaryPrecision::HIGH);
        if (gate4_m1 && rows == 1 && stride == 64 && hc[3].scalar_type() == at::kByte &&
            ((all | out) & 31u) == 0 &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_up_m1"))
            launch_hc_up(all, hc, out);
        else
            decode_projection(all, hc[3], out, rows, 8192, 256, &hc, 3);
        return out;
    }

    // Each rank needs just its own 256 columns of each normalized stream.
    // Preserve the (0+2)+(1+3) reduction before exchanging the folded row.
    template<class Alloc>
    static void shard_fold(uint32_t z, uint32_t part, uint32_t out, const at::Tensor& columns,
                           Alloc alloc, int rows) {
        constexpr int width = hidden / tp;
        const int span = rows * width;
        if (qwen4::vector_enabled()) {
            const auto folded = alloc(span);
            qwen4::launch_local("qwen4_hc_blend_streams", rows, {z, part, folded});
            gather(folded, out, width, rows);
            return;
        }
        const auto local = alloc(4 * span);
        const int words = rows * 8;
        const auto indices = alloc(words);
        rpu_launch_ddr_scatter_spm_dma(columns, 0, words, 2048, indices, tp);
        rpu_launch_gather_fp16_spm_kernel(z, indices, local, rows * 4 * tp, width, 0, rows * 4, tp);
        rpu_launch_eltwise_unary_spm_kernel(part, part, 4 * span, ValuOpType::SIGMOID, false, tp);
        rpu_launch_eltwise_binary_spm_kernel(local, part, local, 4 * span, ValuOpType::MUL);
        rpu_launch_permute3d_spm_kernel(local, part, rows, 4, width, {1,0,2}, tp);
        const auto sum = reduce_rows(part, 4, alloc, span);
        rpu_launch_eltwise_binary_scalar_spm_kernel(
            sum, c10::Half(0.25f), sum, span, ValuOpType::MUL, tp);
        gather(sum, out, width, rows);
    }

    template<class Alloc>
    static bool hc_four(uint32_t x, uint32_t z, uint32_t gamma, uint64_t* norm_live,
                        Alloc alloc, int rows, const at::Tensor* fixed_norm = nullptr, bool m1 = false) {
        constexpr bool enabled = true;
        if (!enabled || rows > 4) return false;
        SpmAllocator::ScopedTemporary scope;
        constexpr int streams = 4;
        const int span = rows * hidden;
        const auto local = alloc(span), norm = alloc(span);
        if (fixed_norm)
            rpu_launch_ddr_scatter_spm_dma(*fixed_norm, 0, hidden, 2 * hidden, gamma, streams);
        else
            rpu_launch_ddr_scatter_spm_dma_mutable(norm_live, 0, hidden, 2 * hidden, gamma, streams);
        auto source = x;
        if (rows > 1) {
            source = alloc(streams * span);
            rpu_launch_permute3d_spm_kernel(x, source, rows, streams, hidden, {1,0,2}, streams);
        }
        const bool direct = m1 && rows == 1 && ((x | z | gamma | norm) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active();
        if (direct && rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_norm_m1")) {
            qwen4::launch_local("qwen4_hc_norm_m1", 1, {x, norm, gamma}, std::nullopt, streams);
        } else {
            rpu_launch_spm_local_shard_copy_kernel(source, span, 2 * span, local, streams);
            rpu_launch_rmsnorm_spm_kernel(local, norm, gamma, rows, hidden, 1e-6,
                                         RpuRmsNormSpmRoute::NEWTON, streams);
        }
        if (direct && rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_gather_m1"))
            peer_read("qwen4_hc_gather_m1", 8, {norm, z});
        else
            peer_read("qwen4_hc_gather_streams", rows * 32, {norm, z});
        return true;
    }

    template<class Alloc>
    static uint32_t stack_hc(uint32_t x, const std::vector<at::Tensor>& hc,
                             uint32_t injection, uint64_t* norm_live, Alloc alloc, bool gate4_m1 = false, bool fixed_weights = false) {
        constexpr int streams = 4, width = streams * hidden;
        const auto gamma = alloc(width), normalized = alloc(width);
        if (!hc_four(x, normalized, gamma, norm_live, alloc, 1, fixed_weights ? &hc[0] : nullptr, gate4_m1)) {
            if (fixed_weights)
                rpu_launch_ddr_broadcast_spm_dma(hc[0], 0, width, gamma, tp);
            else
                rpu_launch_ddr_broadcast_spm_dma_mutable(norm_live, 0, width, gamma, tp);
            for (int off = 0; off < width * int(sizeof(c10::Half)); off += hidden * sizeof(c10::Half))
                rpu_launch_rmsnorm_spm_kernel(x + off, normalized + off, gamma + off, 1, hidden, 1e-6,
                                             RpuRmsNormSpmRoute::NEWTON, tp);
        }
        uint32_t projected = 0;
        if (hc.size() > 4) {
            projected = packed_mix(normalized, hc, injection, alloc, 1, gate4_m1);
        } else {
            const auto logits = alloc(16);
            rpu_launch_linear_spm_to_spm_kernel(normalized, hc[3], logits, 1, tp * 16, width, 1, tp);
            injection_gates(logits, injection, 16);
        }
        // hc_four has replicated all four normalized streams. Read only the
        // published projection shards and write each receiver's local row.
        if (gate4_m1 && projected && hc.size() == 6 && qwen4::vector_enabled() &&
            ((normalized | projected) & 31u) == 0 &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_hc_blend_m1")) {
            const auto out = alloc(hidden);
            peer_read("qwen4_hc_blend_m1", 8, {normalized, projected, out});
            return out;
        }
        return fold_streams(normalized, hc, alloc, projected);
    }

    template<class Alloc>
    static void inject_streams(uint32_t x, uint32_t y, uint32_t injection, Alloc alloc, int rows = 1) {
        const int streams = 4 * rows;
        if (qwen4::vector_enabled()) {
            const bool full_row = rows >= 8;
            qwen4::launch_local(full_row ? "qwen4_hc_add_residual_row" : "qwen4_hc_add_residual_slice",
                                full_row ? rows : rows * 8, {x, y, injection});
            return;
        }
        const auto replicated = alloc(streams * hidden);
        rpu_launch_tile_spm_kernel(y, replicated, rows, 1, hidden, 1, 4, 1, tp);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(injection, replicated, replicated, streams, hidden,
                                                     c10::Half(1.f), ValuOpType::MUL, false, tp);
        rpu_launch_eltwise_binary_spm_kernel(x, replicated, x, streams * hidden, ValuOpType::ADD, c10::Half(1.f), tp);
    }

    static bool custom_routes() {
        constexpr bool enabled = true;
        return enabled;
    }

    // Overlap the next GDN state read with the current row's SPM-only
    // routing work. Stream zero stays free to run softmax, TopK and routing.
    struct GdnRead {
        const uint64_t* live;
        uint32_t bank;

        void start() const {
            constexpr size_t bytes = bank_size * sizeof(c10::Half);
            constexpr size_t lanes = tp - 1;
            const auto offset = bank - SPM_ALLOC.addr(0, 0);
            // Balance the eight contiguous shards over seven DMA channels.
            // Split at local SPM boundaries and keep each piece 256B aligned.
            size_t at = 0;
            for (size_t ch = 1; ch <= lanes; ++ch) {
                graph_dma::emit_barrier(2 * ch, 0);
                const size_t end = (ch * tp * bytes / lanes / 256) * 256;
                while (at < end) {
                    const size_t within = at % bytes;
                    const size_t size = std::min(bytes - within, end - at);
                    graph_dma::emit_mutable_src(live, at, SPM_ALLOC.addr(at / bytes, offset + within),
                                                size, ch);
                    at += size;
                }
            }
        }

        void join() const {
            for (int ch = 1; ch < tp; ++ch) graph_dma::emit_barrier(0, 2 * ch);
        }
    };

    template<class Alloc>
    static void moe_select(uint32_t input, const StackLayer& layer, uint32_t ids, uint32_t joint,
                           uint32_t partial, uint32_t logits, uint32_t probabilities, uint32_t scores,
                           uint32_t selected, int rows, Alloc allocate, const GdnRead* read = nullptr,
                           bool sorted_top8 = false) {
        constexpr int local_experts = experts / tp;
        if (layer.router.scalar_type() != at::kChar) {
            rpu_launch_linear_spm_to_spm_kernel(input, layer.router, partial, rows, experts, hidden, 1, tp);
        } else {
            rpu_launch_linear_spm_to_spm_acc16_kernel(input, layer.router, joint, rows, 384, hidden,
                                                     1, tp, 0, layer.gate, 0, 0, true);
            if (rows != 1)
                rpu_launch_slice_spm_kernel(joint, partial, {rows,48}, {rows,local_experts}, {0,0}, tp, true);
        }
        // The next GDN bank owns a distinct allocation. Its seven DMA
        // streams can overlap the local router gather and the selection.
        if (read) read->start();
        gather(partial, logits, local_experts, rows);
        rpu_launch_softmax_c16_spm_kernel(logits, probabilities, rows, experts, tp);
        if (sorted_top8) {
            // Emit the eight probabilities in expert order and raw uint16 IDs.
            qwen4::launch_local("qwen4_moe_top8_m1", 1, {probabilities, ids, scores, selected});
            return;
        }
        auto top = [&](uint32_t prob, int count, uint32_t values, uint32_t indices) {
            rpu_launch_moe_topk_scalar_fp16_spm_kernel(prob, ids, values, indices,
                                                       count, experts, routes, true, false, tp);
        };
        if (rows < 64) {
            top(probabilities, rows, scores, selected);
            return;
        }
        SpmAllocator::ScopedTemporary local;
        const int per_rank = rows / tp, elements = per_rank * experts;
        const auto stripe = allocate(elements), values = allocate(per_rank * 16), indices = allocate(per_rank * 16);
        rpu_launch_spm_local_shard_copy_kernel(probabilities, elements, 2*elements, stripe, tp);
        top(stripe, per_rank, values, indices);
        gather(values, scores, per_rank*routes);
        gather(indices, selected, per_rank*routes);
    }

    template<class Alloc>
    static void moe_shared(uint32_t input, const StackLayer& layer, uint32_t joint,
                           uint32_t output, int rows, Alloc allocate, bool indexed_m1 = false) {
        SpmAllocator::ScopedTemporary shared;
        const bool packed = layer.router.scalar_type() == at::kChar;
        auto gates = packed ? joint + 2*32 : allocate(rows*16);
        const auto local_gate_up = allocate(rows*128), gate_up = allocate(rows*1024);
        const auto product = allocate(rows*512), local_down = allocate(rows*hidden/tp);
        if (!packed)
            rpu_launch_linear_spm_to_spm_kernel(input, layer.gate, gates, rows, 128, hidden, 1, tp);
        if (rows > 1) {
            const auto table = packed ? joint : gates;
            gates = allocate(rows);
            rpu_launch_slice_spm_kernel(table, gates, {rows,packed ? 48 : 16}, {rows,1},
                                       {0,packed ? 32 : 0}, tp, true);
        }
        const bool fuse_gate = indexed_m1 && packed && rows == 1 &&
            ((gates | local_down | output) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_moe_shared_gate_m1");
        if (!fuse_gate)
            rpu_launch_eltwise_unary_spm_kernel(gates, gates, rows > 1 ? rows : 16,
                                               ValuOpType::SIGMOID, false, tp);
        const auto* weights = layer.shared.empty() ? nullptr : &layer.shared;
        decode_projection(input, layer.gu, local_gate_up, rows, 1024, hidden, weights, 0);
        // TP8 splits the four gate shards and four up shards across
        // paired ranks. Each receiver forms a complete local product.
        const bool fused_product = indexed_m1 && rows == 1 &&
            ((local_gate_up | product) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_moe_shared_silu_m1");
        if (fused_product) {
            peer_read("qwen4_moe_shared_silu_m1", 2, {local_gate_up, product});
        } else {
            gather(local_gate_up, gate_up, 128, rows);
            rpu_launch_silu_mul_exact_strided_spm_kernel(gate_up, product, rows, 512, tp);
        }
        decode_projection(product, layer.down, local_down, rows, hidden, 512, weights, 2);
        if (fuse_gate) {
            // Every receiver applies its own first gate to all eight peer shards.
            peer_read("qwen4_moe_shared_gate_m1", 8, {local_down, gates, output});
            return;
        }
        gather(local_down, output, hidden/tp, rows);
        rpu_launch_eltwise_binary_Nx1_NxC_spm_kernel(gates, output, output, rows, hidden,
                                                    c10::Half(1.f), ValuOpType::MUL, false, tp);
    }

    // One row per (token, expert) assignment. Once the fused gate/up
    // projection is complete, its input can hold the down projection.
    static void grouped_expert_mlp(const Projections& weights, uint32_t counts, int rows,
                                   uint32_t activations, uint32_t gate_up, uint32_t gated,
                                   std::optional<uint32_t> destination = std::nullopt) {
        constexpr int gate_columns = 128, product_columns = gate_columns / 2;
        rpu_launch_grouped_parallel_linear_uint4_spm_kernel(
            activations, weights[0], counts, weights[1], weights[2], gate_up,
            gate_columns, hidden, experts, true, tp, gate_columns, rows);
        rpu_launch_silu_mul_exact_strided_spm_kernel(gate_up, gated, rows, product_columns, tp);
        rpu_launch_grouped_parallel_linear_uint4_spm_kernel(
            gated, weights[3], counts, weights[4], weights[5], destination.value_or(activations),
            hidden, product_columns, experts, false, tp, product_columns, rows);
    }

    template<class Alloc>
    static void stack_moe(uint32_t x, uint32_t y, uint32_t ids,
                          const StackLayer& w, Alloc alloc, int t = 1,
                          uint32_t token_table = 0, bool indexed_m1 = false,
                          bool verify_k256 = false, const GdnRead* read = nullptr,
                          bool identity_ids = false) {
        const int r = t * routes;
        const bool packed_router = w.router.scalar_type() == at::kChar;
        const auto joint = packed_router ? alloc(t * 48) : 0;
        const auto local = packed_router && t == 1 ? joint : alloc(t * 32);
        const auto logits = alloc(t * experts);
        const auto probs = alloc(t * experts);
        auto scores = alloc(t * 16);
        auto selected = alloc(t * 16);
        const auto counts = alloc(experts);
        const auto tokens = alloc(t * 16);
        uint32_t inverse = 0;
        const bool single = t == 1 && custom_routes();
        const bool sorted_top8 = indexed_m1 && single && ((probs | ids | scores | selected) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_moe_top8_m1");
        moe_select(x, w, ids, joint, local, logits, probs, scores, selected, t, alloc, read, sorted_top8);
        const bool combine = (t == 64 || t == 128) && qwen4::vector_enabled();
        constexpr bool bins = true;
        const bool counting = combine && bins;
        const auto rank = combine ? alloc(r) : 0;
        if (t == 1 && !single) {
            rpu_launch_moe_topk_scalar_fp16_spm_kernel(
                selected, scores, selected, scores, 1, routes, routes, false, false, tp);
            rpu_launch_fill_spm_kernel(tokens, 16, c10::Half(0.f), tp);
        } else if (!sorted_top8 && (single || t == 2 || t == 4)) {
            // Group by expert for the GEMMs and keep per-token expert order
            // for probability normalization and the final binary reduction.
            const auto sorted = alloc(std::max(r, 16)), ordered = alloc(std::max(r, 16));
            if (!single) inverse = alloc(2 * r);
            const char* name = single ? "qwen4_moe_route_one_row" : (t == 2 ? "qwen4_moe_route_two_rows" : "qwen4_moe_route_four_rows");
            // Only lanes 0..7 of the first CTA emit the ordered IDs, scores
            // and token IDs. The other CTAs only fill the unused count table.
            const int blocks = indexed_m1 ? 1 : (single ? 16 : t / 2);
            qwen4::launch_local(name, blocks,
                                {selected, scores, sorted, ordered, tokens, single ? counts : inverse});
            selected = sorted;
            scores = ordered;
        } else if (!sorted_top8) {
            // The wide vector path carries (token, expert order) through the
            // expert grouping. Each of the eight experts owns one output slot.
            const auto keys = combine ? alloc(r) : token_table;
            if (combine) qwen4::launch_local("qwen4_moe_order_token_routes", r / 16, {selected, keys});
            if (counting) {
                // 32 routes per stripe. Exclusive offsets place equal
                // experts together without sorting the full key/value set.
                SpmAllocator::ScopedTemporary scratch;
                const auto hist = alloc(256 * 32), offset = alloc(256 + 16);
                const auto local_order = alloc(r), totals = alloc(16), last = alloc(16);
                rpu_launch_fill_spm_kernel(hist, 256 * 32, c10::Half(0.f), tp);
                qwen4::launch_local("qwen4_moe_stripe_histogram", r / 512, {selected, hist, local_order});
                qwen4::launch_local("qwen4_moe_prefix_scan", 16, {hist, hist, counts}, 256);
                qwen4::launch_local("qwen4_moe_prefix_scan", 1, {counts, offset, totals}, 16);
                qwen4::launch_local("qwen4_moe_prefix_scan", 1, {totals, offset + 2 * 256, last}, 1);
                qwen4::launch_local("qwen4_moe_scatter_sorted_routes", r / 16, {keys, local_order, hist, offset, tokens, selected});
            } else {
                rpu_launch_moe_topk_by_kvsort_fp16_spm_kernel(
                    selected, keys, selected, tokens, 0, 0, 1, r, r, false, tp);
            }
        }
        if (!single && !counting)
            rpu_launch_moe_bincount_scalar_spm_kernel(
                selected, selected, counts, r, experts, true, true, tp);
        // Only an identity ID table lets us bypass the probability lookup.
        const bool fused_reduce = sorted_top8 && identity_ids && qwen4::vector_enabled() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_moe_reduce_m1");
        if (!fused_reduce)
            rpu_launch_moe_topk_prob_norm_fp16_spm_kernel(probs, scores, probs, t, experts, routes, tp);

        if (read) read->join();
        const auto residual = alloc(t * hidden);
        moe_shared(x, w, joint, residual, t, alloc, indexed_m1);
        // The grouped down projection consumes only product. Reuse the
        // shuffled rows for its output and the not-yet-live destination
        // for gate, up and product. This bounds TP-local storage for T128.
        const auto expanded = alloc(r * hidden);
        const auto gu = t == 128 ? y : alloc(r * 128);
        const auto product = t == 128 ? y + r * 128 * 2 : alloc(r * 64);
        if (t == 1) {
            if (!indexed_m1)
                rpu_launch_tile_spm_kernel(x, expanded, 1, 1, hidden, 1, routes, 1, tp);
        } else {
            const auto indices = alloc(2 * r);
            if (combine)
                qwen4::launch_local("qwen4_moe_build_gather_indices", r / 16, {tokens, selected, probs, indices, rank, scores});
            else
                rpu_launch_cast_uint16_int32_spm_kernel(tokens, indices, r, tp);
            rpu_launch_gather_fp16_spm_kernel(x, indices, expanded, t, hidden, 0, r, tp);
        }
        if (indexed_m1) {
            TORCH_CHECK(single && r == 8 && !verify_k256, "indexed expert path requires sorted single-row routes");
            const auto& weights = w.experts_w;
            rpu_launch_qwen4_m1_indexed_uint4_spm_kernel(
                x, weights[0], selected, weights[1], weights[2], gu, true);
            rpu_launch_silu_mul_exact_strided_spm_kernel(gu, product, 8, 64, tp);
            rpu_launch_qwen4_m1_indexed_uint4_spm_kernel(
                product, weights[3], selected, weights[4], weights[5], expanded, false);
        } else if (verify_k256) {
            TORCH_CHECK(t == 2 && r == 16, "paired verification requires 16 expert assignments");
            // The verification kernels consume counts, not the M1 sorted ID array.
            const auto& weights = w.experts_w;
            rpu_launch_qwen4_verify_pair_uint4_spm_kernel(
                expanded, weights[0], counts, weights[1], weights[2], gu, true);
            rpu_launch_silu_mul_exact_strided_spm_kernel(gu, product, r, 64, tp);
            rpu_launch_qwen4_verify_pair_uint4_spm_kernel(
                product, weights[3], counts, weights[4], weights[5], expanded, false);
        } else {
            grouped_expert_mlp(w.experts_w, counts, r, expanded, gu, product);
        }

        uint32_t partial;
        if (combine) {
            // The input is dead once every expert has read its rows.
            partial = x;
            qwen4::launch_local("qwen4_moe_reduce_expert_rows", t, {expanded, rank, scores, partial});
        } else if (fused_reduce) {
            partial = alloc(t * hidden);
            TORCH_CHECK(((expanded | partial) & 31u) == 0, "Unaligned Qwen4 M1 expert rows");
            qwen4::launch_local("qwen4_moe_reduce_m1", 8, {expanded, scores, partial});
        } else if ((single || inverse) && qwen4::vector_enabled()) {
            partial = alloc(t * hidden);
            const auto order = inverse ? inverse : selected;
            qwen4::launch_local("qwen4_moe_reduce_short_batch", t * 8,
                                {expanded, order, selected, probs, partial});
        } else {
            rpu_launch_moe_gather_mul_v2_fp16_spm_kernel(
                expanded, probs, tokens, selected, expanded, t, experts, r, hidden, tp);
            if (t == 1) {
                partial = reduce_rows(expanded, routes, alloc);
            } else if (inverse) {
                const auto ordered = alloc(r * hidden);
                rpu_launch_gather_fp16_spm_kernel(expanded, inverse, ordered, r, hidden, 0, r, tp);
                partial = reduce_rows(ordered, routes, alloc, t * hidden);
            } else {
                partial = t == 128 ? x : alloc(t * hidden);
                rpu_launch_fill_spm_kernel(partial, t * hidden, c10::Half(0.f), tp);
                rpu_launch_scatternd_add_u16_fp16_spm_kernel(partial, tokens, expanded, t, r, hidden, tp);
            }
        }
        rpu_launch_all_reduce_sum_residual_kernel(partial, residual, y, t, hidden, tp, tp);
    }

    // The optional shifted MTP layer follows the forty target layers.
    // Its full attention uses index slot 10, following target slots 0..9.
    static bool full_attention(int64_t i) {
        return i == target_layers || i % attention_period == attention_period - 1;
    }

    static void check_projections(const std::vector<Projections>& weights, at::Device dev, bool packed) {
        TORCH_CHECK((weights.size() == 40 || (packed && weights.size() == 41)) &&
                    (!packed || weights.front().size() == 16),
                    "invalid Qwen4 projection table count");
        const bool compact = packed && weights.front()[4].scalar_type() == at::kByte;
        const bool w4 = !weights.front().empty() && weights.front()[0].scalar_type() == at::kByte;
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& rows = weights[i];
            const bool full = full_attention(i);
            const int base = full && !packed ? 6 : 4;
            const bool draft_kv = i == 40 && packed && w4 && rows.size() == 18;
            TORCH_CHECK(draft_kv || rows.size() == static_cast<size_t>(base + (packed ? 12 : 0)),
                        "incomplete Qwen4 quantized layer");
            auto check = [&](int slot, int outputs, int inputs) {
                const auto& matrix = rows[slot];
                const auto& scales = rows[slot + 1];
                const bool nibbles = (slot < base || slot == 16) ? w4 : compact;
                const int pitch = nibbles ? inputs / 2 : inputs;
                check_weight(matrix, dev, nibbles ? at::kByte : at::kChar);
                check_weight(scales, dev, at::kHalf);
                const bool scale_shape = nibbles
                    ? scales.sizes() == at::IntArrayRef({32, outputs * (inputs / 32) / 32})
                    : scales.sizes() == at::IntArrayRef({outputs});
                // retain_linear_quant_scale may narrow aligned backing storage.
                // The DMA contract is on the effective TP8 address.
                const bool scale_base = nibbles ? devaddr(scales) % (tp * 512) == 0
                                                : !scales.storage_offset();
                TORCH_CHECK(scale_shape && !matrix.storage_offset() && scale_base &&
                            matrix.sizes() == at::IntArrayRef({outputs, pitch}),
                            "invalid Qwen4 quantized weight or scale at layer ", i,
                            " slot ", slot, " matrix ", matrix.sizes(), " scales ", scales.sizes(),
                            " scale offset ", scales.storage_offset());
            };
            const bool share = packed && w4 && full && i < 40 && shared_kv(&rows);
            check(0, full ? (packed && !share ? 12288 : 9216) : (packed ? 12800 : 12288), hidden);
            check(2, hidden, 4096);
            if (full && !packed) check(4, 12288, hidden);
            if (packed) {
                for (int j : {base, base + 4}) {
                    check(j, compact ? 512 : 384, 8192);
                    check(j+2, 8192, 256);
                }
                check(base+8, 1024, hidden);
                check(base+10, hidden, 512);
                if (draft_kv) check(16, 1024, hidden);
            }
        }
    }

    enum class LayerLayout { Legacy, Packed, Sharded };
    enum class StackUse { Decode, UpdateGdn, RefreshDraft };

    template<class Alloc>
    void project_shifted_streams(uint32_t embedding, uint32_t previous, uint32_t streams,
                                 int rows, Alloc allocate) {
        SpmAllocator::ScopedTemporary scratch;
        constexpr int width = hidden / tp;
        const auto e = allocate(rows * width), h = allocate(4 * rows * width);
        const auto repeated = allocate(4 * rows * width);
        auto project = [&](uint32_t input, const at::Tensor& matrix, uint32_t out, int n) {
            rpu_launch_linear_spm_to_spm_kernel(input, matrix, out, n, hidden, hidden, 1, tp);
        };
        project(embedding, draft_embedding_, e, rows);
        project(previous, draft_hidden_, h, 4 * rows);
        rpu_launch_tile_spm_kernel(e, repeated, rows, 1, width, 1, 4, 1, tp);
        rpu_launch_eltwise_binary_spm_kernel(repeated, h, h, 4 * rows * width, ValuOpType::ADD);
        gather(h, streams, width, 4 * rows);
    }

    void install_layers(const std::vector<Projections>& layers, const at::Tensor& ids,
                        LayerLayout layout, const std::vector<Projections>* weights = nullptr) {
        std::lock_guard<std::mutex> lock(mu_);
        const bool packed = layout != LayerLayout::Legacy;
        const bool sharded = layout == LayerLayout::Sharded;
        TORCH_CHECK(stack_.empty() && !RpuKernelGraph::has_active() &&
                    (layers.size() == target_layers || (sharded && layers.size() == target_layers + 1)),
                    "Qwen4 requires a fresh owner and forty target layers with an optional draft");
        const auto dev = ids.device();
        if (packed) {
            TORCH_CHECK(slots_.empty(), "install packed Qwen4 layers before capturing graphs");
            TORCH_CHECK(weights && weights->size() == layers.size(), "missing Qwen4 layer projections");
            check_projections(*weights, dev, true);
        }
        auto half = [&](const at::Tensor& w, at::IntArrayRef shape) {
            check_layout(w, dev, at::kHalf, shape, "invalid Qwen4 stack tensor, expected ", shape, ", got ", w.sizes());
        };
        half(ids, {experts});
        const bool identity = packed && at::equal(ids.cpu(), at::arange(experts, at::TensorOptions().dtype(at::kHalf)));
        at::Tensor columns;
        if (sharded) {
            auto indices = at::arange(512 * tp, at::TensorOptions().dtype(at::kInt)).view({512, tp});
            columns = indices.t().contiguous().view(at::kHalf).to(dev);
        }
        std::vector<StackLayer> pending;
        pending.reserve(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& v = layers[i];
            const bool attention = full_attention(i);
            const int auxiliaries = attention ? 3 : 2;
            const int router = packed ? auxiliaries + 2 : 13;
            const int gate = packed ? router + 1 : 16;
            TORCH_CHECK(v.size() == size_t(gate + 7), "invalid Qwen4 stack layer ", i);
            StackLayer layer;
            const int start = packed ? 0 : 2;
            if (attention) {
                half(v[start], {512});
                for (int j = 1; j <= 2; ++j) half(v[start + j], {2064, 32});
            } else {
                half(v[start], {tp, 4, 1024});
                half(v[start + 1], {tp, 384});
            }
            if (packed) {
                const auto& quant = weights->at(i);
                layer.mixer.resize(5);
                std::copy_n(v.begin(), auxiliaries, layer.mixer.begin() + 2);
                auto hyper = [&](int norm, int projection) {
                    half(v[norm], {4, hidden});
                    Projections pack{v[norm]};
                    pack.insert(pack.end(), quant.begin() + projection, quant.begin() + projection + 4);
                    if (sharded) pack.push_back(columns);
                    return pack;
                };
                layer.before = hyper(auxiliaries, 4);
                layer.after = hyper(auxiliaries + 1, 8);
                layer.shared.assign(quant.begin() + 12, quant.begin() + 16);
            } else {
                half(v[0], {attention ? 9216 : 12288, hidden});
                if (attention) half(v[1], {hidden, 4096});
                else {
                    half(v[1], {1024, hidden});
                    half(v[4], {hidden, 4096});
                }
                auto hyper = [&](int first) {
                    half(v[first], {4, hidden});
                    half(v[first + 1], {256, 4 * hidden});
                    half(v[first + 2], {4 * hidden, 256});
                    half(v[first + 3], {128, 4 * hidden});
                    return Projections(v.begin() + first, v.begin() + first + 4);
                };
                layer.mixer.assign(v.begin(), v.begin() + 5);
                layer.before = hyper(5);
                layer.after = hyper(9);
                half(v[14], {1024, hidden});
                half(v[15], {hidden, 512});
                layer.gu = v[14];
                layer.down = v[15];
            }
            layer.router = v[router];
            layer.gate = v[gate];
            TORCH_CHECK(pending.empty() || pending.front().router.scalar_type() == layer.router.scalar_type(),
                        "mixed Qwen4 router layouts");
            if (layer.router.scalar_type() == at::kChar) {
                check_layout(layer.router, dev, at::kChar, {384, hidden}, "invalid Qwen4 joined W8 router");
                half(layer.gate, {384});
            } else {
                half(layer.router, {experts, hidden});
                half(layer.gate, {128, hidden});
            }
            layer.experts_w.assign(v.begin() + gate + 1, v.end());
            check_expert_weights(layer.experts_w, dev, true);
            pending.emplace_back(std::move(layer));
        }
        if (packed) stack_w8_ = *weights;
        stack_ = std::move(pending);
        expert_ids_ = ids;
        identity_expert_ids_ = identity;
    }

public:
    void install_stack(const std::vector<Projections>& layers, const at::Tensor& ids) {
        install_layers(layers, ids, LayerLayout::Legacy);
    }

    void install_packed_stack(const std::vector<Projections>& layers, const at::Tensor& ids,
                              const std::vector<Projections>& weights) {
        install_layers(layers, ids, LayerLayout::Packed, &weights);
    }

    void install_sharded_stack(const std::vector<Projections>& layers, const at::Tensor& ids,
                               const std::vector<Projections>& weights) {
        install_layers(layers, ids, LayerLayout::Sharded, &weights);
    }

    // Legacy prefill still needs its FP16 table alongside quantized decode.
    void install_w8(const std::vector<Projections>& weights) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(!RpuKernelGraph::has_active() && stack_w8_.empty(), "invalid Qwen4 quantized owner");
        TORCH_CHECK(stack_.size() == target_layers, "invalid Qwen4 quantized owner");
        const auto device = expert_ids_.device();
        check_projections(weights, device, false);
        stack_w8_.assign(weights.begin(), weights.end());
    }

private:
    // Raw keys occupy the suffix of the KV capacity. The first partially
    // filled block stays addressable until its entire arena is retired.
    static int64_t raw_start(const at::Tensor& keys, const at::Tensor& raw) {
        const bool compact = keys.dim() == 3;
        const auto retained = raw.size(0);
        if (!compact && retained == context) return 0;
        const int64_t capacity = compact ? keys.size(0) : std::min<int64_t>(context, 16 * keys.size(1));
        return capacity - retained;
    }

public:
    std::vector<at::Tensor> stack(const at::Tensor& x, int64_t first, int64_t count,
                                  int64_t pos, std::vector<at::Tensor> state) {
        return stack_impl(x, first, count, pos, std::move(state), StackUse::Decode);
    }

    // The first target layer and PLE projection are independent until
    // the CPU FP32 mix. Issue both in one graph with one staging buffer.
    std::vector<at::Tensor> stack_ple(const at::Tensor& embedding, const at::Tensor& lexical,
                                     const Projections& weights, int64_t pos,
                                     const at::Tensor& gdn, bool reuse) {
        check_input(embedding);
        check_input(lexical);
        TORCH_CHECK(embedding.size(1) == hidden && lexical.size(1) == hidden && weights.size() == 2,
                    "invalid Qwen4 M1 lexical projection inputs");
        return stack_impl(embedding, 0, 1, pos, {gdn},
                          reuse ? StackUse::UpdateGdn : StackUse::Decode, &weights, &lexical);
    }

    // Only the native greedy loop owns its post-prefix recurrent banks.
    // On the initial step both stack() and stack_ple() take independent snapshots.
    std::vector<at::Tensor> stack_update_gdn_(const at::Tensor& x, int64_t first, int64_t count,
                                              int64_t pos, std::vector<at::Tensor> state) {
        return stack_impl(x, first, count, pos, std::move(state), StackUse::UpdateGdn);
    }

    void install_draft_fc(const at::Tensor& embedding, const at::Tensor& hidden_fc) {
        std::lock_guard<std::mutex> lock(mu_);
        TORCH_CHECK(stack_.size() == target_layers + 1 && !draft_embedding_.defined() &&
                    !RpuKernelGraph::has_active(), "expected a fresh Qwen4 MTP stack");
        const auto dev = expert_ids_.device();
        for (const auto* weight : {&embedding, &hidden_fc})
            check_layout(*weight, dev, at::kHalf, {hidden, hidden}, "invalid Qwen4 MTP input projection");
        draft_embedding_ = embedding;
        draft_hidden_ = hidden_fc;
    }

    // Build the shifted draft's history without a vocabulary projection or
    // expert pass. The target still verifies all proposals. The input holds
    // 128 embeddings followed by the four normalized streams of each row.
    at::Tensor draft_history(const at::Tensor& x) {
        std::lock_guard<std::mutex> lock(mu_);
        constexpr int rows = 2 * T;
        const auto heads = index_head_count();
        TORCH_CHECK(!RpuKernelGraph::has_active() && draft_hidden_.defined() &&
                    stack_.size() == target_layers + 1 && stack_w8_.size() == stack_.size() &&
                    (index_weights_.size() == heads || index_weights_.size() == 2 * heads) &&
                    cpu_float(x) && x.sizes() == at::IntArrayRef({rows, 5 * hidden}), "invalid Qwen4 shifted draft block");
        const auto& layer = stack_.back();
        const auto& quant = stack_w8_.back();
        const bool kv_only = quant.size() == 18;
        const int tile = kv_only ? rows : T;
        const auto key = graph_key(22, "qwen4.draft_history", {rows, tile, tp});
        auto& slot = buffers(key, expert_ids_, rows, 5 * hidden, rows * (1024 + index_width), false);
        slot.live.front() = devaddr(layer.before.front());
        slot.publish(x);
        const StackReplay::Request replay{target_layers, 0, {}, false};
        return execute(key, slot, [&](uint32_t input, auto allocate) {
            for (int first = 0; first < rows; first += tile) {
                SpmAllocator::ScopedTemporary block;
                const auto mixed = allocate(tile * hidden);
                {
                    SpmAllocator::ScopedTemporary scratch;
                    const auto streams = allocate(4 * tile * hidden);
                    project_shifted_streams(input + 2 * first * hidden, input + 2 * (rows + 4 * first) * hidden,
                                            streams, tile, allocate);
                    hc_tile(streams, layer.before, mixed, allocate(tile * 4), slot.live.data(), allocate, tile);
                }
                const int shard = kv_only ? 128 : 512;
                const auto local = allocate(tile * shard);
                const auto packed = allocate(tile * 1024);
                if (kv_only) {
                    decode_projection(mixed, layer.mixer.front(), local, tile, 1024, hidden, &quant, 16);
                    gather(local, packed, shard, tile);
                } else {
                    const auto joined = allocate(tile * 4096), projected = allocate(tile * 1536);
                    decode_projection(mixed, layer.mixer.front(), projected, tile, 12288, hidden, &quant, 0);
                    rpu_launch_slice_spm_kernel(projected, local, {tile,1536}, {tile,512}, {0,1024}, tp, true);
                    gather(local, joined, shard, tile);
                    rpu_launch_slice_spm_kernel(joined, packed, {2 * tile,2048}, {2 * tile,512}, {0,0}, tp, true);
                }
                rpu_launch_spm_copy_ddr_dma(packed, slot.y, first * 1024, tile * 1024);
                index_projection(mixed, packed, tile, target_layers, true, allocate);
                rpu_launch_spm_copy_ddr_dma(packed, slot.y, rows * 1024 + first * index_width, tile * index_width);
            }
        }, &replay);
    }

    void correct_draft(const at::Tensor& x, int64_t pos, std::vector<at::Tensor> state) {
        stack_impl(x, target_layers, 1, pos, std::move(state), StackUse::RefreshDraft);
    }

private:
    std::vector<at::Tensor> stack_impl(const at::Tensor& x, int64_t first, int64_t count,
                                       int64_t pos, std::vector<at::Tensor> state, StackUse use,
                                       const Projections* ple = nullptr, const at::Tensor* lexical = nullptr) {
        const bool cache_only = use == StackUse::RefreshDraft;
        std::lock_guard<std::mutex> guard(mu_);
        const bool verify = x.dim() == 2 && (x.size(0) == 2 || x.size(0) == 4);
        const int rows = verify ? x.size(0) : 1;
        if (verify) {
            TORCH_CHECK(!RpuKernelGraph::has_active() && x.device().is_cpu() &&
                        x.scalar_type() == at::kFloat && x.size(1) == 8192 &&
                        !stack_.empty() && !stack_[0].shared.empty() && chunk_ids_.defined() &&
                        ((pos >= 1 && pos <= 2051 - rows) || (pos >= 2051 && pos <= context - rows) ||
                            (pos >= context && pos <= 262144 - rows)) &&
                        ((first == 0 && count == 1) ||
                         (rows == 2 && first == 1 && count == 39 && pos + rows <= context) ||
                         (first == 1 && count == 19) || (first == 20 && count == 20) ||
                         (first == 1 && count == 7) ||
                         (first >= 8 && first <= 32 && first % 8 == 0 && count == 8)),
                        "invalid Qwen4 verification range");
        } else {
            check_input(x);
        }
        if (ple) {
            TORCH_CHECK(lexical && indexed_m1_ && first == 0 && count == 1 && !verify && !stack_.empty(),
                        "Qwen4 lexical projection requires the M1 target stack");
            const auto device = expert_ids_.device();
            check_layout(ple->at(0), device, at::kChar, {5 * hidden, hidden}, "invalid Qwen4 PLE W8 weight");
            check_layout(ple->at(1), device, at::kHalf, {5 * hidden}, "invalid Qwen4 PLE W8 scale");
        }
        const bool project = !ple && x.size(1) == 5 * hidden && draft_embedding_.defined();
        const bool draft = first == 40 && count == 1 && stack_.size() == 41 &&
                           (x.size(1) == 8192 || project) && pos >= 1 && pos < 262144;
        TORCH_CHECK(verify || draft || (x.size(1) == (ple ? 1 : 4) * hidden && !stack_.empty() &&
                    pos >= 0 && pos < 262144 &&
                    first >= 0 && first < 40 && count > 0 && count <= 40 - first &&
                    (count == 1 || (first == 1 && (count == 39 || count == 2)) ||
                     (count == 3 && first % 4 == 0) ||
                     (first == 1 && count == 19) || (first == 20 && count == 20))),
                    "invalid Qwen4 stack range");
        const auto device = expert_ids_.device();
        const bool joined_m1 = indexed_m1_ && !verify && count == 39;
        const bool target_group = !verify && (count == 19 || count == 20 || joined_m1);
        const bool update_gdn = use == StackUse::UpdateGdn;
        TORCH_CHECK(!update_gdn || (indexed_m1_ && !verify && !draft &&
                    (target_group || (first == 0 && count == 1))),
                    "Qwen4 recurrent bank reuse requires a private M1 stack");
        const bool early = pos < 2051 && (target_group || draft || (verify && count > 1) ||
                           (count == 1 && full_attention(first) && state.size() == 4));
        const bool indexed_group = (verify && count > 1) || count >= 19 || full_attention(first);
        TORCH_CHECK(count != 39 || pos < context, "compact decode requires split layer groups");
        const bool compact = indexed_group && pos >= context;
        const bool sparse = early || (pos >= 2051 && indexed_group);
        TORCH_CHECK(!sparse || ((compact || pos < context) && !index_norms_.empty() &&
                    pos+rows <= cosine_.size(0)), "invalid device QSA index or position");
        int stripe = compact ? 512 : 0;
        while (compact && 4*tp*stripe < pos+1) stripe *= 2;
        TORCH_CHECK(!compact || pos+rows <= 4*tp*stripe,
                    "Qwen4 verification crosses an index stripe boundary");
        std::vector<at::Tensor> next(1);
        next.reserve(1 + count * rows);
        std::array<int, 40> index{};
        int cursor = 0;
        for (int j = 0; j < count; ++j) {
            const bool full = full_attention(first + j);
            const int n = full ? (sparse ? 4 : 2) : 1;
            TORCH_CHECK(cursor + n <= static_cast<int>(state.size()), "missing Qwen4 layer state");
            index[j] = cursor;
            for (int m = 0; m < n; ++m) {
                const auto& t = state[cursor + m];
                check_weight(t, device, at::kHalf);
                TORCH_CHECK(t.storage_offset() == 0, "expected a full Qwen4 state bank");
                if (full && m == 2) {
                    TORCH_CHECK(t.dim() == 2 && t.size(1) == 128 && t.size(0) % 4 == 0,
                                "invalid raw QSA block layout");
                    const auto begin = raw_start(state[cursor], t);
                    TORCH_CHECK(begin % 4 == 0 && begin >= 0 && begin <= pos && pos + rows <= begin + t.size(0),
                                "raw QSA suffix does not cover the requested positions");
                } else if (full && m == 3) {
                    TORCH_CHECK(t.dim() == 2 && t.size(1) == 128 &&
                                (compact ? (t.size(0) >= tp*stripe && t.size(0) <= 65536)
                                         : t.size(0) == pool_size), "invalid device QSA index state");
                } else if (full && compact) {
                    TORCH_CHECK(t.dim() == 3 && t.size(0) <= 262144 && t.size(0) >= pos + rows &&
                                t.size(1) == 2 && t.size(2) == 256,
                                "invalid compact Qwen4 stack KV");
                } else if (full) {
                    TORCH_CHECK((sparse || pos < 2051) && t.dim() == 7 &&
                                t.size(1) <= (sparse ? 2048 : 129) &&
                                t.size(1) > (pos + rows - 1) / 16 &&
                                t.sizes() == at::IntArrayRef({1,t.size(1),1,16,8,16,16}),
                                "invalid Qwen4 stack KV cache");
                } else {
                    TORCH_CHECK(t.sizes() == at::IntArrayRef({tp, bank_size}),
                                "invalid Qwen4 stack GDN state");
                    // The entire previous bank enters SPM before its writeback.
                    // The DMA slots stay mutable on both the first and later rows.
                    if (update_gdn) {
                        next.push_back(t);
                    } else {
                        for (int r = 0; r < rows; ++r) {
                            next.push_back(at::empty_like(t));
                            rpu_ddr_flush(next.back().data_ptr());
                        }
                    }
                }
            }
            if (full) {
                TORCH_CHECK(!state[cursor].is_alias_of(state[cursor + 1]) &&
                            state[cursor].sizes() == state[cursor + 1].sizes(),
                            "invalid Qwen4 KV pair");
            }
            cursor += n;
        }
        TORCH_CHECK(cursor == static_cast<int>(state.size()), "extra Qwen4 layer state");
        GraphSignature sig;
        sig.op_id = 15;
        sig.op_id_str = "qwen4.stack";
        // Fast replay must retain the weights of each verification group.
        sig.shapes = {count, verify && fast_replay_.enabled ? first : first % 4, tp,
                      !stack_w8_.empty(), sparse, rows, draft};
        if (indexed_m1_ && !verify && !draft) sig.shapes.push_back(1001);
        const bool gate4_m1 = hc_gate4_m1_ && indexed_m1_ && !verify && !draft && !cache_only &&
                              rows == 1 && !RpuKernelGraph::active().kernel_register_census_active();
        if (gate4_m1) sig.shapes.push_back(1006);
        const bool prefetch_gdn = joined_m1 && !draft && rows == 1 &&
            !RpuKernelGraph::active().kernel_register_census_active();
        if (prefetch_gdn) sig.shapes.push_back(1007);
        // Installed target weights are owned by this decoder for the graph
        // lifetime. Key their physical bases and exact layer range before
        // bypassing the op walk. A changed binding cannot replay old DMA.
        // GDN snapshots, KV, pooled keys and raw suffixes stay mutable.
        const bool fixed_weights = indexed_m1_ && fast_replay_.enabled && !stack_w8_.empty() &&
                                   !verify && !draft && !cache_only && (target_group || ple);
        if (fixed_weights) {
            sig.dyn_dims.reserve(1 + 4 * count);
            sig.dyn_dims.push_back(first);
            for (int j = first; j < first + count; ++j) {
                const auto& layer = stack_[j];
                const bool full = full_attention(j);
                sig.dyn_dims.push_back(devaddr(layer.before[0]));
                sig.dyn_dims.push_back(devaddr(layer.after[0]));
                sig.dyn_dims.push_back(devaddr(layer.mixer[full ? 2 : 3]));
                if (full && sparse) sig.dyn_dims.push_back(devaddr(index_norms_[j / 4]));
            }
        }
        const bool paired_heads = indexed_m1_ && !draft && !verify && sparse && !early && !compact;
        int kv_readers = tp;
        if (paired_heads) {
            sig.shapes.push_back(1003);
            if (m1_block_ids_.defined()) sig.shapes.push_back(1004);
            // Only the shared projection guarantees replicated KV at insertion.
            bool shared = !stack_w8_.empty();
            for (int j = 0; shared && j < count; ++j) {
                if (full_attention(first + j)) shared = shared_kv(&stack_w8_[first + j]);
            }
            if (shared) {
                kv_readers = 2;
                sig.shapes.push_back(1100 + kv_readers);
            }
        }
        if (verify_k256_ && verify && rows == 2) sig.shapes.push_back(1002);
        key_boundaries(sig,first);
        if (compact) sig.shapes.push_back(cache_only ? -stripe : stripe);
        else if (cache_only) sig.shapes.push_back(-1);
        else if (early) sig.shapes.push_back(-2);
        else if (sparse) sig.shapes.push_back(std::clamp<int64_t>(5120 - pos, 0, rows));
        if (project) sig.shapes.push_back(5 * hidden);
        if (ple) {
            sig.shapes.push_back(1005);
            for (const auto& weight : *ple)
                sig.shapes.push_back(rhino_lkn::RpuGetDevAddr(weight.data_ptr()));
        }
        auto& b = buffers(sig, expert_ids_, rows, ple ? 5 * hidden : x.size(1), ple ? 9 * hidden : rows * 8192, false);
        const int headers = count*rows*32;
        if (compact && !cache_only) {
            if (!b.mask.defined()) {
                b.mask = at::empty({headers + (1+rows)*tp*stripe}, expert_ids_.options());
                auto* ids = reinterpret_cast<uint16_t*>(b.mask.data_ptr()) + headers;
                for (int j = 0; j < tp*stripe; ++j) ids[j] = j;
                rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
            }
            auto* bias = b.mask.data_ptr<c10::Half>() + headers + tp*stripe;
            for (int r=0; r<rows; ++r, bias+=tp*stripe) {
                const int complete = (pos + r + 1)/4;
                std::fill(bias, bias+complete, c10::Half(0.f));
                std::fill(bias+complete, bias+tp*stripe, c10::Half(-65504.f));
            }
        } else if (early && verify) {
            // The entire prefix is visible until the 513th complete group.
            // Use the same live pitch as SDPA, sharing one causal mask across layers.
            constexpr int max_pitch = 2064;
            if (!b.mask.defined())
                b.mask = at::empty({rows*max_pitch}, expert_ids_.options());
            const int pitch = ((pos+rows+15)/16)*16;
            auto* data = b.mask.data_ptr<c10::Half>();
            for (int r=0; r<rows; ++r, data+=pitch) {
                std::fill(data, data+pos+r+1, c10::Half(0.f));
                std::fill(data+pos+r+1, data+pitch, c10::Half(-65504.f));
            }
            rpu_ddr_flush_force_sized(b.mask.data_ptr(), rows*pitch*2);
        } else if (sparse && !cache_only && !early) publish_bias(b, pos + 1, rows);
        if (ple) b.publish_ple(x, *lexical);
        else b.publish(x);
        StackReplay::Request request{first, static_cast<uint32_t>(pos), {}, sparse, rows, 1, compact};
        if (!compact && count >= attention_period) request.kv.reserve(2 * ((count + attention_period - 1) / attention_period));
        request.history_only = cache_only;
        request.keys_only = early;
        request.paired_heads = paired_heads;
        request.kv_readers = kv_readers;

        int bank = 1;
        for (int j = 0; j < count; ++j) {
            const auto& layer = stack_[first + j];
            auto& live = b.bindings[j];
            if (full_attention(first + j)) {
                if (!fixed_weights) live[0] = devaddr(layer.mixer[2]);
                if (sparse) {
                    const auto& raw = state[index[j] + 2];
                    const auto& pool = state[index[j] + 3];
                    const auto begin = raw_start(state[index[j]], raw);
                    const auto raw_addr = devaddr(raw), pool_addr = devaddr(pool);
                    for (int r = 0; r < rows; ++r) {
                        auto* ptr = live.data() + 10 * r;
                        const int at = pos + r;
                        if (!fixed_weights) {
                            ptr[0] = live[0];
                            ptr[5] = devaddr(index_norms_[(first+j)/4]);
                        }
                        ptr[6] = raw_addr + (at - begin) * 256;
                        ptr[7] = raw_addr + ((at & ~3) - begin) * 256;
                        ptr[8] = pool_addr + (at / 4) * 256;
                        ptr[9] = pool_addr;
                    }
                }
                if (compact) {
                    ++request.compact_layers;
                    const auto k = devaddr(state[index[j]]), v = devaddr(state[index[j]+1]);
                    for (int r=0; r<rows; ++r) {
                        if (!cache_only) {
                            auto* base = reinterpret_cast<uint32_t*>(b.mask.data_ptr());
                            // u16 group IDs. Four ranks serve each of two queries,
                            // two ranks per query for a four-row verification.
                            const int mode = compact_four_cores(rows, pos) ? 4 : (rows == 2 ? 3 : (rows == 4 ? 4 : 2));
                            plan_header(base + 16*(j*rows+r), k, v, pos+r+1, mode);
                        }
                        live[10*r+1] = k + (pos+r)*1024;
                        live[10*r+2] = v + (pos+r)*1024;
                    }
                }
                for (int m = 0; m < 2; ++m) {
                    const auto& t = state[index[j] + m];
                    if (!compact) request.kv.push_back(devaddr(t));
                    if (fast_replay_.enabled) rpu_ddr_flush(t.data_ptr());
                }
            } else {
                live[0] = devaddr(state[index[j]]);
                if (!fixed_weights) live[1] = devaddr(layer.mixer[3]);
                for (int r = 0; r < rows; ++r) {
                    live[verify ? 10+r : 2] = update_gdn ? live[0] : devaddr(next[bank]);
                    ++bank;
                }
            }
            if (!fixed_weights) {
                live[3] = devaddr(layer.before[0]);
                live[4] = devaddr(layer.after[0]);
            }
        }
        if (compact && !cache_only) rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
        next[0] = execute(sig, b, [&](uint32_t streams, auto alloc) {
            const bool old_gather = gather_m1_;
            const auto reset = c10::make_scope_exit([old_gather] { gather_m1_ = old_gather; });
            gather_m1_ = indexed_m1_ && !draft && !verify && rows == 1 &&
                !RpuKernelGraph::active().kernel_register_census_active() &&
                rpu_graph_program_contracts::audited_contracts(
                    KernelCache::instance().active_oplib_sha256(), "qwen4_gather_tp8_m1");
            if (project) {
                // The two FCs are column parallel. Add the embedding to
                // all four local streams before exchanging the residual.
                const auto input = streams;
                streams = alloc(4 * hidden);
                SpmAllocator::ScopedTemporary scratch;
                constexpr int width = hidden / tp;
                const auto e = alloc(width), h = alloc(4 * width);
                rpu_launch_linear_spm_to_spm_kernel(
                    input, draft_embedding_, e, 1, hidden, hidden, 1, tp);
                rpu_launch_linear_spm_to_spm_kernel(
                    input + 2 * hidden, draft_hidden_, h, 4, hidden, hidden, 1, tp);
                rpu_launch_eltwise_binary_1xC_NxC_spm_kernel(
                    e, h, h, 4, width, c10::Half(1.f), ValuOpType::ADD, false, tp);
                gather(h, streams, width, 4);
            }
            if (cache_only) {
                // A shifted target hidden state replaces the draft residual.
                // Only the pre-attention mix, index history and KV survive.
                const auto& layer = stack_[40];
                auto* live = b.bindings[0].data();
                const auto u = stack_hc(streams, layer.before, alloc(16), live + 3, alloc);
                select_blocks(u, 40, pos, live, 0, 0, 0, alloc, true);
                emit_attention(b, u, layer.mixer, state[0], state[1], pos, alloc, 0, live,
                               &stack_w8_[40], 0, true);
                return;
            }
            const auto ids = alloc(rows * experts);
            rpu_launch_ddr_broadcast_spm_dma(verify ? chunk_ids_ : expert_ids_, 0, rows * experts, ids, tp);
            uint32_t bias = 0, blocks = 0;
            if (compact) {
                blocks = alloc(stripe);
                bias = alloc(rows*stripe);
                rpu_launch_ddr_scatter_spm_dma(b.mask, headers, stripe, 2*stripe, blocks, tp);
                for (int r=0; r<rows; ++r)
                    rpu_launch_ddr_scatter_spm_dma(b.mask, headers+(r+1)*tp*stripe, stripe,
                                                  2*stripe, bias+2*r*stripe, tp);
            } else if (early && verify) {
                bias = alloc(b.mask.numel());
                rpu_launch_ddr_broadcast_spm_dma(b.mask, 0, b.mask.numel(), bias, tp);
            } else if (sparse && !early) {
                blocks = alloc(pool_size);
                if (verify) {
                    // Share the row's causal bias across all layers in this
                    // group. Only the compact SDPA offsets are replicated.
                    constexpr int width = pool_size + context;
                    const int offsets = b.mask.numel() - rows * width;
                    bias = alloc(width + offsets);
                    SpmAllocator::ScopedTemporary scratch;
                    const auto all = alloc(tp * width);
                    rpu_launch_ddr_broadcast_spm_dma(b.mask, 0, rows * width, all, tp);
                    rpu_launch_fill_spm_kernel(all + 2 * rows * width, (tp-rows) * width, c10::Half(0.f), tp);
                    rpu_launch_spm_local_shard_copy_kernel(all, width, 2 * width, bias, tp);
                    rpu_launch_ddr_broadcast_spm_dma(b.mask, rows * width, offsets, bias + 2 * width, tp);
                } else {
                    bias = alloc(b.mask.numel());
                    rpu_launch_ddr_broadcast_spm_dma(b.mask, 0, b.mask.numel(), bias, tp);
                }
                const auto& table = paired_heads && m1_block_ids_.defined() ? m1_block_ids_ : block_ids_;
                rpu_launch_ddr_broadcast_spm_dma(table, 0, pool_size, blocks, tp);
            }
            // This bank outlives both scoped sublayers. The first GDN
            // enters normally, subsequent ones were staged by the previous MoE.
            const auto staged = prefetch_gdn ? alloc(bank_size) : 0u;
            for (int j = 0; j < count; ++j) {
                const auto& layer = stack_[first + j];
                auto* live = b.bindings[j].data();
                const auto* quant = stack_w8_.empty() ? nullptr : &stack_w8_[first + j];
                if (verify) {
                    verify_layer(b, streams, layer, first+j, pos, state, index[j], live, *quant,
                                 ids, blocks, bias, rows, stripe, j, alloc);
                    continue;
                }
                if (joined_m1 && first + j == 20) {
                    // The split graph exports rank zero's FP16 residual, then
                    // broadcasts it. Preserve that contract even for unequal
                    // injection gates across ranks. Both ranges stay live.
                    const auto next_streams = alloc(4 * hidden);
                    rpu_launch_spm_group_broadcast_dma(streams, 4 * hidden, next_streams, 1, tp, 0);
                    streams = next_streams;
                }
                // Keep all other sublayer temporaries local.
                {
                    SpmAllocator::ScopedTemporary scope;
                    const auto alpha = alloc(16);
                    const auto u = stack_hc(streams, layer.before, alpha, live + 3, alloc, gate4_m1, fixed_weights);
                    record_boundary(first + j, u, 1);
                    // Keep the output projection sharded until the four residual updates.
                    // The TP8 peer read publishes all shards before any scratch can retire.
                    const bool inject_shards = gather_m1_ && qwen4::vector_enabled() &&
                        ((streams | alpha) & 31u) == 0 &&
                        rpu_graph_program_contracts::audited_contracts(
                            KernelCache::instance().active_oplib_sha256(), "qwen4_hc_inject_m1");
                    const auto y = alloc(inject_shards ? hidden / tp : hidden);
                    if (full_attention(first + j)) {
                        uint32_t additive = 0, plan = 0;
                        if (compact) {
                            plan = alloc(2*plan_words);
                            rpu_launch_ddr_broadcast_spm_dma(b.mask, j*32, 32, plan, tp);
                            long_selection(u, first+j, pos, stripe, live, plan, blocks, bias, alloc, fixed_weights);
                        } else if (early) {
                            select_blocks(u, first+j, pos, live, 0, 0, 0, alloc, true, false, fixed_weights);
                        } else if (sparse) {
                            additive = alloc(context);
                            select_blocks(u, first+j, pos, live, bias, blocks, additive, alloc,
                                          /*cache_only=*/false, /*shard_index=*/paired_heads, fixed_weights);
                        }
                        emit_attention(b, u, layer.mixer, state[index[j]], state[index[j]+1],
                                       pos, alloc, y, live, quant, additive, false, plan,
                                       request.paired_heads, kv_readers, fixed_weights, inject_shards);
                    } else {
                        emit_gdn(b, u, layer.mixer, alloc, y, live, quant, 1, fixed_weights,
                                 j == 0 ? 0u : staged, inject_shards);
                    }
                    if (inject_shards)
                        peer_read("qwen4_hc_inject_m1", 8, {streams, y, alpha});
                    else
                        inject_streams(streams, y, alpha, alloc);
                }
                {
                    SpmAllocator::ScopedTemporary scope;
                    const auto alpha = alloc(16);
                    const auto u = stack_hc(streams, layer.after, alpha, live + 4, alloc, gate4_m1, fixed_weights);
                    const auto y = alloc(hidden);
                    const auto* source = staged && j + 1 < count && !full_attention(first + j + 1)
                        ? b.bindings[j + 1].data() : nullptr;
                    const GdnRead read{source, staged};
                    stack_moe(u, y, ids, layer, alloc, 1, 0, indexed_m1_ && !draft, false,
                              source ? &read : nullptr, identity_expert_ids_);
                    inject_streams(streams, y, alpha, alloc);
                }
            }
            rpu_launch_spm_copy_ddr_dma(streams, b.y, 0, rows * 8192);
            if (ple) {
                constexpr int width = 5 * hidden;
                const auto part = alloc(width / tp);
                decode_projection(streams + 4 * hidden * sizeof(c10::Half), ple->front(),
                                  part, 1, width, hidden, ple, 0);
                scatter_projection(part, b.y, 4 * hidden, width / tp);
            }
        }, &request, 0, cache_only);
        return next;
    }
