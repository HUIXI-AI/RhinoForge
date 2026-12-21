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
    static void set_n64_regs(Kernel* kernel, uint32_t input, uint32_t output, uint16_t width, uint16_t k) {
        const uint16_t tiles = width / 64;
        rpu_pl_tiling::set_parallel_linear_w4_group_regs(*kernel, {
            {input, 0, output, 0, 1, width, k, 0, 8, 2u * k, 2u * width, 0, 1, 1},
            32, static_cast<uint16_t>(k / 32), 4096u * tiles, 0, false});
        TORCH_CHECK(kernel->set_regs(64, tiles) == 0 &&
                        kernel->set_regs(65, uint16_t{1}) == 0 &&
                        kernel->set_regs(66, uint16_t{1}) == 0,
                    "Qwen4 N64 projection grid register setup failed");
    }

    // All specializations use the signed G32 graph address slots. Census
    // is handled by the regular projection path. Keep both DDR owners live.
    enum class M1Projection { Gate, Up, K2048, GdnInput, SharedDown };
    static void launch_m1_projection(const at::Tensor& w, const at::Tensor& s,
                                     uint32_t input, uint32_t output, M1Projection op,
                                     std::optional<uint32_t> alpha = std::nullopt,
                                     bool short_gate = false, bool shared_gate = false) {
        TORCH_CHECK((!short_gate || op == M1Projection::Gate) && (!shared_gate || short_gate), "Invalid Qwen4 HC gate route");
        const bool up = op == M1Projection::Up, k2048 = op == M1Projection::K2048 || op == M1Projection::GdnInput;
        const bool down = op == M1Projection::SharedDown;
        const auto id = down ? KernelId::PL_U_INT4_ACC32_M352N64K128
                           : k2048 ? KernelId::PL_U_INT4_ACC32_M32N64K768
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
        auto* kernel = graph.get_kernel_reset(shared_gate ? "r28_gate_one" :
                                              short_gate ? "r27_gate_direct" :
                                              alpha ? "qwen4_hc_silu_up_m1" :
                                              down ? "r27_down_n64" :
                                              op == M1Projection::GdnInput ? "r27_gdn_thin" :
                                              k2048 ? "qwen4_gdn_in_m1" :
                                              up ? "qwen4_hc_up_m1" : "qwen4_hc_w4a16_m1_gate4");
        TORCH_CHECK(kernel, "Missing Qwen4 W4 M1 kernel");
        if (k2048 || down)
            set_n64_regs(kernel, input, output, w.size(0) / tp, down ? 512 : 2048);
        else if (up)
            set_hc_up_regs(kernel, input, output);
        else
            set_hc_gate4_regs(kernel, input, output);
        // The fused HC program uses the unused bias pair for the local gates.
        if (alpha) rpu_pl_tiling::set_u32_reg_pair(*kernel, 6, *alpha);
        writer.write(*kernel);
        auto* queue = GET_QUEUE(tp);
        queue->set_broadcast_mode(true);
        queue->enqueu_kernel(*kernel, {static_cast<uint16_t>((k2048 || down) ? w.size(0) / (tp * 64) : up ? 8 : 2), 1, 1}, qwen4::ranks(tp));
    }

    // Shared expert gate/up uses two full N64 tiles per rank and the
    // same K2048 address steps as GDN. Down has one K512 block and four tiles.
    static void shared_projection27(uint32_t input, const Projections& tensors, uint32_t output, bool down) {
        const auto& w = tensors.at(down ? 2 : 0);
        const auto& s = tensors.at(down ? 3 : 1);
        const int k = down ? 512 : 2048, n = down ? 2048 : 1024;
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.scalar_type() == at::kByte &&
                    w.is_contiguous() && w.dim() == 2 && w.size(0) == n && w.size(1) == k/2 &&
                    s.device() == w.device() && s.scalar_type() == at::kHalf && s.is_contiguous() &&
                    s.dim() == 2 && s.size(0) == 32 && s.size(1) == n * k / 1024 &&
                    ((input | output) & 31u) == 0, "Invalid Qwen4 shared W4 G32 projection");
        launch_m1_projection(w, s, input, output, down ? M1Projection::SharedDown : M1Projection::K2048);
    }

    // QKV consumes 18 full N64 tiles per rank. Direct GDN consumes 24
    // full tiles and two groups of four gates at offsets 1536 and 1552.
    static void launch_k2048(uint32_t input, const Projections& q, uint32_t output, int n,
                             bool gate_tail = false) {
        TORCH_CHECK(!gate_tail || n == 12800, "Qwen4 gate tail requires direct GDN");
        const auto& w = q.at(0);
        const auto& s = q.at(1);
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.dim() == 2 &&
                        w.is_contiguous() && w.scalar_type() == at::kByte &&
                        (n == 12800 || n == 9216) && w.size(0) == n && w.size(1) == 1024 &&
                        s.device() == w.device() && s.dim() == 2 && s.is_contiguous() &&
                        s.scalar_type() == at::kHalf && s.size(0) == 32 && s.size(1) == 2 * n,
                    "Invalid Qwen4 W4 G32 K2048 matrix or scales");
        launch_m1_projection(w, s, input, output, gate_tail ? M1Projection::GdnInput : M1Projection::K2048);
    }

    // The HC matrix has 32 bottleneck channels and four gate channels per
    // rank. Its last 28 physical rows are padding. The M1-only kernel reads
    // the first four threads of the second N32 block, producing one gate
    // vector at offset 32. Keep both packed owners and their DDR steps.
    static void launch_hc_gate4(uint32_t input, const Projections& hc, uint32_t output,
                                bool short_gate = false, bool shared_gate = false) {
        const auto& w = hc[1];
        const auto& s = hc[2];
        TORCH_CHECK(w.device().type() == at::kPrivateUse1 && w.dim() == 2 &&
                        w.is_contiguous() && w.scalar_type() == at::kByte &&
                        w.size(0) == 512 && w.size(1) == 4096 &&
                        s.device() == w.device() && s.dim() == 2 && s.is_contiguous() &&
                        s.scalar_type() == at::kHalf && s.size(0) == 32 && s.size(1) == 4096,
                    "Invalid Qwen4 W4 G32 HC matrix or scales");
        launch_m1_projection(w, s, input, output, M1Projection::Gate, std::nullopt, short_gate, shared_gate);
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
                               Alloc alloc, int rows, bool gate4_m1 = false, bool short_gate = false, bool shared_gate = false) {
        const int stride = hc[1].size(0) / tp;
        const auto joined = alloc(rows * stride);
        const auto all = alloc(rows * 256), out = alloc(rows * 1024);
        if (gate4_m1 && rows == 1 && stride == 64 && hc[1].scalar_type() == at::kByte)
            launch_hc_gate4(z, hc, joined, short_gate, shared_gate);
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

    // These private programs use the stock W8 DDR register contract. A block
    // writes 32 FP16 columns or a final 16, with a K2048 reduction in two steps.
    static bool try_m1_w8(uint32_t input, const at::Tensor& w, const at::Tensor& s,
                          uint32_t output, int64_t rows, int n, int k) {
        if (rows != 1 || k != 2048 || (n != 384 && n != 640 && n != 9216) ||
            ((input | output) & 31u) != 0 || w.scalar_type() != at::kChar ||
            w.device().type() != at::kPrivateUse1 || w.dim() != 2 ||
            w.size(0) != n || w.size(1) != k || !w.is_contiguous() ||
            s.scalar_type() != at::kHalf || !(s.device() == w.device()) ||
            s.dim() != 1 || s.size(0) != n || !s.is_contiguous() ||
            rhino_lkn::RpuGetDevAddr(w.data_ptr()) % 256 != 0 ||
            rhino_lkn::RpuGetDevAddr(s.data_ptr()) % 256 != 0)
            return false;
        const auto id = n == 384 ? KernelId::PL_U_INT8_ACC32_M176N32K384 :
                        n == 640 ? KernelId::PL_U_INT8_ACC32_M112N64K384 :
                                   KernelId::PL_U_INT8_ACC32_M128N32K512;
        auto& graph = RpuKernelGraph::active();
        auto writer = graph.stage_kernel_ddr_registers(id, {
            {{GraphDdrRegisterRole::Int8ModelWeight, GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 2, 3}, w},
            {{GraphDdrRegisterRole::PerChannelScale, GraphDdrRegisterAccess::Read,
              GraphDdrRegisterEncoding::DevAddrShift8LoHi, 20, 21}, s},
        });
        rpu_ddr_flush(w.data_ptr());
        rpu_ddr_flush(s.data_ptr());
        auto* kernel = graph.get_kernel_reset(n == 384 ? "r27_w8_wide" :
                                              n == 640 ? "r27_index_wide" : "r27_qkv_ahead");
        TORCH_CHECK(kernel, "Missing Qwen4 W8 M1 kernel");
        const auto cols = static_cast<uint32_t>(n / tp);
        const auto blocks = static_cast<uint16_t>((cols + 31) / 32);
        rpu_pl_tiling::set_parallel_linear_regs(*kernel, {
            input, 0, output, 0, 1, cols, 2048, 0, 8, 4096, cols * 2, 0, 1, 1});
        writer.write(*kernel);
        TORCH_CHECK(kernel->set_regs(64, blocks) == 0 &&
                        kernel->set_regs(65, uint16_t{1}) == 0 &&
                        kernel->set_regs(66, uint16_t{1}) == 0,
                    "Qwen4 W8 M1 grid register setup failed");
        auto* queue = GET_QUEUE(tp);
        queue->set_broadcast_mode(true);
        queue->enqueu_kernel(*kernel, {blocks, 1, 1}, qwen4::ranks(tp));
        return true;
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
                        Alloc alloc, int rows, const at::Tensor* fixed_norm = nullptr, bool m1 = false,
                        bool send = false, bool reuse_norm = false, bool* published = nullptr) {
        constexpr bool enabled = true;
        if (!enabled || rows > 4) return false;
        SpmAllocator::ScopedTemporary scope;
        constexpr int streams = 4;
        const int span = rows * hidden;
        const auto local = alloc(span), norm = alloc(span);
        if (!reuse_norm) {
            if (fixed_norm)
                rpu_launch_ddr_scatter_spm_dma(*fixed_norm, 0, hidden, 2 * hidden, gamma, streams);
            else
                rpu_launch_ddr_scatter_spm_dma_mutable(norm_live, 0, hidden, 2 * hidden, gamma, streams);
        }
        auto source = x;
        if (rows > 1) {
            source = alloc(streams * span);
            rpu_launch_permute3d_spm_kernel(x, source, rows, streams, hidden, {1,0,2}, streams);
        }
        const bool direct = m1 && rows == 1 && ((x | z | gamma | norm) & 31u) == 0 &&
            !RpuKernelGraph::active().kernel_register_census_active();
        if (direct && send) {
            if (published) *published = true;
            // x, gamma and the four output rows occupy disjoint live buffers.
            // Owner i reads only x[i] and its own gamma. Publish row i to the
            // same offset on all peers before the packed mix can consume z.
            graph_dma::emit_barrier(0, 0);
            qwen4::launch_local("r27_hc_send8", 1, {x, z, gamma}, std::nullopt, streams);
            graph_dma::emit_barrier(0, 0);
            return true;
        }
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

    // The pending projection and gate survive one sublayer scope. Core i
    // owns row i until the two boundaries where only core zero exports x.
    // Require barriers across *all* peers before overwriting either input.
    static void update_hc(uint32_t x, uint32_t part, uint32_t gates,
                          uint32_t z = 0, uint32_t gamma = 0) {
        TORCH_CHECK(x && part && gates && bool(z) == bool(gamma) &&
                    ((x | part | gates | z | gamma) & 31u) == 0,
                    "Invalid Qwen4 HC owner buffers");
        graph_dma::emit_barrier(0, 0);
        if (z)
            qwen4::launch_local("r30_hc_join", 1, {x, z, gamma, part, gates}, std::nullopt, 4);
        else
            qwen4::launch_local("r30_hc_end", 1, {x, part, gates}, std::nullopt, 4);
        graph_dma::emit_barrier(0, 0);
    }

    template<class Alloc>
    static uint32_t stack_hc(uint32_t x, const std::vector<at::Tensor>& hc,
                             uint32_t injection, uint64_t* norm_live, Alloc alloc, bool gate4_m1 = false,
                             bool fixed_weights = false, bool send = false, bool blend = false,
                             uint32_t kept_gamma = 0, bool load_gamma = false, bool shared_gate = false,
                             uint32_t previous = 0) {
        constexpr int streams = 4, width = streams * hidden;
        const auto gamma = kept_gamma ? kept_gamma : alloc(width), normalized = alloc(width);
        bool published = false;
        if (previous) {
            TORCH_CHECK(shared_gate && send && kept_gamma && !load_gamma,
                        "Qwen4 HC update requires replicated gates and resident normalization");
            update_hc(x, previous, injection, normalized, gamma);
            published = true;
        } else if (!hc_four(x, normalized, gamma, norm_live, alloc, 1, fixed_weights ? &hc[0] : nullptr,
                            gate4_m1, send, kept_gamma && !load_gamma, &published)) {
            TORCH_CHECK(!kept_gamma, "Qwen4 retained gamma requires four HC streams");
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
            projected = packed_mix(normalized, hc, injection, alloc, 1, gate4_m1, blend, shared_gate && published);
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
            // Shard i of z is identical on all ranks. Two CTAs on rank i
            // publish the same 256 columns to disjoint sets of four receivers.
            peer_read(blend ? "r27_blend_pair" : "qwen4_hc_blend_m1", blend ? 2 : 8,
                      {normalized, projected, out});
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
                           bool sorted_top8 = false, bool addr23 = false, bool network = false) {
        constexpr int local_experts = experts / tp;
        if (layer.router.scalar_type() != at::kChar) {
            rpu_launch_linear_spm_to_spm_kernel(input, layer.router, partial, rows, experts, hidden, 1, tp);
        } else if (!(fast_w8_ && network && !read &&
                     try_m1_w8(input, layer.router, layer.gate, joint, rows, 384, hidden))) {
            rpu_launch_linear_spm_to_spm_acc16_kernel(input, layer.router, joint, rows, 384, hidden,
                                                     1, tp, 0, layer.gate, 0, 0, true);
            if (rows != 1)
                rpu_launch_slice_spm_kernel(joint, partial, {rows,48}, {rows,local_experts}, {0,0}, tp, true);
        }
        // The next GDN bank owns a distinct allocation. Its seven DMA
        // streams can overlap the local router gather and the selection.
        if (read) read->start();
        // The first 32 FP16 logits of each packed W8 shard are consecutive.
        // Protect both peer reads and SPM reuse. Keep the split path whenever
        // a GDN prefetch can overlap it, or the input cannot be read directly.
        if (network && !read && layer.router.scalar_type() == at::kChar && (partial & 31u) == 0) {
            peer_read("r27_rotate_route", 1, {partial, ids, scores, selected});
            return;
        }
        gather(partial, logits, local_experts, rows);
        rpu_launch_softmax_c16_spm_kernel(logits, probabilities, rows, experts, tp);
        if (sorted_top8) {
            // Emit the eight probabilities in expert order and raw uint16 IDs.
            // Sort the FP16 probabilities. Choosing logits before the softmax
            // rounding would change the selected set at an eighth-place tie.
            qwen4::launch_local(network ? "r27_route_inline" :
                                addr23 ? "r23_qwen4_moe_top8_addr" : "qwen4_moe_top8_m1",
                                1, {probabilities, ids, scores, selected});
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
                           uint32_t output, int rows, Alloc allocate, bool indexed_m1 = false,
                           bool retain_down = false, bool shared = false) {
        SpmAllocator::ScopedTemporary scratch_shared;
        const bool packed = layer.router.scalar_type() == at::kChar;
        auto gates = packed ? joint + 2*32 : allocate(rows*16);
        const auto local_gate_up = allocate(rows*128), gate_up = allocate(rows*1024);
        const auto product = allocate(rows*512);
        const auto local_down = retain_down ? output : allocate(rows*hidden/tp);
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
        TORCH_CHECK(!retain_down || fuse_gate, "Qwen4 gated shard requires a packed one-row router");
        if (!fuse_gate)
            rpu_launch_eltwise_unary_spm_kernel(gates, gates, rows > 1 ? rows : 16,
                                               ValuOpType::SIGMOID, false, tp);
        const auto* weights = layer.shared.empty() ? nullptr : &layer.shared;
        TORCH_CHECK(!shared || (retain_down && weights && weights->size() == 4 && rows == 1),
                    "Invalid Qwen4 shared expert route");
        if (shared) shared_projection27(input, *weights, local_gate_up, false);
        else decode_projection(input, layer.gu, local_gate_up, rows, 1024, hidden, weights, 0);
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
        if (shared) shared_projection27(product, *weights, local_down, true);
        else decode_projection(product, layer.down, local_down, rows, hidden, 512, weights, 2);
        if (retain_down) return;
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
        // Both callers validate the complete bank before capture. TP-local
        // gate/up halves must remain adjacent for the strided SiLU.
        if (weights.size() == 4) {
            constexpr auto mode = static_cast<int64_t>(GroupedParallelLinearWeightMode::INT8);
            rpu_launch_grouped_parallel_linear_spm_kernel(
                activations, weights[0], counts, weights[1], gate_up, 0,
                gate_columns, hidden, experts, true, tp, rows, mode, true);
            rpu_launch_silu_mul_exact_strided_spm_kernel(gate_up, gated, rows, product_columns, tp);
            rpu_launch_grouped_parallel_linear_spm_kernel(
                gated, weights[2], counts, weights[3], destination.value_or(activations), 0,
                hidden, product_columns, experts, false, tp, rows, mode, true);
            return;
        }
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
                          bool identity_ids = false, bool z22 = false, bool addr23 = false,
                          bool owner_sum = false, bool shared = false, bool network = false) {
        const int r = t * routes;
        // Selection, probability reduction and the shared branch depend on
        // the row layout. Only the indexed expert projections require W4.
        const bool indexed_w4 = indexed_m1 && w.experts_w.size() == 6;
        TORCH_CHECK(!verify_k256 || w.experts_w.size() == 6,
                    "Qwen4 W8 experts require the grouped path");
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
        TORCH_CHECK(!network || (owner_sum && sorted_top8 && addr23 && identity_ids && indexed_w4),
                    "Invalid Qwen4 Top8 network route");
        moe_select(x, w, ids, joint, local, logits, probs, scores, selected, t, alloc, read, sorted_top8, addr23, network);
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
            const int blocks = indexed_w4 ? 1 : (single ? 16 : t / 2);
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
        if (sorted_top8 && !indexed_w4) {
            // Top8 already emits sorted uint16 IDs. Populate the complete
            // 256-bin table without converting these IDs through FP16.
            rpu_launch_moe_bincount_scalar_spm_kernel(
                selected, selected, counts, r, experts, false, false, tp);
        } else if (!single && !counting)
            rpu_launch_moe_bincount_scalar_spm_kernel(
                selected, selected, counts, r, experts, true, true, tp);
        // Only an identity ID table lets us bypass the probability lookup.
        const bool fused_reduce = sorted_top8 && identity_ids && qwen4::vector_enabled() &&
            rpu_graph_program_contracts::audited_contracts(
                KernelCache::instance().active_oplib_sha256(), "qwen4_moe_reduce_m1");
        if (!fused_reduce)
            rpu_launch_moe_topk_prob_norm_fp16_spm_kernel(probs, scores, probs, t, experts, routes, tp);

        if (read) read->join();
        TORCH_CHECK(!owner_sum || (indexed_w4 && fused_reduce && packed_router && z22 && addr23),
                    "Qwen4 shard reduction requires the packed one-row W4 route");
        // Keep both the local down shard and the router gate live across the expert MLP.
        const auto residual = alloc(owner_sum ? hidden / tp : t * hidden);
        moe_shared(x, w, joint, residual, t, alloc, indexed_m1, owner_sum, shared);
        // The grouped down projection consumes only product. Reuse the
        // shuffled rows for its output and the not-yet-live destination
        // for gate, up and product. This bounds TP-local storage for T128.
        const auto expanded = alloc(r * hidden);
        const auto gu = t == 128 ? y : alloc(r * 128);
        const auto product = t == 128 ? y + r * 128 * 2 : alloc(r * 64);
        if (t == 1) {
            if (!indexed_w4)
                rpu_launch_tile_spm_kernel(x, expanded, 1, 1, hidden, 1, routes, 1, tp);
        } else {
            const auto indices = alloc(2 * r);
            if (combine)
                qwen4::launch_local("qwen4_moe_build_gather_indices", r / 16, {tokens, selected, probs, indices, rank, scores});
            else
                rpu_launch_cast_uint16_int32_spm_kernel(tokens, indices, r, tp);
            rpu_launch_gather_fp16_spm_kernel(x, indices, expanded, t, hidden, 0, r, tp);
        }
        if (indexed_w4) {
            TORCH_CHECK(single && r == 8 && !verify_k256, "indexed expert path requires sorted single-row routes");
            const auto& weights = w.experts_w;
            const auto project = z22 ? r22_launch_fixed_expert : rpu_launch_qwen4_m1_indexed_uint4_spm_kernel;
            project(
                x, weights[0], selected, weights[1], weights[2], gu, true);
            rpu_launch_silu_mul_exact_strided_spm_kernel(gu, product, 8, 64, tp);
            project(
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
        if (owner_sum) {
            // The collective takes the gate from the owner of each 256-column
            // shard. Preserve its cyclic accumulation order. The following HC
            // peer_read supplies the completion barrier and protects reuse.
            TORCH_CHECK(((partial | residual | joint | y) & 31u) == 0,
                        "Unaligned Qwen4 MoE shard");
            graph_dma::emit_barrier(0, 0);
            qwen4::launch_local("r27_moe_owner", 1, {partial, residual, joint + 2*32, y});
            return;
        }
        rpu_launch_all_reduce_sum_residual_kernel(partial, residual, y, t, hidden, tp, tp);
    }

    // The optional shifted MTP layer follows the forty target layers.
    // Its full attention uses index slot 10, following target slots 0..9.
    static bool full_attention(int64_t i) {
        return i == target_layers || i % attention_period == attention_period - 1;
    }

    static void check_projections(const std::vector<Projections>& weights, at::Device dev, bool packed,
                                  int64_t attention_mask = 0) {
        TORCH_CHECK((weights.size() == 40 || (packed && weights.size() == 41)) &&
                    (!packed || weights.front().size() == 16),
                    "invalid Qwen4 projection table count");
        const bool compact = packed && weights.front()[4].scalar_type() == at::kByte;
        const bool primary_w4 = !weights.front().empty() && weights.front()[0].scalar_type() == at::kByte;
        // A bit selects one full-attention layer (3, 7, ..., 39). Only the
        // compact greedy target may use shared-KV W8 attention with W4 GDN.
        TORCH_CHECK(!attention_mask || (attention_mask > 0 &&
                    attention_mask < (1LL << (target_layers / attention_period)) &&
                    packed && compact && primary_w4 && weights.size() == target_layers),
                    "invalid Qwen4 W8 attention mask or layout");
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto& rows = weights[i];
            const bool full = full_attention(i);
            const bool attention_w8 = full && (attention_mask & (1LL << (i / attention_period)));
            const bool w4 = primary_w4 && !attention_w8;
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
            const bool share = packed && primary_w4 && full && i < target_layers && shared_kv(&rows);
            TORCH_CHECK(!attention_mask || !full || share, "Qwen4 mixed attention requires shared KV");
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
                        LayerLayout layout, const std::vector<Projections>* weights = nullptr,
                        int64_t attention_mask = 0, int64_t expert_mask = 0) {
        std::lock_guard<std::mutex> lock(mu_);
        const bool packed = layout != LayerLayout::Legacy;
        const bool sharded = layout == LayerLayout::Sharded;
        TORCH_CHECK(!expert_mask || (expert_mask > 0 && (expert_mask >> target_layers) == 0 &&
                    sharded && layers.size() == target_layers && indexed_m1_ && !verify_k256_),
                    "Qwen4 W8 experts require a 40-layer greedy M1 target");
        TORCH_CHECK(stack_.empty() && !RpuKernelGraph::has_active() &&
                    (layers.size() == target_layers || (sharded && layers.size() == target_layers + 1)),
                    "Qwen4 requires a fresh owner and forty target layers with an optional draft");
        const auto dev = ids.device();
        if (packed) {
            TORCH_CHECK(slots_.empty(), "install packed Qwen4 layers before capturing graphs");
            TORCH_CHECK(weights && weights->size() == layers.size(), "missing Qwen4 layer projections");
            check_projections(*weights, dev, true, attention_mask);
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
            const bool w8_experts = (expert_mask >> i) & 1;
            TORCH_CHECK(v.size() == size_t(gate + (w8_experts ? 5 : 7)), "invalid Qwen4 stack layer ", i);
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
            if (w8_experts) check_w8_experts(layer.experts_w, dev);
            else check_expert_weights(layer.experts_w, dev, true);
            pending.emplace_back(std::move(layer));
        }
        if (packed) stack_w8_ = *weights;
        stack_ = std::move(pending);
        expert_w8_mask_ = expert_mask;
        allow22_ = sharded && identity && !expert_mask && attention_mask == 1023 &&
                   layers.size() == 40 && tp == 8 && routes == 8 && experts == 256;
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

    void install_mixed_attention(const std::vector<Projections>& layers, const at::Tensor& ids,
                                 const std::vector<Projections>& weights, int64_t attention_mask) {
        TORCH_CHECK(attention_mask > 0, "Qwen4 mixed attention requires selected layers");
        install_layers(layers, ids, LayerLayout::Sharded, &weights, attention_mask);
    }

    void install_w8_experts(const std::vector<Projections>& layers, const at::Tensor& ids,
                            const std::vector<Projections>& weights, int64_t attention_mask, int64_t expert_mask) {
        TORCH_CHECK(expert_mask > 0, "Qwen4 requires selected W8 expert layers");
        install_layers(layers, ids, LayerLayout::Sharded, &weights, attention_mask, expert_mask);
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
                                     const at::Tensor& gdn, bool reuse) override {
        check_input(embedding);
        check_input(lexical);
        TORCH_CHECK(embedding.size(1) == hidden && lexical.size(1) == hidden && weights.size() == 2,
                    "invalid Qwen4 M1 lexical projection inputs");
        return stack_impl(embedding, 0, 1, pos, {gdn},
                          reuse ? StackUse::UpdateGdn : StackUse::Decode, &weights, &lexical);
    }

    // Public entry points always return independent initial snapshots.
    // Only the native greedy loop owns its post-prefix recurrent banks.
    std::vector<at::Tensor> stack_update_gdn_(const at::Tensor& x, int64_t first, int64_t count,
                                              int64_t pos, std::vector<at::Tensor> state) override {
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
    // No TorchScript entry. The caller keeps the input owners alive. The
    // stack rechecks the lease under mu_ before using any of those tensors.
    at::Tensor stack_resident(const at::Tensor& x, int64_t pos,
                              std::vector<at::Tensor> state) override {
        auto* owner = qwen4_a2::current;
        TORCH_CHECK(owner && owner->spm_only, "Qwen4 requires an active private GDN lease");
        auto use = pos == owner->begin27 ? StackUse::Decode : StackUse::UpdateGdn;
        auto out = stack_impl(x, 1, 39, pos, std::move(state), use, nullptr, nullptr, true);
        TORCH_CHECK(out.size() == 1, "unexpected Qwen4 resident GDN output");
        return std::move(out.front());
    }

    std::vector<at::Tensor> stack_impl(const at::Tensor& x, int64_t first, int64_t count,
                                       int64_t pos, std::vector<at::Tensor> state, StackUse use,
                                       const Projections* ple = nullptr, const at::Tensor* lexical = nullptr,
                                       bool spm_only = false) {
        const bool cache_only = use == StackUse::RefreshDraft;
        std::lock_guard<std::mutex> guard(mu_);
        const bool verify = x.dim() == 2 && (x.size(0) == 2 || x.size(0) == 4);
        TORCH_CHECK(!verify || !expert_w8_mask_, "Qwen4 W8 experts only support greedy target decode");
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
        auto* owner27 = qwen4_a2::current;
        const bool initial = initial_gdn_ && owner27 && use == StackUse::Decode &&
                             joined27_ && owner27->initial_load(pos) &&
                             ((ple && first == 0 && count == 1) ||
                              (joined_m1 && first == 1 && owner27->join27));
        const bool joined_compact = joined_m1 && pos >= context && joined27_ && owner27 &&
                                    owner27->join27 && (update_gdn || initial) && first == 1 &&
                                    owner27->active27(this, pos, first);
        TORCH_CHECK(!spm_only || (joined_compact && !ple && !verify && !draft && !cache_only &&
                    owner27->can_read_prefix(this, pos, first, count)),
                    "Qwen4 invalid private read-only GDN range");
        TORCH_CHECK(!owner27 || !owner27->spm_only || spm_only || (ple && first == 0 && count == 1),
                    "Qwen4 cannot resume DDR updates from a read-only prefix");
        TORCH_CHECK(count != 39 || pos < context || joined_compact,
                    "compact decode requires split groups outside a private joined step");
        const bool compact = indexed_group && pos >= context;
        const bool sparse = early || (pos >= 2051 && indexed_group);
        TORCH_CHECK(!sparse || ((compact || pos < context) && !index_norms_.empty() &&
                    pos+rows <= cosine_.size(0)), "invalid device QSA index or position");
        int stripe = compact ? 512 : 0;
        while (compact && 4*tp*stripe < pos+1) stripe *= 2;
        TORCH_CHECK(!compact || pos+rows <= 4*tp*stripe,
                    "Qwen4 verification crosses an index stripe boundary");
        std::vector<at::Tensor> next(1);
        if (!spm_only) next.reserve(1 + count * rows);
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
                    // Still validate the full state and its identity. Do not
                    // turn the prefix into a destination or a returned snapshot.
                    if (spm_only) continue;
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
        // Eight-layer verification groups share the same offset modulo four
        // but can use different attention precisions even without fast replay.
        const bool exact_range = verify && (fast_replay_.enabled || count == 8);
        sig.shapes = {count, exact_range ? first : first % 4, tp,
                      !stack_w8_.empty(), sparse, rows, draft};
        // All multi-layer target groups containing attention have a fixed
        // range per signature. Single-layer calls only key first modulo four.
        if (count == 1 && full_attention(first) && !stack_w8_.empty())
            key_attention_precision(sig, &stack_w8_[first]);
        key_experts(sig, first, count);
        const bool fixed22 = zero22_ && !verify && !draft && !cache_only && rows == 1 &&
                             !RpuKernelGraph::active().kernel_register_census_active();
        if (fixed22) {
            TORCH_CHECK(allow22_ && bound22_ == 40 && indexed_m1_ && !guarded_qsa_ && !mtp_ &&
                        !verify_k256_ && !RpuKernelGraph::active().kernel_register_census_active());
            sig.shapes.push_back(200122);
            if (addr23_) sig.shapes.push_back(230108);
        }
        if (indexed_m1_ && !verify && !draft) sig.shapes.push_back(1001);
        const bool gate4_m1 = hc_gate4_m1_ && indexed_m1_ && !verify && !draft && !cache_only &&
                              rows == 1 && !RpuKernelGraph::active().kernel_register_census_active();
        if (gate4_m1) sig.shapes.push_back(1006);
        using Recurrent = qwen4_a2::Lease;
        static_assert(2 * bank_size == Recurrent::stride27);
        // Paged M1 already emits one 39-layer graph. Keep the existing
        // QSA/SDPA dispatch, KV patch locations and the layer-20 broadcast.
        const bool joined_pages = joined_m1 && pos < context && first == 1 && joined27_ &&
                                  update_gdn && owner27 && owner27->join27 &&
                                  owner27->active27(this, pos, first);
        const bool group27 = (first == 0 && count == 1 && ple && (pos >= context || joined27_)) ||
                             joined_compact || joined_pages ||
                             (compact && ((first == 1 && count == 19) || (first == 20 && count == 20)));
        const bool candidate27 = resident27_ && owner27 && (update_gdn || initial) && fixed22 && group27 &&
                                 tp == 8 && addr23_ && columns25_;
        if (candidate27 && first == 0 && owner27->eligible27(pos) && !owner27->held27 &&
            !rpu_graph_async_end_pending() && !rpu_graph_async_end_unconfirmed() &&
            (!initial || retain_initial_mixer(*owner27))) {
            owner27->acquire27(this, joined27_ && stream27_ && direct_v27_ &&
                              compare27_ && four26_ && compact_top512_ && long23_ == 3 ? 9 : 0,
                              hc_send27_ && gate4_m1 && owner_sum27_ && fast_replay_.enabled &&
                              !stack_w8_.empty() && g_rpu_ddr_flush_force_enabled,
                              short_full_index_ && owner27->short_request);
            owner27->join27 = joined27_ && owner27->held27.has_value();
        }
        const bool resident = owner27 && owner27->held27.has_value();
        const bool load27 = resident && pos == owner27->begin27;
        const bool store27 = resident && pos == owner27->last27 && owner27->export27;
        TORCH_CHECK(!spm_only || (resident && !store27 && load27 == initial),
                    "Qwen4 read-only GDN cannot write its prefix");
        if (resident) {
            TORCH_CHECK(!initial || (load27 && !store27 && owner27->join27 && !update_gdn),
                        "Qwen4 initial GDN load cannot overwrite its prefix");
            TORCH_CHECK(candidate27 && owner27->active27(this, pos, first),
                        "Qwen4 invalid private GDN range or owner");
            for (int j = 0; j < count; ++j) {
                const int layer = first + j;
                if (full_attention(layer)) continue;
                const auto *slot = owner27->states[40 + layer - layer / 4];
                TORCH_CHECK(slot && slot->unsafeGetTensorImpl() == state[index[j]].unsafeGetTensorImpl(),
                            "Qwen4 private GDN state identity changed");
            }
            // Different DMA sequences, same fixed top placement.
            sig.shapes.push_back(270100 + int(load27) + 2 * int(store27));
        }
        bool split_read26 = !resident && split_prefetch26_ && fixed22 && addr23_ && columns25_ &&
            indexed_m1_ && compact && target_group && !cache_only && !verify && tp == 8 &&
            !mtp_ && !verify_k256_ && !guarded_qsa_ &&
            ((first == 1 && count == 19) || (first == 20 && count == 20));
        std::array<uint64_t, 20> split_src26;
        if (split_read26) {
            for (int j = 1; j < count; ++j) {
                if (full_attention(first+j)) continue;
                const auto addr = devaddr(state[index[j]]);
                if (!addr || (addr & 31) || addr > UINT64_MAX - tp * bank_size * sizeof(c10::Half)) {
                    split_read26 = false;
                    break;
                }
                split_src26[j] = addr;
            }
        }
        const bool prefetch_gdn = !resident && (joined_m1 || split_read26) && !draft && rows == 1 &&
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
        // Bound both passes by the source stripe. At 4096 per rank the
        // payload range includes FP16 NaNs, even among masked candidates.
        const bool raw_top512 = compact_top512_ && compact && tp == 8 &&
                                (stripe == 512 || stripe == 1024 || stripe == 2048) &&
                                rows == 1 && indexed_m1_ && !mtp_ && !verify_k256_ &&
                                !verify && !draft && !cache_only;
        const bool use_slots23 = long23_ && compact && tp == 8 && rows == 1 &&
                                 !RpuKernelGraph::active().kernel_register_census_active() &&
                                 (stripe == 4096 || stripe == 8192) && compact_top512_ &&
                                 indexed_m1_ && !mtp_ && !verify_k256_ && !guarded_qsa_ &&
                                 !verify && !draft && !cache_only;
        const bool use_columns25 = columns25_ && target_group &&
                (raw_top512 || use_slots23) && !guarded_qsa_ && !draft && !cache_only &&
                !RpuKernelGraph::active().kernel_register_census_active();
        // Full reads retain every score, including any nonzero suffix.
        // The split first step checks each group here. The joined path
        // below also publishes the checked bases for this invocation.
        const bool short_full = short_full_index_ && owner27 && owner27->short_request &&
                                use_columns25 && stripe == 8192 &&
                                (joined_compact || admit_a2_24(stripe, pos, first, count, index,
                                                              state, nullptr, stripe, true));
        const int wanted27 = !short_full && !full27_ && index27_ && use_columns25
                             ? qwen4_a2::width27(stripe, pos) : 0;
        // The passed bases are only live for this invocation. The preflight
        // checks every address and every storage alias on every append.
        std::array<uint64_t, 70> current_bases;
        auto* approved = joined_compact && resident ? &current_bases : nullptr;
        int index_rows = 0;
        if (wanted27) {
            if (admit_a2_24(stripe, pos, first, count, index, state, approved, wanted27))
                index_rows = wanted27;
        } else if (!short_full && !full27_ && a2_mode24_ && use_slots23 && long23_ == 3 &&
                   admit_a2_24(stripe, pos, first, count, index, state, approved)) {
            index_rows = qwen4_a2::keep_rows / tp;
        }
        // A failed tail check keeps the original unstaged path. If there is
        // no smaller tile, a checked full read can still hide its transfer.
        const bool prefetch_index = joined_compact && resident && use_columns25 &&
                                    (stripe == 512 || stripe == 1024 ||
                                     stripe == 2048 || stripe == 4096 || stripe == 8192);
        const bool full_index = prefetch_index && (full27_ || (stream27_ && !wanted27 && !index_rows)) &&
                                admit_a2_24(stripe, pos, first, count, index, state, approved, stripe, true);
        const bool stream_index = full_index || (prefetch_index && stream27_ && wanted27 &&
                                                 index_rows == wanted27);
        const int staged_width = full_index ? stripe : index_rows;
        const int index_lanes = staged_width >= 4096 ? 7 : 4;
        if (stream_index) sig.shapes.push_back(280000 + index_lanes);
        const bool owner_sum = owner_sum27_ && (joined_compact || joined_pages) && resident && fixed22 && addr23_;
        if (owner_sum) sig.shapes.push_back(271327);
        const bool hc_send = hc_send27_ && owner_sum && gate4_m1;
        if (hc_send) sig.shapes.push_back(271527);
        const bool blend = hc_send;
        const bool shared_gate = hc_send && same_gates_;
        if (shared_gate) sig.shapes.push_back(287301);
        if (blend) sig.shapes.push_back(272527);
        const bool shared = shared27_ && owner_sum;
        if (shared) sig.shapes.push_back(271727);
        const bool network = route27_ && owner_sum && identity_expert_ids_;
        if (network) sig.shapes.push_back(271827);
        const bool direct_v = direct_v27_ && four26_ && joined_compact && resident && use_columns25;
        if (direct_v) sig.shapes.push_back(271927);
        const bool cmp27 = compare27_ && (raw_top512 || use_slots23) &&
                           !RpuKernelGraph::active().kernel_register_census_active();
        if (cmp27) sig.shapes.push_back(271127);
        const bool fold27 = direct_v && cmp27;
        const bool pool_q = fold27;
        const bool norm_all = hc_send;
        const int reserved = joined_compact && resident ? owner27->reserved_rows() : 0;
        const bool pinned = reserved && stream_index && pool_q && staged_width == owner27->keep_width;
        const int kept = pinned ? owner27->keep_count : 0;
        const bool reuse = reserved && owner27->match_tiles(pos, staged_width, pinned);
        if (reserved) {
            TORCH_CHECK(first == 1 && count == 39 && stripe <= reserved && direct_v && fold27 &&
                        index_rows <= reserved);
            sig.shapes.push_back(274400 + reserved);
            sig.shapes.push_back(274500 + kept * 2 + int(reuse));
        }
        const bool paged_cmp = compare27_ && paired_heads && m1_block_ids_.defined() &&
                               tp == 8 && rows == 1 && !cache_only && !mtp_ && !verify_k256_ &&
                               !RpuKernelGraph::active().kernel_register_census_active();
        if (paged_cmp) sig.shapes.push_back(272927);
        if (compact) {
            sig.shapes.push_back(cache_only ? -stripe : stripe);
            if (use_slots23) sig.shapes.push_back(long23_ == 3 ? 230102 : 230101);
            if (index_rows) sig.shapes.push_back(270500 + index_rows);
            if (use_columns25) sig.shapes.push_back(250064);
            if (use_columns25 && four26_) sig.shapes.push_back(260004);
            if (raw_top512) sig.shapes.push_back(1009);
            if (!cache_only && use_guarded_qsa(rows)) sig.shapes.push_back(1008);
        } else if (cache_only) sig.shapes.push_back(-1);
        else if (early) sig.shapes.push_back(-2);
        else if (sparse) sig.shapes.push_back(std::clamp<int64_t>(5120 - pos, 0, rows));
        if (project) sig.shapes.push_back(5 * hidden);
        if (ple) {
            sig.shapes.push_back(1005);
            for (const auto& weight : *ple)
                sig.shapes.push_back(rhino_lkn::RpuGetDevAddr(weight.data_ptr()));
        }
        // The synchronous owner holds the immutable stack until the lease
        // ends. Key both paths, including any changed physical weight bases.
        const bool use_norms = (joined_pages || (joined_compact && direct_v && pool_q)) &&
                               owner27->norms;
        // Only specialize the profiled shapes. Keep the original transfer
        // schedule for every unproven tail and every unpinned partial read.
        const bool weighted_index = use_norms && fold27 &&
            ((pinned && ((stripe == 4096 && index_rows == 2176) ||
                         (stripe == 8192 && index_rows == 4352))) ||
             (full_index && !reserved && stripe == 8192));
        if (weighted_index) sig.shapes.push_back(620002);
        bool fill_norms = false;
        if (use_norms) {
            static_assert(2 * hidden == Recurrent::gamma_bytes && 4 * index_width == 512);
            TORCH_CHECK(fixed_weights && hc_send && first == 1 && count == 39 && sparse &&
                        ((direct_v && pool_q) || joined_pages) && sig.dyn_dims.size() == 128,
                        "Qwen4 invalid fixed norm binding");
            fill_norms = load27 || owner27->norm_sources != sig.dyn_dims;
            if (fill_norms) owner27->norm_sources.clear();
            sig.shapes.push_back(600000 + 2 * reserved + int(fill_norms));
            if (owner27->packed_norms) sig.shapes.push_back(610061);
        }
        // No pending work can escape this 39-layer graph. Keep fresh or
        // changed normalization weights on the existing full-copy path.
        const bool update_rows = shared_gate && hc_update_ && use_norms && !fill_norms;
        if (update_rows) sig.shapes.push_back(308801);
        auto& b = buffers(sig, expert_ids_, rows, ple ? 5 * hidden : x.size(1), ple ? 9 * hidden : rows * 8192, false);
        const int headers = count*rows*32;
        const bool patch27 = incremental27_ && fixed22 && compact && target_group &&
                             indexed_m1_ && !cache_only && tp == 8 && group27 &&
                             g_rpu_ddr_flush_force_enabled;
        int next_complete27 = -1;
        if (compact && !cache_only) {
            if (!b.mask.defined()) {
                b.mask = at::empty({headers + (1+rows)*tp*stripe}, expert_ids_.options());
                auto* ids = reinterpret_cast<uint16_t*>(b.mask.data_ptr()) + headers;
                for (int j = 0; j < tp*stripe; ++j) ids[j] = j;
                rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
            }
            auto* bias = b.mask.data_ptr<c10::Half>() + headers + tp*stripe;
            // IDs are constant for the lifetime of this shape-keyed slot.
            // The single-row mask can move in either direction between calls.
            const int previous = b.complete27;
            b.complete27 = -1;
            if (patch27 && previous >= 0) {
                const int complete = (pos + 1) / 4;
                const int lo = std::min(previous, complete), hi = std::max(previous, complete);
                TORCH_CHECK(hi <= tp*stripe, "invalid Qwen4 compact bias range");
                if (lo != hi) {
                    std::fill(bias+lo, bias+hi, c10::Half(previous < complete ? 0.f : -65504.f));
                    const int begin = lo / 32 * 32;
                    const int bytes = ((hi + 31) / 32 * 32 - begin) * 2;
                    rpu_ddr_flush_force_sized(bias+begin, bytes);
                    stats27_[5] += bytes;
                }
                next_complete27 = complete;
                ++stats27_[4];
            } else for (int r=0; r<rows; ++r, bias+=tp*stripe) {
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

        const bool reuse_bases = approved && (index_rows || full_index);
        const auto state_address = [&](int slot) {
            return reuse_bases ? current_bases[slot] : devaddr(state[slot]);
        };
        int bank = 1;
        for (int j = 0; j < count; ++j) {
            const auto& layer = stack_[first + j];
            auto& live = b.bindings[j];
            if (full_attention(first + j)) {
                if (!fixed_weights) live[0] = devaddr(layer.mixer[2]);
                if (sparse) {
                    const auto& raw = state[index[j] + 2];
                    const auto begin = raw_start(state[index[j]], raw);
                    const auto raw_addr = state_address(index[j] + 2), pool_addr = state_address(index[j] + 3);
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
                    const auto k = state_address(index[j]), v = state_address(index[j] + 1);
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
                live[0] = split_read26 && j > 0 ? split_src26[j] : state_address(index[j]);
                if (!fixed_weights) live[1] = devaddr(layer.mixer[3]);
                if (spm_only) {
                    // The resident load and carry signatures contain no
                    // GDN output DMA. Clear any address left in this slot.
                    live[2] = 0;
                } else {
                    for (int r = 0; r < rows; ++r) {
                        live[verify ? 10+r : 2] = update_gdn ? live[0] : devaddr(next[bank]);
                        ++bank;
                    }
                }
            }
            if (!fixed_weights) {
                live[3] = devaddr(layer.before[0]);
                live[4] = devaddr(layer.after[0]);
            }
        }
        if (compact && !cache_only) {
            if (next_complete27 >= 0) {
                rpu_ddr_flush_force_sized(b.mask.data_ptr(), headers * 2);
                stats27_[5] += headers * 2;
            } else {
                rpu_ddr_flush_force_sized(b.mask.data_ptr(), b.mask.nbytes());
                if (patch27) stats27_[5] += b.mask.nbytes();
            }
            if (patch27) b.complete27 = (pos + 1) / 4;
        }
        // Refresh this slot even when the graph skips its op walk.
        const uint32_t tile_base = reserved ? SPM_ALLOC.addr(0, owner27->tile_offset()) : 0;
        const auto tile = [&](int n) {
            return tile_base + static_cast<uint32_t>(n * staged_width * IndexRead27::bytes);
        };
        if (stream_index && b.index_bank27)
            b.index_dst27 = IndexRead27::destination(b.index_bank27, staged_width, pos);
        for (int i = 0; i < kept; ++i)
            b.tile_dst[i] = IndexRead27::destination(tile(i), staged_width, pos);
        next[0] = execute(sig, b, [&](uint32_t streams, auto alloc) {
            const bool old_gather = gather_m1_;
            const bool old_w8 = fast_w8_;
            const auto reset = c10::make_scope_exit([old_gather, old_w8] {
                gather_m1_ = old_gather;
                fast_w8_ = old_w8;
            });
            // hc_send is part of the capture key. Its binding checks every
            // W8 program, and excludes census, prefill, draft and verification.
            fast_w8_ = hc_send;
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
            // Reuse after BMM. Keep the storage live through the next three
            // GDN layers and across the layer 19 -> 20 broadcast.
            const auto history27 = reserved ? tile(kept) :
                                   stream_index ? alloc(staged_width * index_width) : 0u;
            if (stream_index) {
                TORCH_CHECK(history27 && (!b.index_bank27 || b.index_bank27 == history27),
                            "Qwen4 prefetched bank moved");
                b.index_bank27 = history27;
                b.index_dst27 = IndexRead27::destination(history27, staged_width, pos);
            }
            // Reserve one 256-column projection and one 16-element gate
            // outside both scopes. After the join they are free for reuse.
            const uint32_t part = update_rows ? alloc(hidden / tp + 16) : 0;
            const uint32_t gates = part + sizeof(c10::Half) * (hidden / tp);
            uint32_t pending = 0;
            const uint32_t norm_base = use_norms ? SPM_ALLOC.addr(0, owner27->held27->offset()) : 0;
            for (int j = 0; j < count; ++j) {
                const auto n = use_norms ? norm_base + owner27->norm_offset(j) : 0u;
                const auto mixer = use_norms ? n + Recurrent::mixer_offset : 0u;
                const auto& layer = stack_[first + j];
                auto* live = b.bindings[j].data();
                const auto* quant = stack_w8_.empty() ? nullptr : &stack_w8_[first + j];
                if (verify) {
                    verify_layer(b, streams, layer, first+j, pos, state, index[j], live, *quant,
                                 ids, blocks, bias, rows, stripe, j, alloc);
                    continue;
                }
                if (joined_m1 && first + j == 20) {
                    TORCH_CHECK(!pending, "Qwen4 HC residual missing before broadcast");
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
                    const auto alpha = update_rows ? gates : alloc(16);
                    const auto u = stack_hc(streams, layer.before, alpha, live + 3, alloc, gate4_m1, fixed_weights, hc_send, blend,
                                            n, fill_norms, shared_gate, pending);
                    record_boundary(first + j, u, 1);
                    // Keep the output projection sharded until the four residual updates.
                    // The TP8 peer read publishes all shards before any scratch can retire.
                    const bool inject_shards = gather_m1_ && qwen4::vector_enabled() &&
                        ((streams | alpha) & 31u) == 0 &&
                        rpu_graph_program_contracts::audited_contracts(
                            KernelCache::instance().active_oplib_sha256(), "qwen4_hc_inject_m1");
                    TORCH_CHECK(!update_rows || inject_shards, "Qwen4 HC update requires sharded projection");
                    const auto y = update_rows ? part : alloc(inject_shards ? hidden / tp : hidden);
                    if (full_attention(first + j)) {
                        uint32_t additive = 0, plan = 0;
                        if (compact) {
                            plan = alloc(2*plan_words);
                            rpu_launch_ddr_broadcast_spm_dma(b.mask, j*32, 32, plan, tp);
                            const int bank = j / 4;
                            const bool saved_next = bank + 1 < kept;
                            const auto* next_pool = stream_index && j + 4 < count && !(reuse && saved_next)
                                ? b.bindings[j + 4].data() + 9 : nullptr;
                            const auto* patch = bank < kept ? &b.tile_dst[bank] : &b.index_dst27;
                            const IndexRead27 ahead{bank < kept ? tile(bank) : history27, next_pool,
                                                    index_rows ? index_rows : stripe, weighted_index ? 7 : index_lanes,
                                                    stream_index && (j >= 4 || reuse), patch,
                                                    saved_next ? tile(bank + 1) : history27, weighted_index};
                            long_selection(u, first+j, pos, stripe, live, plan, blocks, bias, alloc,
                                           fixed_weights, raw_top512, use_slots23, index_rows,
                                           (stream_index || reserved) ? &ahead : nullptr, cmp27, fold27, pool_q,
                                           use_norms ? n + Recurrent::index_offset : 0u, fill_norms);
                        } else if (early) {
                            select_blocks(u, first+j, pos, live, 0, 0, 0, alloc, true, false, fixed_weights, false,
                                          use_norms ? n + Recurrent::index_offset : 0u, fill_norms);
                        } else if (sparse) {
                            additive = alloc(context);
                            select_blocks(u, first+j, pos, live, bias, blocks, additive, alloc,
                                          /*cache_only=*/false, /*shard_index=*/paired_heads, fixed_weights, paged_cmp,
                                          use_norms ? n + Recurrent::index_offset : 0u, fill_norms);
                        }
                        emit_attention(b, u, layer.mixer, state[index[j]], state[index[j]+1],
                                       pos, alloc, y, live, quant, additive, false, plan,
                                       request.paired_heads, kv_readers, fixed_weights, inject_shards, use_columns25, direct_v,
                                       mixer, fill_norms);
                    } else {
                        const int i = (first+j) - (first+j)/4;
                        const uint32_t bank_addr = resident
                            ? SPM_ALLOC.addr(0, owner27->tile_offset() + owner27->reserved_rows() * qwen4_a2::row_bytes + i * Recurrent::stride27)
                            : (j == 0 ? 0u : staged);
                        emit_gdn(b, u, layer.mixer, alloc, y, live, quant, 1, fixed_weights,
                                 bank_addr, inject_shards, load27, resident && !store27, norm_all,
                                 mixer, fill_norms);
                    }
                    if (update_rows)
                        pending = part;
                    else if (inject_shards)
                        peer_read("qwen4_hc_inject_m1", 8, {streams, y, alpha});
                    else
                        inject_streams(streams, y, alpha, alloc);
                }
                {
                    SpmAllocator::ScopedTemporary scope;
                    const auto alpha = update_rows ? gates : alloc(16);
                    const auto u = stack_hc(streams, layer.after, alpha, live + 4, alloc, gate4_m1, fixed_weights, hc_send, blend,
                                            use_norms ? n + Recurrent::gamma_bytes : 0u, fill_norms, shared_gate, pending);
                    const auto y = update_rows ? part : alloc(owner_sum ? hidden / tp : hidden);
                    const auto* source = staged && j + 1 < count && !full_attention(first + j + 1)
                        ? b.bindings[j + 1].data() : nullptr;
                    const GdnRead read{source, staged};
                    stack_moe(u, y, ids, layer, alloc, 1, 0, indexed_m1_ && !draft, false,
                              source ? &read : nullptr, identity_expert_ids_, fixed22, fixed22 && addr23_, owner_sum, shared, network);
                    if (update_rows) {
                        // Rank zero is the sole reader at both boundaries.
                        // Publish before switching buffers or exporting DDR.
                        if (first + j == 19 || j + 1 == count) {
                            update_hc(streams, part, gates);
                            pending = 0;
                        }
                    } else if (owner_sum) {
                        peer_read("qwen4_hc_inject_m1", 8, {streams, y, alpha});
                    } else {
                        inject_streams(streams, y, alpha, alloc);
                    }
                }
            }
            TORCH_CHECK(!pending, "Qwen4 HC residual missing before export");
            rpu_launch_spm_copy_ddr_dma(streams, b.y, 0, rows * 8192);
            if (ple) {
                constexpr int width = 5 * hidden;
                const auto part = alloc(width / tp);
                decode_projection(streams + 4 * hidden * sizeof(c10::Half), ple->front(),
                                  part, 1, width, hidden, ple, 0);
                scatter_projection(part, b.y, 4 * hidden, width / tp);
            }
        }, &request, 0, cache_only);
        if (resident) {
            TORCH_CHECK(owner27->active27(this, pos, first), "Qwen4 lost live GDN banks");
            // Publish only after a successful execution under the same owner.
            if (fill_norms) owner27->norm_sources = sig.dyn_dims;
            if (pinned) owner27->keep_next = pos + 1;
            const int end = first + count;
            if (initial && ple && !owner27->export27)
                TORCH_CHECK(owner27->start_spm_only(this, pos), "Qwen4 initial lease was not retained");
            owner27->layer27 = end == 40 ? 0 : end;
            ++stats27_[0];
            if (end == 40) {
                ++owner27->cursor27;
                ++stats27_[1];
                stats27_[2] += int(load27);
                stats27_[3] += int(store27);
            }
        }
        return next;
    }
