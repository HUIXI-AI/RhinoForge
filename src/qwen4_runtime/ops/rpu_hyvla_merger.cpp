// rpu_hyvla_merger.cpp — Hy-VLA merger 的组轴（DwPooler）算子，两个独立 op。
//
// 背景：merger 的 proj1 已经 fuse 在 ViT 的 fused 图尾部，余下的 DwPooler
// （4 成员分组 → pooled → predictor → 组内 softmax → 加权求和）原来整段在 host 上跑，主机侧开销偏高。原因是 `mean.dim` / `softmax.int` 对**非最后一维**会静默
// 回落 CPU（`rpu_reduce.cpp:157` / `rpu_backend.cpp:2142`），放在 RPU 上反而更慢。
//
// 这里把组轴那两段搬回 device。能搬的**前提是 member-major 布局**
// `[4, G, D]`（G = 相机数 × 49 组）：这样"同一成员的全部组"在内存里是一整块，
// 组轴的三件事（pooled / softmax over 4 / 加权求和）全都退化成**扁平算子**，
// 可以直接按元素区间在 8 核间等分 —— 既不需要跨步 kernel，也不需要把数据复制到每核。
// member-major 由 ViT 尾部的两次 permute3d 产出（见 rpu_hyvit2_vision_model.cpp）。
//
// 分片：每核 N/8 个元素，N = G*D。**允许切在行中间** —— 这里全是逐元素运算，
// 行边界没有语义。`ddr_scatter_spm_dma` 正好是"按固定 core_stride 等分一段连续
// DDR"，与这个分片一一对应。
//
// ⚠️ 这**两个** op 都在 `GraphCache.capture` **之外**调用（merger 在 ViT 的 capture
// 结束之后、VLM 的 capture 之前），所以走 immediate 变体。此刻 SPM 的实测余量是
// 4809 KB/核（spm7_probe.py），而这里峰值只要 ~830 KB/核。
//
// 2026-08-06：本文件末尾新增的 `merger_fused` 把这两个 op 连同 host 侧的 4 次
// `F.linear` 一起收进**一个图内 op**（`RPU_HY_VLA_MERGER_IN_GRAPH`，默认 ON）。
// 开关 ON 时这两个 immediate op 不再被调用，保留它们是为了 A/B 与回退。

#include "rpu_ops.h"
#include "rpu_spm_allocator.h"
#include "rpu_eltwise.h"
#include <c10/util/Half.h>
#include <vector>

namespace {

constexpr int64_t kMembers = 4;   // 2×2 的组内成员数
constexpr int     kCores   = 8;

inline uint32_t align256(uint32_t v) { return (v + 255u) & ~255u; }

// ─────────────────────────────────────────────────────────────────────────────
// 把 merger 的 `proj1 [2048,1152]` 从 ViT 尾部搬进本 op。旧路径上它是全帧访存效率
// 最低的环节之一：`rpu_launch_linear_ddr_kernel` 在 partition=1 下每个核都要把整块输入
// [588,1152] 从 DDR 再读一遍（8 × 1.35 = 10.8 MB），并拖着一条三段 DDR 往返：
//   ViT: SPM→DDR 1.35 MB → linear_ddr → merger 把 2.41 MB 广播回 8 核（19.3 MB 裸露 DMA）。
//
// 搬进来之后：ViT 尾部直接把 [S,1152] 落到 tracked output；本 op 广播的是
// **1.35 MB 而不是 2.41 MB**（DDR 读 19.3 → 10.8 MB），proj1 变成和另外 4 枪同型的
// col-partition acc32 GEMM + 一次 all_gather。
//
// ⭐ **不新增任何 SPM**：proj1 的输入借 `a_sc`（它第一次被写是在步 ③ 的 gather，
// 此前是空的；需要 M4*K = 677376 元素 ≤ N4 = 1204224），输出借 `a_cs`（尺寸恰好
// 就是 col-shard M4*ln），只多一个 ln 大小的 bias 槽（512 B）。
//
// Python resolves the choice once: it explicitly passes both the ViT cold
// set_weights flag and this op's optional wp1/bp1 tensors.  The presence of
// those tensors is therefore this launcher's sole authority.
// ─────────────────────────────────────────────────────────────────────────────

// 校验 + 取形状。nxc/sc 都是 [4, G, D] fp16 RPU contiguous（member-major）。
struct MergerDims { int64_t G, D, N, per_core; };

MergerDims check_member_major(const at::Tensor& t, const char* who,
                              int64_t D_override = 0) {
    TORCH_CHECK(t.dim() == 3 && t.size(0) == kMembers,
                who, ": expected member-major [4, G, D], got ", t.sizes());
    TORCH_CHECK(t.scalar_type() == at::kHalf, who, ": must be FP16");
    TORCH_CHECK(t.is_contiguous(), who, ": must be contiguous");
    TORCH_CHECK(t.device().type() == at::kPrivateUse1, who, ": must be on the RPU device");
    // D_override != 0 ⇒ 输入是 proj1 **之前**的 [4,G,K]，链路其余部分按 D 走。
    const int64_t G = t.size(1), D = D_override ? D_override : t.size(2), N = G * D;
    // 分片要求能被核数整除。G*D = 147*2048 = 301056 ⇒ 37632/核。
    TORCH_CHECK(N % kCores == 0,
                who, ": G*D (", N, ") must be divisible by ", kCores);
    // core_stride_bytes 要 16B 对齐（add_dma 的 bytes%16 检查）。
    TORCH_CHECK(((N / kCores) * (int64_t)sizeof(c10::Half)) % 16 == 0,
                who, ": per-core byte stride must be 16B-aligned");
    return {G, D, N, N / kCores};
}

// 把 [4,G,D] 的第 m 个成员切片按核等分装进 SPM，返回各成员在 SPM 的基址。
std::vector<uint32_t> stage_members(const at::Tensor& t, const MergerDims& d,
                                    uint32_t base_off) {
    c10::Half* p = const_cast<c10::Half*>(t.data_ptr<c10::Half>());
    rpu_ddr_flush(p);
    const uint32_t stride = align256((uint32_t)(d.per_core * sizeof(c10::Half)));
    std::vector<uint32_t> addrs(kMembers);
    for (int64_t m = 0; m < kMembers; ++m) {
        const uint32_t off = base_off + (uint32_t)m * stride;
        rpu_launch_ddr_scatter_spm_dma(
            p + m * d.N, d.per_core,
            d.per_core * (int64_t)sizeof(c10::Half),
            SPM_ALLOC.addr(0, off), kCores);
        addrs[m] = SPM_ALLOC.addr(0, off);
    }
    return addrs;
}

}  // namespace

// =============================================================================
// merger_pool — pooled = Σ_m nxc[m]，**不除 4**，并平铺成 [4,G,D]
//
// 不除 4：pooled 的唯一消费者是 host 侧 `F.linear(pooled, Wb)`（predictor.0 按 K
// 拆分的后一半），所以 1/4 折进 Wb 即可。fp16 里乘 0.25 是精确的 2 的幂缩放
// （Wb 的量级 ~1e-2，缩放后 ~2.5e-3，远离非规格化），⇒ 少一次 kernel 且不损精度。
//
// 平铺成 [4,G,D]：这样 host 的两个 K 拆分 GEMM 输出形状相同，直接相加即可，
// **避开首轴隐式广播**（那在 RPU 上会静默产 NaN，见 HANDOFF 结论 10）。
// 多写的 3 份共 1.8 MB，带宽开销可以忽略。
// =============================================================================
at::Tensor rpu_hyvla_merger_pool(const at::Tensor& nxc) {
    TORCH_CHECK(!graph_dma::active(), "hyvla_merger_pool: eager only");
    const auto d = check_member_major(nxc, "hyvla_merger_pool");

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    const uint32_t stride = align256((uint32_t)(d.per_core * sizeof(c10::Half)));
    const uint32_t off_m   = SPM_ALLOC.alloc_temporary((size_t)stride * kMembers);
    const uint32_t off_acc = SPM_ALLOC.alloc_temporary((size_t)stride);
    const uint32_t acc = SPM_ALLOC.addr(0, off_acc);

    at::Tensor out = at::empty({kMembers, d.G, d.D},
        at::TensorOptions().dtype(at::kHalf).device(at::kPrivateUse1));
    c10::Half* op = out.data_ptr<c10::Half>();

    ScopedEagerAtomicBatch batch(!RpuKernelGraph::has_active(), kCores);
    const auto a = stage_members(nxc, d, off_m);

    // acc = ((m0 + m1) + m2) + m3
    rpu_launch_eltwise_binary_spm_kernel(a[0], a[1], acc, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(acc, a[2], acc, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(acc, a[3], acc, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);

    for (int64_t m = 0; m < kMembers; ++m) {
        rpu_launch_spm_scatter_ddr_dma(
            acc, op + m * d.N, d.per_core,
            d.per_core * (int64_t)sizeof(c10::Half), kCores);
    }
    if (batch.active()) {
        batch.submit();
    }
    rpu_ddr_flush(op);
    return out;
}

// =============================================================================
// merger_combine — 组内 softmax（成员轴）+ 加权求和
//
//   e_m = exp(sc[m] - max_m sc[m])
//   out = (Σ_m nxc[m] · e_m) / (Σ_m e_m)
//
// 写成"先加权求和再除一次"而不是"先 softmax 再加权求和"：数学等价，但把 4 次
// DIV 省成 1 次。max 减法是标准的 softmax 数值稳定化，与 host 的 `F.softmax` 同法。
// =============================================================================
at::Tensor rpu_hyvla_merger_combine(const at::Tensor& nxc, const at::Tensor& sc) {
    TORCH_CHECK(!graph_dma::active(), "hyvla_merger_combine: eager only");
    const auto d = check_member_major(nxc, "hyvla_merger_combine(nxc)");
    const auto ds = check_member_major(sc, "hyvla_merger_combine(sc)");
    TORCH_CHECK(d.G == ds.G && d.D == ds.D,
                "hyvla_merger_combine: nxc ", nxc.sizes(), " vs sc ", sc.sizes());

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    const uint32_t stride = align256((uint32_t)(d.per_core * sizeof(c10::Half)));
    const uint32_t off_x   = SPM_ALLOC.alloc_temporary((size_t)stride * kMembers);
    const uint32_t off_e   = SPM_ALLOC.alloc_temporary((size_t)stride * kMembers);
    const uint32_t off_mx  = SPM_ALLOC.alloc_temporary((size_t)stride);
    const uint32_t off_sum = SPM_ALLOC.alloc_temporary((size_t)stride);
    const uint32_t off_out = SPM_ALLOC.alloc_temporary((size_t)stride);
    const uint32_t mx  = SPM_ALLOC.addr(0, off_mx);
    const uint32_t sum = SPM_ALLOC.addr(0, off_sum);
    const uint32_t o   = SPM_ALLOC.addr(0, off_out);

    at::Tensor out = at::empty({d.G, d.D},
        at::TensorOptions().dtype(at::kHalf).device(at::kPrivateUse1));
    c10::Half* op = out.data_ptr<c10::Half>();

    ScopedEagerAtomicBatch batch(!RpuKernelGraph::has_active(), kCores);
    const auto x = stage_members(nxc, d, off_x);
    const auto e = stage_members(sc,  d, off_e);

    // mx = max over the 4 members
    rpu_launch_eltwise_binary_spm_kernel(e[0], e[1], mx, d.per_core,
                                         ValuOpType::MAX, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(mx, e[2], mx, d.per_core,
                                         ValuOpType::MAX, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(mx, e[3], mx, d.per_core,
                                         ValuOpType::MAX, c10::Half(1.0), kCores);

    // e_m = exp(sc_m - mx)   （原地覆盖 e[]）
    for (int64_t m = 0; m < kMembers; ++m) {
        rpu_launch_eltwise_binary_spm_kernel(e[m], mx, e[m], d.per_core,
                                             ValuOpType::SUB, c10::Half(1.0), kCores);
        rpu_launch_eltwise_unary_spm_kernel(e[m], e[m], d.per_core,
                                            ValuOpType::EXP, /*is_gelu=*/false, kCores);
    }

    // sum = Σ e_m ；out = Σ nxc_m·e_m（mx 用完，借它当乘积暂存）
    rpu_launch_eltwise_binary_spm_kernel(e[0], e[1], sum, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(sum, e[2], sum, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);
    rpu_launch_eltwise_binary_spm_kernel(sum, e[3], sum, d.per_core,
                                         ValuOpType::ADD, c10::Half(1.0), kCores);

    rpu_launch_eltwise_binary_spm_kernel(x[0], e[0], o, d.per_core,
                                         ValuOpType::MUL, c10::Half(1.0), kCores);
    for (int64_t m = 1; m < kMembers; ++m) {
        rpu_launch_eltwise_binary_spm_kernel(x[m], e[m], mx, d.per_core,
                                             ValuOpType::MUL, c10::Half(1.0), kCores);
        rpu_launch_eltwise_binary_spm_kernel(o, mx, o, d.per_core,
                                             ValuOpType::ADD, c10::Half(1.0), kCores);
    }
    rpu_launch_eltwise_binary_spm_kernel(o, sum, o, d.per_core,
                                         ValuOpType::DIV, c10::Half(1.0), kCores);

    rpu_launch_spm_scatter_ddr_dma(
        o, op, d.per_core, d.per_core * (int64_t)sizeof(c10::Half), kCores);
    if (batch.active()) {
        batch.submit();
    }
    rpu_ddr_flush(op);
    return out;
}

// =============================================================================
// merger_fused — 整条 merger 余部（pool → predictor → 组内 softmax 加权 → proj2）
// 收进**一个图内 op**。取代 host 侧的 `4×F.linear + 2×F.gelu + pool + combine`。
//
// 为什么值得写：旧路径开销绝大部分**不是算力，是 PASSTHROUGH 的每次同步派发开销**。
// 把多次 immediate launch 收拢进同一 capture 图即可消除逐次同步派发成本；
// R26（`patch_embed_multi` 从 capture 外搬进 capture 内）验证了同一机理：
// **进图 = 把每次同步派发换成一次批量提交**，这才是本 op 的主收益，SPM GEMM 同时也把
// 低效的 DDR linear 换成高带宽利用率的 SPM 路径。
//
// ⚠️ **必须在 `graph_cache.capture` 之内调用**（用的全是 graph-only wrapper）。
// 调用点在 ViT 的 capture **之后**、且要先 `spm_alloc_reset_temporary()` ——
// ViT capture 内只剩 2.05 MB/核，本 op 峰值 ~7.07 MB/核，只有回收掉 ViT 的
// temporary（实测 free 7.53 MB）才放得下。
//
// ── 布局：为什么是这样切的（这段是本 op 唯一的设计难点）──────────────────
// 三种分片在这条链上轮流出现，而**只有两种转换是有原语的**：
//   full（每核一份完整副本） --col-partition GEMM--> col-shard（每核 N/8 列）
//   col-shard --all_gather--> full
// 反过来（full → shard）**没有原语**：所有 kernel 收的是一个 SPM 地址、8 核共用，
// 无法让核 c 读自己那 1/8。⇒ 设计约束是"**永远不要产生一个之后还要再切片的 full**"。
//
// 由此定下：4 个 GEMM 全走 col-partition（输入 full、输出 col-shard），每个之后
// all_gather 回 full；而 pool / softmax / 加权求和这些**逐元素**运算直接在 full 上
// 做 —— 8 个核各算一遍同样的结果。冗余 8×，但它们是 SPM 内的 eltwise，
// 相比省下的 DDR 往返可以忽略；换取的是整条链一次 DDR 中转都没有。
//
// 数值上与 host 版逐项对应，只有一处**代数重排**：host 版把 `pooled` 平铺成
// [4,G,D] 再做 M=588 的 GEMM，这里改成 M=147 算一次、再广播加到 4 个成员上
// （`pooled` 对 4 个成员本来就相同）⇒ 同值、少 3/4 的 GEMM 计算。
//
// Match the FP32 accumulation used by the F.linear DDR path. The ACC16
// variant rounds partial sums before the reduction is complete.
// =============================================================================
at::Tensor rpu_hyvla_merger_fused(
    const at::Tensor& nxc,
    const at::Tensor& wa,  const at::Tensor& b0,
    const at::Tensor& wb,
    const at::Tensor& w2,  const at::Tensor& b2,
    const at::Tensor& wp2, const at::Tensor& bp2,
    const c10::optional<at::Tensor>& wp1,
    const c10::optional<at::Tensor>& bp1,
    int64_t num_cores) {
    // proj1 进图 ⇒ nxc 是 proj1 **之前**的 [4,G,K]，输出维 D 由 wp1 决定。
    const bool proj1 = wp1.has_value() && wp1->defined();
    TORCH_CHECK(proj1 == (bp1.has_value() && bp1->defined()),
                "hyvla_merger_fused: wp1/bp1 必须同时给或同时不给");
    const int64_t K = nxc.size(2);
    const auto d = check_member_major(nxc, "hyvla_merger_fused",
                                      proj1 ? wp1->size(0) : 0);
    const int64_t G = d.G, D = d.D;
    if (proj1) {
        TORCH_CHECK(wp1->dim() == 2 && wp1->size(1) == K,
                    "hyvla_merger_fused: wp1 应为 [D, K]=[", D, ",", K,
                    "]，实得 ", wp1->sizes());
        TORCH_CHECK(K <= D, "hyvla_merger_fused: proj1 借 a_sc 暂存输入，"
                    "要求 K(", K, ") <= D(", D, ")");
    }
    TORCH_CHECK(num_cores == kCores || num_cores == 4,
                "hyvla_merger_fused: num_cores must be 4 or 8, got ", num_cores);
    const int cores = static_cast<int>(num_cores);
    TORCH_CHECK(D % (16 * cores) == 0,
                "hyvla_merger_fused: D (", D, ") must be divisible by ", 16 * cores);
    // 4 核时 col-shard 宽一倍（a_cs/a_csb/a_cso 各翻倍），整帧 3 相机的峰值约
    // 7.53 MB/核，放不进 ViT 回收后的余量 ⇒ 逐相机（49 组）分块跑同一条链。
    // 组之间没有任何耦合（pool/softmax 只在组内 4 个成员间），分块是精确等价的。
    // 8 核保持整帧一块，发射序列与原来逐条相同。
    constexpr int64_t kGroupsPerCamera = 49;
    TORCH_CHECK(cores == kCores || G % kGroupsPerCamera == 0,
                "hyvla_merger_fused: four-core chunks need whole cameras (G=", G, ")");
    const int64_t Gc  = cores == kCores ? G : kGroupsPerCamera;
    const int64_t ln  = D / cores;       // col-partition 的每核宽度
    const int64_t NG  = Gc * D;          // 一块里一个成员的元素数
    const int64_t N4  = kMembers * NG;   // 一块里全部 4 个成员
    const int64_t M4  = kMembers * Gc;   // GEMM 的行数

    if (!SPM_ALLOC.is_initialized()) SPM_ALLOC.init();
    const size_t B = sizeof(c10::Half);
    auto alloc = [&](int64_t elems) {
        return SPM_ALLOC.addr(0, SPM_ALLOC.alloc_temporary(align256((uint32_t)(elems * B))));
    };
    // 峰值 = 下面这些之和 ≈ 7.07 MB/核（硬门槛 7.5）。`sc` 被复用三次：
    // gather(sc) → GEMM3 的输入 → gather(sc2) → combine 的 e[]。
    const uint32_t a_nxc  = alloc(N4);      // 2.41 MB  nxc，full
    const uint32_t a_sc   = alloc(N4);      // 2.41 MB  sc / sc2 / e[]，full
    const uint32_t a_pool = alloc(NG);      // 0.60 MB  pooled，之后复用为 mx / 乘积暂存
    const uint32_t a_sum  = alloc(NG);      // 0.60 MB  Σe，之后复用为末次 gather 的 dst
    const uint32_t a_out  = alloc(NG);      // 0.60 MB  加权和
    const uint32_t a_cs   = alloc(M4 * ln); // 0.30 MB  col-shard（GEMM 输出）
    const uint32_t a_csb  = alloc(Gc * ln);  // 0.075 MB pooled 那半的 col-shard
    const uint32_t a_cso  = alloc(Gc * ln);  // 0.075 MB proj2 的 col-shard
    const uint32_t a_ba   = alloc(ln);
    const uint32_t a_b2   = alloc(ln);
    const uint32_t a_bp   = alloc(ln);
    const uint32_t a_bp1  = proj1 ? alloc(ln) : 0u;   // proj1 的 bias（512 B）

    // ── 输入：nxc 每帧是新的 at::empty ⇒ 必须用 mutable 变体 ──────────────
    c10::Half* nxc_p = const_cast<c10::Half*>(nxc.data_ptr<c10::Half>());
    rpu_ddr_flush(nxc_p);
    static thread_local uint64_t merger_src_base = 0;
    merger_src_base = ::rhino_lkn::RpuGetDevAddr(nxc_p);
    // proj1 进图时广播的是 [4,G,K]（1.35 MB）而不是 [4,G,D]（2.41 MB），
    // 落在 a_sc（步 ③ 的 gather 之前它是空的）；否则照旧直接落 a_nxc。
    // 分块时每个成员是一段独立的连续行，在块循环里逐成员各发一次。
    const int64_t width = proj1 ? K : D;
    if (Gc == G) {
        rpu_launch_ddr_broadcast_spm_dma_mutable(
            &merger_src_base, /*src_offset_bytes=*/0,
            proj1 ? (kMembers * G * K) : N4, proj1 ? a_sc : a_nxc, cores);
    }

    // bias：col-partition ⇒ 核 c 要的是 bias[c*ln : (c+1)*ln]，正好是 scatter 的
    // 语义（连续块按核切）。权重是注册张量、地址稳定 ⇒ 用 fixed 变体。
    auto stage_bias = [&](const at::Tensor& b, uint32_t dst) {
        TORCH_CHECK(b.numel() == D, "hyvla_merger_fused: bias numel ", b.numel(),
                    " != D ", D);
        c10::Half* p = const_cast<c10::Half*>(b.data_ptr<c10::Half>());
        rpu_ddr_flush(p);
        rpu_launch_ddr_scatter_spm_dma(p, ln, ln * (int64_t)B, dst, cores);
    };
    stage_bias(b0, a_ba);
    stage_bias(b2, a_b2);
    stage_bias(bp2, a_bp);
    if (proj1) stage_bias(*bp1, a_bp1);

    at::Tensor out;
    c10::Half* op = nullptr;
    static thread_local uint64_t merger_dst_base = 0;
    for (int64_t g0 = 0; g0 < G; g0 += Gc) {
    if (Gc != G) {
        for (int64_t m = 0; m < kMembers; ++m) {
            rpu_launch_ddr_broadcast_spm_dma_mutable(
                &merger_src_base, (m * G + g0) * width * (int64_t)B, Gc * width,
                (proj1 ? a_sc : a_nxc) + (uint32_t)(m * Gc * width * (int64_t)B),
                cores);
        }
    }

    // ── ⓪ proj1（原来在 ViT 尾部走 linear_ddr，现与后续投影共享 SPM 路径）──
    // 与另外 4 枪同型：col-partition acc32 GEMM（输入 full → 输出 col-shard）
    // + all_gather 回 full。acc32 的理由见文件头（acc16 会把 E2E cos 推低一档）。
    if (proj1) {
        rpu_launch_linear_spm_to_spm_kernel(a_sc, *wp1, a_cs, M4, D, K,
                                            /*partition=*/1, cores, a_bp1);
        rpu_launch_all_gather_spm_kernel(
            a_cs, a_nxc, M4, ln, (int64_t)B, cores,
            rpu_resolve_all_gather_schedule(ln, (int64_t)B));
    }

    // ── ① pooled = Σ_m nxc[m]（**不除 4**，1/4 折在 Wb 里，与 host 版同）──
    auto member = [&](uint32_t base, int64_t m) {
        return (uint32_t)(base + (uint32_t)(m * NG * (int64_t)B));
    };
    rpu_launch_eltwise_binary_spm_kernel(member(a_nxc, 0), member(a_nxc, 1),
                                         a_pool, NG, ValuOpType::ADD,
                                         c10::Half(1.0), cores);
    for (int64_t m = 2; m < kMembers; ++m)
        rpu_launch_eltwise_binary_spm_kernel(a_pool, member(a_nxc, m), a_pool, NG,
                                             ValuOpType::ADD, c10::Half(1.0), cores);

    // ── ② predictor.0（K 拆两半）+ GELU ─────────────────────────────────
    rpu_launch_linear_spm_to_spm_kernel(a_nxc, wa, a_cs, M4, D, D,
                                              /*partition=*/1, cores, a_ba);
    rpu_launch_linear_spm_to_spm_kernel(a_pool, wb, a_csb, Gc, D, D,
                                              /*partition=*/1, cores, /*bias=*/0);
    // pooled 那半对 4 个成员相同 ⇒ 广播加（host 版是算 4 遍，同值）。
    for (int64_t m = 0; m < kMembers; ++m) {
        const uint32_t dst = (uint32_t)(a_cs + (uint32_t)(m * Gc * ln * (int64_t)B));
        rpu_launch_eltwise_binary_spm_kernel(dst, a_csb, dst, Gc * ln,
                                             ValuOpType::ADD, c10::Half(1.0), cores);
    }
    rpu_launch_eltwise_unary_spm_kernel(a_cs, a_cs, M4 * ln, ValuOpType::ADD,
                                        /*is_gelu=*/true, cores);

    // ── ③ predictor.2 ────────────────────────────────────────────────────
    rpu_launch_all_gather_spm_kernel(
        a_cs, a_sc, M4, ln, (int64_t)B, cores,
        rpu_resolve_all_gather_schedule(ln, (int64_t)B));
    rpu_launch_linear_spm_to_spm_kernel(a_sc, w2, a_cs, M4, D, D,
                                              /*partition=*/1, cores, a_b2);
    rpu_launch_all_gather_spm_kernel(
        a_cs, a_sc, M4, ln, (int64_t)B, cores,
        rpu_resolve_all_gather_schedule(ln, (int64_t)B));

    // ── ④ 组内 softmax + 加权求和（算法与 merger_combine 逐行相同）──────
    //   e_m = exp(sc_m - max_m sc_m)；out = (Σ_m nxc_m·e_m) / (Σ_m e_m)
    const uint32_t mx = a_pool;   // pooled 已经用完，借它当 max / 乘积暂存
    rpu_launch_eltwise_binary_spm_kernel(member(a_sc, 0), member(a_sc, 1), mx, NG,
                                         ValuOpType::MAX, c10::Half(1.0), cores);
    for (int64_t m = 2; m < kMembers; ++m)
        rpu_launch_eltwise_binary_spm_kernel(mx, member(a_sc, m), mx, NG,
                                             ValuOpType::MAX, c10::Half(1.0), cores);
    for (int64_t m = 0; m < kMembers; ++m) {
        const uint32_t e = member(a_sc, m);
        rpu_launch_eltwise_binary_spm_kernel(e, mx, e, NG, ValuOpType::SUB,
                                             c10::Half(1.0), cores);
        rpu_launch_eltwise_unary_spm_kernel(e, e, NG, ValuOpType::EXP,
                                            /*is_gelu=*/false, cores);
    }
    rpu_launch_eltwise_binary_spm_kernel(member(a_sc, 0), member(a_sc, 1), a_sum, NG,
                                         ValuOpType::ADD, c10::Half(1.0), cores);
    for (int64_t m = 2; m < kMembers; ++m)
        rpu_launch_eltwise_binary_spm_kernel(a_sum, member(a_sc, m), a_sum, NG,
                                             ValuOpType::ADD, c10::Half(1.0), cores);
    rpu_launch_eltwise_binary_spm_kernel(member(a_nxc, 0), member(a_sc, 0), a_out, NG,
                                         ValuOpType::MUL, c10::Half(1.0), cores);
    for (int64_t m = 1; m < kMembers; ++m) {
        rpu_launch_eltwise_binary_spm_kernel(member(a_nxc, m), member(a_sc, m), mx, NG,
                                             ValuOpType::MUL, c10::Half(1.0), cores);
        rpu_launch_eltwise_binary_spm_kernel(a_out, mx, a_out, NG, ValuOpType::ADD,
                                             c10::Half(1.0), cores);
    }
    rpu_launch_eltwise_binary_spm_kernel(a_out, a_sum, a_out, NG, ValuOpType::DIV,
                                         c10::Half(1.0), cores);

    // ── ⑤ GELU + proj2 ──────────────────────────────────────────────────
    rpu_launch_eltwise_unary_spm_kernel(a_out, a_out, NG, ValuOpType::ADD,
                                        /*is_gelu=*/true, cores);
    rpu_launch_linear_spm_to_spm_kernel(a_out, wp2, a_cso, Gc, D, D,
                                              /*partition=*/1, cores, a_bp);
    rpu_launch_all_gather_spm_kernel(
        a_cso, a_sum, Gc, ln, (int64_t)B, cores,
        rpu_resolve_all_gather_schedule(ln, (int64_t)B));

    if (g0 == 0) {
        out = at::empty({G, D},
            at::TensorOptions().dtype(at::kHalf).device(at::kPrivateUse1));
        op = out.data_ptr<c10::Half>();
        merger_dst_base = ::rhino_lkn::RpuGetDevAddr(op);
    }
    rpu_launch_spm_copy_ddr_dma_mutable(a_sum, &merger_dst_base,
                                        /*dst_offset_bytes=*/g0 * D * (int64_t)B, NG);
    }
    rpu_ddr_flush(op);
    return out;
}
