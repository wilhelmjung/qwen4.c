// GDN 分块 prefill 的跨 chunk 递推 kernel（sm80）。接口声明见 gdn_chunk.cuh。
//
// 一个 block 负责一个 (b, h, Dv 半区)（64 列）：状态 S[128][64] 常驻 shared，在 kernel 内顺序
// 遍历 NC 个 chunk，每步 4 个小 GEMM（ops.cpp chunk_gated_delta_rule 的循环体）：
//   v_new = u - k_cum @ S          inter = q_dec @ S              （归约 Dk=128）
//   out   = inter + intra @ v_new  S      = S * decay + k_dec^T @ v_new（归约 C）
// Dv 各列在递推中完全独立，所以 grid = B*Hv*(Dv/64)；TP=1、Hv=32 时共 64 个 block。
// 8 个 warp 的分工：warp w 负责 k_cum/q_dec/intra 的第 {w, C/2-1-w} 个 16 行块（两块的 intra
// 工作量之和恒为 17 个 k-step，G3 均衡），k_dec^T 的第 w 个 16 行块；所有 warp 遍历全部
// 8 个 Dv n-tile。
// GEMM 走 bf16 tensor core（mma.m16n8k16），每个逻辑乘积拆成 hi/lo 三次 mma
// （A_h B_h + A_h B_l + A_l B_h）：乘积误差 ~2^-17 相对，累加 fp32，与 torch fp32 路径一致。
// S 与 v_new 在 shared 里直接存 bf16 hi/lo（写入时每元素拆一次），B 片段用 ldmatrix.trans
// 取；A 操作数按 mma 片段布局从 global 取、寄存器里拆分，软件预取深度 2。每个 chunk 分三段：
// A = k_cum @ S，B1 = q_dec @ S（读旧 S），B2 = intra @ v_new 与 k_dec^T @ v_new；后一段的
// 首批操作数在前一段开头就发出，用前一段的 mma 隐藏 global 延迟。
// u / k_cum 是 linalg_solve_triangular 的输出，最后两维是转置布局（stride (1, C)），以模板
// 参数同时支持两种布局，不做拷贝。图安全：无同步、无主机侧对设备数据的依赖。
#include "kernels/gdn_chunk.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qwen4::kernels {
namespace {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kDk = 128;                // 每头 key 维（G1/G2 的归约长度）
constexpr int kDvTile = 64;             // 每 block 负责的 value 列数（8 个 n-tile）
constexpr int kNTiles = kDvTile / 8;
// S / v_new 的 bf16 行跨距：72*2 = 144 B，行首 16 B 对齐（ldmatrix 要求），
// 且 ldmatrix.trans 与片段读写都无 bank 冲突。
constexpr int kSStride = 72;

// 不加 volatile：输入/输出约束已完整表达依赖，允许编译器把不同累加器的 mma 交错调度。
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 两个 fp32 打包成 bf16x2（RNE）：低 16 位 = lo，高 16 位 = hi。
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 h = __float22bfloat162_rn(make_float2(lo, hi));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float unpack_lo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float unpack_hi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

// 把 (x, y) 拆成 hi/lo 两对 bf16 写到行主的 shared 矩阵（4 B 对齐）。
__device__ __forceinline__ void store_hilo(__nv_bfloat16* ph, __nv_bfloat16* pl, float x, float y) {
    const uint32_t h = pack_bf16(x, y);
    const uint32_t l = pack_bf16(x - unpack_lo(h), y - unpack_hi(h));
    *reinterpret_cast<uint32_t*>(ph) = h;
    *reinterpret_cast<uint32_t*>(pl) = l;
}

struct FragA {
    uint32_t hi[4], lo[4];  // m16k16，每个 b32 两个 bf16
};
struct FragB {
    uint32_t hi[2], lo[2];  // k16n8
};

// e[i] = (A[r][2t], A[r][2t+1])，r 依次为 g, g+8, g, g+8；列 2t, 2t, 2t+8, 2t+8。
__device__ __forceinline__ FragA make_frag_a(const float2 (&e)[4]) {
    FragA f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f.hi[i] = pack_bf16(e[i].x, e[i].y);
        f.lo[i] = pack_bf16(e[i].x - unpack_lo(f.hi[i]), e[i].y - unpack_hi(f.hi[i]));
    }
    return f;
}

// B 片段（k16n8，mma 的 "col" 布局）从行主 bf16 矩阵 [k][n] 用 ldmatrix 转置加载。
// 32 个 lane 各给一行地址：lane 0..7 → k = 0..7，lane 8..15 → k = 8..15（lane 16..31 不用）。
__device__ __forceinline__ void ldmatrix_b(uint32_t (&r)[2], const __nv_bfloat16* addr) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(addr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(sa));
}

// d += A @ B 的三次 mma 按"遍"组织：pass 0 = hi*hi，1 = hi*lo，2 = lo*hi。同一遍里各 n-tile
// 的累加器相互独立，相邻两遍之间同一累加器隔了 kNTiles 条 mma，tensor core 不因依赖停顿。
template <int PASS, int NT>
__device__ __forceinline__ void mma_pass(float (*acc)[4], const FragA& a, const FragB* b) {
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint32_t* aa = (PASS == 2) ? a.lo : a.hi;
        const uint32_t* bb = (PASS == 1) ? b[j].lo : b[j].hi;
        mma_16816(acc[j], aa, bb);
    }
}

// 取同一行相邻两列 (x[row][col], x[row][col+1])。T=false：列连续，一个 LDG.64；
// T=true（solve_triangular 的转置输出，列跨距 sc=C）：两个 LDG.32，同一 32 B 扇区。
template <bool T>
__device__ __forceinline__ float2 load_pair(const float* rowp, int col, int sc) {
    if (T) return make_float2(rowp[col * sc], rowp[(col + 1) * sc]);
    return *reinterpret_cast<const float2*>(rowp + col);
}

template <int C>
struct kMTilesOf {
    static constexpr int value = C / 16;
};

// TK / TU：k_cum / u 的最后两维是否为转置布局。
template <int C, bool TK, bool TU>
__global__ void __launch_bounds__(kThreads) gdn_chunk_loop_kernel(
    const float* __restrict__ u,            // [BH, NC, C, Dv]，stride (u_s2, u_s3, u_s4)
    const float* __restrict__ k_cum,        // [BH, NC, C, Dk]，stride (kc_s2, kc_s3, kc_s4)
    const float* __restrict__ q_dec,        // [BH, NC, C, Dk]，连续
    const float* __restrict__ k_dec,        // [BH, NC, C, Dk]，连续
    const float* __restrict__ intra,        // [BH, NC, C, C]，连续
    const float* __restrict__ chunk_decay,  // [BH, NC]
    const float* __restrict__ s_init,       // [BH, Dk, Dv]，可为 null
    float* __restrict__ s_out,              // [BH, Dk, Dv]
    float* __restrict__ out,                // [BH, NC, C, Dv]，连续
    int NC, int Dv, int halves, int kc_s2, int kc_s3, int kc_s4, int u_s2, int u_s3, int u_s4) {
    constexpr int kMTiles = kMTilesOf<C>::value;  // 16 行块数（G1/G2 的 M，G3/G4 的 K）
    constexpr int kKTiles = kDk / 16;             // 8：G1/G2 的 k-step 数
    constexpr int kMPerWarp = kMTiles / kWarps;   // 2（C=256）或 1（C=128）
    static_assert(kMTiles == 16 || kMTiles == 8, "C must be 128 or 256");

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* Sh = smem;                      // [kDk][kSStride]
    __nv_bfloat16* Sl = Sh + kDk * kSStride;       // [kDk][kSStride]
    __nv_bfloat16* Vh = Sl + kDk * kSStride;       // [C][kSStride]
    __nv_bfloat16* Vl = Vh + C * kSStride;         // [C][kSStride]

    const int bh = blockIdx.x / halves;
    const int dv0 = (blockIdx.x - bh * halves) * kDvTile;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t2 = 2 * (lane & 3);
    const int lrow = lane & 15;  // ldmatrix 的行地址用

    // warp 负责的 m-tile：C=256 → {w, 15-w}（intra k-step 数 (w+1)+(16-w)=17，天然均衡）；
    // C=128 → {7-w | w-4}，使同一调度器上的两个 warp（w, w+4）k-step 数之和为 9。
    int mt[kMPerWarp];
#pragma unroll
    for (int m = 0; m < kMPerWarp; ++m) {
        mt[m] = (kMPerWarp == 2) ? (m == 0 ? warp : kMTiles - 1 - warp)
                                 : (warp < 4 ? 7 - warp : warp - 4);
    }

    // S 初态拆成 hi/lo（每次写一对相邻 dv 列）。
    for (int idx = threadIdx.x; idx < kDk * (kDvTile / 2); idx += kThreads) {
        const int d = idx / (kDvTile / 2), dv = 2 * (idx - d * (kDvTile / 2));
        const float* src =
            s_init ? s_init + (static_cast<int64_t>(bh) * kDk + d) * Dv + dv0 + dv : nullptr;
        store_hilo(Sh + d * kSStride + dv, Sl + d * kSStride + dv, s_init ? src[0] : 0.f,
                   s_init ? src[1] : 0.f);
    }
    __syncthreads();

    const int64_t bh_nc = static_cast<int64_t>(bh) * NC;
    const float* kc_bh = k_cum + bh_nc * kc_s2;
    const float* qd_bh = q_dec + bh_nc * C * kDk;
    const float* kd_bh = k_dec + bh_nc * C * kDk;
    const float* in_bh = intra + bh_nc * C * C;
    const float* cd_bh = chunk_decay + bh_nc;
    const float* u_bh = u + bh_nc * u_s2 + dv0 * u_s4;
    float* out_bh = out + bh_nc * C * Dv + dv0;

    // 预取深度 2：κ+2 的操作数在本步 mma 之前发出，用 tensor core 队列的停顿（每步 1~3K
    // cycle）隐藏 global 延迟。实测深度 2 最快：更深要么寄存器不够（C=256，累加器已占 160 个），
    // 要么一次发出太多请求反而更慢（C=128 实测深度 4 慢 13%）。
    constexpr int kDepthA = 2;
    constexpr int kDepthB = 2;

    for (int n = 0; n < NC; ++n) {
        const float* kc_n = kc_bh + static_cast<int64_t>(n) * kc_s2;
        const float* qd_n = qd_bh + static_cast<int64_t>(n) * C * kDk;
        const float* kd_n = kd_bh + static_cast<int64_t>(n) * C * kDk;
        const float* in_n = in_bh + static_cast<int64_t>(n) * C * C;
        const float* u_n = u_bh + static_cast<int64_t>(n) * u_s2;
        float* out_n = out_bh + static_cast<int64_t>(n) * C * Dv;
        // chunk_decay 在 Phase A 开头读入（B2 才用），由 A/B1 的 mma 隐藏延迟。
        float cd = cd_bh[n];
        asm volatile("" : "+f"(cd));

        // ---- 取数：都按 mma 的 A 片段布局 (行 g|g+8，列 2t|2t+8) 取 kMPerWarp 个 16×16 块 ----
        auto load_a = [&](int kap, float2 (&p)[kMPerWarp][4]) {
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                const int r0 = mt[m] * 16 + g;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int row = r0 + (h & 1) * 8;
                    const int col = kap * 16 + t2 + (h >> 1) * 8;
                    p[m][h] = load_pair<TK>(kc_n + row * kc_s3, col, kc_s4);
                }
            }
        };
        auto load_q = [&](int kap, float2 (&p)[kMPerWarp][4]) {
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                const int r0 = mt[m] * 16 + g;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int row = r0 + (h & 1) * 8;
                    const int col = kap * 16 + t2 + (h >> 1) * 8;
                    p[m][h] = *reinterpret_cast<const float2*>(qd_n + row * kDk + col);
                }
            }
        };
        auto load_b = [&](int kap, float2 (&p)[kMPerWarp][4], float (&q)[8]) {
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                if (kap <= mt[m]) {
                    const int r0 = mt[m] * 16 + g;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int row = r0 + (h & 1) * 8;
                        const int col = kap * 16 + t2 + (h >> 1) * 8;
                        p[m][h] = *reinterpret_cast<const float2*>(in_n + row * C + col);
                    }
                }
            }
            // A[m][k] = k_dec[k][d]，d = warp*16 + m；a 片段：(行 g|g+8 → d，列 2t|2t+8 → c)。
            const int d0 = warp * 16 + g, c0 = kap * 16 + t2;
#pragma unroll
            for (int qq = 0; qq < 2; ++qq) {
                const int c = c0 + qq * 8;
                q[4 * qq + 0] = kd_n[(c + 0) * kDk + d0 + 0];
                q[4 * qq + 1] = kd_n[(c + 1) * kDk + d0 + 0];
                q[4 * qq + 2] = kd_n[(c + 0) * kDk + d0 + 8];
                q[4 * qq + 3] = kd_n[(c + 1) * kDk + d0 + 8];
            }
        };
        auto load_sb = [&](int kap, FragB (&sb)[kNTiles]) {
#pragma unroll
            for (int j = 0; j < kNTiles; ++j) {
                const __nv_bfloat16* ph = Sh + (kap * 16 + lrow) * kSStride + 8 * j;
                ldmatrix_b(sb[j].hi, ph);
                ldmatrix_b(sb[j].lo, ph + kDk * kSStride);
            }
        };
        auto load_vb = [&](int kap, FragB (&vb)[kNTiles]) {
#pragma unroll
            for (int j = 0; j < kNTiles; ++j) {
                const __nv_bfloat16* ph = Vh + (kap * 16 + lrow) * kSStride + 8 * j;
                ldmatrix_b(vb[j].hi, ph);
                ldmatrix_b(vb[j].lo, ph + C * kSStride);
            }
        };
        auto frag_from = [&](const float (&q)[8]) {  // k_dec^T 片段的 8 个标量 → A 片段
            const float2 e[4] = {make_float2(q[0], q[1]), make_float2(q[2], q[3]),
                                 make_float2(q[4], q[5]), make_float2(q[6], q[7])};
            return make_frag_a(e);
        };

        // ---- 预取缓冲（寄存器环形）----
        float2 pa[kDepthA][kMPerWarp][4];   // Phase A：k_cum
        float2 pq[kDepthB][kMPerWarp][4];   // B1：q_dec
        float2 pi[kDepthB][kMPerWarp][4];   // B2：intra
        float pd[kDepthB][8];               // B2：k_dec^T
        // 后续阶段的首批操作数在此发出，由 Phase A / B1 的 mma 隐藏 global 延迟。
#pragma unroll
        for (int i = 0; i < kDepthB; ++i) load_q(i, pq[i]);
#pragma unroll
        for (int i = 0; i < kDepthB; ++i) load_b(i, pi[i], pd[i]);

        // ============ Phase A：v_new_acc = k_cum @ S（之后 v_new = u - v_new_acc）============
        float acc_v[kMPerWarp][kNTiles][4];
#pragma unroll
        for (int m = 0; m < kMPerWarp; ++m)
#pragma unroll
            for (int j = 0; j < kNTiles; ++j)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc_v[m][j][r] = 0.f;
        auto step_a = [&](int kap, float2 (&p)[kMPerWarp][4]) {
            FragB sb[kNTiles];
            load_sb(kap, sb);
            FragA ka[kMPerWarp];
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) ka[m] = make_frag_a(p[m]);
            if (kap + kDepthA < kKTiles) load_a(kap + kDepthA, p);
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                mma_pass<0, kNTiles>(acc_v[m], ka[m], sb);
                mma_pass<1, kNTiles>(acc_v[m], ka[m], sb);
                mma_pass<2, kNTiles>(acc_v[m], ka[m], sb);
            }
        };
#pragma unroll
        for (int i = 0; i < kDepthA; ++i) load_a(i, pa[i]);
        for (int kap = 0; kap < kKTiles; kap += kDepthA) {
#pragma unroll
            for (int i = 0; i < kDepthA; ++i) step_a(kap + i, pa[i]);
        }

        // v_new = u - acc_v → shared（bf16 hi/lo）。
#pragma unroll
        for (int m = 0; m < kMPerWarp; ++m) {
#pragma unroll
            for (int j = 0; j < kNTiles; ++j) {
                const int row = mt[m] * 16 + g, col = 8 * j + t2;
                const float2 u0 = load_pair<TU>(u_n + row * u_s3, col, u_s4);
                const float2 u1 = load_pair<TU>(u_n + (row + 8) * u_s3, col, u_s4);
                store_hilo(Vh + row * kSStride + col, Vl + row * kSStride + col,
                           u0.x - acc_v[m][j][0], u0.y - acc_v[m][j][1]);
                store_hilo(Vh + (row + 8) * kSStride + col, Vl + (row + 8) * kSStride + col,
                           u1.x - acc_v[m][j][2], u1.y - acc_v[m][j][3]);
            }
        }
        __syncthreads();

        // ============ Phase B1：inter_acc = q_dec @ S（读旧 S，在任何 S 写回之前）============
        // out 累加器：G2 与 G3 都加到这里（同一个 (m, j) 片段）。
        float acc_i[kMPerWarp][kNTiles][4];
#pragma unroll
        for (int m = 0; m < kMPerWarp; ++m)
#pragma unroll
            for (int j = 0; j < kNTiles; ++j)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc_i[m][j][r] = 0.f;
        auto step_b1 = [&](int kap, float2 (&p)[kMPerWarp][4]) {
            FragB sb[kNTiles];
            load_sb(kap, sb);
            FragA qa[kMPerWarp];
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) qa[m] = make_frag_a(p[m]);
            if (kap + kDepthB < kKTiles) load_q(kap + kDepthB, p);
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                mma_pass<0, kNTiles>(acc_i[m], qa[m], sb);
                mma_pass<1, kNTiles>(acc_i[m], qa[m], sb);
                mma_pass<2, kNTiles>(acc_i[m], qa[m], sb);
            }
        };
        for (int kap = 0; kap < kKTiles; kap += kDepthB) {
#pragma unroll
            for (int i = 0; i < kDepthB; ++i) step_b1(kap + i, pq[i]);
        }

        // ============ Phase B2：acc_i += intra @ v_new；S = S*cd + k_dec^T @ v_new ============
        // G4 累加器：d-tile = warp，8 个 n-tile；初值 S * cd（S = hi + lo）。
        float acc_s[kNTiles][4];
#pragma unroll
        for (int j = 0; j < kNTiles; ++j) {
            const int col = 8 * j + t2;
            const uint32_t h0 = *reinterpret_cast<const uint32_t*>(Sh + (warp * 16 + g) * kSStride + col);
            const uint32_t l0 = *reinterpret_cast<const uint32_t*>(Sl + (warp * 16 + g) * kSStride + col);
            const uint32_t h1 = *reinterpret_cast<const uint32_t*>(Sh + (warp * 16 + g + 8) * kSStride + col);
            const uint32_t l1 = *reinterpret_cast<const uint32_t*>(Sl + (warp * 16 + g + 8) * kSStride + col);
            acc_s[j][0] = (unpack_lo(h0) + unpack_lo(l0)) * cd;
            acc_s[j][1] = (unpack_hi(h0) + unpack_hi(l0)) * cd;
            acc_s[j][2] = (unpack_lo(h1) + unpack_lo(l1)) * cd;
            acc_s[j][3] = (unpack_hi(h1) + unpack_hi(l1)) * cd;
        }
        auto step_b2 = [&](int kap, float2 (&p)[kMPerWarp][4], float (&q)[8]) {
            FragA ia[kMPerWarp], da;
#pragma unroll
            for (int m = 0; m < kMPerWarp; ++m) {
                if (kap <= mt[m]) ia[m] = make_frag_a(p[m]);
            }
            da = frag_from(q);
            if (kap + kDepthB < kMTiles) load_b(kap + kDepthB, p, q);
            FragB vb[kNTiles];
            load_vb(kap, vb);
            // 每一遍里 G4 与各 G3 行块的累加器互不依赖，一起排进 tensor core。
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                if (pass == 0) mma_pass<0, kNTiles>(acc_s, da, vb);
                if (pass == 1) mma_pass<1, kNTiles>(acc_s, da, vb);
                if (pass == 2) mma_pass<2, kNTiles>(acc_s, da, vb);
#pragma unroll
                for (int m = 0; m < kMPerWarp; ++m) {
                    if (kap <= mt[m]) {
                        if (pass == 0) mma_pass<0, kNTiles>(acc_i[m], ia[m], vb);
                        if (pass == 1) mma_pass<1, kNTiles>(acc_i[m], ia[m], vb);
                        if (pass == 2) mma_pass<2, kNTiles>(acc_i[m], ia[m], vb);
                    }
                }
            }
        };
        for (int kap = 0; kap < kMTiles; kap += kDepthB) {
#pragma unroll
            for (int i = 0; i < kDepthB; ++i) step_b2(kap + i, pi[i], pd[i]);
        }

        // out ← acc_i（inter + intra @ v_new）。
#pragma unroll
        for (int m = 0; m < kMPerWarp; ++m) {
#pragma unroll
            for (int j = 0; j < kNTiles; ++j) {
                const int row = mt[m] * 16 + g, col = 8 * j + t2;
                *reinterpret_cast<float2*>(out_n + row * Dv + col) =
                    make_float2(acc_i[m][j][0], acc_i[m][j][1]);
                *reinterpret_cast<float2*>(out_n + (row + 8) * Dv + col) =
                    make_float2(acc_i[m][j][2], acc_i[m][j][3]);
            }
        }
        // S ← acc_s（拆成 hi/lo）。
#pragma unroll
        for (int j = 0; j < kNTiles; ++j) {
            const int col = 8 * j + t2, row = warp * 16 + g;
            store_hilo(Sh + row * kSStride + col, Sl + row * kSStride + col, acc_s[j][0], acc_s[j][1]);
            store_hilo(Sh + (row + 8) * kSStride + col, Sl + (row + 8) * kSStride + col,
                       acc_s[j][2], acc_s[j][3]);
        }
        __syncthreads();
    }

    // 终态 S = hi + lo → global fp32。
    for (int idx = threadIdx.x; idx < kDk * kDvTile; idx += kThreads) {
        const int d = idx / kDvTile, dv = idx - d * kDvTile;
        s_out[(static_cast<int64_t>(bh) * kDk + d) * Dv + dv0 + dv] =
            __bfloat162float(Sh[d * kSStride + dv]) + __bfloat162float(Sl[d * kSStride + dv]);
    }
}

// 5 维张量 [B,Hv,NC,C,D] 的布局：0 = 行连续（stride (.., C*D, D, 1)），
// 1 = 转置（solve_triangular 输出：stride (.., C*D, C, 1, C)），-1 = 其它。
int layout_kind(const torch::Tensor& t) {
    const int64_t C = t.size(3), D = t.size(4);
    if (t.is_contiguous()) return 0;
    if (t.stride(4) == C && t.stride(3) == 1 && t.stride(2) == C * D &&
        t.stride(1) == t.size(2) * t.stride(2) && t.stride(0) == t.size(1) * t.stride(1)) {
        return 1;
    }
    return -1;
}

bool all_f32_cuda_contiguous(std::initializer_list<const torch::Tensor*> ts,
                             std::initializer_list<const char*> names) {
    auto it = ts.begin();
    auto nm = names.begin();
    for (; it != ts.end(); ++it, ++nm) {
        const torch::Tensor& t = **it;
        if (!t.defined() || !t.is_cuda() || !t.is_contiguous() ||
            t.scalar_type() != torch::kFloat32) {
            const char* dbg = std::getenv("QWEN4_GDN_KERNEL_DEBUG");
            if (dbg && dbg[0] == '1') {
                std::fprintf(stderr, "[gdn_chunk] %s: defined=%d cuda=%d contiguous=%d dtype=%d\n",
                             *nm, t.defined() ? 1 : 0, t.defined() && t.is_cuda() ? 1 : 0,
                             t.defined() && t.is_contiguous() ? 1 : 0,
                             t.defined() ? static_cast<int>(t.scalar_type()) : -1);
            }
            return false;
        }
    }
    return true;
}

// 回退原因只在 QWEN4_GDN_KERNEL_DEBUG=1 时打到 stderr（诊断"为什么没走 kernel"）。
bool gdn_reject(const char* why) {
    const char* dbg = std::getenv("QWEN4_GDN_KERNEL_DEBUG");
    if (dbg && dbg[0] == '1') std::fprintf(stderr, "[gdn_chunk] fallback: %s\n", why);
    return false;
}

constexpr size_t gdn_smem_bytes(int64_t C) {
    return static_cast<size_t>(2 * kDk + 2 * C) * kSStride * sizeof(__nv_bfloat16);
}

}  // namespace

bool gdn_chunk_cuda_available() {
    const char* dis = std::getenv("QWEN4_GDN_KERNEL");
    if (dis && dis[0] == '0') return false;
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

bool gdn_chunk_run(const torch::Tensor& u, const torch::Tensor& k_cum, const torch::Tensor& q_dec,
                   const torch::Tensor& k_dec, const torch::Tensor& intra,
                   const torch::Tensor& chunk_decay, torch::Tensor& S, torch::Tensor& out) {
    if (!all_f32_cuda_contiguous({&q_dec, &k_dec, &intra, &chunk_decay, &S, &out},
                                 {"q_dec", "k_dec", "intra", "chunk_decay", "S", "out"}) ||
        !u.is_cuda() || !k_cum.is_cuda() || u.scalar_type() != torch::kFloat32 ||
        k_cum.scalar_type() != torch::kFloat32) {
        return gdn_reject("inputs must be fp32 CUDA tensors (q_dec/k_dec/intra/decay/S/out contiguous)");
    }
    if (u.dim() != 5 || k_cum.dim() != 5 || intra.dim() != 5 || chunk_decay.dim() != 3 ||
        S.dim() != 4 || out.sizes() != u.sizes()) {
        return gdn_reject("rank mismatch");
    }
    const int64_t B = u.size(0), Hv = u.size(1), NC = u.size(2), C = u.size(3), Dv = u.size(4);
    const int64_t Dk = k_cum.size(4);
    if (NC <= 0 || Dk != kDk || Dv % kDvTile != 0 || (C != 128 && C != 256)) {
        return gdn_reject("need Dk=128, Dv%64==0, C in {128,256}");
    }
    if (q_dec.sizes() != k_cum.sizes() || k_dec.sizes() != k_cum.sizes()) {
        return gdn_reject("k_cum/q_dec/k_dec shape mismatch");
    }
    if (k_cum.size(0) != B || k_cum.size(1) != Hv || k_cum.size(2) != NC || k_cum.size(3) != C) {
        return gdn_reject("k_cum shape mismatch");
    }
    if (intra.size(0) != B || intra.size(1) != Hv || intra.size(2) != NC || intra.size(3) != C ||
        intra.size(4) != C) {
        return gdn_reject("intra shape mismatch");
    }
    if (chunk_decay.size(0) != B || chunk_decay.size(1) != Hv || chunk_decay.size(2) != NC) {
        return gdn_reject("chunk_decay shape mismatch");
    }
    if (S.size(0) != B || S.size(1) != Hv || S.size(2) != Dk || S.size(3) != Dv) {
        return gdn_reject("S shape mismatch");
    }
    const int ul = layout_kind(u), kl = layout_kind(k_cum);
    if (ul < 0 || kl < 0) return gdn_reject("u/k_cum layout not supported");
    if (u.get_device() != k_cum.get_device() || u.get_device() != q_dec.get_device() ||
        u.get_device() != k_dec.get_device() || u.get_device() != intra.get_device() ||
        u.get_device() != chunk_decay.get_device() || u.get_device() != S.get_device() ||
        u.get_device() != out.get_device()) {
        return gdn_reject("tensors on different devices");
    }

    const c10::cuda::OptionalCUDAGuard guard(u.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(u.get_device()).stream();
    const int halves = static_cast<int>(Dv / kDvTile);
    const int blocks = static_cast<int>(B * Hv * halves);
    const size_t smem = gdn_smem_bytes(C);
    const float* s_init = S.data_ptr<float>();
    float* s_out = S.data_ptr<float>();
    float* out_p = out.data_ptr<float>();
    const float* u_p = u.data_ptr<float>();
    const float* kc_p = k_cum.data_ptr<float>();
    const float* qd_p = q_dec.data_ptr<float>();
    const float* kd_p = k_dec.data_ptr<float>();
    const float* in_p = intra.data_ptr<float>();
    const float* cd_p = chunk_decay.data_ptr<float>();
    const int nci = static_cast<int>(NC), dvi = static_cast<int>(Dv);
    const int kc_s2 = static_cast<int>(k_cum.stride(2)), kc_s3 = static_cast<int>(k_cum.stride(3)),
              kc_s4 = static_cast<int>(k_cum.stride(4));
    const int u_s2 = static_cast<int>(u.stride(2)), u_s3 = static_cast<int>(u.stride(3)),
              u_s4 = static_cast<int>(u.stride(4));

    // 动态 smem 超过 48 KB，每个 kernel 实例只需放开一次上限（主机侧调用，不进 graph）。
    static bool attr_set[8] = {};
    auto launch = [&](auto kern, int idx) {
        if (!attr_set[idx]) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
            attr_set[idx] = true;
        }
        kern<<<blocks, kThreads, smem, stream>>>(u_p, kc_p, qd_p, kd_p, in_p, cd_p, s_init, s_out,
                                                 out_p, nci, dvi, halves, kc_s2, kc_s3, kc_s4,
                                                 u_s2, u_s3, u_s4);
    };
    const int variant = (kl ? 1 : 0) * 2 + (ul ? 1 : 0);
    const int idx = (C == 256 ? 4 : 0) + variant;
    switch (idx) {
        case 0: launch((gdn_chunk_loop_kernel<128, false, false>), 0); break;
        case 1: launch((gdn_chunk_loop_kernel<128, false, true>), 1); break;
        case 2: launch((gdn_chunk_loop_kernel<128, true, false>), 2); break;
        case 3: launch((gdn_chunk_loop_kernel<128, true, true>), 3); break;
        case 4: launch((gdn_chunk_loop_kernel<256, false, false>), 4); break;
        case 5: launch((gdn_chunk_loop_kernel<256, false, true>), 5); break;
        case 6: launch((gdn_chunk_loop_kernel<256, true, false>), 6); break;
        default: launch((gdn_chunk_loop_kernel<256, true, true>), 7); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

}  // namespace qwen4::kernels
