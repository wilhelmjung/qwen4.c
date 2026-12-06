// GDN 分块 prefill 前置段 kernel（sm80）。接口声明见 gdn_preloop.cuh。
//
// 一个 block（8 warp）负责一个 (b, h, chunk)，即 B*Hv*NC 个 block；C=Dk=Dv=128。所有中间量留在
// shared / 寄存器，全局只读原始 q/k/v/g/beta，只写 u、k_cum、q_dec、k_dec、intra、chunk_decay。
//   阶段 0  K/Q 块（bf16）载入 shared；每行 fp32 平方和 → l2norm 尺度 sk/sq；g 的 cumsum。
//   阶段 1  warp w 算第 16w 行条的 Q·Kᵀ（bf16 mma，输入是模型原始 bf16，乘积精确、fp32 累加），
//           epilogue 乘 sq_i·sk_j·pairwise[i,j] → intra；再写 q_dec = sq_i·exp(cum_i)·q_i。
//   阶段 2  同样的 K·Kᵀ，epilogue 乘 sk_i·sk_j·beta_j·pairwise（严格下三角）→ L = I - ut 存 shared
//           （bf16 hi/lo）；写 k_dec、chunk_decay；求各 16×16 对角块的逆 T_m = (I - D_m)^{-1}（fp32
//           前代），并预乘 L'[m][j] = T_m·L[m][j]。
//   阶段 3  块前代 X_m = T_m·B_m + Σ_{j<m} L'[m][j]·X_j，X = [u | k_cum] 分两遍（各 128 列）做；warp w
//           负责第 32w..32w+32 列。L'/X 存 bf16 hi/lo，每个逻辑乘积拆成三次 mma（A_h B_h + A_h B_l +
//           A_l B_h，相对误差 ~2^-17），累加 fp32。X_m 的初值 B_m 直接从全局 v/k 以 bf16 载入（hi 精确，
//           lo=0），行尺度 beta_i / beta_i·sk_i·exp(cum_i) 并入 T_m 的列。
// pairwise[i,j] = exp(cum_i - cum_j) 在 epilogue 里按元素算，不再物化 [B,Hv,NC,C,C] 的 fp32 张量。
// q/k/v 允许是 qkv.narrow(...) 的视图：head 维连续、T 维任意跨距（16 B 对齐）。padding 行（T 之外）
// 全部置零，与 fp32 路径的 constant_pad_nd 一致。图安全：无同步、无主机侧对设备数据的依赖。
#include "kernels/gdn_preloop.cuh"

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

constexpr int kC = 128;      // chunk 行数
constexpr int kD = 128;      // Dk = Dv
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kPitch = 136;  // bf16 矩阵行跨距：+8 bf16 = 16 B，ldmatrix 行地址落在不同 bank 组
constexpr int kTile = kC * kPitch;
constexpr int kTPitch = 20;  // T_m 块 fp32 行跨距（4 B 读无 bank 冲突）
constexpr size_t kSmemBytes =
    static_cast<size_t>(4 * kTile) * sizeof(__nv_bfloat16) +
    static_cast<size_t>(8 * 16 * kTPitch + 5 * kC) * sizeof(float);

__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 行主 [16 行][16 列] bf16 块：lane 0-7 给行 0-7（列 col）、8-15 行 8-15、16-23 行 0-7（列 col+8）、
// 24-31 行 8-15（列 col+8）的地址。非转置版本按 A 片段布局出 4 个寄存器；转置版本（.trans）出 B
// 片段：r[0],r[1] = 列 col 起 n8 片段的 (b0,b1)，r[2],r[3] = 列 col+8 起的 (b0,b1)。
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const __nv_bfloat16* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const __nv_bfloat16* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)) : "memory");
}

struct FragA {
    uint32_t hi[4], lo[4];  // m16k16，每个 b32 两个 bf16
};

// A 片段来自两个 fp32 smem 行 rg / rg8（mma 布局里的 g 与 g+8 行），取列 col..col+1 与 col+8..col+9，
// 拆成 hi/lo。col_scale 非空时按 k 列缩放（把初值的行尺度并入 T_m）。
__device__ __forceinline__ FragA frag_a_from_rows(const float* rg, const float* rg8, int col,
                                                   const float* col_scale) {
    float v[4][2] = {{rg[col], rg[col + 1]},
                     {rg8[col], rg8[col + 1]},
                     {rg[col + 8], rg[col + 9]},
                     {rg8[col + 8], rg8[col + 9]}};
    FragA f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (col_scale != nullptr) {
            const int k = (i < 2) ? col : col + 8;
            v[i][0] *= col_scale[k];
            v[i][1] *= col_scale[k + 1];
        }
        f.hi[i] = pack_bf16(v[i][0], v[i][1]);
        f.lo[i] = pack_bf16(v[i][0] - unpack_lo(f.hi[i]), v[i][1] - unpack_hi(f.hi[i]));
    }
    return f;
}

// d += A @ B，hi/lo 三次 mma（A_h B_h + A_h B_l + A_l B_h）。
__device__ __forceinline__ void mma_hilo(float d[4], const FragA& a, uint32_t bh0, uint32_t bh1,
                                         uint32_t bl0, uint32_t bl1) {
    mma_16816(d, a.hi, bh0, bh1);
    mma_16816(d, a.hi, bl0, bl1);
    mma_16816(d, a.lo, bh0, bh1);
}

__global__ void __launch_bounds__(kThreads) gdn_preloop_kernel(
    const __nv_bfloat16* __restrict__ qp, const __nv_bfloat16* __restrict__ kp,
    const __nv_bfloat16* __restrict__ vp, const float* __restrict__ gp,
    const float* __restrict__ bp, float* __restrict__ up, float* __restrict__ kcp,
    float* __restrict__ qdp, float* __restrict__ kdp, float* __restrict__ inp,
    float* __restrict__ cdp, int T, int NC, int Hv, int rep, float eps, int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1, int64_t v_s0, int64_t v_s1, int64_t g_s0, int64_t g_s1, int64_t g_s2,
    int64_t b_s0, int64_t b_s1, int64_t b_s2, int dbg) {
    extern __shared__ char smem_raw[];
    __nv_bfloat16* K = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [128][136]
    __nv_bfloat16* Q = K + kTile;
    __nv_bfloat16* Lh = Q + kTile;
    __nv_bfloat16* Ll = Lh + kTile;
    float* Tm = reinterpret_cast<float*>(Ll + kTile);  // [8][16][20]
    float* cum = Tm + 8 * 16 * kTPitch;
    float* sq = cum + kC;
    float* sk = sq + kC;
    float* bet = sk + kC;
    float* cs = bet + kC;  // beta * sk * exp(cum)：k_cum 初值的行尺度
    __nv_bfloat16* Xh = K;  // 阶段 3 复用 K/Q 的空间
    __nv_bfloat16* Xl = Q;

    const int nc = blockIdx.x % NC, bh = blockIdx.x / NC;
    const int b = bh / Hv, h = bh - b * Hv, hq = h / rep;
    const int t0 = nc * kC;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = 2 * (lane & 3), lrow = lane & 15, lcol8 = (lane >> 4) << 3;

    const __nv_bfloat16* qb = qp + static_cast<int64_t>(b) * q_s0 + static_cast<int64_t>(t0) * q_s1 + hq * kD;
    const __nv_bfloat16* kb = kp + static_cast<int64_t>(b) * k_s0 + static_cast<int64_t>(t0) * k_s1 + hq * kD;
    const __nv_bfloat16* vb = vp + static_cast<int64_t>(b) * v_s0 + static_cast<int64_t>(t0) * v_s1 + h * kD;
    const float* gb = gp + static_cast<int64_t>(b) * g_s0 + static_cast<int64_t>(t0) * g_s1 + h * g_s2;
    const float* bbp = bp + static_cast<int64_t>(b) * b_s0 + static_cast<int64_t>(t0) * b_s1 + h * b_s2;
    const int64_t ob = static_cast<int64_t>(bh) * NC + nc;
    float* ub = up + ob * kC * kD;
    float* kcb = kcp + ob * kC * kD;
    float* qdb = qdp + ob * kC * kD;
    float* kdb = kdp + ob * kC * kD;
    float* ib = inp + ob * kC * kC;
    float* cdb = cdp + ob;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // ============ 阶段 0：K/Q 块、g/beta 载入；l2norm 尺度；cumsum ============
    for (int i = tid; i < kC * 16; i += kThreads) {
        const int r = i >> 4, c8 = (i & 15) << 3;
        const bool ok = t0 + r < T;
        uint4 z = zero4;
        if (ok) z = *reinterpret_cast<const uint4*>(kb + static_cast<int64_t>(r) * k_s1 + c8);
        *reinterpret_cast<uint4*>(K + r * kPitch + c8) = z;
        z = zero4;
        if (ok) z = *reinterpret_cast<const uint4*>(qb + static_cast<int64_t>(r) * q_s1 + c8);
        *reinterpret_cast<uint4*>(Q + r * kPitch + c8) = z;
    }
    if (tid < kC) {
        const bool ok = t0 + tid < T;
        cum[tid] = ok ? gb[static_cast<int64_t>(tid) * g_s1] : 0.f;
        bet[tid] = ok ? bbp[static_cast<int64_t>(tid) * b_s1] : 0.f;
    }
    __syncthreads();
    {
        // 每行两个线程各加 64 个平方（fp32），shfl 合并后 rsqrt。
        const int r = tid >> 1, half = tid & 1;
        float s = 0.f, s2 = 0.f;
        for (int j = 0; j < 8; ++j) {
            const int c8 = ((half << 3) + j) << 3;
            const uint4 kk = *reinterpret_cast<const uint4*>(K + r * kPitch + c8);
            const uint4 qq = *reinterpret_cast<const uint4*>(Q + r * kPitch + c8);
            const __nv_bfloat162* pk = reinterpret_cast<const __nv_bfloat162*>(&kk);
            const __nv_bfloat162* pq = reinterpret_cast<const __nv_bfloat162*>(&qq);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 fk = __bfloat1622float2(pk[e]);
                const float2 fq = __bfloat1622float2(pq[e]);
                s = fmaf(fk.x, fk.x, fmaf(fk.y, fk.y, s));
                s2 = fmaf(fq.x, fq.x, fmaf(fq.y, fq.y, s2));
            }
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
        if (half == 0) {
            sk[r] = rsqrtf(s + eps);
            sq[r] = rsqrtf(s2 + eps);
        }
    }
    if (tid == 0) {  // 128 元素的顺序前缀和
        float s = 0.f;
        for (int i = 0; i < kC; ++i) {
            s += cum[i];
            cum[i] = s;
        }
    }
    __syncthreads();
    if (tid < kC) cs[tid] = bet[tid] * sk[tid] * expf(cum[tid]);
    const float cum_last = cum[kC - 1];
    if (dbg == 6) {  // 调试：与阶段 3 相同的 (r, c8) 公式，但直接用 vb / v_s1
        if (warp == 0) {
            for (int it = 0; it < 2; ++it) {
                const int r = (lane >> 2) + 8 * it;
                const int c8 = (lane & 3) << 3;
                uint4 z = zero4;
                if (t0 + r < T) z = *reinterpret_cast<const uint4*>(vb + static_cast<int64_t>(r) * v_s1 + c8);
                const __nv_bfloat162* pz = reinterpret_cast<const __nv_bfloat162*>(&z);
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    *reinterpret_cast<float2*>(ub + r * kD + c8 + 2 * e) = __bfloat1622float2(pz[e]);
            }
        }
        return;
    }
    if (dbg == 5) {  // 调试：常量偏移直读 v，写到 u 的前 4 行
        if (tid == 0) {
            const uint4 z0 = *reinterpret_cast<const uint4*>(vb + 4096);
            const uint4 z1 = *reinterpret_cast<const uint4*>(vb + 8192);
            const uint4 z2 = *reinterpret_cast<const uint4*>(vb + 2 * v_s1);
            const uint4 z3 = *reinterpret_cast<const uint4*>(vb + 8 * v_s1);
            const uint4 zz[4] = {z0, z1, z2, z3};
            for (int i = 0; i < 4; ++i) {
                const __nv_bfloat162* pz = reinterpret_cast<const __nv_bfloat162*>(&zz[i]);
                for (int e = 0; e < 4; ++e) {
                    *reinterpret_cast<float2*>(ub + i * kD + 2 * e) = __bfloat1622float2(pz[e]);
                }
            }
        }
        return;
    }
    if (dbg == 4) {  // 调试：把收到的参数原样写到 u 后退出
        if (tid < 16) {
            const int64_t params[16] = {q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, g_s0, g_s1, g_s2,
                                        b_s0, b_s1, b_s2, t0, ob, Hv, rep};
            ub[tid] = static_cast<float>(params[tid]);
        }
        return;
    }

    // ============ 阶段 1：intra = (q·kᵀ) sq_i sk_j pairwise；q_dec ============
    {
        const int r0 = 16 * warp + g, r1 = r0 + 8;
        const float cr0 = cum[r0], cr1 = cum[r1], qr0 = sq[r0], qr1 = sq[r1];
        float acc[16][4];
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
        for (int kap = 0; kap < 8; ++kap) {
            uint32_t a[4];
            ldmatrix_x4(a, Q + (16 * warp + lrow) * kPitch + kap * 16 + lcol8);
#pragma unroll
            for (int j8 = 0; j8 < 8; ++j8) {
                // K 的 [n=j][k=d] 行主块非转置读入，就是 B 的 col 布局片段（B[k][n] = K[n][k]）。
                uint32_t bb[4];
                ldmatrix_x4(bb, K + (j8 * 16 + lrow) * kPitch + kap * 16 + lcol8);
                mma_16816(acc[2 * j8], a, bb[0], bb[2]);
                mma_16816(acc[2 * j8 + 1], a, bb[1], bb[3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c0 = 8 * i + t2, c1 = c0 + 1;
            const float kc0 = sk[c0], kc1 = sk[c1], cc0 = cum[c0], cc1 = cum[c1];
            const float p00 = (c0 <= r0) ? __expf(cr0 - cc0) : 0.f;
            const float p01 = (c1 <= r0) ? __expf(cr0 - cc1) : 0.f;
            const float p10 = (c0 <= r1) ? __expf(cr1 - cc0) : 0.f;
            const float p11 = (c1 <= r1) ? __expf(cr1 - cc1) : 0.f;
            *reinterpret_cast<float2*>(ib + r0 * kC + c0) =
                make_float2(acc[i][0] * (qr0 * kc0) * p00, acc[i][1] * (qr0 * kc1) * p01);
            *reinterpret_cast<float2*>(ib + r1 * kC + c0) =
                make_float2(acc[i][2] * (qr1 * kc0) * p10, acc[i][3] * (qr1 * kc1) * p11);
        }
        // q_dec[r][:] = sq_r exp(cum_r) q_r
        for (int i = lane; i < 16 * 16; i += 32) {
            const int r = 16 * warp + (i >> 4), c8 = (i & 15) << 3;
            const float s = sq[r] * expf(cum[r]);
            const uint4 qq = *reinterpret_cast<const uint4*>(Q + r * kPitch + c8);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&qq);
            float4 o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f0 = __bfloat1622float2(p[2 * e]);
                const float2 f1 = __bfloat1622float2(p[2 * e + 1]);
                o[e] = make_float4(f0.x * s, f0.y * s, f1.x * s, f1.y * s);
            }
            float* dst = qdb + r * kD + c8;
            reinterpret_cast<float4*>(dst)[0] = o[0];
            reinterpret_cast<float4*>(dst)[1] = o[1];
        }
    }

    // ============ 阶段 2：L = beta_j sk_i sk_j (k_i·k_j) pairwise（严格下三角）；k_dec；T_m；L' ============
    {
        const int r0 = 16 * warp + g, r1 = r0 + 8;
        const float cr0 = cum[r0], cr1 = cum[r1], kr0 = sk[r0], kr1 = sk[r1];
        float acc[16][4];
#pragma unroll
        for (int i = 0; i < 16; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
        for (int kap = 0; kap < 8; ++kap) {
            uint32_t a[4];
            ldmatrix_x4(a, K + (16 * warp + lrow) * kPitch + kap * 16 + lcol8);
#pragma unroll
            for (int j8 = 0; j8 < 8; ++j8) {
                uint32_t bb[4];
                ldmatrix_x4(bb, K + (j8 * 16 + lrow) * kPitch + kap * 16 + lcol8);
                mma_16816(acc[2 * j8], a, bb[0], bb[2]);
                mma_16816(acc[2 * j8 + 1], a, bb[1], bb[3]);
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c0 = 8 * i + t2, c1 = c0 + 1;
            const float kc0 = sk[c0], kc1 = sk[c1], cc0 = cum[c0], cc1 = cum[c1];
            const float bt0 = bet[c0], bt1 = bet[c1];
            const float p00 = (c0 < r0) ? __expf(cr0 - cc0) : 0.f;
            const float p01 = (c1 < r0) ? __expf(cr0 - cc1) : 0.f;
            const float p10 = (c0 < r1) ? __expf(cr1 - cc0) : 0.f;
            const float p11 = (c1 < r1) ? __expf(cr1 - cc1) : 0.f;
            store_hilo(Lh + r0 * kPitch + c0, Ll + r0 * kPitch + c0, acc[i][0] * (kr0 * kc0 * bt0) * p00,
                       acc[i][1] * (kr0 * kc1 * bt1) * p01);
            store_hilo(Lh + r1 * kPitch + c0, Ll + r1 * kPitch + c0, acc[i][2] * (kr1 * kc0 * bt0) * p10,
                       acc[i][3] * (kr1 * kc1 * bt1) * p11);
        }
        // k_dec[r][:] = sk_r exp(cum_last - cum_r) k_r
        for (int i = lane; i < 16 * 16; i += 32) {
            const int r = 16 * warp + (i >> 4), c8 = (i & 15) << 3;
            const float s = sk[r] * expf(cum_last - cum[r]);
            const uint4 kk = *reinterpret_cast<const uint4*>(K + r * kPitch + c8);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&kk);
            float4 o[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 f0 = __bfloat1622float2(p[2 * e]);
                const float2 f1 = __bfloat1622float2(p[2 * e + 1]);
                o[e] = make_float4(f0.x * s, f0.y * s, f1.x * s, f1.y * s);
            }
            float* dst = kdb + r * kD + c8;
            reinterpret_cast<float4*>(dst)[0] = o[0];
            reinterpret_cast<float4*>(dst)[1] = o[1];
        }
        if (tid == 0) *cdb = expf(cum_last);
    }
    __syncthreads();

    // T_m = (I - D_m)^{-1}：warp m 的 16 个 lane 各算一列（fp32 前代），D 取 hi+lo。
    {
        const int m = warp, c = lane;
        const __nv_bfloat16* dh = Lh + (16 * m) * kPitch + 16 * m;
        const __nv_bfloat16* dl = Ll + (16 * m) * kPitch + 16 * m;
        if (lane < 16) {
            float tj[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) tj[j] = 0.f;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float val = (r == c) ? 1.f : 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j < r) {
                        const float d = __bfloat162float(dh[r * kPitch + j]) +
                                        __bfloat162float(dl[r * kPitch + j]);
                        val = fmaf(d, tj[j], val);
                    }
                }
                tj[r] = val;
                Tm[(m * 16 + r) * kTPitch + c] = val;
            }
        }
    }
    __syncwarp();
    // L'[m][j] = T_m · L[m][j]（原地写回，只动本 warp 的行块）
    if (warp > 0) {
        const int m = warp;
        const FragA ta = frag_a_from_rows(Tm + (m * 16 + g) * kTPitch, Tm + (m * 16 + g + 8) * kTPitch, t2,
                                          nullptr);
        for (int j = 0; j < m; ++j) {
            uint32_t bh[4], bl[4];
            ldmatrix_x4_trans(bh, Lh + (16 * m + lrow) * kPitch + 16 * j + lcol8);
            ldmatrix_x4_trans(bl, Ll + (16 * m + lrow) * kPitch + 16 * j + lcol8);
            float acc[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) mma_hilo(acc[i], ta, bh[2 * i], bh[2 * i + 1], bl[2 * i], bl[2 * i + 1]);
            const int c0 = 16 * j + t2;
            store_hilo(Lh + (16 * m + g) * kPitch + c0, Ll + (16 * m + g) * kPitch + c0, acc[0][0], acc[0][1]);
            store_hilo(Lh + (16 * m + g + 8) * kPitch + c0, Ll + (16 * m + g + 8) * kPitch + c0, acc[0][2],
                       acc[0][3]);
            store_hilo(Lh + (16 * m + g) * kPitch + c0 + 8, Ll + (16 * m + g) * kPitch + c0 + 8, acc[1][0],
                       acc[1][1]);
            store_hilo(Lh + (16 * m + g + 8) * kPitch + c0 + 8, Ll + (16 * m + g + 8) * kPitch + c0 + 8,
                       acc[1][2], acc[1][3]);
        }
    }
    __syncthreads();

    const int col0 = 32 * warp;
    // 两遍（u、k_cum）用显式实参的 lambda 调用，避免 nvcc 13.0 对「三元选择指针 + 循环」
    // 生成错误地址（SASS 偏 -s1+128，源码与 PTX 均正确）。
    auto run_pass = [&](const float* scale, const __nv_bfloat16* src, int64_t src_s1,
                    float* dst) {
        for (int m = 0; m < 8; ++m) {
            // 初值 B_m（本 warp 的 32 列）以 bf16 写入 X 的 hi，lo 置零；行尺度并入下面的 T_m。
            for (int it = 0; it < 2; ++it) {
                const int r = 16 * m + (lane >> 2) + 8 * it;
                const int c8 = col0 + ((lane & 3) << 3);
                uint4 z = zero4;
                if (t0 + r < T) z = *reinterpret_cast<const uint4*>(src + static_cast<int64_t>(r) * src_s1 + c8);
                *reinterpret_cast<uint4*>(Xh + r * kPitch + c8) = z;
                *reinterpret_cast<uint4*>(Xl + r * kPitch + c8) = zero4;
            }
            __syncwarp();
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
            {
                FragA ta = frag_a_from_rows(Tm + (m * 16 + g) * kTPitch, Tm + (m * 16 + g + 8) * kTPitch,
                                            t2, scale + 16 * m);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t ib4[4];
                    ldmatrix_x4_trans(ib4, Xh + (16 * m + lrow) * kPitch + col0 + 16 * i + lcol8);
                    mma_16816(acc[2 * i], ta.hi, ib4[0], ib4[1]);  // 初值 lo = 0，只需 hi×hi
                    mma_16816(acc[2 * i + 1], ta.hi, ib4[2], ib4[3]);
                }
            }
            for (int j = 0; j < m; ++j) {
                FragA a;
                ldmatrix_x4(a.hi, Lh + (16 * m + lrow) * kPitch + 16 * j + lcol8);
                ldmatrix_x4(a.lo, Ll + (16 * m + lrow) * kPitch + 16 * j + lcol8);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t xh[4], xl[4];
                    ldmatrix_x4_trans(xh, Xh + (16 * j + lrow) * kPitch + col0 + 16 * i + lcol8);
                    ldmatrix_x4_trans(xl, Xl + (16 * j + lrow) * kPitch + col0 + 16 * i + lcol8);
                    mma_hilo(acc[2 * i], a, xh[0], xh[1], xl[0], xl[1]);
                    mma_hilo(acc[2 * i + 1], a, xh[2], xh[3], xl[2], xl[3]);
                }
            }
            // X_m 写回 hi/lo（供后续行块用）并输出 u / k_cum。
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = col0 + 8 * i + t2;
                store_hilo(Xh + (16 * m + g) * kPitch + c, Xl + (16 * m + g) * kPitch + c, acc[i][0],
                           acc[i][1]);
                store_hilo(Xh + (16 * m + g + 8) * kPitch + c, Xl + (16 * m + g + 8) * kPitch + c, acc[i][2],
                           acc[i][3]);
                *reinterpret_cast<float2*>(dst + (16 * m + g) * kD + c) = make_float2(acc[i][0], acc[i][1]);
                *reinterpret_cast<float2*>(dst + (16 * m + g + 8) * kD + c) = make_float2(acc[i][2], acc[i][3]);
            }
            __syncthreads();
        }
    };
    run_pass(bet, vb, v_s1, ub);
    run_pass(cs, kb, k_s1, kcb);
}

bool preloop_reject(const char* why) {
    const char* dbg = std::getenv("QWEN4_GDN_KERNEL_DEBUG");
    if (dbg && dbg[0] == '1') std::fprintf(stderr, "[gdn_preloop] fallback: %s\n", why);
    return false;
}

// q/k/v：head 维连续、T 维跨距 16 B 对齐（qkv.narrow 视图满足）。
bool strided_4d_ok(const torch::Tensor& t, int64_t D) {
    return t.stride(3) == 1 && t.stride(2) == D && t.stride(1) % 8 == 0 && t.stride(0) % 8 == 0 &&
           (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0;
}

}  // namespace

bool gdn_preloop_cuda_available() {
    // 默认关闭：阶段 3 的 warp/列映射与 kD=128 不一致（8 warp × 32 列 = 256 列，X 缓冲只有
    // 128 列），C=128 下输出越界。修好前需要显式 QWEN4_GDN_PRELOOP=1 才启用。
    const char* en = std::getenv("QWEN4_GDN_PRELOOP");
    if (en == nullptr || en[0] != '1') return false;
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

bool gdn_preloop_run(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& g, const torch::Tensor& beta, double eps,
                     int64_t chunk_size, GdnPreloopOut& out) {
    if (!q.is_cuda() || !k.is_cuda() || !v.is_cuda() || !g.is_cuda() || !beta.is_cuda())
        return preloop_reject("inputs must be CUDA tensors");
    if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || g.dim() != 3 || beta.dim() != 3)
        return preloop_reject("rank mismatch");
    const int64_t B = q.size(0), T = q.size(1), Hq = q.size(2), Dk = q.size(3);
    const int64_t Hv = v.size(2), Dv = v.size(3);
    if (chunk_size != kC || Dk != kD || Dv != kD || Hv % Hq != 0 || T <= 0)
        return preloop_reject("need C=128, Dk=Dv=128, Hv%Hq==0");
    if (q.scalar_type() != torch::kBFloat16 || k.scalar_type() != torch::kBFloat16 ||
        v.scalar_type() != torch::kBFloat16 || g.scalar_type() != torch::kFloat32)
        return preloop_reject("need bf16 q/k/v and fp32 g");
    if (beta.scalar_type() != torch::kFloat32 && beta.scalar_type() != torch::kBFloat16)
        return preloop_reject("beta must be fp32 or bf16");
    if (k.size(0) != B || k.size(1) != T || k.size(2) != Hq || k.size(3) != Dk ||
        v.size(0) != B || v.size(1) != T || g.size(0) != B || g.size(1) != T || g.size(2) != Hv ||
        beta.size(0) != B || beta.size(1) != T || beta.size(2) != Hv)
        return preloop_reject("shape mismatch");
    if (!strided_4d_ok(q, Dk) || !strided_4d_ok(k, Dk) || !strided_4d_ok(v, Dv))
        return preloop_reject("q/k/v layout not supported");
    if (q.get_device() != k.get_device() || q.get_device() != v.get_device() ||
        q.get_device() != g.get_device() || q.get_device() != beta.get_device())
        return preloop_reject("tensors on different devices");

    torch::Tensor beta_f = beta.scalar_type() == torch::kFloat32 ? beta : beta.to(torch::kFloat32);
    const int64_t NC = (T + kC - 1) / kC;
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    out.u = torch::empty({B, Hv, NC, kC, kD}, opts);
    out.k_cum = torch::empty({B, Hv, NC, kC, kD}, opts);
    out.q_dec = torch::empty({B, Hv, NC, kC, kD}, opts);
    out.k_dec = torch::empty({B, Hv, NC, kC, kD}, opts);
    out.intra = torch::empty({B, Hv, NC, kC, kC}, opts);
    out.chunk_decay = torch::empty({B, Hv, NC}, opts);

    const c10::cuda::OptionalCUDAGuard guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    // 动态 smem 超过 48 KB，每个 kernel 实例只需放开一次上限（主机侧调用，不进 graph）。
    static bool attr_set = false;
    if (!attr_set) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(gdn_preloop_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kSmemBytes)));
        attr_set = true;
    }
    const int blocks = static_cast<int>(B * Hv * NC);
    gdn_preloop_kernel<<<blocks, kThreads, kSmemBytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), g.data_ptr<float>(),
        beta_f.data_ptr<float>(), out.u.data_ptr<float>(), out.k_cum.data_ptr<float>(),
        out.q_dec.data_ptr<float>(), out.k_dec.data_ptr<float>(), out.intra.data_ptr<float>(),
        out.chunk_decay.data_ptr<float>(), static_cast<int>(T), static_cast<int>(NC),
        static_cast<int>(Hv), static_cast<int>(Hv / Hq), static_cast<float>(eps), q.stride(0),
        q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), g.stride(0), g.stride(1),
        g.stride(2), beta_f.stride(0), beta_f.stride(1), beta_f.stride(2),
        std::atoi(std::getenv("QWEN4_GDN_PRELOOP_DEBUG") ? std::getenv("QWEN4_GDN_PRELOOP_DEBUG") : "0"));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

}  // namespace qwen4::kernels
