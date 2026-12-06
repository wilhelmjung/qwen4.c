// Qwen4 QSA 块稀疏 prefill 注意力 kernel（sm80）。接口声明见 qsa_sparse.cuh。
//
// 问题：q [Hq,T,256]、K/V cache [Hk,cap,256]（bf16），每个 query 只看 indexer 选中的 ≤512 个
// 压缩块（每块 4 个连续 token）+ 尾部不满一块的 token。块选择 idx [T,K]（token 级，-1 无效）对
// 所有 q 头相同（indexer 按 token 打分，GQA 下 Hq/Hk 个 q 头共享一个 kv 头）。
//
// 两个 kernel：
//   prep（每个 tile 一个 block）：tile 内 QPT 个 query 的块取并集 → 升序表 ulist[tile][.]、每个
//     query 在并集上的位图 qbits[tile][QPT][.]（按并集排名）、尾部块的排名与可见 token 数。
//   attn（每个 (tile, kv 头) 一个 block）：M = QPT×HPT 行（HPT 个 q 头 × QPT 个 query）。沿并集
//     每次取 16 个 key（4 块）做 online-softmax：S = Q·K^T（bf16 mma.m16n8k16，fp32 累加）→
//     位图掩码 → 懒惰 rescale 的 softmax → O += P·V。K/V 用 cp.async 多缓冲预取，Q 片段常驻寄存器。
//
// 并集大小是核心取舍：每 query 的计算量正比于所在 tile 的并集。实测真实文本 32K 下 64-query tile
// 的并集 ≈ 3.6× 单 query 预算，16-query ≈ 2.5×，8-query ≈ 2.0×（相邻 query 的选择只有 ~60% 重合），
// 所以一个 block 的 64 行由「多个 q 头 × 少量 query」组成（QWEN4_QSA_KERNEL_QPT 选 8/16/32），
// 既压低并集膨胀，又让同一份 K/V 被 HPT 个 q 头复用。
//
// 某 tile 的并集超过 kCap 时整层回退到 cuDNN gather 路径（主机同步一次读最大并集）。
#include "kernels/qsa_sparse.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace qwen4::kernels {
namespace {

constexpr int kD = 256;
constexpr int kQStride = kD + 8;  // shared 行跨距（bf16）：528 B，8 行 ldmatrix 恰好铺满 32 个 bank
constexpr int kChunk = 16;        // 每次 online-softmax 的 key 数 = 4 个块
constexpr int kG = 4;             // 每块 token 数
constexpr int kCap = 4096;        // 每 tile 块并集上限（8× 单 query 预算）
constexpr int kCapWords = kCap / 32;
constexpr int kPrepThreads = 256;
constexpr float kThr = 8.f;       // 懒惰 rescale：行分数超过参考最大值 2^8 才重标定 O
constexpr float kNegInf = -1e30f;
constexpr unsigned kFull = 0xffffffffu;

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 B 全局 → shared 异步拷贝；pred=false 时不拷贝（该槽保持旧数据，由掩码屏蔽）。
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
    const uint32_t d = smem_addr(dst);
    const int p = pred ? 1 : 0;
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n"
                 "\t@p cp.async.cg.shared.global [%0], [%1], 16;\n}\n" ::"r"(d),
                 "l"(src), "r"(p));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {  // 等到未完成的 group 不多于 N 个
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 4 个 8x8 矩阵的行地址依次由 lane 0-7 / 8-15 / 16-23 / 24-31 给出。
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const __nv_bfloat16* p) {
    const uint32_t a = smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const __nv_bfloat16* p) {
    const uint32_t a = smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// 不加 volatile：输入/输出约束已完整表达依赖，允许编译器把不同累加器的 mma 交错调度。
__device__ __forceinline__ void mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(lo, hi));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 4 个位 → 每 4 位一个（b_i → bit 4i）。
__device__ __forceinline__ uint32_t spread4(uint32_t x) {
    const uint32_t t = (x | (x << 6)) & 0x0303u;
    return ((t | (t << 3)) & 0x1111u) * 0xFu;
}

// 块 b 在升序并集里的排名 = 前面各 word 的置位数 + 本 word 中低于 b 的置位数。
__device__ __forceinline__ int rank_of(const uint32_t* bits, const int32_t* base, int b) {
    const int w = b >> 5;
    return base[w] + __popc(bits[w] & ((1u << (b & 31)) - 1u));
}

// 每个 tile 的并集表 / 位图 / 尾部信息。tail_out[t] = 并集排名 | (可见 token 数 << 16)，0 = 无尾部。
template <int QPT>
__global__ void __launch_bounds__(kPrepThreads) qsa_prep_kernel(
    const int64_t* __restrict__ idx, int64_t T, int64_t K, int64_t tail_w, int NW,
    int32_t* __restrict__ ulist, int32_t* __restrict__ cnt_out, uint32_t* __restrict__ qbits,
    int32_t* __restrict__ tail_out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint32_t* bits = reinterpret_cast<uint32_t*>(smem_raw);            // [NW] 并集位图
    int32_t* base = reinterpret_cast<int32_t*>(bits + NW);             // [NW] 每 word 的并集起点
    uint32_t* qb = reinterpret_cast<uint32_t*>(base + NW);             // [QPT][kCapWords]
    int32_t* tail = reinterpret_cast<int32_t*>(qb + QPT * kCapWords);  // [QPT]
    __shared__ int32_t wsum[kPrepThreads / 32];
    __shared__ int s_total;

    const int tile = blockIdx.x, tid = threadIdx.x;
    const int64_t t0 = static_cast<int64_t>(tile) * QPT;
    const int64_t nq = std::min<int64_t>(QPT, T - t0);

    for (int i = tid; i < NW; i += kPrepThreads) bits[i] = 0;
    for (int i = tid; i < QPT * kCapWords; i += kPrepThreads) qb[i] = 0;
    for (int t = tid; t < QPT; t += kPrepThreads) tail[t] = 0;
    __syncthreads();

    // 第一遍（含尾部项）：并集位图。同一 tile 的 query 行在 idx 里连续，读取合并。
    for (int64_t i = tid; i < nq * K; i += kPrepThreads) {
        const int64_t v = idx[t0 * K + i];
        if (v >= 0) {
            const int b = static_cast<int>(v >> 2);
            if (b < NW * 32) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    // 块内扫描：base[w] = 块号 < 32w 的并集块数（每个线程负责 word tid, tid+256, ...）。
    int local = 0;
    for (int w = tid; w < NW; w += kPrepThreads) local += __popc(bits[w]);
    int incl = local;
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(kFull, incl, off);
        if (lane >= off) incl += n;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < kPrepThreads / 32; ++w) {
            const int x = wsum[w];
            wsum[w] = acc;
            acc += x;
        }
        s_total = acc;
    }
    __syncthreads();
    int run = incl - local + wsum[warp];
    for (int w = tid; w < NW; w += kPrepThreads) {
        base[w] = run;
        run += __popc(bits[w]);
    }
    if (tid == 0) cnt_out[tile] = s_total;
    __syncthreads();  // base[] 由各线程分写，下面的 rank_of 要读任意 word
    if (s_total > kCap) return;  // 超限：主机读到 cnt 后让整层回退

    // 升序并集表。
    for (int w = tid; w < NW; w += kPrepThreads) {
        uint32_t x = bits[w];
        int r = base[w];
        while (x) {
            const int b = __ffs(x) - 1;
            x &= x - 1;
            ulist[static_cast<int64_t>(tile) * kCap + r] = w * 32 + b;
            ++r;
        }
    }
    // 第二遍（不含尾部项）：每个 query 在并集上的位图。尾部项只可见部分 token，单独记录。
    const int64_t nk = K - tail_w;
    for (int64_t i = tid; i < nq * nk; i += kPrepThreads) {
        const int64_t v = idx[(t0 + i / nk) * K + (i % nk)];
        if (v >= 0) {
            const int b = static_cast<int>(v >> 2);
            const int r = rank_of(bits, base, b);
            atomicOr(&qb[(i / nk) * kCapWords + (r >> 5)], 1u << (r & 31));
        }
    }
    for (int t = tid; t < nq; t += kPrepThreads) {
        const int64_t row = (t0 + t) * K + nk;
        int len = 0;
        for (int j = 0; j < tail_w; ++j) len += idx[row + j] >= 0 ? 1 : 0;
        const int64_t v = idx[row];
        if (v >= 0) tail[t] = rank_of(bits, base, static_cast<int>(v >> 2)) | (len << 16);
    }
    __syncthreads();
    for (int i = tid; i < QPT * kCapWords; i += kPrepThreads) {
        qbits[static_cast<int64_t>(tile) * QPT * kCapWords + i] = qb[i];
    }
    for (int t = tid; t < QPT; t += kPrepThreads) {
        tail_out[static_cast<int64_t>(tile) * QPT + t] = tail[t];
    }
}

// 每个 block：(tile, kv 头)。行 r = warp*16 + g（及 g+8）→ q 头 kh*HPT + r/QPT，query t0 + r%QPT。
// 每行 16 个 S 值：s[j][0/1] = 行 g 的 key 8j+2t, 8j+2t+1；s[j][2/3] = 行 g+8。
template <int QPT, int HPT, int NBUF>
__global__ void __launch_bounds__(QPT * HPT / 16 * 32,
                                  QPT * HPT == 32 ? 4 : QPT * HPT == 64 ? 2 : 1) qsa_attn_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
    const __nv_bfloat16* __restrict__ vc, const int32_t* __restrict__ ulist,
    const int32_t* __restrict__ cnt, const uint32_t* __restrict__ qbits,
    const int32_t* __restrict__ tail, __nv_bfloat16* __restrict__ out, int64_t T, int64_t cap,
    float smul) {
    constexpr int M = QPT * HPT;
    constexpr int Warps = M / 16;
    constexpr int Threads = Warps * 32;
    constexpr int kUnits = kChunk * 32 / Threads;  // 每线程每次预取的 16 B 单元数（K、V 各一份）
    static_assert(M % 16 == 0 && kUnits >= 1, "bad tile");

    extern __shared__ __align__(16) __nv_bfloat16 smem[];  // [kSmemRows][kQStride]，Q 暂存与 K/V 缓冲重叠
    __shared__ uint32_t qb[QPT][kCapWords];
    __shared__ int32_t stail[QPT];
    __shared__ int s_cnt;

    const int tile = blockIdx.x, kh = blockIdx.y;
    const int64_t t0 = static_cast<int64_t>(tile) * QPT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t2 = 2 * (lane & 3);
    const int r0 = warp * 16 + g, r1 = r0 + 8;
    const int q0 = r0 % QPT, q1 = r1 % QPT;
    const int h0 = kh * HPT + r0 / QPT, h1 = kh * HPT + r1 / QPT;
    const int64_t tok0 = t0 + q0, tok1 = t0 + q1;
    const bool v0 = tok0 < T, v1 = tok1 < T;

    if (tid == 0) s_cnt = cnt[tile];
    for (int i = tid; i < QPT * kCapWords; i += Threads) {
        qb[0][i] = qbits[static_cast<int64_t>(tile) * QPT * kCapWords + i];
    }
    for (int t = tid; t < QPT; t += Threads) stail[t] = tail[static_cast<int64_t>(tile) * QPT + t];

    // Q → shared 暂存 → ldmatrix 进寄存器（之后不再读 Q）。
    for (int u = tid; u < M * 32; u += Threads) {
        const int r = u >> 5, c16 = u & 31;
        const int64_t tok = t0 + r % QPT;
        const int64_t h = static_cast<int64_t>(kh) * HPT + r / QPT;
        cp_async16(&smem[r * kQStride + c16 * 8],
                   q + (h * T + (tok < T ? tok : 0)) * kD + c16 * 8, tok < T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();  // 也让 s_cnt 对所有线程可见

    uint32_t qr[16][4];  // A 片段 [16 行 × 16 维] × 16 个 k-step
    {
        const int mr = lane >> 3, lr = lane & 7;
        const __nv_bfloat16* p = &smem[(warp * 16 + (mr & 1) * 8 + lr) * kQStride + (mr >> 1) * 8];
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) ldmatrix_x4(qr[kk], p + kk * 16);
    }
    __syncthreads();  // 暂存区即将被 K/V 覆盖

    const int n = s_cnt;
    const int nchunks = (n + kChunk / kG - 1) / (kChunk / kG);
    const int32_t* ul = ulist + static_cast<int64_t>(tile) * kCap;
    const int64_t hbase = static_cast<int64_t>(kh) * cap;

    // 预取第 c 块（16 key = 4 个块，块号取并集表 4c..4c+3）；越界的块不拷贝，由掩码屏蔽。
    auto prefetch = [&](int c) {
        if (c < nchunks) {
            __nv_bfloat16* dstk = smem + (c % NBUF) * kChunk * kQStride;
#pragma unroll
            for (int i = 0; i < kUnits; ++i) {
                const int u = tid + i * Threads;
                const int key = u >> 5, c16 = u & 31;
                const int seg = key >> 2;
                const bool v = c * (kChunk / kG) + seg < n;
                const int64_t b = v ? __ldg(ul + c * (kChunk / kG) + seg) : 0;
                const int64_t src = (hbase + b * kG + (key & 3)) * kD + c16 * 8;
                cp_async16(dstk + key * kQStride + c16 * 8, kc + src, v);
                cp_async16(dstk + key * kQStride + c16 * 8 + NBUF * kChunk * kQStride, vc + src, v);
            }
        }
        cp_async_commit();
    };

    float o[32][4];
    float m0 = kNegInf, m1 = kNegInf, l0 = 0.f, l1 = 0.f;  // m 以 log2 单位
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

#pragma unroll
    for (int c = 0; c < NBUF; ++c) prefetch(c);
    for (int c = 0; c < nchunks; ++c) {
        cp_async_wait<NBUF - 1>();  // 块 c 的 group 已完成（c+1.. 仍在飞）
        __syncthreads();
        const __nv_bfloat16* Kb = smem + (c % NBUF) * kChunk * kQStride;
        const __nv_bfloat16* Vb = Kb + NBUF * kChunk * kQStride;

        // 本 lane 两行的 16 位 key 掩码：并集位图的半字节（4 块 = 4 bit）展开，尾部块只露出前 len
        // 个 token。
        uint32_t mk0 = 0, mk1 = 0;
        if (v0) {
            mk0 = spread4((qb[q0][c >> 3] >> (4 * (c & 7))) & 0xFu);
            const int tl = stail[q0];
            if ((tl >> 16) != 0 && ((tl & 0xFFFF) >> 2) == c) {
                mk0 |= ((1u << (tl >> 16)) - 1u) << (4 * (tl & 3));
            }
        }
        if (v1) {
            mk1 = spread4((qb[q1][c >> 3] >> (4 * (c & 7))) & 0xFu);
            const int tl = stail[q1];
            if ((tl >> 16) != 0 && ((tl & 0xFFFF) >> 2) == c) {
                mk1 |= ((1u << (tl >> 16)) - 1u) << (4 * (tl & 3));
            }
        }

        // S = Q·K^T：B 片段 = K[16 key][16 维]，x4 一次取 2 个 n-tile。
        float s[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
        {
            const int key = (lane >> 4) * 8 + (lane & 7), col = ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                uint32_t kb[4];
                ldmatrix_x4(kb, &Kb[key * kQStride + kk * 16 + col]);
                mma_16816(s[0], qr[kk], kb);
                mma_16816(s[1], qr[kk], kb + 2);
            }
        }

        // 掩码 + × scale·log2(e)。pair 的 bit0/bit1 = key 8j+2t / 8j+2t+1。
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t p0 = (mk0 >> (8 * j + t2)) & 3u, p1 = (mk1 >> (8 * j + t2)) & 3u;
            s[j][0] = (p0 & 1u) ? s[j][0] * smul : kNegInf;
            s[j][1] = (p0 & 2u) ? s[j][1] * smul : kNegInf;
            s[j][2] = (p1 & 1u) ? s[j][2] * smul : kNegInf;
            s[j][3] = (p1 & 2u) ? s[j][3] * smul : kNegInf;
        }
        // 行最大值：同一行的 4 个 lane（t = 0..3）各持 4 个 key。
        float c0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float c1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        c0 = fmaxf(c0, __shfl_xor_sync(kFull, c0, 1));
        c0 = fmaxf(c0, __shfl_xor_sync(kFull, c0, 2));
        c1 = fmaxf(c1, __shfl_xor_sync(kFull, c1, 1));
        c1 = fmaxf(c1, __shfl_xor_sync(kFull, c1, 2));
        // 懒惰 rescale：只有分数比参考最大值高 2^kThr 以上才重标定（首块之外很少发生）。
        const bool need0 = c0 > m0 + kThr, need1 = c1 > m1 + kThr;
        if (__any_sync(kFull, need0 || need1)) {
            if (need0) {
                const float a = exp2f(m0 - c0);
                l0 *= a;
                m0 = c0;
#pragma unroll
                for (int j = 0; j < 32; ++j) o[j][0] *= a;
#pragma unroll
                for (int j = 0; j < 32; ++j) o[j][1] *= a;
            }
            if (need1) {
                const float a = exp2f(m1 - c1);
                l1 *= a;
                m1 = c1;
#pragma unroll
                for (int j = 0; j < 32; ++j) o[j][2] *= a;
#pragma unroll
                for (int j = 0; j < 32; ++j) o[j][3] *= a;
            }
        }
        float p[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            p[j][0] = exp2f(s[j][0] - m0);
            p[j][1] = exp2f(s[j][1] - m0);
            p[j][2] = exp2f(s[j][2] - m1);
            p[j][3] = exp2f(s[j][3] - m1);
        }
        l0 += (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
        l1 += (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
        // A 片段 [16 行 × 16 key]：(行 g|g+8) × (key 2t, 2t+1 | 2t+8, 2t+9)。
        const uint32_t pa[4] = {pack_bf16(p[0][0], p[0][1]), pack_bf16(p[0][2], p[0][3]),
                                pack_bf16(p[1][0], p[1][1]), pack_bf16(p[1][2], p[1][3])};
        // O += P·V：B 片段 = V[16 key][16 维] 转置，x4 一次取 2 个 n-tile。
        {
            const int key = ((lane >> 3) & 1) * 8 + (lane & 7), col = (lane >> 4) * 8;
#pragma unroll
            for (int jj = 0; jj < 16; ++jj) {
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &Vb[key * kQStride + jj * 16 + col]);
                mma_16816(o[2 * jj], pa, vb);
                mma_16816(o[2 * jj + 1], pa, vb + 2);
            }
        }
        __syncthreads();  // 所有 warp 读完块 c 的缓冲，才能预取块 c+NBUF
        prefetch(c + NBUF);
    }

    l0 += __shfl_xor_sync(kFull, l0, 1);
    l0 += __shfl_xor_sync(kFull, l0, 2);
    l1 += __shfl_xor_sync(kFull, l1, 1);
    l1 += __shfl_xor_sync(kFull, l1, 2);
    const float inv0 = (v0 && l0 > 0.f) ? 1.f / l0 : 0.f;
    const float inv1 = (v1 && l1 > 0.f) ? 1.f / l1 : 0.f;
    if (v0) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(h0) * T + tok0) * kD + t2;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            *reinterpret_cast<uint32_t*>(dst + 8 * j) = pack_bf16(o[j][0] * inv0, o[j][1] * inv0);
        }
    }
    if (v1) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(h1) * T + tok1) * kD + t2;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            *reinterpret_cast<uint32_t*>(dst + 8 * j) = pack_bf16(o[j][2] * inv1, o[j][3] * inv1);
        }
    }
}

constexpr size_t prep_smem_bytes(int NW, int qpt) {
    return (2 * static_cast<size_t>(NW) + static_cast<size_t>(qpt) * kCapWords) * sizeof(uint32_t) +
           static_cast<size_t>(qpt) * sizeof(int32_t);
}

template <int QPT, int HPT, int NBUF>
constexpr size_t attn_smem_bytes() {
    constexpr int kSmemRows = (QPT * HPT > NBUF * 2 * kChunk) ? QPT * HPT : NBUF * 2 * kChunk;
    return static_cast<size_t>(kSmemRows) * kQStride * sizeof(__nv_bfloat16);
}

// 动态 smem 超过 48 KB，每个 kernel 实例只需放开一次上限。
template <int QPT, int HPT, int NBUF>
void launch_attn(const __nv_bfloat16* qp, const __nv_bfloat16* kp, const __nv_bfloat16* vp,
                 const int32_t* ulist, const int32_t* cnt, const uint32_t* qbits,
                 const int32_t* tail, __nv_bfloat16* op, int64_t T, int64_t cap, int64_t ntiles,
                 int Hk, float smul, cudaStream_t stream) {
    auto kern = qsa_attn_kernel<QPT, HPT, NBUF>;
    static bool attr_set = false;
    const size_t smem = attn_smem_bytes<QPT, HPT, NBUF>();
    if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
        attr_set = true;
    }
    kern<<<dim3(static_cast<unsigned>(ntiles), static_cast<unsigned>(Hk)),
           QPT * HPT / 16 * 32, smem, stream>>>(qp, kp, vp, ulist, cnt, qbits, tail, op, T, cap,
                                                smul);
}

template <int QPT>
void launch_prep(const int64_t* idxp, int64_t T, int64_t K, int64_t tail_w, int NW, int32_t* ulist,
                 int32_t* cnt, uint32_t* qbits, int32_t* tail, int64_t ntiles,
                 cudaStream_t stream) {
    qsa_prep_kernel<QPT><<<static_cast<unsigned>(ntiles), kPrepThreads, prep_smem_bytes(NW, QPT),
                           stream>>>(idxp, T, K, tail_w, NW, ulist, cnt, qbits, tail);
}

int64_t env_int(const char* name, int64_t def) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return def;
    const long long v = std::atoll(s);
    return v > 0 ? static_cast<int64_t>(v) : def;
}

}  // namespace

bool qsa_sparse_cuda_available() {
    const char* dis = std::getenv("QWEN4_QSA_KERNEL");
    if (dis && dis[0] == '0') return false;
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

bool qsa_sparse_prefill_run(const torch::Tensor& q, const torch::Tensor& kc,
                            const torch::Tensor& vc, const torch::Tensor& idx, double scale,
                            int64_t compress, int64_t n_blocks, torch::Tensor& out) {
    if (q.dim() != 4 || q.size(0) != 1 || q.size(3) != kD || kc.dim() != 4 ||
        vc.sizes() != kc.sizes() || kc.size(0) != 1 || kc.size(3) != kD) {
        return false;
    }
    if (q.scalar_type() != torch::kBFloat16 || kc.scalar_type() != torch::kBFloat16 ||
        vc.scalar_type() != torch::kBFloat16 || !q.is_cuda() || !kc.is_cuda() ||
        !q.is_contiguous() || !kc.is_contiguous() || !vc.is_contiguous()) {
        return false;
    }
    const int64_t T = q.size(2), Hq = q.size(1), Hk = kc.size(1), cap = kc.size(2);
    if (idx.dim() != 3 || idx.size(0) != 1 || idx.size(1) != T || idx.scalar_type() != torch::kLong ||
        !idx.is_contiguous() || !idx.is_cuda() || idx.get_device() != q.get_device()) {
        return false;
    }
    if (compress != kG || Hk <= 0 || Hq % Hk != 0 || T <= 0 || n_blocks <= 0 ||
        n_blocks * kG > cap) {
        return false;
    }
    TORCH_CHECK(out.sizes() == q.sizes() && out.is_contiguous() &&
                    out.scalar_type() == torch::kBFloat16 && out.get_device() == q.get_device(),
                "qsa_sparse_prefill_run: out 应为与 q 同形状的连续 bf16 张量");
    const int64_t K = idx.size(2), tail_w = compress - 1;
    if (K <= tail_w) return false;

    const int qpt = static_cast<int>(env_int("QWEN4_QSA_KERNEL_QPT", 16));
    // 每个 kv 头共享的 q 头数 gqa = Hq/Hk 限制了 HPT；块内行数 M = QPT×HPT 取 64（4 warp）或 128（8 warp）。
    const int64_t gqa = Hq / Hk;
    int hpt = 0;
    if (qpt == 8) hpt = (gqa % 8 == 0) ? 8 : 4;       // M = 64 或 32
    else if (qpt == 16) hpt = (gqa % 8 == 0) ? 8 : 4;  // M = 128 或 64
    else if (qpt == 32) hpt = 4;                       // M = 128
    else return false;
    if (gqa % hpt != 0 || Hq % hpt != 0) return false;

    const c10::cuda::OptionalCUDAGuard guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
    static const bool prof = std::getenv("QWEN4_QSA_PROFILE") != nullptr;
    auto tick = [&]() {
        if (prof) c10::cuda::device_synchronize();
        return std::chrono::steady_clock::now();
    };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    const int64_t ntiles = (T + qpt - 1) / qpt;
    const int NW = static_cast<int>((n_blocks + 31) / 32);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(q.device());
    auto ulist = torch::empty({ntiles, kCap}, i32);
    auto cnt = torch::empty({ntiles}, i32);
    auto qbits = torch::empty({ntiles, qpt, kCapWords}, i32);
    auto tail = torch::empty({ntiles, qpt}, i32);
    auto* ulistp = ulist.data_ptr<int32_t>();
    auto* cntp = cnt.data_ptr<int32_t>();
    auto* qbitsp = reinterpret_cast<uint32_t*>(qbits.data_ptr<int32_t>());
    auto* tailp = tail.data_ptr<int32_t>();

    const auto t0 = tick();
    switch (qpt) {
        case 8:
            launch_prep<8>(idx.data_ptr<int64_t>(), T, K, tail_w, NW, ulistp, cntp, qbitsp, tailp,
                           ntiles, stream);
            break;
        case 16:
            launch_prep<16>(idx.data_ptr<int64_t>(), T, K, tail_w, NW, ulistp, cntp, qbitsp, tailp,
                            ntiles, stream);
            break;
        default:
            launch_prep<32>(idx.data_ptr<int64_t>(), T, K, tail_w, NW, ulistp, cntp, qbitsp, tailp,
                            ntiles, stream);
            break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t maxcnt = cnt.max().item<int64_t>();  // 本函数唯一的主机同步
    const auto t1 = tick();
    if (maxcnt > kCap) return false;

    const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* kp = reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr());
    const auto* vp = reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const float smul = static_cast<float>(scale * 1.4426950408889634);
    switch (qpt) {
        case 8:
            if (hpt == 8) launch_attn<8, 8, 3>(qp, kp, vp, ulistp, cntp, qbitsp, tailp, op, T, cap, ntiles, static_cast<int>(Hk), smul, stream);
            else launch_attn<8, 4, 3>(qp, kp, vp, ulistp, cntp, qbitsp, tailp, op, T, cap, ntiles, static_cast<int>(Hk), smul, stream);
            break;
        case 16:
            if (hpt == 8) launch_attn<16, 8, 3>(qp, kp, vp, ulistp, cntp, qbitsp, tailp, op, T, cap, ntiles, static_cast<int>(Hk), smul, stream);
            else launch_attn<16, 4, 3>(qp, kp, vp, ulistp, cntp, qbitsp, tailp, op, T, cap, ntiles, static_cast<int>(Hk), smul, stream);
            break;
        default:
            launch_attn<32, 4, 3>(qp, kp, vp, ulistp, cntp, qbitsp, tailp, op, T, cap, ntiles, static_cast<int>(Hk), smul, stream);
            break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const auto t2 = tick();
    if (prof) {
        std::fprintf(stderr,
                     "[qsa-kernel] T=%lld QPT=%d prep %.2f ms (max union %lld blocks) attn %.2f ms\n",
                     static_cast<long long>(T), qpt, ms(t0, t1), static_cast<long long>(maxcnt),
                     ms(t1, t2));
    }
    return true;
}

}  // namespace qwen4::kernels
