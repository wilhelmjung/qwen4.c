// SM80 decode MoE kernel：对 N×top_k 个 (token, expert) 对直接读专家权重做 bf16 GEMV
// （fp32 累加），替代 gather（index_select 物化 2×8 MB/专家）+ bmm(M=1)。
//
// 两个 kernel，均 graph-safe（固定 shape、无同步、无主机侧分支依赖设备数据）：
//   1. gate_up_silu_kernel：每个 warp 负责一个 (pair, i)，算 gu = W_gu[e]·x[n] 的第 i 行和
//      第 i+inter 行（gate / up），warp 归约后写 act[pair, i] = silu(g) * u（bf16）。
//   2. down_accum_kernel：每个 warp 负责一个 (token, h)，对 token 的 top_k 个专家做
//      act[pair]·W_down[e][h]，按 topv 加权求和后写 out[n, h]（fp32），无原子操作。
// 访存按 16 B（8 个 bf16）向量化，要求 hidden % 8 == 0 且 inter % 8 == 0。
#include "kernels/moe_decode.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace qwen4::kernels {
namespace {

constexpr int kWarpsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;
constexpr int kBf16PerVec = 8;  // 一个 16 B load 的 bf16 个数
constexpr int kMaxTopK = 16;

__device__ __forceinline__ uint4 load16(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ float dot8(const uint4& a, const uint4& b) {
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fa = __bfloat1622float2(pa[j]);
        const float2 fb = __bfloat1622float2(pb[j]);
        s = fmaf(fa.x, fb.x, s);
        s = fmaf(fa.y, fb.y, s);
    }
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// task = pair * inter + i，共 num_pairs * inter 个 warp 任务。
__global__ void __launch_bounds__(kThreadsPerBlock) gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ x,          // [N, hidden]
    const __nv_bfloat16* __restrict__ gate_up_w,  // [E, 2*inter, hidden]
    const int64_t* __restrict__ topi,             // [num_pairs]
    __nv_bfloat16* __restrict__ act,              // [num_pairs, inter]
    int num_pairs, int top_k, int inter, int hidden) {
    const int task = blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5);
    if (task >= num_pairs * inter) return;
    const int pair = task / inter;
    const int i = task - pair * inter;
    const int token = pair / top_k;
    const int64_t e = topi[pair];
    const __nv_bfloat16* xp = x + static_cast<int64_t>(token) * hidden;
    const __nv_bfloat16* gp = gate_up_w + (e * 2 * static_cast<int64_t>(inter) + i) * hidden;
    const __nv_bfloat16* up = gp + static_cast<int64_t>(inter) * hidden;
    const int lane = threadIdx.x & 31;
    float sg = 0.f, su = 0.f;
    for (int c = lane * kBf16PerVec; c < hidden; c += 32 * kBf16PerVec) {
        const uint4 xv = load16(xp + c);
        sg += dot8(load16(gp + c), xv);
        su += dot8(load16(up + c), xv);
    }
    sg = warp_sum(sg);
    su = warp_sum(su);
    if (lane == 0) {
        act[static_cast<int64_t>(pair) * inter + i] = __float2bfloat16(sg / (1.f + __expf(-sg)) * su);
    }
}

// blockIdx.x = token * (hidden / kWarpsPerBlock) + 行块；每个 warp 一行 h。
__global__ void __launch_bounds__(kThreadsPerBlock) down_accum_kernel(
    const __nv_bfloat16* __restrict__ act,      // [num_pairs, inter]
    const __nv_bfloat16* __restrict__ down_w,   // [E, hidden, inter]
    const int64_t* __restrict__ topi,           // [N, top_k]
    const float* __restrict__ topv,             // [N, top_k]
    float* __restrict__ out,                    // [N, hidden]
    int top_k, int inter, int hidden) {
    const int rows_per_token = hidden / kWarpsPerBlock;
    const int token = blockIdx.x / rows_per_token;
    const int h = (blockIdx.x - token * rows_per_token) * kWarpsPerBlock + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t* ti = topi + static_cast<int64_t>(token) * top_k;
    const float* tv = topv + static_cast<int64_t>(token) * top_k;
    float part[kMaxTopK];
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) part[k] = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k >= top_k) break;
        const int64_t pair = static_cast<int64_t>(token) * top_k + k;
        const __nv_bfloat16* a = act + pair * inter;
        const __nv_bfloat16* d = down_w + (ti[k] * hidden + h) * static_cast<int64_t>(inter);
        for (int c = lane * kBf16PerVec; c < inter; c += 32 * kBf16PerVec) {
            part[k] += dot8(load16(a + c), load16(d + c));
        }
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k >= top_k) break;
        acc = fmaf(tv[k], part[k], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) out[static_cast<int64_t>(token) * hidden + h] = acc;
}

}  // namespace

bool moe_decode_available() {
    const char* disable = std::getenv("QWEN4_NO_MOE_DECODE_KERNEL");
    return !(disable && disable[0] == '1');
}

bool moe_decode_supported(const torch::Tensor& x2, const torch::Tensor& gate_up_w,
                          const torch::Tensor& down_w, const torch::Tensor& topi,
                          const torch::Tensor& topv, int64_t top_k, int64_t inter, int64_t hidden) {
    return x2.is_cuda() && x2.scalar_type() == torch::kBFloat16 && x2.is_contiguous() &&
           gate_up_w.scalar_type() == torch::kBFloat16 && gate_up_w.is_contiguous() &&
           down_w.scalar_type() == torch::kBFloat16 && down_w.is_contiguous() &&
           gate_up_w.device() == x2.device() && down_w.device() == x2.device() &&
           topi.is_contiguous() && topi.scalar_type() == torch::kLong && topi.device() == x2.device() &&
           topv.is_contiguous() && topv.scalar_type() == torch::kFloat32 && topv.device() == x2.device() &&
           topi.dim() == 2 && topi.size(0) == x2.size(0) && topi.size(1) == top_k &&
           topv.sizes() == topi.sizes() && top_k > 0 && top_k <= kMaxTopK &&
           hidden % kBf16PerVec == 0 && inter % kBf16PerVec == 0 && hidden % kWarpsPerBlock == 0;
}

torch::Tensor moe_decode_routed(const torch::Tensor& x2, const torch::Tensor& gate_up_w,
                                const torch::Tensor& down_w, const torch::Tensor& topi,
                                const torch::Tensor& topv, int64_t top_k, int64_t inter,
                                int64_t hidden) {
    TORCH_CHECK(x2.is_cuda() && x2.scalar_type() == torch::kBFloat16 && x2.is_contiguous(),
                "moe_decode_routed: x2 须为连续的 CUDA bf16");
    TORCH_CHECK(gate_up_w.is_contiguous() && down_w.is_contiguous() &&
                    gate_up_w.scalar_type() == torch::kBFloat16 &&
                    down_w.scalar_type() == torch::kBFloat16,
                "moe_decode_routed: 专家权重须为连续的 CUDA bf16");
    TORCH_CHECK(topi.is_contiguous() && topi.scalar_type() == torch::kLong, "moe_decode_routed: topi 须为连续 int64");
    TORCH_CHECK(topv.is_contiguous() && topv.scalar_type() == torch::kFloat32, "moe_decode_routed: topv 须为连续 fp32");
    TORCH_CHECK(hidden % kBf16PerVec == 0 && inter % kBf16PerVec == 0 && hidden % kWarpsPerBlock == 0,
                "moe_decode_routed: hidden/inter 须为 8 的倍数");
    TORCH_CHECK(top_k > 0 && top_k <= kMaxTopK, "moe_decode_routed: top_k 须在 [1, ", kMaxTopK, "]");

    const c10::cuda::OptionalCUDAGuard guard(x2.device());
    // ATen 的 CUDAContext.h 依赖 cusparse.h（torch cu13 容器里不在默认 include 路径），
    // 直接用 c10 的 stream 接口。
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x2.get_device()).stream();
    const int N = static_cast<int>(x2.size(0));
    const int pairs = N * static_cast<int>(top_k);
    TORCH_CHECK(topi.size(0) == N && topi.size(1) == top_k && topv.sizes() == topi.sizes(),
                "moe_decode_routed: topi/topv 形状应为 [N, top_k]");

    auto act = torch::empty({pairs, inter}, gate_up_w.options());
    auto out = torch::empty({N, hidden}, topv.options());

    const int64_t tasks = static_cast<int64_t>(pairs) * inter;
    const int blocks1 = static_cast<int>((tasks + kWarpsPerBlock - 1) / kWarpsPerBlock);
    gate_up_silu_kernel<<<blocks1, kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate_up_w.data_ptr()), topi.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(act.data_ptr()), pairs, static_cast<int>(top_k),
        static_cast<int>(inter), static_cast<int>(hidden));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int blocks2 = N * static_cast<int>(hidden / kWarpsPerBlock);
    down_accum_kernel<<<blocks2, kThreadsPerBlock, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(down_w.data_ptr()), topi.data_ptr<int64_t>(),
        topv.data_ptr<float>(), out.data_ptr<float>(), static_cast<int>(top_k),
        static_cast<int>(inter), static_cast<int>(hidden));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace qwen4::kernels
