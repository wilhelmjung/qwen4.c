// 因果 depthwise conv1d（sm80）：x [B,T,C] bf16，w [C,1,K] bf16，可选历史 state [B,span,C]。
// 一次 pass：每线程算 8 个连续通道的输出，fp32 累加，silu 可选。替代 torch::conv1d 的
// fp32 转换 + unfold（64K prefill 时每层 14 ms -> ~1 ms），decode（T=1）同样走这里。
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>

namespace qwen4::kernels {

namespace {

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 f2bf(float v) { return __float2bfloat16(v); }

// grid: (ceil(T*C/8), B)；每线程处理同一 token 的 8 个连续通道。
template <int KDIL_MAX, bool SILU, bool HAS_STATE>
__global__ void causal_conv_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ w,
                                   const __nv_bfloat16* __restrict__ state,
                                   __nv_bfloat16* __restrict__ y, int64_t T, int64_t C,
                                   int K, int dil, int span) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    const int64_t tc = idx * 8;  // 以通道为最快维的扁平下标（t*C + c）
    if (tc >= T * C) return;
    const int64_t t = tc / C;
    const int64_t c0 = tc % C;
    if (c0 + 8 > C) return;  // C 是 8 的倍数（conv_dim 由 head_dim 决定）
    const __nv_bfloat16* xb = x + (b * T + t) * C + c0;
    const __nv_bfloat16* wb = w + c0 * K;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    for (int k = 0; k < KDIL_MAX; ++k) {
        if (k >= K) break;
        const int64_t src_t = t - static_cast<int64_t>(K - 1 - k) * dil;
        float xv[8];
        if (src_t >= 0) {
            const __nv_bfloat16* p = x + (b * T + src_t) * C + c0;
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = bf2f(p[j]);
        } else if (HAS_STATE) {
            const __nv_bfloat16* p = state + b * span * C + (span + src_t) * C + c0;
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = bf2f(p[j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = 0.f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(bf2f(wb[j * K + k]), xv[j], acc[j]);
    }
    __nv_bfloat16* yb = y + (b * T + t) * C + c0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = acc[j];
        if (SILU) v = v / (1.f + __expf(-v));
        yb[j] = f2bf(v);
    }
}

template <int KDIL_MAX, bool SILU>
void launch(const at::Tensor& x, const at::Tensor& w, const at::Tensor& state,
            at::Tensor& y, int64_t K, int64_t dil, int64_t span) {
    const int64_t B = x.size(0), T = x.size(1), C = x.size(2);
    const int64_t threads = 256;
    const int64_t blocks = (T * C / 8 + threads - 1) / threads;
    dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(B));
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    const __nv_bfloat16* sp = state.defined()
                                  ? reinterpret_cast<const __nv_bfloat16*>(state.data_ptr())
                                  : nullptr;
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (state.defined()) {
        causal_conv_kernel<KDIL_MAX, SILU, true><<<grid, threads, 0, stream>>>(
            xp, wp, sp, yp, T, C, static_cast<int>(K), static_cast<int>(dil),
            static_cast<int>(span));
    } else {
        causal_conv_kernel<KDIL_MAX, SILU, false><<<grid, threads, 0, stream>>>(
            xp, wp, sp, yp, T, C, static_cast<int>(K), static_cast<int>(dil),
            static_cast<int>(span));
    }
}

}  // namespace

bool causal_conv_cuda_ok(const at::Tensor& x, const at::Tensor& w, int64_t dil) {
    return x.is_cuda() && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
           x.is_contiguous() && w.is_contiguous() && x.size(2) % 8 == 0 && w.size(1) == 1 &&
           w.size(2) <= 8 && dil >= 1 && (w.size(2) - 1) * dil < 64;
}

// x [B,T,C] bf16, w [C,1,K] bf16, state [B,span,C] bf16（可选；span=(K-1)*dil），返回 [B,T,C] bf16。
at::Tensor causal_conv1d_cuda(const at::Tensor& x, const at::Tensor& w,
                                 const at::Tensor& state, int64_t dil, bool silu) {
    const int64_t K = w.size(2);
    auto y = at::empty_like(x);
    const int64_t span = state.defined() ? state.size(1) : 0;
#define DISPATCH(KDIL)                                          \
    if (silu) {                                                  \
        launch<KDIL, true>(x, w, state, y, K, dil, span);        \
    } else {                                                     \
        launch<KDIL, false>(x, w, state, y, K, dil, span);       \
    }
    if (K <= 4) { DISPATCH(4) } else { DISPATCH(8) }
#undef DISPATCH
    return y;
}

}  // namespace qwen4::kernels
