// GDN 分块 prefill 前置段的自定义 CUDA kernel（sm80）声明；实现在 gdn_preloop.cu。
// 只依赖 LibTorch 头（g++ / nvcc 都可直接编译；torch::Tensor 来自 torch/torch.h）。
#pragma once

#include <torch/torch.h>

namespace qwen4::kernels {

// chunk_gated_delta_rule 串行循环之前的全部中间量（与 ops.cpp fp32 路径的同名张量一致，均为 fp32）。
struct GdnPreloopOut {
    torch::Tensor u, k_cum, q_dec, k_dec;  // [B,Hv,NC,C,D] 连续
    torch::Tensor intra;                   // [B,Hv,NC,C,C] 连续，下三角含对角，上三角为 0
    torch::Tensor chunk_decay;             // [B,Hv,NC]
};

// 当前环境是否允许走前置段 kernel（QWEN4_GDN_PRELOOP=0 关闭，且存在 CUDA 设备）。
bool gdn_preloop_cuda_available();

// 一次性算出 l2norm、cumsum、pairwise、ut/intra、三角求解（u、k_cum）与 q_dec/k_dec/chunk_decay：
//   q/k：bf16 [B,T,Hq,D]（T 维可为 qkv.narrow 视图的跨距，head 维须连续），
//   v：bf16 [B,T,Hv,D]，g：fp32 [B,T,Hv]，beta：fp32 或 bf16 [B,T,Hv]，Hv % Hq == 0（repeat_interleave）。
// 与 fp32 路径的差异：q·kᵀ / k·kᵀ 在原始 bf16 输入上做 tensor core matmul（乘积精确，fp32 累加），
// l2norm 尺度 / beta / pairwise 在 epilogue 乘；三角求解用 hi/lo bf16 块前代（相对误差 ~2^-17）。
// 维度不支持（C != 128、Dk != 128、Dv != 128）、dtype 不符或非 CUDA 时返回 false（不分配输出），
// 调用方回退原路径。无同步、无动态形状，可被 CUDA Graph 捕获。
bool gdn_preloop_run(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                     const torch::Tensor& g, const torch::Tensor& beta, double eps,
                     int64_t chunk_size, GdnPreloopOut& out);

}  // namespace qwen4::kernels
