// GDN 分块 prefill 的自定义 CUDA kernel（sm80）声明；实现在 gdn_chunk.cu。
// 只依赖 LibTorch 头（g++ / nvcc 都可直接编译；torch::Tensor 来自 torch/torch.h）。
#pragma once

#include <torch/torch.h>

namespace qwen4::kernels {

// 当前环境是否允许走 GDN chunk kernel（QWEN4_GDN_KERNEL=0 关闭，且存在 CUDA 设备）。
bool gdn_chunk_cuda_available();

// chunk_gated_delta_rule 跨 chunk 递推（ops.cpp 里串行 for 循环的融合版本）：
//   for n in 0..NC-1:
//     v_new = u[n] - k_cum[n] @ S                      // [C,Dv]
//     out[n] = q_dec[n] @ S + intra[n] @ v_new         // [C,Dv]
//     S = S * chunk_decay[n] + k_dec[n]^T @ v_new      // [Dk,Dv]
// 输入均为同一设备上的 fp32：u/out [B,Hv,NC,C,Dv]，k_cum/q_dec/k_dec [B,Hv,NC,C,Dk]，
// intra [B,Hv,NC,C,C]（下三角含对角，上三角为 0），chunk_decay [B,Hv,NC]，
// S [B,Hv,Dk,Dv]（读作初态，原地写成终态）。q_dec/k_dec/intra/chunk_decay/S/out 须连续；
// u / k_cum 允许 linalg_solve_triangular 的转置布局（最后两维 stride (1, C)），不额外拷贝。
// 维度不支持（Dk != 128、Dv % 64 != 0、C ∉ {128, 256}）或非 CUDA 时返回 false，调用方
// 回退原循环。无同步、无动态形状，可被 CUDA Graph 捕获。QWEN4_GDN_KERNEL_DEBUG=1 时把回退
// 原因打到 stderr。
bool gdn_chunk_run(const torch::Tensor& u, const torch::Tensor& k_cum, const torch::Tensor& q_dec,
                   const torch::Tensor& k_dec, const torch::Tensor& intra,
                   const torch::Tensor& chunk_decay, torch::Tensor& S, torch::Tensor& out);

}  // namespace qwen4::kernels
