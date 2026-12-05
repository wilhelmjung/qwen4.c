#pragma once
#include <torch/torch.h>
namespace qwen4::kernels {
// 是否满足自定义因果 conv kernel 的条件（CUDA、bf16、连续、C%8==0、K<=8）。
bool causal_conv_cuda_ok(const torch::Tensor& x, const torch::Tensor& w, int64_t dil);
// 因果 depthwise conv1d：x [B,T,C] bf16，w [C,1,K] bf16，state [B,span,C]（可选，span=(K-1)*dil），
// 返回 [B,T,C] bf16；silu 可选。fp32 累加。
torch::Tensor causal_conv1d_cuda(const torch::Tensor& x, const torch::Tensor& w,
                                 const torch::Tensor& state, int64_t dil, bool silu);
}  // namespace qwen4::kernels
