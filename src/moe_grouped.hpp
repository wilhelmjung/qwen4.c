#pragma once
#include <torch/torch.h>
namespace qwen4::moe {
// 分组 prefill MoE（按专家计数分桶的 padded bf16 batched GEMM）。
//   x:        [N, hidden] bf16（CUDA）
//   gate_up_w:[E, 2*inter, hidden] bf16，down_w: [E, hidden, inter] bf16
//   topi:     [N, top_k] int64，topv: [N, top_k] fp32（已归一化的路由权重）
// 返回 [N, hidden] fp32 的路由输出（不含共享专家），由 ops::moe_forward 的 prefill 分支调用。
// *used=false 表示未处理，调用方回退逐专家循环：CPU 张量、非 bf16、N 低于阈值、形状不符，
// 或剩余显存不够分组路径的瞬时申请（padded 输入 + 输出缓冲各 [~N*top_k, hidden]）。
torch::Tensor grouped_prefill(const torch::Tensor& x, const torch::Tensor& gate_up_w,
                              const torch::Tensor& down_w, const torch::Tensor& topi,
                              const torch::Tensor& topv, int64_t top_k, int64_t inter,
                              int64_t hidden, bool* used);
}  // namespace qwen4::moe
