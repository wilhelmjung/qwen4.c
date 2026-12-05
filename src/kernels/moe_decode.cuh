// decode MoE 自定义 CUDA kernel（sm80）的声明；实现在 moe_decode.cu。
// 只处理 N（token 数）很小的 decode 场景：直接读专家权重做 bf16 GEMV（fp32 累加），
// 不物化 gather 后的 [N*top_k, ...] 专家权重。graph-safe：无同步、无主机侧分支依赖设备数据。
#pragma once
#include <torch/torch.h>

namespace qwen4::kernels {

// 当前环境能否走 decode MoE kernel（环境变量 QWEN4_NO_MOE_DECODE_KERNEL=1 可禁用，用于 A/B）。
bool moe_decode_available();

// 这组输入是否满足 kernel 约束（同一 CUDA 设备、bf16、连续、hidden/inter 为 8 的倍数、
// top_k<=16）。不满足时 ops::moe_forward 回退 gather+bmm。
bool moe_decode_supported(const torch::Tensor& x2, const torch::Tensor& gate_up_w,
                          const torch::Tensor& down_w, const torch::Tensor& topi,
                          const torch::Tensor& topv, int64_t top_k, int64_t inter, int64_t hidden);

// 路由专家输出 [N, hidden] fp32（不含共享专家）。所有 tensor 须在同一 CUDA 设备、连续。
//   x2        [N, hidden] bf16
//   gate_up_w [E, 2*inter, hidden] bf16
//   down_w    [E, hidden, inter] bf16
//   topi      [N, top_k] int64     topv [N, top_k] fp32
torch::Tensor moe_decode_routed(const torch::Tensor& x2, const torch::Tensor& gate_up_w,
                                const torch::Tensor& down_w, const torch::Tensor& topi,
                                const torch::Tensor& topv, int64_t top_k, int64_t inter,
                                int64_t hidden);

}  // namespace qwen4::kernels
