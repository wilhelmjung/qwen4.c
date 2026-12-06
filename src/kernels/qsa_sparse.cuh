// Qwen4 QSA 块稀疏 prefill 注意力的自定义 CUDA kernel（sm80）声明；实现在 qsa_sparse.cu。
// 只依赖 LibTorch 头（g++ / nvcc 都可直接编译）。
#pragma once

#include <torch/torch.h>

namespace qwen4::kernels {

// 是否允许走 QSA 稀疏 prefill kernel（QWEN4_QSA_KERNEL=0 关闭，且存在 CUDA 设备）。
bool qsa_sparse_cuda_available();

// prefill 的块稀疏注意力（indexer 选块由调用方给出，这里只做注意力）：
//   q   [1, Hq, T, 256] bf16 连续
//   kc  [1, Hk, cap, 256] / vc 同形，bf16 连续
//   idx [1, T, K] int64 连续：每个 query 的 token 级索引（-1 无效）。前 budget 项是选中块展开的
//       4 个连续 token，最后 compress-1 项是尾部不满一块的 token（indexer_forward 的格式）。
//   scale：1/sqrt(D)。compress：块内 token 数（只支持 4）。n_blocks = cap / compress。
// 成功时返回 true 并把结果写进 out（[1, Hq, T, 256] bf16，由调用方分配）；形状 / dtype 不支持、
// 或某个 tile 的块并集超过上限时返回 false，调用方回退到原路径（此时 out 未被写）。
// 一次主机同步（读各 tile 的并集大小）；QWEN4_QSA_KERNEL_QPT 选择每个 tile 的 query 数
// （8 / 16 / 32，默认 16），其余行数由共享同一 kv 头的 q 头补足。
bool qsa_sparse_prefill_run(const torch::Tensor& q, const torch::Tensor& kc, const torch::Tensor& vc,
                            const torch::Tensor& idx, double scale, int64_t compress,
                            int64_t n_blocks, torch::Tensor& out);

}  // namespace qwen4::kernels
