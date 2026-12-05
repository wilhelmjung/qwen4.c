// Qwen4-35B-A3B 前向算子参考实现（LibTorch，CPU 优先）。
//
// 设计约定：
//   * 所有函数接受任意浮点 dtype（fp32/fp16/bf16），内部统一升到 fp32 计算，
//     输出再转回输入 dtype。这是 M0 阶段的正确性基线，后续 CUDA kernel 会替换。
//   * 张量布局与 docs/architecture.md 一致；权重按 [out, in] 存放（即 y = x @ W^T）。
//   * 不修改输入张量（state 除外：返回新的 state，不原地改）。
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace qwen4::ops {

// ===========================================================================
// 1. RMSNorm：最后一维归一化
//    y = x / sqrt(mean(x^2, -1) + eps) * weight
//    x: [..., D]，weight: [D]
// ===========================================================================
torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps = 1e-6);

// ===========================================================================
// 2. 分组 RMSNorm：把最后一维按 group_size 切成 G 组，每组独立归一化
//    x: [..., G*group_size]，weight: [G*group_size]（或 [group_size] 广播到每组）
//    用于 8192 维、group=2048 的超连接归一化。
// ===========================================================================
torch::Tensor rms_norm_grouped(const torch::Tensor& x, const torch::Tensor& weight,
                               int64_t group_size, double eps = 1e-6);

// ===========================================================================
// 3. 门控 RMSNorm：rms_norm(x) * silu(z)
//    x, z: [..., D]，weight: [D]
// ===========================================================================
torch::Tensor rms_norm_gated(const torch::Tensor& x, const torch::Tensor& z,
                             const torch::Tensor& weight, double eps = 1e-6);

// ===========================================================================
// 4. 超连接（Gated Residual）
//    hn    = rms_norm_grouped(h, hc_norm_w, hidden)
//    w     = sigmoid(up(silu(down(hn) / hc_count)))
//    mixed = mean(w.view(..., hc, hidden) * hn.view(..., hc, hidden), dim=-2)
//    inj   = 2 * sigmoid(inject(hn) / hc_count)
//
//    h:          [..., hc_count*hidden]
//    hc_norm_w:  [hc_count*hidden]
//    down_w:     [lowrank, hc_count*hidden]
//    up_w:       [hc_count*hidden, lowrank]
//    inject_w:   [hc_count, hc_count*hidden]
// ===========================================================================
struct HyperConnectionResult {
    torch::Tensor mixed;  // [..., hidden]
    torch::Tensor inj;    // [..., hc_count]
};

HyperConnectionResult hyper_connection(const torch::Tensor& h,
                                       const torch::Tensor& hc_norm_w,
                                       const torch::Tensor& down_w,
                                       const torch::Tensor& up_w,
                                       const torch::Tensor& inject_w,
                                       int64_t hc_count, int64_t hidden, int64_t lowrank,
                                       double eps = 1e-6);

// ===========================================================================
// 5. MoE 前向（256 专家 top-8 + 共享专家）
//    logits = x @ gate_w^T; p = softmax(logits, fp32); topk; 归一化
//    专家：gate_up_w[e] 前 inter 行是 gate，后 inter 行是 up
//          y_e = down_w[e] @ (silu(gate) * up)
//    共享专家：SwiGLU + sigmoid(shared_expert_gate(x)) 门
//
//    x:                    [..., hidden]
//    gate_w:               [num_experts, hidden]
//    gate_up_w:            [num_experts, 2*inter, hidden]
//    down_w:               [num_experts, hidden, inter]
//    shared_gate_w:        [inter, hidden]
//    shared_up_w:          [inter, hidden]
//    shared_down_w:        [hidden, inter]
//    shared_expert_gate_w: [1, hidden] 或 [hidden]
// ===========================================================================
torch::Tensor moe_forward(const torch::Tensor& x,
                          const torch::Tensor& gate_w,
                          const torch::Tensor& gate_up_w,
                          const torch::Tensor& down_w,
                          const torch::Tensor& shared_gate_w,
                          const torch::Tensor& shared_up_w,
                          const torch::Tensor& shared_down_w,
                          const torch::Tensor& shared_expert_gate_w,
                          int64_t num_experts, int64_t top_k, int64_t inter, int64_t hidden,
                          bool norm_topk_prob = true);

// ===========================================================================
// 6. Gated DeltaNet 逐 token 递推（decode 形式）
//    QK 先做 L2 norm；k/q 按 Hv/Hq 比例 repeat 到 V 头数。
//    逐 token：S = S*exp(g_t) + beta_t * k_t ⊗ (v_t - S^T k_t)
//              o_t = S^T q_t
//
//    q:     [B, T, Hq, Dk]
//    k:     [B, T, Hq, Dk]
//    v:     [B, T, Hv, Dv]
//    g:     [B, T, Hv]      对数衰减（已取 log）
//    beta:  [B, T, Hv]
//    state: [B, Hv, Dk, Dv] fp32
// ===========================================================================
struct DeltaNetResult {
    torch::Tensor o;      // [B, T, Hv, Dv]
    torch::Tensor state;  // [B, Hv, Dk, Dv] fp32
};

DeltaNetResult gated_deltanet_recurrent(const torch::Tensor& q,
                                        const torch::Tensor& k,
                                        const torch::Tensor& v,
                                        const torch::Tensor& g,
                                        const torch::Tensor& beta,
                                        const torch::Tensor& state,
                                        double eps = 1e-6);

// ===========================================================================
// 6b. Gated DeltaNet 分块形式（prefill 用）
//     与 gated_deltanet_recurrent 数学等价，输入/输出约定完全相同（q 同样不做
//     1/sqrt(Dk) 缩放），但沿序列按 chunk_size 切块：chunk 内用因果 UT 变换
//     一次解出 delta rule 的修正量 u = T @ (beta*v)，其中
//     T = (I - tril(diag(beta) K K^T))^{-1} 为单位下三角求逆；chunk 之间按
//     累积衰减 g 的 cumsum 只做 T/chunk_size 次状态递推，算子数从 O(T) 降到
//     O(T/chunk_size)。
//     序列长度不是 chunk_size 整数倍时右侧补零（beta=0, g=0，不改变结果）。
//     initial_state 为未定义张量时按全零处理。
//     对应 modeling_qwen4_moe.py 的 torch_chunk_gated_delta_rule。
// ===========================================================================
DeltaNetResult chunk_gated_delta_rule(const torch::Tensor& q,
                                      const torch::Tensor& k,
                                      const torch::Tensor& v,
                                      const torch::Tensor& g,
                                      const torch::Tensor& beta,
                                      const torch::Tensor& initial_state,
                                      int64_t chunk_size = 64,
                                      double eps = 1e-6);

// ===========================================================================
// 7. PLE / Engram（层 2 的 n-gram 嵌入注入）
// ===========================================================================
struct PleConfig {
    int64_t ngram_size = 3;            // 3-gram
    int64_t heads_per_ngram = 8;       // 每阶 8 个头
    int64_t head_dim = 128;            // 每头 128 维
    int64_t split_parts = 128;         // 表分片数
    int64_t vocab_size_base = 10000000;  // 每头词表基数
    int64_t divisible_by = 512;
    int64_t seed = 1234;

    int64_t ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int64_t embed_dim() const { return ngram_heads() * head_dim; }
};

// 每头素数词表大小 / 全局行偏移（长度均为 ngram_heads()）。
std::vector<int64_t> ple_head_vocab_sizes(const PleConfig& cfg);
std::vector<int64_t> ple_head_offsets(const PleConfig& cfg);

// n-gram 哈希 id：input_ids [B,T] -> [B,T,ngram_heads] int64
torch::Tensor ple_ngram_ids(const torch::Tensor& input_ids, const PleConfig& cfg);

// 按 id 从 128 个分片里 gather 出 [..., ngram_heads*head_dim]
torch::Tensor ple_embedding_gather(const torch::Tensor& ids,
                                   const std::vector<torch::Tensor>& shards,
                                   int64_t rows_per_shard);

// 完整 PLE 前向（id + gather + key/value/norm/门控）。
// 膨胀 depthwise conv 尚未实现，见 ops.cpp 中的 TODO。
//   h: [B, T, hc*hidden]（4 条残差流）
//   返回 [B, T, hc*hidden]
torch::Tensor ple_forward(const torch::Tensor& input_ids,
                          const std::vector<torch::Tensor>& shards,
                          const torch::Tensor& key_proj_w,
                          const torch::Tensor& value_proj_w,
                          const torch::Tensor& norm_key_w,
                          const torch::Tensor& norm_query_w,
                          const torch::Tensor& h,
                          const PleConfig& cfg,
                          int64_t rows_per_shard,
                          double eps = 1e-6);

// ===========================================================================
// 8. QSA 稀疏注意力（小 T 用 dense mask）
//    q: [B, Hq, T, D]，k/v: [B, Hk, T, D]（GQA，Hq % Hk == 0）
//    topk_indices: [B, T, K] int64，每 query 选中的 KV 索引，-1 表示无效
//    允许集合 = 因果 (j <= t) ∩ topk；topk_indices 为空时退化为全因果。
//    若某行被完全 mask 掉，兜底保留对角线 j == t。
// ===========================================================================
torch::Tensor qsa_attention(const torch::Tensor& q,
                            const torch::Tensor& k,
                            const torch::Tensor& v,
                            const torch::Tensor& topk_indices,
                            double scale);

}  // namespace qwen4::ops
