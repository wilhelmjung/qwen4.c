// Qwen4 QSA（Qwen Sparse Attention）indexer 与稀疏注意力。
//
// 与 transformers modeling_qwen4_moe.py 的 Qwen4MoeTextQSAIndexer /
// select_compression_indices 对齐（非 packed、非 padding 的情形）：
//   * qk = index_qk_proj(x)，拆成 q [B,T,4,128] / k [B,T,1,128]；q 过 q_layernorm 后做
//     RoPE。RoPE 维度与主注意力相同（cos/sin 的最后一维 = head_dim * partial_rotary_factor
//     = 64），只转每个 128 维向量的前 64 维，其余保持不变。
//   * k 每 compress_ratio(4) 个连续 token 取 mean → k_layernorm → 用块首 token 的
//     cos/sin 做 RoPE，得到一个「压缩块」key [B, num_blocks, 128]。
//   * scores = relu(q.float() @ k.float()^T).sum(head) / sqrt(128) → [B, T, num_blocks]，
//     只对 query 可见的完整因果块打分（块号 < (已处理 token 数 + 1) / 4），topk(budget/4)，
//     展开成 token 级索引（块 b → token 4b..4b+3），再拼接尾部不足一块的 token
//     （complete*4 .. 当前位置），不足 budget 的用 -1 填充。
//
// 状态（每个 QSA 层一份，batch 维在前）：
//   * blocks [B, cap_blocks + 1, 128] bf16：第 j 个完整压缩块的 key；最后一列是垃圾桶
//     （本次没有凑满块的序列把结果写到那里，永不被读）。
//   * tail   [B, 4, 128 + 2*rope_dim] bf16：未凑满一块的 token 的 k | cos | sin，槽 s 对应
//     块内第 s 个 token（cos/sin 由参考实现同样以 bf16 保留）。
// 完整块数不单独记录：序列 b 在写入 position_b 这个 token 之后有 (position_b+1)/4 个完整块。
#pragma once

#include <torch/torch.h>

#include <cstdint>

namespace qwen4::qsa {

struct IndexerConfig {
    int64_t n_heads = 4;     // indexer_n_heads
    int64_t head_dim = 128;  // indexer_head_dim
    int64_t budget = 2048;   // indexer_budget（token 数）
    int64_t compress = 4;    // indexer_compress_ratio
    int64_t rope_dim = 64;   // cos/sin 的最后一维，与主注意力相同
    double rope_theta = 1e7;
    double eps = 1e-6;

    int64_t group_budget() const { return budget / compress; }
    // 每个 query 的 token 级索引长度：budget 个被选中的 token + compress-1 个尾部 token。
    int64_t index_width() const { return budget + compress - 1; }
    int64_t tail_width() const { return head_dim + 2 * rope_dim; }
};

struct IndexerWeights {
    torch::Tensor qk_proj;  // [(n_heads+1)*head_dim, hidden]
    torch::Tensor q_norm;   // [head_dim] fp32，已加 1
    torch::Tensor k_norm;   // [head_dim] fp32，已加 1
};

struct IndexerState {
    torch::Tensor blocks;  // [B, cap_blocks + 1, head_dim] bf16
    torch::Tensor tail;    // [B, compress, tail_width] bf16
};

// 完整块缓存容量（不含垃圾桶列）与 KV 容量的换算。
int64_t blocks_capacity(int64_t kv_capacity, const IndexerConfig& cfg);

// 分配全零状态；cap_blocks 不含垃圾桶列（内部多分配一列）。
IndexerState alloc_state(const IndexerConfig& cfg, int64_t B, int64_t cap_blocks,
                         const torch::Device& device);

// 一次 indexer 前向，原地更新 st，返回 token 级索引 [B, T, budget + compress - 1] int64
// （-1 = 无效）。
//   x:        [B, T, hidden] index_qk_proj 的输入
//   positions: [B, T] int64 本块 token 的 RoPE 位置
//   seq_lens: [B] int64（与 x 同设备）每个序列在本块之前已处理的 token 数
//   n_blocks: 参与打分的块列数（主机整数，<= 容量）；prefill 传 (seq_len + T) / compress，
//             图模式 / 批处理 decode 传 KV 容量 / compress（不可见的块在打分时被屏蔽）
//   first_seq_len: B == 1 时传 seq_len（主机整数，用于按 query 收窄打分列数），否则 -1
//   score_chunk: 打分 + topk 的 query 分块大小
//   layer_idx:  只用于 QWEN4_QSA_DUMP_STAT 的文件名
// 调试开关：QWEN4_QSA_SCORE_FP32=1 用 fp32 matmul 打分（与 reference 相同，慢约 5 倍）；
// QWEN4_QSA_DUMP_STAT=DIR 追加每行的 [正分块数, 第 k 名分数, 选中块平均分]。
torch::Tensor indexer_forward(const IndexerConfig& cfg, const IndexerWeights& w,
                              const torch::Tensor& x, const torch::Tensor& positions,
                              const torch::Tensor& seq_lens, IndexerState& st, int64_t n_blocks,
                              int64_t first_seq_len, int64_t score_chunk = 2048,
                              int64_t layer_idx = 0);

// decode 的稀疏注意力：q [B, Hq, 1, D]，kc/vc [B, Hk, capacity, D]，idx [B, 1, K] int64
// （-1 = 无效）。按下标 gather K/V 后做带 bias 的 cuDNN attention（原生 GQA）。
torch::Tensor sparse_attention_decode(const torch::Tensor& q, const torch::Tensor& kc,
                                      const torch::Tensor& vc, const torch::Tensor& idx,
                                      double scale);

// prefill 的稀疏注意力：q [1, Hq, T, D]，kc/vc [1, Hk, capacity, D]，idx [1, T, K]。
// 优先走自定义块稀疏 flash kernel（kernels/qsa_sparse.cu，QWEN4_QSA_KERNEL=0 关闭）；
// 形状不支持或某 tile 的选中块并集超限时回退：按 group 个 query 一组处理；组内每 tile 个连续
// query 取选中块的并集，把并集的 K/V gather 成紧凑张量，用 cuDNN attention + 逐 query 的 bias
// 完成注意力。
//   n_blocks: idx 里可能出现的最大块号 + 1（= 容量 / compress）
// QWEN4_QSA_TILE / QWEN4_QSA_GROUP 可覆盖 cuDNN 回退路径默认的 64 / 2048。
torch::Tensor sparse_attention_prefill(const torch::Tensor& q, const torch::Tensor& kc,
                                       const torch::Tensor& vc, const torch::Tensor& idx,
                                       double scale, int64_t compress, int64_t n_blocks);

}  // namespace qwen4::qsa
