#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "safetensors.hpp"

namespace qwen4 {

struct EngineOptions {
    int tp = 1;                       // 张量并行度
    std::vector<int> devices;         // 可见 GPU 序号
    bool load_vision = false;         // 视觉塔（文本推理不需要）
    bool load_mtp = false;            // MTP 层
    bool load_ple = true;             // PLE / Engram 表
    bool validate_shapes = true;
    // 计算设备："cpu" | "cuda" | "cuda:N"（N 为 CUDA_VISIBLE_DEVICES 内的序号）。
    // PLE n-gram 表始终留在主机内存，按需 gather 后再搬到计算设备。
    std::string device = "cpu";
};

struct Request {
    std::vector<int64_t> prompt;
    int64_t max_new_tokens = 32;
    bool ignore_eos = false;
    // 为 true 时 Result::logits 填入 prompt 最后位置的 float32 logits。
    bool want_logits = false;
};

struct Result {
    std::vector<int64_t> tokens;
    std::string finish_reason;
    std::vector<float> logits;  // [vocab]，仅 want_logits 时填充
};

// 增量解码状态：prefill 一次填充，之后每个 token 只做 O(1) 的单步前向。
//
// 40 层 = 30 × GatedDeltaNet（线性注意力）+ 10 × QSA（full attention）：
//   * GDN 每层持有 recurrent state S [B, Hv, Dk, Dv] fp32（TP=1 时 2 MiB/层）
//     和 causal conv 历史 [B, (K-1)*dilation, conv_dim]（K=4, dilation=1）。
//   * QSA 每层持有 KV cache [B, Hk, capacity, D] bf16，按需倍增扩容；
//     capacity 是已分配长度，实际有效长度等于 position。超过 indexer_budget 时
//     QSA 只对 indexer 选中的 budget 个 token + 尾部做注意力，indexer 的压缩块
//     key / tail 另存在 qsa_ckpt / qsa_itail（容量随 KV 容量 = capacity/4）。
//   * PLE（层 2）持有 dilated conv 历史 [B, (K-1)*dilation, hc*hidden]
//     （K=4, dilation=ngram_size=3）。
//   * position 是已处理 token 数，也是下一个 token 的 RoPE 位置。
//   * ids / since_eos 供 PLE 的 n-gram 哈希在 decode 时只算最后一个位置。
//
// 状态向量按全局层号索引（40 项），非对应类型的层留空（undefined），
// 这样前向可以直接用层号取状态。所有张量都在 Engine 的计算设备上；
// state 由 Engine::create_state() 创建，也可以默认构造后交给
// forward_prefill() 惰性初始化。
//
// 批处理：forward_step_batch_argmax 把参与批处理的 B 个 DecodeState 绑定到一个
// BatchState 的 [B, ...] 张量上（惰性、首次调用时发生），之后每步直接在这些
// 张量上原地推进，不再逐序列拼接/回写。单序列 API（forward_prefill /
// forward_step）对已绑定的状态同样原地更新，两种用法可以交替。
// 拷贝 DecodeState 会共享同一份存储（无论是否绑定），拷贝出的两个状态不能
// 当作两个独立序列使用；需要新序列请用 create_state()。
//
// CUDA Graph（默认开启，QWEN4_CUDA_GRAPH=0 关闭）：开启时批处理 decode 被捕获成
// CUDA Graph，解码状态改放在 Engine 长期持有的 arena（[max_rows, ...] 的 BatchState）
// 里：每个参与过批处理的序列绑定到 arena 的某一行并保持不动，批处理成员变化时只把
// 新加入的序列拷进空闲行（而不是整体重新拼接），之后按 B 分桶 replay。由此带来的
// 约定：已绑定到 arena 的序列在离开批处理（不再被 forward_step_batch_* 调用）后，
// 它的行可能被别的序列复用；此时再用 forward_step_batch_* 调用它会报错（数据已被
// 覆盖）。序列仍在批处理里时用 forward_step / forward_prefill 原地更新没有问题。
// 调度器的用法（序列结束即销毁 DecodeState）不触及这一约定。

// 批处理解码状态：一次前向同时推进 B 个序列时使用的 [B, ...] 状态张量。
// 由 forward_step_batch_argmax 按需创建，经 DecodeState::batch 共享持有；
// 应用层不需要直接读写它。
struct BatchState {
    std::vector<torch::Tensor> gdn_state;  // 30 × [B, Hv, Dk, Dv] fp32
    std::vector<torch::Tensor> gdn_conv;   // 30 × [B, (K-1)*dilation, conv_dim] bf16
    std::vector<torch::Tensor> qsa_k;      // 10 × [B, Hk, capacity, D] bf16
    std::vector<torch::Tensor> qsa_v;      // 10 × [B, Hk, capacity, D] bf16
    // QSA indexer 状态（见 qsa_indexer.hpp）：压缩块 key 与未凑满一块的 tail。
    std::vector<torch::Tensor> qsa_ckpt;   // 10 × [B, capacity/4 + 1, 128] bf16（末列垃圾桶）
    std::vector<torch::Tensor> qsa_itail;  // 10 × [B, 4, 128 + 2*rope_dim] bf16
    torch::Tensor ple_conv;                // [B, (K-1)*dilation, hc*hidden] bf16
    int64_t size = 0;                      // B
    int64_t kv_capacity = 0;               // 所有行共用的 KV cache 长度
};

struct DecodeState {
    std::vector<torch::Tensor> gdn_state;  // 30 × [B, Hv, Dk, Dv] fp32
    std::vector<torch::Tensor> gdn_conv;   // 30 × [B, (K-1)*dilation, conv_dim] bf16
    std::vector<torch::Tensor> qsa_k;      // 10 × [B, Hk, capacity, D] bf16
    std::vector<torch::Tensor> qsa_v;      // 10 × [B, Hk, capacity, D] bf16
    // QSA indexer 状态（见 qsa_indexer.hpp）：长上下文（> indexer_budget）时 QSA 只对
    // indexer 选中的压缩块做注意力，这两组张量保存压缩块 key 与 tail。
    std::vector<torch::Tensor> qsa_ckpt;   // 10 × [B, capacity/4 + 1, 128] bf16（末列垃圾桶）
    std::vector<torch::Tensor> qsa_itail;  // 10 × [B, 4, 128 + 2*rope_dim] bf16
    torch::Tensor ple_conv;                // [B, (K-1)*dilation, hc*hidden] bf16
    int64_t position = 0;                  // 已处理 token 数
    int64_t kv_capacity = 0;               // QSA KV cache 已分配长度
    std::vector<int64_t> ids;              // 已处理 token（PLE n-gram 用）
    int64_t since_eos = 0;                 // 距上一个 eos 的 token 数（PLE 分段）
    // 批处理绑定（可选）。非空时上面的状态张量都是 batch->对应张量在第 slot 行上的
    // [1, ...] 视图；kv_capacity 等于 batch->kv_capacity。
    std::shared_ptr<BatchState> batch;
    int64_t slot = -1;
    // 绑定代数：batch 是 CUDA Graph 的 arena 时，记录绑定时该行的分配代数，用来发现
    // 「离开批处理后行已被别的序列复用」的状态（见上）。非 arena 绑定为 0。
    int64_t bind_gen = 0;
};

class Engine {
public:
    explicit Engine(const std::filesystem::path& model_dir, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const TextConfig& config() const;
    // 加载摘要：配置、张量数、字节数、缺失/形状不符项、设备与加载状态。
    std::string describe() const;
    // 显式加载权重（--load）。generate() 会自动调用，重复调用无副作用。
    void load_weights();
    // 前向 + 贪心生成（prefill 一次 + 循环 decode）。
    std::vector<Result> generate(const std::vector<Request>& requests);

    // ---- 增量解码接口 ----
    // 创建零初始化的解码状态（分配 GDN state / conv 历史；KV cache 延迟分配）。
    DecodeState create_state() const;
    // prefill：一次处理整个 prompt，填充 state，返回最后位置 logits [vocab]。
    std::vector<float> forward_prefill(const std::vector<int64_t>& tokens, DecodeState& state);
    // decode：处理单个 token（需先 prefill），返回 logits [vocab]。
    std::vector<float> forward_step(int64_t token, DecodeState& state);
    // 分块 prefill：处理 prompt[begin, begin+n)，n = min(max_chunk, 剩余)，返回 begin+n。
    // KV 追加到 state.position 起，GDN 状态、causal conv 历史、PLE conv 历史与
    // ids / since_eos 跨块延续。要求 state 已处理 prompt[:begin]（state.position == begin；
    // 首块前 state 必须是新 create_state()，begin=0）。返回值 == prompt.size() 时整个
    // prompt 已处理完，out_last 被填上最后位置的 logits；否则 out_last 不动（中间块不算
    // lm_head）。中途可以用 forward_step 解码别的序列。
    // 批量 prefill：B 个等长 prompt 一次前向，返回每个序列最后位置的 logits [B, vocab]。
    // states 必须是 B 个空状态（create_state() 后未 prefill）。
    std::vector<std::vector<float>> forward_prefill_batch(
        const std::vector<std::vector<int64_t>>& prompts, std::vector<DecodeState>& states);
    size_t forward_prefill_chunk(const std::vector<int64_t>& prompt, DecodeState& state,
                                 size_t begin, int64_t max_chunk, std::vector<float>* out_last);
    // 批处理 decode：一次前向把 B 个序列各推进 1 个 token（batch 维 GDN 递推 +
    // 按各自 position 做 mask 的 KV 注意力 + N=B 的 MoE + 各自 position 的 RoPE），
    // 各序列的 position 可以不同。tokens.size() 必须等于 states.size()，且每个
    // state 都已 prefill。argmax 在 GPU 上做，只把 B 个 int64 拷回主机。
    // 参与的 state 会被绑定到一个 BatchState（见上）；成员与顺序保持不变时
    // 后续各步零拷贝，变化时重新拼接一次。
    std::vector<int64_t> forward_step_batch_argmax(const std::vector<int64_t>& tokens,
                                                   std::vector<DecodeState>& states);
    // 同上，但返回 B 组 fp32 logits [vocab]（评测 / 调试用；每步有 B×vocab 的主机拷贝）。
    std::vector<std::vector<float>> forward_step_batch(const std::vector<int64_t>& tokens,
                                                       std::vector<DecodeState>& states);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
