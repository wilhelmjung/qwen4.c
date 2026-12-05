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
//     capacity 是已分配长度，实际有效长度等于 position。
//   * PLE（层 2）持有 dilated conv 历史 [B, (K-1)*dilation, hc*hidden]
//     （K=4, dilation=ngram_size=3）。
//   * position 是已处理 token 数，也是下一个 token 的 RoPE 位置。
//   * ids / since_eos 供 PLE 的 n-gram 哈希在 decode 时只算最后一个位置。
//
// 状态向量按全局层号索引（40 项），非对应类型的层留空（undefined），
// 这样前向可以直接用层号取状态。所有张量都在 Engine 的计算设备上；
// state 由 Engine::create_state() 创建，也可以默认构造后交给
// forward_prefill() 惰性初始化。
struct DecodeState {
    std::vector<torch::Tensor> gdn_state;  // 30 × [B, Hv, Dk, Dv] fp32
    std::vector<torch::Tensor> gdn_conv;   // 30 × [B, (K-1)*dilation, conv_dim] bf16
    std::vector<torch::Tensor> qsa_k;      // 10 × [B, Hk, capacity, D] bf16
    std::vector<torch::Tensor> qsa_v;      // 10 × [B, Hk, capacity, D] bf16
    torch::Tensor ple_conv;                // [B, (K-1)*dilation, hc*hidden] bf16
    int64_t position = 0;                  // 已处理 token 数
    int64_t kv_capacity = 0;               // QSA KV cache 已分配长度
    std::vector<int64_t> ids;              // 已处理 token（PLE n-gram 用）
    int64_t since_eos = 0;                 // 距上一个 eos 的 token 数（PLE 分段）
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
    // 批处理 decode：对 B 个序列各处理 1 个 token，返回 B 组 logits [vocab]。
    // tokens.size() 必须等于 states.size()。实现应把 B 个序列合并成一次前向
    // （batch 维 GDN 递推 + 带 mask 的 KV 注意力 + N=B 的 MoE），而不是逐序列循环。
    // 只返回 argmax 结果的版本，避免每步把 B×vocab 的 fp32 logits 拷回主机。
    std::vector<int64_t> forward_step_batch_argmax(const std::vector<int64_t>& tokens,
                                                   std::vector<DecodeState>& states);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
