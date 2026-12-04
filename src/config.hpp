#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace qwen4 {

// Qwen4-35B-A3B 文本配置。字段名与官方 config.json 的 text_config 对齐。
struct TextConfig {
    int64_t vocab_size = 248320;
    int64_t hidden_size = 2048;
    int64_t num_hidden_layers = 40;
    int64_t num_attention_heads = 16;
    int64_t num_key_value_heads = 2;
    int64_t head_dim = 256;
    double partial_rotary_factor = 0.25;
    double rope_theta = 1e7;
    int64_t max_position_embeddings = 1048576;
    double rms_norm_eps = 1e-6;
    bool tie_word_embeddings = false;

    // Gated DeltaNet
    int64_t linear_num_key_heads = 16;
    int64_t linear_num_value_heads = 32;
    int64_t linear_key_head_dim = 128;
    int64_t linear_value_head_dim = 128;
    int64_t linear_conv_kernel_dim = 4;

    // MoE
    int64_t num_experts = 256;
    int64_t num_experts_per_tok = 8;
    int64_t moe_intermediate_size = 512;
    int64_t shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Hyper-connections
    int64_t hc_count = 4;
    int64_t hc_lowrank = 256;

    // QSA indexer
    int64_t indexer_n_heads = 4;
    int64_t indexer_kv_heads = 1;
    int64_t indexer_head_dim = 128;
    int64_t indexer_budget = 2048;
    int64_t indexer_compress_ratio = 4;

    // PLE / Engram
    std::vector<int64_t> ple_layer_ids{2};
    int64_t ple_embed_dim = 2048;
    int64_t ple_conv_kernel_size = 4;
    int64_t ngram_size = 3;
    int64_t heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 10000000;
    int64_t make_ngram_vocab_size_divisible_by = 512;
    int64_t split_ngram_parts = 128;
    int64_t seed = 1234;

    // MTP
    int64_t mtp_num_hidden_layers = 1;

    std::vector<std::string> layer_types;

    // 派生量
    int64_t rotary_dim() const { return static_cast<int64_t>(head_dim * partial_rotary_factor); }
    int64_t hc_hidden_size() const { return hc_count * hidden_size; }
    int64_t linear_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
    int64_t linear_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
    int64_t linear_conv_dim() const { return 2 * linear_key_dim() + linear_value_dim(); }
    int64_t ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int64_t ngram_head_dim() const { return ple_embed_dim / ngram_heads(); }
    bool is_linear_layer(int64_t layer_idx) const;
    bool is_ple_layer(int64_t layer_idx) const;
};

struct ModelConfig {
    TextConfig text;
    std::filesystem::path model_dir;
};

// 读取 model_dir/config.json，返回文本配置。
TextConfig load_text_config(const std::filesystem::path& model_dir);

}  // namespace qwen4
