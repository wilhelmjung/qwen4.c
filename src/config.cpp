#include "config.hpp"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace qwen4 {
namespace {

using json = nlohmann::json;

int64_t get_i64(const json& j, const char* key, int64_t fallback) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    return it->get<int64_t>();
}

double get_f64(const json& j, const char* key, double fallback) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    return it->get<double>();
}

bool get_bool(const json& j, const char* key, bool fallback) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return fallback;
    return it->get<bool>();
}

}  // namespace

bool TextConfig::is_linear_layer(int64_t layer_idx) const {
    if (layer_idx < 0 || layer_idx >= static_cast<int64_t>(layer_types.size())) {
        throw std::out_of_range("layer index out of range");
    }
    return layer_types[static_cast<size_t>(layer_idx)] == "linear_attention";
}

bool TextConfig::is_ple_layer(int64_t layer_idx) const {
    // ple_layer_ids 是 1-indexed
    for (int64_t id : ple_layer_ids) {
        if (id == layer_idx + 1) return true;
    }
    return false;
}

TextConfig load_text_config(const std::filesystem::path& model_dir) {
    const auto path = model_dir / "config.json";
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    json root;
    in >> root;

    json t = root.contains("text_config") ? root["text_config"] : root;

    TextConfig c;
    c.vocab_size = get_i64(t, "vocab_size", c.vocab_size);
    c.hidden_size = get_i64(t, "hidden_size", c.hidden_size);
    c.num_hidden_layers = get_i64(t, "num_hidden_layers", c.num_hidden_layers);
    c.num_attention_heads = get_i64(t, "num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = get_i64(t, "num_key_value_heads", c.num_key_value_heads);
    c.head_dim = get_i64(t, "head_dim", c.head_dim);
    c.partial_rotary_factor = get_f64(t, "partial_rotary_factor", c.partial_rotary_factor);
    c.max_position_embeddings = get_i64(t, "max_position_embeddings", c.max_position_embeddings);
    c.rms_norm_eps = get_f64(t, "rms_norm_eps", c.rms_norm_eps);
    c.tie_word_embeddings = get_bool(t, "tie_word_embeddings", c.tie_word_embeddings);

    if (t.contains("rope_parameters") && t["rope_parameters"].is_object()) {
        const auto& rp = t["rope_parameters"];
        c.rope_theta = get_f64(rp, "rope_theta", c.rope_theta);
        c.partial_rotary_factor = get_f64(rp, "partial_rotary_factor", c.partial_rotary_factor);
    } else {
        c.rope_theta = get_f64(t, "rope_theta", c.rope_theta);
    }

    c.linear_num_key_heads = get_i64(t, "linear_num_key_heads", c.linear_num_key_heads);
    c.linear_num_value_heads = get_i64(t, "linear_num_value_heads", c.linear_num_value_heads);
    c.linear_key_head_dim = get_i64(t, "linear_key_head_dim", c.linear_key_head_dim);
    c.linear_value_head_dim = get_i64(t, "linear_value_head_dim", c.linear_value_head_dim);
    c.linear_conv_kernel_dim = get_i64(t, "linear_conv_kernel_dim", c.linear_conv_kernel_dim);

    c.num_experts = get_i64(t, "num_experts", c.num_experts);
    c.num_experts_per_tok = get_i64(t, "num_experts_per_tok", c.num_experts_per_tok);
    c.moe_intermediate_size = get_i64(t, "moe_intermediate_size", c.moe_intermediate_size);
    c.shared_expert_intermediate_size =
        get_i64(t, "shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    c.norm_topk_prob = get_bool(t, "norm_topk_prob", c.norm_topk_prob);

    c.hc_count = get_i64(t, "hc_count", c.hc_count);
    c.hc_lowrank = get_i64(t, "hc_lowrank", c.hc_lowrank);

    c.indexer_n_heads = get_i64(t, "indexer_n_heads", c.indexer_n_heads);
    c.indexer_kv_heads = get_i64(t, "indexer_kv_heads", c.indexer_kv_heads);
    c.indexer_head_dim = get_i64(t, "indexer_head_dim", c.indexer_head_dim);
    c.indexer_budget = get_i64(t, "indexer_budget", c.indexer_budget);
    c.indexer_compress_ratio = get_i64(t, "indexer_compress_ratio", c.indexer_compress_ratio);

    if (t.contains("ple_layer_ids") && t["ple_layer_ids"].is_array()) {
        c.ple_layer_ids.clear();
        for (const auto& v : t["ple_layer_ids"]) c.ple_layer_ids.push_back(v.get<int64_t>());
    }
    c.ple_embed_dim = get_i64(t, "ple_embed_dim", c.ple_embed_dim);
    c.ple_conv_kernel_size = get_i64(t, "ple_conv_kernel_size", c.ple_conv_kernel_size);
    c.ngram_size = get_i64(t, "ngram_size", c.ngram_size);
    c.heads_per_ngram = get_i64(t, "heads_per_ngram", c.heads_per_ngram);
    c.ngram_vocab_size_base = get_i64(t, "ngram_vocab_size_base", c.ngram_vocab_size_base);
    c.make_ngram_vocab_size_divisible_by =
        get_i64(t, "make_ngram_vocab_size_divisible_by", c.make_ngram_vocab_size_divisible_by);
    c.split_ngram_parts = get_i64(t, "split_ngram_parts", c.split_ngram_parts);
    c.seed = get_i64(t, "seed", c.seed);

    c.mtp_num_hidden_layers = get_i64(t, "mtp_num_hidden_layers", c.mtp_num_hidden_layers);

    if (t.contains("layer_types") && t["layer_types"].is_array()) {
        c.layer_types.clear();
        for (const auto& v : t["layer_types"]) c.layer_types.push_back(v.get<std::string>());
    }
    if (c.layer_types.empty()) {
        c.layer_types.assign(static_cast<size_t>(c.num_hidden_layers), "linear_attention");
        for (int64_t i = 3; i < c.num_hidden_layers; i += 4) {
            c.layer_types[static_cast<size_t>(i)] = "full_attention";
        }
    }
    if (static_cast<int64_t>(c.layer_types.size()) != c.num_hidden_layers) {
        throw std::runtime_error("layer_types size does not match num_hidden_layers");
    }
    return c;
}

}  // namespace qwen4
