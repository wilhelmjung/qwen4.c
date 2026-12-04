#include "model.hpp"

#include <sstream>
#include <stdexcept>

namespace qwen4 {
namespace {

std::string shape_str(const std::vector<int64_t>& shape) {
    std::ostringstream os;
    os << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) os << ", ";
        os << shape[i];
    }
    os << ']';
    return os.str();
}

}  // namespace

struct Engine::Impl {
    TextConfig cfg;
    EngineOptions opts;
    WeightIndex index;
    std::vector<std::string> problems;
    size_t loaded_tensors = 0;
    size_t loaded_bytes = 0;

    Impl(const std::filesystem::path& dir, EngineOptions o)
        : cfg(load_text_config(dir)), opts(o), index(dir) {
        validate();
    }

    void expect(const std::string& name, const std::vector<int64_t>& shape) {
        const TensorInfo* info = index.find(name);
        if (info == nullptr) {
            problems.push_back("missing: " + name);
            return;
        }
        if (opts.validate_shapes && info->shape != shape) {
            problems.push_back("shape mismatch: " + name + " got " + shape_str(info->shape) +
                               " want " + shape_str(shape));
            return;
        }
        ++loaded_tensors;
        loaded_bytes += info->nbytes();
    }

    void validate() {
        const int64_t H = cfg.hidden_size;
        const int64_t HC = cfg.hc_hidden_size();
        const int64_t V = cfg.vocab_size;

        expect("model.language_model.embed_tokens.weight", {V, H});
        expect("lm_head.weight", {V, H});
        expect("model.language_model.hyper_connection_mixer.hc_norm.weight", {HC});
        expect("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
               {cfg.hc_lowrank, HC});
        expect("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
               {HC, cfg.hc_lowrank});

        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
                const std::string q = p + hc;
                expect(q + "hc_norm.weight", {HC});
                expect(q + "input_mix_weight_down.weight", {cfg.hc_lowrank, HC});
                expect(q + "input_mix_weight_up.weight", {HC, cfg.hc_lowrank});
                expect(q + "block_inject_weight.weight", {cfg.hc_count, HC});
            }

            // MoE
            expect(p + "mlp.gate.weight", {cfg.num_experts, H});
            expect(p + "mlp.experts.gate_up_proj",
                   {cfg.num_experts, 2 * cfg.moe_intermediate_size, H});
            expect(p + "mlp.experts.down_proj",
                   {cfg.num_experts, H, cfg.moe_intermediate_size});
            expect(p + "mlp.shared_expert.gate_proj.weight",
                   {cfg.shared_expert_intermediate_size, H});
            expect(p + "mlp.shared_expert.up_proj.weight",
                   {cfg.shared_expert_intermediate_size, H});
            expect(p + "mlp.shared_expert.down_proj.weight",
                   {H, cfg.shared_expert_intermediate_size});
            expect(p + "mlp.shared_expert_gate.weight", {1, H});

            if (cfg.is_linear_layer(l)) {
                expect(p + "linear_attn.in_proj_qkv.weight", {cfg.linear_conv_dim(), H});
                expect(p + "linear_attn.in_proj_z.weight", {cfg.linear_value_dim(), H});
                expect(p + "linear_attn.in_proj_b.weight", {cfg.linear_num_value_heads, H});
                expect(p + "linear_attn.in_proj_a.weight", {cfg.linear_num_value_heads, H});
                expect(p + "linear_attn.conv1d.weight",
                       {cfg.linear_conv_dim(), 1, cfg.linear_conv_kernel_dim});
                expect(p + "linear_attn.A_log", {cfg.linear_num_value_heads});
                expect(p + "linear_attn.dt_bias", {cfg.linear_num_value_heads});
                expect(p + "linear_attn.norm.weight", {cfg.linear_value_head_dim});
                expect(p + "linear_attn.out_proj.weight", {H, cfg.linear_value_dim()});
            } else {
                const int64_t qdim = cfg.num_attention_heads * cfg.head_dim;
                const int64_t kvdim = cfg.num_key_value_heads * cfg.head_dim;
                expect(p + "self_attn.q_proj.weight", {2 * qdim, H});
                expect(p + "self_attn.k_proj.weight", {kvdim, H});
                expect(p + "self_attn.v_proj.weight", {kvdim, H});
                expect(p + "self_attn.o_proj.weight", {H, qdim});
                expect(p + "self_attn.q_norm.weight", {cfg.head_dim});
                expect(p + "self_attn.k_norm.weight", {cfg.head_dim});
                expect(p + "self_attn.indexer.index_qk_proj.weight",
                       {(cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, H});
                expect(p + "self_attn.indexer.q_layernorm.weight", {cfg.indexer_head_dim});
                expect(p + "self_attn.indexer.k_layernorm.weight", {cfg.indexer_head_dim});
            }

            if (opts.load_ple && cfg.is_ple_layer(l)) {
                const std::string q = p + "ple.";
                expect(q + "key_proj.weight", {HC, cfg.ple_embed_dim});
                expect(q + "value_proj.weight", {H, cfg.ple_embed_dim});
                expect(q + "norm_key.weight", {HC});
                expect(q + "norm_query.weight", {HC});
                expect(q + "norm_conv.weight", {HC});
                expect(q + "conv1d.weight", {HC, 1, cfg.ple_conv_kernel_size});
                expect(q + "ple_embedding.layer_multipliers", {cfg.ngram_size});
                expect(q + "ple_embedding.ngram_heads_offsets", {cfg.ngram_heads()});
                expect(q + "ple_embedding.ngram_heads_vocab_sizes", {cfg.ngram_heads()});
                for (int64_t s = 0; s < cfg.split_ngram_parts; ++s) {
                    const TensorInfo* info =
                        index.find(q + "ple_embedding.ngram_embedding.shard_" +
                                   std::to_string(s) + ".weight");
                    if (info == nullptr) {
                        problems.push_back("missing: " + q + "ple_embedding.shard_" +
                                           std::to_string(s));
                    } else {
                        ++loaded_tensors;
                        loaded_bytes += info->nbytes();
                    }
                }
            }
        }
    }
};

Engine::Engine(const std::filesystem::path& model_dir, EngineOptions options)
    : impl_(std::make_unique<Impl>(model_dir, options)) {}

Engine::~Engine() = default;

const TextConfig& Engine::config() const { return impl_->cfg; }

std::string Engine::describe() const {
    const auto& c = impl_->cfg;
    std::ostringstream os;
    os << "Qwen4-35B-A3B\n";
    os << "  layers=" << c.num_hidden_layers << " hidden=" << c.hidden_size
       << " hc=" << c.hc_count << " (residual width " << c.hc_hidden_size() << ")\n";
    os << "  attn: q_heads=" << c.num_attention_heads << " kv_heads=" << c.num_key_value_heads
       << " head_dim=" << c.head_dim << " rope_dim=" << c.rotary_dim() << "\n";
    os << "  linear: k_heads=" << c.linear_num_key_heads << " v_heads="
       << c.linear_num_value_heads << " head_dim=" << c.linear_key_head_dim
       << " conv=" << c.linear_conv_kernel_dim << "\n";
    os << "  moe: experts=" << c.num_experts << " top_k=" << c.num_experts_per_tok
       << " inter=" << c.moe_intermediate_size << " shared="
       << c.shared_expert_intermediate_size << "\n";
    os << "  qsa: indexer_heads=" << c.indexer_n_heads << " budget=" << c.indexer_budget
       << " compress=" << c.indexer_compress_ratio << "\n";
    os << "  ple: layers=";
    for (size_t i = 0; i < c.ple_layer_ids.size(); ++i) {
        if (i) os << ',';
        os << c.ple_layer_ids[i];
    }
    os << " ngram=" << c.ngram_size << " heads=" << c.ngram_heads()
       << " head_dim=" << c.ngram_head_dim() << " shards=" << c.split_ngram_parts << "\n";
    os << "  files=" << impl_->index.num_files() << " tensors=" << impl_->index.num_tensors()
       << " total=" << (impl_->index.total_bytes() >> 20) << " MiB\n";
    os << "  loaded=" << impl_->loaded_tensors << " tensors, "
       << (impl_->loaded_bytes >> 20) << " MiB\n";
    if (impl_->problems.empty()) {
        os << "  validation: OK\n";
    } else {
        os << "  validation: " << impl_->problems.size() << " problem(s)\n";
        for (const auto& p : impl_->problems) os << "    - " << p << "\n";
    }
    return os.str();
}

std::vector<Result> Engine::generate(const std::vector<Request>&) const {
    throw std::runtime_error(
        "forward pass not implemented yet: M0 scaffold only loads and validates weights");
}

}  // namespace qwen4
