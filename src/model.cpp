// Qwen4-35B-A3B 前向集成：权重加载 + 40 层 DecoderLayer + 贪心生成。
//
// 数值约定（与 transformers 的 modeling_qwen4_moe.py 对齐）：
//   * 权重按 [out, in] 存放，线性层 y = x @ W^T。
//   * 激活保持 bf16，算子内部升 fp32 再转回（见 ops.hpp）。
//   * Qwen4MoeTextRMSNorm 的权重在 checkpoint 里是零初始化，前向用 (1 + w)；
//     加载时对这类 norm 预加 1 并转 fp32（见 load(..., plus_one=true)）。
//   * PLE 的 n-gram 哈希使用 checkpoint 里的 layer_multipliers / offsets /
//     vocab_sizes buffer，而不是 ops 里按 seed 推导的近似表。
//   * ops::gated_deltanet_recurrent 缺少 reference 的 q /= sqrt(Dk) 缩放，
//     由于 q 只影响输出不影响状态，这里在输出上补偿。
//   * T <= indexer_budget 时 QSA indexer 会选中全部因果 token，等价于全因果
//     注意力，因此小 T 直接走全因果；长上下文 indexer 见 TODO。
#include "model.hpp"

#include <torch/torch.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops.hpp"

namespace qwen4 {
namespace {

using torch::Tensor;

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

torch::ScalarType scalar_type(DType dt) {
    switch (dt) {
        case DType::F32: return torch::kFloat32;
        case DType::F16: return torch::kFloat16;
        case DType::BF16: return torch::kBFloat16;
        case DType::I64: return torch::kInt64;
        case DType::I32: return torch::kInt32;
        case DType::I16: return torch::kInt16;
        case DType::I8: return torch::kInt8;
        case DType::U8: return torch::kUInt8;
        case DType::BOOL: return torch::kBool;
        default: throw std::runtime_error("unsupported dtype");
    }
}

torch::Device parse_device(const std::string& s) {
    if (s == "cpu") return torch::Device(torch::kCPU);
    if (s.rfind("cuda", 0) == 0) {
        int idx = 0;
        const auto pos = s.find(':');
        if (pos != std::string::npos) idx = std::stoi(s.substr(pos + 1));
        TORCH_CHECK(torch::cuda::is_available(), "device=cuda 但当前环境没有可用 CUDA");
        return torch::Device(torch::kCUDA, idx);
    }
    throw std::runtime_error("unknown device: " + s + " (支持 cpu | cuda | cuda:N)");
}

// y = x @ W^T，W: [out, in]
Tensor linear_fwd(const Tensor& x, const Tensor& w) { return torch::matmul(x, w.t()); }

// 因果 depthwise conv1d + 可选 silu。
//   x: [B, T, C]，w: [C, 1, K]
// 与 reference 的 causal_conv1d_fn 一致：左填充 (K-1)*dilation，取前 T 个输出。
Tensor causal_conv1d(const Tensor& x, const Tensor& w, int64_t dilation, bool silu) {
    const int64_t K = w.size(2);
    const int64_t pad = (K - 1) * dilation;
    const int64_t C = x.size(-1);
    auto xt = x.transpose(1, 2).to(torch::kFloat32);  // [B, C, T]
    auto wt = w.to(torch::kFloat32);                  // [C, 1, K]
    auto y = torch::conv1d(xt, wt, std::nullopt, {1}, {pad}, {dilation}, C);
    y = y.narrow(2, 0, x.size(1));
    if (silu) y = y * torch::sigmoid(y);
    return y.transpose(1, 2).to(x.scalar_type());
}

// 部分 RoPE（rotary_dim 维），q: [B, Hq, T, D]，k: [B, Hk, T, D]。
// 文本场景下 M-RoPE 的三个 grid 位置相同，退化为标准 RoPE。
void apply_rope(Tensor& q, Tensor& k, int64_t rotary_dim, double theta, const Tensor& positions) {
    const int64_t half = rotary_dim / 2;
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto inv_freq =
        1.0 / torch::pow(theta, torch::arange(0, rotary_dim, 2, f32) / static_cast<double>(rotary_dim));
    auto freqs = positions.to(torch::kFloat32).unsqueeze(-1) * inv_freq.unsqueeze(0);  // [T, half]
    auto cos = torch::cat({freqs.cos(), freqs.cos()}, -1).to(q.scalar_type());        // [T, rotary_dim]
    auto sin = torch::cat({freqs.sin(), freqs.sin()}, -1).to(q.scalar_type());
    auto cos4 = cos.unsqueeze(0).unsqueeze(0);  // [1, 1, T, rotary_dim]
    auto sin4 = sin.unsqueeze(0).unsqueeze(0);
    auto rot = [&](Tensor& t) {
        auto rope = t.narrow(-1, 0, rotary_dim);
        auto nope = t.narrow(-1, rotary_dim, t.size(-1) - rotary_dim);
        auto x1 = rope.narrow(-1, 0, half);
        auto x2 = rope.narrow(-1, half, half);
        auto rotated = torch::cat({-x2, x1}, -1);
        auto out = rope * cos4 + rotated * sin4;
        t = torch::cat({out, nope}, -1);
    };
    rot(q);
    rot(k);
}

std::vector<int64_t> to_int64_vec(const Tensor& t) {
    auto c = t.to(torch::kCPU).to(torch::kInt64).contiguous();
    std::vector<int64_t> out(static_cast<size_t>(c.numel()));
    if (!out.empty()) std::memcpy(out.data(), c.data_ptr<int64_t>(), out.size() * sizeof(int64_t));
    return out;
}

// 调试：QWEN4_DUMP_DIR 设置时把中间张量落盘（name.f32 + name.shape）。
void debug_dump(const std::string& name, const Tensor& t) {
    const char* dir = std::getenv("QWEN4_DUMP_DIR");
    if (dir == nullptr || *dir == '\0') return;
    auto c = t.to(torch::kCPU).to(torch::kFloat32).contiguous();
    const std::string base = std::string(dir) + "/" + name;
    {
        std::ofstream out(base + ".f32", std::ios::binary);
        out.write(reinterpret_cast<const char*>(c.data_ptr<float>()),
                  static_cast<std::streamsize>(c.numel() * sizeof(float)));
    }
    {
        std::ofstream out(base + ".shape");
        for (int64_t d : c.sizes()) out << d << ' ';
        out << '\n';
    }
}

void debug_dump_i64(const std::string& name, const Tensor& t) {
    const char* dir = std::getenv("QWEN4_DUMP_DIR");
    if (dir == nullptr || *dir == '\0') return;
    auto c = t.to(torch::kCPU).to(torch::kInt64).contiguous();
    const std::string base = std::string(dir) + "/" + name;
    {
        std::ofstream out(base + ".i64", std::ios::binary);
        out.write(reinterpret_cast<const char*>(c.data_ptr<int64_t>()),
                  static_cast<std::streamsize>(c.numel() * sizeof(int64_t)));
    }
    {
        std::ofstream out(base + ".shape");
        for (int64_t d : c.sizes()) out << d << ' ';
        out << '\n';
    }
}

int64_t read_eos_token_id(const std::filesystem::path& dir) {    std::ifstream in(dir / "config.json");
    if (!in) return -1;
    nlohmann::json root;
    try {
        in >> root;
    } catch (...) {
        return -1;
    }
    const nlohmann::json* t = &root;
    if (root.contains("text_config")) t = &root["text_config"];
    auto it = t->find("eos_token_id");
    if (it == t->end() || it->is_null()) return -1;
    if (it->is_array()) {
        if (it->empty()) return -1;
        return (*it)[0].get<int64_t>();
    }
    return it->get<int64_t>();
}

// ---------------------------------------------------------------------------
// 权重结构
// ---------------------------------------------------------------------------

struct HcWeights {
    Tensor norm;    // [hc*hidden] fp32，已加 1
    Tensor down;    // [lowrank, hc*hidden]
    Tensor up;      // [hc*hidden, lowrank]
    Tensor inject;  // [hc, hc*hidden]；mixer 用零张量占位
};

struct LayerWeights {
    HcWeights attn_hc;
    HcWeights mlp_hc;

    // MoE
    Tensor moe_gate;         // [E, hidden]
    Tensor experts_gate_up;  // [E, 2*inter, hidden]
    Tensor experts_down;     // [E, hidden, inter]
    Tensor shared_gate;      // [inter, hidden]
    Tensor shared_up;        // [inter, hidden]
    Tensor shared_down;      // [hidden, inter]
    Tensor shared_expert_gate;  // [1, hidden]

    bool is_linear = true;
    // Gated DeltaNet
    Tensor in_proj_qkv, in_proj_z, in_proj_b, in_proj_a;
    Tensor conv1d;   // [conv_dim, 1, K]
    Tensor A_log;    // [Hv]
    Tensor dt_bias;  // [Hv]
    Tensor gdn_norm; // [Dv]
    Tensor out_proj; // [hidden, Hv*Dv]
    // QSA
    Tensor q_proj, k_proj, v_proj, o_proj;
    Tensor q_norm, k_norm;  // [head_dim] fp32，已加 1
    Tensor indexer_qk, indexer_q_norm, indexer_k_norm;

    // PLE（仅 layer 2，1-indexed）
    bool has_ple = false;
    Tensor ple_key_proj, ple_value_proj;
    Tensor ple_norm_key, ple_norm_query, ple_norm_conv;  // fp32，已加 1
    Tensor ple_conv1d;                                   // [hc*hidden, 1, K]
    std::vector<Tensor> ple_shards;                      // 128 × [rows, head_dim]，常驻 CPU
};

struct Weights {
    Tensor embed;    // [V, hidden]
    Tensor lm_head;  // [V, hidden]
    HcWeights mixer;
    std::vector<LayerWeights> layers;
};

struct PleMeta {
    int64_t ngram_size = 3;
    int64_t heads_per_ngram = 8;
    int64_t ngram_heads = 16;
    int64_t head_dim = 128;
    int64_t eos = -1;
    int64_t rows_per_shard = 0;
    std::vector<int64_t> mult;         // [ngram_size]
    std::vector<int64_t> offsets;      // [ngram_heads]
    std::vector<int64_t> vocab_sizes;  // [ngram_heads]
};

}  // namespace

// ---------------------------------------------------------------------------
// Engine::Impl
// ---------------------------------------------------------------------------

struct Engine::Impl {
    TextConfig cfg;
    EngineOptions opts;
    WeightIndex index;  // 必须比 w 先声明：w 里的 Tensor 是 mmap 上的 view
    std::vector<std::string> problems;
    size_t index_tensors = 0;
    size_t index_bytes = 0;

    torch::Device device{torch::kCPU};
    int64_t eos_token_id = -1;

    Weights w;
    PleMeta ple;
    int64_t ple_layer = -1;

    bool loaded = false;
    size_t load_tensors = 0;
    size_t load_bytes = 0;
    double load_seconds = 0.0;

    Impl(const std::filesystem::path& dir, EngineOptions o)
        : cfg(load_text_config(dir)), opts(o), index(dir) {
        device = parse_device(opts.device);
        eos_token_id = read_eos_token_id(dir);
        validate();
    }

    // ---- 权重索引校验（不读数据，--inspect 用） ----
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
        ++index_tensors;
        index_bytes += info->nbytes();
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
                        ++index_tensors;
                        index_bytes += info->nbytes();
                    }
                }
            }
        }
    }

    // ---- 权重加载 ----
    struct Loader {
        const WeightIndex& index;
        torch::Device device;
        size_t tensors = 0;
        size_t bytes = 0;

        Tensor load_cpu(const std::string& name) {
            const TensorInfo* info = index.find(name);
            TORCH_CHECK(info != nullptr, "missing tensor: ", name);
            auto options = torch::TensorOptions().dtype(scalar_type(info->dtype));
            Tensor t = torch::from_blob(const_cast<void*>(index.data(*info)), info->shape, options);
            ++tensors;
            bytes += info->nbytes();
            return t;
        }

        // plus_one: Qwen4MoeTextRMSNorm 的 (1 + w) 约定，转 fp32 保存。
        Tensor load(const std::string& name, bool plus_one = false) {
            Tensor t = load_cpu(name);
            if (plus_one) t = t.to(torch::kFloat32) + 1.0;
            if (device.is_cuda()) t = t.to(device);
            return t;
        }
    };

    HcWeights load_hc(Loader& L, const std::string& p, bool with_inject) {
        HcWeights hc;
        hc.norm = L.load(p + "hc_norm.weight", /*plus_one=*/true);
        hc.down = L.load(p + "input_mix_weight_down.weight");
        hc.up = L.load(p + "input_mix_weight_up.weight");
        if (with_inject) hc.inject = L.load(p + "block_inject_weight.weight");
        return hc;
    }

    void load_layer(Loader& L, int64_t l, LayerWeights& lw) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        lw.attn_hc = load_hc(L, p + "attn_hyper_connection.", true);
        lw.mlp_hc = load_hc(L, p + "mlp_hyper_connection.", true);

        lw.moe_gate = L.load(p + "mlp.gate.weight");
        lw.experts_gate_up = L.load(p + "mlp.experts.gate_up_proj");
        lw.experts_down = L.load(p + "mlp.experts.down_proj");
        lw.shared_gate = L.load(p + "mlp.shared_expert.gate_proj.weight");
        lw.shared_up = L.load(p + "mlp.shared_expert.up_proj.weight");
        lw.shared_down = L.load(p + "mlp.shared_expert.down_proj.weight");
        lw.shared_expert_gate = L.load(p + "mlp.shared_expert_gate.weight");

        lw.is_linear = cfg.is_linear_layer(l);
        if (lw.is_linear) {
            lw.in_proj_qkv = L.load(p + "linear_attn.in_proj_qkv.weight");
            lw.in_proj_z = L.load(p + "linear_attn.in_proj_z.weight");
            lw.in_proj_b = L.load(p + "linear_attn.in_proj_b.weight");
            lw.in_proj_a = L.load(p + "linear_attn.in_proj_a.weight");
            lw.conv1d = L.load(p + "linear_attn.conv1d.weight");
            lw.A_log = L.load(p + "linear_attn.A_log");
            lw.dt_bias = L.load(p + "linear_attn.dt_bias");
            lw.gdn_norm = L.load(p + "linear_attn.norm.weight");
            lw.out_proj = L.load(p + "linear_attn.out_proj.weight");
        } else {
            lw.q_proj = L.load(p + "self_attn.q_proj.weight");
            lw.k_proj = L.load(p + "self_attn.k_proj.weight");
            lw.v_proj = L.load(p + "self_attn.v_proj.weight");
            lw.o_proj = L.load(p + "self_attn.o_proj.weight");
            lw.q_norm = L.load(p + "self_attn.q_norm.weight", /*plus_one=*/true);
            lw.k_norm = L.load(p + "self_attn.k_norm.weight", /*plus_one=*/true);
            lw.indexer_qk = L.load(p + "self_attn.indexer.index_qk_proj.weight");
            lw.indexer_q_norm = L.load(p + "self_attn.indexer.q_layernorm.weight", true);
            lw.indexer_k_norm = L.load(p + "self_attn.indexer.k_layernorm.weight", true);
        }

        if (opts.load_ple && cfg.is_ple_layer(l)) {
            lw.has_ple = true;
            ple_layer = l;
            const std::string q = p + "ple.";
            lw.ple_key_proj = L.load(q + "key_proj.weight");
            lw.ple_value_proj = L.load(q + "value_proj.weight");
            lw.ple_norm_key = L.load(q + "norm_key.weight", true);
            lw.ple_norm_query = L.load(q + "norm_query.weight", true);
            lw.ple_norm_conv = L.load(q + "norm_conv.weight", true);
            lw.ple_conv1d = L.load(q + "conv1d.weight");
            lw.ple_shards.reserve(static_cast<size_t>(cfg.split_ngram_parts));
            for (int64_t s = 0; s < cfg.split_ngram_parts; ++s) {
                lw.ple_shards.push_back(L.load_cpu(
                    q + "ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight"));
            }
        }
    }

    void load_ple_meta(Loader& L) {
        if (ple_layer < 0) return;
        const std::string q =
            "model.language_model.layers." + std::to_string(ple_layer) + ".ple.";
        ple.ngram_size = cfg.ngram_size;
        ple.heads_per_ngram = cfg.heads_per_ngram;
        ple.ngram_heads = cfg.ngram_heads();
        ple.head_dim = cfg.ngram_head_dim();
        ple.eos = eos_token_id;
        ple.mult = to_int64_vec(L.load_cpu(q + "ple_embedding.layer_multipliers"));
        ple.offsets = to_int64_vec(L.load_cpu(q + "ple_embedding.ngram_heads_offsets"));
        ple.vocab_sizes = to_int64_vec(L.load_cpu(q + "ple_embedding.ngram_heads_vocab_sizes"));
        ple.rows_per_shard = w.layers[static_cast<size_t>(ple_layer)].ple_shards[0].size(0);
        TORCH_CHECK(static_cast<int64_t>(ple.mult.size()) == ple.ngram_size,
                    "PLE layer_multipliers 长度不符");
        TORCH_CHECK(static_cast<int64_t>(ple.offsets.size()) == ple.ngram_heads,
                    "PLE ngram_heads_offsets 长度不符");
        TORCH_CHECK(static_cast<int64_t>(ple.vocab_sizes.size()) == ple.ngram_heads,
                    "PLE ngram_heads_vocab_sizes 长度不符");
    }

    void load_weights() {
        if (loaded) return;
        const auto t0 = std::chrono::steady_clock::now();
        Loader L{index, device};

        w.embed = L.load("model.language_model.embed_tokens.weight");
        w.lm_head = L.load("lm_head.weight");
        w.mixer = load_hc(L, "model.language_model.hyper_connection_mixer.", false);
        // mixer 没有 block_inject_weight；ops::hyper_connection 需要占位，用零张量。
        w.mixer.inject = torch::zeros(
            {cfg.hc_count, cfg.hc_hidden_size()},
            torch::TensorOptions().dtype(torch::kBFloat16).device(device));

        w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            load_layer(L, l, w.layers[static_cast<size_t>(l)]);
        }
        load_ple_meta(L);

        load_tensors = L.tensors;
        load_bytes = L.bytes;
        load_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        loaded = true;
    }

    // ---- PLE n-gram id ----
    // 复刻 reference 的 _shift_right_ignore_eos + layer_multipliers 哈希。
    // 返回 [1, T, ngram_heads] int64（CPU）。
    Tensor compute_ngram_ids(const std::vector<int64_t>& ids) const {
        const int64_t T = static_cast<int64_t>(ids.size());
        const int64_t ctx = ple.ngram_size - 1;
        const int64_t L = ctx + T;
        std::vector<int64_t> hist(static_cast<size_t>(L));
        for (int64_t i = 0; i < ctx; ++i) hist[static_cast<size_t>(i)] = ple.eos;
        for (int64_t i = 0; i < T; ++i) hist[static_cast<size_t>(ctx + i)] = ids[static_cast<size_t>(i)];

        // previous_eos_inclusive = cummax(eos_positions)
        std::vector<int64_t> cummax(static_cast<size_t>(L), -1);
        int64_t cur = -1;
        for (int64_t p = 0; p < L; ++p) {
            if (hist[static_cast<size_t>(p)] == ple.eos) cur = p;
            cummax[static_cast<size_t>(p)] = cur;
        }

        // shifted[s][t]：右移 s 位，段首/越界用 eos 填充
        std::vector<std::vector<int64_t>> shifted(
            static_cast<size_t>(ple.ngram_size), std::vector<int64_t>(static_cast<size_t>(T)));
        for (int64_t s = 0; s < ple.ngram_size; ++s) {
            for (int64_t p = ctx; p < L; ++p) {
                const int64_t prev_eos = (p == 0) ? -1 : cummax[static_cast<size_t>(p - 1)];
                const int64_t seg_start = prev_eos + 1;
                const int64_t pos_in_seg = p - seg_start;
                const int64_t src = p - s;
                const bool valid = (pos_in_seg >= s) && (src >= 0);
                shifted[static_cast<size_t>(s)][static_cast<size_t>(p - ctx)] =
                    valid ? hist[static_cast<size_t>(std::max<int64_t>(src, 0))] : ple.eos;
            }
        }

        const int64_t orders = ple.ngram_size - 1;
        std::vector<int64_t> out(static_cast<size_t>(T * ple.ngram_heads));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t o = 0; o < orders; ++o) {
                const int64_t n = o + 2;
                uint64_t mixed = static_cast<uint64_t>(shifted[0][static_cast<size_t>(t)]) *
                                 static_cast<uint64_t>(ple.mult[0]);
                for (int64_t pos = 1; pos < n; ++pos) {
                    mixed ^= static_cast<uint64_t>(shifted[static_cast<size_t>(pos)][static_cast<size_t>(t)]) *
                             static_cast<uint64_t>(ple.mult[static_cast<size_t>(pos)]);
                }
                const int64_t v = static_cast<int64_t>(mixed);
                for (int64_t j = 0; j < ple.heads_per_ngram; ++j) {
                    const int64_t h = o * ple.heads_per_ngram + j;
                    const int64_t p = ple.vocab_sizes[static_cast<size_t>(h)];
                    int64_t r = v % p;
                    if (r < 0) r += p;
                    out[static_cast<size_t>(t * ple.ngram_heads + h)] =
                        r + ple.offsets[static_cast<size_t>(h)];
                }
            }
        }
        return torch::from_blob(out.data(), {1, T, ple.ngram_heads},
                                torch::TensorOptions().dtype(torch::kInt64))
            .clone();
    }

    // ---- PLE 前向 ----
    Tensor ple_forward(const LayerWeights& lw, const Tensor& h, const std::vector<int64_t>& ids) {
        const int64_t B = h.size(0), T = h.size(1);
        const int64_t hidden = cfg.hidden_size, hc = cfg.hc_count;
        auto nids = compute_ngram_ids(ids);  // [1, T, ngram_heads] int64 CPU
        debug_dump_i64("ngram_ids", nids);
        auto emb = ops::ple_embedding_gather(nids, lw.ple_shards, ple.rows_per_shard);
        emb = emb.to(h.device());  // [1, T, ple_embed_dim]

        auto key = ops::rms_norm_grouped(linear_fwd(emb, lw.ple_key_proj), lw.ple_norm_key,
                                         hidden, cfg.rms_norm_eps);
        auto value = linear_fwd(emb, lw.ple_value_proj);  // [1, T, hidden]
        auto nq = ops::rms_norm_grouped(h, lw.ple_norm_query, hidden, cfg.rms_norm_eps);

        auto keyv = key.reshape({B, T, hc, hidden});
        auto nqv = nq.reshape({B, T, hc, hidden});
        auto gate = (keyv * nqv).sum(/*dim=*/-1, /*keepdim=*/true) /
                    std::sqrt(static_cast<double>(hidden));
        // reference 的 signed-sqrt 变换
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign();
        auto gated = torch::sigmoid(gate) * value.unsqueeze(-2);  // [B, T, hc, hidden]
        auto gated_flat = gated.reshape({B, T, hc * hidden});
        auto gated_normed =
            ops::rms_norm_grouped(gated_flat, lw.ple_norm_conv, hidden, cfg.rms_norm_eps);
        auto conv_out = causal_conv1d(gated_normed, lw.ple_conv1d, cfg.ngram_size, /*silu=*/true);
        debug_dump("ple_emb", emb);
        debug_dump("ple_gated", gated_flat);
        debug_dump("ple_conv", conv_out);
        return gated_flat + conv_out;
    }

    // ---- Gated DeltaNet ----
    Tensor gdn_forward(const LayerWeights& lw, const Tensor& x) {
        const int64_t B = x.size(0), T = x.size(1);
        const int64_t Hk = cfg.linear_num_key_heads, Hv = cfg.linear_num_value_heads;
        const int64_t Dk = cfg.linear_key_head_dim, Dv = cfg.linear_value_head_dim;

        auto qkv = causal_conv1d(linear_fwd(x, lw.in_proj_qkv), lw.conv1d, /*dilation=*/1,
                                 /*silu=*/true);  // [B, T, conv_dim]
        auto q = qkv.narrow(-1, 0, Hk * Dk).reshape({B, T, Hk, Dk});
        auto k = qkv.narrow(-1, Hk * Dk, Hk * Dk).reshape({B, T, Hk, Dk});
        auto v = qkv.narrow(-1, 2 * Hk * Dk, Hv * Dv).reshape({B, T, Hv, Dv});
        auto z = linear_fwd(x, lw.in_proj_z).reshape({B, T, Hv, Dv});
        auto b = torch::sigmoid(linear_fwd(x, lw.in_proj_b));  // [B, T, Hv]
        auto a = linear_fwd(x, lw.in_proj_a);                  // [B, T, Hv]
        auto g = -torch::exp(lw.A_log.to(torch::kFloat32)) *
                 torch::softplus(a.to(torch::kFloat32) + lw.dt_bias.to(torch::kFloat32));

        auto state = torch::zeros({B, Hv, Dk, Dv},
                                  torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
        auto res = ops::gated_deltanet_recurrent(q, k, v, g, b, state);
        // 补偿 reference 的 q /= sqrt(Dk)（q 只影响输出，不影响状态）。
        auto o = (res.o.to(torch::kFloat32) * (1.0 / std::sqrt(static_cast<double>(Dk))))
                     .to(x.scalar_type());
        // GDN 的输出门是 sigmoid（config.output_gate_type="sigmoid"），不是 silu；
        // ops::rms_norm_gated 固定用 silu，这里用 rms_norm + sigmoid 组合。
        auto normed = ops::rms_norm(o, lw.gdn_norm, cfg.rms_norm_eps);
        o = (normed.to(torch::kFloat32) * torch::sigmoid(z.to(torch::kFloat32)))
                .to(x.scalar_type());
        return linear_fwd(o.reshape({B, T, Hv * Dv}), lw.out_proj);
    }

    // ---- QSA ----
    Tensor qsa_forward(const LayerWeights& lw, const Tensor& x, const Tensor& positions) {
        const int64_t B = x.size(0), T = x.size(1);
        const int64_t Hq = cfg.num_attention_heads, Hk = cfg.num_key_value_heads, D = cfg.head_dim;

        auto qg = linear_fwd(x, lw.q_proj).view({B, T, Hq, 2, D});
        auto q = qg.select(3, 0).contiguous();     // [B, T, Hq, D]
        auto gate = qg.select(3, 1).contiguous();  // [B, T, Hq, D]
        q = ops::rms_norm(q, lw.q_norm, cfg.rms_norm_eps);
        auto k = ops::rms_norm(linear_fwd(x, lw.k_proj).view({B, T, Hk, D}), lw.k_norm,
                               cfg.rms_norm_eps);
        auto v = linear_fwd(x, lw.v_proj).view({B, T, Hk, D});

        q = q.transpose(1, 2);  // [B, Hq, T, D]
        k = k.transpose(1, 2);  // [B, Hk, T, D]
        v = v.transpose(1, 2);
        apply_rope(q, k, cfg.rotary_dim(), cfg.rope_theta, positions);

        // TODO(qsa-indexer): T > indexer_budget 时需要 indexer 选 top-k 压缩块。
        // T <= budget 时 indexer 选中全部因果 token，全因果注意力与之等价。
        auto o = ops::qsa_attention(q, k, v, Tensor(),
                                    1.0 / std::sqrt(static_cast<double>(D)));
        o = o * torch::sigmoid(gate.transpose(1, 2));
        o = o.transpose(1, 2).reshape({B, T, Hq * D});
        return linear_fwd(o, lw.o_proj);
    }

    // ---- DecoderLayer ----
    Tensor layer_forward(const LayerWeights& lw, Tensor h, const Tensor& positions,
                         const std::vector<int64_t>& ids) {
        if (lw.has_ple) h = h + ple_forward(lw, h, ids);

        auto hc1 = ops::hyper_connection(h, lw.attn_hc.norm, lw.attn_hc.down, lw.attn_hc.up,
                                         lw.attn_hc.inject, cfg.hc_count, cfg.hidden_size,
                                         cfg.hc_lowrank, cfg.rms_norm_eps);
        auto a = lw.is_linear ? gdn_forward(lw, hc1.mixed) : qsa_forward(lw, hc1.mixed, positions);
        h = h + (a.unsqueeze(-2) * hc1.inj.unsqueeze(-1)).flatten(-2);

        auto hc2 = ops::hyper_connection(h, lw.mlp_hc.norm, lw.mlp_hc.down, lw.mlp_hc.up,
                                         lw.mlp_hc.inject, cfg.hc_count, cfg.hidden_size,
                                         cfg.hc_lowrank, cfg.rms_norm_eps);
        auto m = ops::moe_forward(hc2.mixed, lw.moe_gate, lw.experts_gate_up, lw.experts_down,
                                  lw.shared_gate, lw.shared_up, lw.shared_down,
                                  lw.shared_expert_gate, cfg.num_experts, cfg.num_experts_per_tok,
                                  cfg.moe_intermediate_size, cfg.hidden_size, cfg.norm_topk_prob);
        h = h + (m.unsqueeze(-2) * hc2.inj.unsqueeze(-1)).flatten(-2);
        return h;
    }

    // ---- 全前向：返回 [1, T, vocab] logits ----
    Tensor forward(const std::vector<int64_t>& ids) {
        torch::NoGradGuard guard;
        const int64_t T = static_cast<int64_t>(ids.size());
        TORCH_CHECK(T > 0, "forward: 空输入");
        auto idt = torch::from_blob(const_cast<int64_t*>(ids.data()), {T},
                                    torch::TensorOptions().dtype(torch::kLong))
                       .clone()
                       .to(device);
        auto h = w.embed.index_select(0, idt).reshape({1, T, cfg.hidden_size});
        h = h.repeat({1, 1, cfg.hc_count});  // [1, T, hc*hidden]
        debug_dump("emb", h);

        auto positions = torch::arange(T, torch::TensorOptions().dtype(torch::kLong).device(device));
        for (int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            h = layer_forward(w.layers[static_cast<size_t>(l)], h, positions, ids);
            debug_dump("layer_" + std::to_string(l), h);
        }

        auto mixer = ops::hyper_connection(h, w.mixer.norm, w.mixer.down, w.mixer.up,
                                           w.mixer.inject, cfg.hc_count, cfg.hidden_size,
                                           cfg.hc_lowrank, cfg.rms_norm_eps);
        debug_dump("mixer", mixer.mixed);
        return linear_fwd(mixer.mixed, w.lm_head);  // [1, T, vocab]
    }
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

Engine::Engine(const std::filesystem::path& model_dir, EngineOptions options)
    : impl_(std::make_unique<Impl>(model_dir, options)) {}

Engine::~Engine() = default;

const TextConfig& Engine::config() const { return impl_->cfg; }

void Engine::load_weights() { impl_->load_weights(); }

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
    os << "  index-check=" << impl_->index_tensors << " tensors, "
       << (impl_->index_bytes >> 20) << " MiB\n";
    os << "  device=" << impl_->opts.device << " eos=" << impl_->eos_token_id << "\n";
    if (impl_->loaded) {
        os << "  loaded=" << impl_->load_tensors << " tensors, "
           << (impl_->load_bytes >> 20) << " MiB in " << impl_->load_seconds << "s\n";
    } else {
        os << "  loaded=no (weights are loaded lazily on first generate)\n";
    }
    if (impl_->problems.empty()) {
        os << "  validation: OK\n";
    } else {
        os << "  validation: " << impl_->problems.size() << " problem(s)\n";
        for (const auto& p : impl_->problems) os << "    - " << p << "\n";
    }
    return os.str();
}

std::vector<Result> Engine::generate(const std::vector<Request>& requests) {
    impl_->load_weights();
    std::vector<Result> out;
    out.reserve(requests.size());
    for (const auto& r : requests) {
        TORCH_CHECK(!r.prompt.empty(), "generate: prompt 不能为空");
        Result res;
        std::vector<int64_t> ids = r.prompt;
        auto logits = impl_->forward(ids);  // [1, T, vocab]

        if (r.want_logits) {
            auto last = logits.select(1, logits.size(1) - 1)
                            .to(torch::kFloat32)
                            .to(torch::kCPU)
                            .contiguous();
            res.logits.assign(last.data_ptr<float>(),
                              last.data_ptr<float>() + last.numel());
        }

        for (int64_t i = 0; i < r.max_new_tokens; ++i) {
            const int64_t next =
                logits.select(1, logits.size(1) - 1).argmax(/*dim=*/-1).item<int64_t>();
            res.tokens.push_back(next);
            if (!r.ignore_eos && impl_->eos_token_id >= 0 && next == impl_->eos_token_id) {
                res.finish_reason = "stop";
                break;
            }
            if (i + 1 < r.max_new_tokens) {
                ids.push_back(next);
                logits = impl_->forward(ids);
            }
        }
        if (res.finish_reason.empty()) res.finish_reason = "length";
        out.push_back(std::move(res));
    }
    return out;
}

}  // namespace qwen4
