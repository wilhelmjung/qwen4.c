// Qwen4 QSA indexer 与稀疏注意力（头文件见 qsa_indexer.hpp）。
//
// 性能相关的取舍：
//   * 打分用 bf16 matmul（fp32 累加）而不是参考实现的 fp32 matmul：q / k 本身就是 bf16，
//     两者的乘积在 fp32 中精确可表示，差异只来自累加顺序与输出舍入到 bf16。
//   * 注意力走 cuDNN fused attention（原生 GQA + 加性 bias）。torch 的 scaled_dot_product_attention
//     在 GQA + mask 时落到 math backend（物化 [B,Hq,M,N]），mem-efficient kernel 不支持
//     Hq != Hk，flash 不支持 mask。
//   * prefill 优先走自定义块稀疏 flash kernel（src/kernels/qsa_sparse.cu，QWEN4_ENABLE_CUDA_KERNELS
//     下编译；QWEN4_QSA_KERNEL=0 关闭）：每个 (tile, kv 头) 一个 block，沿 tile 内 query 选中块的
//     并集做 online-softmax。kernel 不支持的形状 / 并集超限时回退到下面的 cuDNN 路径。
//   * cuDNN 回退路径按组处理：组内每 tile 个连续 query 取选中块的并集，把并集的 K/V gather 成
//     紧凑张量 [ntile, Hk, |U|*4, D] 后一次 cuDNN 调用；逐 query 的可见性用 bias 表达。
//     cuDNN 的开销正比于 query × 并集长度，所以 tile 越小并集越接近单 query 的 budget，
//     但 kernel 调用与 gather 的次数越多（默认 tile=64，组=2048）。
#include "qsa_indexer.hpp"

#include <ATen/ops/_scaled_dot_product_cudnn_attention.h>

#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "ops.hpp"

#if defined(QWEN4_ENABLE_CUDA_KERNELS)
#include "kernels/qsa_sparse.cuh"
#endif

namespace qwen4::qsa {
namespace {

using torch::Tensor;

int64_t round_up(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

int64_t env_int(const char* name, int64_t def) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return def;
    const long long v = std::atoll(s);
    return v > 0 ? static_cast<int64_t>(v) : def;
}

// 与 model.cpp 的 apply_rope 同一公式：cos/sin = cat(f, f)，f = pos * inv_freq，转 bf16。
// 位置表按 max_position 缓存（[P, rope_dim] bf16，P = 2^17 时 2×16 MiB），之后每个位置的
// cos/sin 只需一次 index_select，而不是十来个逐元素 kernel（decode 时 launch 开销占主导）。
class RopeTables {
public:
    explicit RopeTables(const IndexerConfig& cfg)
        : cos_(torch::empty({0}, torch::TensorOptions().dtype(torch::kBFloat16))),
          sin_(torch::empty({0}, torch::TensorOptions().dtype(torch::kBFloat16))), cfg_(cfg) {}
    // positions: [...] int64，取值 < max_pos -> {cos, sin} [..., rope_dim] bf16。
    // max_pos 由调用方给出（不做设备同步，可进 CUDA Graph 捕获）。
    std::pair<Tensor, Tensor> get(const Tensor& positions, int64_t max_pos) {
        if (max_pos > cos_.size(0)) {
            device_ = positions.device();
            grow(std::max<int64_t>(max_pos, std::max<int64_t>(cos_.size(0), 1 << 14) * 2));
        }
        auto flat = positions.reshape({-1});
        auto sz = positions.sizes().vec();
        sz.push_back(cfg_.rope_dim);
        return {cos_.index_select(0, flat).view(sz), sin_.index_select(0, flat).view(sz)};
    }

private:
    void grow(int64_t n) {
        const int64_t R = cfg_.rope_dim;
        auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
        auto inv_freq = 1.0 / torch::pow(cfg_.rope_theta,
                                         torch::arange(0, R, 2, f32) / static_cast<double>(R));
        auto pos = torch::arange(n, f32);
        auto freqs = pos.unsqueeze(-1) * inv_freq;  // [n, R/2]
        auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
        cos_ = torch::cat({freqs.cos(), freqs.cos()}, -1).to(bf16).contiguous();
        sin_ = torch::cat({freqs.sin(), freqs.sin()}, -1).to(bf16).contiguous();
    }
    Tensor cos_, sin_;
    IndexerConfig cfg_;
    torch::Device device_{torch::kCPU};
};

// 转最后一维的前 rope_dim 维（rotate_half 约定），其余维不变。
// x: [..., D]，cos/sin: [..., rope_dim]（广播到 x 的前面各维）。
Tensor rope_partial(const Tensor& x, const Tensor& cos, const Tensor& sin, int64_t rope_dim) {
    const int64_t half = rope_dim / 2;
    auto rope = x.narrow(-1, 0, rope_dim);
    auto nope = x.narrow(-1, rope_dim, x.size(-1) - rope_dim);
    auto x1 = rope.narrow(-1, 0, half);
    auto x2 = rope.narrow(-1, half, half);
    auto rotated = torch::cat({-x2, x1}, -1);
    return torch::cat({rope * cos + rotated * sin, nope}, -1);
}

Tensor cudnn_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& bias,
                       double scale) {
    auto r = at::_scaled_dot_product_cudnn_attention(q, k, v, bias, /*compute_log_sumexp=*/false,
                                                     /*dropout_p=*/0.0, /*is_causal=*/false,
                                                     /*return_debug_mask=*/false, scale);
    return std::get<0>(r);
}

}  // namespace

int64_t blocks_capacity(int64_t kv_capacity, const IndexerConfig& cfg) {
    return kv_capacity / cfg.compress;
}

IndexerState alloc_state(const IndexerConfig& cfg, int64_t B, int64_t cap_blocks,
                         const torch::Device& device) {
    TORCH_CHECK(cap_blocks >= 0, "qsa::alloc_state: cap_blocks 不能为负");
    auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    IndexerState st;
    st.blocks = torch::zeros({B, cap_blocks + 1, cfg.head_dim}, bf16);
    st.tail = torch::zeros({B, cfg.compress, cfg.tail_width()}, bf16);
    return st;
}

Tensor indexer_forward(const IndexerConfig& cfg, const IndexerWeights& w, const Tensor& x,
                       const Tensor& positions, const Tensor& seq_lens, IndexerState& st,
                       int64_t n_blocks, int64_t first_seq_len, int64_t score_chunk,
                       int64_t layer_idx) {
    static const bool score_fp32 = std::getenv("QWEN4_QSA_SCORE_FP32") != nullptr;
    static const char* score_stat = std::getenv("QWEN4_QSA_DUMP_STAT");
    const int64_t B = x.size(0), T = x.size(1);
    const int64_t G = cfg.compress, Hd = cfg.head_dim, H = cfg.n_heads, R = cfg.rope_dim;
    const int64_t W = cfg.tail_width();
    TORCH_CHECK(x.dim() == 3, "indexer: x 应为 [B, T, hidden]");
    TORCH_CHECK(st.blocks.dim() == 3 && st.blocks.size(0) == B && st.blocks.size(2) == Hd,
                "indexer: blocks 应为 [", B, ", cap+1, ", Hd, "]，实际 ", st.blocks.sizes());
    TORCH_CHECK(st.tail.dim() == 3 && st.tail.size(0) == B && st.tail.size(1) == G &&
                    st.tail.size(2) == W,
                "indexer: tail 应为 [", B, ", ", G, ", ", W, "]，实际 ", st.tail.sizes());
    const int64_t cap = st.blocks.size(1) - 1;  // 最后一列是垃圾桶
    TORCH_CHECK(n_blocks >= 1 && n_blocks <= cap, "indexer: n_blocks=", n_blocks,
                " 超出容量 ", cap);
    TORCH_CHECK(seq_lens.numel() == B && seq_lens.scalar_type() == torch::kLong,
                "indexer: seq_lens 应为 [B] int64");
    TORCH_CHECK(score_chunk > 0, "indexer: score_chunk 必须为正");
    auto i64 = torch::TensorOptions().dtype(torch::kLong).device(x.device());
    auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(x.device());

    // ---- query：q_layernorm + RoPE（与主注意力同一 positions，转前 R 维）----
    auto qk = torch::matmul(x, w.qk_proj.t());                     // [B, T, (H+1)*Hd]
    auto q = qk.narrow(-1, 0, H * Hd).reshape({B, T, H, Hd});      // [B, T, H, Hd]
    auto k = qk.narrow(-1, H * Hd, Hd);                            // [B, T, Hd]
    q = ops::rms_norm(q, w.q_norm, cfg.eps);
    // 位置表缓存：按 (device, rope_dim, theta) 区分。
    static std::mutex mu;
    static std::map<std::string, RopeTables> tables;
    const std::string key = x.device().str() + ":" + std::to_string(R) + ":" +
                            std::to_string(cfg.rope_theta);
    std::lock_guard<std::mutex> lock(mu);
    auto it = tables.find(key);
    if (it == tables.end()) it = tables.emplace(key, RopeTables(cfg)).first;
    // 位置上界：n_blocks*G <= cpos_max，所以 n_blocks*G + G > 任何 position。
    auto [cos, sin] = it->second.get(positions, n_blocks * G + G);  // [B, T, R] bf16
    q = rope_partial(q, cos.unsqueeze(2), sin.unsqueeze(2), R);    // [B, T, H, Hd]

    // ---- 压缩块：tail + 本块 token 按槽位拼成完整的 4 token 组 ----
    // window[b, s] 对应全局 token past_b*G + s：前 G 个槽是旧 tail（未满的部分为零），
    // 本块第 t 个 token 写到槽 (seq_len_b % G) + t，右侧补零到 G 的整数倍。
    auto states = torch::cat({k, cos, sin}, -1);                    // [B, T, W]
    Tensor window;
    if (T == 1) {
        // decode：直接写 tail 的第 (seq_len % G) 槽，再补一组零凑成 >= 2 组。
        st.tail.scatter_(1, (seq_lens % G).view({B, 1, 1}).expand({B, 1, W}), states);
        window = torch::cat({st.tail, torch::zeros({B, G, W}, bf16)}, 1);
    } else {
        const int64_t Lw = round_up(G + T, G);                     // >= 2 组
        window = torch::zeros({B, Lw, W}, bf16);
        window.narrow(1, 0, G).copy_(st.tail);
        auto slots = (seq_lens % G).view({B, 1, 1}) + torch::arange(T, i64).view({1, T, 1});
        window.scatter_(1, slots.expand({B, T, W}), states);
    }
    const int64_t NG = window.size(1) / G;
    auto groups = window.view({B, NG, G, W});                      // [B, NG, G, W]
    auto past = seq_lens.div(G, "floor");                          // [B] 本块之前的完整块数
    auto n_new = (seq_lens + T).div(G, "floor") - past;            // [B] 本块新凑满的块数

    // mean → k_layernorm → 用块首 token（槽 0）的 cos/sin 做 RoPE
    auto keys = groups.narrow(-1, 0, Hd);                          // [B, NG, G, Hd]
    auto pooled = keys.to(torch::kFloat32).mean(2).to(torch::kBFloat16);  // [B, NG, Hd]
    pooled = ops::rms_norm(pooled, w.k_norm, cfg.eps);
    auto ck = rope_partial(pooled, groups.narrow(-1, Hd, R).select(2, 0),
                           groups.narrow(-1, Hd + R, R).select(2, 0), R);  // [B, NG, Hd]
    // 第 b 行的第 g 组写到块 past_b + g（g < n_new_b），其余写垃圾桶列。
    auto gidx = torch::arange(NG, i64).view({1, NG});
    auto dst = past.view({B, 1}) + gidx;
    dst = torch::where(gidx < n_new.view({B, 1}), dst, torch::full_like(dst, cap));
    st.blocks.scatter_(1, dst.unsqueeze(-1).expand({B, NG, Hd}), ck);
    // 新 tail = groups[b, n_new_b]（本块结束时仍未凑满的那一组）
    auto newtail =
        torch::gather(groups, 1, n_new.view({B, 1, 1, 1}).expand({B, 1, G, W})).squeeze(1);
    st.tail.copy_(newtail);

    // ---- 打分 + 选择（按 query 分块，控制 [tc*H, N] 的显存）----
    const int64_t GB = std::min<int64_t>(cfg.group_budget(), n_blocks);
    auto kb = st.blocks.narrow(1, 0, n_blocks);                    // [B, N, Hd]
    auto kbt = kb.transpose(1, 2);                                 // [B, Hd, N]
    auto cpos = seq_lens.view({B, 1}) + (torch::arange(T, i64).view({1, T}) + 1);  // [B, T]
    auto complete = cpos.div(G, "floor");                          // [B, T] 可见的完整块数
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(Hd));
    auto offs_g = torch::arange(G, i64).view({1, 1, G});
    auto offs_t = torch::arange(G - 1, i64).view({1, 1, G - 1});
    const int64_t pad_tok = cfg.budget - GB * G;
    auto out = torch::empty({B, T, cfg.index_width()}, i64);
    for (int64_t t0 = 0; t0 < T; t0 += score_chunk) {
        const int64_t tc = std::min(score_chunk, T - t0);
        int64_t N = n_blocks;
        if (first_seq_len >= 0) N = std::min(n_blocks, (first_seq_len + t0 + tc) / G);
        auto qc = q.narrow(1, t0, tc);                             // [B, tc, H, Hd]
        auto qc2 = qc.reshape({B, tc * H, Hd});
        auto kn = kbt.narrow(2, 0, N);
        // QWEN4_QSA_SCORE_FP32=1：与 reference 相同的 fp32 打分（A/B 用，慢约 5 倍）。
        Tensor sc;
        if (score_fp32) {
            sc = torch::matmul(qc2.to(torch::kFloat32), kn.to(torch::kFloat32));
        } else {
            sc = torch::matmul(qc2, kn);
            sc.relu_();
        }
        auto s = sc.view({B, tc, H, N});
        if (score_fp32) s = s.relu();
        s = s.sum(2, false, torch::kFloat32) * inv_sqrt;          // [B, tc, N]
        auto comp = complete.narrow(1, t0, tc);
        s.masked_fill_(torch::arange(N, i64).view({1, 1, N}) >= comp.unsqueeze(-1),
                       -std::numeric_limits<double>::infinity());
        auto tk = torch::topk(s, GB, /*dim=*/2, /*largest=*/true, /*sorted=*/score_stat != nullptr);
        auto sel = std::get<1>(tk).masked_fill(
            std::get<0>(tk) == -std::numeric_limits<double>::infinity(), -1);  // [B, tc, GB]
        if (score_stat) {
            // 每行：正分块数、第 GB 名的分数（阈值）、选中块的平均分。
            auto vals = std::get<0>(tk);
            auto stat = torch::stack({(s > 0).sum(2, false, torch::kFloat32),
                                      vals.narrow(2, GB - 1, 1).squeeze(2),
                                      vals.mean(2)}, /*dim=*/2);  // [B, tc, 3]
            auto c = stat.to(torch::kCPU).contiguous();
            std::ofstream out(score_stat + ("/stat_l" + std::to_string(layer_idx) + "_p" +
                                            std::to_string(first_seq_len) + ".f32"),
                              std::ios::binary | std::ios::app);
            out.write(reinterpret_cast<const char*>(c.data_ptr<float>()),
                      static_cast<std::streamsize>(c.numel() * sizeof(float)));
        }
        auto tok = (sel.unsqueeze(-1) * G + offs_g).flatten(-2).clamp_min_(-1);  // [B, tc, GB*G]
        Tensor row = tok;
        if (pad_tok > 0) {
            row = torch::cat({tok, torch::full({B, tc, pad_tok}, -1, i64)}, -1);
        }
        auto tl = comp.unsqueeze(-1) * G + offs_t;                 // [B, tc, G-1]
        tl.masked_fill_(tl >= cpos.narrow(1, t0, tc).unsqueeze(-1), -1);
        out.narrow(1, t0, tc).copy_(torch::cat({row, tl}, -1));
    }
    return out;
}

Tensor sparse_attention_decode(const Tensor& q, const Tensor& kc, const Tensor& vc,
                               const Tensor& idx, double scale) {
    const int64_t B = q.size(0), Hk = kc.size(1), D = q.size(3);
    const int64_t cap = kc.size(2), K = idx.size(2);
    TORCH_CHECK(q.size(2) == 1, "sparse_attention_decode: 需要 q 的 seq 维为 1");
    TORCH_CHECK(idx.dim() == 3 && idx.size(0) == B && idx.size(1) == 1,
                "sparse_attention_decode: idx 应为 [B, 1, K]");
    TORCH_CHECK(q.size(1) % Hk == 0, "sparse_attention_decode: Hq 必须是 Hk 的整数倍");
    const int64_t Kp = round_up(K, 16);  // cuDNN 要求 bias 最后一维按 16 字节对齐
    auto i64 = torch::TensorOptions().dtype(torch::kLong).device(q.device());
    auto idx3 = idx.view({B, K});
    // 补齐的槽指向 token 0，bias 置 -inf 后不参与 softmax。
    auto safe = torch::constant_pad_nd(idx3.clamp_min(0), {0, Kp - K}, 0);  // [B, Kp]
    auto fidx = safe.view({B, 1, Kp}) + torch::arange(B * Hk, i64).view({B, Hk, 1}) * cap;
    auto kg = kc.reshape({B * Hk * cap, D}).index_select(0, fidx.view({-1})).view({B, Hk, Kp, D});
    auto vg = vc.reshape({B * Hk * cap, D}).index_select(0, fidx.view({-1})).view({B, Hk, Kp, D});
    auto valid = torch::constant_pad_nd(idx3.view({B, 1, 1, K}) >= 0, {0, Kp - K}, false);
    auto bias = torch::full({B, 1, 1, Kp}, -std::numeric_limits<double>::infinity(), q.options());
    bias.masked_fill_(valid, 0);
    return cudnn_attention(q, kg, vg, bias, scale);
}

Tensor sparse_attention_prefill(const Tensor& q, const Tensor& kc, const Tensor& vc,
                                const Tensor& idx, double scale, int64_t G, int64_t n_blocks) {
    const int64_t Hq = q.size(1), T = q.size(2), D = q.size(3);
    const int64_t Hk = kc.size(1), cap = kc.size(2), K = idx.size(2);
    TORCH_CHECK(q.size(0) == 1 && idx.size(0) == 1, "sparse_attention_prefill: 只支持 B=1");
    TORCH_CHECK(idx.size(1) == T, "sparse_attention_prefill: idx 的 query 数与 q 不符");
    TORCH_CHECK(Hq % Hk == 0, "sparse_attention_prefill: Hq 必须是 Hk 的整数倍");
    const int64_t tile = std::min<int64_t>(env_int("QWEN4_QSA_TILE", 64), 1024);
    const int64_t group = std::max<int64_t>(env_int("QWEN4_QSA_GROUP", 2048), tile);
    const int64_t NB = n_blocks;
    TORCH_CHECK(NB >= 1 && NB * G <= cap, "sparse_attention_prefill: n_blocks 与 KV 容量不符");
    auto i64 = torch::TensorOptions().dtype(torch::kLong).device(q.device());
    auto bopt = torch::TensorOptions().dtype(torch::kBool).device(q.device());
    const double neg_inf = -std::numeric_limits<double>::infinity();
    auto out = torch::empty_like(q);  // [1, Hq, T, D]
    // QWEN4_QSA_PROFILE=1：分段计时（每段同步，只用于定位）。
    static const bool prof = std::getenv("QWEN4_QSA_PROFILE") != nullptr;
    const bool on_dev = q.device().is_cuda();
    double t_prep = 0, t_gather = 0, t_cud = 0, t_copy = 0;
    auto tick = [&]() {
        if (prof && on_dev) c10::cuda::device_synchronize();
        return std::chrono::steady_clock::now();
    };
    auto add = [](double& acc, auto a, auto b) {
        acc += std::chrono::duration<double, std::milli>(b - a).count();
    };
    // 自定义块稀疏 kernel（默认路径）；返回 false = 形状不支持或某 tile 的并集超限，走下面的 cuDNN 路径。
#if defined(QWEN4_ENABLE_CUDA_KERNELS)
    if (kernels::qsa_sparse_cuda_available()) {
        auto kout = torch::empty_like(q);
        if (kernels::qsa_sparse_prefill_run(q, kc, vc, idx, scale, G, NB, kout)) return kout;
        if (prof) std::fprintf(stderr, "[qsa-profile] sparse kernel declined, fallback to cuDNN\n");
    }
#endif
    auto t_g = tick();
    auto kc_flat = kc.reshape({Hk * cap, D});
    auto vc_flat = vc.reshape({Hk * cap, D});
    auto idx2 = idx.view({T, K});
    auto offs_g = torch::arange(G, i64).view({1, 1, G});
    auto head_off = torch::arange(Hk, i64).view({1, Hk, 1});

    // 两阶段：阶段 1 为全部 tile 建位图并一次取回并集大小（本函数唯一的设备同步）；
    // 阶段 2 逐组处理且不再同步，CPU 得以跑在 GPU 前面排队。
    const int64_t nt_all = (T + tile - 1) / tile;
    auto hitf = torch::zeros({nt_all * (NB + 1)}, bopt);
    auto rows_all = torch::arange(T, i64).div(tile, "floor");       // [T]
    for (int64_t g0 = 0; g0 < T; g0 += group) {
        const int64_t tg = std::min(group, T - g0);
        auto idg = idx2.narrow(0, g0, tg);
        auto valid = idg >= 0;                                        // [tg, K]
        auto blk = idg.clamp_min(0).div(G, "floor");                 // [tg, K]
        // tile 级 bitmap：hit[t, b] = tile t 的任一 query 选中了块 b。无效项被引到垃圾桶列，
        // 真实列只会被写 True，所以 scatter 本身就完成了对 query 的 OR。
        auto flat = rows_all.narrow(0, g0, tg).view({tg, 1}) * (NB + 1) +
                    torch::where(valid, blk, NB);                    // [tg, K]
        hitf.scatter_(0, flat.view({-1}), valid.view({-1}));
    }
    auto hit_all = hitf.view({nt_all, NB + 1}).narrow(1, 0, NB);     // [nt_all, NB]
    auto cnt_all = hit_all.sum(1).to(torch::kCPU);                   // 同步点
    add(t_prep, t_g, tick()); t_g = tick();
    const int64_t* cntp = cnt_all.data_ptr<int64_t>();
    // 块在并集里的排名（按块号升序），与组无关。
    auto rank_all = hit_all.to(i64).cumsum(1) - 1;                   // [nt_all, NB]

    for (int64_t g0 = 0; g0 < T; g0 += group) {
        const int64_t tg = std::min(group, T - g0);
        const int64_t t0t = g0 / tile, nt = (tg + tile - 1) / tile, Tp = nt * tile;
        int64_t umax = 1;
        for (int64_t t = 0; t < nt; ++t) umax = std::max(umax, cntp[t0t + t]);
        // 并集长度量化到 256 块（1024 token）的倍数：cuDNN 按形状缓存执行计划，每个新形状的
        // 实例化要 ~30 ms 主机开销；64K 下这样只有个位数种形状，后续组 / 层全部命中缓存。
        // 实测 64-query tile 的并集 850~1700 块，平均浪费 ~15%。
        const int64_t Up = round_up(umax, 256);
        const int64_t Lp = Up * G;                                    // 并集 token 数（16 的倍数）
        auto hit = hit_all.narrow(0, t0t, nt);                        // [nt, NB]
        auto rank = rank_all.narrow(0, t0t, nt);

        // 补齐到 tile 整数倍的行重复最后一个 query 的索引 / q，输出丢弃。
        auto idp = idx2.narrow(0, g0, tg);
        if (Tp != tg) {
            idp = torch::cat({idp, idp.narrow(0, tg - 1, 1).expand({Tp - tg, K})}, 0).contiguous();
        }
        auto valid = idp >= 0;                                        // [Tp, K]
        auto blk = idp.clamp_min(0).div(G, "floor");                 // [Tp, K]
        auto rows = rows_all.narrow(0, g0, tg) - t0t;                 // 组内局部 tile 号
        if (Tp != tg) rows = torch::cat({rows, rows.narrow(0, tg - 1, 1).expand({Tp - tg})}, 0);

        // 不在并集里的块指向槽 Up（缓冲外，被屏蔽）。
        auto slot = torch::where(hit, rank, Up);                     // [nt, NB]
        auto lst = torch::zeros({nt, Up + 1}, i64);
        lst.scatter_(1, slot, torch::arange(NB, i64).view({1, NB}).expand({nt, NB}));
        auto tokf = (lst.narrow(1, 0, Up).unsqueeze(-1) * G + offs_g).view({nt, Lp});  // [nt, Lp]
        // gather：[nt, Hk, Lp, D]（tile 只是输出的前导维，源下标 = h*cap + token）
        auto fidx = head_off * cap + tokf.view({nt, 1, Lp});         // [nt, Hk, Lp]
        if (prof) { add(t_prep, t_g, tick()); t_g = tick(); }
        auto kg = kc_flat.index_select(0, fidx.view({-1})).view({nt, Hk, Lp, D});
        auto vg = vc_flat.index_select(0, fidx.view({-1})).view({nt, Hk, Lp, D});
        if (prof) { add(t_gather, t_g, tick()); t_g = tick(); }

        // 逐 query 的 token 级可见性：索引 j 在并集缓冲里的位置 = slot[块] * G + 块内偏移。
        auto slotq =
            slot.view({-1}).index_select(0, (rows.view({Tp, 1}) * NB + blk).view({-1})).view({Tp, K});
        auto posu = slotq * G + (idp.clamp_min(0) - blk * G);       // [Tp, K]
        auto tmf = torch::zeros({Tp, Lp + 1}, bopt);
        tmf.scatter_(1, torch::where(valid, posu, Lp), valid);
        auto bias = torch::full({nt, 1, tile, Lp}, neg_inf, q.options());
        bias.masked_fill_(tmf.narrow(1, 0, Lp).view({nt, 1, tile, Lp}), 0);
        if (prof) { add(t_prep, t_g, tick()); t_g = tick(); }

        auto qt = q.narrow(2, g0, tg);                               // [1, Hq, tg, D]
        if (Tp != tg) qt = torch::constant_pad_nd(qt, {0, 0, 0, Tp - tg}, 0);
        // cuDNN 要求 q 连续：[nt, Hq, tile, D]
        auto qv = qt.view({Hq, Tp, D}).view({Hq, nt, tile, D}).permute({1, 0, 2, 3}).contiguous();
        auto o = cudnn_attention(qv, kg, vg, bias, scale);           // [nt, Hq, tile, D]
        if (prof) { add(t_cud, t_g, tick()); t_g = tick(); }
        auto ov = o.permute({1, 0, 2, 3}).reshape({1, Hq, Tp, D});
        out.narrow(2, g0, tg).copy_(ov.narrow(2, 0, tg));
        if (prof) { add(t_copy, t_g, tick()); t_g = tick(); }
    }
    if (prof) {
        std::fprintf(stderr, "[qsa-profile] T=%lld tile=%lld group=%lld prep %.1f gather %.1f cudnn %.1f copy %.1f ms\n",
                     static_cast<long long>(T), static_cast<long long>(tile), static_cast<long long>(group),
                     t_prep, t_gather, t_cud, t_copy);
    }
    return out;
}

}  // namespace qwen4::qsa
