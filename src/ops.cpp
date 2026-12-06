#include "ops.hpp"

#include "moe_grouped.hpp"  // prefill 分组 MoE（padded batched GEMM）

#if defined(QWEN4_ENABLE_MOE_DECODE_KERNEL)
// decode MoE 自定义 kernel；只在链接了 src/kernels/moe_decode.cu 的 target 上启用。
#include "kernels/moe_decode.cuh"
#endif
#if defined(QWEN4_ENABLE_GDN_CHUNK_KERNEL)
// GDN 分块 prefill 的跨 chunk 递推 kernel；只在链接了 src/kernels/gdn_chunk.cu 的 target 上启用。
#include "kernels/gdn_chunk.cuh"
#endif
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
// GDN 分块 prefill 的前置段 kernel（l2norm → u/k_cum/q_dec/k_dec/intra）；链接 gdn_preloop.cu 时启用。
#include "kernels/gdn_preloop.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace qwen4::ops {
namespace {

inline torch::Tensor to_f32(const torch::Tensor& t) { return t.to(torch::kFloat32); }

inline torch::Tensor cast_back(const torch::Tensor& y, const torch::Tensor& like) {
    return y.to(like.scalar_type());
}

inline torch::Tensor silu_act(const torch::Tensor& x) { return x * torch::sigmoid(x); }

// N（token 数）不超过该值时 MoE 走 decode 快路径：只 gather N*top_k 个专家做 bmm，
// 避免 256 次 nonzero 同步和整张专家表的 dtype 转换。批处理 decode（B<=64）也走这里。
inline constexpr int64_t kMoeFastPathMaxTokens = 64;

// splitmix64：PLE n-gram 哈希的乘子来源。
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline bool is_prime(int64_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (int64_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

inline int64_t prev_prime(int64_t n) {
    if (n < 2) return 2;
    while (n > 2 && !is_prime(n)) --n;
    return n;
}

}  // namespace

// ===========================================================================
// 1. RMSNorm
// ===========================================================================
torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight, double eps) {
    // 单 kernel：ATen 内部以 fp32 累加统计量，输出与 x 同 dtype。权重按 x 的 dtype
    // 广播相乘，避免把整张激活转成 fp32 再转回。
    TORCH_CHECK(x.dim() >= 1, "rms_norm: x 至少 1 维");
    return torch::rms_norm(x, {x.size(-1)}, weight.to(x.scalar_type()).reshape({x.size(-1)}), eps);
}

// ===========================================================================
// 2. 分组 RMSNorm
// ===========================================================================
torch::Tensor rms_norm_grouped(const torch::Tensor& x, const torch::Tensor& weight,
                               int64_t group_size, double eps) {
    TORCH_CHECK(x.dim() >= 1, "rms_norm_grouped: x 至少 1 维");
    TORCH_CHECK(group_size > 0, "rms_norm_grouped: group_size 必须为正");
    const int64_t D = x.size(-1);
    TORCH_CHECK(D % group_size == 0, "rms_norm_grouped: 最后一维 ", D,
                " 不能被 group_size ", group_size, " 整除");
    const int64_t G = D / group_size;

    auto orig_sizes = x.sizes().vec();
    auto grouped_sizes = orig_sizes;
    grouped_sizes[grouped_sizes.size() - 1] = G;
    grouped_sizes.push_back(group_size);
    auto xg = x.reshape(grouped_sizes);
    auto yg = torch::rms_norm(xg, {group_size}, std::nullopt, eps);  // 无权重，单 kernel

    auto w = weight.to(x.scalar_type());
    if (w.numel() == D) {
        std::vector<int64_t> wshape(grouped_sizes.size(), 1);
        wshape[wshape.size() - 2] = G;
        wshape[wshape.size() - 1] = group_size;
        yg = yg * w.reshape(wshape);
    } else if (w.numel() == group_size) {
        yg = yg * w.reshape({group_size});
    } else {
        TORCH_CHECK(false, "rms_norm_grouped: weight 元素数 ", w.numel(),
                    " 既不是 ", D, " 也不是 ", group_size);
    }
    return yg.reshape(orig_sizes);
}

// ===========================================================================
// 3. 门控 RMSNorm
// ===========================================================================
torch::Tensor rms_norm_gated(const torch::Tensor& x, const torch::Tensor& z,
                             const torch::Tensor& weight, double eps) {
    TORCH_CHECK(x.sizes() == z.sizes(), "rms_norm_gated: x 与 z 形状不一致");
    return rms_norm(x, weight, eps) * silu_act(z);
}

// ===========================================================================
// 4. 超连接
// ===========================================================================
HyperConnectionResult hyper_connection(const torch::Tensor& h,
                                       const torch::Tensor& hc_norm_w,
                                       const torch::Tensor& down_w,
                                       const torch::Tensor& up_w,
                                       const torch::Tensor& inject_w,
                                       int64_t hc_count, int64_t hidden, int64_t lowrank,
                                       double eps) {
    TORCH_CHECK(hc_count > 0 && hidden > 0 && lowrank > 0, "hyper_connection: 维度必须为正");
    TORCH_CHECK(h.dim() >= 1 && h.size(-1) == hc_count * hidden,
                "hyper_connection: h 最后一维应为 hc_count*hidden = ", hc_count * hidden);
    TORCH_CHECK(down_w.dim() == 2 && down_w.size(0) == lowrank &&
                    down_w.size(1) == hc_count * hidden,
                "hyper_connection: down_w 应为 [lowrank, hc*hidden]");
    TORCH_CHECK(up_w.dim() == 2 && up_w.size(0) == hc_count * hidden &&
                    up_w.size(1) == lowrank,
                "hyper_connection: up_w 应为 [hc*hidden, lowrank]");
    TORCH_CHECK(inject_w.dim() == 2 && inject_w.size(0) == hc_count &&
                    inject_w.size(1) == hc_count * hidden,
                "hyper_connection: inject_w 应为 [hc, hc*hidden]");

    // 全程 bf16：norm 统计量在 ATen 内部 fp32 累加，GEMM 走 tensor core。
    // 质量由 GSM8K 300 题门把关（vLLM 同样 bf16 端到端）；logits cosine 在 bf16
    // 噪声带内（参考实现自身 bf16 vs fp32 = 0.9954），不作为硬门。
    auto hn = rms_norm_grouped(h, hc_norm_w, hidden, eps);       // [..., hc*hidden]

    auto down = torch::matmul(hn, down_w.t());                   // [..., lowrank]
    auto act = silu_act(down / static_cast<double>(hc_count));   // [..., lowrank]
    auto up = torch::matmul(act, up_w.t());                      // [..., hc*hidden]
    auto w = torch::sigmoid(up);

    auto view_sizes = h.sizes().vec();
    view_sizes[view_sizes.size() - 1] = hc_count;
    view_sizes.push_back(hidden);
    auto wv = w.reshape(view_sizes);
    auto hnv = hn.reshape(view_sizes);
    auto mixed = (wv * hnv).mean(/*dim=*/-2);

    auto inj = 2.0 * torch::sigmoid(torch::matmul(hn, inject_w.t()) /
                                    static_cast<double>(hc_count));

    return {mixed, inj};
}

// ===========================================================================
// 5. MoE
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
                          bool norm_topk_prob) {
    TORCH_CHECK(x.dim() >= 1 && x.size(-1) == hidden, "moe_forward: x 最后一维应为 hidden");
    TORCH_CHECK(gate_w.dim() == 2 && gate_w.size(0) == num_experts && gate_w.size(1) == hidden,
                "moe_forward: gate_w 应为 [num_experts, hidden]");
    TORCH_CHECK(gate_up_w.dim() == 3 && gate_up_w.size(0) == num_experts &&
                    gate_up_w.size(1) == 2 * inter && gate_up_w.size(2) == hidden,
                "moe_forward: gate_up_proj 应为 [E, 2*inter, hidden]");
    TORCH_CHECK(down_w.dim() == 3 && down_w.size(0) == num_experts &&
                    down_w.size(1) == hidden && down_w.size(2) == inter,
                "moe_forward: down_w 应为 [E, hidden, inter]");
    TORCH_CHECK(top_k > 0 && top_k <= num_experts, "moe_forward: top_k 越界");

    // 专家 GEMM 走 bf16 tensor core；router 的 softmax / top-k 与路由权重累加用 fp32。
    auto x2 = x.reshape({-1, hidden}).to(gate_up_w.scalar_type());  // [N, hidden] bf16
    const int64_t N = x2.size(0);

    // ---- router ----
    auto logits = torch::matmul(x2, gate_w.t()).to(torch::kFloat32);  // [N, E]
    auto probs = torch::softmax(logits, /*dim=*/-1);
    auto topk_res = torch::topk(probs, top_k, /*dim=*/-1);
    auto topv = std::get<0>(topk_res);  // [N, top_k]
    auto topi = std::get<1>(topk_res);  // [N, top_k]
    if (norm_topk_prob) {
        topv = topv / topv.sum(/*dim=*/-1, /*keepdim=*/true);
    }

    // ---- 共享专家（bf16）----
    auto sg = torch::matmul(x2, shared_gate_w.t());  // [N, inter]
    auto su = torch::matmul(x2, shared_up_w.t());    // [N, inter]
    auto sact = silu_act(sg) * su;
    auto shared = torch::matmul(sact, shared_down_w.t());  // [N, hidden]
    auto sgate = torch::sigmoid(torch::matmul(x2, shared_expert_gate_w.t()).to(torch::kFloat32));

    torch::Tensor routed;
    if (N <= kMoeFastPathMaxTokens) {
#if defined(QWEN4_ENABLE_MOE_DECODE_KERNEL)
        if (qwen4::kernels::moe_decode_available() &&
            qwen4::kernels::moe_decode_supported(x2, gate_up_w, down_w, topi, topv, top_k, inter, hidden)) {
            // decode 快路径：直接读专家权重的 bf16 GEMV kernel（graph-safe），不 gather。
            routed = qwen4::kernels::moe_decode_routed(x2, gate_up_w, down_w, topi, topv, top_k,
                                                       inter, hidden);
        } else
#endif
        {
            // decode 快路径：只 gather 被选中的 N*top_k 个专家，不做 nonzero 同步。
            const int64_t K = N * top_k;
            auto idx = topi.reshape({K}).to(torch::kLong);                       // [K]
            auto gu_sel = gate_up_w.index_select(0, idx);                        // [K, 2*inter, hidden]
            auto dn_sel = down_w.index_select(0, idx);                           // [K, hidden, inter]
            auto h = x2.unsqueeze(1).expand({N, top_k, hidden}).reshape({K, hidden});
            auto gu = torch::bmm(h.unsqueeze(1), gu_sel.transpose(1, 2)).squeeze(1);  // [K, 2*inter]
            auto g = gu.narrow(1, 0, inter);
            auto u = gu.narrow(1, inter, inter);
            auto act = silu_act(g) * u;
            auto y = torch::bmm(act.unsqueeze(1), dn_sel.transpose(1, 2)).squeeze(1);  // [K, hidden]
            y = y.to(torch::kFloat32) * topv.reshape({K, 1});
            routed = y.view({N, top_k, hidden}).sum(/*dim=*/1);                 // [N, hidden]
        }
    } else {
        // prefill：优先走分组 padded batched GEMM（moe_grouped.cpp）；条件不满足（CPU、非 bf16、
        // N 过小）时回退逐专家循环：一次 bincount 同步得到各专家的 token 数，按专家排序后
        // 对连续切片做 bf16 GEMM，避免 256 次 nonzero GPU 同步。
        bool grouped_used = false;
        auto routed_g = qwen4::moe::grouped_prefill(x2, gate_up_w, down_w, topi, topv, top_k, inter,
                                                    hidden, &grouped_used);
        if (grouped_used) {
            routed = routed_g;
        } else {
        auto out_acc = torch::zeros({N, hidden}, topv.options());
        auto flat = topi.reshape({-1}).to(torch::kLong);                       // [N*top_k]
        auto counts = torch::bincount(flat, /*weights=*/{}, /*minlength=*/num_experts)
                            .to(torch::kCPU);                                 // [E]
        const int64_t* cnt = counts.data_ptr<int64_t>();
        auto order = torch::argsort(flat, /*stable=*/true);                    // [N*top_k]
        auto tok = order.div(top_k, "trunc");                                   // 所属 token
        auto w_all = topv.reshape({-1}).index_select(0, order);                // [N*top_k]
        auto h_all = x2.index_select(0, tok);                                   // [N*top_k, hidden]
        int64_t off = 0;
        for (int64_t e = 0; e < num_experts; ++e) {
            const int64_t n = cnt[e];
            if (n == 0) continue;
            auto h = h_all.narrow(0, off, n);                                   // [n, hidden]
            auto gu = torch::matmul(h, gate_up_w[e].t());                      // [n, 2*inter]
            auto g = gu.narrow(1, 0, inter);
            auto u = gu.narrow(1, inter, inter);
            auto act = silu_act(g) * u;
            auto y = torch::matmul(act, down_w[e].t()).to(torch::kFloat32);   // [n, hidden]
            auto w = w_all.narrow(0, off, n).unsqueeze(-1);                    // [n, 1]
            out_acc.index_add_(0, tok.narrow(0, off, n), y * w);
            off += n;
        }
        routed = out_acc;
        }
    }

    auto out = routed + sgate * shared.to(torch::kFloat32);

    auto out_sizes = x.sizes().vec();
    out_sizes[out_sizes.size() - 1] = hidden;
    return out.to(x.scalar_type()).reshape(out_sizes);
}

// ===========================================================================
// 6. Gated DeltaNet 逐 token 递推
// ===========================================================================
DeltaNetResult gated_deltanet_recurrent(const torch::Tensor& q,
                                        const torch::Tensor& k,
                                        const torch::Tensor& v,
                                        const torch::Tensor& g,
                                        const torch::Tensor& beta,
                                        const torch::Tensor& state,
                                        double eps) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "gated_deltanet_recurrent: q/k/v 必须是 4 维");
    const int64_t B = q.size(0), T = q.size(1), Hq = q.size(2), Dk = q.size(3);
    const int64_t Hk = k.size(2);
    const int64_t Hv = v.size(2), Dv = v.size(3);
    TORCH_CHECK(Hk == Hq, "gated_deltanet_recurrent: k 头数应与 q 相同");
    TORCH_CHECK(k.size(3) == Dk, "gated_deltanet_recurrent: k 的 head_dim 应与 q 相同");
    TORCH_CHECK(Hv % Hq == 0, "gated_deltanet_recurrent: Hv 必须是 Hq 的整数倍");
    TORCH_CHECK(g.dim() == 3 && g.size(0) == B && g.size(1) == T && g.size(2) == Hv,
                "gated_deltanet_recurrent: g 应为 [B,T,Hv]");
    TORCH_CHECK(beta.sizes() == g.sizes(), "gated_deltanet_recurrent: beta 应为 [B,T,Hv]");
    TORCH_CHECK(state.dim() == 4 && state.size(0) == B && state.size(1) == Hv &&
                    state.size(2) == Dk && state.size(3) == Dv,
                "gated_deltanet_recurrent: state 应为 [B,Hv,Dk,Dv]");

    const int64_t rep = Hv / Hq;

    auto l2norm = [eps](const torch::Tensor& t) {
        auto n = (t * t).sum(/*dim=*/-1, /*keepdim=*/true);
        return t * torch::rsqrt(n + eps);
    };

    auto qf = l2norm(to_f32(q));
    auto kf = l2norm(to_f32(k));
    if (rep > 1) {
        qf = qf.repeat_interleave(rep, /*dim=*/2);
        kf = kf.repeat_interleave(rep, /*dim=*/2);
    }
    auto vf = to_f32(v);
    auto gf = to_f32(g);
    auto bf = to_f32(beta);

    // [B, T, H, D] -> [B, H, T, D]：只沿 T 串行，B 与头维一起进 bmm 的 batch 维，
    // 算子数与 B 无关（B 个序列各推进一步只算一次调用）。
    qf = qf.transpose(1, 2).contiguous();
    kf = kf.transpose(1, 2).contiguous();
    vf = vf.transpose(1, 2).contiguous();
    gf = gf.transpose(1, 2).contiguous();
    bf = bf.transpose(1, 2).contiguous();

    auto S = to_f32(state).clone();  // [B, Hv, Dk, Dv]
    std::vector<torch::Tensor> ots;
    ots.reserve(static_cast<size_t>(T));
    for (int64_t t = 0; t < T; ++t) {
        auto gt = gf.select(2, t).exp().unsqueeze(-1).unsqueeze(-1);  // [B, Hv, 1, 1]
        auto bt = bf.select(2, t).unsqueeze(-1).unsqueeze(-1);        // [B, Hv, 1, 1]
        auto kt = kf.select(2, t);                                    // [B, Hv, Dk]
        auto vt = vf.select(2, t);                                    // [B, Hv, Dv]
        auto qt = qf.select(2, t);                                    // [B, Hv, Dk]

        // 衰减
        S = S * gt;
        // pred = S^T k_t  -> [B, Hv, Dv]
        auto pred = torch::matmul(S.transpose(2, 3), kt.unsqueeze(-1)).squeeze(-1);
        auto delta = vt - pred;  // [B, Hv, Dv]
        // S += beta * k ⊗ delta
        S = S + bt * kt.unsqueeze(-1) * delta.unsqueeze(2);
        // o_t = S^T q_t
        ots.push_back(torch::matmul(S.transpose(2, 3), qt.unsqueeze(-1)).squeeze(-1));
    }
    auto o = (T == 1) ? ots[0].unsqueeze(2) : torch::stack(ots, /*dim=*/2);  // [B, Hv, T, Dv]
    o = o.transpose(1, 2);  // [B, T, Hv, Dv]

    return {cast_back(o, q), S};
}

// ===========================================================================
// 6b. Gated DeltaNet 分块形式
//    记 chunk 内累积对数衰减 cum_i = sum_{t<=i} g_t，则
//      pairwise[i,j] = exp(cum_i - cum_j)  (i >= j，否则 0)
//      ut[i,j]        = beta_i (k_i . k_j) pairwise[i,j]
//    delta rule 在 chunk 内可写成 u = (I - ut)^{-1} (beta v) 的 UT 变换，
//    对单位下三角做一次 solve_triangular 即得 u 与 k_cum = (I - ut)^{-1} (beta k exp(cum))。
//    跨 chunk 递推（S 为进入 chunk 时的状态）：
//      v_new = u - k_cum @ S
//      out   = (q exp(cum)) @ S + ((q k^T) pairwise) @ v_new
//      S     <- S exp(cum_last) + (k exp(cum_last - cum))^T @ v_new
//    与逐 token 递推逐项对应，只是把 O(C) 次串行更新折叠成 3 次 bmm。
// ===========================================================================
DeltaNetResult chunk_gated_delta_rule(const torch::Tensor& q,
                                      const torch::Tensor& k,
                                      const torch::Tensor& v,
                                      const torch::Tensor& g,
                                      const torch::Tensor& beta,
                                      const torch::Tensor& initial_state,
                                      int64_t chunk_size,
                                      double eps) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "chunk_gated_delta_rule: q/k/v 必须是 4 维");
    TORCH_CHECK(chunk_size > 0, "chunk_gated_delta_rule: chunk_size 必须为正");
    const int64_t B = q.size(0), T = q.size(1), Hq = q.size(2), Dk = q.size(3);
    const int64_t Hk = k.size(2);
    const int64_t Hv = v.size(2), Dv = v.size(3);
    TORCH_CHECK(k.size(0) == B && k.size(1) == T, "chunk_gated_delta_rule: k 的 B/T 应与 q 相同");
    TORCH_CHECK(v.size(0) == B && v.size(1) == T, "chunk_gated_delta_rule: v 的 B/T 应与 q 相同");
    TORCH_CHECK(Hk == Hq, "chunk_gated_delta_rule: k 头数应与 q 相同");
    TORCH_CHECK(k.size(3) == Dk, "chunk_gated_delta_rule: k 的 head_dim 应与 q 相同");
    TORCH_CHECK(Hv % Hq == 0, "chunk_gated_delta_rule: Hv 必须是 Hq 的整数倍");
    TORCH_CHECK(g.dim() == 3 && g.size(0) == B && g.size(1) == T && g.size(2) == Hv,
                "chunk_gated_delta_rule: g 应为 [B,T,Hv]");
    TORCH_CHECK(beta.sizes() == g.sizes(), "chunk_gated_delta_rule: beta 应为 [B,T,Hv]");
    if (initial_state.defined()) {
        TORCH_CHECK(initial_state.dim() == 4 && initial_state.size(0) == B &&
                        initial_state.size(1) == Hv && initial_state.size(2) == Dk &&
                        initial_state.size(3) == Dv,
                    "chunk_gated_delta_rule: initial_state 应为 [B,Hv,Dk,Dv]");
    }

    const int64_t rep = Hv / Hq;
    const int64_t C = chunk_size;
    const int64_t Tp = ((T + C - 1) / C) * C;
    const int64_t NC = Tp / C;

    // 前置段（l2norm → u / k_cum / q_dec / k_dec / intra / chunk_decay）：优先走融合 kernel
    // src/kernels/gdn_preloop.cu（一个 block 处理一个 (b, h, chunk)，bf16 tensor core + 块前代）；
    // 维度 / dtype 不支持或 QWEN4_GDN_PRELOOP=0 时回退下面的 fp32 路径。
    torch::Tensor u, k_cum, q_dec, k_dec, intra, chunk_decay;
    bool preloop_fused = false;
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
    {
        qwen4::kernels::GdnPreloopOut pre;
        preloop_fused = qwen4::kernels::gdn_preloop_cuda_available() &&
                        qwen4::kernels::gdn_preloop_run(q, k, v, g, beta, eps, C, pre);
        if (preloop_fused) {
            u = pre.u;
            k_cum = pre.k_cum;
            q_dec = pre.q_dec;
            k_dec = pre.k_dec;
            intra = pre.intra;
            chunk_decay = pre.chunk_decay;
        }
    }
#endif
    if (!preloop_fused) {
        auto l2norm = [eps](const torch::Tensor& t) {
            auto n = (t * t).sum(/*dim=*/-1, /*keepdim=*/true);
            return t * torch::rsqrt(n + eps);
        };

        auto qf = l2norm(to_f32(q));
        auto kf = l2norm(to_f32(k));
        if (rep > 1) {
            qf = qf.repeat_interleave(rep, /*dim=*/2);
            kf = kf.repeat_interleave(rep, /*dim=*/2);
        }
        auto vf = to_f32(v);
        auto gf = to_f32(g);
        auto bf = to_f32(beta);

        // [B, T, H, D] -> [B, H, T, D]
        qf = qf.transpose(1, 2).contiguous();
        kf = kf.transpose(1, 2).contiguous();
        vf = vf.transpose(1, 2).contiguous();
        gf = gf.transpose(1, 2).contiguous();
        bf = bf.transpose(1, 2).contiguous();

        // 右侧补零到 chunk_size 的整数倍：beta=0 -> 不写状态，g=0 -> 不衰减。
        if (Tp != T) {
            const int64_t pad = Tp - T;
            qf = torch::constant_pad_nd(qf, {0, 0, 0, pad}, 0.0);
            kf = torch::constant_pad_nd(kf, {0, 0, 0, pad}, 0.0);
            vf = torch::constant_pad_nd(vf, {0, 0, 0, pad}, 0.0);
            gf = torch::constant_pad_nd(gf, {0, pad}, 0.0);
            bf = torch::constant_pad_nd(bf, {0, pad}, 0.0);
        }

        auto q4 = qf.reshape({B, Hv, NC, C, Dk});
        auto k4 = kf.reshape({B, Hv, NC, C, Dk});
        auto kb = k4 * bf.reshape({B, Hv, NC, C, 1});   // beta * k
        auto vb = vf.reshape({B, Hv, NC, C, Dv}) * bf.reshape({B, Hv, NC, C, 1});  // beta * v

        auto cum = gf.reshape({B, Hv, NC, C}).cumsum(/*dim=*/3);  // [B, Hv, NC, C]
        auto cum_last = cum.select(3, C - 1);                    // [B, Hv, NC]

        auto strictly_upper =
            torch::ones({C, C}, torch::TensorOptions().dtype(torch::kBool).device(q.device()))
                .triu(1);
        auto pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
                            .masked_fill(strictly_upper, -std::numeric_limits<double>::infinity())
                            .exp();  // [B, Hv, NC, C, C]
        auto ut = torch::matmul(kb, k4.transpose(-1, -2)) * pairwise;
        intra = torch::matmul(q4, k4.transpose(-1, -2)) * pairwise;
        auto decayed_kb = kb * cum.exp().unsqueeze(-1);

        // 单位下三角求解（ut 对角线上的 beta_i 不参与）。
        u = torch::linalg_solve_triangular(ut, vb, /*upper=*/false, /*left=*/true,
                                            /*unitriangular=*/true);
        k_cum = torch::linalg_solve_triangular(ut, decayed_kb, /*upper=*/false,
                                                /*left=*/true, /*unitriangular=*/true);

        q_dec = q4 * cum.exp().unsqueeze(-1);
        k_dec = k4 * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1);
        chunk_decay = cum_last.exp();
    }  // !preloop_fused

    const auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto S = initial_state.defined()
                 ? to_f32(initial_state).clone()
                 : torch::zeros({B, Hv, Dk, Dv}, f32_opts);
    auto out = torch::empty({B, Hv, NC, C, Dv}, f32_opts);
    // 跨 chunk 递推：优先走融合 CUDA kernel（一个 block 持有 S 顺序遍历 NC 个 chunk，
    // src/kernels/gdn_chunk.cu）；维度不符 / 非 CUDA / QWEN4_GDN_KERNEL=0 时回退串行循环。
    bool fused = false;
#if defined(QWEN4_ENABLE_GDN_CHUNK_KERNEL)
    fused = qwen4::kernels::gdn_chunk_cuda_available() &&
            qwen4::kernels::gdn_chunk_run(u, k_cum, q_dec, k_dec, intra, chunk_decay, S, out);
#endif
    if (!fused) {
        for (int64_t n = 0; n < NC; ++n) {
            auto v_new = u.select(2, n) - torch::matmul(k_cum.select(2, n), S);  // [B, Hv, C, Dv]
            auto inter = torch::matmul(q_dec.select(2, n), S);                   // [B, Hv, C, Dv]
            out.select(2, n).copy_(inter + torch::matmul(intra.select(2, n), v_new));
            auto cd = chunk_decay.select(2, n).unsqueeze(-1).unsqueeze(-1);      // [B, Hv, 1, 1]
            S = S * cd + torch::matmul(k_dec.select(2, n).transpose(-1, -2), v_new);
        }
    }
    auto o = out.reshape({B, Hv, Tp, Dv}).narrow(2, 0, T).transpose(1, 2);  // [B, T, Hv, Dv]
    return {cast_back(o.contiguous(), q), S};
}

// ===========================================================================
// 7. PLE / Engram
// ===========================================================================
std::vector<int64_t> ple_head_vocab_sizes(const PleConfig& cfg) {
    int64_t base = cfg.vocab_size_base;
    if (cfg.divisible_by > 1) {
        base = ((base + cfg.divisible_by - 1) / cfg.divisible_by) * cfg.divisible_by;
    }
    const int64_t H = cfg.ngram_heads();
    std::vector<int64_t> sizes(static_cast<size_t>(H));
    // 每头取一个略小于 base 的不同素数（步长 64，保证相邻头落在不同素数上）。
    // TODO: 与官方 modeling 的素数表生成方式核对。
    for (int64_t h = 0; h < H; ++h) {
        sizes[static_cast<size_t>(h)] = prev_prime(base - h * 64);
    }
    return sizes;
}

std::vector<int64_t> ple_head_offsets(const PleConfig& cfg) {
    auto sizes = ple_head_vocab_sizes(cfg);
    std::vector<int64_t> offs(sizes.size(), 0);
    int64_t acc = 0;
    for (size_t h = 0; h < sizes.size(); ++h) {
        offs[h] = acc;
        acc += sizes[h];
    }
    return offs;
}

torch::Tensor ple_ngram_ids(const torch::Tensor& input_ids, const PleConfig& cfg) {
    TORCH_CHECK(input_ids.dim() == 2, "ple_ngram_ids: input_ids 必须是 [B,T]");
    TORCH_CHECK(cfg.ngram_size >= 2, "ple_ngram_ids: ngram_size 至少为 2");
    auto ids = input_ids.to(torch::kLong).contiguous();
    const int64_t B = ids.size(0), T = ids.size(1);
    const int64_t H = cfg.ngram_heads();
    const int64_t orders = cfg.ngram_size - 1;

    auto sizes = ple_head_vocab_sizes(cfg);
    auto offs = ple_head_offsets(cfg);

    // 每阶位置的乘子（同一阶内所有头共享，头之间靠不同素数区分）。
    std::vector<uint64_t> mult(static_cast<size_t>(cfg.ngram_size));
    for (int64_t i = 0; i < cfg.ngram_size; ++i) {
        mult[static_cast<size_t>(i)] =
            splitmix64(static_cast<uint64_t>(cfg.seed) + static_cast<uint64_t>(i)) | 1ULL;
    }

    auto out = torch::zeros({B, T, H}, torch::TensorOptions().dtype(torch::kLong));
    auto idsp = ids.accessor<int64_t, 2>();
    auto outp = out.accessor<int64_t, 3>();

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t o = 0; o < orders; ++o) {
                const int64_t n = o + 2;  // n-gram 阶数：2, 3, ...
                uint64_t mixed = 0;
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t pos = t - (n - 1 - i);
                    // 序列左边界不足一个 n-gram 时用 0 填充。
                    // TODO: 与官方实现的 padding 约定核对。
                    const uint64_t tok =
                        (pos >= 0) ? static_cast<uint64_t>(idsp[b][pos]) : 0ULL;
                    mixed ^= tok * mult[static_cast<size_t>(i)];
                }
                for (int64_t j = 0; j < cfg.heads_per_ngram; ++j) {
                    const int64_t h = o * cfg.heads_per_ngram + j;
                    const uint64_t p = static_cast<uint64_t>(sizes[static_cast<size_t>(h)]);
                    outp[b][t][h] =
                        static_cast<int64_t>(mixed % p) + offs[static_cast<size_t>(h)];
                }
            }
        }
    }
    return out;
}

torch::Tensor ple_embedding_gather(const torch::Tensor& ids,
                                   const std::vector<torch::Tensor>& shards,
                                   int64_t rows_per_shard) {
    TORCH_CHECK(!shards.empty(), "ple_embedding_gather: shards 不能为空");
    TORCH_CHECK(rows_per_shard > 0, "ple_embedding_gather: rows_per_shard 必须为正");
    TORCH_CHECK(ids.dim() >= 1, "ple_embedding_gather: ids 至少 1 维");

    const int64_t H = ids.size(-1);
    const int64_t D = shards[0].size(-1);
    auto idl = ids.to(torch::kLong).contiguous();
    auto flat = idl.reshape({-1});  // [N*H]
    const int64_t N = flat.numel();

    auto out = torch::zeros({N, D}, shards[0].options());
    auto shard_idx = torch::floor_divide(flat, rows_per_shard);
    auto row_idx = torch::remainder(flat, rows_per_shard);

    for (size_t s = 0; s < shards.size(); ++s) {
        auto sel = (shard_idx == static_cast<int64_t>(s)).nonzero().squeeze(-1);
        if (sel.numel() == 0) continue;
        auto rows = row_idx.index_select(0, sel);
        auto gathered = shards[s].index_select(0, rows);
        out.index_copy_(0, sel, gathered);
    }

    auto out_sizes = ids.sizes().vec();
    out_sizes[out_sizes.size() - 1] = H * D;
    return out.reshape(out_sizes);
}

torch::Tensor ple_forward(const torch::Tensor& input_ids,
                          const std::vector<torch::Tensor>& shards,
                          const torch::Tensor& key_proj_w,
                          const torch::Tensor& value_proj_w,
                          const torch::Tensor& norm_key_w,
                          const torch::Tensor& norm_query_w,
                          const torch::Tensor& h,
                          const PleConfig& cfg,
                          int64_t rows_per_shard,
                          double eps) {
    TORCH_CHECK(input_ids.dim() == 2, "ple_forward: input_ids 必须是 [B,T]");
    const int64_t B = input_ids.size(0), T = input_ids.size(1);
    const int64_t hidden = value_proj_w.size(0);
    TORCH_CHECK(h.dim() == 3 && h.size(0) == B && h.size(1) == T,
                "ple_forward: h 应为 [B,T,hc*hidden]");
    const int64_t hc = h.size(-1) / hidden;
    TORCH_CHECK(hc * hidden == h.size(-1), "ple_forward: h 最后一维应为 hc*hidden");

    auto ids = ple_ngram_ids(input_ids, cfg);                        // [B,T,ngram_heads]
    auto emb = to_f32(ple_embedding_gather(ids, shards, rows_per_shard));  // [B,T,2048]

    auto key = rms_norm(torch::matmul(emb, to_f32(key_proj_w).t()), norm_key_w, eps);
    auto value = torch::matmul(emb, to_f32(value_proj_w).t());       // [B,T,hidden]
    auto nq = rms_norm_grouped(h, norm_query_w, hidden, eps);        // [B,T,hc*hidden]

    auto keyv = key.reshape({B, T, hc, hidden});
    auto nqv = to_f32(nq).reshape({B, T, hc, hidden});
    auto gate = (keyv * nqv).sum(/*dim=*/-1) / std::sqrt(static_cast<double>(hidden));
    auto gated = torch::sigmoid(gate).unsqueeze(-1) * value.unsqueeze(-2);  // [B,T,hc,hidden]

    // TODO(ple): out = gated + short_conv(norm_conv(gated))
    //   norm_conv: RMSNorm(hidden) 后接 depthwise conv，kernel=4, dilation=3, 带因果左填充。
    //   当前只返回门控后的主项，conv 分支待实现。
    return cast_back(gated.reshape({B, T, hc * hidden}), h);
}

// ===========================================================================
// 8. QSA 稀疏注意力
// ===========================================================================
torch::Tensor qsa_attention(const torch::Tensor& q,
                            const torch::Tensor& k,
                            const torch::Tensor& v,
                            const torch::Tensor& topk_indices,
                            double scale) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                "qsa_attention: q/k/v 必须是 4 维");
    const int64_t B = q.size(0), Hq = q.size(1), T = q.size(2), D = q.size(3);
    const int64_t Hk = k.size(1);
    TORCH_CHECK(Hq % Hk == 0, "qsa_attention: Hq 必须是 Hk 的整数倍");
    TORCH_CHECK(k.size(2) == T && v.size(2) == T, "qsa_attention: k/v 的 T 应与 q 一致");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "qsa_attention: head_dim 应一致");
    const int64_t rep = Hq / Hk;

    auto qf = to_f32(q);
    auto kf = to_f32(k);
    auto vf = to_f32(v);
    if (rep > 1) {
        kf = kf.repeat_interleave(rep, /*dim=*/1);
        vf = vf.repeat_interleave(rep, /*dim=*/1);
    }

    auto scores = torch::matmul(qf, kf.transpose(-1, -2)) * scale;  // [B,Hq,T,T]

    // 因果 mask
    auto causal = torch::tril(torch::ones({T, T}, qf.options())) > 0;  // [T,T] bool
    auto mask = causal.unsqueeze(0).expand({B, T, T}).clone();        // [B,T,T] bool

    // topk mask（-1 视为无效）；允许集合 = 因果 ∩ topk
    if (topk_indices.defined() && topk_indices.numel() > 0) {
        TORCH_CHECK(topk_indices.dim() == 3 && topk_indices.size(0) == B &&
                        topk_indices.size(1) == T,
                    "qsa_attention: topk_indices 应为 [B,T,K]");
        auto idx = topk_indices.to(torch::kLong);
        auto valid = idx >= 0;
        auto safe = idx.clamp_min(0);
        auto m = torch::zeros({B, T, T}, qf.options());
        m.scatter_(2, safe, valid.to(qf.dtype()));
        mask = mask & (m > 0);

        // 兜底：若某行被完全 mask 掉（topk 全在因果之外），至少保留对角线。
        auto empty_row = mask.any(/*dim=*/-1, /*keepdim=*/true).logical_not();  // [B,T,1]
        auto diag = torch::eye(T, torch::kBool).unsqueeze(0).expand({B, T, T});
        mask = mask | (diag & empty_row);
    }

    auto masked = scores.masked_fill(mask.unsqueeze(1).logical_not(),
                                     -std::numeric_limits<double>::infinity());
    auto attn = torch::softmax(masked, /*dim=*/-1);
    auto o = torch::matmul(attn, vf);  // [B,Hq,T,D]
    return cast_back(o, q);
}

}  // namespace qwen4::ops
