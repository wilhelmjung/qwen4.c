// QSA 块稀疏 prefill kernel（src/kernels/qsa_sparse.cu）的数值对比 + 性能。
// 参考：按 idx 逐 query gather K/V 后做带 bias 的 SDPA（同一索引集合，与 kernel 应接近逐位）。
//
// 用法：qsa_sparse_test [--device cuda:0] [--T 8192] [--S 8192] [--Hq 8] [--Hk 2] [--qpt 0] [--iters 5]
//                       [--seed 1] [--skip-ref]
//   --qpt 0 依次测 8 / 16 / 32（默认 0）；--S 为 K/V cache 长度（>= T，query t 看得见 [0, t]）。
// 退出码：任一变体 cosine < 0.999 或 max_abs > 2e-2、溢出回退未触发，则为 1。
#include "kernels/qsa_sparse.cuh"
#include "qsa_indexer.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

using torch::Tensor;

namespace {

constexpr int64_t kBudget = 2048, kG = 4, kD = 256;

Tensor rand_bf16(torch::IntArrayRef shape, double scale, int64_t seed, const torch::Device& dev) {
    torch::manual_seed(static_cast<uint64_t>(seed));
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    return (torch::randn(shape, f32) * scale).to(torch::kBFloat16).contiguous();
}

// indexer_forward 的索引格式：[T, budget + G - 1]，前 budget 项 = 选中块展开的 4 个 token（不足
// budget 的用 -1），最后 G-1 项 = 尾部不满一块的 token。query t 的可见完整块数 = (t+1)/G。
// 每行从 [0, complete) 随机取 min(budget/G, complete) 个块；mode 0 = 随机，1 = 全选（dense 等价），
// 2 = 互不相交（制造超大并集）。
Tensor make_idx(int64_t T, int64_t S, int64_t seed, int mode) {
    TORCH_CHECK(S >= T, "S 必须 >= T");
    const int64_t K = kBudget + kG - 1;
    std::vector<int64_t> rows(static_cast<size_t>(T * K), -1);
    std::mt19937_64 rng(static_cast<uint64_t>(seed));
    for (int64_t t = 0; t < T; ++t) {
        int64_t* row = &rows[static_cast<size_t>(t * K)];
        const int64_t complete = std::min<int64_t>(S, t + 1) / kG;
        int64_t nblk = std::min(kBudget / kG, complete);
        std::vector<int64_t> sel;
        if (mode == 1) {
            for (int64_t b = 0; b < nblk; ++b) sel.push_back(b);
        } else if (mode == 2) {
            // 行 t 取块 [t*512, t*512+512)，互不相交，不受因果限制（只用来制造超大并集）。
            nblk = std::min(kBudget / kG, S / kG - t * (kBudget / kG));
            for (int64_t b = 0; b < nblk; ++b) sel.push_back(t * (kBudget / kG) + b);
        } else {
            // Floyd：从 [0, complete) 等概率取 nblk 个不同块。
            std::unordered_set<int64_t> chosen;
            for (int64_t j = complete - nblk; j < complete; ++j) {
                const int64_t r = std::uniform_int_distribution<int64_t>(0, j)(rng);
                chosen.insert(chosen.count(r) ? j : r);
            }
            sel.assign(chosen.begin(), chosen.end());
        }
        for (int64_t i = 0; i < nblk; ++i) {
            for (int64_t j = 0; j < kG; ++j) row[i * kG + j] = sel[static_cast<size_t>(i)] * kG + j;
        }
        const int64_t ntail = (t + 1) - complete * kG;
        for (int64_t j = 0; j < kG - 1; ++j) row[kBudget + j] = j < ntail ? complete * kG + j : -1;
    }
    auto t = torch::from_blob(rows.data(), {1, T, K}, torch::TensorOptions().dtype(torch::kLong));
    return t.to(torch::kCUDA).contiguous();
}

// 参考：按 idx gather K/V → [tc, Hk, K, D]，bias = 0 / -inf，逐 query 做 SDPA（GQA 由 enable_gqa）。
Tensor reference(const Tensor& q, const Tensor& kc, const Tensor& vc, const Tensor& idx, double scale,
                 int64_t chunk = 256) {
    const int64_t Hq = q.size(1), T = q.size(2), Hk = kc.size(1), cap = kc.size(2), K = idx.size(2);
    auto out = torch::empty_like(q);
    auto idx2 = idx.view({T, K});
    auto kcf = kc.view({Hk * cap, kD}), vcf = vc.view({Hk * cap, kD});
    auto i64 = torch::TensorOptions().dtype(torch::kLong).device(q.device());
    auto head_off = torch::arange(Hk, i64).view({1, Hk, 1}) * cap;
    for (int64_t t0 = 0; t0 < T; t0 += chunk) {
        const int64_t tc = std::min(chunk, T - t0);
        auto id = idx2.narrow(0, t0, tc);
        auto fidx = id.clamp_min(0).unsqueeze(1) + head_off;  // [tc, Hk, K]
        auto kg = kcf.index_select(0, fidx.view({-1})).view({tc, Hk, K, kD});
        auto vg = vcf.index_select(0, fidx.view({-1})).view({tc, Hk, K, kD});
        auto bias = torch::where(id >= 0, 0.0, -std::numeric_limits<double>::infinity())
                        .to(torch::kFloat32)
                        .view({tc, 1, 1, K});
        auto qc = q.view({Hq, T, kD}).narrow(1, t0, tc).permute({1, 0, 2}).unsqueeze(2).contiguous();
        auto o = torch::scaled_dot_product_attention(qc, kg, vg, bias, /*dropout_p=*/0.0,
                                                     /*is_causal=*/false, scale, /*enable_gqa=*/true);
        out.view({Hq, T, kD}).narrow(1, t0, tc).copy_(o.squeeze(2).permute({1, 0, 2}));
    }
    return out;
}

// 每个头的 cosine（全部 (t, d) 展平）与整体 max |diff|；再按 query 找出最差的几条。
void compare(const Tensor& a, const Tensor& b, const char* tag, bool& ok) {
    const int64_t Hq = a.size(1), T = a.size(2);
    auto af = a.to(torch::kFloat32).view({Hq, -1}), bf = b.to(torch::kFloat32).view({Hq, -1});
    double min_cos = 1.0, max_abs = 0.0;
    for (int64_t h = 0; h < Hq; ++h) {
        auto x = af.select(0, h), y = bf.select(0, h);
        const double cos = (torch::dot(x, y) / (x.norm() * y.norm())).item<double>();
        min_cos = std::min(min_cos, cos);
        max_abs = std::max(max_abs, (x - y).abs().max().item<double>());
    }
    const bool pass = min_cos >= 0.999 && max_abs <= 2e-2;
    std::printf("  %-22s min cos %.6f  max abs %.3e  %s\n", tag, min_cos, max_abs, pass ? "ok" : "FAIL");
    if (!pass) {
        // 按 query 的最大误差，列出最差的 6 条与坏 query 数（> 2e-2）。
        auto err = (a.to(torch::kFloat32) - b.to(torch::kFloat32)).abs().amax({1, 3}).view({T}).to(torch::kCPU);  // [T]
        auto e = err.accessor<float, 1>();
        std::vector<int64_t> order(static_cast<size_t>(T));
        for (int64_t t = 0; t < T; ++t) order[static_cast<size_t>(t)] = t;
        std::sort(order.begin(), order.end(), [&](int64_t x, int64_t y) { return e[x] > e[y]; });
        int64_t bad = 0;
        for (int64_t t = 0; t < T; ++t) bad += e[t] > 2e-2f;
        std::printf("    bad queries %lld / %lld; worst:", static_cast<long long>(bad),
                    static_cast<long long>(T));
        for (size_t i = 0; i < std::min<size_t>(6, order.size()); ++i) {
            std::printf(" t%lld=%.3f", static_cast<long long>(order[i]), e[order[i]]);
        }
        std::printf("\n");
    }
    ok = ok && pass;
}

}  // namespace

int main(int argc, char** argv) {
    std::string device = "cuda:0";
    int64_t T = 8192, S = 8192, Hq = 8, Hk = 2, qpt_arg = 0, iters = 5, seed = 1, mode = 0, repeat = 0;
    bool skip_ref = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--device") device = next();
        else if (a == "--T") T = std::atoll(next().c_str());
        else if (a == "--S") S = std::atoll(next().c_str());
        else if (a == "--Hq") Hq = std::atoll(next().c_str());
        else if (a == "--Hk") Hk = std::atoll(next().c_str());
        else if (a == "--qpt") qpt_arg = std::atoll(next().c_str());
        else if (a == "--iters") iters = std::atoll(next().c_str());
        else if (a == "--seed") seed = std::atoll(next().c_str());
        else if (a == "--mode") mode = std::atoll(next().c_str());
        else if (a == "--repeat") repeat = std::atoll(next().c_str());
        else if (a == "--skip-ref") skip_ref = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    torch::Device dev(device);
    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
    auto q = rand_bf16({1, Hq, T, kD}, 1.0, seed, dev);
    auto kc = rand_bf16({1, Hk, S, kD}, 1.0, seed + 1, dev);
    auto vc = rand_bf16({1, Hk, S, kD}, 1.0, seed + 2, dev);
    const auto t_gen0 = std::chrono::steady_clock::now();
    auto idx = make_idx(T, S, seed + 3, mode);
    const auto t_ref0 = std::chrono::steady_clock::now();
    Tensor ref;
    if (!skip_ref) ref = reference(q, kc, vc, idx, scale);
    const auto t_ref1 = std::chrono::steady_clock::now();
    std::printf("T=%lld S=%lld Hq=%lld Hk=%lld mode=%lld  idx gen %.1f ms", static_cast<long long>(T),
                static_cast<long long>(S), static_cast<long long>(Hq), static_cast<long long>(Hk),
                static_cast<long long>(mode),
                std::chrono::duration<double, std::milli>(t_ref0 - t_gen0).count());
    if (!skip_ref) {
        std::printf("  reference (gather+SDPA) %.1f ms",
                    std::chrono::duration<double, std::milli>(t_ref1 - t_ref0).count());
    }
    std::printf("\n");

    bool ok = true;
    std::vector<int> qpts = qpt_arg > 0 ? std::vector<int>{static_cast<int>(qpt_arg)}
                                        : std::vector<int>{8, 16, 32};
    for (int qpt : qpts) {
        setenv("QWEN4_QSA_KERNEL_QPT", std::to_string(qpt).c_str(), 1);
        auto out = torch::empty_like(q);
        bool ran = qwen4::kernels::qsa_sparse_prefill_run(q, kc, vc, idx, scale, kG, S / kG, out);
        TORCH_CHECK(ran, "kernel 未运行（形状被拒？）");
        c10::cuda::device_synchronize();
        if (!skip_ref) {
            compare(out, ref, ("kernel qpt=" + std::to_string(qpt)).c_str(), ok);
            if (getenv("QSA_TEST_DUMP") != nullptr && T >= 4) {
                // 前 4 条 query、头 0/1 的前 8 维 + 尾部索引，定位尾部掩码问题。
                auto o4 = out.view({Hq, T, kD}).narrow(1, 0, 4).narrow(2, 0, 8).to(torch::kCPU);
                auto r4 = ref.view({Hq, T, kD}).narrow(1, 0, 4).narrow(2, 0, 8).to(torch::kCPU);
                auto i4 = idx.view({T, -1}).narrow(0, 0, 4).narrow(1, idx.size(2) - 3, 3).to(torch::kCPU);
                auto oa = o4.accessor<at::BFloat16, 3>(), ra = r4.accessor<at::BFloat16, 3>();
                auto ia = i4.accessor<int64_t, 2>();
                for (int64_t t = 0; t < 4; ++t) {
                    std::printf("    t%lld tail [%lld %lld %lld]", static_cast<long long>(t), ia[t][0],
                                ia[t][1], ia[t][2]);
                    for (int64_t h = 0; h < std::min<int64_t>(2, Hq); ++h) {
                        std::printf("  h%lld k:", static_cast<long long>(h));
                        for (int64_t d = 0; d < 4; ++d) std::printf(" %.3f", static_cast<float>(oa[h][t][d]));
                        std::printf(" r:");
                        for (int64_t d = 0; d < 4; ++d) std::printf(" %.3f", static_cast<float>(ra[h][t][d]));
                    }
                    std::printf("\n");
                }
                auto v8 = vc.view({Hk, S, kD}).narrow(1, 0, 8).narrow(2, 0, 4).to(torch::kCPU);
                auto va = v8.accessor<at::BFloat16, 3>();
                for (int64_t h = 0; h < Hk; ++h) {
                    std::printf("    V kv-head %lld tokens 0..7, dims 0..3:", static_cast<long long>(h));
                    for (int64_t s = 0; s < 8; ++s) {
                        std::printf("  [");
                        for (int64_t d = 0; d < 4; ++d) std::printf(" %.3f", static_cast<float>(va[h][s][d]));
                        std::printf("]");
                    }
                    std::printf("\n");
                }
            }
        }
        // 重复调用（检测间歇性故障），再与第一次的结果逐位比较。
        if (repeat > 0) {
            auto first = out.clone();
            for (int64_t r = 0; r < repeat; ++r) {
                qwen4::kernels::qsa_sparse_prefill_run(q, kc, vc, idx, scale, kG, S / kG, out);
            }
            c10::cuda::device_synchronize();
            const bool same = torch::equal(first, out);
            std::printf("  qpt=%d repeated %lld times, bit-identical to first: %s\n", qpt,
                        static_cast<long long>(repeat), same ? "yes" : "NO");
            ok = ok && same;
        }
        // 预热后计时。
        double best = 1e30;
        for (int64_t it = 0; it < iters; ++it) {
            c10::cuda::device_synchronize();
            const auto a = std::chrono::steady_clock::now();
            qwen4::kernels::qsa_sparse_prefill_run(q, kc, vc, idx, scale, kG, S / kG, out);
            c10::cuda::device_synchronize();
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::printf("  qpt=%d kernel (prep+attn, 含 1 次同步)  best %.3f ms\n", qpt, best);
    }
    // 每条 query 全选（dense 等价）时：kernel vs gather 参考 vs 全因果 SDPA（三方互检）。
    if (T <= 8192 && !skip_ref) {
        setenv("QWEN4_QSA_KERNEL_QPT", "8", 1);
        auto didx = make_idx(T, S, seed + 7, /*mode=*/1);
        auto dref = reference(q, kc, vc, didx, scale);
        auto dout = torch::empty_like(q);
        TORCH_CHECK(qwen4::kernels::qsa_sparse_prefill_run(q, kc, vc, didx, scale, kG, S / kG, dout),
                    "dense 等价 idx 未走 kernel");
        compare(dout, dref, "all-blocks vs gather", ok);
        auto dense = torch::scaled_dot_product_attention(q, kc.narrow(2, 0, T), vc.narrow(2, 0, T), {},
                                                         0.0, /*is_causal=*/true, scale, /*enable_gqa=*/true);
        compare(dref, dense, "gather vs causal", ok);
    }
    // 走 qsa_indexer 的 sparse_attention_prefill（集成路径），应路由到 kernel。
    if (!skip_ref) {
        setenv("QWEN4_QSA_KERNEL_QPT", "16", 1);
        auto o2 = qwen4::qsa::sparse_attention_prefill(q, kc, vc, idx, scale, kG, S / kG);
        compare(o2, ref, "prefill() vs reference", ok);
    }
    // 并集超限：16 条 query 各选 512 个互不相交的块 → 8192 > 4096，应返回 false（调用方回退）。
    {
        const int64_t T2 = 16, S2 = 32768;
        auto q2 = rand_bf16({1, Hq, T2, kD}, 1.0, seed + 11, dev);
        auto kc2 = rand_bf16({1, Hk, S2, kD}, 1.0, seed + 12, dev);
        auto vc2 = rand_bf16({1, Hk, S2, kD}, 1.0, seed + 13, dev);
        auto idx2 = make_idx(T2, S2, seed + 14, /*mode=*/2);
        auto o3 = torch::empty_like(q2);
        setenv("QWEN4_QSA_KERNEL_QPT", "16", 1);
        const bool ran = qwen4::kernels::qsa_sparse_prefill_run(q2, kc2, vc2, idx2, scale, kG, S2 / kG, o3);
        std::printf("  union overflow -> kernel declined: %s\n", ran ? "NO (FAIL)" : "yes");
        ok = ok && !ran;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
