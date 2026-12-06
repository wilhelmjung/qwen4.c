// GDN 分块算子（ops::chunk_gated_delta_rule）的数值对比与性能测试。
//
//   gdn_perf_test correct [quick]   新实现 vs 原 fp32 实现（ref_chunk，逐行复制自改造前的 ops.cpp）
//   gdn_perf_test inter             前置段 kernel 的 6 个输出（u/k_cum/q_dec/k_dec/intra/chunk_decay）
//                                   逐个 vs fp32 参考的中间量：cos / max_abs，门限 cos>=0.9999、
//                                   max_abs<=1e-3
//   gdn_perf_test perf [T] [iters]  T=65536 的单函数耗时（chunk 64 / 128 / 256；同时给出
//                                   QWEN4_GDN_KERNEL=0 的串行循环回退耗时，以及两个 kernel 都关的
//                                   改造前路径耗时）
//   gdn_perf_test prekern [T] [iters]  只计时前置段 kernel（gdn_preloop_run）本身，C=128
//   gdn_perf_test kern [T] [iters]   只计时融合循环 kernel（gdn_chunk_run）本身，C=128/256
//   gdn_perf_test breakdown         原 fp32 实现的分阶段耗时（诊断用）
//
// 输入按模型口径：q/k/v 为 bf16 [B,T,Hq|Hv,D]，g 为 fp32 [B,T,Hv]（对数衰减），beta∈[0,1]，
// state 为 fp32 [B,Hv,Dk,Dv]。
#include <torch/torch.h>

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "ops.hpp"

#if defined(QWEN4_ENABLE_GDN_CHUNK_KERNEL)
#include "kernels/gdn_chunk.cuh"
#endif
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
#include "kernels/gdn_preloop.cuh"
#endif

namespace {

using qwen4::ops::DeltaNetResult;
using torch::Tensor;

inline Tensor to_f32(const Tensor& t) { return t.to(torch::kFloat32); }

// ---------------------------------------------------------------------------
// 参考：改造前的 fp32 实现（不要改动）。
// ---------------------------------------------------------------------------
// 前置段的 fp32 参考中间量（与 ref_chunk 的串行循环之前逐行一致）。
struct RefPreloop {
    Tensor u, k_cum, q_dec, k_dec, intra, chunk_decay;
};

RefPreloop ref_preloop(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                       const Tensor& beta, int64_t chunk_size, double eps = 1e-6) {
    const int64_t B = q.size(0), T = q.size(1), Hq = q.size(2), Dk = q.size(3);
    const int64_t Hv = v.size(2), Dv = v.size(3);
    const int64_t rep = Hv / Hq;
    auto l2norm = [eps](const Tensor& t) {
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

    qf = qf.transpose(1, 2).contiguous();
    kf = kf.transpose(1, 2).contiguous();
    vf = vf.transpose(1, 2).contiguous();
    gf = gf.transpose(1, 2).contiguous();
    bf = bf.transpose(1, 2).contiguous();

    const int64_t C = chunk_size;
    const int64_t Tp = ((T + C - 1) / C) * C;
    const int64_t NC = Tp / C;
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
    auto kb = k4 * bf.reshape({B, Hv, NC, C, 1});
    auto vb = vf.reshape({B, Hv, NC, C, Dv}) * bf.reshape({B, Hv, NC, C, 1});

    auto cum = gf.reshape({B, Hv, NC, C}).cumsum(/*dim=*/3);
    auto cum_last = cum.select(3, C - 1);

    auto strictly_upper =
        torch::ones({C, C}, torch::TensorOptions().dtype(torch::kBool).device(q.device()))
            .triu(1);
    auto pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
                        .masked_fill(strictly_upper, -std::numeric_limits<double>::infinity())
                        .exp();
    auto ut = torch::matmul(kb, k4.transpose(-1, -2)) * pairwise;
    RefPreloop r;
    r.intra = torch::matmul(q4, k4.transpose(-1, -2)) * pairwise;
    auto decayed_kb = kb * cum.exp().unsqueeze(-1);

    r.u = torch::linalg_solve_triangular(ut, vb, /*upper=*/false, /*left=*/true,
                                          /*unitriangular=*/true);
    r.k_cum = torch::linalg_solve_triangular(ut, decayed_kb, /*upper=*/false,
                                              /*left=*/true, /*unitriangular=*/true);

    r.q_dec = q4 * cum.exp().unsqueeze(-1);
    r.k_dec = k4 * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1);
    r.chunk_decay = cum_last.exp();
    return r;
}
DeltaNetResult ref_chunk(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, const Tensor& initial_state, int64_t chunk_size,
                         double eps = 1e-6) {
    const int64_t B = q.size(0), T = q.size(1), Hq = q.size(2), Dk = q.size(3);
    const int64_t Hv = v.size(2), Dv = v.size(3);
    const int64_t rep = Hv / Hq;
    auto l2norm = [eps](const Tensor& t) {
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

    qf = qf.transpose(1, 2).contiguous();
    kf = kf.transpose(1, 2).contiguous();
    vf = vf.transpose(1, 2).contiguous();
    gf = gf.transpose(1, 2).contiguous();
    bf = bf.transpose(1, 2).contiguous();

    const int64_t C = chunk_size;
    const int64_t Tp = ((T + C - 1) / C) * C;
    const int64_t NC = Tp / C;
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
    auto kb = k4 * bf.reshape({B, Hv, NC, C, 1});
    auto vb = vf.reshape({B, Hv, NC, C, Dv}) * bf.reshape({B, Hv, NC, C, 1});

    auto cum = gf.reshape({B, Hv, NC, C}).cumsum(/*dim=*/3);
    auto cum_last = cum.select(3, C - 1);

    auto strictly_upper =
        torch::ones({C, C}, torch::TensorOptions().dtype(torch::kBool).device(q.device()))
            .triu(1);
    auto pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
                        .masked_fill(strictly_upper, -std::numeric_limits<double>::infinity())
                        .exp();
    auto ut = torch::matmul(kb, k4.transpose(-1, -2)) * pairwise;
    auto intra = torch::matmul(q4, k4.transpose(-1, -2)) * pairwise;
    auto decayed_kb = kb * cum.exp().unsqueeze(-1);

    auto u = torch::linalg_solve_triangular(ut, vb, /*upper=*/false, /*left=*/true,
                                            /*unitriangular=*/true);
    auto k_cum = torch::linalg_solve_triangular(ut, decayed_kb, /*upper=*/false,
                                                /*left=*/true, /*unitriangular=*/true);

    auto q_dec = q4 * cum.exp().unsqueeze(-1);
    auto k_dec = k4 * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1);
    auto chunk_decay = cum_last.exp();

    auto S = initial_state.defined() ? to_f32(initial_state).clone()
                                     : torch::zeros({B, Hv, Dk, Dv}, qf.options());
    auto out = torch::empty({B, Hv, NC, C, Dv}, qf.options());
    for (int64_t n = 0; n < NC; ++n) {
        auto v_new = u.select(2, n) - torch::matmul(k_cum.select(2, n), S);
        auto inter = torch::matmul(q_dec.select(2, n), S);
        out.select(2, n).copy_(inter + torch::matmul(intra.select(2, n), v_new));
        auto cd = chunk_decay.select(2, n).unsqueeze(-1).unsqueeze(-1);
        S = S * cd + torch::matmul(k_dec.select(2, n).transpose(-1, -2), v_new);
    }
    auto o = out.reshape({B, Hv, Tp, Dv}).narrow(2, 0, T).transpose(1, 2);
    return {o.contiguous().to(q.scalar_type()), S};
}

// ---------------------------------------------------------------------------
// 输入
// ---------------------------------------------------------------------------
struct Inputs {
    Tensor q, k, v, g, beta, state;  // state 未定义 = 零初态
};

Inputs make_inputs(int64_t T, int64_t Hv, int64_t Hq, int64_t seed, bool with_state,
                   torch::Device dev) {
    Inputs in;
    torch::manual_seed(seed);
    const int64_t D = 128;
    in.q = torch::randn({1, T, Hq, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
    in.k = torch::randn({1, T, Hq, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
    in.v = torch::randn({1, T, Hv, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
    in.g = -torch::rand({1, T, Hv}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    in.beta = torch::rand({1, T, Hv}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (with_state) {
        in.state = torch::randn({1, Hv, D, D}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    }
    return in;
}

struct Metrics {
    double cos, max_abs, ref_abs, rel;
};

Metrics compare_tensor(const Tensor& a, const Tensor& b) {
    auto x = to_f32(a).to(torch::kDouble).flatten();
    auto y = to_f32(b).to(torch::kDouble).flatten();
    TORCH_CHECK(x.numel() == y.numel(), "size mismatch ", x.numel(), " vs ", y.numel());
    Metrics m;
    m.cos = at::dot(x, y).item<double>() /
            (std::sqrt(at::dot(x, x).item<double>()) * std::sqrt(at::dot(y, y).item<double>()));
    m.max_abs = (x - y).abs().max().item<double>();
    m.ref_abs = y.abs().max().item<double>();
    m.rel = at::norm(x - y).item<double>() / at::norm(y).item<double>();
    return m;
}

void report(const char* name, const Metrics& mo, const Metrics& ms) {
    std::printf("  %-28s o: cos %.6f max_abs %.3e (ref max %.3e) rel %.3e | S: cos %.6f max_abs %.3e "
                "(ref max %.3e) rel %.3e\n",
                name, mo.cos, mo.max_abs, mo.ref_abs, mo.rel, ms.cos, ms.max_abs, ms.ref_abs,
                ms.rel);
    std::fflush(stdout);
}

bool run_correct(torch::Device dev, bool quick) {
    bool ok = true;
    struct Case {
        const char* name;
        int64_t T, Hv, Hq, C;
        bool with_state;
    };
    std::vector<Case> cases = {
        {"T=4096 Hv=32 Hq=16 C=64 zero", 4096, 32, 16, 64, false},
        {"T=4096 Hv=32 Hq=16 C=64 state", 4096, 32, 16, 64, true},
        {"T=4096 Hv=32 Hq=16 C=256 zero", 4096, 32, 16, 256, false},
        {"T=4096 Hv=32 Hq=16 C=256 state", 4096, 32, 16, 256, true},
        {"T=4096 Hv=32 Hq=16 C=128 state", 4096, 32, 16, 128, true},
    };
    if (!quick) {
        cases.push_back({"T=1000 Hv=8 Hq=8 C=64 pad", 1000, 8, 8, 64, true});
        cases.push_back({"T=1000 Hv=8 Hq=4 C=256 pad", 1000, 8, 4, 256, true});
        cases.push_back({"T=1000 Hv=8 Hq=4 C=128 pad", 1000, 8, 4, 128, true});
        cases.push_back({"T=65536 Hv=32 Hq=16 C=64 long", 65536, 32, 16, 64, false});
        cases.push_back({"T=65536 Hv=32 Hq=16 C=256 long", 65536, 32, 16, 256, false});
        cases.push_back({"T=65536 Hv=32 Hq=16 C=128 long", 65536, 32, 16, 128, false});
    }
#if defined(QWEN4_ENABLE_GDN_CHUNK_KERNEL)
    std::printf("fused gdn chunk kernel: %s\n",
                qwen4::kernels::gdn_chunk_cuda_available() ? "available (C=128/256)" : "disabled");
#endif
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
    std::printf("fused gdn preloop kernel: %s\n",
                qwen4::kernels::gdn_preloop_cuda_available() ? "available (C=128)" : "disabled");
#endif
    for (const auto& c : cases) {
        auto in = make_inputs(c.T, c.Hv, c.Hq, 1234, c.with_state, dev);
        auto ref = ref_chunk(in.q, in.k, in.v, in.g, in.beta, in.state, c.C);
        auto out = qwen4::ops::chunk_gated_delta_rule(in.q, in.k, in.v, in.g, in.beta, in.state, c.C);
        auto mo = compare_tensor(out.o, ref.o);
        auto ms = compare_tensor(out.state, ref.state);
        report(c.name, mo, ms);
        // 验收门：o/S cosine >= 0.9999，且 fp32 状态 S 的 max_abs <= 1e-3（相对 state 量级）。
        // o 以 bf16 返回，非逐位一致的 fp32 结果会带来 1 ulp（~3.9e-3）的舍入翻转，这是输出
        // dtype 决定的，所以 max_abs 只对 S 设门。
        ok = ok && mo.cos >= 0.9999 && ms.cos >= 0.9999 && ms.max_abs <= 1e-3;
    }
    std::printf("correct: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// 前置段 kernel 的 6 个输出逐个 vs fp32 参考中间量。门限：cos >= 0.9999 且 max_abs <= 1e-3。
bool run_inter(torch::Device dev) {
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
    struct Case {
        const char* name;
        int64_t T, Hv, Hq;
        bool bf16_beta;
    };
    const std::vector<Case> cases = {
        {"T=4096 Hv=32 Hq=16", 4096, 32, 16, false},
        {"T=1000 Hv=8 Hq=4 pad", 1000, 8, 4, true},   // 非整块 + bf16 beta（模型口径）
        {"T=65536 Hv=32 Hq=16 long", 65536, 32, 16, false},
    };
    bool ok = true;
    for (const auto& c : cases) {
        auto in = make_inputs(c.T, c.Hv, c.Hq, 1234, false, dev);
        if (c.bf16_beta) in.beta = in.beta.to(torch::kBFloat16);
        auto ref = ref_preloop(in.q, in.k, in.v, in.g, in.beta, 128);
        qwen4::kernels::GdnPreloopOut out;
        TORCH_CHECK(qwen4::kernels::gdn_preloop_run(in.q, in.k, in.v, in.g, in.beta, 1e-6, 128, out),
                    "gdn_preloop_run rejected these inputs");
        struct Item {
            const char* name;
            const Tensor* a;
            const Tensor* b;
        };
        const Item items[] = {{"u", &out.u, &ref.u},
                              {"k_cum", &out.k_cum, &ref.k_cum},
                              {"q_dec", &out.q_dec, &ref.q_dec},
                              {"k_dec", &out.k_dec, &ref.k_dec},
                              {"intra", &out.intra, &ref.intra},
                              {"chunk_decay", &out.chunk_decay, &ref.chunk_decay}};
        std::printf("inter %s C=128:\n", c.name);
        for (const auto& it : items) {
            const Metrics m = compare_tensor(*it.a, *it.b);
            const double rel_max = m.max_abs / std::max(1.0, m.ref_abs);
            const bool pass = m.cos >= 0.9999 && m.max_abs <= 1e-3;
            std::printf("  %-12s cos %.7f max_abs %.3e (ref max %.3e, rel %.3e) rel-norm %.3e %s\n",
                        it.name, m.cos, m.max_abs, m.ref_abs, rel_max, m.rel, pass ? "ok" : "FAIL");
            ok = ok && pass;
            // QWEN4_GDN_DEBUG=1：打印最大差异所在的 (b,h,nc,row) 整行前 16 列，便于定位布局错误。
            if (!pass && std::getenv("QWEN4_GDN_DEBUG")) {
                auto d = (to_f32(*it.a) - to_f32(*it.b)).abs();
                const int64_t idx = d.flatten().argmax().item<int64_t>();
                auto a5 = to_f32(*it.a).reshape({-1, it.a->size(-1)}), b5 = to_f32(*it.b).reshape({-1, it.a->size(-1)});
                const int64_t row = idx / it.a->size(-1);
                std::printf("    max-diff flat row %lld (nc %lld row %lld) col %lld\n",
                            static_cast<long long>(row), static_cast<long long>(row / 128),
                            static_cast<long long>(row % 128), static_cast<long long>(idx % it.a->size(-1)));
                auto pr = [&](const Tensor& t) {
                    for (int cc = 0; cc < 8; ++cc) std::printf(" %10.3e", t[row][cc].item<double>());
                    std::printf("\n");
                };
                std::printf("    got:"); pr(a5);
                std::printf("    ref:"); pr(b5);
                // 逐行（chunk 内 128 行，取 bh=0,nc=0）的 max|diff|
                auto d4 = d.reshape({-1, 128, it.a->size(-1)})[0];
                auto rowmax = std::get<0>(d4.abs().max(1));
                for (int rr = 0; rr < 128; rr += 8) std::printf(" %9.2e", rowmax[rr].item<double>());
                std::printf("\n");
            }
        }
        std::fflush(stdout);
        if (std::getenv("QWEN4_GDN_DEBUG")) break;
    }
    std::printf("inter: %s\n", ok ? "PASS" : "FAIL");
    return ok;
#else
    (void)dev;
    std::printf("inter: built without QWEN4_ENABLE_GDN_PRELOOP_KERNEL\n");
    return false;
#endif
}

double time_ms(const std::function<void()>& fn, int iters, int warmup = 2) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    std::vector<float> ms(iters);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0);
        fn();
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        cudaEventElapsedTime(&ms[i], ev0, ev1);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void run_perf(torch::Device dev, int64_t T, int iters) {
    for (int64_t C : {64, 128, 256}) {
        auto in = make_inputs(T, 32, 16, 7, false, dev);
        auto call = [&] {
            qwen4::ops::chunk_gated_delta_rule(in.q, in.k, in.v, in.g, in.beta, in.state, C);
        };
        // 同一次运行内的 A/B：串行循环回退 = 关融合循环 kernel；改造前路径 = 两个 kernel 都关。
        setenv("QWEN4_GDN_KERNEL", "0", 1);
        setenv("QWEN4_GDN_PRELOOP", "0", 1);
        double told = time_ms(call, std::max(1, iters / 2));
        setenv("QWEN4_GDN_PRELOOP", "1", 1);
        double tf = time_ms(call, std::max(1, iters / 2));
        setenv("QWEN4_GDN_KERNEL", "1", 1);
        double t = time_ms(call, iters);
        double tr = time_ms([&] { ref_chunk(in.q, in.k, in.v, in.g, in.beta, in.state, C); },
                            std::max(1, iters / 2));
        std::printf("perf T=%lld Hv=32 D=128 C=%lld: new %.2f ms | loop-kernel-only %.2f ms | "
                    "pre-change path %.2f ms | ref(fp32) %.2f ms\n",
                    static_cast<long long>(T), static_cast<long long>(C), t, tf, told, tr);
        std::fflush(stdout);
    }
}

// 只计时前置段 kernel 本身（gdn_preloop_run）：输入 bf16，输出 6 个 fp32 张量，每次重新分配。
void run_prekernel(torch::Device dev, int64_t T, int iters) {
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
    auto in = make_inputs(T, 32, 16, 7, false, dev);
    qwen4::kernels::GdnPreloopOut out;
    TORCH_CHECK(qwen4::kernels::gdn_preloop_run(in.q, in.k, in.v, in.g, in.beta, 1e-6, 128, out),
                "gdn_preloop_run rejected these inputs");
    double t = time_ms(
        [&] {
            qwen4::kernels::GdnPreloopOut o;
            qwen4::kernels::gdn_preloop_run(in.q, in.k, in.v, in.g, in.beta, 1e-6, 128, o);
        },
        iters);
    std::printf("prekern T=%lld C=128: preloop kernel %.2f ms (incl. output alloc)\n",
                static_cast<long long>(T), t);
    std::fflush(stdout);
#else
    (void)dev; (void)T; (void)iters;
    std::printf("prekern: built without QWEN4_ENABLE_GDN_PRELOOP_KERNEL\n");
#endif
}

// 原 fp32 实现的分阶段计时。
void run_breakdown(torch::Device dev, int64_t T, int64_t C) {
    struct Stamp {
        std::string name;
        float ms;
    };
    std::vector<Stamp> stamps;
    auto mark = [&](const char* name, cudaEvent_t a, cudaEvent_t b) {
        float m;
        cudaEventElapsedTime(&m, a, b);
        stamps.push_back({name, m});
    };
    for (int it = 0; it < 3; ++it) {
        stamps.clear();
        auto in = make_inputs(T, 32, 16, 7, false, dev);
        cudaEvent_t ev[16];
        for (auto& e : ev) cudaEventCreate(&e);
        int n = 0;
        auto rec = [&]() {
            cudaEventRecord(ev[n]);
            return n++;
        };
        int e0 = rec();
        const int64_t B = 1, Hv = 32, Dk = 128, Dv = 128, eps = 0;
        auto l2norm = [](const Tensor& t) {
            auto nn = (t * t).sum(/*dim=*/-1, /*keepdim=*/true);
            return t * torch::rsqrt(nn + 1e-6);
        };
        auto qf = l2norm(to_f32(in.q)).repeat_interleave(2, 2).transpose(1, 2).contiguous();
        auto kf = l2norm(to_f32(in.k)).repeat_interleave(2, 2).transpose(1, 2).contiguous();
        auto vf = to_f32(in.v).transpose(1, 2).contiguous();
        auto gf = to_f32(in.g).transpose(1, 2).contiguous();
        auto bf = to_f32(in.beta).transpose(1, 2).contiguous();
        const int64_t NC = T / C;
        int e1 = rec();
        auto q4 = qf.reshape({B, Hv, NC, C, Dk});
        auto k4 = kf.reshape({B, Hv, NC, C, Dk});
        auto kb = k4 * bf.reshape({B, Hv, NC, C, 1});
        auto vb = vf.reshape({B, Hv, NC, C, Dv}) * bf.reshape({B, Hv, NC, C, 1});
        auto cum = gf.reshape({B, Hv, NC, C}).cumsum(3);
        auto cum_last = cum.select(3, C - 1);
        auto strictly_upper =
            torch::ones({C, C}, torch::TensorOptions().dtype(torch::kBool).device(dev)).triu(1);
        auto pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
                            .masked_fill(strictly_upper, -std::numeric_limits<double>::infinity())
                            .exp();
        int e2 = rec();
        auto ut = torch::matmul(kb, k4.transpose(-1, -2)) * pairwise;
        int e3 = rec();
        auto intra = torch::matmul(q4, k4.transpose(-1, -2)) * pairwise;
        int e4 = rec();
        auto decayed_kb = kb * cum.exp().unsqueeze(-1);
        auto u = torch::linalg_solve_triangular(ut, vb, false, true, true);
        int e5 = rec();
        auto k_cum = torch::linalg_solve_triangular(ut, decayed_kb, false, true, true);
        int e6 = rec();
        auto q_dec = q4 * cum.exp().unsqueeze(-1);
        auto k_dec = k4 * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1);
        auto chunk_decay = cum_last.exp();
        int e7 = rec();
        auto S = torch::zeros({B, Hv, Dk, Dv}, qf.options());
        auto out = torch::empty({B, Hv, NC, C, Dv}, qf.options());
        for (int64_t i = 0; i < NC; ++i) {
            auto v_new = u.select(2, i) - torch::matmul(k_cum.select(2, i), S);
            auto inter = torch::matmul(q_dec.select(2, i), S);
            out.select(2, i).copy_(inter + torch::matmul(intra.select(2, i), v_new));
            auto cd = chunk_decay.select(2, i).unsqueeze(-1).unsqueeze(-1);
            S = S * cd + torch::matmul(k_dec.select(2, i).transpose(-1, -2), v_new);
        }
        int e8 = rec();
        auto o = out.reshape({B, Hv, T, Dv}).transpose(1, 2).contiguous();
        int e9 = rec();
        cudaEventSynchronize(ev[e9]);
        if (it == 2) {
            mark("norm+transpose", ev[e0], ev[e1]);
            mark("kb/vb/cum/pairwise", ev[e1], ev[e2]);
            mark("ut", ev[e2], ev[e3]);
            mark("intra", ev[e3], ev[e4]);
            mark("solve u", ev[e4], ev[e5]);
            mark("solve k_cum", ev[e5], ev[e6]);
            mark("q_dec/k_dec", ev[e6], ev[e7]);
            mark("serial loop", ev[e7], ev[e8]);
            mark("out transpose", ev[e8], ev[e9]);
        }
        for (auto& e : ev) cudaEventDestroy(e);
    }
    std::printf("breakdown of original fp32 impl, T=%lld C=%lld (3rd run):\n",
                static_cast<long long>(T), static_cast<long long>(C));
    double total = 0;
    for (const auto& s : stamps) {
        std::printf("  %-22s %8.2f ms\n", s.name.c_str(), s.ms);
        total += s.ms;
    }
    std::printf("  %-22s %8.2f ms\n", "total", total);
    // 再测两次稳态总时长
    for (int it = 0; it < 2; ++it) {
        auto in = make_inputs(T, 32, 16, 7, false, dev);
        double t = time_ms([&] { ref_chunk(in.q, in.k, in.v, in.g, in.beta, in.state, C); }, 3);
        std::printf("  steady-state total: %.2f ms\n", t);
    }
}

// 只计时融合 kernel 本身（gdn_chunk_run）：用 torch 算子把输入准备一次，再反复调用。
// 用于把"串行循环"部分与函数其余部分分开看。
void run_kernel_only(torch::Device dev, int64_t T, int iters) {
#if defined(QWEN4_ENABLE_GDN_CHUNK_KERNEL)
    for (int64_t C : {128, 256}) {
        const int64_t B = 1, Hv = 32, D = 128, NC = T / C;
        auto in = make_inputs(T, 32, 16, 7, false, dev);
        auto l2norm = [](const Tensor& t) {
            auto nn = (t * t).sum(/*dim=*/-1, /*keepdim=*/true);
            return t * torch::rsqrt(nn + 1e-6);
        };
        auto qf = l2norm(to_f32(in.q)).repeat_interleave(2, 2).transpose(1, 2).contiguous();
        auto kf = l2norm(to_f32(in.k)).repeat_interleave(2, 2).transpose(1, 2).contiguous();
        auto vf = to_f32(in.v).transpose(1, 2).contiguous();
        auto gf = to_f32(in.g).transpose(1, 2).contiguous();
        auto bf = to_f32(in.beta).transpose(1, 2).contiguous();
        auto q4 = qf.reshape({B, Hv, NC, C, D}), k4 = kf.reshape({B, Hv, NC, C, D});
        auto kb = k4 * bf.reshape({B, Hv, NC, C, 1});
        auto vb = vf.reshape({B, Hv, NC, C, D}) * bf.reshape({B, Hv, NC, C, 1});
        auto cum = gf.reshape({B, Hv, NC, C}).cumsum(3);
        auto cum_last = cum.select(3, C - 1);
        auto strictly_upper =
            torch::ones({C, C}, torch::TensorOptions().dtype(torch::kBool).device(dev)).triu(1);
        auto pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3))
                            .masked_fill(strictly_upper, -std::numeric_limits<double>::infinity())
                            .exp();
        auto ut = torch::matmul(kb, k4.transpose(-1, -2)) * pairwise;
        auto intra = torch::matmul(q4, k4.transpose(-1, -2)) * pairwise;
        auto decayed_kb = kb * cum.exp().unsqueeze(-1);
        auto u = torch::linalg_solve_triangular(ut, vb, false, true, true);
        auto k_cum = torch::linalg_solve_triangular(ut, decayed_kb, false, true, true);
        auto q_dec = q4 * cum.exp().unsqueeze(-1);
        auto k_dec = k4 * (cum_last.unsqueeze(-1) - cum).exp().unsqueeze(-1);
        auto chunk_decay = cum_last.exp();
        auto S = torch::zeros({B, Hv, D, D}, qf.options());
        auto out = torch::empty({B, Hv, NC, C, D}, qf.options());
        TORCH_CHECK(qwen4::kernels::gdn_chunk_run(u, k_cum, q_dec, k_dec, intra, chunk_decay, S, out),
                    "gdn_chunk_run rejected these inputs");
        double t = time_ms(
            [&] { qwen4::kernels::gdn_chunk_run(u, k_cum, q_dec, k_dec, intra, chunk_decay, S, out); },
            iters);
        std::printf("kern T=%lld C=%lld: fused loop kernel %.2f ms\n", static_cast<long long>(T),
                    static_cast<long long>(C), t);
        std::fflush(stdout);
    }
#else
    (void)dev; (void)T; (void)iters;
    std::printf("kern: built without QWEN4_ENABLE_GDN_CHUNK_KERNEL\n");
#endif
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "correct";
    torch::Device dev(torch::kCUDA, 0);
    c10::cuda::set_device(0);
    if (mode == "correct") {
        bool ok = run_correct(dev, argc > 2 && std::strcmp(argv[2], "quick") == 0);
        return ok ? 0 : 1;
    }
    if (mode == "perf") {
        run_perf(dev, argc > 2 ? std::atoll(argv[2]) : 65536, argc > 3 ? std::atoi(argv[3]) : 10);
        return 0;
    }
    if (mode == "inter") {
        bool ok = run_inter(dev);
        return ok ? 0 : 1;
    }
    if (mode == "prekern") {
        run_prekernel(dev, argc > 2 ? std::atoll(argv[2]) : 65536, argc > 3 ? std::atoi(argv[3]) : 10);
        return 0;
    }
    if (mode == "predbg") {  // QWEN4_GDN_PRELOOP_DEBUG=1|2：打印 u 块 0 的前几行与期望值
#if defined(QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
        auto in = make_inputs(512, 32, 16, 1234, false, dev);
        qwen4::kernels::GdnPreloopOut out;
        qwen4::kernels::gdn_preloop_run(in.q, in.k, in.v, in.g, in.beta, 1e-6, 128, out);
        auto u0 = to_f32(out.u)[0][0][0];
        auto pr = [&](const char* tag, const Tensor& t) {
            for (int r = 0; r < 16; ++r) {
                std::printf("%s %2d:", tag, r);
                for (int c = 0; c < 16; ++c) std::printf(" %8.4f", t[r][c].item<double>());
                std::printf("\n");
            }
        };
        pr("u", u0);
        auto v0 = to_f32(in.v)[0];  // [T, Hv, D]
        pr("v", v0.slice(0, 0, 16).select(1, 0));
        pr("k", to_f32(in.k)[0].slice(0, 0, 16).select(1, 0));
        pr("q", to_f32(in.q)[0].slice(0, 0, 16).select(1, 0));
        pr("v16", v0.slice(0, 0, 16).select(1, 0).slice(1, 16, 32));
        {
            auto flat = to_f32(in.v).view({-1});
            std::printf("v strides %lld %lld %lld %lld ptr %p; flat[4096..4103]:",
                        static_cast<long long>(in.v.stride(0)), static_cast<long long>(in.v.stride(1)),
                        static_cast<long long>(in.v.stride(2)), static_cast<long long>(in.v.stride(3)),
                        in.v.data_ptr());
            for (int c = 0; c < 8; ++c) std::printf(" %8.4f", flat[4096 + c].item<double>());
            std::printf("\nflat[8192..8199]:");
            for (int c = 0; c < 8; ++c) std::printf(" %8.4f", flat[8192 + c].item<double>());
            std::printf("\nflat[4224..4231] (v[1][1]):");
            for (int c = 0; c < 8; ++c) std::printf(" %8.4f", flat[4224 + c].item<double>());
            std::printf("\nflat[2112..2119]:");
            for (int c = 0; c < 8; ++c) std::printf(" %8.4f", flat[2112 + c].item<double>());
            std::printf("\nflat[128..135] (v[0][1]):");
            for (int c = 0; c < 8; ++c) std::printf(" %8.4f", flat[128 + c].item<double>());
            std::printf("\n");
        }
        auto bt = to_f32(in.beta)[0];
        std::printf("beta rows 0-2 (h=0):");
        for (int r = 0; r < 3; ++r) std::printf(" %9.3e", bt[r][0].item<double>());
        std::printf("\n");
#else
        std::printf("predbg: built without QWEN4_ENABLE_GDN_PRELOOP_KERNEL\n");
#endif
        return 0;
    }
    if (mode == "kern") {
        run_kernel_only(dev, argc > 2 ? std::atoll(argv[2]) : 65536, argc > 3 ? std::atoi(argv[3]) : 10);
        return 0;
    }
    if (mode == "breakdown") {
        run_breakdown(dev, argc > 2 ? std::atoll(argv[2]) : 65536, argc > 3 ? std::atoll(argv[3]) : 64);
        return 0;
    }
    std::fprintf(stderr, "usage: gdn_perf_test [correct|inter|perf|prekern|kern|breakdown] ...\n");
    return 2;
}
