// MoE 分组 prefill（qwen4::moe::grouped_prefill）vs 原 prefill 分支逐专家循环：数值对比 + 单函数性能。
// 不进 ctest：需要 CUDA bf16，64K 一次约需 8 GB 空闲显存。
//
// 用法：moe_perf_test [--device cuda:0] [--N 65536] [--E 256] [--K 8] [--H 2048] [--I 512]
//                     [--skew 0.0] [--iters 10] [--sweep a,b,c] [--min-tokens N] [--no-sweep]
//   --skew        路由 logits 上每专家偏置的标准差：0 = 近似均匀路由，>0 制造热门专家。
//   --sweep       额外跑这些 N（grouped 与参考循环都计时并比数值）；默认 1024 到 N 之间按 2 倍递增。
//   --min-tokens  grouped 路径的最小 N（QWEN4_MOE_GROUPED_MIN），默认取实现里的值。
// 退出码：max_abs > 1e-2 或 cosine < 0.9999、或 N >= min-tokens 时 grouped 未启用，则为 1。
#include "moe_grouped.hpp"
#include "ops.hpp"

#include <torch/torch.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using torch::Tensor;

namespace {

struct Sizes {
    int64_t N = 65536, E = 256, K = 8, H = 2048, I = 512;
};

struct Problem {
    Tensor x, gate_w, guw, dw;  // x [N,H] bf16, gate_w [E,H] bf16, guw [E,2I,H], dw [E,H,I]
    Tensor topi, topv;          // [N,K]
    std::vector<int64_t> counts;
};

Tensor rand_bf16(torch::IntArrayRef shape, double scale, int64_t seed) {
    torch::manual_seed(static_cast<uint64_t>(seed));  // 种子各设备默认 generator
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    return (torch::randn(shape, f32) * scale).to(torch::kBFloat16);
}

// 与 ops::moe_forward 的 router 相同：x @ gate^T -> fp32 softmax -> top-k -> 归一化。
Problem make_problem(const Sizes& s, double skew) {
    Problem p;
    p.x = rand_bf16({s.N, s.H}, 0.5, 1);
    p.gate_w = rand_bf16({s.E, s.H}, 0.02, 2);
    p.guw = rand_bf16({s.E, 2 * s.I, s.H}, 0.02, 3);
    p.dw = rand_bf16({s.E, s.H, s.I}, 0.02, 4);
    auto logits = torch::matmul(p.x, p.gate_w.t()).to(torch::kFloat32);
    if (skew > 0) {
        torch::manual_seed(5);
        logits = logits + torch::randn({s.E}, logits.options()) * skew;
    }
    auto probs = torch::softmax(logits, -1);
    auto topk = torch::topk(probs, s.K, -1);
    p.topv = std::get<0>(topk);
    p.topi = std::get<1>(topk);
    p.topv = p.topv / p.topv.sum(-1, true);
    auto flat = p.topi.reshape({-1}).to(torch::kLong);
    auto c = torch::bincount(flat, {}, s.E).to(torch::kCPU);
    const int64_t* cp = c.data_ptr<int64_t>();
    p.counts.assign(cp, cp + s.E);
    return p;
}

// ops::moe_forward 原 prefill 分支的逐专家循环（参考实现，勿改）。
Tensor reference_loop(const Problem& p, int64_t K, int64_t I, int64_t H) {
    const int64_t N = p.x.size(0);
    const int64_t E = p.guw.size(0);
    auto out_acc = torch::zeros({N, H}, p.topv.options());
    auto flat = p.topi.reshape({-1}).to(torch::kLong);
    auto order = torch::argsort(flat, /*stable=*/true);
    auto tok = order.div(K, "trunc");
    auto w_all = p.topv.reshape({-1}).index_select(0, order);
    auto h_all = p.x.index_select(0, tok);
    int64_t off = 0;
    for (int64_t e = 0; e < E; ++e) {
        const int64_t n = p.counts[static_cast<size_t>(e)];
        if (n == 0) continue;
        auto h = h_all.narrow(0, off, n);
        auto gu = torch::matmul(h, p.guw[e].t());
        auto g = gu.narrow(1, 0, I);
        auto u = gu.narrow(1, I, I);
        auto act = g * torch::sigmoid(g) * u;
        auto y = torch::matmul(act, p.dw[e].t()).to(torch::kFloat32);
        auto w = w_all.narrow(0, off, n).unsqueeze(-1);
        out_acc.index_add_(0, tok.narrow(0, off, n), y * w);
        off += n;
    }
    return out_acc;
}

void sync() { c10::cuda::device_synchronize(); }

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

template <class F>
double bench(F&& fn, int64_t iters, int64_t warm) {
    for (int64_t i = 0; i < warm; ++i) fn();
    sync();
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < iters; ++i) fn();
    sync();
    return ms_since(t0) / static_cast<double>(iters);
}

struct Diff {
    double max_abs = 0, cos = 1;
};

Diff compare(const Tensor& a, const Tensor& b) {
    const auto af = a.to(torch::kFloat32).flatten();
    const auto bf = b.to(torch::kFloat32).flatten();
    Diff d;
    d.max_abs = (af - bf).abs().max().item<double>();
    d.cos = (torch::dot(af, bf) / (af.norm() * bf.norm())).item<double>();
    return d;
}

int64_t peak_alloc(int64_t dev_index) {
    return static_cast<int64_t>(
        c10::cuda::CUDACachingAllocator::getDeviceStats(static_cast<c10::DeviceIndex>(dev_index))
            .allocated_bytes[0].peak);
}

void print_counts(const Problem& p, int64_t pairs) {
    std::vector<int64_t> s;
    int64_t nz = 0;
    for (int64_t c : p.counts) {
        if (c > 0) {
            s.push_back(c);
            ++nz;
        }
    }
    std::sort(s.begin(), s.end());
    const double avg = static_cast<double>(pairs) / static_cast<double>(p.counts.size());
    std::printf("[moe-perf]   routing: experts_with_tokens=%lld min=%lld p50=%lld p99=%lld max=%lld "
                "(avg %.0f, max/avg %.2f)\n",
                static_cast<long long>(nz), static_cast<long long>(s.front()),
                static_cast<long long>(s[s.size() / 2]),
                static_cast<long long>(s[std::min(s.size() - 1, s.size() - std::max<size_t>(1, nz / 100))]),
                static_cast<long long>(s.back()), avg, static_cast<double>(s.back()) / avg);
}

bool run_case(const Sizes& s, double skew, int64_t iters, int64_t min_tokens, int64_t dev_index,
              bool timing, bool hook_check) {
    Problem p = make_problem(s, skew);
    const int64_t pairs = s.N * s.K;
    std::printf("[moe-perf] N=%lld E=%lld K=%lld H=%lld I=%lld skew=%.2f\n",
                static_cast<long long>(s.N), static_cast<long long>(s.E), static_cast<long long>(s.K),
                static_cast<long long>(s.H), static_cast<long long>(s.I), skew);
    print_counts(p, pairs);

    const auto ref = [&] { return reference_loop(p, s.K, s.I, s.H); };
    Tensor r = ref();
    bool ok = true;
    if (s.N >= min_tokens) {
        c10::cuda::CUDACachingAllocator::resetPeakStats(static_cast<c10::DeviceIndex>(dev_index));
        bool used = false;
        Tensor g = qwen4::moe::grouped_prefill(p.x, p.guw, p.dw, p.topi, p.topv, s.K, s.I, s.H, &used);
        if (!used) {
            std::printf("[moe-perf]   FAIL: grouped_prefill returned used=false\n");
            return false;
        }
        TORCH_CHECK(g.scalar_type() == torch::kFloat32 && g.sizes() == r.sizes(),
                    "grouped_prefill 输出应为 [N, hidden] fp32");
        const Diff d = compare(g, r);
        const int64_t peak = peak_alloc(dev_index);
        ok = d.max_abs <= 1e-2 && d.cos >= 0.9999;
        std::printf("[moe-perf]   grouped vs reference: max_abs=%.3e cosine=%.7f  ref|max|=%.3f  %s\n",
                    d.max_abs, d.cos, r.abs().max().item<double>(), ok ? "ok" : "FAIL (tolerance)");
        if (timing) {
            const double t_ref = bench(ref, iters, 1);
            const double t_g = bench([&] { return qwen4::moe::grouped_prefill(p.x, p.guw, p.dw, p.topi, p.topv, s.K, s.I, s.H, &used); }, iters, 2);
            std::printf("[moe-perf]   time: reference_loop=%.2f ms  grouped_prefill=%.2f ms (%.2fx)  "
                        "peak alloc during grouped=%.0f MiB\n",
                        t_ref, t_g, t_ref / t_g, static_cast<double>(peak) / 1048576.0);
        }
        if (hook_check && skew == 0.0) {
            // 经 ops::moe_forward 的 prefill 钩子：共享专家权重置 0，输出应与 grouped 逐位一致；
            // 再把钩子关掉（QWEN4_MOE_GROUPED_MIN 抬高）跑原逐专家循环，应与参考循环逐位一致。
            // 只在 skew=0 时有意义：moe_forward 自己算 router，不知道测试注入的专家偏置。
            auto z = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
            auto zero_i_h = torch::zeros({s.I, s.H}, z);
            auto zero_h_i = torch::zeros({s.H, s.I}, z);
            auto zero_1_h = torch::zeros({1, s.H}, z);
            auto moe = [&] {
                return qwen4::ops::moe_forward(p.x, p.gate_w, p.guw, p.dw, zero_i_h, zero_i_h, zero_h_i,
                                               zero_1_h, s.E, s.K, s.I, s.H, true);
            };
            const Tensor via = moe();
            setenv("QWEN4_MOE_GROUPED_MIN", std::to_string(s.N + 1).c_str(), 1);
            const Tensor via_loop = moe();
            setenv("QWEN4_MOE_GROUPED_MIN", std::to_string(min_tokens).c_str(), 1);
            const Diff dh = compare(via, g.to(torch::kBFloat16).to(torch::kFloat32));
            const Diff dl = compare(via_loop, r.to(torch::kBFloat16).to(torch::kFloat32));
            const bool hook_ok = dh.max_abs == 0.0 && dl.max_abs == 0.0;
            std::printf("[moe-perf]   hook via ops::moe_forward: grouped max_abs=%.3e vs grouped, fallback loop "
                        "max_abs=%.3e vs reference  %s\n",
                        dh.max_abs, dl.max_abs, hook_ok ? "bit-exact" : "DIFFER");
            ok = ok && hook_ok;
        }
    } else {
        bool used = true;
        qwen4::moe::grouped_prefill(p.x, p.guw, p.dw, p.topi, p.topv, s.K, s.I, s.H, &used);
        std::printf("[moe-perf]   below min-tokens: used=%s (expected false)\n", used ? "true" : "false");
        ok = !used;
        if (timing) {
            const double t_ref = bench(ref, iters, 2);
            std::printf("[moe-perf]   time: reference_loop=%.2f ms (grouped disabled)\n", t_ref);
        }
    }
    return ok;
}

std::vector<int64_t> parse_list(const std::string& s) {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t c = s.find(',', pos);
        out.push_back(std::stoll(s.substr(pos, c == std::string::npos ? std::string::npos : c - pos)));
        if (c == std::string::npos) break;
        pos = c + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Sizes s;
    std::string device = "cuda:0";
    double skew = 0.0;
    int64_t iters = 10, min_tokens = -1;
    bool sweep = true;
    std::vector<int64_t> sweep_ns;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--device") device = need();
        else if (a == "--N") s.N = std::stoll(need());
        else if (a == "--E") s.E = std::stoll(need());
        else if (a == "--K") s.K = std::stoll(need());
        else if (a == "--H") s.H = std::stoll(need());
        else if (a == "--I") s.I = std::stoll(need());
        else if (a == "--skew") skew = std::stod(need());
        else if (a == "--iters") iters = std::stoll(need());
        else if (a == "--min-tokens") min_tokens = std::stoll(need());
        else if (a == "--no-sweep") sweep = false;
        else if (a == "--sweep") sweep_ns = parse_list(need());
        else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    const auto dev = torch::Device(device);
    TORCH_CHECK(dev.is_cuda(), "moe_perf_test 需要 --device cuda:N");
    c10::cuda::set_device(static_cast<c10::DeviceIndex>(dev.index()));
    if (min_tokens < 0) min_tokens = 65;  // 与实现默认值一致
    setenv("QWEN4_MOE_GROUPED_MIN", std::to_string(min_tokens).c_str(), 1);
    std::printf("[moe-perf] device=%s torch=%s\n", device.c_str(), TORCH_VERSION);

    const int64_t dev_index = dev.index();
    bool ok = true;
    ok = run_case(s, skew, iters, min_tokens, dev_index, /*timing=*/true, /*hook_check=*/true) && ok;

    if (sweep) {
        if (sweep_ns.empty()) {
            for (int64_t n = 1024; n < s.N; n *= 2) sweep_ns.push_back(n);
        }
        for (int64_t n : sweep_ns) {
            Sizes t = s;
            t.N = n;
            // 小 N 用更少迭代数即可；iters 随 N 放大，保证每次计时 ≥ 几十毫秒。
            const int64_t it = std::max<int64_t>(iters, std::min<int64_t>(200, 65536 * iters / std::max<int64_t>(1, n)));
            ok = run_case(t, skew, it, min_tokens, dev_index, /*timing=*/true, /*hook_check=*/false) && ok;
        }
    }
    std::printf("[moe-perf] %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
