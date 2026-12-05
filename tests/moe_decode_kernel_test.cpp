// decode MoE kernel（src/kernels/moe_decode.cu）正确性 + 性能测试。
//   正确性：随机权重/输入，N=1/4/12/32，对比 kernel 与 ops::moe_forward 的 gather+bmm 参考路径
//   性能：N=12 单层路由专家耗时，分段计时 gather（index_select）/ bmm，确认瓶颈后与 kernel 对比。
//
// 构建：CMake target moe_decode_kernel_test（需 QWEN4_ENABLE_CUDA_KERNELS=ON）。
// 运行：CUDA_VISIBLE_DEVICES=3 build-kernel/moe_decode_kernel_test [--bench 1,4,12,32] [--repeat 50]
// 模型级 A/B（排除 batch-vs-single 本身的分叉）：同一批序列喂同一批 token，逐步比较
//   kernel on / off 的 logits：
//   CUDA_VISIBLE_DEVICES=3 QWEN4_CUDA_GRAPH=0 build-kernel/moe_decode_kernel_test \
//       --model /models/Qwen4-35B-A3B --ab-batch 4 --ab-steps 8
#include "kernels/moe_decode.cuh"
#include "model.hpp"

#include <cuda_runtime.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    int64_t E, top_k, inter, hidden;
};

// 与 ops::moe_forward decode 分支相同的 gather+bmm 参考（返回 fp32 [N, hidden]）。
torch::Tensor reference_gather_bmm(const torch::Tensor& x2, const torch::Tensor& gate_up_w,
                                   const torch::Tensor& down_w, const torch::Tensor& topi,
                                   const torch::Tensor& topv, int64_t top_k, int64_t inter) {
    const int64_t N = x2.size(0), hidden = x2.size(1), K = N * top_k;
    auto idx = topi.reshape({K}).to(torch::kLong);
    auto gu_sel = gate_up_w.index_select(0, idx);
    auto dn_sel = down_w.index_select(0, idx);
    auto h = x2.unsqueeze(1).expand({N, top_k, hidden}).reshape({K, hidden});
    auto gu = torch::bmm(h.unsqueeze(1), gu_sel.transpose(1, 2)).squeeze(1);
    auto g = gu.narrow(1, 0, inter);
    auto u = gu.narrow(1, inter, inter);
    auto act = g * torch::sigmoid(g) * u;
    auto y = torch::bmm(act.unsqueeze(1), dn_sel.transpose(1, 2)).squeeze(1);
    y = y.to(torch::kFloat32) * topv.reshape({K, 1});
    return y.view({N, top_k, hidden}).sum(/*dim=*/1);
}

struct Diff {
    double max_abs, cos;
};

Diff compare(const torch::Tensor& a, const torch::Tensor& b) {
    auto af = a.to(torch::kFloat32).reshape({-1});
    auto bf = b.to(torch::kFloat32).reshape({-1});
    auto d = (af - bf).abs();
    const double max_abs = d.max().item<double>();
    const double na = af.norm().item<double>(), nb = bf.norm().item<double>();
    const double dot = af.dot(bf).item<double>();
    return {max_abs, dot / (na * nb + 1e-30)};
}

double time_ms(const std::function<void()>& fn, int repeat, int warmup = 5) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < repeat; ++i) fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / repeat;
}

std::vector<int64_t> parse_list(const std::string& s) {
    std::vector<int64_t> out;
    std::string cur;
    for (char c : s) {
        if (c == ',') {
            if (!cur.empty()) out.push_back(std::stoll(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(std::stoll(cur));
    return out;
}

int run(const Shape& sh, const std::vector<int64_t>& bench, int repeat, uint64_t seed) {
    auto dev = torch::Device(torch::kCUDA, 0);
    torch::manual_seed(seed);
    const double wstd = 0.02;
    // 权重按 [E, out, in] 行主序；gate_up 行 0..inter-1 是 gate，inter..2*inter-1 是 up。
    auto gate_w = torch::randn({sh.E, sh.hidden}, torch::dtype(torch::kFloat32)) * 0.5;
    auto gate_up_w = (torch::randn({sh.E, 2 * sh.inter, sh.hidden}) * wstd).to(torch::kBFloat16).to(dev);
    auto down_w = (torch::randn({sh.E, sh.hidden, sh.inter}) * wstd).to(torch::kBFloat16).to(dev);
    gate_w = gate_w.to(dev);
    const bool kernel_on = qwen4::kernels::moe_decode_available();

    int rc = 0;
    for (int64_t N : bench) {
        auto x = (torch::randn({N, sh.hidden}) * 1.0).to(torch::kBFloat16).to(dev);
        auto logits = torch::matmul(x.to(torch::kFloat32), gate_w.t());
        auto probs = torch::softmax(logits, -1);
        auto topk = torch::topk(probs, sh.top_k, -1);
        auto topv = std::get<0>(topk);
        auto topi = std::get<1>(topk);
        topv = topv / topv.sum(-1, true);
        const auto ref = reference_gather_bmm(x, gate_up_w, down_w, topi, topv, sh.top_k, sh.inter);
        if (kernel_on) {
            const auto out = qwen4::kernels::moe_decode_routed(x, gate_up_w, down_w, topi, topv,
                                                               sh.top_k, sh.inter, sh.hidden);
            const Diff d = compare(out, ref);
            const double ref_abs = ref.abs().max().item<double>();
            std::printf("N=%-3lld max_abs=%.3e (ref max|y|=%.3f) cosine=%.7f %s\n",
                        static_cast<long long>(N), d.max_abs, ref_abs, d.cos,
                        (d.max_abs <= 1e-2 && d.cos >= 0.9999) ? "OK" : "FAIL");
            if (!(d.max_abs <= 1e-2 && d.cos >= 0.9999)) rc = 1;
        }
        // 分段计时（N 单独给一次即可；对每个 N 都输出）。
        const int64_t K = N * sh.top_k;
        auto idx = topi.reshape({K}).to(torch::kLong);
        auto h = x.unsqueeze(1).expand({N, sh.top_k, sh.hidden}).reshape({K, sh.hidden});
        const double t_gather = time_ms([&] {
            auto gu_sel = gate_up_w.index_select(0, idx);
            auto dn_sel = down_w.index_select(0, idx);
        }, repeat);
        auto gu_sel = gate_up_w.index_select(0, idx);
        auto dn_sel = down_w.index_select(0, idx);
        const double t_bmm1 = time_ms(
            [&] { auto gu = torch::bmm(h.unsqueeze(1), gu_sel.transpose(1, 2)).squeeze(1); }, repeat);
        auto gu = torch::bmm(h.unsqueeze(1), gu_sel.transpose(1, 2)).squeeze(1);
        auto g = gu.narrow(1, 0, sh.inter);
        auto u = gu.narrow(1, sh.inter, sh.inter);
        auto act = g * torch::sigmoid(g) * u;
        const double t_bmm2 = time_ms(
            [&] { auto y = torch::bmm(act.unsqueeze(1), dn_sel.transpose(1, 2)).squeeze(1); }, repeat);
        const double t_ref = time_ms([&] { reference_gather_bmm(x, gate_up_w, down_w, topi, topv, sh.top_k, sh.inter); }, repeat);
        std::printf("       gather(index_select x2)=%.3f ms  bmm1=%.3f ms  bmm2=%.3f ms  | full gather+bmm=%.3f ms",
                    t_gather, t_bmm1, t_bmm2, t_ref);
        if (kernel_on) {
            const double t_k = time_ms([&] {
                qwen4::kernels::moe_decode_routed(x, gate_up_w, down_w, topi, topv, sh.top_k, sh.inter, sh.hidden);
            }, repeat);
            std::printf("  kernel=%.3f ms  speedup=%.2fx", t_k, t_ref / t_k);
        }
        std::printf("\n");
    }
    return rc;
}

std::vector<int64_t> make_prompt(int64_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> out(static_cast<size_t>(n));
    for (auto& t : out) t = static_cast<int64_t>(rng() % 99000 + 1000);
    return out;
}

int64_t argmax(const std::vector<float>& v) {
    int64_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int64_t>(i);
    }
    return best;
}

double top12_margin(const std::vector<float>& v) {
    float m1 = -1e30f, m2 = -1e30f;
    for (float x : v) {
        if (x > m1) {
            m2 = m1;
            m1 = x;
        } else if (x > m2) {
            m2 = x;
        }
    }
    return m1 - m2;
}

struct LogitsDiff {
    double cos, max_abs;
};

LogitsDiff logits_diff(const std::vector<float>& va, const std::vector<float>& vb) {
    double dot = 0, na = 0, nb = 0, mad = 0;
    for (size_t i = 0; i < va.size(); ++i) {
        dot += static_cast<double>(va[i]) * vb[i];
        na += static_cast<double>(va[i]) * va[i];
        nb += static_cast<double>(vb[i]) * vb[i];
        mad = std::max(mad, std::fabs(static_cast<double>(va[i]) - vb[i]));
    }
    return {dot / (std::sqrt(na * nb) + 1e-30), mad};
}

// 固定 prompt（token 1..64），贪心解码 new_tokens 步：kernel on / off 各一条独立轨迹，
// 打印 token 序列，并在两者 argmax 不同处给出 off 轨迹的 top1-top2 margin（并列点判定）。
int run_regress(const std::string& model_dir, int64_t new_tokens) {
    setenv("QWEN4_CUDA_GRAPH", "0", 1);
    auto set_kernel = [](bool on) { setenv("QWEN4_NO_MOE_DECODE_KERNEL", on ? "0" : "1", 1); };
    qwen4::EngineOptions opts;
    opts.device = "cuda";
    qwen4::Engine engine(model_dir, opts);
    engine.load_weights();
    std::vector<int64_t> prompt;
    for (int64_t i = 1; i <= 64; ++i) prompt.push_back(i);
    std::vector<std::vector<int64_t>> seqs(2);
    std::vector<int64_t> cur(2, -1);
    // off 轨迹每步的 top1-top2 margin：decide[s] 是决定 token seq[s] 的那次前向（s=0 为 prefill）。
    std::vector<double> decide_margin(1, 0.0);
    qwen4::DecodeState s_on = engine.create_state(), s_off = engine.create_state();
    set_kernel(true);
    cur[0] = argmax(engine.forward_prefill(prompt, s_on));
    set_kernel(false);
    auto l0 = engine.forward_prefill(prompt, s_off);
    cur[1] = argmax(l0);
    decide_margin[0] = top12_margin(l0);
    for (int64_t s = 0; s < new_tokens; ++s) {
        set_kernel(true);
        seqs[0].push_back(cur[0]);
        auto la = engine.forward_step(cur[0], s_on);
        set_kernel(false);
        seqs[1].push_back(cur[1]);
        auto lo = engine.forward_step(cur[1], s_off);
        decide_margin.push_back(top12_margin(lo));
        cur[0] = argmax(la);
        cur[1] = argmax(lo);
    }
    for (int r = 0; r < 2; ++r) {
        std::printf("[regress] kernel=%s:", r == 0 ? "on " : "off");
        for (auto t : seqs[static_cast<size_t>(r)]) std::printf(" %lld", static_cast<long long>(t));
        std::printf("\n");
    }
    int64_t first_diff = -1;
    for (size_t i = 0; i < seqs[0].size(); ++i) {
        if (seqs[0][i] != seqs[1][i]) {
            first_diff = static_cast<int64_t>(i);
            break;
        }
    }
    if (first_diff < 0) {
        std::printf("[regress] no divergence in %lld tokens\n", static_cast<long long>(new_tokens));
    } else {
        const size_t fd = static_cast<size_t>(first_diff);
        // kernel on 是否只是多插了一个 token：on[fd+1:] 与 off[fd:] 对齐。
        bool shift1 = fd + 1 < seqs[0].size();
        for (size_t i = 0; shift1 && fd + 1 + i < seqs[0].size(); ++i) {
            shift1 = seqs[0][fd + 1 + i] == seqs[1][fd + i];
        }
        std::printf("[regress] first divergence at step %lld: on=%lld off=%lld; off top1-top2 margin at that decision=%.4f; "
                    "on == off with one extra token inserted here: %s\n",
                    static_cast<long long>(first_diff),
                    static_cast<long long>(seqs[0][fd]), static_cast<long long>(seqs[1][fd]),
                    decide_margin[fd], shift1 ? "yes" : "no");
    }
    return 0;
}

// 三组独立 state，同一批 prompt（各自独立 prefill），之后每步喂同一批 token（以 kernel-on 的贪心为准）：
//   sa: kernel on,  forward_step_batch（N=B）
//   sb: kernel off, forward_step_batch（N=B）        → on-vs-off：本 kernel 数值的影响
//   sc: kernel off, forward_step（N=1，单序列）      → off(batch)-vs-off(single)：模型自身 batch 形状
//                                                      带来的噪声底（batch_decode_test --check 的口径）
int run_model_ab(const std::string& model_dir, int64_t B, int64_t steps, int64_t prompt_len) {
    setenv("QWEN4_CUDA_GRAPH", "0", 1);  // eager：环境变量逐步生效，各组不共享 graph
    auto set_kernel = [](bool on) { setenv("QWEN4_NO_MOE_DECODE_KERNEL", on ? "0" : "1", 1); };
    qwen4::EngineOptions opts;
    opts.device = "cuda";
    qwen4::Engine engine(model_dir, opts);
    engine.load_weights();
    std::vector<qwen4::DecodeState> sa, sb, sc;
    std::vector<int64_t> toks(static_cast<size_t>(B));
    double prefill_self_min_cos = 1.0;
    for (int64_t b = 0; b < B; ++b) {
        sa.push_back(engine.create_state());
        sb.push_back(engine.create_state());
        sc.push_back(engine.create_state());
        const auto prompt = make_prompt(prompt_len, 1234 + static_cast<uint64_t>(b));
        set_kernel(true);
        const auto la = engine.forward_prefill(prompt, sa.back());
        set_kernel(false);
        const auto lb = engine.forward_prefill(prompt, sb.back());
        const auto lc = engine.forward_prefill(prompt, sc.back());
        prefill_self_min_cos = std::min(prefill_self_min_cos, logits_diff(lb, lc).cos);  // off vs off，同为 N=64
        toks[static_cast<size_t>(b)] = argmax(la);
    }
    std::printf("[model-ab] B=%lld prompt_len=%lld steps=%lld  prefill off-vs-off (two runs) min cosine=%.7f\n",
                static_cast<long long>(B), static_cast<long long>(prompt_len),
                static_cast<long long>(steps), prefill_self_min_cos);
    int64_t mism_on_off = 0, mism_base = 0;
    for (int64_t s = 0; s < steps; ++s) {
        set_kernel(true);
        const auto la = engine.forward_step_batch(toks, sa);
        set_kernel(false);
        const auto lb = engine.forward_step_batch(toks, sb);
        std::vector<std::vector<float>> lc(static_cast<size_t>(B));
        for (int64_t b = 0; b < B; ++b) {
            lc[static_cast<size_t>(b)] = engine.forward_step(toks[static_cast<size_t>(b)], sc[static_cast<size_t>(b)]);
        }
        LogitsDiff on_off{1.0, 0.0}, base{1.0, 0.0};
        int64_t step_on_off = 0, step_base = 0;
        for (int64_t b = 0; b < B; ++b) {
            const auto d1 = logits_diff(la[static_cast<size_t>(b)], lb[static_cast<size_t>(b)]);
            const auto d2 = logits_diff(lb[static_cast<size_t>(b)], lc[static_cast<size_t>(b)]);
            on_off.cos = std::min(on_off.cos, d1.cos);
            on_off.max_abs = std::max(on_off.max_abs, d1.max_abs);
            base.cos = std::min(base.cos, d2.cos);
            base.max_abs = std::max(base.max_abs, d2.max_abs);
            const int64_t am_on = argmax(la[static_cast<size_t>(b)]), am_off = argmax(lb[static_cast<size_t>(b)]),
                          am_single = argmax(lc[static_cast<size_t>(b)]);
            if (am_on != am_off) {
                ++step_on_off;
                std::printf("[model-ab]   step %lld seq %lld on-vs-off argmax: on=%lld off=%lld (on margin %.3f)\n",
                            static_cast<long long>(s), static_cast<long long>(b),
                            static_cast<long long>(am_on), static_cast<long long>(am_off),
                            top12_margin(la[static_cast<size_t>(b)]));
            }
            if (am_off != am_single) {
                ++step_base;
                std::printf("[model-ab]   step %lld seq %lld off-batch-vs-off-single argmax: batch=%lld single=%lld (batch margin %.3f)\n",
                            static_cast<long long>(s), static_cast<long long>(b),
                            static_cast<long long>(am_off), static_cast<long long>(am_single),
                            top12_margin(lb[static_cast<size_t>(b)]));
            }
        }
        mism_on_off += step_on_off;
        mism_base += step_base;
        std::printf("[model-ab] step %lld: on-vs-off min cos=%.7f max|diff|=%.3e argmax diff=%lld | noise floor off-batch-vs-off-single min cos=%.7f max|diff|=%.3e argmax diff=%lld\n",
                    static_cast<long long>(s), on_off.cos, on_off.max_abs, static_cast<long long>(step_on_off),
                    base.cos, base.max_abs, static_cast<long long>(step_base));
        for (int64_t b = 0; b < B; ++b) {
            toks[static_cast<size_t>(b)] = argmax(la[static_cast<size_t>(b)]);  // 以 kernel-on 轨迹做 teacher forcing
        }
    }
    std::printf("[model-ab] total argmax diffs: on-vs-off=%lld, noise floor=%lld, of %lld\n",
                static_cast<long long>(mism_on_off), static_cast<long long>(mism_base),
                static_cast<long long>(steps * B));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int64_t> bench{1, 4, 12, 32};
    int repeat = 50;
    int64_t ab_batch = 0, ab_steps = 8, ab_prompt_len = 64, regress_tokens = 0;
    std::string model_dir;
    Shape sh{256, 8, 512, 2048};
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s 需要参数\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--bench") bench = parse_list(need("--bench"));
        else if (a == "--repeat") repeat = std::stoi(need("--repeat"));
        else if (a == "--model") model_dir = need("--model");
        else if (a == "--ab-batch") ab_batch = std::stoll(need("--ab-batch"));
        else if (a == "--ab-steps") ab_steps = std::stoll(need("--ab-steps"));
        else if (a == "--ab-prompt-len") ab_prompt_len = std::stoll(need("--ab-prompt-len"));
        else if (a == "--regress") regress_tokens = std::stoll(need("--regress"));
        else if (a == "--shape") {
            auto v = parse_list(need("--shape"));  // E,top_k,inter,hidden
            sh = Shape{v[0], v[1], v[2], v[3]};
        } else {
            std::fprintf(stderr, "未知参数 %s\n", a.c_str());
            return 2;
        }
    }
    TORCH_CHECK(torch::cuda::is_available(), "需要 CUDA");
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device=%s  E=%lld top_k=%lld inter=%lld hidden=%lld  kernel=%s\n",
                prop.name, static_cast<long long>(sh.E),
                static_cast<long long>(sh.top_k), static_cast<long long>(sh.inter),
                static_cast<long long>(sh.hidden), qwen4::kernels::moe_decode_available() ? "on" : "off");
    if (regress_tokens > 0) return run_regress(model_dir, regress_tokens);
    if (!model_dir.empty()) return run_model_ab(model_dir, ab_batch, ab_steps, ab_prompt_len);
    return run(sh, bench, repeat, 1234);
}
