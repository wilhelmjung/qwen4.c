// forward_step_batch_argmax 的正确性 / 性能测试（不进 CMake，单独编译）。
//
// 编译（在构建目录里，TORCH_DIR 为 torch.utils.cmake_prefix_path）：
//   g++ -std=c++20 -O2 -I src -I "$TORCH_DIR/../../include" \
//       -I "$TORCH_DIR/../../include/torch/csrc/api/include" \
//       tests/batch_decode_test.cpp src/model.cpp src/ops.cpp src/config.cpp \
//       src/safetensors.cpp -L "$TORCH_DIR/../../lib" -ltorch -ltorch_cpu -lc10 \
//       -o build/batch_decode_test
//
// 用法：
//   batch_decode_test --model DIR --device cuda:0 [--lens 32,48,64,64] [--steps 8]
//                      [--bench 1,4,12] [--repeat 20] [--no-check]
//                      [--prompt-ids "760,6511,314,9338,369|27336,85895,506"]
//
// 1) 正确性：B 个不同 prompt（长度可以不同）各自单独 prefill + N 步 forward_step
//    得到参考贪心 token 与每步 logits；另一组 state prefill 后走批处理：
//      a. teacher forcing：批处理每步喂与参考完全相同的 token，逐步比较 logits
//         （cosine / max|diff| / argmax）以及结束后的 DecodeState（GDN state、
//         conv 历史、KV cache）。这衡量的是一次前向本身的一致性。
//      b. 自由贪心：批处理用自己的 argmax 反馈，统计与参考 token 的分叉点，
//         并标出分叉处参考 logits 的 top1-top2 间隔（间隔很小的属于并列抖动）。
//      c. 对已绑定的批状态再各走一步 forward_step（单序列 API 作用于绑定状态）。
// 2) 性能：B=1/4/12 时批处理每步耗时，以及逐序列 forward_step 的串行基线。
#include "model.hpp"

#include <torch/torch.h>
#include <torch/csrc/autograd/profiler.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using qwen4::DecodeState;
using qwen4::Engine;
using qwen4::EngineOptions;

namespace {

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

std::vector<int64_t> make_prompt(int64_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> out(static_cast<size_t>(n));
    for (auto& t : out) t = static_cast<int64_t>(rng() % 99000 + 1000);
    return out;
}

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int64_t argmax(const std::vector<float>& v) {
    int64_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int64_t>(i);
    }
    return best;
}

// top1 - top2 间隔：衡量 argmax 是否处于并列抖动范围。
double top12_margin(const std::vector<float>& v) {
    float t1 = -1e30f, t2 = -1e30f;
    for (float x : v) {
        if (x > t1) {
            t2 = t1;
            t1 = x;
        } else if (x > t2) {
            t2 = x;
        }
    }
    return static_cast<double>(t1 - t2);
}

void logits_diff(const std::vector<float>& a, const std::vector<float>& b, double& cos,
                 double& max_abs) {
    double dot = 0, na = 0, nb = 0;
    max_abs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
        max_abs = std::max(max_abs, std::abs(x - y));
    }
    cos = dot / std::sqrt(na * nb);
}

// 两组 DecodeState 的逐层状态差异（取全层最大 abs diff）。
void state_diff(const DecodeState& a, const DecodeState& b, int64_t valid_kv,
                double& gdn_state_diff, double& gdn_conv_diff, double& kv_diff) {
    auto max_abs = [](const torch::Tensor& x, const torch::Tensor& y) {
        return (x.to(torch::kFloat32) - y.to(torch::kFloat32)).abs().max().item<double>();
    };
    for (size_t i = 0; i < a.gdn_state.size(); ++i) {
        if (!a.gdn_state[i].defined()) continue;
        gdn_state_diff = std::max(gdn_state_diff, max_abs(a.gdn_state[i], b.gdn_state[i]));
        gdn_conv_diff = std::max(gdn_conv_diff, max_abs(a.gdn_conv[i], b.gdn_conv[i]));
    }
    for (size_t i = 0; i < a.qsa_k.size(); ++i) {
        if (!a.qsa_k[i].defined() || a.qsa_k[i].size(2) < valid_kv) continue;
        kv_diff = std::max(kv_diff,
                           max_abs(a.qsa_k[i].narrow(2, 0, valid_kv), b.qsa_k[i].narrow(2, 0, valid_kv)));
        kv_diff = std::max(kv_diff,
                           max_abs(a.qsa_v[i].narrow(2, 0, valid_kv), b.qsa_v[i].narrow(2, 0, valid_kv)));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir, device = "cpu";
    std::vector<int64_t> lens{32, 48, 64, 64};
    std::vector<int64_t> bench{1, 4, 12};
    int64_t steps = 8, repeat = 20;
    bool check = true;
    std::vector<std::vector<int64_t>> fixed_prompts;  // --prompt-ids "a,b|c,d,e"
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* n) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", n);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--device") device = need("--device");
        else if (a == "--lens") lens = parse_list(need("--lens"));
        else if (a == "--steps") steps = std::stoll(need("--steps"));
        else if (a == "--bench") bench = parse_list(need("--bench"));
        else if (a == "--prompt-ids") {
            // 用固定 token 序列代替随机 prompt（例如自然语言），多段用 | 分隔。
            const std::string raw = need("--prompt-ids");
            std::string seg;
            for (char c : raw + "|") {
                if (c == '|') {
                    if (!seg.empty()) fixed_prompts.push_back(parse_list(seg));
                    seg.clear();
                } else {
                    seg.push_back(c);
                }
            }
            lens.clear();
            for (const auto& p : fixed_prompts) lens.push_back(static_cast<int64_t>(p.size()));
        }
        else if (a == "--repeat") repeat = std::stoll(need("--repeat"));
        else if (a == "--no-check") check = false;
        else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "usage: batch_decode_test --model DIR --device cuda:0 ...\n");
        return 2;
    }

    EngineOptions opts;
    opts.device = device;
    // 多进程 TP：按 torchrun 风格环境变量自动识别（RANK/WORLD_SIZE/LOCAL_RANK）。
    if (const char* ws = std::getenv("WORLD_SIZE")) opts.tp = std::atoi(ws);
    Engine engine(model_dir, opts);
    engine.load_weights();

    int rc = 0;
    if (check) {
        const size_t B = lens.size();
        std::vector<std::vector<int64_t>> prompts;
        for (size_t b = 0; b < B; ++b) {
            prompts.push_back(fixed_prompts.empty() ? make_prompt(lens[b], 1234 + b)
                                                    : fixed_prompts[b]);
        }

        // 参考：每条序列单独 prefill + steps 步 forward_step（贪心），记录每步 logits。
        std::vector<DecodeState> ref;
        std::vector<std::vector<std::vector<float>>> ref_logits(B);  // [seq][step][vocab]
        std::vector<std::vector<int64_t>> ref_seq(B);  // 喂入的 token：t1..t8，最后附 t9
        std::vector<int64_t> next(B);
        for (size_t b = 0; b < B; ++b) {
            ref.push_back(engine.create_state());
            auto logits = engine.forward_prefill(prompts[b], ref.back());
            next[b] = argmax(logits);
        }
        for (int64_t s = 0; s < steps; ++s) {
            for (size_t b = 0; b < B; ++b) {
                auto logits = engine.forward_step(next[b], ref[b]);
                ref_seq[b].push_back(next[b]);
                ref_logits[b].push_back(logits);
                next[b] = argmax(logits);
            }
        }
        for (size_t b = 0; b < B; ++b) ref_seq[b].push_back(next[b]);

        std::printf("[batch-test] B=%zu lens=", B);
        for (auto l : lens) std::printf("%lld,", static_cast<long long>(l));
        std::printf(" steps=%lld\n", static_cast<long long>(steps));

        // (a) teacher forcing：批处理喂与参考相同的 token，比较每步 logits。
        std::vector<DecodeState> tf;
        for (size_t b = 0; b < B; ++b) {
            tf.push_back(engine.create_state());
            auto logits = engine.forward_prefill(prompts[b], tf.back());
            if (argmax(logits) != ref_seq[b][0]) {
                std::printf("[batch-test]   prefill argmax mismatch seq %zu\n", b);
                rc = 1;
            }
        }
        int64_t tf_mismatch = 0, tf_near_tie = 0;
        double min_cos = 1.0, max_abs = 0.0;
        for (int64_t s = 0; s < steps; ++s) {
            std::vector<int64_t> toks(B);
            for (size_t b = 0; b < B; ++b) toks[b] = ref_seq[b][static_cast<size_t>(s)];
            const auto bl = engine.forward_step_batch(toks, tf);
            for (size_t b = 0; b < B; ++b) {
                double cos, mad;
                logits_diff(bl[b], ref_logits[b][static_cast<size_t>(s)], cos, mad);
                min_cos = std::min(min_cos, cos);
                max_abs = std::max(max_abs, mad);
                if (argmax(bl[b]) != argmax(ref_logits[b][static_cast<size_t>(s)])) {
                    ++tf_mismatch;
                    const double m = top12_margin(ref_logits[b][static_cast<size_t>(s)]);
                    if (m < 0.05) ++tf_near_tie;
                    std::printf("[batch-test]   TF argmax diff step %lld seq %zu: batch=%lld ref=%lld (ref top1-top2 margin %.3f, cos %.6f)\n",
                                static_cast<long long>(s), b, static_cast<long long>(argmax(bl[b])),
                                static_cast<long long>(argmax(ref_logits[b][static_cast<size_t>(s)])), m, cos);
                }
            }
        }
        std::printf("[batch-test]   teacher-forced: %lld steps, argmax mismatches=%lld (of which ref margin<0.05: %lld), logits min cosine=%.6f max|diff|=%.3e\n",
                    static_cast<long long>(steps * static_cast<int64_t>(B)),
                    static_cast<long long>(tf_mismatch), static_cast<long long>(tf_near_tie), min_cos, max_abs);
        if (min_cos < 0.90) rc = 1;  // 仅兜底；随机 prompt 下 0.92~0.99 属正常

        // teacher forcing 结束后的状态对比。
        for (size_t b = 0; b < B; ++b) {
            double gs = 0, gc = 0, kv = 0;
            state_diff(ref[b], tf[b], ref[b].position, gs, gc, kv);
            std::printf("[batch-test]   TF state seq %zu max|diff| gdn_state=%.3e gdn_conv=%.3e kv=%.3e%s\n",
                        b, gs, gc, kv, tf[b].batch ? " (bound)" : "");
        }

        // (c) 绑定状态走单序列 API：再喂 t9 一步，与参考比较。
        int64_t single_mismatch = 0;
        double single_min_cos = 1.0;
        for (size_t b = 0; b < B; ++b) {
            const int64_t t9 = ref_seq[b].back();
            auto l1 = engine.forward_step(t9, tf[b]);
            auto l0 = engine.forward_step(t9, ref[b]);
            double cos, mad;
            logits_diff(l1, l0, cos, mad);
            single_min_cos = std::min(single_min_cos, cos);
            if (argmax(l1) != argmax(l0)) {
                ++single_mismatch;
                if (top12_margin(l0) >= 0.5) rc = 1;  // 置信度高的 token 被翻转才算错误
            }
        }
        std::printf("[batch-test]   bound state + forward_step (t9): argmax mismatches=%lld, min cosine=%.6f\n",
                    static_cast<long long>(single_mismatch), single_min_cos);
        if (single_min_cos < 0.90) rc = 1;

        // (b) 自由贪心：批处理用自己的 argmax 反馈，统计分叉。
        std::vector<DecodeState> fr;
        std::vector<int64_t> cur(B);
        for (size_t b = 0; b < B; ++b) {
            fr.push_back(engine.create_state());
            auto logits = engine.forward_prefill(prompts[b], fr.back());
            cur[b] = argmax(logits);
        }
        std::vector<int64_t> first_diverge(B, -1);
        std::vector<double> diverge_margin(B, 0.0);
        for (int64_t s = 0; s < steps; ++s) {
            const auto got = engine.forward_step_batch_argmax(cur, fr);
            for (size_t b = 0; b < B; ++b) {
                if (got[b] != ref_seq[b][static_cast<size_t>(s + 1)] && first_diverge[b] < 0) {
                    // 分叉只会发生一次：之后两条序列喂的 token 就不同了。
                    first_diverge[b] = s + 1;
                    diverge_margin[b] = top12_margin(ref_logits[b][static_cast<size_t>(s)]);
                }
            }
            cur = got;
        }
        std::printf("[batch-test]   free-running greedy, first divergence step per seq:");
        for (size_t b = 0; b < B; ++b) {
            if (first_diverge[b] < 0) {
                std::printf(" none");
            } else {
                std::printf(" %lld(margin %.3f)", static_cast<long long>(first_diverge[b]), diverge_margin[b]);
            }
        }
        std::printf("\n");
        for (size_t b = 0; b < B; ++b) {
            if (first_diverge[b] >= 0 && diverge_margin[b] >= 0.5) rc = 1;
        }
    }

    // 性能：B 个序列（prompt 长 64），批处理每步耗时 vs 逐序列串行。
    for (int64_t B : bench) {
        std::vector<DecodeState> sts;
        std::vector<int64_t> toks;
        for (int64_t b = 0; b < B; ++b) {
            sts.push_back(engine.create_state());
            auto logits = engine.forward_prefill(make_prompt(64, 777 + b), sts.back());
            toks.push_back(argmax(logits));
        }
        for (int64_t s = 0; s < 3; ++s) toks = engine.forward_step_batch_argmax(toks, sts);
        // QWEN4_TRACE=FILE：抓 repeat 次 batch step 的 torch profiler trace。
        const char* trace_path = std::getenv("QWEN4_TRACE");
        std::optional<torch::autograd::profiler::RecordProfile> trace;
        if (trace_path && *trace_path) trace.emplace(std::string(trace_path) + "." + std::to_string(B));
        const auto t0 = std::chrono::steady_clock::now();
        for (int64_t s = 0; s < repeat; ++s) toks = engine.forward_step_batch_argmax(toks, sts);
        const double batch_ms = ms_since(t0) / static_cast<double>(repeat);
        trace.reset();

        for (int64_t b = 0; b < B; ++b) {
            sts[static_cast<size_t>(b)] = engine.create_state();
            auto logits = engine.forward_prefill(make_prompt(64, 777 + b), sts[static_cast<size_t>(b)]);
            toks[static_cast<size_t>(b)] = argmax(logits);
        }
        double serial_ms = 0.0;
        const int64_t nser = std::max<int64_t>(1, repeat / 4);
        for (int64_t s = 0; s < nser; ++s) {
            const auto t1 = std::chrono::steady_clock::now();
            for (int64_t b = 0; b < B; ++b) {
                auto logits = engine.forward_step(toks[static_cast<size_t>(b)], sts[static_cast<size_t>(b)]);
                toks[static_cast<size_t>(b)] = argmax(logits);
            }
            serial_ms += ms_since(t1);
        }
        serial_ms /= static_cast<double>(nser);
        std::printf("[batch-test] B=%lld batch step %.2f ms | serial %lldx forward_step %.2f ms | speedup %.2fx\n",
                    static_cast<long long>(B), batch_ms, static_cast<long long>(B), serial_ms,
                    serial_ms / batch_ms);
    }
    return rc;
}
