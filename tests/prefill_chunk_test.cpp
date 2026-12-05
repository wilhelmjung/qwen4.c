// forward_prefill_chunk 的一致性 / 显存测试（不进 ctest：需要完整权重和 GPU）。
//
// 用法：
//   prefill_chunk_test --model DIR --device cuda:0 [--T 2048] [--chunk 512,1000,2047]
//                       [--tokens-file FILE] [--steps 8] [--no-full]
//                       [--eos ID --eos-at P1,P2,...] [--dump-layers DIR]
//
// 1) 一致性：整块 forward_prefill 的 logits 与分块 forward_prefill_chunk 的 out_last
//    比较（cosine / max|diff| / 是否逐位相同），并比较两者的 DecodeState（GDN state、
//    GDN conv 历史、PLE conv 历史、KV cache、ids、since_eos）。之后两边各走 steps 步
//    贪心 forward_step，比较 token 序列与逐步 logits 的 cosine。
// 2) 噪声底：整块 prefill 与「prefill(prompt[:-1]) + forward_step(最后一个 token)」是
//    同一结果的两种正确算法，二者的 cosine 就是 kernel 路径不同带来的固有噪声
//    （cuBLAS 按矩阵行数选 kernel，bf16 的 MoE router logits 会差 1 ulp，使约 2% 的
//    token 换掉一个 top-k 专家，再经 40 层放大）。分块 prefill 与整块的差异应与它同量级。
// 3) --chunk 1：逐 token 的分块与 decode 是同一递推的两种写法，二者的 logits 与
//    DecodeState 应逐位一致（conv 历史 / GDN state / KV 偏移 / PLE n-gram 上文全部命中）。
// 4) 资源：每种方式记录 prefill 总耗时与峰值显存（allocated / reserved，及其相对权重
//    常驻的增量）。整块 prefill OOM 时记为 OOM 并继续。
// 默认 prompt 为 1..T；--eos-at 把这些位置的 token 换成 --eos，用来覆盖 PLE n-gram
// 的分段（段首 / eos 跨块边界）逻辑。
// 退出码：任一 cosine < 0.999 或贪心 token 序列不一致时为 1（--no-fail 关闭）。
#include "model.hpp"

#include <torch/torch.h>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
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

// 与 main.cpp 的 --tokens-file 相同：JSON 数组或空白/逗号分隔的整数。
std::vector<int64_t> read_ids_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<int64_t> out;
    std::string line, item;
    while (std::getline(in, line)) {
        for (char& c : line) {
            if (c == ',' || c == '[' || c == ']' || c == '"' || c == ':') c = ' ';
        }
        std::stringstream ss(line);
        while (ss >> item) {
            if (!item.empty() && item.find_first_not_of("-0123456789") == std::string::npos) {
                out.push_back(std::stoll(item));
            }
        }
    }
    return out;
}

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
        .count();
}

int64_t argmax(const std::vector<float>& v) {
    int64_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int64_t>(i);
    }
    return best;
}

// top1 - top2 间隔：argmax 处于并列抖动范围时分叉属正常。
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

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(na * nb);
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return m;
}

bool bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void print_logits_diff(const char* what, const std::vector<float>& ref,
                       const std::vector<float>& other) {
    std::printf("[chunk-test]   %s vs full: cosine=%.6f max|diff|=%.3e %s\n", what,
                cosine(ref, other), max_abs_diff(ref, other),
                bit_equal(ref, other) ? "bit-exact" : "not bit-exact");
}

struct MemPeak {
    int64_t alloc = 0;
    int64_t reserved = 0;
};

torch::Device g_dev{torch::kCPU};

int64_t alloc_now() {
    if (!g_dev.is_cuda()) return 0;
    return static_cast<int64_t>(
        c10::cuda::CUDACachingAllocator::getDeviceStats(
            static_cast<c10::DeviceIndex>(g_dev.index()))
            .allocated_bytes[0].current);
}

MemPeak peak_mem() {
    if (!g_dev.is_cuda()) return {};
    auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
        static_cast<c10::DeviceIndex>(g_dev.index()));
    return {static_cast<int64_t>(stats.allocated_bytes[0].peak),
            static_cast<int64_t>(stats.reserved_bytes[0].peak)};
}

void reset_peak() {
    if (g_dev.is_cuda()) {
        c10::cuda::device_synchronize();
        c10::cuda::CUDACachingAllocator::resetPeakStats(
            static_cast<c10::DeviceIndex>(g_dev.index()));
    }
}

void dev_sync() {
    if (g_dev.is_cuda()) c10::cuda::device_synchronize();
}

struct StateDiff {
    double gdn_state = 0, gdn_conv = 0, ple_conv = 0, kv = 0;
    bool exact() const { return gdn_state == 0 && gdn_conv == 0 && ple_conv == 0 && kv == 0; }
};

double tensor_max_abs_diff(const torch::Tensor& x, const torch::Tensor& y) {
    return (x.to(torch::kFloat32) - y.to(torch::kFloat32)).abs().max().item<double>();
}

// 两个 DecodeState 的逐层差异（各取全层最大 abs diff）；KV 只比前 valid_kv 个位置。
StateDiff state_diff(const DecodeState& a, const DecodeState& b, int64_t valid_kv) {
    StateDiff d;
    for (size_t i = 0; i < a.gdn_state.size(); ++i) {
        if (a.gdn_state[i].defined()) {
            d.gdn_state = std::max(d.gdn_state, tensor_max_abs_diff(a.gdn_state[i], b.gdn_state[i]));
            d.gdn_conv = std::max(d.gdn_conv, tensor_max_abs_diff(a.gdn_conv[i], b.gdn_conv[i]));
        }
        if (!a.qsa_k[i].defined()) continue;
        d.kv = std::max(d.kv, tensor_max_abs_diff(a.qsa_k[i].narrow(2, 0, valid_kv),
                                                  b.qsa_k[i].narrow(2, 0, valid_kv)));
        d.kv = std::max(d.kv, tensor_max_abs_diff(a.qsa_v[i].narrow(2, 0, valid_kv),
                                                  b.qsa_v[i].narrow(2, 0, valid_kv)));
    }
    if (a.ple_conv.defined()) d.ple_conv = tensor_max_abs_diff(a.ple_conv, b.ple_conv);
    return d;
}

void print_state_diff(const char* tag, const StateDiff& d) {
    std::printf("[chunk-test]   %s state max|diff| gdn_state=%.3e gdn_conv=%.3e ple_conv=%.3e "
                "kv=%.3e %s\n",
                tag, d.gdn_state, d.gdn_conv, d.ple_conv, d.kv, d.exact() ? "bit-exact" : "");
}

void print_mem(const char* tag, double ms, const MemPeak& p, int64_t base) {
    std::printf("[chunk-test]   %s %.1f ms, peak alloc %lld MiB (+%lld over weights), "
                "reserved %lld MiB\n",
                tag, ms, static_cast<long long>(p.alloc >> 20),
                static_cast<long long>((p.alloc - base) >> 20),
                static_cast<long long>(p.reserved >> 20));
}

// DecodeState 的拷贝共享张量存储；贪心步会原地推进状态，所以要独立副本时逐张量 clone。
DecodeState clone_state(const DecodeState& st) {
    DecodeState out = st;
    for (auto* v : {&out.gdn_state, &out.gdn_conv, &out.qsa_k, &out.qsa_v}) {
        for (auto& t : *v) {
            if (t.defined()) t = t.clone();
        }
    }
    if (out.ple_conv.defined()) out.ple_conv = out.ple_conv.clone();
    return out;
}

// 两边各自用自己的 argmax 反馈走 steps 步（在传入的状态副本上推进），统计 token 分叉与
// token 一致时的逐步 logits cosine。
struct GreedyResult {
    int64_t mismatches = 0;
    double min_cos = 1.0;
};
GreedyResult greedy_compare(Engine& engine, const std::vector<float>& a, DecodeState sa,
                            const std::vector<float>& b, DecodeState sb, int64_t steps) {
    GreedyResult r;
    std::vector<float> la = a, lb = b;
    int64_t ta = argmax(la), tb = argmax(lb);
    for (int64_t s = 0; s < steps; ++s) {
        if (ta != tb) {
            ++r.mismatches;
            std::printf("[chunk-test]     greedy step %lld: a=%lld b=%lld (a top1-top2 margin %.3f)\n",
                        static_cast<long long>(s), static_cast<long long>(ta),
                        static_cast<long long>(tb), top12_margin(la));
        }
        if (s + 1 == steps) break;
        la = engine.forward_step(ta, sa);
        lb = engine.forward_step(tb, sb);
        if (ta == tb) r.min_cos = std::min(r.min_cos, cosine(la, lb));
        ta = argmax(la);
        tb = argmax(lb);
    }
    return r;
}

void print_greedy(const char* tag, const GreedyResult& r, int64_t steps) {
    std::printf("[chunk-test]   %s greedy %lld steps: token mismatches=%lld, min step cosine=%.6f\n",
                tag, static_cast<long long>(steps), static_cast<long long>(r.mismatches),
                r.min_cos);
}

// --dump-layers DIR：让引擎把每层隐状态落盘（QWEN4_DUMP_DIR，引擎每次 dump 时读环境变量），
// 整块 prefill 写到 DIR/full，分块的第 i 块写到 DIR/c<chunk>/<i>。之后可以逐层比较
// 「整段的对应行」与「某一块」，定位偏差从哪一层开始。
std::string g_dump_dir;
void set_dump_dir(const std::string& sub) {
    if (g_dump_dir.empty()) return;
    const std::string dir = g_dump_dir + "/" + sub;
    std::filesystem::create_directories(dir);  // 引擎只负责写文件
    setenv("QWEN4_DUMP_DIR", dir.c_str(), 1);
}
void clear_dump_dir() {
    if (g_dump_dir.empty()) return;
    unsetenv("QWEN4_DUMP_DIR");
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir, device = "cpu", tokens_file;
    int64_t T = 2048, steps = 8, eos = -1;
    std::vector<int64_t> chunks{512, 1000, 2047};
    std::vector<int64_t> eos_at;
    bool try_full = true, fail_on_diff = true;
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
        else if (a == "--T") T = std::stoll(need("--T"));
        else if (a == "--chunk") chunks = parse_list(need("--chunk"));
        else if (a == "--tokens-file") tokens_file = need("--tokens-file");
        else if (a == "--steps") steps = std::stoll(need("--steps"));
        else if (a == "--no-full") try_full = false;
        else if (a == "--no-fail") fail_on_diff = false;
        else if (a == "--eos") eos = std::stoll(need("--eos"));
        else if (a == "--eos-at") eos_at = parse_list(need("--eos-at"));
        else if (a == "--dump-layers") g_dump_dir = need("--dump-layers");
        else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (model_dir.empty()) {
        std::fprintf(stderr,
                     "usage: prefill_chunk_test --model DIR --device cuda:0 [--T N] [--chunk a,b]\n");
        return 2;
    }

    std::vector<int64_t> prompt;
    if (!tokens_file.empty()) {
        prompt = read_ids_file(tokens_file);
    } else {
        prompt.resize(static_cast<size_t>(T));
        for (int64_t i = 0; i < T; ++i) prompt[static_cast<size_t>(i)] = i + 1;
    }
    for (int64_t p : eos_at) {
        if (eos < 0) {
            std::fprintf(stderr, "--eos-at 需要 --eos ID\n");
            return 2;
        }
        if (p >= 0 && p < static_cast<int64_t>(prompt.size())) {
            prompt[static_cast<size_t>(p)] = eos;
        }
    }
    T = static_cast<int64_t>(prompt.size());

    EngineOptions opts;
    opts.device = device;
    if (const char* ws = std::getenv("WORLD_SIZE")) opts.tp = std::atoi(ws);  // 多进程 TP
    Engine engine(model_dir, opts);
    {
        const std::string d = device.rfind("cuda", 0) == 0 ? device : "cpu";
        g_dev = d == "cpu" ? torch::Device(torch::kCPU)
                           : torch::Device(torch::kCUDA,
                                           d.find(':') == std::string::npos
                                               ? 0
                                               : std::stoi(d.substr(d.find(':') + 1)));
    }
    engine.load_weights();
    const int64_t base = alloc_now();
    std::printf("[chunk-test] model=%s device=%s T=%lld steps=%lld weights-resident %lld MiB\n",
                model_dir.c_str(), device.c_str(), static_cast<long long>(T),
                static_cast<long long>(steps), static_cast<long long>(base >> 20));

    // 参考：整块 prefill（显存不够时记为 OOM）。
    DecodeState full;
    std::vector<float> ref;
    double full_ms = 0;
    MemPeak full_peak;
    if (try_full) {
        try {
            full = engine.create_state();
            reset_peak();
            const auto t0 = std::chrono::steady_clock::now();
            set_dump_dir("full");
            ref = engine.forward_prefill(prompt, full);
            clear_dump_dir();
            dev_sync();
            full_ms = ms_since(t0);
            full_peak = peak_mem();
            print_mem("full   prefill", full_ms, full_peak, base);
        } catch (const c10::OutOfMemoryError& e) {
            std::string msg = e.what();
            msg = msg.substr(0, msg.find('\n'));
            std::printf("[chunk-test]   full prefill OOM: %s\n", msg.c_str());
            ref.clear();
            full = DecodeState();
        }
    } else {
        std::printf("[chunk-test]   full prefill skipped (--no-full)\n");
    }
    const bool have_ref = !ref.empty();
    int rc = 0;

    // 噪声底：prefill(prompt[:-1]) + forward_step(最后一个 token) 与整块 prefill 的差异，
    // 只来自 kernel 路径不同（decode 的 T=1 kernel vs prefill 的 T=T kernel）。
    double floor_cos = 1.0;
    if (have_ref && T >= 2) {
        DecodeState bs = engine.create_state();
        std::vector<float> l = engine.forward_prefill(
            std::vector<int64_t>(prompt.begin(), prompt.end() - 1), bs);
        l = engine.forward_step(prompt.back(), bs);
        floor_cos = cosine(ref, l);
        print_logits_diff("noise floor (prefill[:-1] + step)", ref, l);
        const StateDiff sd = state_diff(full, bs, T);
        print_state_diff("noise floor final", sd);
        print_greedy("noise floor", greedy_compare(engine, ref, clone_state(full), l, bs, steps),
                     steps);
    }

    // --chunk 1 的参考：prefill(prompt[:1]) + 逐 token forward_step，与逐 token 分块是同一
    // 递推的两种写法，应逐位一致。
    DecodeState dec;
    std::vector<float> dec_ref;
    if (T >= 2 && std::find(chunks.begin(), chunks.end(), 1) != chunks.end()) {
        dec = engine.create_state();
        dec_ref = engine.forward_prefill(std::vector<int64_t>(prompt.begin(), prompt.begin() + 1), dec);
        for (int64_t t = 1; t < T; ++t) dec_ref = engine.forward_step(prompt[static_cast<size_t>(t)], dec);
    }

    for (int64_t c : chunks) {
        DecodeState st = engine.create_state();
        std::vector<float> last;
        reset_peak();
        const auto t0 = std::chrono::steady_clock::now();
        size_t begin = 0;
        int64_t nchunks = 0;
        while (begin < prompt.size()) {
            set_dump_dir("c" + std::to_string(c) + "/" + std::to_string(nchunks));
            const size_t next = engine.forward_prefill_chunk(prompt, st, begin, c, &last);
            clear_dump_dir();
            if (next <= begin) {
                std::fprintf(stderr, "forward_prefill_chunk 没有前进\n");
                return 1;
            }
            begin = next;
            ++nchunks;
        }
        dev_sync();
        const double chunk_ms = ms_since(t0);
        const MemPeak chunk_peak = peak_mem();
        if (st.position != T || st.ids != prompt) {
            std::printf("[chunk-test] chunk=%lld state.position=%lld ids=%s\n",
                        static_cast<long long>(c), static_cast<long long>(st.position),
                        st.ids == prompt ? "same" : "DIFFER");
            rc = 1;
        }
        std::printf("[chunk-test] chunk=%lld (%lld chunks)\n", static_cast<long long>(c),
                    static_cast<long long>(nchunks));
        print_mem("chunkd prefill", chunk_ms, chunk_peak, base);
        if (full_ms > 0) {
            std::printf("[chunk-test]   peak alloc: full %lld MiB vs chunked %lld MiB (%.2fx)\n",
                        static_cast<long long>(full_peak.alloc >> 20),
                        static_cast<long long>(chunk_peak.alloc >> 20),
                        static_cast<double>(chunk_peak.alloc) / static_cast<double>(full_peak.alloc));
        }
        if (!dec_ref.empty() && c == 1) {
            std::printf("[chunk-test]   vs decode reference: logits %s, ", bit_equal(last, dec_ref) ? "bit-exact" : "DIFFER");
            const StateDiff sd = state_diff(dec, st, T);
            std::printf("state %s\n", sd.exact() ? "bit-exact" : "DIFFER");
            print_state_diff("chunk=1 vs decode", sd);
            if (!bit_equal(last, dec_ref) || !sd.exact()) rc = 1;
        }
        if (!have_ref) continue;

        const double cos = cosine(ref, last);
        print_logits_diff("chunkd last logits", ref, last);
        if (cos < 0.999) rc = 1;
        const StateDiff sd = state_diff(full, st, T);
        print_state_diff("chunkd final", sd);
        const GreedyResult g = greedy_compare(engine, ref, clone_state(full), last, st, steps);
        print_greedy("chunkd", g, steps);
        if (g.mismatches > 0 || g.min_cos < 0.999) rc = 1;
    }
    if (have_ref) {
        std::printf("[chunk-test] summary: noise floor cosine=%.6f\n", floor_cos);
    }
    return fail_on_diff ? rc : 0;
}
