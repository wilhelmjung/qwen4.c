#include "moe_grouped.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime_api.h>

#include <atomic>

namespace qwen4::moe {
namespace {

// prefill 分支（N > ops 的 decode 快路径上限 64）一律走分组路径：逐专家循环被 256 次 launch
// 支配，N ≤ 16K 时恒为 ~20 ms，而分组路径在 N=1024 时约 2 ms。QWEN4_MOE_GROUPED_MIN 可覆盖。
int64_t grouped_min_tokens() {
    const char* s = std::getenv("QWEN4_MOE_GROUPED_MIN");
    return s ? static_cast<int64_t>(std::atoll(s)) : int64_t{65};
}

// 分桶 DP 里每个桶的固定开销，折算成“填充行数”（两次 bmm + 若干逐元素 kernel 的启动开销，
// 以及小批量 bmm 的波次量化损失：batch=8 的 bmm 吞吐约为 batch=256 的 2/3）。
constexpr double kBucketOverheadRows = 16384.0;

struct Bucket {
    int64_t cap;        // 桶内每个专家的行数（= 桶内最大专家的 token 数）
    int64_t row_start;  // 桶在 padded 缓冲区 [P, hidden] 中的起始行
    int64_t eid_start;  // 桶内第一个专家在 Plan::order 中的下标
    int64_t n;          // 桶内专家数
};

struct Plan {
    std::vector<int64_t> base;   // [E] 每个专家 slot 的起始行（空专家为 0）
    std::vector<int64_t> caps;   // [E] 每个专家所在桶的 cap（空专家为 0）
    std::vector<int64_t> order;  // [n_used] 非空专家，按 token 数降序，同一桶内连续
    std::vector<Bucket> buckets;
    int64_t total_rows = 0;
};

// 把按 token 数降序排好的非空专家切成连续的桶，桶容量 = 桶首专家的 token 数。
// 总代价 = Σ 桶填充行数 + 每桶固定开销；对 E ≤ 几百的规模 O(E^2) DP 可忽略。
Plan make_plan(const int64_t* cnt, int64_t E) {
    Plan plan;
    plan.base.assign(static_cast<size_t>(E), 0);
    plan.caps.assign(static_cast<size_t>(E), 0);
    for (int64_t e = 0; e < E; ++e) {
        if (cnt[e] > 0) plan.order.push_back(e);
    }
    std::stable_sort(plan.order.begin(), plan.order.end(),
                     [&](int64_t a, int64_t b) { return cnt[a] > cnt[b]; });
    const auto n = static_cast<int64_t>(plan.order.size());
    std::vector<double> best(static_cast<size_t>(n) + 1, std::numeric_limits<double>::infinity());
    std::vector<int64_t> arg(static_cast<size_t>(n) + 1, 0);
    best[0] = 0.0;
    for (int64_t i = 1; i <= n; ++i) {
        for (int64_t j = 0; j < i; ++j) {
            const double rows = static_cast<double>(i - j) *
                                static_cast<double>(cnt[plan.order[static_cast<size_t>(j)]]);
            const double c = best[static_cast<size_t>(j)] + rows + kBucketOverheadRows;
            if (c < best[static_cast<size_t>(i)]) {
                best[static_cast<size_t>(i)] = c;
                arg[static_cast<size_t>(i)] = j;
            }
        }
    }
    std::vector<std::pair<int64_t, int64_t>> groups;  // plan.order 的 [j, i) 区间
    for (int64_t i = n; i > 0; i = arg[static_cast<size_t>(i)]) {
        groups.emplace_back(arg[static_cast<size_t>(i)], i);
    }
    std::reverse(groups.begin(), groups.end());
    int64_t row = 0;
    for (const auto& [j, i] : groups) {
        Bucket b{};
        b.cap = cnt[plan.order[static_cast<size_t>(j)]];
        b.eid_start = j;
        b.n = i - j;
        b.row_start = row;
        for (int64_t t = j; t < i; ++t) {
            const int64_t e = plan.order[static_cast<size_t>(t)];
            plan.base[static_cast<size_t>(e)] = row + (t - j) * b.cap;
            plan.caps[static_cast<size_t>(e)] = b.cap;
        }
        row += b.n * b.cap;
        plan.buckets.push_back(b);
    }
    plan.total_rows = row;
    return plan;
}

// QWEN4_MOE_PROFILE=1：前几次调用按阶段同步计时（每阶段一次 device_synchronize，只用于定位）。
// QWEN4_MOE_DEBUG=1：前几次调用打印分桶结果。
constexpr int64_t kProfileCalls = 4;

struct StageTimer {
    bool active = false;
    bool debug_ = false;
    int64_t call = 0;
    std::chrono::steady_clock::time_point t0;

    explicit StageTimer(int64_t c) : call(c) {
        static const bool on = std::getenv("QWEN4_MOE_PROFILE") != nullptr;
        static const bool dbg = std::getenv("QWEN4_MOE_DEBUG") != nullptr;
        debug_ = dbg && c < kProfileCalls;
        if (!on || c >= kProfileCalls) return;
        active = true;
        c10::cuda::device_synchronize();
        t0 = std::chrono::steady_clock::now();
    }
    bool debug() const { return debug_; }

    void mark(const char* name) {
        if (!active) return;
        c10::cuda::device_synchronize();
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[moe-profile] call=%lld %-10s %.3f ms\n", static_cast<long long>(call),
                     name, std::chrono::duration<double, std::milli>(now - t0).count());
        t0 = now;
    }
};

void debug_plan(const Plan& plan, int64_t N, int64_t M, int64_t call) {
    static const bool on = std::getenv("QWEN4_MOE_DEBUG") != nullptr;
    if (!on || call >= kProfileCalls) return;
    std::fprintf(stderr, "[moe-debug] call=%lld N=%lld pairs=%lld padded_rows=%lld (%.3fx) buckets=%zu:",
                 static_cast<long long>(call), static_cast<long long>(N),
                 static_cast<long long>(M), static_cast<long long>(plan.total_rows),
                 static_cast<double>(plan.total_rows) / static_cast<double>(M), plan.buckets.size());
    for (const Bucket& b : plan.buckets) {
        std::fprintf(stderr, " [cap=%lld n=%lld]", static_cast<long long>(b.cap),
                     static_cast<long long>(b.n));
    }
    std::fprintf(stderr, "\n");
}

// 分组路径的瞬时显存估算（字节）。峰值在最后一个桶的 GEMM 阶段：x_pad 与 y 两个 [P, hidden] bf16、
// 最大桶的 gu（[rows, 2*inter]）与 sigmoid 临时量（[rows, inter]）、最大桶的权重 gather
// （[n, 2*inter, hidden] + [n, hidden, inter]）；收回阶段还有 [N, top_k, hidden] 与 fp32 输出。
int64_t estimate_transient_bytes(const Plan& plan, int64_t N, int64_t M, int64_t P, int64_t inter,
                                 int64_t hidden) {
    int64_t max_rows = 0, max_n = 0;
    for (const Bucket& b : plan.buckets) {
        max_rows = std::max(max_rows, b.n * b.cap);
        max_n = std::max(max_n, b.n);
    }
    constexpr int64_t bf = 2;
    return 2 * P * hidden * bf + max_rows * 3 * inter * bf + max_n * 3 * inter * hidden * bf +
           M * hidden * bf + N * hidden * 4 + M * 64 + (int64_t{1} << 28);
}

// 设备剩余显存是否够分组路径的瞬时申请（另留 2 GiB 余量给同层其它算子）。不够时回退逐专家循环：
// 它只需 [N*top_k, hidden] + fp32 输出，峰值低约一半。在接近满载的单卡上强行分配，allocator 会为
// 别处的分配失败回收缓存块，本函数的几 GB 缓冲每层重新 cudaMalloc，实测比逐专家循环还慢数倍；
// 所以除静态估算外，还看 allocator 的“分配失败 -> 回收缓存 -> 重试”计数：自上次调用以来发生过
// 就锁存为显存紧张，直到显存重新宽裕。cudaMemGetInfo 把 allocator 缓存但未用的块算作已占用，
// 这里加回来。（引擎每 rank 单线程串行前向，静态量无需加锁。）
bool memory_sufficient(const torch::Tensor& x, int64_t need) {
    const c10::cuda::CUDAGuard guard(x.device());
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return true;  // 查询失败就按够用处理
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(
        static_cast<c10::DeviceIndex>(x.get_device()));
    const int64_t avail = static_cast<int64_t>(free_b) + static_cast<int64_t>(stats.reserved_bytes[0].current -
                                                                             stats.allocated_bytes[0].current);
    constexpr int64_t kHeadroom = int64_t{2} << 30;
    static int64_t last_retries = -1;
    static bool tight = false;
    if (last_retries >= 0 && stats.num_alloc_retries != last_retries) tight = true;
    last_retries = stats.num_alloc_retries;
    if (avail >= 3 * need + kHeadroom) tight = false;
    return !tight && avail >= need + kHeadroom;
}

void warn_once(const char* what) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        std::fprintf(stderr, "[moe-grouped] %s：回退逐专家循环（本进程只提示一次）\n", what);
    }
}

// 适用性检查已在 grouped_prefill 完成。返回未定义张量表示“剩余显存不够，请回退”。
torch::Tensor run_grouped(const torch::Tensor& x, const torch::Tensor& gate_up_w,
                          const torch::Tensor& down_w, const torch::Tensor& topi,
                          const torch::Tensor& topv, int64_t top_k, int64_t inter, int64_t hidden,
                          int64_t N, int64_t E, int64_t M, bool* used) {
    static int64_t g_calls = 0;
    const int64_t call = g_calls++;
    StageTimer st(call);
    const auto dev = x.device();
    const auto i64 = torch::TensorOptions().dtype(torch::kLong).device(dev);

    // 1. 各专家 token 数：本函数唯一的 GPU→CPU 同步（与逐专家循环相同）。
    auto flat = topi.reshape({-1}).to(torch::kLong);                              // [M]
    auto counts = torch::bincount(flat, /*weights=*/{}, /*minlength=*/E);         // [E]
    auto counts_cpu = counts.to(torch::kCPU);
    st.mark("bincount");

    // 2. CPU 上分桶，打包成 [3, E]（base | caps | order）一次上传。
    Plan plan = make_plan(counts_cpu.data_ptr<int64_t>(), E);
    debug_plan(plan, N, M, call);
    const auto n_used = static_cast<int64_t>(plan.order.size());
    const int64_t P = plan.total_rows;
    if (!memory_sufficient(x, estimate_transient_bytes(plan, N, M, P, inter, hidden))) {
        warn_once("剩余显存不足");
        return {};
    }
    if (used) *used = true;
    auto host = torch::empty({3 * E}, torch::TensorOptions().dtype(torch::kLong));
    int64_t* h = host.data_ptr<int64_t>();
    std::copy(plan.base.begin(), plan.base.end(), h);
    std::copy(plan.caps.begin(), plan.caps.end(), h + E);
    std::copy(plan.order.begin(), plan.order.end(), h + 2 * E);
    auto plan_dev = host.to(dev);
    auto base = plan_dev.narrow(0, 0, E);
    auto caps = plan_dev.narrow(0, E, E);
    auto eorder = plan_dev.narrow(0, 2 * E, n_used);
    st.mark("plan");

    // 3. 按专家稳定排序（与逐专家循环同一顺序），名次与路由权重随之重排。
    auto order = torch::argsort(flat, /*stable=*/true);                           // [M]
    auto tok = order.div(top_k, "trunc");                                          // [M] token id
    auto w_sorted = topv.reshape({-1}).index_select(0, order).to(torch::kBFloat16);
    auto offs = counts.cumsum(0) - counts;                                         // [E] 专家在 order 中的起点
    st.mark("sort");

    // 4. token 行 gather 到 padded 布局 [P, hidden]：第 q 行属于专家 e，名次 r = q - base[e]，
    //    对应排序位置 p = offs[e] + r。填充行（r >= counts[e]）取第 0 个 token、路由权重置 0，
    //    其输出不会参与收回。
    //    行 → 专家：桶内专家按 plan.order 排列，每个专家占 cap 行。
    auto t_of_row =
        torch::arange(n_used, i64).repeat_interleave(caps.index_select(0, eorder), /*dim=*/0, /*output_size=*/P);
    auto eor = eorder.index_select(0, t_of_row);
    auto base_e = base.index_select(0, eor);
    auto r = torch::arange(P, i64) - base_e;
    auto p = (offs.index_select(0, eor) + r).clamp_max_(M - 1);
    auto valid = r < counts.index_select(0, eor);
    if (st.debug()) {
        auto rng = [](const torch::Tensor& t) {
            return std::make_pair(t.min().item<int64_t>(), t.max().item<int64_t>());
        };
        const auto re = rng(eor), rb = rng(base_e), rr = rng(r), rp = rng(p);
        std::fprintf(stderr,
                     "[moe-debug] call=%lld P=%lld M=%lld N=%lld E=%lld eor=[%lld,%lld] "
                     "base=[%lld,%lld] r=[%lld,%lld] p=[%lld,%lld] valid_rows=%lld caps_sum=%lld\n",
                     static_cast<long long>(call), static_cast<long long>(P),
                     static_cast<long long>(M), static_cast<long long>(N),
                     static_cast<long long>(E), static_cast<long long>(re.first),
                     static_cast<long long>(re.second), static_cast<long long>(rb.first),
                     static_cast<long long>(rb.second), static_cast<long long>(rr.first),
                     static_cast<long long>(rr.second), static_cast<long long>(rp.first),
                     static_cast<long long>(rp.second),
                     static_cast<long long>(valid.sum().item<int64_t>()),
                     static_cast<long long>(caps.sum().item<int64_t>()));
    }
    auto src = torch::where(valid, tok.index_select(0, p), torch::zeros({P}, i64));
    auto x_pad = x.index_select(0, src);                                           // [P, hidden]
    auto w_rows = torch::where(valid, w_sorted.index_select(0, p),
                               torch::zeros({P}, w_sorted.options()));
    auto y = torch::empty({P, hidden}, x.options());
    st.mark("scatter");

    // 5. 每桶一次 batched GEMM：[n, cap, hidden] x [n, hidden, 2*inter] -> silu(g)*u -> [n, cap, hidden]。
    //    路由权重 w 提前乘到 u 上（down_proj 线性：w * (act @ Wd^T) = (w*act) @ Wd^T），
    //    省掉收回时的 fp32 逐元素乘法。
    for (size_t bi = 0; bi < plan.buckets.size(); ++bi) {
        const Bucket& b = plan.buckets[bi];
        const int64_t rows = b.n * b.cap;
        auto xb = x_pad.narrow(0, b.row_start, rows).view({b.n, b.cap, hidden});
        auto eids = eorder.narrow(0, b.eid_start, b.n);
        auto wgu = gate_up_w.index_select(0, eids);                                // [n, 2*inter, hidden]
        auto gu = torch::bmm(xb, wgu.transpose(1, 2));                             // [n, cap, 2*inter]
        if (bi + 1 == plan.buckets.size()) x_pad = torch::Tensor();  // 最后一个桶的 GEMM1 之后不再需要
        auto g = gu.narrow(2, 0, inter);
        auto u = gu.narrow(2, inter, inter);
        auto wb = w_rows.narrow(0, b.row_start, rows).view({b.n, b.cap, 1});
        u.mul_(wb);
        g.mul_(torch::sigmoid(g));  // act = silu(g) * u'，原地写在 gu 的前半
        g.mul_(u);
        auto wdn = down_w.index_select(0, eids);                                   // [n, hidden, inter]
        auto yv = y.narrow(0, b.row_start, rows).view({b.n, b.cap, hidden});
        torch::bmm_out(yv, g, wdn.transpose(1, 2));
    }
    st.mark("gemm");

    // 6. 收回：token t 的第 k 个专家在 padded 缓冲区里的行 = base[e] + 名次；按 token 聚成
    //    [N, top_k, hidden] 后 fp32 累加求和（此时 x_pad 已释放，显存峰值在 GEMM 阶段）。
    auto inv = torch::empty({M}, i64);
    inv.index_copy_(0, order, torch::arange(M, i64));  // inv[pair] = 排序后的位置
    auto dst = base.index_select(0, flat) + inv - offs.index_select(0, flat);         // [M]
    auto yt = y.index_select(0, dst).view({N, top_k, hidden});
    auto out = torch::empty({N, hidden}, topv.options());
    torch::sum_out(out, yt, /*dim=*/{1}, /*keepdim=*/false, /*dtype=*/torch::kFloat32);
    st.mark("combine");
    return out;
}


}  // namespace

torch::Tensor grouped_prefill(const torch::Tensor& x, const torch::Tensor& gate_up_w,
                              const torch::Tensor& down_w, const torch::Tensor& topi,
                              const torch::Tensor& topv, int64_t top_k, int64_t inter,
                              int64_t hidden, bool* used) {
    if (used) *used = false;
    if (x.dim() != 2 || x.size(1) != hidden) return {};
    if (!x.is_cuda() || x.scalar_type() != torch::kBFloat16) return {};
    if (gate_up_w.scalar_type() != torch::kBFloat16 || down_w.scalar_type() != torch::kBFloat16) {
        return {};
    }
    const int64_t N = x.size(0);
    const int64_t E = gate_up_w.size(0);
    const int64_t M = N * top_k;
    if (N < grouped_min_tokens() || E <= 0 || top_k <= 0) return {};
    TORCH_CHECK(topi.dim() == 2 && topi.size(0) == N && topi.size(1) == top_k,
                "grouped_prefill: topi 应为 [N, top_k]");
    TORCH_CHECK(topv.sizes() == topi.sizes(), "grouped_prefill: topv 形状应与 topi 一致");
    TORCH_CHECK(gate_up_w.dim() == 3 && gate_up_w.size(1) == 2 * inter && gate_up_w.size(2) == hidden,
                "grouped_prefill: gate_up_w 应为 [E, 2*inter, hidden]");
    TORCH_CHECK(down_w.dim() == 3 && down_w.size(0) == E && down_w.size(1) == hidden &&
                    down_w.size(2) == inter,
                "grouped_prefill: down_w 应为 [E, hidden, inter]");
    TORCH_CHECK(inter > 0 && hidden > 0, "grouped_prefill: inter / hidden 必须为正");
    try {
        auto out = run_grouped(x, gate_up_w, down_w, topi, topv, top_k, inter, hidden, N, E, M, used);
        if (!out.defined() && used) *used = false;
        return out;
    } catch (const c10::OutOfMemoryError&) {
        // 估算偏差导致的 OOM：释放部分申请后回退（逐专家循环峰值更低）。
        if (used) *used = false;
        warn_once("显存不足（OOM）");
        return {};
    }
}

}  // namespace qwen4::moe
