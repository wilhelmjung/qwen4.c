// 批处理 decode 的 CUDA Graph 缓存（按 B 分桶）。使用方是 model.cpp 的 Engine::Impl。
//
// 背景：decode 每步约 2 万个 aten 算子，耗时由 CPU 侧 launch 开销主导（B=24 时 CPU
// 211 ms/步，GPU 大部分时间空转）。把一步 decode 前向整体捕获成 CUDA Graph 后，
// replay 只有一次 launch，CPU 开销与算子数无关。
//
// 约定（与 PyTorch make_graphed_callables / vLLM 的用法一致）：
//   * 每个桶持有自己的静态输入（tokens / positions / ple_emb）与静态输出（argmax /
//     logits），都在 capture 之前分配，地址在桶的生命周期内不变；前向读写的解码状态
//     （BatchState 的行）由调用方保证地址不变。
//   * capture 在非默认的旁路流上进行：先在 scratch 状态上 eager warmup 2 步（触发
//     cuBLAS / cuDNN 的惰性初始化与 workspace 分配），再 capture + instantiate。
//     capture 期间不执行 kernel。
//   * 所有桶共用一个 mempool：中间激活在 replay 之间不存活，共享安全，显存等于最大桶
//     的峰值而不是各桶之和。
//   * replay 前把输入写进固定页主机缓冲并 non_blocking H2D 到静态输入；replay 后再
//     同步取输出。调用方保证每次 replay 之后有同步（取 argmax 即是），因此下一次覆写
//     固定页缓冲时上一次的 H2D 已完成。
#pragma once

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qwen4 {

// 一个 B 桶：静态输入 / 输出 + 捕获好的图。
struct GraphBucket {
    int64_t B = 0;
    int64_t kv_capacity = 0;  // capture 时解码状态（arena）的 K/V 容量
    torch::Tensor tokens;     // [B] int64
    torch::Tensor positions;  // [B] int64
    torch::Tensor ple_emb;    // [B, 1, ple_dim] bf16：PLE n-gram 表常驻主机，gather 结果作为输入
    torch::Tensor out_logits;  // [B, vocab] bf16
    torch::Tensor out_argmax;  // [B] int64
    torch::Tensor pin_tokens, pin_positions, pin_emb;  // 固定页主机缓冲
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    double capture_ms = 0.0;
    int64_t replays = 0;
    uint64_t last_use = 0;
};

class GraphCache {
public:
    // 一步 decode 前向：读 tokens / positions / ple_emb，解码状态由闭包绑定（warmup 用
    // scratch，capture 用 arena），结果写入 out_logits [B, vocab] 与 out_argmax [B]。
    using StepFn =
        std::function<void(const torch::Tensor& tokens, const torch::Tensor& positions,
                           const torch::Tensor& ple_emb, torch::Tensor& out_logits,
                           torch::Tensor& out_argmax)>;

    GraphCache(torch::Device device, int64_t vocab, int64_t ple_dim, int64_t max_buckets = 32)
        : device_(device), vocab_(vocab), ple_dim_(ple_dim), max_buckets_(max_buckets),
          pool_(at::cuda::graph_pool_handle()) {}

    // 已捕获的桶（没有则 nullptr）。
    GraphBucket* find(int64_t B) {
        auto it = buckets_.find(B);
        if (it == buckets_.end()) return nullptr;
        it->second->last_use = ++clock_;
        return it->second.get();
    }

    // 捕获桶 B。warm 在 scratch 状态上 eager 跑 2 步（惰性初始化 cuBLAS / cuDNN、分配
    // workspace），之后调用 warm_done()（调用方借此释放 scratch，capture 期间不再需要），
    // 再 capture。capture 期间不执行 kernel。失败时抛异常（流上的 capture 已终止、图已
    // 释放），调用方应回退 eager。
    GraphBucket& capture(int64_t B, int64_t kv_capacity, const StepFn& warm, const StepFn& step,
                         const std::function<void()>& warm_done) {
        auto bk = std::make_unique<GraphBucket>();
        bk->B = B;
        bk->kv_capacity = kv_capacity;
        bk->graph = std::make_unique<at::cuda::CUDAGraph>();
        GraphBucket* ptr = bk.get();

        // 静态输入 / 输出在 capture 之前、在调用方的当前流上分配（不进图的私有内存池）。
        const auto dev = torch::TensorOptions().device(device_);
        const auto pin_i64 = torch::TensorOptions().dtype(torch::kLong).pinned_memory(true);
        const auto pin_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).pinned_memory(true);
        bk->tokens = torch::zeros({B}, dev.dtype(torch::kLong));
        bk->positions = torch::zeros({B}, dev.dtype(torch::kLong));
        bk->ple_emb = torch::zeros({B, 1, ple_dim_}, dev.dtype(torch::kBFloat16));
        bk->out_logits = torch::zeros({B, vocab_}, dev.dtype(torch::kBFloat16));
        bk->out_argmax = torch::zeros({B}, dev.dtype(torch::kLong));
        bk->pin_tokens = torch::empty({B}, pin_i64);
        bk->pin_positions = torch::empty({B}, pin_i64);
        bk->pin_emb = torch::empty({B, 1, ple_dim_}, pin_bf16);

        {
            const c10::cuda::CUDAGuard guard(device_);
            const auto stream = c10::cuda::getStreamFromPool(/*priority=*/0, device_.index());
            const c10::cuda::CUDAStreamGuard sguard(stream);
            c10::cuda::device_synchronize();  // 静态输入的清零与调用方之前的 kernel 全部完成
            const auto t0 = std::chrono::steady_clock::now();
            bool capturing = false;
            try {
                // 显存紧张（权重占 67 GiB 的单卡）：capture 峰值 = 池 + scratch + warmup 临时块，
                // 先把此前 eager 活动缓存的块归还，降低峰值。
                c10::cuda::CUDACachingAllocator::emptyCache();
                for (int i = 0; i < 2; ++i) {
                    warm(bk->tokens, bk->positions, bk->ple_emb, bk->out_logits, bk->out_argmax);
                }
                c10::cuda::device_synchronize();
                warm_done();
                // warmup 在旁路流上分配的临时块只能被该流复用，归还给系统。
                c10::cuda::CUDACachingAllocator::emptyCache();
                // ThreadLocal：只禁止捕获线程自己的同步调用，其他线程（HTTP 处理）不受影响。
                bk->graph->capture_begin(pool_, cudaStreamCaptureModeThreadLocal);
                capturing = true;
                step(bk->tokens, bk->positions, bk->ple_emb, bk->out_logits, bk->out_argmax);
                // keep_graph=false：capture_end 末尾已完成 cudaGraphInstantiate。
                bk->graph->capture_end();
                capturing = false;
            } catch (...) {
                // 前向在 capture 中途抛出：结束（已失效的）capture，释放图，清掉残留在
                // CUDA last-error 里的错误码（否则 eager 路径的下一个 kernel launch 会读到它），
                // 再把异常交回调用方。
                if (capturing) {
                    try {
                        bk->graph->capture_end();
                    } catch (...) {
                    }
                }
                try {
                    bk->graph->reset();
                } catch (...) {
                }
                cudaGetLastError();
                throw;
            }
            bk->capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                                 .count();
        }
        c10::cuda::CUDACachingAllocator::emptyCache();  // capture 在旁路流上可能残留的临时块

        buckets_[B] = std::move(bk);
        ptr->last_use = ++clock_;
        while (buckets_.size() > static_cast<size_t>(max_buckets_)) {
            int64_t victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (const auto& kv : buckets_) {
                if (kv.second->last_use < oldest) {
                    oldest = kv.second->last_use;
                    victim = kv.first;
                }
            }
            if (victim < 0) break;
            buckets_.erase(victim);
        }
        return *ptr;
    }

    // 丢弃全部图（解码状态的 K/V 重新分配后，旧图引用的地址已失效）。
    void clear() {
        buckets_.clear();
        pool_ = at::cuda::graph_pool_handle();
    }

    size_t size() const { return buckets_.size(); }

private:
    torch::Device device_;
    int64_t vocab_;
    int64_t ple_dim_;
    int64_t max_buckets_;
    at::cuda::MempoolId_t pool_;  // 所有桶共用
    std::unordered_map<int64_t, std::unique_ptr<GraphBucket>> buckets_;
    uint64_t clock_ = 0;
};

}  // namespace qwen4
