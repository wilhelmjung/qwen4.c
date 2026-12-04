// 张量并行（TP）运行时：进程组初始化 + 集合通信封装。
//
// 启动方式（torchrun 风格，单进程一卡）：
//   torchrun --nproc_per_node=8 qwen4 --model DIR --tp 8 --device cuda
// torchrun 注入 RANK / WORLD_SIZE / LOCAL_RANK / MASTER_ADDR / MASTER_PORT；
// 也可手动设置同名环境变量。
//
// 后端：
//   * CUDA：torch 自带的 NCCL（libnccl.so.2）。pip 版 torch 不自带 CUDA toolkit
//     头文件，直接 include ProcessGroupNCCL.hpp 会因 <cusparse.h> 缺失而编译失败，
//     因此这里用 dlopen 绑定 NCCL 的稳定 C ABI（NCCL 2.x 枚举值与 ncclUniqueId
//     大小固定），不依赖任何 CUDA 头文件。
//   * CPU ：用 TCPStore 做 gather-sum all-reduce / all-gather，仅用于无 GPU 时的
//     TP 数值验证。
//
// 设计约定：
//   * 残差流 h（[1,T,hc*hidden]）在所有 rank 上复制，超连接权重也复制；
//   * 每个 rowwise 线性层（out_proj / o_proj / down_proj / value_proj）输出
//     是部分和，调用 all_reduce_sum 后各 rank 得到相同结果；
//   * all-reduce 统一在 fp32 上做，再转回 bf16，避免 bf16 分片求和的精度损失。
#pragma once

#include <torch/torch.h>

#include <c10/cuda/CUDAFunctions.h>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
namespace detail {

// ---------------------------------------------------------------------------
// 最小 NCCL 动态绑定（只依赖稳定的 C ABI）。
// ---------------------------------------------------------------------------
struct NcclUniqueId {
    char internal[128];  // NCCL_UNIQUE_ID_BYTES
};
using NcclComm = void*;

// ncclDataType_t / ncclRedOp_t 的稳定取值（NCCL 2.x）。
enum : int {
    kNcclFloat16 = 6,
    kNcclFloat32 = 7,
    kNcclBfloat16 = 9,
};
enum : int { kNcclSum = 0 };

class NcclApi {
public:
    static NcclApi& instance() {
        static NcclApi api;
        return api;
    }

    bool ok() const { return lib_ != nullptr; }

    int get_unique_id(NcclUniqueId* id) const { return get_unique_id_(id); }
    int comm_init_rank(NcclComm* comm, int nranks, NcclUniqueId id, int rank) const {
        return comm_init_rank_(comm, nranks, id, rank);
    }
    int all_reduce(const void* send, void* recv, size_t count, int dtype, int op,
                   NcclComm comm) const {
        return all_reduce_(send, recv, count, dtype, op, comm, nullptr);
    }
    int all_gather(const void* send, void* recv, size_t count, int dtype,
                   NcclComm comm) const {
        return all_gather_(send, recv, count, dtype, comm, nullptr);
    }
    int comm_abort(NcclComm comm) const { return comm_abort_(comm); }

private:
    using FnGetUniqueId = int (*)(NcclUniqueId*);
    using FnCommInitRank = int (*)(NcclComm*, int, NcclUniqueId, int);
    using FnAllReduce = int (*)(const void*, void*, size_t, int, int, NcclComm, void*);
    using FnAllGather = int (*)(const void*, void*, size_t, int, NcclComm, void*);
    using FnCommAbort = int (*)(NcclComm);

    NcclApi() {
        lib_ = dlopen("libnccl.so.2", RTLD_NOW);
        if (lib_ == nullptr) return;
        get_unique_id_ = reinterpret_cast<FnGetUniqueId>(dlsym(lib_, "ncclGetUniqueId"));
        comm_init_rank_ = reinterpret_cast<FnCommInitRank>(dlsym(lib_, "ncclCommInitRank"));
        all_reduce_ = reinterpret_cast<FnAllReduce>(dlsym(lib_, "ncclAllReduce"));
        all_gather_ = reinterpret_cast<FnAllGather>(dlsym(lib_, "ncclAllGather"));
        comm_abort_ = reinterpret_cast<FnCommAbort>(dlsym(lib_, "ncclCommAbort"));
        if (get_unique_id_ == nullptr || comm_init_rank_ == nullptr ||
            all_reduce_ == nullptr || all_gather_ == nullptr || comm_abort_ == nullptr) {
            lib_ = nullptr;
        }
    }

    void* lib_ = nullptr;
    FnGetUniqueId get_unique_id_ = nullptr;
    FnCommInitRank comm_init_rank_ = nullptr;
    FnAllReduce all_reduce_ = nullptr;
    FnAllGather all_gather_ = nullptr;
    FnCommAbort comm_abort_ = nullptr;
};

}  // namespace detail

class TpContext {
public:
    TpContext() = default;
    ~TpContext() {
        if (comm_ != nullptr) {
            detail::NcclApi::instance().comm_abort(comm_);
            comm_ = nullptr;
        }
    }
    TpContext(const TpContext&) = delete;
    TpContext& operator=(const TpContext&) = delete;

    // tp: 期望并行度；device: 本进程计算设备（cuda 时按 rank 覆盖 index）；
    // devices: 可选显式设备映射（rank -> 设备序号，CUDA_VISIBLE_DEVICES 内序号）。
    void init(int tp, torch::Device device, const std::vector<int>& devices) {
        tp_ = tp;
        if (tp <= 1) {
            device_ = device;
            return;
        }
        rank_ = env_int("RANK", -1);
        world_ = env_int("WORLD_SIZE", -1);
        const int local_rank = env_int("LOCAL_RANK", rank_);
        if (rank_ < 0 || world_ < 0) {
            throw std::runtime_error(
                "TP>1 需要 torchrun 启动：未找到 RANK/WORLD_SIZE 环境变量。示例：\n"
                "  torchrun --nproc_per_node=8 qwen4 --model DIR --tp 8 --device cuda");
        }
        if (world_ != tp) {
            throw std::runtime_error("--tp " + std::to_string(tp) + " 与 WORLD_SIZE " +
                                     std::to_string(world_) + " 不一致");
        }
        if (device.is_cuda()) {
            int idx = local_rank;
            if (!devices.empty()) {
                if (rank_ >= static_cast<int>(devices.size())) {
                    throw std::runtime_error("--devices 数量少于 TP rank 数");
                }
                idx = devices[static_cast<size_t>(rank_)];
            }
            device_ = torch::Device(torch::kCUDA, idx);
            c10::cuda::set_device(idx);
        } else {
            device_ = device;
        }

        const char* addr = std::getenv("MASTER_ADDR");
        const char* port = std::getenv("MASTER_PORT");
        const std::string master = (addr != nullptr && *addr != '\0') ? addr : "127.0.0.1";
        const int master_port = (port != nullptr && *port != '\0') ? std::atoi(port) : 29500;
        // torchrun 的 agent store 占用 MASTER_PORT，这里用 +1 避免 bind 冲突。
        const int store_port = master_port + 1;

        c10d::TCPStoreOptions sopts;
        sopts.port = static_cast<std::uint16_t>(store_port);
        sopts.isServer = (rank_ == 0);
        sopts.numWorkers = static_cast<std::size_t>(world_);
        sopts.waitWorkers = true;
        sopts.multiTenant = false;
        store_ = c10::make_intrusive<c10d::TCPStore>(master, sopts);

        if (device_.is_cuda()) init_nccl();
        barrier();
    }

    bool enabled() const { return world_ > 1; }
    int rank() const { return rank_; }
    int world() const { return world_; }
    const torch::Device& device() const { return device_; }

    // 原地 all-reduce(SUM)：fp32 累加后转回原 dtype。
    void all_reduce_sum(torch::Tensor& t) const {
        if (!enabled()) return;
        auto f = t.to(torch::kFloat32).contiguous();
        if (comm_ != nullptr) {
            c10::cuda::device_synchronize();
            check(detail::NcclApi::instance().all_reduce(f.data_ptr(), f.data_ptr(), f.numel(),
                                                         detail::kNcclFloat32, detail::kNcclSum,
                                                         comm_),
                  "ncclAllReduce");
            c10::cuda::device_synchronize();
        } else {
            store_all_reduce(f);
        }
        t = f.to(t.scalar_type());
    }

    // 沿最后一维 all-gather（词表并行 lm_head 用）。
    torch::Tensor all_gather_last_dim(const torch::Tensor& t) const {
        if (!enabled()) return t;
        auto c = t.contiguous();
        if (comm_ != nullptr) {
            const int64_t last = c.size(-1);
            const int64_t rows = c.numel() / last;
            auto out = torch::empty({world_, rows, last}, c.options());
            c10::cuda::device_synchronize();
            check(detail::NcclApi::instance().all_gather(c.data_ptr(), out.data_ptr(),
                                                         c.numel(), dtype_code(c), comm_),
                  "ncclAllGather");
            c10::cuda::device_synchronize();
            auto perm = out.permute({1, 0, 2}).contiguous();  // [rows, world, last]
            auto sizes = c.sizes().vec();
            sizes.back() = last * world_;
            return perm.reshape(sizes);
        }
        return store_all_gather(c);
    }

    void barrier() const {
        if (!enabled()) return;
        const std::string prefix = "qwen4/barrier/" + std::to_string(seq_++);
        std::vector<std::string> keys = rank_keys(prefix);
        store_->set(keys[static_cast<size_t>(rank_)], std::vector<uint8_t>{1});
        store_->wait(keys);
    }

private:
    static int env_int(const char* name, int fallback) {
        const char* v = std::getenv(name);
        if (v == nullptr || *v == '\0') return fallback;
        return std::atoi(v);
    }

    static void check(int rc, const char* what) {
        TORCH_CHECK(rc == 0, "TP: ", what, " 失败 (ncclResult_t=", rc, ")");
    }

    static int dtype_code(const torch::Tensor& t) {
        switch (t.scalar_type()) {
            case torch::kFloat32: return detail::kNcclFloat32;
            case torch::kFloat16: return detail::kNcclFloat16;
            case torch::kBFloat16: return detail::kNcclBfloat16;
            default: TORCH_CHECK(false, "TP all-gather: 不支持的 dtype");
        }
    }

    std::vector<std::string> rank_keys(const std::string& prefix) const {
        std::vector<std::string> keys;
        keys.reserve(static_cast<size_t>(world_));
        for (int r = 0; r < world_; ++r) keys.push_back(prefix + "/" + std::to_string(r));
        return keys;
    }

    void init_nccl() {
        auto& api = detail::NcclApi::instance();
        TORCH_CHECK(api.ok(), "TP: 无法加载 libnccl.so.2（torch 自带 NCCL）");
        // 初始化 CUDA context（NCCL 建链前需要）。
        torch::zeros({1}, torch::TensorOptions().dtype(torch::kFloat32).device(device_));
        detail::NcclUniqueId id;
        if (rank_ == 0) {
            check(api.get_unique_id(&id), "ncclGetUniqueId");
            std::vector<uint8_t> buf(sizeof(id));
            std::memcpy(buf.data(), &id, sizeof(id));
            store_->set("qwen4/nccl/uid", buf);
        }
        store_->wait({"qwen4/nccl/uid"});
        auto got = store_->get("qwen4/nccl/uid");
        TORCH_CHECK(got.size() == sizeof(id), "TP: NCCL unique id 长度不符");
        std::memcpy(&id, got.data(), sizeof(id));
        check(api.comm_init_rank(&comm_, world_, id, rank_), "ncclCommInitRank");
    }

    // CPU 后端：各 rank 把 fp32 数据写进 store，等齐后读回求和。
    // TCPStore 单条消息上限 8MB，按 4MB 分块。
    void store_all_reduce(torch::Tensor& f) const {
        const size_t bytes = static_cast<size_t>(f.numel()) * sizeof(float);
        const std::string prefix = "qwen4/ar/" + std::to_string(seq_++);
        const size_t kChunk = 4u << 20;
        const size_t nchunks = (bytes + kChunk - 1) / kChunk;
        std::vector<std::string> keys;
        keys.reserve(nchunks * static_cast<size_t>(world_));
        for (size_t c = 0; c < nchunks; ++c) {
            for (int r = 0; r < world_; ++r) {
                keys.push_back(prefix + "/" + std::to_string(c) + "/" + std::to_string(r));
            }
        }
        const uint8_t* src = reinterpret_cast<const uint8_t*>(f.data_ptr<float>());
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t off = c * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::vector<uint8_t> buf(src + off, src + off + len);
            store_->set(prefix + "/" + std::to_string(c) + "/" + std::to_string(rank_), buf);
        }
        store_->wait(keys);
        std::vector<float> acc(static_cast<size_t>(f.numel()), 0.0f);
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t off = c * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            const size_t n = len / sizeof(float);
            for (int r = 0; r < world_; ++r) {
                auto v = store_->get(prefix + "/" + std::to_string(c) + "/" +
                                     std::to_string(r));
                TORCH_CHECK(v.size() == len, "store all-reduce: 数据长度不一致");
                const float* p = reinterpret_cast<const float*>(v.data());
                float* dst = acc.data() + off / sizeof(float);
                for (size_t i = 0; i < n; ++i) dst[i] += p[i];
            }
        }
        std::memcpy(f.data_ptr<float>(), acc.data(), bytes);
    }

    torch::Tensor store_all_gather(const torch::Tensor& c) const {
        const size_t bytes = static_cast<size_t>(c.numel()) * c.element_size();
        const std::string prefix = "qwen4/ag/" + std::to_string(seq_++);
        const size_t kChunk = 4u << 20;
        const size_t nchunks = (bytes + kChunk - 1) / kChunk;
        std::vector<std::string> keys;
        keys.reserve(nchunks * static_cast<size_t>(world_));
        for (size_t ch = 0; ch < nchunks; ++ch) {
            for (int r = 0; r < world_; ++r) {
                keys.push_back(prefix + "/" + std::to_string(ch) + "/" + std::to_string(r));
            }
        }
        const uint8_t* src = reinterpret_cast<const uint8_t*>(c.data_ptr());
        for (size_t ch = 0; ch < nchunks; ++ch) {
            const size_t off = ch * kChunk;
            const size_t len = std::min(kChunk, bytes - off);
            std::vector<uint8_t> buf(src + off, src + off + len);
            store_->set(prefix + "/" + std::to_string(ch) + "/" + std::to_string(rank_), buf);
        }
        store_->wait(keys);
        std::vector<uint8_t> out(bytes * static_cast<size_t>(world_));
        for (int r = 0; r < world_; ++r) {
            for (size_t ch = 0; ch < nchunks; ++ch) {
                const size_t off = ch * kChunk;
                const size_t len = std::min(kChunk, bytes - off);
                auto v = store_->get(prefix + "/" + std::to_string(ch) + "/" +
                                     std::to_string(r));
                TORCH_CHECK(v.size() == len, "store all-gather: 数据长度不一致");
                std::memcpy(out.data() + static_cast<size_t>(r) * bytes + off, v.data(), len);
            }
        }
        auto flat = torch::from_blob(
                        out.data(),
                        {static_cast<int64_t>(out.size() / c.element_size())},
                        torch::TensorOptions().dtype(c.scalar_type()))
                        .clone();
        const int64_t last = c.size(-1);
        const int64_t rows = c.numel() / last;
        auto shaped = flat.reshape({world_, rows, last}).permute({1, 0, 2}).contiguous();
        auto sizes = c.sizes().vec();
        sizes.back() = last * world_;
        return shaped.reshape(sizes);
    }

    int tp_ = 1;
    int rank_ = 0;
    int world_ = 1;
    torch::Device device_{torch::kCPU};
    c10::intrusive_ptr<c10d::TCPStore> store_;
    detail::NcclComm comm_ = nullptr;
    mutable int64_t seq_ = 0;
};

}  // namespace qwen4
