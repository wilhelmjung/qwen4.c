#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "config.hpp"
#include "safetensors.hpp"

namespace qwen4 {

struct EngineOptions {
    int tp = 1;                       // 张量并行度
    std::vector<int> devices;         // 可见 GPU 序号
    bool load_vision = false;         // 视觉塔（文本推理不需要）
    bool load_mtp = false;            // MTP 层
    bool load_ple = true;             // PLE / Engram 表
    bool validate_shapes = true;
    // 计算设备："cpu" | "cuda" | "cuda:N"（N 为 CUDA_VISIBLE_DEVICES 内的序号）。
    // PLE n-gram 表始终留在主机内存，按需 gather 后再搬到计算设备。
    std::string device = "cpu";
};

struct Request {
    std::vector<int64_t> prompt;
    int64_t max_new_tokens = 32;
    bool ignore_eos = false;
    // 为 true 时 Result::logits 填入 prompt 最后位置的 float32 logits。
    bool want_logits = false;
};

struct Result {
    std::vector<int64_t> tokens;
    std::string finish_reason;
    std::vector<float> logits;  // [vocab]，仅 want_logits 时填充
};

class Engine {
public:
    explicit Engine(const std::filesystem::path& model_dir, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const TextConfig& config() const;
    // 加载摘要：配置、张量数、字节数、缺失/形状不符项、设备与加载状态。
    std::string describe() const;
    // 显式加载权重（--load）。generate() 会自动调用，重复调用无副作用。
    void load_weights();
    // 前向 + 贪心生成。
    std::vector<Result> generate(const std::vector<Request>& requests);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
