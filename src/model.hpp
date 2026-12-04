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
};

struct Request {
    std::vector<int64_t> prompt;
    int64_t max_new_tokens = 32;
    bool ignore_eos = false;
};

struct Result {
    std::vector<int64_t> tokens;
    std::string finish_reason;
};

class Engine {
public:
    explicit Engine(const std::filesystem::path& model_dir, EngineOptions options = {});
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    const TextConfig& config() const;
    // 加载摘要：配置、张量数、字节数、缺失/形状不符项。
    std::string describe() const;
    // 前向 + 贪心生成。M0 阶段仅完成权重加载与校验。
    std::vector<Result> generate(const std::vector<Request>& requests) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
