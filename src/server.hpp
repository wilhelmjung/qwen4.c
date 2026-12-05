#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "model.hpp"

namespace qwen4 {

// 常驻 OpenAI 兼容 HTTP 服务配置。
//
// 设计约束（M0）：
//   * 单线程串行处理请求（先正确，后并发）。
//   * C++ 侧没有 tokenizer，因此 /v1/completions 的 prompt 只接受 token id
//     数组；/v1/chat/completions 只接受 content 为 token id 数组的 messages，
//     纯文本 messages 返回 501。文本 <-> token 的转换由 Python 前端负责。
//   * 只支持贪心解码（temperature=0）；temperature>0 返回 400。
//   * 流式输出是真正的逐 token 流：Engine::generate() 每次只生成 1 个 token，
//     与一次性生成 N 个 token 的前向次数相同（引擎当前无 KV cache，每次
//     forward 都重算整段 prompt），因此不额外增加计算量。
struct ServerOptions {
    std::string host = "0.0.0.0";
    int port = 30008;
    std::string model_name = "qwen4";
    // 连续批处理：同时解码的最大序列数（<=0 用调度器默认）。
    int max_batch = 0;
    // 单请求 prompt + max_tokens 的上限（<=0 用调度器默认）。
    int64_t max_context = 0;
    // 每个 tick 最多 prefill 的 token 数（<=0 用调度器默认 2048）。
    int64_t prefill_chunk = 0;
    // 请求未给 max_tokens 时的默认生成长度。
    int64_t default_max_tokens = 32;
    // 单请求 max_tokens 上限，防止误用导致超长阻塞。
    int64_t max_new_tokens_cap = 8192;
    // 请求体上限（64k token 的 JSON 约 0.5 MiB，留足余量）。
    std::size_t max_body_bytes = 64u << 20;
};

// 启动服务并阻塞，直到收到 SIGINT / SIGTERM。
// 返回 0 表示正常退出；抛异常表示端口绑定等启动失败。
int run_server(Engine& engine, const ServerOptions& options);

}  // namespace qwen4
