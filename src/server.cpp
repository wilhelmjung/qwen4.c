// qwen4.c 常驻 OpenAI 兼容 HTTP 服务。
//
// 只依赖 POSIX socket（poll + 非阻塞读写）+ nlohmann/json，不引入额外 HTTP 库。
//
// 接口：
//   GET  /health                -> 200 {"status":"ok"}
//   GET  /metrics               -> 请求数 / token 数 / uptime / 调度器状态
//   GET  /v1/models             -> OpenAI 模型列表（便于评测器探活）
//   POST /v1/completions        -> OpenAI text_completion，支持 stream=true
//   POST /v1/chat/completions   -> OpenAI chat.completion，messages 的 content
//                                  必须是 token id 数组；纯文本返回 501
//
// 执行模型：
//   * 单线程事件循环 + 连续批处理（scheduler.hpp）。prompt 分块 prefill，每轮至多
//     处理一块，之后与其它在途请求一起 decode 一步；长 prompt 不会卡住别人的解码，
//     也不再逐 token 重算 prompt。
//   * HTTP 读写全部非阻塞：请求的读取、校验、排队都在事件循环里完成，生成期间
//     持续 poll 以发现新连接和客户端断开；SSE chunk 先写入每连接缓冲，可写时
//     再 flush。
//   * TP>1（torchrun 多进程，每 rank 一卡）：rank 0 跑 HTTP + scheduler leader；
//     其余 rank 不监听端口，只按广播出来的 command 执行相同的 engine 调用。
//     停止服务请给 rank 0 发 SIGTERM，由它广播 shutdown 让所有 rank 一起退出。
//
// 说明：C++ 侧没有 tokenizer，因此响应里的 `text` 字段是 token id 的十进制
// 字符串（流式每个 chunk 一个 id，非流式用空格连接），同时附带非标准的
// `token_ids` 数组。文本解码由 Python 前端完成。

#include "server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "scheduler.hpp"
#include "tp.hpp"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef POLLRDHUP
#define POLLRDHUP 0x2000
#endif

namespace qwen4 {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int /*sig*/) { g_stop = 1; }

// 空闲时的 poll 超时：只为周期性检查停止信号；有在途请求时超时为 0。
constexpr int kIdlePollMs = 200;
constexpr std::size_t kMaxHeaderBytes = 64 * 1024;
constexpr std::size_t kMaxConnections = 1024;
// 排队上限 = max_batch × 该系数，超过直接 503，避免无界排队。
constexpr std::size_t kQueueFactor = 8;
// Engine 未暴露 eos_token_id 时的兜底值（Qwen4-35B-A3B config.json）。
constexpr int64_t kFallbackEos = 248044;

struct Stats {
    uint64_t requests = 0;         // 完成并写出响应的生成请求数
    uint64_t cancelled = 0;        // 生成期间客户端断开的请求数
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    Clock::time_point started = Clock::now();
};

// 一条客户端连接。请求读取、生成、响应写出都由事件循环驱动，不阻塞等单个客户端。
struct Conn {
    int fd = -1;
    std::string inbuf;              // 请求读取缓冲
    std::string outbuf;             // 待写出的响应（SSE chunk / JSON）
    std::size_t out_off = 0;        // outbuf 已写出的偏移
    bool dead = false;              // 对端已断开，本轮结束后关闭
    bool close_after_flush = false; // 响应写完即关闭（Connection: close）
    bool dispatched = false;        // 请求已解析；不支持 keep-alive，之后的输入丢弃

    // 生成请求上下文；即时响应（health 等）不用。
    std::shared_ptr<ActiveReq> req;
    std::string id;
    int64_t created = 0;
    bool chat = false;
    bool stream = false;
    bool got_first_token = false;
    Clock::time_point t_start = Clock::now();
    Clock::time_point t_first{};
};

struct ServerContext {
    Scheduler* sched = nullptr;
    const TpContext* tp = nullptr;  // TP=1 时为 nullptr
    ServerOptions opts;
    SchedulerConfig sched_cfg;
    Stats stats;
    int64_t vocab_size = 0;
    int64_t next_id = 0;
    std::vector<std::unique_ptr<Conn>> conns;
    std::unordered_map<const ActiveReq*, Conn*> conn_by_req;
};

// ---------------------------------------------------------------------------
// socket / HTTP 基础
// ---------------------------------------------------------------------------

bool send_all(int fd, const std::string& s) {
    std::size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<std::size_t>(n);
    }
    return true;
}

bool set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

void set_nodelay(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool has_pending_output(const Conn& c) { return c.out_off < c.outbuf.size(); }

// 非阻塞写出；内核缓冲区满时保留剩余数据，等 POLLOUT 再继续。
// 返回 false 表示对端已断开。
bool flush_conn(Conn& c) {
    while (c.out_off < c.outbuf.size()) {
        const ssize_t n =
            ::send(c.fd, c.outbuf.data() + c.out_off, c.outbuf.size() - c.out_off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
            return false;
        }
        c.out_off += static_cast<std::size_t>(n);
    }
    c.outbuf.clear();
    c.out_off = 0;
    return true;
}

// 读空 socket 接收缓冲区。返回 false 表示对端已关闭（EOF）或出错。
bool drain_input(Conn& c) {
    char tmp[16384];
    while (true) {
        const ssize_t n = ::recv(c.fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
            return false;
        }
        if (n == 0) return false;
        if (!c.dispatched) c.inbuf.append(tmp, static_cast<std::size_t>(n));
    }
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;  // name 已转小写
    std::string body;

    std::string header(const std::string& name) const {
        for (const auto& kv : headers) {
            if (kv.first == name) return kv.second;
        }
        return {};
    }
};

enum class ParseResult { NeedMore, Ok, BadRequest, TooLarge };

// 从已读入的 buf 解析一个完整请求；头部或 body 未到齐时返回 NeedMore。
ParseResult parse_http_request(const std::string& buf, std::size_t max_body, HttpRequest& req) {
    // 头部不会超过 kMaxHeaderBytes：只在头部范围内找分隔符。每来一段 body 都会
    // 重新调用本函数，全量扫描会让大 body 的解析变成二次方。
    static const char kSep[] = "\r\n\r\n";
    const std::size_t scan = std::min(buf.size(), kMaxHeaderBytes + 4);
    const auto sep = std::search(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(scan),
                                 kSep, kSep + 4);
    if (sep == buf.begin() + static_cast<std::ptrdiff_t>(scan)) {
        return buf.size() > kMaxHeaderBytes ? ParseResult::BadRequest : ParseResult::NeedMore;
    }
    const std::size_t header_end = static_cast<std::size_t>(sep - buf.begin());

    std::istringstream hs(buf.substr(0, header_end));
    std::string line;
    if (!std::getline(hs, line)) return ParseResult::BadRequest;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        if (!(ls >> req.method >> req.path >> req.version)) return ParseResult::BadRequest;
    }
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::size_t pos = line.find(':');
        if (pos == std::string::npos) continue;
        req.headers.emplace_back(to_lower(trim(line.substr(0, pos))), trim(line.substr(pos + 1)));
    }

    const std::size_t q = req.path.find('?');
    if (q != std::string::npos) req.path = req.path.substr(0, q);

    std::size_t content_length = 0;
    const std::string cl = req.header("content-length");
    if (!cl.empty()) {
        try {
            content_length = static_cast<std::size_t>(std::stoull(cl));
        } catch (...) {
            return ParseResult::BadRequest;
        }
    }
    if (content_length > max_body) return ParseResult::TooLarge;

    const std::size_t body_start = header_end + 4;
    if (buf.size() - body_start < content_length) return ParseResult::NeedMore;
    req.body = buf.substr(body_start, content_length);
    return ParseResult::Ok;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

std::string http_response(int code, const std::string& content_type, const std::string& body) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << ' ' << status_text(code) << "\r\n"
       << "Content-Type: " << content_type << "\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n"
       << "\r\n"
       << body;
    return os.str();
}

std::string error_body(int code, const std::string& message) {
    return json{{"error",
                 json{{"message", message},
                      {"type", code >= 500 ? "server_error" : "invalid_request_error"},
                      {"code", code}}}}
        .dump();
}

// 即时响应：写入缓冲，写完即关闭。
void respond(Conn& c, int code, const std::string& content_type, const std::string& body) {
    c.outbuf += http_response(code, content_type, body);
    c.close_after_flush = true;
}

void respond_error(Conn& c, int code, const std::string& message) {
    respond(c, code, "application/json", error_body(code, message));
}

const char kSseHead[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: close\r\n"
    "Transfer-Encoding: chunked\r\n"
    "\r\n";

// 一个 SSE 事件 = 一个 HTTP chunk，整帧放进缓冲，由一次 send 发出，
// 避免 Nagle / delayed-ACK 把小包间隔拖到 40ms。
void sse_event(Conn& c, const std::string& data) {
    const std::string payload = "data: " + data + "\n\n";
    char lenbuf[32];
    std::snprintf(lenbuf, sizeof(lenbuf), "%zx\r\n", payload.size());
    c.outbuf += lenbuf;
    c.outbuf += payload;
    c.outbuf += "\r\n";
}

void sse_finish(Conn& c) { c.outbuf += "0\r\n\r\n"; }

// ---------------------------------------------------------------------------
// JSON 辅助
// ---------------------------------------------------------------------------

int64_t now_unix() { return static_cast<int64_t>(std::time(nullptr)); }

json make_usage(std::size_t prompt_tokens, std::size_t completion_tokens) {
    return json{{"prompt_tokens", prompt_tokens},
                {"completion_tokens", completion_tokens},
                {"total_tokens", prompt_tokens + completion_tokens}};
}

// 无 tokenizer：用十进制 token id 表示文本。
std::string tokens_to_text(const std::vector<int64_t>& tokens) {
    std::string out;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        if (i) out.push_back(' ');
        out += std::to_string(tokens[i]);
    }
    return out;
}

json tokens_json(const std::vector<int64_t>& tokens) {
    json arr = json::array();
    for (const int64_t t : tokens) arr.push_back(t);
    return arr;
}

enum class PromptStatus { Ok, BadRequest, NotImplemented };

PromptStatus extract_completion_prompt(const json& body, std::vector<int64_t>& out,
                                       std::string& err) {
    if (!body.contains("prompt")) {
        err = "missing field: prompt";
        return PromptStatus::BadRequest;
    }
    const json& p = body["prompt"];
    const json* arr = nullptr;
    if (p.is_array()) {
        if (p.empty()) {
            err = "prompt array is empty";
            return PromptStatus::BadRequest;
        }
        // OpenAI 允许 batch（数组的数组）；本服务只支持单条，取第一个。
        if (p.front().is_array()) {
            arr = &p.front();
        } else {
            arr = &p;
        }
    } else if (p.is_string()) {
        err = "text prompts are not supported by the C++ server (no tokenizer); "
              "pass prompt as an array of token ids";
        return PromptStatus::BadRequest;
    } else {
        err = "prompt must be an array of token ids";
        return PromptStatus::BadRequest;
    }
    for (const auto& t : *arr) {
        if (!t.is_number_integer()) {
            err = "prompt must contain only integer token ids";
            return PromptStatus::BadRequest;
        }
        out.push_back(t.get<int64_t>());
    }
    if (out.empty()) {
        err = "prompt array is empty";
        return PromptStatus::BadRequest;
    }
    return PromptStatus::Ok;
}

PromptStatus extract_chat_prompt(const json& body, std::vector<int64_t>& out, std::string& err) {
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        err = "messages must be a non-empty array";
        return PromptStatus::BadRequest;
    }
    for (const auto& m : body["messages"]) {
        if (!m.is_object() || !m.contains("content")) {
            err = "each message must be an object with a content field";
            return PromptStatus::BadRequest;
        }
        const json& c = m["content"];
        if (c.is_array()) {
            for (const auto& t : c) {
                if (!t.is_number_integer()) {
                    err = "message content arrays must contain only integer token ids";
                    return PromptStatus::BadRequest;
                }
                out.push_back(t.get<int64_t>());
            }
        } else if (c.is_string()) {
            err = "text chat messages are not supported by the C++ server (no tokenizer); "
                  "send message content as token id arrays";
            return PromptStatus::NotImplemented;
        } else {
            err = "unsupported message content type";
            return PromptStatus::BadRequest;
        }
    }
    if (out.empty()) {
        err = "messages produced an empty prompt";
        return PromptStatus::BadRequest;
    }
    return PromptStatus::Ok;
}

bool validate_token_ids(const std::vector<int64_t>& ids, int64_t vocab_size, std::string& err) {
    for (const int64_t id : ids) {
        if (id < 0 || id >= vocab_size) {
            err = "token id out of range [0, " + std::to_string(vocab_size) + "): " +
                  std::to_string(id);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------

int64_t env_int(const char* name, int64_t fallback, int64_t lo, int64_t hi) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed < lo || parsed > hi) {
        std::cerr << "[serve] WARN: 忽略非法的 " << name << "=" << v << "\n";
        return fallback;
    }
    return static_cast<int64_t>(parsed);
}

// ServerOptions（--max-batch / --max-context / --prefill-chunk）先生效；环境变量若设置
// 则覆盖；都没有用调度器默认值。
SchedulerConfig make_scheduler_config(const ServerOptions& opts) {
    SchedulerConfig cfg;
    if (opts.max_batch > 0) cfg.max_batch = opts.max_batch;
    if (opts.max_context > 0) cfg.max_context = opts.max_context;
    if (opts.prefill_chunk > 0) cfg.prefill_chunk = opts.prefill_chunk;
    cfg.max_batch = static_cast<int>(env_int("QWEN4_MAX_BATCH", cfg.max_batch, 1, 4096));
    cfg.max_context = env_int("QWEN4_MAX_CONTEXT", cfg.max_context, 1, INT64_MAX);
    cfg.prefill_chunk = env_int("QWEN4_PREFILL_CHUNK", cfg.prefill_chunk, 1, INT64_MAX);
    return cfg;
}

// Engine 把 eos_token_id 藏在 Impl 里，describe() 输出的 " eos=N" 是唯一的公开来源。
int64_t detect_eos_token_id(const Engine& engine) {
    const std::string desc = engine.describe();
    for (std::size_t pos = desc.find(" eos="); pos != std::string::npos;
         pos = desc.find(" eos=", pos + 5)) {
        char* end = nullptr;
        const long long v = std::strtoll(desc.c_str() + pos + 5, &end, 10);
        if (end != desc.c_str() + pos + 5 && v >= 0) return static_cast<int64_t>(v);
    }
    std::cerr << "[serve] WARN: Engine 未暴露 eos_token_id，按 Qwen4-35B-A3B 的 " << kFallbackEos
              << " 处理\n";
    return kFallbackEos;
}

// ---------------------------------------------------------------------------
// 生成请求
// ---------------------------------------------------------------------------

std::string chunk_object(const Conn& c) {
    return c.chat ? "chat.completion.chunk" : "text_completion";
}

json token_chunk(const ServerContext& ctx, const Conn& c, int64_t tok) {
    json choice;
    if (c.chat) {
        choice = json{{"index", 0},
                      {"delta", json{{"content", std::to_string(tok)}}},
                      {"token_ids", json::array({tok})},
                      {"finish_reason", nullptr}};
    } else {
        choice = json{{"index", 0},
                      {"text", std::to_string(tok)},
                      {"token_ids", json::array({tok})},
                      {"logprobs", nullptr},
                      {"finish_reason", nullptr}};
    }
    return json{{"id", c.id},
                {"object", chunk_object(c)},
                {"created", c.created},
                {"model", ctx.opts.model_name},
                {"choices", json::array({choice})}};
}

// 请求结束：流式补 finish_reason + usage + [DONE]，非流式返回完整 JSON。
void finalize_request(ServerContext& ctx, Conn& c, const ActiveReq& r) {
    if (c.dead) return;
    const double total_ms = elapsed_ms(c.t_start, Clock::now());
    if (c.stream) {
        json final_choice;
        if (c.chat) {
            final_choice = json{{"index", 0}, {"delta", json::object()}, {"finish_reason", r.finish_reason}};
        } else {
            final_choice = json{{"index", 0},
                                {"text", ""},
                                {"logprobs", nullptr},
                                {"finish_reason", r.finish_reason}};
        }
        const json final_chunk = {
            {"id", c.id},
            {"object", chunk_object(c)},
            {"created", c.created},
            {"model", ctx.opts.model_name},
            {"choices", json::array({final_choice})},
            {"usage", make_usage(r.prompt.size(), r.generated.size())},
        };
        sse_event(c, final_chunk.dump());
        sse_event(c, "[DONE]");
        sse_finish(c);
    } else {
        json choice;
        if (c.chat) {
            choice = json{{"index", 0},
                          {"message", json{{"role", "assistant"},
                                           {"content", tokens_to_text(r.generated)}}},
                          {"token_ids", tokens_json(r.generated)},
                          {"finish_reason", r.finish_reason}};
        } else {
            choice = json{{"index", 0},
                          {"text", tokens_to_text(r.generated)},
                          {"token_ids", tokens_json(r.generated)},
                          {"logprobs", nullptr},
                          {"finish_reason", r.finish_reason}};
        }
        const json payload = {
            {"id", c.id},
            {"object", c.chat ? "chat.completion" : "text_completion"},
            {"created", c.created},
            {"model", ctx.opts.model_name},
            {"choices", json::array({choice})},
            {"usage", make_usage(r.prompt.size(), r.generated.size())},
        };
        c.outbuf += http_response(200, "application/json", payload.dump());
    }
    c.close_after_flush = true;
    ctx.stats.requests += 1;
    ctx.stats.prompt_tokens += r.prompt.size();
    ctx.stats.completion_tokens += r.generated.size();
    const double ttft_ms = c.got_first_token ? elapsed_ms(c.t_start, c.t_first) : total_ms;
    std::cerr << "[serve] " << (c.chat ? "chat" : "completion") << (c.stream ? " stream" : "")
              << " id=" << c.id << " prompt=" << r.prompt.size() << " max_tokens=" << r.max_tokens
              << " -> " << r.generated.size() << " tokens (" << r.finish_reason << ")"
              << " ttft=" << ttft_ms << " ms total=" << total_ms << " ms\n";
}

// 客户端断开：取消其生成请求，释放 batch 位置。计数在请求移出 batch 时统一做。
void cancel_request(ServerContext& ctx, Conn& c) {
    if (!c.req) return;
    Scheduler::cancel(*c.req);
    ctx.conn_by_req.erase(c.req.get());
    c.req.reset();
}

// 解析 /v1/completions 与 /v1/chat/completions 的公共部分，校验后交给调度器。
void start_generation(ServerContext& ctx, Conn& c, const json& body, bool chat) {
    std::vector<int64_t> prompt;
    std::string err;
    const PromptStatus ps = chat ? extract_chat_prompt(body, prompt, err)
                                  : extract_completion_prompt(body, prompt, err);
    if (ps == PromptStatus::NotImplemented) {
        respond_error(c, 501, err);
        return;
    }
    if (ps != PromptStatus::Ok) {
        respond_error(c, 400, err);
        return;
    }
    if (!validate_token_ids(prompt, ctx.vocab_size, err)) {
        respond_error(c, 400, err);
        return;
    }

    // 只支持贪心解码。
    if (body.contains("temperature") && body["temperature"].is_number() &&
        body["temperature"].get<double>() > 0.0) {
        respond_error(c, 400, "only greedy decoding is supported (temperature must be 0)");
        return;
    }
    if (body.contains("n") && body["n"].is_number_integer() && body["n"].get<int64_t>() != 1) {
        respond_error(c, 400, "only n=1 is supported");
        return;
    }

    auto req = std::make_shared<ActiveReq>();
    req->prompt = std::move(prompt);
    req->ignore_eos = body.value("ignore_eos", false);
    req->max_tokens = ctx.opts.default_max_tokens;
    if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        req->max_tokens = body["max_tokens"].get<int64_t>();
    } else if (body.contains("max_completion_tokens") &&
               body["max_completion_tokens"].is_number_integer()) {
        req->max_tokens = body["max_completion_tokens"].get<int64_t>();
    }
    if (req->max_tokens < 0) {
        respond_error(c, 400, "max_tokens must be >= 0");
        return;
    }
    req->max_tokens = std::min(req->max_tokens, ctx.opts.max_new_tokens_cap);

    // DecodeState 没有容量参数，准入只校验长度：prompt + max_tokens <= max-context。
    const int64_t total = static_cast<int64_t>(req->prompt.size()) + req->max_tokens;
    if (total > ctx.sched_cfg.max_context) {
        respond_error(c, 400,
                      "prompt_tokens + max_tokens (" + std::to_string(total) +
                          ") exceeds max-context (" + std::to_string(ctx.sched_cfg.max_context) + ")");
        return;
    }
    // 在途 = 正在 decode + 正在 prefill + 排队。
    const std::size_t in_flight =
        ctx.sched->running() + ctx.sched->prefilling() + ctx.sched->waiting();
    if (in_flight >= static_cast<std::size_t>(ctx.sched_cfg.max_batch) * kQueueFactor) {
        respond_error(c, 503, "server overloaded: too many queued requests");
        return;
    }

    c.chat = chat;
    c.stream = body.value("stream", false);
    c.created = now_unix();
    c.id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++ctx.next_id);
    c.t_start = Clock::now();

    if (req->max_tokens == 0) {
        req->finish_reason = "length";  // 不占 batch：直接返回空结果
        finalize_request(ctx, c, *req);
        return;
    }

    Conn* pc = &c;
    req->on_token = [&ctx, pc](int64_t tok) {
        if (pc->dead) return false;
        if (!pc->got_first_token) {
            pc->got_first_token = true;
            pc->t_first = Clock::now();
        }
        if (pc->stream) sse_event(*pc, token_chunk(ctx, *pc, tok).dump());
        return true;
    };

    if (c.stream) c.outbuf += kSseHead;
    c.req = req;
    ctx.conn_by_req[req.get()] = &c;
    ctx.sched->submit(std::move(req));
}

// ---------------------------------------------------------------------------
// 路由
// ---------------------------------------------------------------------------

void handle_health(Conn& c) {
    respond(c, 200, "application/json", R"({"status":"ok"})");
}

void handle_metrics(const ServerContext& ctx, Conn& c) {
    json payload;
    payload["requests"] = ctx.stats.requests;
    payload["cancelled"] = ctx.stats.cancelled;
    payload["prompt_tokens"] = ctx.stats.prompt_tokens;
    payload["completion_tokens"] = ctx.stats.completion_tokens;
    payload["total_tokens"] = ctx.stats.prompt_tokens + ctx.stats.completion_tokens;
    payload["uptime_seconds"] = elapsed_ms(ctx.stats.started, Clock::now()) / 1000.0;
    payload["model"] = ctx.opts.model_name;
    payload["connections"] = ctx.conns.size();
    // 分块 prefill / 解码步的调度器指标。
    payload["prefill_chunks"] = ctx.sched->prefill_chunks();
    payload["prefill_tokens"] = ctx.sched->prefill_tokens();
    payload["prefill_done"] = ctx.sched->prefill_done();
    payload["decode_steps"] = ctx.sched->decode_steps();
    payload["avg_ttft_ms"] = ctx.sched->avg_ttft_ms();
    payload["avg_step_ms"] = ctx.sched->avg_step_ms();
    payload["avg_prefill_chunk_ms"] = ctx.sched->avg_prefill_chunk_ms();
    payload["scheduler"] = json{{"running", ctx.sched->running()},
                                {"prefilling", ctx.sched->prefilling()},
                                {"waiting", ctx.sched->waiting()},
                                {"steps", ctx.sched->steps()},
                                {"max_batch", ctx.sched_cfg.max_batch},
                                {"max_context", ctx.sched_cfg.max_context},
                                {"prefill_chunk", ctx.sched_cfg.prefill_chunk}};
    respond(c, 200, "application/json", payload.dump());
}

void handle_models(const ServerContext& ctx, Conn& c) {
    const json payload = {
        {"object", "list"},
        {"data", json::array({json{{"id", ctx.opts.model_name},
                                   {"object", "model"},
                                   {"created", now_unix()},
                                   {"owned_by", "qwen4.c"}}})},
    };
    respond(c, 200, "application/json", payload.dump());
}

void route(ServerContext& ctx, Conn& c, const HttpRequest& req) {
    if (req.method == "GET") {
        if (req.path == "/health") {
            handle_health(c);
        } else if (req.path == "/metrics") {
            handle_metrics(ctx, c);
        } else if (req.path == "/v1/models") {
            handle_models(ctx, c);
        } else {
            respond_error(c, 404, "not found: " + req.path);
        }
        return;
    }
    if (req.method == "POST") {
        const bool chat = req.path == "/v1/chat/completions";
        if (!chat && req.path != "/v1/completions") {
            respond_error(c, 404, "not found: " + req.path);
            return;
        }
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            respond_error(c, 400, std::string("invalid JSON body: ") + e.what());
            return;
        }
        if (!body.is_object()) {
            respond_error(c, 400, "request body must be a JSON object");
            return;
        }
        start_generation(ctx, c, body, chat);
        return;
    }
    respond_error(c, 405, "method not allowed: " + req.method);
}

// 尝试从 inbuf 解析一个完整请求；数据未到齐则等下一轮。
void drive_request(ServerContext& ctx, Conn& c) {
    HttpRequest req;
    const ParseResult pr = parse_http_request(c.inbuf, ctx.opts.max_body_bytes, req);
    if (pr == ParseResult::NeedMore) return;
    c.dispatched = true;
    c.inbuf.clear();
    c.inbuf.shrink_to_fit();
    switch (pr) {
        case ParseResult::Ok:
            route(ctx, c, req);
            break;
        case ParseResult::TooLarge:
            respond_error(c, 413, "request body too large");
            break;
        default:
            respond_error(c, 400, "malformed HTTP request");
            break;
    }
}

// ---------------------------------------------------------------------------
// 事件循环（leader）
// ---------------------------------------------------------------------------

void accept_connections(ServerContext& ctx, int listen_fd) {
    while (true) {
        const int fd = ::accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR) continue;
            return;  // EAGAIN：暂时没有新连接
        }
        set_nonblocking(fd);
        set_nodelay(fd);
        if (ctx.conns.size() >= kMaxConnections) {
            const std::string resp = http_response(503, "application/json",
                                                   error_body(503, "too many connections"));
            send_all(fd, resp);
            ::close(fd);
            continue;
        }
        auto c = std::make_unique<Conn>();
        c->fd = fd;
        ctx.conns.push_back(std::move(c));
    }
}

// 关闭并移除已断开、或响应已写完的连接。
void reap_connections(ServerContext& ctx) {
    for (auto it = ctx.conns.begin(); it != ctx.conns.end();) {
        Conn& c = **it;
        const bool flushed = c.close_after_flush && !has_pending_output(c);
        if (!c.dead && !flushed) {
            ++it;
            continue;
        }
        if (c.dead) cancel_request(ctx, c);
        ::close(c.fd);
        it = ctx.conns.erase(it);
    }
}

int run_leader(ServerContext& ctx, int listen_fd) {
    std::vector<struct pollfd> pfds;
    while (!g_stop) {
        pfds.clear();
        pfds.push_back({listen_fd, POLLIN, 0});
        for (const auto& c : ctx.conns) {
            short ev = 0;
            // 还在读请求或正在生成的连接要监视输入，以及时发现客户端断开。
            if (!c->close_after_flush) ev |= POLLIN | POLLRDHUP;
            if (has_pending_output(*c)) ev |= POLLOUT;
            pfds.push_back({c->fd, ev, 0});
        }
        const std::size_t n_polled = pfds.size() - 1;
        const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()),
                              ctx.sched->has_work() ? 0 : kIdlePollMs);
        if (pr < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("poll failed: ") + std::strerror(errno));
        }
        // pr == 0（无 socket 事件）也要往下走：生成由调度器推进，不依赖网络事件。
        if (pr > 0) {
            if (pfds[0].revents & POLLIN) accept_connections(ctx, listen_fd);
            for (std::size_t i = 0; i < n_polled; ++i) {
                Conn& c = *ctx.conns[i];
                const short re = pfds[i + 1].revents;
                if (c.dead || re == 0) continue;
                if (re & (POLLERR | POLLHUP | POLLNVAL)) {
                    c.dead = true;
                    continue;
                }
                if (re & (POLLIN | POLLRDHUP)) {
                    if (!drain_input(c)) {
                        c.dead = true;
                        continue;
                    }
                    if (!c.dispatched) drive_request(ctx, c);
                }
                if (has_pending_output(c) && !flush_conn(c)) c.dead = true;
            }
        }

        // 生成：一轮调度（TP>1 时含广播），随后收尾已结束的请求。
        if (ctx.sched->has_work()) ctx.sched->step(ctx.tp);
        for (auto& r : ctx.sched->take_finished()) {
            if (r->cancelled) {  // 客户端断开：连接已关闭，结果无人接收
                ctx.stats.cancelled += 1;
                std::cerr << "[serve] cancelled prompt=" << r->prompt.size() << " after "
                          << r->generated.size() << " generated tokens\n";
            }
            const auto it = ctx.conn_by_req.find(r.get());
            if (it == ctx.conn_by_req.end()) continue;
            Conn& c = *it->second;
            ctx.conn_by_req.erase(it);
            c.req.reset();
            finalize_request(ctx, c, *r);
        }

        // 把本轮新产生的输出尽量写出。
        for (auto& c : ctx.conns) {
            if (c->dead || !has_pending_output(*c)) continue;
            if (!flush_conn(*c)) c->dead = true;
        }
        reap_connections(ctx);
    }
    return 0;
}

int create_listen_socket(const std::string& host, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        throw std::runtime_error("invalid --host: " + host);
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        const std::string msg = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("bind failed on " + host + ":" + std::to_string(port) + ": " + msg);
    }
    if (::listen(fd, 512) < 0) {
        const std::string msg = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("listen failed: " + msg);
    }
    return fd;
}

}  // namespace

int run_server(Engine& engine, const ServerOptions& options) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    // TP>1 时 Engine 构造已经初始化了 TpContext，经进程内登记取回。
    TpContext* tp = TpContext::active();
    const bool tp_enabled = tp != nullptr && tp->enabled();
    const bool follower = tp_enabled && tp->rank() != 0;

    SchedulerConfig scfg = make_scheduler_config(options);
    scfg.eos_token_id = detect_eos_token_id(engine);
    Scheduler sched(engine, scfg, /*leader=*/!follower);

    if (follower) {
        // 非 rank 0：不监听端口，只跟随 leader 的 command 参与 lockstep。
        std::cout << "[serve] tp rank " << tp->rank() << "/" << tp->world()
                  << ": follower, waiting for rank 0" << std::endl;
        sched.run_follower(*tp);
        tp->barrier();  // 等所有 rank 都离开 lockstep，再销毁 NCCL comm
        std::cout << "[serve] tp rank " << tp->rank() << " stopped" << std::endl;
        return 0;
    }

    ServerContext ctx;
    ctx.sched = &sched;
    ctx.tp = tp_enabled ? tp : nullptr;
    ctx.opts = options;
    ctx.sched_cfg = scfg;
    ctx.vocab_size = engine.config().vocab_size;

    const int listen_fd = create_listen_socket(options.host, options.port);
    set_nonblocking(listen_fd);
    std::cout << "listening on " << options.host << ":" << options.port
              << " (max_batch=" << scfg.max_batch << " max_context=" << scfg.max_context
              << " prefill_chunk=" << scfg.prefill_chunk << " eos=" << scfg.eos_token_id
              << (tp_enabled ? " tp=leader" : "") << ")"
              << std::endl;

    int rc = 0;
    try {
        rc = run_leader(ctx, listen_fd);
    } catch (const std::exception& e) {
        std::cerr << "[serve] fatal: " << e.what() << "\n";
        rc = 1;
    }
    for (auto& c : ctx.conns) {
        ::close(c->fd);
    }
    ctx.conns.clear();
    ::close(listen_fd);

    if (tp_enabled && rc == 0) {
        // 正常退出：通知 follower 一起停机。leader 异常退出时无法保证送达，
        // 由启动器（torchrun）负责清理其余 rank。
        Scheduler::broadcast_shutdown(*tp);
        tp->barrier();
    }
    std::cout << (rc == 0 ? "server stopped" : "server aborted") << std::endl;
    return rc;
}

}  // namespace qwen4
