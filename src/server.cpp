// qwen4.c 常驻 OpenAI 兼容 HTTP 服务（M0）。
//
// 只依赖 POSIX socket + nlohmann/json，不引入额外 HTTP 库。
// 单线程串行处理：accept -> 读完整请求 -> 生成 -> 写响应 -> close。
//
// 接口：
//   GET  /health                -> 200 {"status":"ok"}
//   GET  /metrics               -> 请求数 / token 数 / uptime
//   GET  /v1/models             -> OpenAI 模型列表（便于评测器探活）
//   POST /v1/completions        -> OpenAI text_completion，支持 stream=true
//   POST /v1/chat/completions   -> OpenAI chat.completion，messages 的 content
//                                  必须是 token id 数组；纯文本返回 501
//
// 说明：C++ 侧没有 tokenizer，因此响应里的 `text` 字段是 token id 的十进制
// 字符串（流式每个 chunk 一个 id，非流式用空格连接），同时附带非标准的
// `token_ids` 数组。文本解码由 Python 前端完成。

#include "server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cctype>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace qwen4 {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int /*sig*/) { g_stop = 1; }

struct Stats {
    uint64_t requests = 0;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
    Clock::time_point started = Clock::now();
};

struct ServerContext {
    Engine* engine = nullptr;
    ServerOptions opts;
    Stats stats;
    int64_t vocab_size = 0;
};

// ---------------------------------------------------------------------------
// socket / HTTP 基础
// ---------------------------------------------------------------------------

bool send_all(int fd, const void* data, std::size_t len) {
    const char* p = static_cast<const char*>(data);
    while (len > 0) {
        const ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<std::size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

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

enum class ReadResult { Ok, Closed, BadRequest, TooLarge };

ReadResult read_http_request(int fd, HttpRequest& req, std::size_t max_body) {
    std::string buf;
    char tmp[8192];
    std::size_t header_end = std::string::npos;
    while (true) {
        header_end = buf.find("\r\n\r\n");
        if (header_end != std::string::npos) break;
        if (buf.size() > 64 * 1024) return ReadResult::BadRequest;
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return ReadResult::Closed;
        }
        if (n == 0) return ReadResult::Closed;
        buf.append(tmp, static_cast<std::size_t>(n));
    }

    const std::string head = buf.substr(0, header_end);
    std::string rest = buf.substr(header_end + 4);

    std::istringstream hs(head);
    std::string line;
    if (!std::getline(hs, line)) return ReadResult::BadRequest;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        if (!(ls >> req.method >> req.path >> req.version)) return ReadResult::BadRequest;
    }
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const std::size_t pos = line.find(':');
        if (pos == std::string::npos) continue;
        req.headers.emplace_back(to_lower(trim(line.substr(0, pos))),
                                 trim(line.substr(pos + 1)));
    }

    const std::size_t q = req.path.find('?');
    if (q != std::string::npos) req.path = req.path.substr(0, q);

    std::size_t content_length = 0;
    const std::string cl = req.header("content-length");
    if (!cl.empty()) {
        try {
            content_length = static_cast<std::size_t>(std::stoull(cl));
        } catch (...) {
            return ReadResult::BadRequest;
        }
    }
    if (content_length > max_body) return ReadResult::TooLarge;

    req.body = std::move(rest);
    while (req.body.size() < content_length) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return ReadResult::Closed;
        }
        if (n == 0) return ReadResult::Closed;
        req.body.append(tmp, static_cast<std::size_t>(n));
    }
    if (req.body.size() > content_length) req.body.resize(content_length);
    return ReadResult::Ok;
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
        default: return "Error";
    }
}

bool write_http_response(int fd, int code, const std::string& content_type,
                         const std::string& body) {
    std::ostringstream os;
    os << "HTTP/1.1 " << code << ' ' << status_text(code) << "\r\n"
       << "Content-Type: " << content_type << "\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n"
       << "\r\n";
    return send_str(fd, os.str()) && send_str(fd, body);
}

bool write_json(int fd, int code, const json& payload) {
    return write_http_response(fd, code, "application/json", payload.dump());
}

bool write_error(int fd, int code, const std::string& message) {
    return write_json(fd, code,
                      json{{"error", json{{"message", message},
                                          {"type", code == 400 ? "invalid_request_error"
                                                               : "server_error"},
                                          {"code", code}}}});
}

// SSE：chunked 编码，每个事件一个 chunk，最后 0\r\n\r\n 收尾。
class SseWriter {
public:
    explicit SseWriter(int fd) : fd_(fd) {}

    bool begin() {
        static const char kHead[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "Transfer-Encoding: chunked\r\n"
            "\r\n";
        return send_all(fd_, kHead, sizeof(kHead) - 1);
    }

    bool event(const std::string& data) {
        const std::string payload = "data: " + data + "\n\n";
        char lenbuf[32];
        const int n = std::snprintf(lenbuf, sizeof(lenbuf), "%zx\r\n", payload.size());
        return send_all(fd_, lenbuf, static_cast<std::size_t>(n)) &&
               send_str(fd_, payload) && send_str(fd_, "\r\n");
    }

    bool done() { return event("[DONE]"); }

    bool finish() { return send_str(fd_, "0\r\n\r\n"); }

private:
    int fd_;
};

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

PromptStatus extract_chat_prompt(const json& body, std::vector<int64_t>& out,
                                 std::string& err) {
    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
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

bool validate_token_ids(const std::vector<int64_t>& ids, int64_t vocab_size,
                        std::string& err) {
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
// 生成
// ---------------------------------------------------------------------------

struct GenParams {
    std::vector<int64_t> prompt;
    int64_t max_tokens = 32;
    bool ignore_eos = false;
};

// 一次性生成（非流式）。
Result generate_once(Engine& engine, const GenParams& p) {
    Request r;
    r.prompt = p.prompt;
    r.max_new_tokens = p.max_tokens;
    r.ignore_eos = p.ignore_eos;
    auto results = engine.generate({r});
    return std::move(results.front());
}

// 逐 token 生成（流式）。引擎无 KV cache，每次 forward 都重算整段 prompt，
// 因此逐 token 调用与一次性生成 N 个 token 的前向次数相同，不增加计算量。
// on_token 返回 false 表示客户端已断开，提前停止。
template <typename OnToken>
void generate_stream(Engine& engine, const GenParams& p, OnToken&& on_token,
                     std::vector<int64_t>& out, std::string& finish_reason) {
    std::vector<int64_t> ids = p.prompt;
    finish_reason = "length";
    for (int64_t i = 0; i < p.max_tokens; ++i) {
        Request r;
        r.prompt = ids;
        r.max_new_tokens = 1;
        r.ignore_eos = p.ignore_eos;
        auto results = engine.generate({r});
        const Result& res = results.front();
        if (res.tokens.empty()) {
            finish_reason = "length";
            return;
        }
        const int64_t tok = res.tokens.front();
        out.push_back(tok);
        if (!on_token(tok)) return;  // 客户端断开
        if (res.finish_reason == "stop") {
            finish_reason = "stop";
            return;
        }
        ids.push_back(tok);
    }
}

// ---------------------------------------------------------------------------
// 路由处理
// ---------------------------------------------------------------------------

void handle_health(int fd) {
    write_http_response(fd, 200, "application/json", R"({"status":"ok"})");
}

void handle_metrics(ServerContext& ctx, int fd) {
    const double uptime =
        std::chrono::duration<double>(Clock::now() - ctx.stats.started).count();
    const json payload = {
        {"requests", ctx.stats.requests},
        {"prompt_tokens", ctx.stats.prompt_tokens},
        {"completion_tokens", ctx.stats.completion_tokens},
        {"total_tokens", ctx.stats.prompt_tokens + ctx.stats.completion_tokens},
        {"uptime_seconds", uptime},
        {"model", ctx.opts.model_name},
    };
    write_json(fd, 200, payload);
}

void handle_models(ServerContext& ctx, int fd) {
    const json payload = {
        {"object", "list"},
        {"data", json::array({json{{"id", ctx.opts.model_name},
                                   {"object", "model"},
                                   {"created", now_unix()},
                                   {"owned_by", "qwen4.c"}}})},
    };
    write_json(fd, 200, payload);
}

void handle_completions(ServerContext& ctx, const HttpRequest& req, int fd, bool chat) {
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception& e) {
        write_error(fd, 400, std::string("invalid JSON body: ") + e.what());
        return;
    }
    if (!body.is_object()) {
        write_error(fd, 400, "request body must be a JSON object");
        return;
    }

    std::vector<int64_t> prompt;
    std::string err;
    const PromptStatus ps =
        chat ? extract_chat_prompt(body, prompt, err)
             : extract_completion_prompt(body, prompt, err);
    if (ps == PromptStatus::NotImplemented) {
        write_error(fd, 501, err);
        return;
    }
    if (ps != PromptStatus::Ok) {
        write_error(fd, 400, err);
        return;
    }
    if (!validate_token_ids(prompt, ctx.vocab_size, err)) {
        write_error(fd, 400, err);
        return;
    }

    // 只支持贪心解码。
    if (body.contains("temperature") && body["temperature"].is_number()) {
        const double t = body["temperature"].get<double>();
        if (t > 0.0) {
            write_error(fd, 400,
                        "only greedy decoding is supported (temperature must be 0)");
            return;
        }
    }
    if (body.contains("n") && body["n"].is_number_integer() &&
        body["n"].get<int64_t>() != 1) {
        write_error(fd, 400, "only n=1 is supported");
        return;
    }

    GenParams gp;
    gp.prompt = prompt;
    gp.ignore_eos = body.value("ignore_eos", false);
    if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
        gp.max_tokens = body["max_tokens"].get<int64_t>();
    } else if (body.contains("max_completion_tokens") &&
               body["max_completion_tokens"].is_number_integer()) {
        gp.max_tokens = body["max_completion_tokens"].get<int64_t>();
    } else {
        gp.max_tokens = ctx.opts.default_max_tokens;
    }
    if (gp.max_tokens < 0) {
        write_error(fd, 400, "max_tokens must be >= 0");
        return;
    }
    if (gp.max_tokens > ctx.opts.max_new_tokens_cap) {
        gp.max_tokens = ctx.opts.max_new_tokens_cap;
    }

    const bool stream = body.value("stream", false);
    const std::string id_prefix = chat ? "chatcmpl-" : "cmpl-";
    const std::string object = chat ? "chat.completion" : "text_completion";
    const std::string chunk_object = chat ? "chat.completion.chunk" : "text_completion";

    const auto t0 = Clock::now();
    bool sse_started = false;
    try {
        if (!stream) {
            const Result res = generate_once(*ctx.engine, gp);
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            ctx.stats.requests += 1;
            ctx.stats.prompt_tokens += prompt.size();
            ctx.stats.completion_tokens += res.tokens.size();

            const std::string id = id_prefix + std::to_string(ctx.stats.requests);
            json choice;
            if (chat) {
                choice = json{{"index", 0},
                              {"message", json{{"role", "assistant"},
                                               {"content", tokens_to_text(res.tokens)}}},
                              {"token_ids", tokens_json(res.tokens)},
                              {"finish_reason", res.finish_reason}};
            } else {
                choice = json{{"index", 0},
                              {"text", tokens_to_text(res.tokens)},
                              {"token_ids", tokens_json(res.tokens)},
                              {"logprobs", nullptr},
                              {"finish_reason", res.finish_reason}};
            }
            const json payload = {
                {"id", id},
                {"object", object},
                {"created", now_unix()},
                {"model", ctx.opts.model_name},
                {"choices", json::array({choice})},
                {"usage", make_usage(prompt.size(), res.tokens.size())},
            };
            write_json(fd, 200, payload);
            std::cerr << "[serve] " << (chat ? "chat" : "completion")
                      << " prompt=" << prompt.size() << " max_tokens=" << gp.max_tokens
                      << " -> " << res.tokens.size() << " tokens in " << elapsed_ms
                      << " ms\n";
            return;
        }

        // 流式：先发头，再逐 token 发 SSE。
        SseWriter sse(fd);
        if (!sse.begin()) return;
        sse_started = true;
        const std::string id = id_prefix + std::to_string(ctx.stats.requests + 1);
        const int64_t created = now_unix();

        std::vector<int64_t> generated;
        std::string finish_reason;
        bool disconnected = false;
        generate_stream(
            *ctx.engine, gp,
            [&](int64_t tok) {
                json choice;
                if (chat) {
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
                const json chunk = {{"id", id},
                                    {"object", chunk_object},
                                    {"created", created},
                                    {"model", ctx.opts.model_name},
                                    {"choices", json::array({choice})}};
                if (!sse.event(chunk.dump())) {
                    disconnected = true;
                    return false;
                }
                return true;
            },
            generated, finish_reason);

        if (disconnected) {
            std::cerr << "[serve] client disconnected after " << generated.size()
                      << " tokens\n";
            return;
        }

        ctx.stats.requests += 1;
        ctx.stats.prompt_tokens += prompt.size();
        ctx.stats.completion_tokens += generated.size();

        // 收尾 chunk：finish_reason + usage（bench.py 从任意 chunk 读取 usage）。
        json final_choice;
        if (chat) {
            final_choice = json{{"index", 0},
                                {"delta", json::object()},
                                {"finish_reason", finish_reason}};
        } else {
            final_choice = json{{"index", 0},
                                {"text", ""},
                                {"logprobs", nullptr},
                                {"finish_reason", finish_reason}};
        }
        const json final_chunk = {
            {"id", id},
            {"object", chunk_object},
            {"created", created},
            {"model", ctx.opts.model_name},
            {"choices", json::array({final_choice})},
            {"usage", make_usage(prompt.size(), generated.size())},
        };
        sse.event(final_chunk.dump());
        sse.done();
        sse.finish();

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::cerr << "[serve] " << (chat ? "chat" : "completion") << " stream prompt="
                  << prompt.size() << " max_tokens=" << gp.max_tokens << " -> "
                  << generated.size() << " tokens in " << elapsed_ms << " ms\n";
    } catch (const std::exception& e) {
        std::cerr << "[serve] generation error: " << e.what() << "\n";
        if (sse_started) {
            // 头已发出，不能再写普通 HTTP 响应；用 SSE error 事件收尾。
            SseWriter sse(fd);
            sse.event(json{{"error", json{{"message", e.what()},
                                          {"type", "server_error"}}}}
                          .dump());
            sse.done();
            sse.finish();
        } else {
            write_error(fd, 500, std::string("generation failed: ") + e.what());
        }
    }
}

void handle_connection(ServerContext& ctx, int fd) {
    HttpRequest req;
    const ReadResult rr = read_http_request(fd, req, ctx.opts.max_body_bytes);
    if (rr == ReadResult::Closed) return;
    if (rr == ReadResult::TooLarge) {
        write_error(fd, 413, "request body too large");
        return;
    }
    if (rr == ReadResult::BadRequest) {
        write_error(fd, 400, "malformed HTTP request");
        return;
    }

    if (req.method == "GET") {
        if (req.path == "/health") {
            handle_health(fd);
        } else if (req.path == "/metrics") {
            handle_metrics(ctx, fd);
        } else if (req.path == "/v1/models") {
            handle_models(ctx, fd);
        } else {
            write_error(fd, 404, "not found: " + req.path);
        }
        return;
    }
    if (req.method == "POST") {
        if (req.path == "/v1/completions") {
            handle_completions(ctx, req, fd, /*chat=*/false);
        } else if (req.path == "/v1/chat/completions") {
            handle_completions(ctx, req, fd, /*chat=*/true);
        } else {
            write_error(fd, 404, "not found: " + req.path);
        }
        return;
    }
    write_error(fd, 405, "method not allowed: " + req.method);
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
        throw std::runtime_error("bind failed on " + host + ":" + std::to_string(port) +
                                 ": " + msg);
    }
    if (::listen(fd, 128) < 0) {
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

    ServerContext ctx;
    ctx.engine = &engine;
    ctx.opts = options;
    ctx.vocab_size = engine.config().vocab_size;

    const int listen_fd = create_listen_socket(options.host, options.port);
    std::cout << "listening on " << options.host << ":" << options.port << std::endl;

    while (!g_stop) {
        struct pollfd pfd {
            listen_fd, POLLIN, 0
        };
        const int pr = ::poll(&pfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        const int fd = ::accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR) continue;
            continue;
        }
        try {
            handle_connection(ctx, fd);
        } catch (const std::exception& e) {
            std::cerr << "[serve] connection error: " << e.what() << "\n";
        }
        ::close(fd);
    }

    ::close(listen_fd);
    std::cout << "server stopped" << std::endl;
    return 0;
}

}  // namespace qwen4
