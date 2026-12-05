#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model.hpp"
#include "server.hpp"

namespace {

void usage() {
    std::cout <<
        "qwen4 - Qwen4-35B-A3B inference engine (A800 / SM80)\n"
        "\n"
        "Usage:\n"
        "  qwen4 --model DIR --inspect\n"
        "  qwen4 --model DIR --tokens 1,2,3 --max-new-tokens 32\n"
        "  qwen4 --model DIR --tokens 1,2,3 --max-new-tokens 0 --logits-out /tmp/logits.npy\n"
        "  qwen4 --model DIR --serve --port 30008\n"
        "\n"
        "Options:\n"
        "  --model DIR            model directory (config.json + safetensors)\n"
        "  --serve                run the resident OpenAI-compatible HTTP server\n"
        "  --port N               server port (default 30008)\n"
        "  --host ADDR            server bind address (default 0.0.0.0)\n"
        "  --max-batch N          max concurrent decode sequences (default 16)\n"
        "  --max-context N        max prompt+output tokens per request (default 131072)\n"
        "  --prefill-chunk N      prefill chunk interleaved with decode (default 2048)\n"
        "  --inspect              load and validate weight index, print summary\n"
        "  --load                 actually load weights (prints load stats)\n"
        "  --tokens IDS           comma-separated prompt token ids\n"
        "  --tokens-file FILE     prompt token ids: JSON array, or whitespace/comma separated\n"
        "  --max-new-tokens N     generation length (default 32; 0 = forward only)\n"
        "  --logits-out FILE      write last-position logits (float32); .npy or raw\n"
        "  --ignore-eos           do not stop at eos token\n"
        "  --device DEV           cpu | cuda | cuda:N (default cpu)\n"
        "  --tp N                 tensor parallel size (default 1)\n"
        "  --devices LIST         visible device ids, e.g. 0,1,2,3\n"
        "  --no-ple               skip PLE / Engram table\n"
        "  --help                 show this message\n";
}

std::vector<int64_t> parse_ids(const std::string& s) {
    std::vector<int64_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(std::stoll(item));
    }
    return out;
}

std::vector<int> parse_devices(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        out.push_back(std::stoi(item));
    }
    return out;
}

// 写 float32 .npy（v1.0，C 顺序）。
void write_npy_f32(const std::string& path, const std::vector<float>& data,
                   const std::vector<int64_t>& shape) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open " + path);
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) {
        header += std::to_string(shape[i]);
        if (i + 1 < shape.size()) header += ", ";
    }
    if (shape.size() == 1) header += ",";
    header += "), }";
    // 10 字节前缀 + header（含结尾 '\n'）补齐到 64 字节对齐
    const size_t total = 10 + header.size() + 1;
    const size_t pad = (64 - (total % 64)) % 64;
    header.append(pad, ' ');
    header += '\n';

    out.write("\x93NUMPY", 6);
    const char ver[2] = {1, 0};
    out.write(ver, 2);
    const uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!out) throw std::runtime_error("write failed: " + path);
}

void write_raw_f32(const std::string& path, const std::vector<float>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open " + path);
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!out) throw std::runtime_error("write failed: " + path);
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// 读取 token id 文件：JSON 数组（可含多行/嵌套 input_ids），或空白/逗号分隔的整数。
std::vector<int64_t> read_ids_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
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
            bool numeric = !item.empty() && item.find_first_not_of("-0123456789") == std::string::npos;
            if (numeric) out.push_back(std::stoll(item));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tokens;
    std::string tokens_file;
    std::string logits_out;
    int64_t max_new_tokens = 32;
    bool inspect = false;
    bool load = false;
    bool ignore_eos = false;
    bool serve = false;
    int serve_port = 30008;
    std::string serve_host = "0.0.0.0";
    int serve_max_batch = 0;      // <=0: 调度器默认
    int64_t serve_max_context = 0;
    int64_t serve_prefill_chunk = 0;
    qwen4::EngineOptions opts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            model_dir = need("--model");
        } else if (arg == "--inspect") {
            inspect = true;
        } else if (arg == "--serve") {
            serve = true;
        } else if (arg == "--port") {
            serve_port = std::stoi(need("--port"));
        } else if (arg == "--host") {
            serve_host = need("--host");
        } else if (arg == "--max-batch") {
            serve_max_batch = std::stoi(need("--max-batch"));
        } else if (arg == "--max-context") {
            serve_max_context = std::stoll(need("--max-context"));
        } else if (arg == "--prefill-chunk") {
            serve_prefill_chunk = std::stoll(need("--prefill-chunk"));
        } else if (arg == "--load") {
            load = true;
        } else if (arg == "--tokens") {
            tokens = need("--tokens");
        } else if (arg == "--tokens-file") {
            tokens_file = need("--tokens-file");
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = std::stoll(need("--max-new-tokens"));
        } else if (arg == "--logits-out") {
            logits_out = need("--logits-out");
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--device") {
            opts.device = need("--device");
        } else if (arg == "--tp") {
            opts.tp = std::stoi(need("--tp"));
        } else if (arg == "--devices") {
            opts.devices = parse_devices(need("--devices"));
        } else if (arg == "--no-ple") {
            opts.load_ple = false;
        } else if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            usage();
            return 2;
        }
    }

    if (model_dir.empty()) {
        usage();
        return 2;
    }
    if (!tokens_file.empty() && !tokens.empty()) {
        std::cerr << "--tokens 与 --tokens-file 只能给一个\n";
        return 2;
    }
    if (max_new_tokens < 0) {
        std::cerr << "--max-new-tokens 不能为负\n";
        return 2;
    }
    if (serve && (serve_port <= 0 || serve_port > 65535)) {
        std::cerr << "--port 必须在 1..65535 之间\n";
        return 2;
    }

    try {
        qwen4::Engine engine(model_dir, opts);
        if (serve) {
            // 常驻服务：启动时显式加载权重，让加载错误在启动阶段暴露，
            // 而不是拖到第一个请求。
            engine.load_weights();
            std::cout << engine.describe();
            qwen4::ServerOptions sopts;
            sopts.host = serve_host;
            sopts.port = serve_port;
            sopts.max_batch = serve_max_batch;
            sopts.max_context = serve_max_context;
            sopts.prefill_chunk = serve_prefill_chunk;
            return qwen4::run_server(engine, sopts);
        }
        const bool has_prompt = !tokens.empty() || !tokens_file.empty();
        if (inspect || load || !has_prompt) {
            if (load) engine.load_weights();
            std::cout << engine.describe();
            if (!has_prompt) return 0;
        }

        qwen4::Request req;
        req.prompt = tokens_file.empty() ? parse_ids(tokens) : read_ids_file(tokens_file);
        req.max_new_tokens = max_new_tokens;
        req.ignore_eos = ignore_eos;
        req.want_logits = !logits_out.empty();
        const auto results = engine.generate({req});
        for (const auto& r : results) {
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << r.tokens[i];
            }
            std::cout << "\n";
            if (!logits_out.empty()) {
                if (r.logits.empty()) {
                    std::cerr << "error: logits 为空\n";
                    return 1;
                }
                const std::vector<int64_t> shape{static_cast<int64_t>(r.logits.size())};
                if (ends_with(logits_out, ".npy")) {
                    write_npy_f32(logits_out, r.logits, shape);
                } else {
                    write_raw_f32(logits_out, r.logits);
                }
                std::cerr << "wrote logits (" << r.logits.size() << " floats) to "
                          << logits_out << "\n";
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
