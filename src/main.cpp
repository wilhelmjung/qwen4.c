#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "model.hpp"

namespace {

void usage() {
    std::cout <<
        "qwen4 - Qwen4-35B-A3B inference engine (A800 / SM80)\n"
        "\n"
        "Usage:\n"
        "  qwen4 --model DIR --inspect\n"
        "  qwen4 --model DIR --tokens 1,2,3 --max-new-tokens 32\n"
        "\n"
        "Options:\n"
        "  --model DIR            model directory (config.json + safetensors)\n"
        "  --inspect              load and validate weights, print summary\n"
        "  --tokens IDS           comma-separated prompt token ids\n"
        "  --max-new-tokens N     generation length (default 32)\n"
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

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tokens;
    int64_t max_new_tokens = 32;
    bool inspect = false;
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
        } else if (arg == "--tokens") {
            tokens = need("--tokens");
        } else if (arg == "--max-new-tokens") {
            max_new_tokens = std::stoll(need("--max-new-tokens"));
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

    try {
        qwen4::Engine engine(model_dir, opts);
        if (inspect || tokens.empty()) {
            std::cout << engine.describe();
            if (tokens.empty()) return 0;
        }

        qwen4::Request req;
        req.prompt = parse_ids(tokens);
        req.max_new_tokens = max_new_tokens;
        const auto results = engine.generate({req});
        for (const auto& r : results) {
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << r.tokens[i];
            }
            std::cout << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
