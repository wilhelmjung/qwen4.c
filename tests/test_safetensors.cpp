#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "safetensors.hpp"

namespace {

void write_file(const std::string& path, const std::string& header, const std::vector<uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    const uint64_t n = header.size();
    out.write(reinterpret_cast<const char*>(&n), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

}  // namespace

int main() {
    // bf16 转换
    assert(qwen4::bf16_to_float(0x3F80) == 1.0f);
    assert(qwen4::bf16_to_float(0x0000) == 0.0f);
    assert(qwen4::bf16_to_float(0xC000) == -2.0f);

    // 构造一个最小 safetensors 文件：一个 BF16 张量 [2,2]
    const std::string header =
        R"({"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}})";
    std::vector<uint8_t> data(8);
    const uint16_t vals[4] = {0x3F80, 0x4000, 0x4040, 0x4080};  // 1,2,3,4
    std::memcpy(data.data(), vals, sizeof(vals));

    const std::string path = "/tmp/qwen4_test.safetensors";
    write_file(path, header, data);

    qwen4::SafetensorsFile f(path);
    const auto& tensors = f.tensors();
    assert(tensors.size() == 1);
    const auto& info = tensors.at("w");
    assert(info.dtype == qwen4::DType::BF16);
    assert(info.shape.size() == 2 && info.shape[0] == 2 && info.shape[1] == 2);
    const auto floats = qwen4::to_float(info, f.data(info));
    assert(floats.size() == 4);
    assert(floats[0] == 1.0f && floats[1] == 2.0f && floats[2] == 3.0f && floats[3] == 4.0f);

    std::remove(path.c_str());
    std::printf("safetensors test OK\n");
    return 0;
}
