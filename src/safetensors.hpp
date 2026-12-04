#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class DType { F32, F16, BF16, I64, I32, I16, I8, U8, BOOL, Unknown };

const char* dtype_name(DType dtype);
size_t dtype_size(DType dtype);

struct TensorInfo {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    size_t file_index = 0;  // 在 WeightIndex 中的文件序号
    size_t begin = 0;       // 相对数据段起点
    size_t end = 0;

    size_t numel() const;
    size_t nbytes() const { return end - begin; }
};

// 单个 safetensors 文件（mmap 只读）。
class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::filesystem::path& path);
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    const std::filesystem::path& path() const { return path_; }
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }
    const void* data(const TensorInfo& info) const;

private:
    std::filesystem::path path_;
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

// 多分片权重索引：读取 model.safetensors.index.json，按名字定位张量。
class WeightIndex {
public:
    explicit WeightIndex(const std::filesystem::path& model_dir);

    const TensorInfo* find(const std::string& name) const;
    const void* data(const std::string& name) const;
    const void* data(const TensorInfo& info) const;
    std::vector<std::string> names() const;
    size_t num_tensors() const { return tensors_.size(); }
    size_t num_files() const { return files_.size(); }
    size_t total_bytes() const;

private:
    std::filesystem::path model_dir_;
    std::vector<std::unique_ptr<SafetensorsFile>> files_;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

// bf16 -> float
float bf16_to_float(uint16_t v);
// 把任意 dtype 的张量转成 float 向量（用于校验与 CPU 参考路径）。
std::vector<float> to_float(const TensorInfo& info, const void* data);

}  // namespace qwen4
