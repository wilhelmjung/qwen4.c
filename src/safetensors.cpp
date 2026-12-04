#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace qwen4 {
namespace {

using json = nlohmann::json;

DType parse_dtype(const std::string& s) {
    if (s == "F32") return DType::F32;
    if (s == "F16") return DType::F16;
    if (s == "BF16") return DType::BF16;
    if (s == "I64") return DType::I64;
    if (s == "I32") return DType::I32;
    if (s == "I16") return DType::I16;
    if (s == "I8") return DType::I8;
    if (s == "U8") return DType::U8;
    if (s == "BOOL") return DType::BOOL;
    return DType::Unknown;
}

}  // namespace

const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::I64: return "I64";
        case DType::I32: return "I32";
        case DType::I16: return "I16";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
        case DType::BOOL: return "BOOL";
        default: return "UNKNOWN";
    }
}

size_t dtype_size(DType dtype) {
    switch (dtype) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::I64: return 8;
        case DType::I32: return 4;
        case DType::I16: return 2;
        case DType::I8: return 1;
        case DType::U8: return 1;
        case DType::BOOL: return 1;
        default: return 0;
    }
}

size_t TensorInfo::numel() const {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    return n;
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path.string());

    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat failed: " + path.string());
    size_ = static_cast<size_t>(st.st_size);
    if (size_ < 8) throw std::runtime_error("file too small: " + path.string());

    base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
    if (base_ == MAP_FAILED) throw std::runtime_error("mmap failed: " + path.string());

    uint64_t header_len = 0;
    std::memcpy(&header_len, base_, 8);
    if (header_len > size_ - 8) throw std::runtime_error("bad header length: " + path.string());
    data_offset_ = 8 + static_cast<size_t>(header_len);

    const std::string header(reinterpret_cast<const char*>(base_ + 8), static_cast<size_t>(header_len));
    json j = json::parse(header);
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& v = it.value();
        TensorInfo info;
        info.name = it.key();
        info.dtype = parse_dtype(v.at("dtype").get<std::string>());
        for (const auto& d : v.at("shape")) info.shape.push_back(d.get<int64_t>());
        const auto& offs = v.at("data_offsets");
        info.begin = offs.at(0).get<size_t>();
        info.end = offs.at(1).get<size_t>();
        if (data_offset_ + info.end > size_) {
            throw std::runtime_error("tensor out of bounds: " + info.name);
        }
        tensors_.emplace(info.name, std::move(info));
    }
}

SafetensorsFile::~SafetensorsFile() {
    if (base_ != nullptr && base_ != MAP_FAILED) ::munmap(const_cast<uint8_t*>(base_), size_);
    if (fd_ >= 0) ::close(fd_);
}

const void* SafetensorsFile::data(const TensorInfo& info) const {
    return base_ + data_offset_ + info.begin;
}

WeightIndex::WeightIndex(const std::filesystem::path& model_dir) : model_dir_(model_dir) {
    const auto index_path = model_dir / "model.safetensors.index.json";
    std::ifstream in(index_path);
    if (!in) throw std::runtime_error("cannot open " + index_path.string());
    json j;
    in >> j;

    std::unordered_map<std::string, size_t> file_ids;
    for (const auto& [name, file] : j.at("weight_map").items()) {
        const std::string fname = file.get<std::string>();
        auto [it, inserted] = file_ids.emplace(fname, files_.size());
        if (inserted) files_.push_back(std::make_unique<SafetensorsFile>(model_dir / fname));
        const size_t fid = it->second;
        const auto& tensors = files_[fid]->tensors();
        auto tit = tensors.find(name);
        if (tit == tensors.end()) {
            throw std::runtime_error("tensor " + name + " missing in " + fname);
        }
        TensorInfo info = tit->second;
        info.file_index = fid;
        tensors_.emplace(name, std::move(info));
    }
}

const TensorInfo* WeightIndex::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const void* WeightIndex::data(const std::string& name) const {
    const TensorInfo* info = find(name);
    if (info == nullptr) throw std::runtime_error("tensor not found: " + name);
    return data(*info);
}

const void* WeightIndex::data(const TensorInfo& info) const {
    return files_.at(info.file_index)->data(info);
}

std::vector<std::string> WeightIndex::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) out.push_back(k);
    return out;
}

size_t WeightIndex::total_bytes() const {
    size_t total = 0;
    for (const auto& [_, info] : tensors_) total += info.nbytes();
    return total;
}

float bf16_to_float(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

std::vector<float> to_float(const TensorInfo& info, const void* data) {
    const size_t n = info.numel();
    std::vector<float> out(n);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    switch (info.dtype) {
        case DType::F32:
            std::memcpy(out.data(), p, n * sizeof(float));
            break;
        case DType::F16: {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; ++i) {
                uint32_t sign = (h[i] & 0x8000u) << 16;
                uint32_t exp = (h[i] & 0x7C00u) >> 10;
                uint32_t mant = h[i] & 0x03FFu;
                uint32_t bits;
                if (exp == 0) {
                    bits = sign;
                } else if (exp == 0x1F) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112) << 23) | (mant << 13);
                }
                std::memcpy(&out[i], &bits, sizeof(float));
            }
            break;
        }
        case DType::BF16: {
            const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_float(h[i]);
            break;
        }
        case DType::I64: {
            const int64_t* q = reinterpret_cast<const int64_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(q[i]);
            break;
        }
        case DType::I32: {
            const int32_t* q = reinterpret_cast<const int32_t*>(p);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(q[i]);
            break;
        }
        default:
            throw std::runtime_error(std::string("unsupported dtype: ") + dtype_name(info.dtype));
    }
    return out;
}

}  // namespace qwen4
