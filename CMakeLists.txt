cmake_minimum_required(VERSION 3.18)
project(qwen4_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
    HINTS "${TORCH_INSTALL_PREFIX}/../include/cudnn_frontend/thirdparty"
    REQUIRED)

add_executable(qwen4
    src/main.cpp
    src/config.cpp
    src/safetensors.cpp
    src/model.cpp
    src/ops.cpp
    src/server.cpp
)
target_compile_features(qwen4 PRIVATE cxx_std_20)
target_include_directories(qwen4 PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
target_link_libraries(qwen4 PRIVATE ${TORCH_LIBRARIES})
target_compile_options(qwen4 PRIVATE -Wall -Wextra)

option(QWEN4_ENABLE_CUDA_KERNELS "Build custom SM80 CUDA kernels (needs nvcc)" OFF)
if(QWEN4_ENABLE_CUDA_KERNELS)
    # find_package(Torch) 会把 CMAKE_CUDA_ARCHITECTURES 缓存成 75；A800 是 sm80，强制覆盖。
    set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "" FORCE)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    target_sources(qwen4 PRIVATE src/kernels/moe_decode.cu)
    target_compile_definitions(qwen4 PRIVATE QWEN4_ENABLE_CUDA_KERNELS)
endif()
# MoE 分组 prefill（padded batched bf16 GEMM），纯 LibTorch。
target_sources(qwen4 PRIVATE src/moe_grouped.cpp)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_safetensors tests/test_safetensors.cpp src/safetensors.cpp)
    target_compile_features(test_safetensors PRIVATE cxx_std_20)
    target_include_directories(test_safetensors PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
    target_link_libraries(test_safetensors PRIVATE ${TORCH_LIBRARIES})
    add_test(NAME safetensors COMMAND test_safetensors)

    # 前向算子数值 sanity check（朴素参考实现对比）
    add_executable(ops_smoke src/ops_smoke.cpp src/ops.cpp)
    target_compile_features(ops_smoke PRIVATE cxx_std_20)
    target_include_directories(ops_smoke PRIVATE src)
    target_link_libraries(ops_smoke PRIVATE ${TORCH_LIBRARIES})
    target_compile_options(ops_smoke PRIVATE -Wall -Wextra)
    add_test(NAME ops_smoke COMMAND ops_smoke)
endif()
