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

option(QWEN4_ENABLE_CUDA_KERNELS "Build custom SM80 CUDA kernels" OFF)
if(QWEN4_ENABLE_CUDA_KERNELS)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_ARCHITECTURES 80)
    target_sources(qwen4 PRIVATE
        src/kernels/gated_deltanet.cu
        src/kernels/qsa.cu
        src/kernels/moe.cu
        src/kernels/ple.cu
    )
    target_compile_definitions(qwen4 PRIVATE QWEN4_ENABLE_CUDA_KERNELS)
endif()

# 批处理 decode 的基准/一致性工具（不进 ctest：需要完整权重和 GPU）。
add_executable(batch_decode_test tests/batch_decode_test.cpp src/config.cpp src/safetensors.cpp src/ops.cpp src/model.cpp)
target_compile_features(batch_decode_test PRIVATE cxx_std_20)
target_include_directories(batch_decode_test PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
target_link_libraries(batch_decode_test PRIVATE ${TORCH_LIBRARIES})

# 分块 prefill（forward_prefill_chunk）的一致性 / 显存测试（不进 ctest：需要完整权重和 GPU）。
add_executable(prefill_chunk_test tests/prefill_chunk_test.cpp src/config.cpp src/safetensors.cpp src/ops.cpp src/model.cpp)
target_compile_features(prefill_chunk_test PRIVATE cxx_std_20)
target_include_directories(prefill_chunk_test PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
target_link_libraries(prefill_chunk_test PRIVATE ${TORCH_LIBRARIES})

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
