cmake_minimum_required(VERSION 3.18)
project(qwen4_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# TorchConfig.cmake 会按 torch 构建时的 TORCH_CUDA_ARCH_LIST（7.5;8.0;…;12.0）往 CMAKE_CUDA_FLAGS
# 塞 7 个 -gencode；自定义 kernel 用的 bf16 mma 需要 sm_80，只编 A800 的架构（也省 6 倍 nvcc 时间）。
set(TORCH_CUDA_ARCH_LIST "8.0")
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
    src/qsa_indexer.cpp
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
    target_sources(qwen4 PRIVATE src/kernels/moe_decode.cu src/kernels/gdn_chunk.cu src/kernels/causal_conv.cu)
    # GDN 跨 chunk 递推 kernel（src/kernels/gdn_chunk.cu）：ops.cpp 在 QWEN4_ENABLE_GDN_CHUNK_KERNEL 下启用钩子。
    target_sources(qwen4 PRIVATE src/kernels/gdn_chunk.cu)
    # QSA 块稀疏 prefill 注意力 kernel（src/kernels/qsa_sparse.cu）：qsa_indexer.cpp 在
    # QWEN4_ENABLE_CUDA_KERNELS 下优先走它，不支持时回退 cuDNN gather 路径。
    target_sources(qwen4 PRIVATE src/kernels/qsa_sparse.cu)
    # GDN 分块 prefill 前置段 kernel（src/kernels/gdn_preloop.cu）：QWEN4_ENABLE_GDN_PRELOOP_KERNEL 下启用。
    target_sources(qwen4 PRIVATE src/kernels/gdn_preloop.cu)
    target_compile_definitions(qwen4 PRIVATE QWEN4_ENABLE_CUDA_KERNELS QWEN4_ENABLE_MOE_DECODE_KERNEL
        QWEN4_ENABLE_GDN_CHUNK_KERNEL QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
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
    add_executable(ops_smoke src/ops_smoke.cpp src/ops.cpp src/moe_grouped.cpp)
    target_compile_features(ops_smoke PRIVATE cxx_std_20)
    target_include_directories(ops_smoke PRIVATE src)
    target_link_libraries(ops_smoke PRIVATE ${TORCH_LIBRARIES})
    target_compile_options(ops_smoke PRIVATE -Wall -Wextra)
    add_test(NAME ops_smoke COMMAND ops_smoke)

    # GDN 分块算子：新实现 vs 原 fp32 实现的数值对比 + 64K 单函数性能（tests/gdn_perf_test.cpp）。
    # ops.cpp 链接 kernels/ 下的 .cu，所以只在 CUDA kernel 目标开启时构建。
    if(QWEN4_ENABLE_CUDA_KERNELS)
        add_executable(gdn_perf_test tests/gdn_perf_test.cpp src/ops.cpp src/moe_grouped.cpp src/config.cpp
            src/safetensors.cpp src/kernels/gdn_chunk.cu src/kernels/gdn_preloop.cu)
        target_compile_features(gdn_perf_test PRIVATE cxx_std_20)
        target_include_directories(gdn_perf_test PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
        target_link_libraries(gdn_perf_test PRIVATE ${TORCH_LIBRARIES})
        target_compile_definitions(gdn_perf_test PRIVATE QWEN4_ENABLE_CUDA_KERNELS
            QWEN4_ENABLE_GDN_CHUNK_KERNEL QWEN4_ENABLE_GDN_PRELOOP_KERNEL)
        add_test(NAME gdn_perf COMMAND gdn_perf_test correct quick)
    endif()

    # MoE 分组 prefill：grouped_prefill vs 原 prefill 逐专家循环的数值对比 + 64K 单函数性能
    # （tests/moe_perf_test.cpp）。纯 LibTorch；需要 GPU，不进 ctest。
    add_executable(moe_perf_test tests/moe_perf_test.cpp src/moe_grouped.cpp src/ops.cpp)
    target_compile_features(moe_perf_test PRIVATE cxx_std_20)
    target_include_directories(moe_perf_test PRIVATE src)
    target_link_libraries(moe_perf_test PRIVATE ${TORCH_LIBRARIES})
    target_compile_options(moe_perf_test PRIVATE -Wall -Wextra)
endif()

# decode MoE kernel 的单测，以及把 batch_decode_test 纳入 CMake（原先手工 g++，无法链接 .cu）。
# 放在文件末尾：模型源文件从 qwen4 target 派生（去掉 main/server），自动跟随其他 target_sources。
# 这两个 target 编译 ops.cpp，须定义 QWEN4_ENABLE_MOE_DECODE_KERNEL 以启用 decode 钩子。
if(QWEN4_ENABLE_CUDA_KERNELS)
    find_package(CUDAToolkit REQUIRED)  # g++ 编译的 .cpp 需要 cuda_runtime.h / libcudart
    get_target_property(QWEN4_MODEL_SRCS qwen4 SOURCES)
    list(REMOVE_ITEM QWEN4_MODEL_SRCS src/main.cpp src/server.cpp)
    foreach(QWEN4_TEST_IN moe_decode_kernel_test batch_decode_test)
        add_executable(${QWEN4_TEST_IN} tests/${QWEN4_TEST_IN}.cpp ${QWEN4_MODEL_SRCS})
        target_compile_features(${QWEN4_TEST_IN} PRIVATE cxx_std_20)
        target_include_directories(${QWEN4_TEST_IN} PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
        target_link_libraries(${QWEN4_TEST_IN} PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
        target_compile_definitions(${QWEN4_TEST_IN} PRIVATE QWEN4_ENABLE_CUDA_KERNELS QWEN4_ENABLE_MOE_DECODE_KERNEL)
    endforeach()

    # QSA 块稀疏 prefill kernel：与「gather 后 SDPA」参考的数值对比 + 单函数性能（tests/qsa_sparse_test.cpp）。
    # 需要 GPU，不进 ctest。qsa_indexer.cpp 也链进来，覆盖 sparse_attention_prefill → kernel 的集成路径。
    if(BUILD_TESTING)
        add_executable(qsa_sparse_test tests/qsa_sparse_test.cpp src/kernels/qsa_sparse.cu
            src/qsa_indexer.cpp src/ops.cpp src/moe_grouped.cpp)
        target_compile_features(qsa_sparse_test PRIVATE cxx_std_20)
        target_include_directories(qsa_sparse_test PRIVATE "${NLOHMANN_JSON_INCLUDE_DIR}" src)
        target_link_libraries(qsa_sparse_test PRIVATE ${TORCH_LIBRARIES} CUDA::cudart)
        target_compile_definitions(qsa_sparse_test PRIVATE QWEN4_ENABLE_CUDA_KERNELS)
        target_compile_options(qsa_sparse_test PRIVATE -Wall -Wextra)
    endif()
endif()
