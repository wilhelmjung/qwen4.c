# qwen4.c 运行镜像（A800 / SM80）。
#
# 基础镜像用 vllm/vllm-openai:v0.32.0：torch 2.13.0+cu130、CUDA 13.0 nvcc、
# g++ 13、ninja 已就绪，实测可在 A800 上跑 CUDA。Docker Hub 的
# pytorch/pytorch:2.5.1-cuda12.4 拉取被限速卡死，故改用本地已有镜像。
#
#   docker build -f docker/Dockerfile -t qwen4c:0.1.0-owner-will .
#   docker run --rm --gpus all --ipc=host --shm-size=64g --label owner=will \
#     -v /models:/models:ro qwen4c:0.1.0-owner-will \
#     qwen4 --model /models/Qwen4-35B-A3B --inspect
FROM vllm/vllm-openai:v0.32.0

LABEL owner="will" \
      org.opencontainers.image.title="qwen4.c" \
      org.opencontainers.image.description="Qwen4-35B-A3B inference engine for NVIDIA A800 (SM80)" \
      org.opencontainers.image.source="https://github.com/wilhelmjung/qwen4.c"

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.0" \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/" \
    PIP_TRUSTED_HOST="mirrors.aliyun.com"

# cmake 走 aliyun pip（apt 自带版本过旧）；nlohmann/json 优先 apt，
# 失败则复用 torch 自带的 cudnn_frontend thirdparty 单头文件。
RUN set -eux; \
    pip install --no-cache-dir "cmake>=3.18" ninja; \
    if ! (timeout 180 apt-get update -qq && \
          timeout 300 apt-get install -y --no-install-recommends nlohmann-json3-dev); then \
        echo "apt nlohmann-json3-dev unavailable, falling back to torch-bundled header"; \
        mkdir -p /usr/local/include/nlohmann; \
        cp /usr/local/lib/python3.12/dist-packages/include/cudnn_frontend/thirdparty/nlohmann/json.hpp \
           /usr/local/include/nlohmann/json.hpp; \
    fi; \
    rm -rf /var/lib/apt/lists/*; \
    cmake --version | head -1; \
    ls -l /usr/include/nlohmann/json.hpp /usr/local/include/nlohmann/json.hpp 2>/dev/null || true

WORKDIR /opt/qwen4.c
COPY . .
RUN set -eux; \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"; \
    cmake --build build -j"$(nproc)"; \
    cp build/qwen4 /usr/local/bin/qwen4; \
    qwen4 --help | head -3

COPY docker/entrypoint.sh /usr/local/bin/qwen4-entrypoint
RUN chmod +x /usr/local/bin/qwen4-entrypoint

ENTRYPOINT ["/usr/local/bin/qwen4-entrypoint"]
CMD ["--help"]
