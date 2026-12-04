# qwen4.c 运行镜像。引擎必须以容器方式拉起，镜像带 owner=will 标签。
#
#   docker build -f docker/Dockerfile -t qwen4c:0.1.0-owner-will .
#   docker run --rm --gpus all --ipc=host --shm-size=64g --label owner=will \
#     -v /models:/models:ro qwen4c:0.1.0-owner-will \
#     qwen4 --model /models/Qwen4-35B-A3B --prompt '你好' --max-new-tokens 32
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

LABEL owner="will" \
      org.opencontainers.image.title="qwen4.c" \
      org.opencontainers.image.description="Qwen4-35B-A3B inference engine for NVIDIA A800 (SM80)" \
      org.opencontainers.image.source="https://github.com/wilhelmjung/qwen4.c"

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.0" \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git curl ca-certificates \
        nlohmann-json3-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/qwen4.c
COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
    && cmake --build build -j"$(nproc)" \
    && cp build/qwen4 /usr/local/bin/qwen4

COPY docker/entrypoint.sh /usr/local/bin/qwen4-entrypoint
RUN chmod +x /usr/local/bin/qwen4-entrypoint

ENTRYPOINT ["/usr/local/bin/qwen4-entrypoint"]
CMD ["--help"]
