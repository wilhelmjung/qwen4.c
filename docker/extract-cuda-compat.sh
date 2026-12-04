#!/usr/bin/env bash
# 从 vllm/vllm-openai:v0.32.0 镜像里取出 CUDA 13.0 前向兼容库（libcuda 580.95.05）。
#
# 背景：A800 宿主驱动 550.144.03（CUDA 12.4）。qwen4 镜像的 torch 2.14.0+cu132
# 直接跑会报 "The NVIDIA driver on your system is too old (found version 12040)"。
# v0.32.0 镜像自带 /usr/local/cuda/compat（CUDA 13.0 兼容库），在 550 驱动上可用；
# 把它挂进 qwen4 容器并设 LD_LIBRARY_PATH 即可让 torch 看到 GPU。
#
# 用法：extract-cuda-compat.sh [目标目录]
set -euo pipefail

DEST=${1:-/root/cuda-compat-580}
SRC_IMAGE=${SRC_IMAGE:-vllm/vllm-openai:v0.32.0}

docker rm -f tmp-cuda-compat >/dev/null 2>&1 || true
docker create --name tmp-cuda-compat "$SRC_IMAGE" >/dev/null
rm -rf "$DEST"
mkdir -p "$DEST"
docker cp tmp-cuda-compat:/usr/local/cuda/compat/. "$DEST"/ >/dev/null
docker rm -f tmp-cuda-compat >/dev/null
ls -l "$DEST/libcuda.so.1"
echo "extracted CUDA compat libs to $DEST"
