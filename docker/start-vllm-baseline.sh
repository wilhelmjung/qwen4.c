#!/usr/bin/env bash
# 在 A800 宿主机上启动 vLLM 基线服务（共享机器：只用空闲卡）。
#
# 2026-12-05 实测结论（A800 / SM80 / 驱动 550.144.03）：
#   * vllm/vllm-openai:v0.32.0 不认识 model_type=qwen4_moe，必须用
#     vllm/vllm-openai:qwen4（官方 recipe 指定的 day-0 镜像）。
#   * qwen4 镜像的 torch 2.14.0+cu132 要求新驱动；宿主 550 太旧。解法：
#     从 v0.32.0 镜像取出 CUDA 13.0 前向兼容库 libcuda 580.95.05，
#     挂进容器并设 LD_LIBRARY_PATH（见 extract-cuda-compat.sh）。
#   * 不加 --enforce-eager 会在 CUDA graph / VMM 分配阶段
#     `GPU driver error 2: out of memory`；加 --enforce-eager 后通过。
#   * A800 是 SM80：recipe 里的 --kv-cache-dtype nvfp4 与
#     --attention-config.indexer_kv_dtype fp8 需要 SM90+，这里不传。
#   * vLLM V1 默认 enable_prefix_caching=True，rsi-eval 契约要求
#     prefix_cache: disabled，必须显式 --no-enable-prefix-caching。
#   * --max-model-len 131072 才能容纳 65536 输入 + 512 输出。
#   * --served-model-name 必须与 rsi-eval target 的 model 字段一致。
#
# 用法：start-vllm-baseline.sh [GPU列表] [TP] [端口] [容器名]
# 例：  start-vllm-baseline.sh 1,2,3,4 4 30001
set -euo pipefail

GPUS=${1:-1,2,3,4}
TP=${2:-4}
PORT=${3:-30001}
NAME=${4:-vllm-base}
MODEL=${MODEL:-/models/Qwen4-35B-A3B}
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}
COMPAT=${COMPAT:-/root/cuda-compat-580}
SERVED_NAME=${SERVED_NAME:-Qwen4-35B-A3B}

echo "== GPU state before start =="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
  if [ "$used" -gt 1024 ]; then
    echo "ERROR: GPU $g already has ${used} MiB in use; refusing to start" >&2
    exit 3
  fi
done
[ -f "$COMPAT/libcuda.so.1" ] || { echo "ERROR: missing $COMPAT; run extract-cuda-compat.sh" >&2; exit 4; }

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --shm-size=64g \
  --label owner=will \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e LD_LIBRARY_PATH=/compat580:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib \
  -v "$COMPAT":/compat580:ro \
  -v /models:/models:ro \
  -p "${PORT}:8000" \
  "$IMAGE" \
  --model "$MODEL" \
  --trust-remote-code \
  --no-enable-prefix-caching \
  --tensor-parallel-size "$TP" \
  --max-model-len 131072 \
  --disable-flashinfer-autotune \
  --language-model-only \
  --enforce-eager \
  --gpu-memory-utilization 0.85 \
  --served-model-name "$SERVED_NAME"
echo "started $NAME on GPUs $GPUS tp=$TP port=$PORT image=$IMAGE"
echo "wait for /health 200 (~3 min): curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:${PORT}/health"
