#!/usr/bin/env bash
# 在 A800 宿主机上启动 vLLM 基线服务（共享机器：只用空闲卡）。
#
# 关键事实（2026-12 实测）：
#   * vllm/vllm-openai:v0.32.0 不认识 model_type=qwen4_moe，必须用
#     vllm/vllm-openai:qwen4（官方 recipe 指定的 day-0 镜像）。
#   * A800 是 SM80：recipe 里的 --kv-cache-dtype nvfp4 与
#     --attention-config.indexer_kv_dtype fp8 需要 SM90+，这里不传。
#   * 模型是 BF16（72.7GB GPU 权重 + 41GB host ngram 表），TP=4 时
#     每卡约 18GB 权重，80GB 卡放得下。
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

echo "== GPU state before start =="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
for g in ${GPUS//,/ }; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
  if [ "$used" -gt 1024 ]; then
    echo "ERROR: GPU $g already has ${used} MiB in use; refusing to start" >&2
    exit 3
  fi
done

docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --gpus all --ipc=host --shm-size=64g \
  --label owner=will \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -v /models:/models:ro \
  -p "${PORT}:8000" \
  "$IMAGE" \
  --model "$MODEL" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size "$TP" \
  --max-model-len 65536 \
  --disable-flashinfer-autotune \
  --language-model-only \
  --gpu-memory-utilization 0.90 \
  --served-model-name qwen4
echo "started $NAME on GPUs $GPUS tp=$TP port=$PORT image=$IMAGE"
