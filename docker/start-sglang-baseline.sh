#!/usr/bin/env bash
# 在 A800 宿主机上启动 SGLang 基线服务（共享机器：只用空闲卡）。
#
# 2026-12-05 实测结论（A800 / SM80 / 驱动 550.144.03）：
#   * 官方 cookbook 指定镜像 lmsysorg/sglang:qwen4（不是 :latest）。
#     镜像内 sglang 0.5.24.dev1+gcd1dc28，torch 2.14.1+cu130。
#   * torch cu130 在 550 驱动上同样需要 CUDA 13.0 前向兼容库，
#     挂 /root/cuda-compat-580 并设 LD_LIBRARY_PATH（见 extract-cuda-compat.sh）。
#   * --qsa-indexer-dtype fp8_e4m3 需要 SM90/SM100/SM12x，A800(SM80) 不传。
#   * FlashInfer GDN 后端在 SM80 上未必可用，默认让 SGLang 自选；
#     若失败可加 --linear-attn-prefill-backend triton --linear-attn-decode-backend triton。
#
# 用法：start-sglang-baseline.sh [GPU列表] [TP] [端口] [容器名]
# 例：  start-sglang-baseline.sh 1,2,3,4 4 30002
set -euo pipefail

GPUS=${1:-1,2,3,4}
TP=${2:-4}
PORT=${3:-30002}
NAME=${4:-sglang-base}
MODEL=${MODEL:-/models/Qwen4-35B-A3B}
IMAGE=${IMAGE:-lmsysorg/sglang:qwen4}
COMPAT=${COMPAT:-/root/cuda-compat-580}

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
  -e LD_LIBRARY_PATH=/compat580:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib \
  -v "$COMPAT":/compat580:ro \
  -v /models:/models:ro \
  -p "${PORT}:30000" \
  "$IMAGE" \
  python3 -m sglang.launch_server \
  --model-path "$MODEL" \
  --tp "$TP" \
  --context-length 65536 \
  --trust-remote-code \
  --mamba-ssm-dtype bfloat16 \
  --host 0.0.0.0 --port 30000 \
  --served-model-name qwen4
echo "started $NAME on GPUs $GPUS tp=$TP port=$PORT image=$IMAGE"
