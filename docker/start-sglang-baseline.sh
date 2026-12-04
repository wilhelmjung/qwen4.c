#!/usr/bin/env bash
# 在 A800 宿主机上启动 SGLang 基线服务（共享机器：只用空闲卡）。
#
# 关键事实（2026-12 实测）：
#   * 官方 cookbook 指定镜像 lmsysorg/sglang:qwen4（不是 :latest）。
#   * --qsa-indexer-dtype fp8_e4m3 需要 SM90/SM100/SM12x，A800(SM80) 不传。
#   * BF16 checkpoint 约 106GiB（含 PLE 表），TP=4 时每卡约 26GiB。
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
