#!/usr/bin/env bash
# 在 A800 宿主机上对一个已启动的 OpenAI 兼容服务跑 C1-8K / C8-8K 基准。
# 用法：remote-bench.sh <engine> <port> <gpus> <tp> [engine-version]
# 例：  remote-bench.sh vllm 30001 1,2,3,4 4 v0.32.0
set -euo pipefail

ENGINE=${1:?engine}
PORT=${2:?port}
GPUS=${3:-1,2,3,4}
TP=${4:-4}
VER=${5:-}
BASE="http://127.0.0.1:${PORT}/v1"
OUT=${OUT:-/root/bench/results}
BENCH=${BENCH:-/root/bench/bench.py}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-1800}

mkdir -p "$OUT"

echo "== waiting for ${BASE%/v1}/health (timeout ${HEALTH_TIMEOUT}s) =="
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
until curl -sf -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "ERROR: health check timed out" >&2
    exit 4
  fi
  sleep 5
done
echo "== health OK =="

for wl in c1-8k c8-8k; do
  python3 "$BENCH" \
    --base-url "$BASE" \
    --engine "$ENGINE" \
    --engine-version "$VER" \
    --workload "$wl" \
    --repeats 3 \
    --out-dir "$OUT" \
    --gpus "$GPUS" \
    --tp "$TP" \
    --extra "A800-SXM4-80GB shared host; GPUs ${GPUS}; tp=${TP}"
done

echo "== results =="
ls -l "$OUT"
