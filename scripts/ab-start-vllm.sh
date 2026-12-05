#!/usr/bin/env bash
# 同会话 A/B 用：启动已保留的 vLLM 基线容器并等待 /health 200，
# 打印 rsi-eval target 登记需要的容器 PID / start_ticks。
#
# 前置：容器 vllm-base 已存在（docker create 或 docker stop 后的状态）。
# 用法：ab-start-vllm.sh [端口] [超时秒数]
set -uo pipefail

PORT=${1:-30001}
TIMEOUT=${2:-600}
NAME=${NAME:-vllm-base}

echo "== GPU state before start =="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

if ! docker inspect "$NAME" >/dev/null 2>&1; then
  echo "ERROR: container $NAME not found; recreate it with docker/start-vllm-baseline.sh" >&2
  exit 3
fi

state=$(docker inspect -f '{{.State.Status}}' "$NAME")
if [ "$state" != "running" ]; then
  echo "== starting $NAME (was $state) =="
  docker start "$NAME" >/dev/null
fi

echo "== waiting for http://127.0.0.1:${PORT}/health (timeout ${TIMEOUT}s) =="
deadline=$(( $(date +%s) + TIMEOUT ))
until curl -sf -m 5 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "ERROR: health check timed out; last log lines:" >&2
    docker logs --tail 20 "$NAME" >&2
    exit 4
  fi
  sleep 5
done

PID=$(docker inspect -f '{{.State.Pid}}' "$NAME")
START_TICKS=$(awk '{print $22}' "/proc/$PID/stat" 2>/dev/null)
echo "== READY =="
echo "container=$NAME"
echo "container_pid=$PID"
echo "start_ticks=$START_TICKS"
echo "base_url=http://127.0.0.1:${PORT}/v1"
echo "model=$(curl -s -m 5 http://127.0.0.1:${PORT}/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)"
echo "prefix_cache=disabled (--no-enable-prefix-caching)"
