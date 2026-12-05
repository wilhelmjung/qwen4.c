#!/usr/bin/env bash
# 在 A800 上通过 xlease-exec MCP 执行命令（优先），失败时回退 ssh。
# 用法：scripts/xr.sh '<remote shell command>'
#   QWEN4_XLEASE=0 强制走 ssh；QWEN4_REMOTE_DIR 指定 ssh 兜底时的 cwd。
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # RSI-A800 工作区根（engines/qwen4.c/scripts 上三级）
CMD=${1:?remote command}
HOST=${QWEN4_REMOTE:-root@180.184.81.110}
NODE=${QWEN4_NODE:-a800-180-184-81-110}

if [[ "${QWEN4_XLEASE:-1}" != "0" && -f "$ROOT/tools/xlease.py" ]]; then
  if timeout "${QWEN4_XR_TIMEOUT:-3600}" python3 "$ROOT/tools/xlease.py" --node "$NODE" --cwd /tmp "$CMD"; then
    exit 0
  fi
  echo "[xr] xlease exec failed; falling back to ssh" >&2
fi

for i in 1 2 3 4 5; do
  if timeout "${QWEN4_XR_TIMEOUT:-3600}" ssh -o BatchMode=yes -o ConnectTimeout=15 \
      -o StrictHostKeyChecking=no "$HOST" "$CMD"; then
    exit 0
  fi
  echo "[xr] ssh attempt $i failed" >&2
  sleep 8
done
exit 1
