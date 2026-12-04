#!/usr/bin/env bash
# 把本地引擎源码同步到 A800 远端构建目录（构建容器挂载点）。
# 用法：scripts/sync-remote.sh [远端目录]
set -euo pipefail

HOST=${QWEN4_REMOTE:-root@180.184.81.110}
DEST=${1:-${QWEN4_REMOTE_DIR:-/root/qwen4.c}}

cd "$(dirname "$0")/.."
tar -czf - --exclude=.git --exclude=build --exclude=__pycache__ --exclude='*.pyc' . \
  | ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" \
      "mkdir -p '$DEST' && tar -xzf - -C '$DEST'"
echo "synced to $HOST:$DEST"
