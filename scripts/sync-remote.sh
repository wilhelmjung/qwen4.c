#!/usr/bin/env bash
# 把本地引擎源码同步到 A800 远端构建目录（构建容器挂载点）。
# 传输走 xlease-exec（--put-file，经 MCP）；QWEN4_XLEASE=0 时回退 tar|ssh。
# 用法：scripts/sync-remote.sh [远端目录]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # RSI-A800 工作区根（engines/qwen4.c/scripts 上三级）
HOST=${QWEN4_REMOTE:-root@180.184.81.110}
NODE=${QWEN4_NODE:-a800-180-184-81-110}
DEST=${1:-${QWEN4_REMOTE_DIR:-/root/qwen4.c}}

cd "$(dirname "$0")/.."
TGZ=$(mktemp /tmp/qwen4c-src.XXXXXX.tar.gz)
trap 'rm -f "$TGZ"' EXIT
# 注意：/root 对 xlease 用户不可达，所以解包由 docker exec 在容器内完成（容器内 root）。
tar -czf "$TGZ" --exclude=.git --exclude=build --exclude=__pycache__ --exclude='*.pyc' \
    --exclude='.engine-batch' --exclude='*.log' --exclude='tests/golden*' --exclude='bench/results' . 2>/dev/null

if [[ "${QWEN4_XLEASE:-1}" != "0" && -f "$ROOT/tools/xlease.py" ]]; then
  # agent 启用了 PrivateTmp，放到 /tmp 的文件对 docker 不可见；放 /var/lib/xlease 后 docker cp 进容器。
  if timeout 600 python3 "$ROOT/tools/xlease.py" --node "$NODE" --cwd /tmp \
      --put-file "$TGZ" /var/lib/xlease/qwen4c-src.tar.gz \
     && timeout 120 python3 "$ROOT/tools/xlease.py" --node "$NODE" --cwd /tmp \
      "docker cp /var/lib/xlease/qwen4c-src.tar.gz qwen4-build:/tmp/qwen4c-src.tar.gz && docker exec qwen4-build bash -c 'tar -xzf /tmp/qwen4c-src.tar.gz -C /work && rm -f /tmp/qwen4c-src.tar.gz && echo unpacked'"; then
    echo "synced to $HOST:$DEST (xlease)"
    exit 0
  fi
  echo "[sync] xlease path failed; falling back to ssh" >&2
fi

tar -czf - --exclude=.git --exclude=build --exclude=__pycache__ --exclude='*.pyc' . \
  | ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" \
      "mkdir -p '$DEST' && tar -xzf - -C '$DEST'"
echo "synced to $HOST:$DEST (ssh)"
