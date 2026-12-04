#!/usr/bin/env bash
# 在 A800 远端的构建容器里编译引擎。
# 用法：scripts/remote-build.sh [容器名] [远端目录]
set -euo pipefail

HOST=${QWEN4_REMOTE:-root@180.184.81.110}
CONTAINER=${1:-qwen4-build}
WORKDIR=${2:-/work}

ssh -o BatchMode=yes -o ConnectTimeout=10 "$HOST" bash -s -- "$CONTAINER" "$WORKDIR" <<'REMOTE'
set -euo pipefail
CONTAINER="$1"
WORKDIR="$2"
docker exec "$CONTAINER" bash -lc "
  set -e
  cd $WORKDIR
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH=\$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)') >/tmp/cmake.log 2>&1 || { tail -40 /tmp/cmake.log; exit 1; }
  cmake --build build -j8 2>&1 | tail -40
"
REMOTE
