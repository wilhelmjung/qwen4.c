#!/usr/bin/env bash
# 在 A800 远端的构建容器里编译引擎。远端执行走 scripts/xr.sh（xlease 优先，ssh 兜底）。
# 用法：scripts/remote-build.sh [容器名] [工作目录] [-j N]
set -euo pipefail

CONTAINER=${1:-qwen4-build}
WORKDIR=${2:-/work}
JOBS=${QWEN4_BUILD_JOBS:-8}

"$(dirname "$0")/xr.sh" "docker exec $CONTAINER bash -lc '
  set -e
  cd $WORKDIR
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQWEN4_ENABLE_CUDA_KERNELS=ON \
    -DCMAKE_PREFIX_PATH=\$(python3 -c \"import torch; print(torch.utils.cmake_prefix_path)\") >/tmp/cmake.log 2>&1 || { tail -40 /tmp/cmake.log; exit 1; }
  cmake --build build -j$JOBS 2>&1 | tail -40
'"
