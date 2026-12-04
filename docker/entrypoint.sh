#!/usr/bin/env bash
# 容器入口：默认把参数交给 qwen4 二进制；`serve` 子命令交给 python 前端。
set -euo pipefail

if [[ "${1:-}" == "serve" ]]; then
    shift
    exec python3 /opt/qwen4.c/python/serve.py "$@"
fi

exec qwen4 "$@"
