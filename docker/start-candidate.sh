#!/usr/bin/env bash
# 启动候选服务容器（host 网络，label owner=will）。
# 用法：start-candidate.sh <gpus> <tp> <max_batch> [engine_port] [proxy_port] [extra_env...]
# 例：  start-candidate.sh 1,2 2 12 30018 30008 QWEN4_CUDA_GRAPH=0
set -euo pipefail
GPUS=${1:?gpus}; TP=${2:?tp}; MAXB=${3:?max_batch}
EPORT=${4:-30018}; PPORT=${5:-30008}; shift 5 2>/dev/null || shift $#
ENVARGS=()
for kv in "$@"; do ENVARGS+=(-e "$kv"); done

docker rm -f qwen4-serve >/dev/null 2>&1 || true
docker run -d --name qwen4-serve --network host --gpus all --ipc=host --shm-size=64g --label owner=will \
  -e CUDA_VISIBLE_DEVICES="$GPUS" -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${ENVARGS[@]}" \
  -v /root/qwen4.c:/work -v /models:/models:ro \
  --entrypoint bash vllm/vllm-openai:v0.32.0 -c "
    cd /work
    for r in \$(seq 0 $((TP - 1))); do
      RANK=\$r WORLD_SIZE=$TP LOCAL_RANK=\$r MASTER_ADDR=127.0.0.1 MASTER_PORT=29550 \
        build/qwen4 --model /models/Qwen4-35B-A3B --tp $TP --device cuda --serve --host 127.0.0.1 --port $EPORT --max-batch $MAXB --max-context 131072 --prefill-chunk ${QWEN4_PREFILL_CHUNK:-2048} > /tmp/engine_\$r.log 2>&1 &
    done
    for i in \$(seq 1 150); do curl -sf -m 2 http://127.0.0.1:$EPORT/health >/dev/null 2>&1 && break; sleep 2; done
    exec python3 python/serve_proxy.py --model /models/Qwen4-35B-A3B --engine http://127.0.0.1:$EPORT --port $PPORT
  " >/dev/null
sleep 2
docker ps --filter name=qwen4-serve --format "{{.Names}} {{.Status}}"
