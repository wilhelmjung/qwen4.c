#!/usr/bin/env bash
# 在 A800 宿主机上为候选服务登记 rsi-eval target。以 xlease 用户运行：文件写入经 rsi-eval
# 容器（/targets 卷，uid 18083），构建哈希经 qwen4-build 容器，都不需要读 /root。
# 用法：reg_target.sh <port> <instance_id> <prefix_cache true|false> <candidate_commit 40hex> <recipe string>
#   QWEN4_TARGET_CONTAINER 指定服务容器（默认 qwen4-serve；vLLM 基线用 vllm-base）。
set -euo pipefail
PORT=$1; INST=$2; PC=$3; COMMIT=$4; RECIPE=$5
CONTAINER=${QWEN4_TARGET_CONTAINER:-qwen4-serve}
PID=$(docker inspect -f '{{.State.Pid}}' "$CONTAINER")
TICKS=$(awk '{print $22}' /proc/$PID/stat)
BOOT=$(cat /proc/sys/kernel/random/boot_id)
EXP=$(( $(date +%s) + 21600 ))
BUILD=$(docker exec qwen4-build sha256sum /work/build/qwen4 | cut -d' ' -f1)
RSHA=$(printf '%s' "$RECIPE" | sha256sum | cut -d' ' -f1)
JSON=$(cat <<EOT
{"project":"qwen4-a800","instance_id":"$INST","lease_id":"manual-$INST","lease_source":"manual",
 "lease_expires_at":$EXP,"exclusive":true,"candidate_commit":"$COMMIT","engine_commit":"$COMMIT","dirty":false,
 "build_sha256":"$BUILD","model":"Qwen4-35B-A3B",
 "model_sha256":"8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
 "tokenizer_sha256":"9f0b2b930ecc535208bc6d090e628d0cfaa044c56f163c51d74ee5b375d7af16",
 "recipe_sha256":"$RSHA","environment_sha256":"58fbd1f80b0a05b51578923606a1e3422660ebeb762ea92cc8f8b4d74a8ebfce",
 "prefix_cache":$PC,"speculative":false,"log_name":"$PORT.log","pid":$PID,"process_start_ticks":$TICKS,"boot_id":"$BOOT"}
EOT
)
printf '%s' "$JSON" | docker exec -i rsi-eval sh -c "cat > /targets/$PORT.json && chmod 644 /targets/$PORT.json"
docker logs "$CONTAINER" 2>&1 | docker exec -i rsi-eval sh -c "cat > /targets/$PORT.log && chmod 644 /targets/$PORT.log" || true
echo "target port=$PORT pid=$PID ticks=$TICKS build=${BUILD:0:12}"
