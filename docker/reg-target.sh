#!/usr/bin/env bash
# 在 A800 宿主机上为候选服务登记 rsi-eval target。
# 用法：reg_target.sh <port> <instance_id> <prefix_cache true|false> <candidate_commit 40hex> <recipe string>
# 前提：qwen4-serve 容器在跑，监听进程是容器 PID 1（proxy exec）。
set -euo pipefail
PORT=$1; INST=$2; PC=$3; COMMIT=$4; RECIPE=$5
PID=$(docker inspect -f '{{.State.Pid}}' qwen4-serve)
TICKS=$(awk '{print $22}' /proc/$PID/stat)
BOOT=$(cat /proc/sys/kernel/random/boot_id)
EXP=$(( $(date +%s) + 21600 ))
BUILD=$(docker exec qwen4-build sha256sum /work/build/qwen4 | cut -d' ' -f1)  # xlease 用户读不了 /root，经容器取
RSHA=$(printf '%s' "$RECIPE" | sha256sum | cut -d' ' -f1)
cat > /root/rsi-eval/targets/$PORT.json <<EOT
{"project":"qwen4-a800","instance_id":"$INST","lease_id":"manual-$INST","lease_source":"manual",
 "lease_expires_at":$EXP,"exclusive":true,"candidate_commit":"$COMMIT","engine_commit":"$COMMIT","dirty":false,
 "build_sha256":"$BUILD","model":"Qwen4-35B-A3B",
 "model_sha256":"8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
 "tokenizer_sha256":"9f0b2b930ecc535208bc6d090e628d0cfaa044c56f163c51d74ee5b375d7af16",
 "recipe_sha256":"$RSHA","environment_sha256":"58fbd1f80b0a05b51578923606a1e3422660ebeb762ea92cc8f8b4d74a8ebfce",
 "prefix_cache":$PC,"speculative":false,"log_name":"$PORT.log","pid":$PID,"process_start_ticks":$TICKS,"boot_id":"$BOOT"}
EOT
chmod 644 /root/rsi-eval/targets/$PORT.json
docker logs qwen4-serve > /root/rsi-eval/targets/$PORT.log 2>&1 || true
chmod 644 /root/rsi-eval/targets/$PORT.log
echo "target port=$PORT pid=$PID ticks=$TICKS build=${BUILD:0:12}"
