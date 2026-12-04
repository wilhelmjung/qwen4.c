#!/usr/bin/env bash
# 校验 Qwen4-35B-A3B 权重下载完整性（在 A800 宿主机上运行）。
# 用法：verify-model.sh [模型目录]
set -uo pipefail

DIR=${1:-/models/Qwen4-35B-A3B}
EXPECTED_SHARDS=33
fail=0

echo "== model dir: $DIR =="
[ -d "$DIR" ] || { echo "FAIL: dir missing"; exit 1; }

echo "== download log marker =="
if grep -q DOWNLOAD_DONE /root/setup-qwen4.log 2>/dev/null; then
  echo "OK: DOWNLOAD_DONE present"
else
  echo "WARN: DOWNLOAD_DONE not found in /root/setup-qwen4.log"
  fail=1
fi

echo "== shard count =="
n=$(ls "$DIR"/model-*-of-00033.safetensors 2>/dev/null | wc -l)
echo "found $n / $EXPECTED_SHARDS shards"
[ "$n" -eq "$EXPECTED_SHARDS" ] || { echo "FAIL: shard count mismatch"; fail=1; }

echo "== required files =="
for f in model.safetensors.index.json config.json; do
  if [ -f "$DIR/$f" ]; then echo "OK: $f"; else echo "FAIL: missing $f"; fail=1; fi
done

echo "== leftover .incomplete files =="
inc=$(ls "$DIR"/*.incomplete 2>/dev/null | wc -l)
echo "incomplete=$inc"
[ "$inc" -eq 0 ] || { echo "FAIL: incomplete files remain"; fail=1; }

echo "== size =="
du -sh "$DIR"
total_bytes=$(du -sb "$DIR" | awk '{print $1}')
echo "total_bytes=$total_bytes"

echo "== index.json total_size =="
if [ -f "$DIR/model.safetensors.index.json" ]; then
  python3 - "$DIR/model.safetensors.index.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ts = d.get("metadata", {}).get("total_size")
wm = d.get("weight_map", {})
print("index total_size =", ts)
print("index tensors =", len(wm))
PY
fi

echo "== per-shard sizes =="
ls -l "$DIR"/model-*-of-00033.safetensors 2>/dev/null | awk '{s+=$5; print $5, $9} END {printf "sum_shards=%d (%.2f GiB)\n", s, s/1073741824}'

if [ "$fail" -eq 0 ]; then echo "RESULT: OK"; else echo "RESULT: FAIL"; fi
exit "$fail"
