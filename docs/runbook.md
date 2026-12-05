# qwen4.c on A800：运维手册

所有远端操作走 **xlease**（执行 `tools/xlease.py --node a800-180-184-81-110 --cwd /tmp '<cmd>'`，文件 `--put-file`），ssh 仅兜底。引擎必须以容器拉起，容器带 `--label owner=will`。

## 主机

| 项 | 值 |
|---|---|
| 主机 | `180.184.81.110`（8×A800-SXM4-80GB，NVLink，2 TB 内存） |
| xlease node | `a800-180-184-81-110`（agent 9001，TLS pinned，systemd `xlease-agent`） |
| 看板 | `http://127.0.0.1:18081`（本机 xlease-web，同时显示 H20 与 A800） |
| 模型 | `/models/Qwen4-35B-A3B`（33 分片，113.6 GB，ModelScope） |
| 共享 GPU | GPU 0 / 5 被他人占用，**不要动**；我们用 1,2,3,4,6,7 |

## 容器

| 容器 | 用途 | 启动 |
|---|---|---|
| `qwen4-build` | 构建与单测（vllm/vllm-openai:v0.32.0，torch 2.13+cu130，cmake 4.5.1） | 常驻，挂 `/root/qwen4.c:/work`、`/models` |
| `qwen4-serve` | 候选服务（`--network host`，label owner=will） | 见下 |
| `rsi-eval` | 评测 MCP 18083 | `sh /root/rsi-eval/start-serve.sh` |
| `qwen4-ref` | transformers 5.26 参考 | golden 已产出 |

## 构建

```bash
cd engines/qwen4.c
bash scripts/sync-remote.sh        # xlease 传输 + 容器内解包到 /work
bash scripts/remote-build.sh       # 容器内 cmake --build
bash scripts/xr.sh 'docker exec -e CUDA_VISIBLE_DEVICES=2 qwen4-build bash -c "cd /work && ./build/ops_smoke | tail -2"'
```

## 候选服务（TP=1 单卡示例）

```bash
bash scripts/xr.sh 'docker rm -f qwen4-serve; docker run -d --name qwen4-serve --network host --gpus all --ipc=host --shm-size=64g --label owner=will \
  -e CUDA_VISIBLE_DEVICES=1 -v /root/qwen4.c:/work -v /models:/models:ro --entrypoint bash vllm/vllm-openai:v0.32.0 -c "
    cd /work; build/qwen4 --model /models/Qwen4-35B-A3B --tp 1 --device cuda --serve --host 127.0.0.1 --port 30018 --max-batch 32 --max-context 131072 > /tmp/engine.log 2>&1 &
    for i in \$(seq 1 120); do curl -sf -m 2 http://127.0.0.1:30018/health >/dev/null 2>&1 && break; sleep 2; done
    exec python3 python/serve_proxy.py --model /models/Qwen4-35B-A3B --engine http://127.0.0.1:30018 --port 30008"'
```

引擎只收 token 数组；`python/serve_proxy.py` 负责 tokenizer / chat template / SSE detokenize，对外是 OpenAI 兼容接口（30008）。TP>1 用 torchrun 风格环境变量（`RANK/WORLD_SIZE/LOCAL_RANK/MASTER_ADDR/MASTER_PORT`）起 N 个进程，rank 0 服务 HTTP，其余 rank lockstep 参与集合通信。

## 正式评测（rsi-eval）

1. 登记 target：`/root/rsi-eval/targets/<port>.json`（字段见 `deps/rsi-eval/rsi_eval/model.py::Target`；`pid`/`process_start_ticks` 取监听进程，`boot_id` 取宿主机；`prefix_cache`/`speculative` 必须与模板一致）。
2. 提交：`eval_submit {base_url, template, candidate_commit(40 hex), idempotency_key}`，保存 `run_id`。
3. 轮询 `eval_status` 到终态，`eval_get_result` 读指标。失败 run 会留 `drain=unknown`，需写 `drain-<run_id>.json` 确认排空后队列才继续。
4. 模板：`evalscope_perf@1`（C12、120 请求、64K 入、512 出、3 轮，非流式客户端 90 s 超时）、`gsm8k@1`（300 题，`/v1/chat/completions`，**非流式**，90 s 读超时）。

## 基线

vLLM day-0（`vllm/vllm-openai:qwen4`）是 A800 上唯一能跑 Qwen4 的第三方引擎，需 CUDA 13.0 compat 库（`/root/cuda-compat-580`）+ `--enforce-eager`。重启：`docker start vllm-base`（GPU 1-4，TP=4，端口 30001），约 3 分钟后 `/health` 200。SGLang day-0 在 SM80 上不可用（见 `bench/baseline-report.md`）。

## 常见坑

- `torchrun` 不能直接跑 C++ 二进制（会当 Python 脚本执行）；手动设环境变量多进程启动。
- 多进程时**不要**给每个进程单独设 `CUDA_VISIBLE_DEVICES`（invalid device ordinal），容器级设置，进程用 `LOCAL_RANK`。
- xlease agent 开了 `PrivateTmp`：`--put-file` 到 `/tmp` 的文件对 docker 不可见，放 `/var/lib/xlease` 再 `docker cp`。
- 64K prompt 超过 ARG_MAX，用 `--tokens-file`。
- rsi-eval 的 GSM8K 是非流式 90 s 超时：代理已内置 keep-alive 空格，生成慢也不会被判超时。
