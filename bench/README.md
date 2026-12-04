# 基准对照：qwen4.c vs vLLM vs SGLang

目标：在 8×A800-SXM4-80GB 上，TTFT、TPOT、吞吐三项均达到最新 vLLM 与 SGLang 的 2 倍以上。

## 口径

- 同一台机器、同一组 8 卡、同一模型权重（BF16，`/models/Qwen4-35B-A3B`）。
- 同一容器基础镜像（CUDA 12.4 + PyTorch 2.5.1），只替换推理引擎。
- 同一负载模板：固定 prompt 集、固定输出长度、固定并发档位。
- 每臂至少 3 次重复，报告 P50/P95；保留 raw JSON、server.log、构建身份。
- 质量门：GSM8K 5-shot 不退化（≤0.5 pp），降级 counter 为 0。

## 负载档位

| 档位 | 输入长度 | 输出长度 | 并发 | 关注指标 |
|---|---|---|---|---|
| C1-8K | 8192 | 256 | 1 | TTFT、TPOT |
| C8-8K | 8192 | 256 | 8 | 吞吐、TPOT P95 |
| C32-2K | 2048 | 128 | 32 | 吞吐 |
| C1-64K | 65536 | 256 | 1 | TTFT、QSA 收益 |
| C1-1M | 1048576 | 128 | 1 | 长上下文可行性 |

## 基线命令

vLLM：

```bash
docker run --rm --gpus all --ipc=host --shm-size=64g --label owner=will \
  -v /models:/models:ro -p 30001:8000 vllm/vllm-openai:latest \
  --model /models/Qwen4-35B-A3B --tensor-parallel-size 8 --max-model-len 65536
```

SGLang：

```bash
docker run --rm --gpus all --ipc=host --shm-size=64g --label owner=will \
  -v /models:/models:ro -p 30002:30000 lmsysorg/sglang:latest \
  python3 -m sglang.launch_server --model-path /models/Qwen4-35B-A3B \
  --tp 8 --context-length 65536
```

qwen4.c：

```bash
docker run --rm --gpus all --ipc=host --shm-size=64g --label owner=will \
  -v /models:/models:ro -p 30008:30008 qwen4c:0.1.0-owner-will \
  serve --model /models/Qwen4-35B-A3B --port 30008 --tp 8
```

## 记录

每次测量写入 `bench/results/<date>-<engine>-<workload>.json`，字段：engine、version、commit、workload、ttft_ms、tpot_ms、throughput_tok_s、p50、p95、gpu_mem_mib、raw_log。
