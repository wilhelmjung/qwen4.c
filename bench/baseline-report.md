# Qwen4-35B-A3B 在 8×A800 上的推理引擎基线报告

- 日期：2026-12-05
- 主机：`root@180.184.81.110`（共享机器）
- 硬件：8 × NVIDIA A800-SXM4-80GB（SM80，NVLink 全互联），2TB 内存，464G 磁盘
- 驱动：`550.144.03`（CUDA 12.4）
- 容器运行时：Docker 29.8.2 + nvidia-container-toolkit
- 模型：`/models/Qwen4-35B-A3B`（BF16，33 分片，113,646,523,896 B ≈ 105.84 GiB）

> 共享机器约束：GPU 0 被 `cellgemma-e4b`（owner=wangyongjin）占用约 41.9GB，
> GPU 5 被 `minicpmo-4_5-server` 占用约 63.2GB。本报告所有基线只用 **GPU 1,2,3,4**，
> 未停止或影响他人容器。

---

## 1. 结论摘要

| 引擎 | 镜像 | A800(SM80) 可用 | 说明 |
|---|---|---|---|
| **vLLM** | `vllm/vllm-openai:qwen4` | ✅ 可用 | 需 2 个 workaround（CUDA 13.0 compat lib + `--enforce-eager`） |
| **SGLang** | `lmsysorg/sglang:qwen4` | ❌ 不可用 | QSA 的 CuTe DSL FlashAttention GQA epilogue 不支持 SM80 |
| vLLM | `vllm/vllm-openai:v0.32.0` | ❌ 不可用 | 不认识 `model_type=qwen4_moe` |
| vLLM | PyPI `vllm==0.34.0` | ❌ 不可用 | registry 只有 `Qwen4Exp*`，无 `qwen4_moe`；且要求 torch 2.14.0 |

**A800(SM80) 上目前只有 vLLM 能跑 Qwen4-35B-A3B。**

---

## 2. 模型权重校验

```
DOWNLOAD_DONE 已出现，55/55 文件，耗时 1:19:25
33 个 model-000XX-of-00033.safetensors 全部存在，0 个 .incomplete
model.safetensors.index.json: total_size=113,646,523,896 B, 1466 tensors, 33 shards
分片实际总大小 113,646,722,552 B (105.84 GiB)，du -sh = 106G
```

额外文件：`encoding_qwen4.py`、`tokenization_qwen4.py`、`tiktoken.model`、
`processing_qwen4.py`、`qwen4_detector.py`、`tokenizer-compat/`
→ 确认必须 `--trust-remote-code`（模型自带 tiktoken tokenizer）。

模型结构（`config.json`）：`Qwen4MoeForConditionalGeneration` / `model_type=qwen4_moe`，
40 层（3:1 Gated DeltaNet + Qwen Sparse Attention），256 experts top-8 + 1 shared，
hidden 2048，vocab 248320，原生 1,048,576 上下文，含 vision encoder 与 MTP。

---

## 3. vLLM 基线（唯一可用）

### 3.1 镜像与版本

| 项 | 值 |
|---|---|
| 镜像 | `vllm/vllm-openai:qwen4` |
| image id | `sha256:35f69816aef3217582356dad224c86c4bacd4fe301ef9c53b97e2b656d0321f8` |
| 大小 | 24.8 GB |
| vLLM | `0.1.dev26393+gf247de72b` |
| transformers | 5.24.1 |
| torch | 2.14.0+cu132 |

### 3.2 两个必需 workaround

**(a) CUDA 13.0 前向兼容库（驱动 550 太旧）**

qwen4 镜像的 torch 2.14.0+cu132 直接跑会报：

```
RuntimeError: The NVIDIA driver on your system is too old (found version 12040).
```

宿主驱动 550.144.03 只到 CUDA 12.4。解法：从 `vllm/vllm-openai:v0.32.0` 镜像里
取出它自带的 `/usr/local/cuda/compat`（libcuda 580.95.05，CUDA 13.0 前向兼容库），
挂进 qwen4 容器并设 `LD_LIBRARY_PATH`：

```bash
docker create --name tmp-cuda-compat vllm/vllm-openai:v0.32.0
mkdir -p /root/cuda-compat-580
docker cp tmp-cuda-compat:/usr/local/cuda/compat/. /root/cuda-compat-580/
docker rm -f tmp-cuda-compat
```

之后 torch 报 `avail True, devs 8, NVIDIA A800-SXM4-80GB`。

**(b) `--enforce-eager`（CUDA graph / VMM 分配 OOM）**

不加 `--enforce-eager` 时，引擎在 `compile_or_warm_up_model` 阶段崩溃：

```
File ".../vllm/utils/vmm_driver.py", line 415, in create
    self._check(result)
File ".../vllm/utils/vmm_driver.py", line 202, in _check
    raise RuntimeError(f"GPU driver error {result}: {self.error_string(result)}")
RuntimeError: GPU driver error 2: out of memory
```

注意这不是权重加载 OOM（权重只占 17.04 GiB/卡），而是 CUDA graph / extensible tensor
的 VMM 分配失败。加 `--enforce-eager` 关掉 CUDA graph 后通过；
`--gpu-memory-utilization` 同时从 0.90 降到 0.85。

### 3.3 启动命令（可复现）

```bash
docker run -d --name vllm-base --gpus all --ipc=host --shm-size=64g --label owner=will \
  -e CUDA_VISIBLE_DEVICES=1,2,3,4 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e LD_LIBRARY_PATH=/compat580:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib \
  -v /root/cuda-compat-580:/compat580:ro \
  -v /models:/models:ro \
  -p 30001:8000 \
  vllm/vllm-openai:qwen4 \
  --model /models/Qwen4-35B-A3B \
  --trust-remote-code \
  --no-enable-prefix-caching \
  --tensor-parallel-size 4 \
  --max-model-len 131072 \
  --disable-flashinfer-autotune \
  --language-model-only \
  --enforce-eager \
  --gpu-memory-utilization 0.85 \
  --served-model-name Qwen4-35B-A3B
```

注意：
- vLLM V1 默认 `enable_prefix_caching=True`，必须显式 `--no-enable-prefix-caching`
  才能满足 rsi-eval 契约的 `prefix_cache: disabled`。
- `--served-model-name` 必须与 target 的 `model` 字段一致（`Qwen4-35B-A3B`）。
- `--max-model-len 131072` 才能容纳 65536 输入 + 512 输出。
- 启动约 3 分钟（权重加载 15.7s + KV cache + Triton kernel warmup）。
- 每卡显存约 66.9GB（TP=4，KV cache 43.1 GiB/卡）。

### 3.4 正式评测结果（rsi-eval `evalscope_perf@1`）

- run id：`9286149e554d40a7b4c08dc56af736d7`
- 负载：C12（并发 12）、120 请求/轮、输入 65536 token、输出 512 token、3 轮
- 结果：3/3 轮成功，`valid: true`，`drain_at_publication: confirmed`，0 失败请求
- 聚合方式：median of rounds

| 指标 | round-1 | round-2 | round-3 | **中位数** |
|---|---|---|---|---|
| TTFT (ms) | 4338.67 | 4277.18 | 4322.04 | **4322.04** |
| TPOT (ms) | 124.37 | 128.88 | 130.51 | **128.88** |
| Output 吞吐 (tok/s) | 84.87 | 82.26 | 80.82 | **82.26** |
| Total 吞吐 (tok/s) | 10948.58 | 10612.14 | 10425.98 | ~10662 |
| 单轮耗时 (s) | 723.9 | 746.9 | 760.2 | ~744 |

round-1 分位数：P50 TTFT 3154.99 ms、P50 TPOT 125.01 ms、P50 Latency 67.01 s。

**2× 目标线**（相对 vLLM）：TTFT ≤ 2161 ms、TPOT ≤ 64.44 ms、吞吐 ≥ 164.5 tok/s。

### 3.5 快速自测结果（`bench.py`，C1-8K / C8-8K）

`bench.py` 用固定 seed 的 8192 token-id prompt、`ignore_eos`、temperature=0，
流式测 TTFT/TPOT，每档 1 次 warmup + 3 次重复。

| 负载 | 并发 | TTFT P50 | TTFT P95 | TPOT P50 | TPOT P95 | 吞吐 |
|---|---|---|---|---|---|---|
| C1-8K | 1 | 293.4 ms | 295.2 ms | 90.46 ms | 90.66 ms | 11.0 tok/s |
| C8-8K | 8 | 1546.1 ms | 2290.9 ms | 94.95 ms | 97.81 ms | 78.5 tok/s |

原始 JSON：`/root/bench/results/vllm-c1-8k.json`、`/root/bench/results/vllm-c8-8k.json`。

---

## 4. SGLang 基线：A800(SM80) 不可用

### 4.1 镜像

| 项 | 值 |
|---|---|
| 镜像 | `lmsysorg/sglang:qwen4` |
| image id | `sha256:108b438b4216ebaa08fa59786403ca472229887e31542a171fdf0f79029350a6` |
| 大小 | 38.2 GB |
| SGLang | `0.5.24.dev1+gcd1dc28` |
| torch | 2.14.1+cu130（同样需要 CUDA 13.0 compat lib） |
| transformers | 5.19.0 |

### 4.2 三次尝试与完整报错

**尝试 1：默认后端（flashinfer）+ CUDA graph**

```bash
python3 -m sglang.launch_server --model-path /models/Qwen4-35B-A3B --tp 4 \
  --context-length 131072 --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --disable-radix-cache --mem-fraction-static 0.85 --served-model-name Qwen4-35B-A3B
```

崩在 `Capture target prefill CUDA graph begin`：

```
cutlass._mlir._mlir_libs._cutlass_ir._mlir.ir.MLIRError: Operation creation failed:
error: unknown: unable to compute crd2idx with '!cute.layout<"(?):(?{i64 div=8})">'
and '!cute.coord<"((?,?))">'
[Scheduler hit an exception] -> Received sigquit from a child process
```

**尝试 2：`--attention-backend triton --moe-runner-backend triton` + CUDA graph**

同样的 `MLIRError`，同样崩在 prefill CUDA graph capture。

**尝试 3：triton 后端 + 关闭两个 CUDA graph**

```bash
... --attention-backend triton --moe-runner-backend triton \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph
```

服务能起来（`/v1/models` 200，`id=Qwen4-35B-A3B`，`max_model_len=131072`），
但 warmup 请求返回 500，服务自杀：

```
Initialization failed. warmup error:
  File ".../sglang/srt/entrypoints/http_server.py", line 2550, in _execute_server_warmup
    assert res.status_code == 200, f"{res.text}"
AssertionError: Internal Server Error
```

服务端根因（完整栈）：

```
flash_attn/cute/flash_fwd.py:979  __call__        -> .launch(
flash_attn/cute/flash_fwd.py:1361 kernel          -> self.epilogue(
flash_attn/cute/flash_fwd.py:523  epilogue        -> pack_gqa.store_O(
flash_attn/cute/pack_gqa.py:268   store_O         -> self.compute_ptr(
flash_attn/cute/pack_gqa.py:148   compute_ptr     -> utils.elem_pointer(tensor, ((h_idx, m_idx),))
flash_attn/cute/utils.py:540      elem_pointer    -> cute.crd2idx(coord, x.layout)
cutlass/cute/core.py:4197         crd2idx         -> MLIRError: unable to compute crd2idx
```

### 4.3 根因

SGLang 的 QSA full-attention 路径按
`flash_attn (FA2) → 自带 FA4 CuTe kernel → aiter(ROCm)` 顺序解析 varlen kernel
（`sglang/srt/layers/attention/qwen_sparse_attn_backend.py:_resolve_default_flash_attn_varlen_func`）。

镜像里没有 `flash_attn` 包，于是回退到自带的 CuTe DSL FlashAttention；该 kernel 的
GQA epilogue（`pack_gqa.store_O`）在 SM80 上无法为 GQA ratio=8
（16 Q heads / 2 KV heads）构造 CuTe layout，`crd2idx` 直接失败。

装 FA2 不可行：`pip download flash-attn==2.8.3.post2` 没有匹配
torch 2.14.1+cu130 的预编译 wheel，源码构建直接失败
（`Failed to build 'flash-attn' when getting requirements to build wheel`）。

完整证据：`/root/bench/results/sglang-sm80-failure.txt`。

---

## 5. 其他已排除的路径

| 路径 | 结果 |
|---|---|
| `vllm/vllm-openai:v0.32.0` | `The checkpoint you are trying to load has model type 'qwen4_moe' but Transformers does not recognize this architecture.` |
| PyPI `vllm==0.34.0` wheel | registry 只有 `Qwen4ExpForCausalLM/ConditionalGeneration`，无 `qwen4_moe`；要求 `torch==2.14.0`、`transformers<5.23.0` |
| vLLM GitHub main | `vllm/models/` 只有 `qwen4_exp`，无 `qwen4_moe`；且远端到 github.com / raw.githubusercontent.com 不可达 |
| 把 config 改成 `qwen4_exp` 硬加载 | 架构不同（`hc_lowrank` 256 vs 320、`full_attention` vs `indexed_attention`、ngram vocab 10M vs 20M、max_pos 1M vs 32K），权重形状不匹配，不可行 |

---

## 6. 证据与复现路径

| 内容 | 路径 |
|---|---|
| vLLM 启动命令 | `/root/bench/vllm-start-cmd.txt` |
| vLLM 快速自测 JSON | `/root/bench/results/vllm-c1-8k.json`、`vllm-c8-8k.json` |
| SGLang 失败证据 | `/root/bench/results/sglang-sm80-failure.txt` |
| rsi-eval 正式结果 | `/root/rsi-eval/state/runs/9286149e554d40a7b4c08dc56af736d7/` |
| CUDA compat 库 | `/root/cuda-compat-580/`（libcuda 580.95.05） |
| 模型权重 | `/models/Qwen4-35B-A3B`（106G，33 分片） |
| 本地 bench 脚本 | `engines/qwen4.c/bench/bench.py` |
| 本地启动脚本 | `engines/qwen4.c/docker/start-vllm-baseline.sh`、`start-sglang-baseline.sh`、`extract-cuda-compat.sh` |

**恢复 vLLM 基线**（容器已 `docker stop`，保留可恢复状态）：

```bash
docker start vllm-base
# 约 3 分钟后 /health 返回 200
```

**镜像保留**（不要删）：

- `vllm/vllm-openai:qwen4`（24.8GB）
- `lmsysorg/sglang:qwen4`（38.2GB，留作 SM90+ 机器对照）
- `qwen4c:0.1.0-owner-will`（23.5GB，`sha256:e7ecfa6bd57df52d46771b999ef14a0a5572d8528cf84ec697717f1617c152c1`）

---

## 7. 对 qwen4.c 的含义

1. **A800 上唯一可比基线是 vLLM**：TTFT 4322 ms、TPOT 128.88 ms、吞吐 82.26 tok/s
   （C12 / 64K 输入 / 512 输出 / TP=4）。2× 目标线：TTFT ≤ 2161 ms、
   TPOT ≤ 64.44 ms、吞吐 ≥ 164.5 tok/s。
2. vLLM 在 A800 上跑的是 **Triton 回退内核 + 无 CUDA graph**（`--enforce-eager`），
   远未发挥硬件上限；qwen4.c 若能用上 CUDA graph / 更优 kernel，2× 目标有现实空间。
3. SGLang 的失败说明 Qwen4 的 QSA 稀疏注意力在 SM80 上缺少成熟 kernel，
   这既是 qwen4.c 的机会，也提示 QSA kernel 是性能关键路径。
4. 同会话 A/B 时，vLLM 必须用完全相同的启动参数（TP=4、GPU 1-4、
   `--no-enable-prefix-caching`、`--max-model-len 131072`、`--served-model-name Qwen4-35B-A3B`）。
