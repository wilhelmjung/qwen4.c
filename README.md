# qwen4.c

Qwen4-35B-A3B 的 NVIDIA A800（SM80）推理引擎。C++20 + CUDA，直接加载 Hugging Face / ModelScope 格式的 BF16 分片权重，容器化交付。

目标：在 8×A800-SXM4-80GB（NVLink 400 GB/s）上，TTFT、TPOT、吞吐三项指标均达到最新 vLLM 与 SGLang 基线的 **2 倍以上**。

## 模型

Qwen4-35B-A3B（Apache 2.0，2026-12-04 开源）是 Qwen4 系列首个开放权重模型，Qwen3.8-Flash-Next 同族架构：

| 项 | 值 |
|---|---|
| 主干参数 | 35B 总参 / 3B 激活（MoE） |
| N-gram 嵌入 | 20B（10M 词表，bigram + trigram，层 2 注入） |
| MTP | 2B，1 层 |
| 层数 | 40 = 10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE) |
| 隐藏维 | 2048，超连接 4 流（残差宽度 8192） |
| Gated DeltaNet | QK 16 头 × 128，V 32 头 × 128，conv1d kernel 4 |
| QSA | Q 16 头 × 256，KV 2 头 × 256，RoPE 64 维，indexer 4Q/1KV × 128，预算 2048 token（512 block，压缩比 4） |
| MoE | 256 路由专家 top-8 + 1 共享专家，专家中间维 512 |
| 上下文 | 1,048,576 原生 |
| 权重 | BF16 约 113.6 GB，33 个 safetensors 分片 |

文本推理不需要视觉塔（`model.visual.*`，27 层 ViT）与 MTP 权重；首版只加载 `model.language_model.*` 与 `lm_head`。

## 硬件

8×A800-SXM4-80GB：SM80，BF16 312 TFLOPS/卡，HBM2e 2 TB/s/卡，NVLink 全互联 400 GB/s，2 TB 主机内存，128 核。A800 无 FP8/FP4 张量核，因此计算路径以 BF16 为主，量化只作为显存/带宽优化手段。

## 构建

依赖：CUDA 12.4+、支持 C++20 的编译器、LibTorch（CUDA 版）、CMake ≥ 3.18、nlohmann/json。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build -j
```

## 容器

引擎必须以容器方式拉起。镜像带 `owner=will` 标签：

```bash
docker build -f docker/Dockerfile -t qwen4c:0.1.0-owner-will .
docker run --rm --gpus all --ipc=host --shm-size=64g \
  --label owner=will \
  -v /models:/models:ro \
  qwen4c:0.1.0-owner-will \
  qwen4 --model /models/Qwen4-35B-A3B --prompt '你好' --max-new-tokens 32
```

服务模式：

```bash
docker run -d --name qwen4c-serve --gpus all --ipc=host --shm-size=64g \
  --label owner=will -p 30008:30008 -v /models:/models:ro \
  qwen4c:0.1.0-owner-will \
  serve --model /models/Qwen4-35B-A3B --port 30008 --tp 8
```

## 目录

```
src/            C++/CUDA 引擎
  config.*      模型配置解析
  safetensors.* 分片权重读取（mmap + bf16）
  model.*       模型图与前向
  kernels/      自定义 CUDA kernel（GatedDeltaNet / QSA / MoE / PLE）
python/         tokenizer、聊天模板、HTTP 前端
docker/         容器构建与入口
bench/          与 vLLM / SGLang 的同口径对照
docs/           架构、测量口径、路线图
tests/          数值一致性测试
```

## 路线图

1. **M0 参考实现**：LibTorch 逐算子实现，与 transformers 逐位对齐（CPU/单卡）。
2. **M1 单卡正确性**：8K 上下文贪心生成与 transformers 输出一致。
3. **M2 多卡 TP=8**：张量并行 + 连续批处理 + Paged KV。
4. **M3 自定义 kernel**：GatedDeltaNet chunked scan、QSA 稀疏注意力、MoE grouped GEMM、PLE n-gram gather。
5. **M4 服务化**：流式 SSE、前缀缓存、MTP 投机解码。
6. **M5 达标**：TTFT / TPOT / 吞吐 ≥ 2× 最新 vLLM 与 SGLang。

## 测量口径

正式性能与精度评测走 rsi-eval MCP，同会话 A/B、固定模板与负载、保留 raw JSON 与 server.log。详见 [docs/benchmark-plan.md](docs/benchmark-plan.md)。
