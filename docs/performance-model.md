# 性能模型与 2× 路线

目标：8×A800-SXM4-80GB 上，TTFT / TPOT / 吞吐 ≥ 2× 最新 vLLM 与 SGLang。

## 1. A800 硬件基线

| 项 | 值 |
|---|---|
| 架构 | SM80（Ampere），108 SM |
| BF16 张量 | 312 TFLOPS/卡（稠密） |
| HBM2e | 80 GB，2039 GB/s/卡 |
| L2 | 40 MB |
| NVLink | 400 GB/s 双向，全互联 |
| 8 卡聚合 | 2.5 PFLOPS BF16，16.3 TB/s HBM |

A800 无 FP8/FP4 张量核，计算路径以 BF16 为主。

## 2. 每 token 的权重读取（decode 的硬成本）

| 部分 | 参数量 | BF16 字节 | 说明 |
|---|---|---|---|
| lm_head | 508 M | 1.02 GB | 每 token 全读 |
| GDN 30 层 | 1.01 B | 2.02 GB | in_proj_qkv/z/out_proj 为主 |
| QSA 10 层 | 285 M | 0.57 GB | q_proj/o_proj 为主 |
| 超连接 40 层 | 336 M | 0.67 GB | 可融合 |
| MoE 共享专家 | 124 M | 0.25 GB | |
| MoE 路由专家 | 1.12 B | 2.24 GB | 9 专家 × 40 层 |
| 合计 | ≈ 3.4 B | ≈ 6.8 GB | |

TP=8 时每卡约 0.85 GB/token。2 TB/s → **0.42 ms/token → 2380 tok/s 理论上限**。实际带宽利用率 60-70% → 1400-1700 tok/s。

vLLM/SGLang 在 A800 上对 3B 激活 MoE 的单流 decode 通常在 500-900 tok/s。2× 目标（1000-1800 tok/s）在带宽模型内可行，前提是：

1. 权重读取接近峰值带宽（合并小 GEMM、避免重复读）。
2. MoE 专家权重按 EP 切分，避免每卡读全部专家。
3. 超连接、RMSNorm、残差融合进主 GEMM 的 epilogue，减少 kernel 往返。

## 3. Prefill（TTFT）

8K prompt：8192 × 6 GFLOP ≈ 49 TFLOP。8 卡 2.5 PFLOPS → 20 ms 计算下界。实际受 MoE 路由、注意力、kernel 启动影响，vLLM 约 300-600 ms。2× 目标 150-300 ms。

抓手：
- GatedDeltaNet 用 chunked scan（O(T) 并行），不要逐 token recurrent。
- QSA 用 gather 稀疏注意力，避免 dense T×T mask。
- MoE 用 grouped GEMM + 专家并行 all-to-all。
- PLE n-gram 表放主机内存（2 TB），按需 gather，不占显存带宽。

## 4. 显存预算（8 卡，每卡 80 GB）

| 项 | 每卡 | 说明 |
|---|---|---|
| 主干权重 | 14 GB | 113.6 GB / 8 |
| PLE n-gram 表 | 5 GB | 40 GB / 8（按词表切） |
| KV（QSA 10 层） | 10 KB/token | 2 头 × 256 × 2B × 10 层 |
| GDN 状态 | 7.5 MB/序列 | 30 层 × 2 MB / 8（V 头切） |
| 激活/工作区 | 10-20 GB | 取决于 batch 和 chunk |
| 余量 | ~30 GB | 可放更多 KV 或更大 batch |

1M 上下文：QSA KV 10 KB/token × 1M = 10 GB/序列（TP 复制），GDN 状态固定 60 MB/序列。单序列 1M 可行。

## 5. 优化清单（按 ROI）

| 优先级 | 优化 | 预期收益 | 风险 |
|---|---|---|---|
| P0 | GatedDeltaNet chunked scan kernel | prefill 2-3× | 中 |
| P0 | QSA gather 稀疏注意力 kernel | prefill/decode 长上下文 2-5× | 中 |
| P0 | MoE grouped GEMM + EP all-to-all | decode 1.5-2× | 高 |
| P1 | 超连接 + RMSNorm 融合进 GEMM epilogue | decode 10-20% | 低 |
| P1 | 连续批处理 + Paged KV | 吞吐 2-4× | 中 |
| P1 | CUDA Graph 捕获 decode | decode 10-30% | 低 |
| P2 | MTP 投机解码 | decode 1.5-2× | 中 |
| P2 | PLE 表主机内存流式 | 显存 -5 GB/卡 | 低 |
| P3 | 前缀缓存 | TTFT 长 prompt 2-5× | 低 |

## 6. 与 vLLM/SGLang 的差异点

vLLM/SGLang 的 Qwen4 支持是 day-0 通用实现，在 SM80 上可能：
- QSA 稀疏注意力回退到 dense 或通用 gather，长上下文慢。
- GatedDeltaNet 用 Triton kernel，SM80 上未充分调优。
- MoE 用通用 grouped GEMM，专家并行粒度粗。
- PLE n-gram 表可能整表上卡，挤占显存。

qwen4.c 的机会：针对 SM80 手写 kernel、QSA 稀疏路径、EP 专家并行、PLE 主机内存。

## 7. 验收

见 [benchmark-plan.md](benchmark-plan.md)。基线数字由 infra 在共享机器的空闲卡上测得，qwen4.c 用相同卡数和 TP 对比。
