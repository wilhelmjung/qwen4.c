# SM80 CUDA Kernel 设计

A800 是 SM80（Ampere），无 FP8/FP4 张量核，无 TMA，无 warp-specialized 异步流水线（有 cp.async）。所有 kernel 以 BF16 输入、FP32 累加为基线。

## 1. GatedDeltaNet chunked scan

### 问题

逐 token recurrent 形式（`S_t = S_{t-1}·exp(g_t) + β_t·k_t(v_t - S_{t-1}^T k_t)`）在 prefill 时是 O(T) 串行，8K prompt 需要 8192 次串行状态更新，完全无法接受。

### 方案：chunked delta rule（参考 FLA `chunk_delta_rule`）

把序列切成 chunk（C=64 或 128），每个 chunk 内：

1. **局部注意力**：chunk 内 T×T 的因果注意力（C×C），用标准 flash-attention 风格 kernel。
2. **状态更新**：`S_new = S_old · diag(exp(G_chunk)) + K_chunk^T · (V_chunk - K_chunk·S_old)`，其中 `G_chunk` 是 chunk 内累积的 log 衰减。
3. **输出**：`O_chunk = Q_chunk·S_old + 局部注意力项`。

chunk 间串行，chunk 内并行。8K / 64 = 128 个 chunk，串行 128 步，比 8192 步快 64×。

### 形状

- Q/K: [B, T, 16, 128]，V: [B, T, 32, 128]（GQA 2:1）
- 状态 S: [B, 32, 128, 128] FP32 = 2 MB/序列/层
- chunk C=64：局部注意力 [B, 32, 64, 64]

### 实现要点

- 状态用 FP32 保存（`mamba_ssm_dtype: float32`）。
- `g` 是每 V 头一个标量（32 个），chunk 内累积用 `cumsum`。
- QK L2 norm 在 kernel 内做（`use_qk_l2norm_in_kernel=True`）。
- decode 单步用 recurrent kernel（T=1），状态常驻显存。

## 2. QSA 稀疏注意力

### 问题

每个 query 只看 indexer 选出的 ≤2048 token（512 个压缩块 × 4）+ 因果尾部。dense mask 是 T×T，8K 时 16 头 × 8192² × 2B = 2 GB，不可行。

### 方案：gather-based flash attention

1. **Indexer kernel**：算 `scores = relu(q_idx @ k_blocks^T).sum(head) / sqrt(128)`，top-k 选 512 块。输出 `indices [B, T, 512]`（int32）。
2. **Sparse attention kernel**：对每个 query，按 indices gather KV（每块 4 个 token），做 online softmax。KV 读取量 = 2048 token × 2 头 × 256 × 2B = 2 MB/query/层，但同一 block 被多个 query 共享，L2 可缓存。
3. **因果尾部**：不足一个压缩块的尾部 token 单独处理。

### 优化

- 压缩块 4 token 连续，gather 时按块读，合并访存。
- 同一 block 的 KV 在 L2（40 MB）中复用：8K 上下文的 KV 是 10 层 × 2 头 × 8192 × 256 × 2B = 80 MB，超过 L2，但单层 8 MB 可驻留。
- decode 时 query 只有 1 个，gather 2048 token 的 KV，带宽 2 MB/层 × 10 层 = 20 MB/token → 0.01 ms，可接受。

## 3. MoE grouped GEMM

### 形状

- 每层 256 专家，top-8 + 1 共享。
- 专家 FFN：`gate_up [256, 1024, 2048]`、`down [256, 2048, 512]`。
- 每 token 9 个专家，40 层 = 360 次专家 FFN。

### 方案

1. **路由**：`logits = h @ gate^T`（[T, 256]），softmax，top-8，归一化。输出 `expert_ids [T, 8]`、`weights [T, 8]`。
2. **排序/分桶**：按 expert_id 排序 token，得到每个专家的 token 段。
3. **Grouped GEMM**：一次 kernel 处理所有专家的 GEMM，用 `cuda::std::tuple` 或 CUTLASS grouped GEMM。SM80 上 CUTLASS 2.x 的 grouped GEMM 可用。
4. **EP 切分**：256 专家 / 8 卡 = 32 专家/卡。token 通过 all-to-all 派发到专家所在卡，算完 all-to-all 回来。NVLink 400 GB/s，8K prefill 的 all-to-all 量 = 8192 × 8 × 2048 × 2B = 268 MB，约 0.7 ms，可接受。

### 替代

- 小 batch decode 时，专家权重读取是瓶颈（2.24 GB/token）。EP 切分后每卡 0.28 GB，但 all-to-all 延迟（~50 µs）可能超过收益。需要实测。

## 4. PLE n-gram gather

### 形状

- 表 20B 参数（40 GB BF16），128 分片，每 token gather 16 行 × 128 维 = 4 KB。
- 表放主机内存（2 TB），按需 gather 通过 PCIe（64 GB/s）：4 KB/token × 8192 token = 32 MB/prefill，0.5 ms。可接受。
- 或按词表切 8 份放 8 卡（5 GB/卡），gather 本地，无 PCIe。

### 方案

1. **哈希 kernel**：算 n-gram id（splitmix64 乘子、素数取模），输出 `[T, 16]` int64。
2. **Gather kernel**：从分片表 gather，拼接成 `[T, 2048]`。
3. **PLE 投影**：`key_proj [8192, 2048]`、`value_proj [2048, 2048]`，norm + 膨胀 conv。

## 5. 融合点

| 融合 | 收益 |
|---|---|
| RMSNorm + 超连接混合 + GEMM | 减少 2 次 kernel 往返/层 |
| 注入 + 残差 | 减少 1 次写回 |
| QKV 投影合并 | 1 次 GEMM 代替 3 次 |
| SwiGLU + down_proj epilogue | 减少中间张量 |
| lm_head + argmax/sampling | 避免 1 GB logits 写回 |

## 6. CUDA Graph

decode 阶段每 token 的 kernel 序列固定（T=1），用 CUDA Graph 捕获，消除 kernel 启动开销（~5 µs × 200 kernel = 1 ms/token，占 TPOT 的 20%+）。prefill 形状变化，不捕获。

## 7. 精度

- 权重 BF16，激活 BF16，累加 FP32。
- GDN 状态 FP32。
- RMSNorm FP32。
- softmax FP32。
- 与 transformers 参考对比：logits max abs diff < 1e-2（bf16 容差），top-1 一致率 100%。
