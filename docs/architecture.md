# Qwen4-35B-A3B 架构与引擎设计

本文是 qwen4.c 的权威架构说明，数值全部来自官方 `config.json` 与 `transformers` 的 `modeling_qwen4_moe.py`（2026-12 版本）。

## 1. 总体结构

```
input_ids ──► embed_tokens (248320 × 2048) ──► repeat ×4 (超连接 4 流, 8192)
                                                   │
        ┌──────────────────────────────────────────┘
        │  40 × DecoderLayer
        │    ├─ [layer 2] PLE: n-gram 嵌入注入
        │    ├─ attn_hyper_connection: 8192 → 2048, 产出 4 个注入权重
        │    ├─ attention: GatedDeltaNet (30 层) 或 QSA (10 层)
        │    ├─ 注入: out ⊗ w → 加回 4 流
        │    ├─ mlp_hyper_connection: 8192 → 2048
        │    └─ MoE: 256 专家 top-8 + 共享专家
        │
        └─► hyper_connection_mixer: 8192 → 2048
              └─► lm_head (2048 × 248320)
```

关键点：**残差不是单流，而是 4 条并行流（hyper-connections）**。每层把 4 流混合成 1 流送进 attention/MLP，再把输出按 4 个标量权重注入回 4 流。这决定了 kernel 设计：所有逐层张量都是 8192 宽，attention/MLP 内部才是 2048。

## 2. 超连接（Gated Residual）

`Qwen4MoeTextGatedResidual`：

```
h_norm = RMSNorm_grouped(h, group=2048)          # 8192 维，按 2048 分组归一化
w = sigmoid(up(silu(down(h_norm) / 4)))          # down: 8192→256, up: 256→8192
mixed = mean(w ⊙ h_norm, dim=stream)             # 8192 → 2048
inj = 2 * sigmoid(block_inject(h_norm) / 4)      # 8192 → 4
```

层内：

```
mixed, h, inj = attn_hc(h)
a = attn(mixed)
h = h + (a ⊗ inj)                                # 4 流各自加 a*inj_i
mixed, h, inj = mlp_hc(h)
m = moe(mixed)
h = h + (m ⊗ inj)
```

## 3. Gated DeltaNet（30 层）

线性注意力，逐 token 递推状态 `S ∈ R^{32×128×128}`（V 头 × K 维 × V 维），float32 状态。

```
qkv = in_proj_qkv(x)                             # 2048 → 8192 = 2*2048(Q,K) + 4096(V)
qkv = causal_conv1d(qkv, kernel=4, silu)         # depthwise, 状态长度 3
q, k, v = split(qkv, [2048, 2048, 4096])
q = q.view(16, 128); k = k.view(16, 128); v = v.view(32, 128)
z = in_proj_z(x).view(32, 128)                   # 输出门
b = sigmoid(in_proj_b(x))                        # 32
a = in_proj_a(x)                                 # 32
g = -exp(A_log) * softplus(a + dt_bias)          # 32, 对数衰减
# delta rule（chunked 形式用于 prefill，recurrent 形式用于 decode）
S_t = S_{t-1} * exp(g_t) + beta_t * k_t^T (v_t - S_{t-1}^T k_t)
o_t = q_t^T S_t
o = RMSNormGated(o, z)                           # 32×128, silu 门
out = out_proj(o)                                # 4096 → 2048
```

- QK 做 L2 归一化（`use_qk_l2norm_in_kernel=True`）。
- prefill 用 chunked 算法（chunk 64/128），decode 用 recurrent 单步。
- 状态大小：32×128×128×4B = 2 MB/层/序列，30 层 = 60 MB/序列。这是长上下文显存的主要项之一。

## 4. Qwen Sparse Attention（10 层）

### 4.1 主注意力

```
qg = q_proj(x)                                   # 2048 → 8192 = 16*256*2
q, gate = chunk(qg.view(16, 512), 2)             # q: 16×256, gate: 16×256
q = q_norm(q); k = k_norm(k_proj(x))             # k: 2×256
v = v_proj(x)                                    # 2×256
q, k = partial_rope(q, k, rotary_dim=64)         # 只转前 64 维
# 稀疏注意力：每个 query 只看 indexer 选出的 ≤2048 token + 因果
o = sparse_attn(q, k, v, topk_indices)
o = o * sigmoid(gate)
out = o_proj(o)                                  # 4096 → 2048
```

### 4.2 QSA Indexer

```
qk = index_qk_proj(x)                            # 2048 → (4+1)*128 = 640
q = q_layernorm(q.view(4,128)); k = k.view(1,128)
q = rope(q)                                      # 128 维全转
# 每 4 个连续 token 的 k 做 mean → 压缩块，再 norm + rope
scores = relu(q @ k_blocks^T).sum(head) / sqrt(128)
topk = top-k(scores, budget=512 blocks)          # 2048 token
```

压缩块按因果完整块选择，尾部不足一块的 token 单独追加。选出的物理 KV 索引用于主注意力的稀疏 mask。

### 4.3 为什么对 A800 重要

1M 上下文下，全注意力 KV 是 10 层 × 2 头 × 256 维 × 2B = 10 KB/token；QSA 每 query 只读 2048 token 的 KV，decode 时注意力开销与上下文长度基本解耦。这是相对 vLLM/SGLang 在 SM80 上做 2× 的主要机会之一。

## 5. MoE

```
h = x.view(-1, 2048)
shared = shared_expert(h)                        # 2048→512→2048, SwiGLU
logits = gate(h)                                 # 256
p = softmax(logits, fp32)
topv, topi = topk(p, 8)
topv /= topv.sum()                               # norm_topk_prob
expert_out = Σ_i w_i * down_i(silu(gate_i(h)) * up_i(h))
out = expert_out + sigmoid(shared_gate(h)) * shared
```

专家权重是 3D 张量：`gate_up_proj (256, 1024, 2048)`、`down_proj (256, 2048, 512)`。单专家 3.1M 参数（6.3 MB BF16）。每 token 激活 9 个专家 × 40 层 = 360 次专家 FFN。

## 6. PLE / Engram（层 2）

```
# n-gram 哈希：3-gram，2 个阶（bigram/trigram），每阶 8 个头
mixed = t0*m0 ^ t1*m1 [^ t2*m2]                  # 64 位整数
id_h = mixed % prime_vocab_h + offset_h          # 每头独立素数词表
emb = ngram_embedding(id)                        # 16 头 × 128 维 → 2048
key = norm_key(key_proj(emb))                    # 2048 → 8192
value = value_proj(emb)                          # 2048 → 2048
gate = (key ⊙ norm_query(h)).sum(-1) / sqrt(2048)  # 4 流各一个标量
gated = sigmoid(gate) * value
out = gated + short_conv(norm_conv(gated))       # 膨胀 depthwise conv, kernel 4, dilation 3
```

n-gram 表 20B 参数（40 GB BF16），128 个分片。**这是显存与带宽的关键**：每 token 只 gather 16 行 × 128 维 = 4 KB，但表本身 40 GB。策略：放主机内存（2 TB）按需 gather，或按 TP 切分到 8 卡（每卡 5 GB）。

## 7. MTP

1 层，full attention + MoE，输入是主干最后 hidden 与下一 token embedding 的融合：

```
h = pre_fc_norm_hidden(hidden) + pre_fc_norm_embedding(embed(next_token))
h = fc_hidden(h) + fc_embedding(...)
h = mtp_layer(h)                                 # 同 QSA 层结构
logits = lm_head(h)
```

用于投机解码，首版可关闭。

## 8. 权重布局

| 前缀 | 内容 |
|---|---|
| `model.language_model.*` | 文本主干（40 层 + embed + mixer） |
| `model.visual.*` | 视觉塔（27 层 ViT），文本推理跳过 |
| `mtp.*` | MTP 层 |
| `lm_head.weight` | 输出头 |

专家权重是 3D 张量，PLE n-gram 表是 128 个 `shard_i.weight` 分片，加载时拼接。

## 9. 并行方案

- **TP=8**：所有 Linear 按输出维切分（colwise/rowwise），GatedDeltaNet 的 V 头 32 可被 8 整除，QSA 的 KV 头 2 不能整除 → KV 复制或按 Q 头切分。
- **EP**：256 专家按 8 卡各 32 个，all-to-all 派发。A800 NVLink 400 GB/s，all-to-all 成本可接受。
- **PLE 表**：按词表维切 8 份，每卡 5 GB，gather 后 all-reduce 或按头切分避免通信。
- **KV/状态**：QSA KV 按 TP 复制（2 头太小），GDN 状态按 V 头切分。

## 10. 性能模型（单卡 A800，BF16）

| 阶段 | 主要成本 | 估算 |
|---|---|---|
| Prefill 8K | 40 层 × (GDN chunked + MoE) | 计算受限，MoE 占大头 |
| Decode 单流 | 3B 激活权重读取 ≈ 6 GB/token | 2 TB/s → 3 ms/token（单卡），TP=8 → 0.4 ms |
| Decode 批 32 | 权重读取摊薄，KV 读取上升 | 带宽受限，目标 > 2000 tok/s |

2× 目标的抓手：SM80 专用 kernel（避免 vLLM 的通用 fallback）、QSA 稀疏注意力、MoE 专家常驻、PLE 主机内存流式、MTP 投机。
