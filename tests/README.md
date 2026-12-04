# tests/ — 数值一致性测试

本目录存放 qwen4.c 与 transformers 官方 Qwen4-35B-A3B 参考实现的数值对齐工具。

## 文件

| 文件 | 说明 |
|---|---|
| `run_ref.py` | 在远端 A800 上用 transformers 生成 golden（logits + 贪心 token） |
| `compare_logits.py` | 对比 C++ 引擎 `--logits-out` 输出与 golden，报告 max abs diff / cosine / top-1 / top-5 |
| `golden/logits.npy` | **bf16 口径**：固定输入 `[1..64]` 最后位置 logits，float32，shape `(248320,)` |
| `golden/greedy_tokens.json` | bf16 口径贪心生成 32 个新 token 的 id |
| `golden/input_ids.json` | 固定输入 `[1, 2, ..., 64]` |
| `golden/meta.json` | 模型路径、transformers/torch 版本、dtype、device 等 |
| `golden_fp32/logits.npy` | **fp32 口径**：权重转 fp32 后全 fp32 计算，用于和「bf16 权重 + fp32 内部计算」的引擎对齐 |
| `golden_fp32/meta.json` | fp32 口径元信息 |
| `test_safetensors.cpp` | safetensors 读取与 bf16 转换单测 |

## 1. 生成 golden（远端 A800）

环境：容器 `qwen4-ref`（`vllm/vllm-openai:v0.32.0`，torch 2.13.0+cu130）。
镜像自带 transformers 5.19.0 不含 `qwen4_moe`，因此把 **transformers 5.26.0**
装到独立目录 `/ref/tf526`（容器内路径，宿主 `/root/ref/tf526`），不破坏镜像：

```bash
# 宿主机：拷脚本与 wheel（wheel 从 pypi 镜像下载后 rsync 到远端）
scp tests/run_ref.py root@180.184.81.110:/root/ref/
rsync -a --partial --append-verify transformers-5.26.0-py3-none-any.whl \
      huggingface_hub-2.5.0-py3-none-any.whl root@180.184.81.110:/root/ref/

# 容器内安装（--no-deps，复用镜像已有 tokenizers 0.23.3 等）
docker exec qwen4-ref pip install --no-deps --target /ref/tf526 \
    /ref/transformers-5.26.0-py3-none-any.whl /ref/huggingface_hub-2.5.0-py3-none-any.whl

# bf16 golden（模型文本主干约 112 GB，单张 80 GB A800 放不下，走 CPU）
docker exec -d -e PYTHONPATH=/ref/tf526 -e CUDA_VISIBLE_DEVICES=1 qwen4-ref \
    bash -c "python3 /ref/run_ref.py --model /models/Qwen4-35B-A3B \
             --out-dir /ref/golden --device-map cpu > /ref/run_ref.log 2>&1"

# fp32 golden（权重转 fp32，约 224 GB 内存；只算 logits）
docker exec -d -e PYTHONPATH=/ref/tf526 qwen4-ref \
    bash -c "python3 /ref/run_ref.py --model /models/Qwen4-35B-A3B \
             --out-dir /ref/golden_fp32 --device-map cpu --dtype float32 \
             --skip-generate > /ref/run_ref_fp32.log 2>&1"

# 拷回本地
rsync -a --partial --append-verify root@180.184.81.110:/root/ref/golden/ tests/golden/
rsync -a --partial --append-verify root@180.184.81.110:/root/ref/golden_fp32/ tests/golden_fp32/
```

实测（2026-12-05，A800 机器，CPU 128 核 / 2 TB 内存）：

| 口径 | 加载 | 64-token 前向 | argmax | max | 贪心 32 token |
|---|---|---|---|---|---|
| bf16 | 3.6 s | 3.4 s | 1 | 13.19 | 10.8 s |
| fp32 | 5 s | 1.3 s | 90 | 13.43 | — |

- bf16 贪心 32 token：`[1, 220, 96488, 110089, 99516, 99130, 104071, 10992, ...]`
- 自然语言 sanity check：`"The capital of France is"` → `" Paris. The capital of France is not London.\nA. True B."`
- 权重与 safetensors 逐位一致；`lm_head(mixer)` 与 golden logits 逐位一致（max_abs=0）

### 关键坑

- transformers 5.26 的 `from_pretrained` 默认要求 `kernels` 包
  （`0.19.1 <= version < 0.20.0`），否则 `set_use_kernels` 直接抛
  `ValueError: Kernels are not available`。参考实现不需要，`run_ref.py`
  已固定传 `use_kernels=False`，走纯 PyTorch 参考实现。
- 镜像自带 `huggingface_hub==2.2.0` 低于 transformers 5.26 要求的 `>=2.4.0`，
  需一并装 `huggingface_hub==2.5.0` 到 `/ref/tf526`。
- 模型文本主干约 112 GB（35B 主干 + 42 GB n-gram 嵌入），单卡 80 GB 放不下；
  `--device-map auto` 依赖 transformers 的 `_no_placement_params` 把 n-gram
  嵌入留在 CPU，显存不足时回退 `--device-map cpu`。
- `output_hidden_states=True` 的第 0 项是 embedding 输出、第 i+1 项是 layer i
  输出，最后一项是 mixer 输出；逐层对比时注意这个 off-by-one。

## 2. 引擎侧输出 logits

约定 `qwen4` 支持 `--logits-out FILE`，FILE 为：

- `.npy`：float32，shape `(seq_len, vocab)` 或 `(vocab,)`（最后位置）；或
- 裸 float32 二进制：需配合 `--vocab-size` / `--engine-seq-len` 读取。

```bash
qwen4 --model /models/Qwen4-35B-A3B \
      --tokens 1,2,3,...,64 --max-new-tokens 0 \
      --logits-out /tmp/engine_logits.npy
```

## 3. 对比

```bash
python3 tests/compare_logits.py \
    --engine-logits /tmp/engine_logits.npy \
    --golden-dir tests/golden            # bf16 口径
    # --golden-dir tests/golden_fp32     # fp32 口径
    # --engine-tokens /tmp/engine_tokens.json   # 可选：引擎贪心输出
```

输出示例：

```
== logits 对比（最后位置） ==
  vocab_size      : 248320
  max abs diff    : ...
  cosine          : ...
  top-1           : engine=... golden=... match=True
  top-5 overlap   : 5/5 (100%)
```

默认阈值：`max_abs_diff <= 1.0`、`cosine >= 0.998`、`top-5 重合 = 5`。
可用 `--max-abs-diff` / `--min-cosine` / `--min-top5` 调整。
退出码 0 = PASS，1 = FAIL，2 = 输入错误。

### 阈值为什么不是 0.999 / 0.5

模型对精度极敏感：**bf16 参考 vs fp32 参考自身**就有
`cosine=0.99545, max_abs=1.603, top-1 从 1 翻到 90`（两者 logits 只差 ~0.1）。
因此 bf16 口径下 0.999/0.5 连参考自己都过不了。实测引擎（bf16 权重 + fp32
内部计算）与两个 golden 的距离都小于两个 golden 彼此的距离：

| 对比 | max_abs | cosine | top-1 | top-5 |
|---|---|---|---|---|
| engine vs bf16 golden | 0.734 | 0.99855 | 一致(1) | 5/5 同序 |
| engine vs fp32 golden | 1.518 | 0.99667 | 1 vs 90 | 5/5 |
| bf16 golden vs fp32 golden | 1.603 | 0.99545 | 1 vs 90 | 5/5 |

结论：引擎前向在精度噪声内正确；验收以 logits 门（cosine / top-5）为准，
贪心 token 逐位一致不现实（参考自身 cached vs no-cache 也在第 5 个 token 分叉）。

## 备注

- 输入固定为 `input_ids = [1, 2, ..., 64]`（64 个 token），不经过 tokenizer，
  避免 tokenizer 版本差异。
- 贪心生成用 `min_new_tokens=32` 强制生成满 32 个 token（忽略 EOS），
  与引擎 `ignore_eos` 语义对齐。
