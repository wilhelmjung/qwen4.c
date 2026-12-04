# tests/ — 数值一致性测试

本目录存放 qwen4.c 与 transformers 官方 Qwen4-35B-A3B 参考实现的数值对齐工具。

## 文件

| 文件 | 说明 |
|---|---|
| `run_ref.py` | 在远端 A800 上用 transformers 生成 golden（logits + 贪心 token） |
| `compare_logits.py` | 对比 C++ 引擎 `--logits-out` 输出与 golden，报告 max abs diff / cosine / top-1 / top-5 |
| `golden/logits.npy` | 固定输入 `[1..64]` 最后位置的 logits，float32，shape `(248320,)` |
| `golden/greedy_tokens.json` | 贪心生成 32 个新 token 的 id |
| `golden/input_ids.json` | 固定输入 `[1, 2, ..., 64]` |
| `golden/meta.json` | 模型路径、transformers/torch 版本、dtype、device 等 |
| `test_safetensors.cpp` | safetensors 读取与 bf16 转换单测 |

## 1. 生成 golden（远端 A800）

环境：容器 `qwen4-ref`（`vllm/vllm-openai:v0.32.0`，torch 2.13.0+cu130），
transformers 5.26.0 从 wheel 安装到独立目录，避免破坏镜像自带版本：

```bash
# 宿主机
scp tests/run_ref.py root@180.184.81.110:/root/ref/
scp /path/to/transformers-5.26.0-py3-none-any.whl root@180.184.81.110:/root/ref/

# 容器内安装（--no-deps，复用镜像已有的 tokenizers/huggingface_hub 等）
docker exec qwen4-ref pip install --no-deps --target /root/ref/tf526 \
    /root/ref/transformers-5.26.0-py3-none-any.whl

# 生成 golden（只用 GPU 1；模型文本主干约 112 GB，单卡放不下，默认 CPU）
docker exec -e CUDA_VISIBLE_DEVICES=1 -e PYTHONPATH=/root/ref/tf526 \
    qwen4-ref python3 /root/ref/run_ref.py \
    --model /models/Qwen4-35B-A3B --out-dir /root/ref/golden --device-map cpu

# 拷回本地
scp -r root@180.184.81.110:/root/ref/golden/* tests/golden/
```

`--device-map auto` 会尝试把主干放 GPU 1、n-gram 嵌入留 CPU（transformers 的
`_no_placement_params` 机制）；显存不足时回退 `--device-map cpu`。

## 2. 引擎侧输出 logits

约定 `qwen4` 支持 `--logits-out FILE`，FILE 为：

- `.npy`：float32，shape `(seq_len, vocab)` 或 `(vocab,)`（最后位置）；或
- 裸 float32 二进制：需配合 `--vocab-size` / `--engine-seq-len` 读取。

```bash
qwen4 --model /models/Qwen4-35B-A3B \
      --tokens 1,2,3,...,64 \
      --logits-out /tmp/engine_logits.npy
```

## 3. 对比

```bash
python3 tests/compare_logits.py \
    --engine-logits /tmp/engine_logits.npy \
    --engine-tokens /tmp/engine_tokens.json   # 可选：引擎贪心输出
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

默认阈值：`max_abs_diff <= 0.5`、`cosine >= 0.999`、`top-5 重合 = 5`、
贪心 token 逐位一致。可用 `--max-abs-diff` / `--min-cosine` / `--min-top5` 调整。
退出码 0 = PASS，1 = FAIL，2 = 输入错误。

## 备注

- 输入固定为 `input_ids = [1, 2, ..., 64]`（64 个 token），不经过 tokenizer，
  避免 tokenizer 版本差异。
- golden 的 logits 是 bf16 权重前向后的 float32 结果；与 C++ 引擎的 bf16
  路径对比时，允许小幅数值差异，但 top-1 / top-5 应完全一致。
- 模型文本主干约 112 GB（35B 主干 + 42 GB n-gram 嵌入），单张 80 GB A800
  放不下全部权重，因此参考实现默认走 CPU（远端 2 TB 内存）。
