#!/usr/bin/env python3
"""对比 C++ 引擎 `--logits-out` 输出与 transformers golden。

golden 由 `tests/run_ref.py` 在远端生成，放在 `tests/golden/`：

    logits.npy          float32, shape (vocab,) 或 (seq, vocab)
    greedy_tokens.json  list[int]
    input_ids.json      list[int]
    meta.json

引擎侧约定（`qwen4 --logits-out FILE`）：FILE 为 `.npy`（float32，shape
(vocab,) 或 (seq, vocab)），或裸 float32 二进制（需 `--vocab-size` 与
`--engine-seq-len`）。本脚本取最后一行作为「最后位置 logits」。

用法::

    python3 tests/compare_logits.py --engine-logits /tmp/engine_logits.npy
    python3 tests/compare_logits.py --engine-logits /tmp/engine_logits.f32 \
        --vocab-size 248320 --engine-seq-len 64
    python3 tests/compare_logits.py --engine-logits ... --engine-tokens /tmp/tokens.json

退出码：0 = 全部阈值通过；1 = 有指标未达标；2 = 输入/格式错误。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

DEFAULT_GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def load_logits(path: Path, vocab_size: int | None, seq_len: int | None) -> np.ndarray:
    """读取 logits，返回 1-D float32（最后位置）。"""
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        raw = np.fromfile(path, dtype=np.float32)
        if vocab_size is None:
            raise SystemExit(f"{path}: 裸二进制需要 --vocab-size")
        if raw.size % vocab_size != 0:
            raise SystemExit(f"{path}: 元素数 {raw.size} 不是 vocab_size={vocab_size} 的整数倍")
        arr = raw.reshape(-1, vocab_size)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        if seq_len is not None and arr.shape[0] != seq_len:
            print(f"[warn] 引擎 logits 行数 {arr.shape[0]} != 期望 {seq_len}", file=sys.stderr)
        arr = arr[-1]
    elif arr.ndim != 1:
        raise SystemExit(f"{path}: 不支持的 logits 维度 {arr.shape}")
    return arr


def topk_indices(x: np.ndarray, k: int) -> np.ndarray:
    k = min(k, x.size)
    # 稳定排序：先按值降序，再按索引升序，避免并列时结果抖动
    order = np.lexsort((np.arange(x.size), -x))
    return order[:k]


def compare(engine: np.ndarray, golden: np.ndarray, topk: int) -> dict:
    if engine.shape != golden.shape:
        raise SystemExit(f"形状不一致: engine={engine.shape} golden={golden.shape}")
    diff = engine - golden
    abs_diff = np.abs(diff)
    denom = float(np.linalg.norm(engine) * np.linalg.norm(golden))
    cosine = float(np.dot(engine, golden) / denom) if denom > 0 else float("nan")

    e_top = topk_indices(engine, topk)
    g_top = topk_indices(golden, topk)
    top1_match = int(e_top[0] == g_top[0])
    top5_overlap = len(set(e_top.tolist()) & set(g_top.tolist()))

    # 全词表 top-1 一致率（逐位置 argmax 相同即 1，这里只有最后位置）
    return {
        "vocab_size": int(golden.size),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
        "cosine": cosine,
        "engine_argmax": int(e_top[0]),
        "golden_argmax": int(g_top[0]),
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "top5_overlap_rate": top5_overlap / min(topk, golden.size),
        "engine_top5": e_top.tolist(),
        "golden_top5": g_top.tolist(),
        "engine_top5_logits": [float(engine[i]) for i in e_top],
        "golden_top5_logits": [float(golden[i]) for i in g_top],
    }


def compare_tokens(engine_tokens: list[int], golden_tokens: list[int]) -> dict:
    n = min(len(engine_tokens), len(golden_tokens))
    matches = sum(1 for a, b in zip(engine_tokens[:n], golden_tokens[:n]) if a == b)
    first_diff = next((i for i in range(n) if engine_tokens[i] != golden_tokens[i]), None)
    return {
        "engine_len": len(engine_tokens),
        "golden_len": len(golden_tokens),
        "compared": n,
        "matches": matches,
        "match_rate": matches / n if n else float("nan"),
        "first_diff_index": first_diff,
        "engine_tokens": engine_tokens,
        "golden_tokens": golden_tokens,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-logits", required=True, help="引擎 --logits-out 输出（.npy 或裸 float32）")
    ap.add_argument("--golden-dir", default=str(DEFAULT_GOLDEN_DIR), help="golden 目录（默认 tests/golden）")
    ap.add_argument("--golden-logits", default=None, help="覆盖 golden logits 路径")
    ap.add_argument("--engine-tokens", default=None, help="引擎贪心生成 token id 的 JSON 文件")
    ap.add_argument("--vocab-size", type=int, default=None, help="裸二进制 logits 的词表大小")
    ap.add_argument("--engine-seq-len", type=int, default=None, help="引擎 logits 的序列长度（校验用）")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--max-abs-diff", type=float, default=1.0,
                    help="max abs diff 阈值（默认 1.0；bf16 参考自身 bf16-vs-fp32 就有 ~1.6）")
    ap.add_argument("--min-cosine", type=float, default=0.998,
                    help="cosine 阈值（默认 0.998；bf16 参考自身 bf16-vs-fp32 约 0.9954）")
    ap.add_argument("--min-top5", type=int, default=5, help="top-5 重合数阈值（默认 5）")
    ap.add_argument("--json-out", default=None, help="把完整结果写到 JSON")
    args = ap.parse_args()

    golden_dir = Path(args.golden_dir)
    golden_logits_path = Path(args.golden_logits) if args.golden_logits else golden_dir / "logits.npy"
    if not golden_logits_path.exists():
        print(f"找不到 golden logits: {golden_logits_path}", file=sys.stderr)
        return 2

    golden = load_logits(golden_logits_path, None, None)
    engine = load_logits(Path(args.engine_logits), args.vocab_size, args.engine_seq_len)
    result = compare(engine, golden, args.topk)

    token_result = None
    golden_tokens_path = golden_dir / "greedy_tokens.json"
    if args.engine_tokens:
        engine_tokens = json.loads(Path(args.engine_tokens).read_text())
        if golden_tokens_path.exists():
            golden_tokens = json.loads(golden_tokens_path.read_text())
            token_result = compare_tokens(engine_tokens, golden_tokens)
        else:
            print(f"[warn] 找不到 {golden_tokens_path}，跳过 token 对比", file=sys.stderr)

    print("== logits 对比（最后位置） ==")
    print(f"  vocab_size      : {result['vocab_size']}")
    print(f"  max abs diff    : {result['max_abs_diff']:.6f}")
    print(f"  mean abs diff   : {result['mean_abs_diff']:.6f}")
    print(f"  rmse            : {result['rmse']:.6f}")
    print(f"  cosine          : {result['cosine']:.8f}")
    print(f"  top-1           : engine={result['engine_argmax']} golden={result['golden_argmax']} "
          f"match={bool(result['top1_match'])}")
    print(f"  top-{args.topk} overlap   : {result['top5_overlap']}/{min(args.topk, result['vocab_size'])} "
          f"({result['top5_overlap_rate']:.0%})")
    print(f"  engine top-{args.topk}    : {result['engine_top5']}")
    print(f"  golden top-{args.topk}    : {result['golden_top5']}")

    if token_result:
        print("== 贪心生成对比 ==")
        print(f"  compared        : {token_result['compared']} tokens")
        print(f"  matches         : {token_result['matches']} ({token_result['match_rate']:.1%})")
        print(f"  first diff idx  : {token_result['first_diff_index']}")
        print(f"  engine tokens   : {token_result['engine_tokens']}")
        print(f"  golden tokens   : {token_result['golden_tokens']}")

    ok = (
        result["max_abs_diff"] <= args.max_abs_diff
        and result["cosine"] >= args.min_cosine
        and result["top5_overlap"] >= args.min_top5
    )
    if token_result is not None:
        ok = ok and token_result["match_rate"] >= 1.0
    print(f"\n结果: {'PASS' if ok else 'FAIL'}")

    if args.json_out:
        payload = {"logits": result, "tokens": token_result, "pass": ok}
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        print(f"完整结果已写入 {args.json_out}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
