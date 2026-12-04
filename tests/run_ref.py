#!/usr/bin/env python3
"""Qwen4-35B-A3B 参考实现（transformers）golden 生成脚本。

在远端 A800 机器上运行，产出与 C++ 引擎 `--logits-out` 对齐的 golden 文件：

    logits.npy          float32, shape (vocab,)  —— 输入 64 token 后最后位置的 logits
    greedy_tokens.json  list[int]                —— 贪心生成 32 个新 token 的 id
    input_ids.json      list[int]                —— 固定输入 [1, 2, ..., 64]
    meta.json           模型路径 / 版本 / dtype / device 等元信息

用法（远端，容器内）::

    CUDA_VISIBLE_DEVICES=1 python3 run_ref.py \
        --model /models/Qwen4-35B-A3B --out-dir /root/ref/golden

    # 纯 CPU（显存不够时）
    python3 run_ref.py --model /models/Qwen4-35B-A3B --out-dir /root/ref/golden --device-map cpu

注意：模型文本主干约 112 GB（35B 主干 + 42 GB n-gram 嵌入），单张 80 GB A800
放不下全部权重。`--device-map auto` 会把主干放到 GPU、n-gram 嵌入留在 CPU
（transformers 的 `_no_placement_params` 机制），`--device-map cpu` 则全部走 CPU。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="模型目录（config.json + safetensors）")
    ap.add_argument("--out-dir", required=True, help="golden 输出目录")
    ap.add_argument("--device-map", default="auto", help="auto | cpu | cuda:0（默认 auto）")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--attn-implementation", default="eager", help="eager | sdpa")
    ap.add_argument("--input-start", type=int, default=1, help="input_ids 起始值（含）")
    ap.add_argument("--input-end", type=int, default=65, help="input_ids 结束值（不含）")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--skip-generate", action="store_true", help="只算 logits，不做贪心生成")
    ap.add_argument("--max-gpu-memory", default="76GiB", help="device_map=auto 时单卡上限")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import transformers
    from transformers import Qwen4MoeForConditionalGeneration

    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    input_ids = list(range(args.input_start, args.input_end))
    print(f"[ref] transformers={transformers.__version__} torch={torch.__version__}", flush=True)
    print(f"[ref] input_ids={input_ids[0]}..{input_ids[-1]} (n={len(input_ids)})", flush=True)

    t0 = time.time()
    load_kwargs = dict(
        dtype=dtype,
        attn_implementation=args.attn_implementation,
        low_cpu_mem_usage=True,
        # transformers 5.26 默认要求 kernels 包（0.19.1<=v<0.20）；参考实现不需要，
        # 关掉后走纯 PyTorch 参考实现，数值更可控。
        use_kernels=False,
    )
    if args.device_map == "auto":
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = {0: args.max_gpu_memory, "cpu": "1900GiB"}
    elif args.device_map == "cpu":
        load_kwargs["device_map"] = "cpu"
    else:
        load_kwargs["device_map"] = args.device_map
    print(f"[ref] loading model from {args.model} (device_map={args.device_map}) ...", flush=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model, **load_kwargs)
    model.eval()
    print(f"[ref] model loaded in {time.time() - t0:.1f}s", flush=True)

    # 记录实际落盘位置，便于排查
    try:
        hf_device_map = getattr(model, "hf_device_map", None)
        if hf_device_map:
            summary: dict[str, int] = {}
            for dev in hf_device_map.values():
                key = str(dev)
                summary[key] = summary.get(key, 0) + 1
            print(f"[ref] hf_device_map modules per device: {summary}", flush=True)
    except Exception:  # noqa: BLE001 - 仅用于日志
        hf_device_map = None

    ids = torch.tensor([input_ids], dtype=torch.long)
    # 输入 embedding 所在设备（多模态模型里 language_model 的 embed_tokens）
    embed_device = None
    for path in ("model.language_model.embed_tokens", "language_model.embed_tokens", "model.embed_tokens"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            embed_device = obj.weight.device
            break
        except AttributeError:
            continue
    if embed_device is None:
        embed_device = next(model.parameters()).device
    print(f"[ref] input embedding device: {embed_device}", flush=True)
    ids = ids.to(embed_device)

    # ---- 1) 最后位置 logits ----
    t1 = time.time()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0, -1].float().cpu().numpy()
    np.save(out_dir / "logits.npy", logits.astype(np.float32))
    print(
        f"[ref] logits: shape={logits.shape} dtype=float32 "
        f"argmax={int(logits.argmax())} max={float(logits.max()):.4f} "
        f"({time.time() - t1:.1f}s)",
        flush=True,
    )

    # ---- 2) 贪心生成 ----
    greedy: list[int] = []
    if not args.skip_generate:
        t2 = time.time()
        pad_id = getattr(model.generation_config, "pad_token_id", None)
        with torch.no_grad():
            gen = model.generate(
                ids,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.max_new_tokens,  # 强制生成满 32 个 token，忽略 EOS
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
        greedy = gen[0, ids.shape[1]:].tolist()
        print(f"[ref] greedy {len(greedy)} tokens: {greedy} ({time.time() - t2:.1f}s)", flush=True)

    # ---- 3) 落盘 ----
    (out_dir / "greedy_tokens.json").write_text(json.dumps(greedy) + "\n")
    (out_dir / "input_ids.json").write_text(json.dumps(input_ids) + "\n")
    meta = {
        "model_path": os.path.abspath(args.model),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "dtype": args.dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "input_ids": input_ids,
        "max_new_tokens": args.max_new_tokens,
        "logits_shape": list(logits.shape),
        "logits_dtype": "float32",
        "logits_argmax": int(logits.argmax()),
        "greedy_tokens": greedy,
        "hf_device_map_summary": (
            {str(k): sum(1 for v in hf_device_map.values() if str(v) == str(k)) for k in set(hf_device_map.values())}
            if hf_device_map
            else None
        ),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": platform.node(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"[ref] wrote golden to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
