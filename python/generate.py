#!/usr/bin/env python3
"""qwen4.c 文本生成前端：用官方 tokenizer 处理文本，调用 C++ 二进制做前向。

原生程序从标准输入读取 JSON token ID 数组，向标准输出写生成的 token ID 数组。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/qwen4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--raw", action="store_true", help="不做聊天模板，直接续写")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--devices", default="")
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    if args.raw:
        ids = tok(args.prompt, add_special_tokens=False)["input_ids"]
    else:
        messages = [{"role": "user", "content": args.prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)["input_ids"]

    cmd = [args.binary, "--model", args.model, "--tokens", ",".join(map(str, ids)),
           "--max-new-tokens", str(args.max_new_tokens), "--tp", str(args.tp)]
    if args.devices:
        cmd += ["--devices", args.devices]

    proc = subprocess.run(cmd, input=json.dumps(ids), text=True,
                          capture_output=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode

    out = proc.stdout.strip().splitlines()[-1]
    new_ids = [int(x) for x in out.split(",") if x]
    print(tok.decode(new_ids, skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
