#!/usr/bin/env python3
"""qwen4.c 服务前端：OpenAI 兼容的 /v1/completions 与 /v1/chat/completions。

M0 阶段每个请求调用一次 C++ 二进制；M2 起改为常驻引擎 + 连续批处理。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import generate as gen


class State:
    tokenizer = None
    binary = "build/qwen4"
    model = ""
    tp = 1
    devices = ""
    started = time.time()
    requests = 0
    prompt_tokens = 0
    completion_tokens = 0


def run_generation(prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    cmd = [State.binary, "--model", State.model, "--tokens",
           ",".join(map(str, prompt_ids)), "--max-new-tokens", str(max_new_tokens),
           "--tp", str(State.tp)]
    if State.devices:
        cmd += ["--devices", State.devices]
    proc = subprocess.run(cmd, input=json.dumps(prompt_ids), text=True,
                          capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "engine failed")
    out = proc.stdout.strip().splitlines()[-1]
    return [int(x) for x in out.split(",") if x]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: D401
        pass

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "ok", "uptime": time.time() - State.started})
        elif self.path == "/metrics":
            self._json(200, {
                "requests": State.requests,
                "prompt_tokens": State.prompt_tokens,
                "completion_tokens": State.completion_tokens,
            })
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length) or b"{}")
        max_new = int(req.get("max_tokens", 32))

        if self.path == "/v1/chat/completions":
            messages = req.get("messages", [])
            text = State.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            prompt_ids = State.tokenizer(text, add_special_tokens=False)["input_ids"]
        else:
            prompt = req.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0]
            prompt_ids = State.tokenizer(prompt, add_special_tokens=False)["input_ids"]

        try:
            new_ids = run_generation(prompt_ids, max_new)
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": str(exc)})
            return

        State.requests += 1
        State.prompt_tokens += len(prompt_ids)
        State.completion_tokens += len(new_ids)
        text = State.tokenizer.decode(new_ids, skip_special_tokens=True)
        self._json(200, {
            "id": f"cmpl-{State.requests}",
            "object": "text_completion",
            "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(new_ids),
                "total_tokens": len(prompt_ids) + len(new_ids),
            },
        })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="build/qwen4")
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=30008)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--devices", default="")
    args = ap.parse_args()

    State.binary = args.binary
    State.model = args.model
    State.tp = args.tp
    State.devices = args.devices
    State.tokenizer = gen.load_tokenizer(args.model)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"qwen4.c serving on {args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
