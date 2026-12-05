#!/usr/bin/env python3
"""Tokenizer proxy in front of the qwen4.c C++ server.

The C++ engine only accepts token-id arrays. This proxy owns the Hugging Face
tokenizer (trust_remote_code, tiktoken-based Qwen4 tokenizer), applies the chat
template, streams token ids to the engine's /v1/completions and re-emits
OpenAI-compatible text chunks.

Usage (inside the engine container, same host network as the engine):

    python3 python/serve_proxy.py --model /models/Qwen4-35B-A3B \
        --engine http://127.0.0.1:30008 --port 30009

Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


KEEPALIVE_S = 10.0  # 非流式长生成期间的 keep-alive 间隔（秒）


class State:
    tok = None
    engine = "http://127.0.0.1:30008"
    model_name = "qwen4"
    started = time.time()
    requests = 0
    prompt_tokens = 0
    completion_tokens = 0


def engine_stream(prompt_ids, max_tokens, ignore_eos, temperature):
    """Yield (delta_text, usage_or_None) from the engine's SSE stream."""
    payload = {
        "model": "qwen4",
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "ignore_eos": ignore_eos,
    }
    req = urllib.request.Request(
        State.engine + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    ids = []
    prev_text = ""
    usage = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            tok_id = choices[0].get("token_ids")
            tok_id = tok_id[0] if isinstance(tok_id, list) and tok_id else tok_id
            if tok_id is None:
                continue
            ids.append(int(tok_id))
            text = State.tok.decode(ids, skip_special_tokens=True)
            delta = text[len(prev_text):]
            prev_text = text
            if delta:
                yield delta, None
    yield "", usage


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: D401
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, chunk: dict, done: bool = False):
        if done:
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.flush()

    def _start_sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _write_chunk(self, data: bytes):
        if not data:
            return
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "ok", "uptime": time.time() - State.started})
        elif self.path == "/metrics":
            self._json(200, {
                "requests": State.requests,
                "prompt_tokens": State.prompt_tokens,
                "completion_tokens": State.completion_tokens,
            })
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [
                {"id": State.model_name, "object": "model", "owned_by": "qwen4.c"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length) or b"{}")
        max_tokens = int(req.get("max_tokens", 32))
        ignore_eos = bool(req.get("ignore_eos", False))
        temperature = float(req.get("temperature", 0.0) or 0.0)
        stream = bool(req.get("stream", False))

        if self.path == "/v1/chat/completions":
            messages = req.get("messages", [])
            text = State.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt_ids = State.tok(text, add_special_tokens=False)["input_ids"]
        else:
            prompt = req.get("prompt", "")
            if isinstance(prompt, list):
                if prompt and isinstance(prompt[0], int):
                    prompt_ids = list(prompt)
                else:
                    prompt_ids = State.tok(prompt[0] if prompt else "", add_special_tokens=False)["input_ids"]
            else:
                prompt_ids = State.tok(prompt, add_special_tokens=False)["input_ids"]

        State.requests += 1
        State.prompt_tokens += len(prompt_ids)
        rid = f"chatcmpl-{State.requests}"
        created = int(time.time())

        if not stream:
            # 非流式：立即回 chunked 响应头，生成期间每 KEEPALIVE_S 秒发一个空格
            # （JSON 允许前导空白），避免客户端在长生成期间读超时。
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            parts = []
            usage = None
            try:
                last_byte = time.time()
                # 用守护线程定期发 keep-alive 空格：生成阻塞在 next() 上时也能推进。
                stop_ka = threading.Event()

                def keepalive():
                    while not stop_ka.wait(KEEPALIVE_S):
                        try:
                            self._write_chunk(b" ")
                        except Exception:  # noqa: BLE001
                            return

                ka = threading.Thread(target=keepalive, daemon=True)
                ka.start()
                try:
                    for delta, u in engine_stream(prompt_ids, max_tokens, ignore_eos, temperature):
                        parts.append(delta)
                        if u:
                            usage = u
                finally:
                    stop_ka.set()
                    ka.join()
            except Exception as exc:  # noqa: BLE001
                self._write_chunk(json.dumps({"error": str(exc)}).encode())
                self.wfile.write(b"0\r\n\r\n")
                return
            text_out = "".join(parts)
            if usage:
                State.completion_tokens += usage.get("completion_tokens", 0)
            if self.path == "/v1/chat/completions":
                payload = {
                    "id": rid, "object": "chat.completion", "created": created,
                    "model": State.model_name,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text_out}}],
                    "usage": usage}
            else:
                payload = {
                    "id": rid, "object": "text_completion", "created": created,
                    "model": State.model_name,
                    "choices": [{"index": 0, "text": text_out, "finish_reason": "stop"}],
                    "usage": usage}
            self._write_chunk(json.dumps(payload).encode())
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return

        self._start_sse()
        is_chat = self.path == "/v1/chat/completions"
        try:
            first = True
            for delta, usage in engine_stream(prompt_ids, max_tokens, ignore_eos, temperature):
                if usage:
                    if usage.get("completion_tokens"):
                        State.completion_tokens += usage["completion_tokens"]
                    self._write_chunk(b"data: " + json.dumps({
                        "id": rid, "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": created, "model": State.model_name,
                        "choices": [], "usage": usage}).encode() + b"\n\n")
                    continue
                if is_chat:
                    choice = {"index": 0, "delta": {"content": delta} if not first or True else {},
                              "finish_reason": None}
                    if first:
                        choice["delta"]["role"] = "assistant"
                else:
                    choice = {"index": 0, "text": delta, "finish_reason": None}
                self._write_chunk(b"data: " + json.dumps({
                    "id": rid, "object": "chat.completion.chunk" if is_chat else "text_completion",
                    "created": created, "model": State.model_name,
                    "choices": [choice]}).encode() + b"\n\n")
                first = False
            self._write_chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception as exc:  # noqa: BLE001
            try:
                self._write_chunk(b"data: " + json.dumps({"error": str(exc)}).encode() + b"\n\n")
                self.wfile.write(b"0\r\n\r\n")
            except Exception:  # noqa: BLE001
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default="http://127.0.0.1:30008")
    ap.add_argument("--port", type=int, default=30009)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    State.tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    State.engine = args.engine.rstrip("/")
    State.model_name = args.model_name
    class Proxy(ThreadingHTTPServer):
        request_queue_size = 256  # 默认 5，高并发短连接会被内核重置
        daemon_threads = True

    server = Proxy((args.host, args.port), Handler)
    print(f"[proxy] tokenizer ok ({type(State.tok).__name__}); listening on {args.host}:{args.port} -> {State.engine}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
