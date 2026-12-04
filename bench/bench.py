#!/usr/bin/env python3
"""OpenAI-compatible serving benchmark for the qwen4.c baseline comparison.

Measures TTFT / TPOT / output throughput for fixed workloads against any
OpenAI-compatible ``/v1/completions`` endpoint (vLLM, SGLang, qwen4.c).

Design notes
------------
* Stdlib only (urllib + threads): the bare A800 host has no ``requests``.
* Prompts are fixed token-id arrays (deterministic seed) so every engine sees
  exactly the same 8192 input tokens; ``usage.prompt_tokens`` is checked.
* Streaming is used so TTFT is the arrival time of the first content chunk.
* ``ignore_eos`` + ``temperature=0`` make the output length exactly
  ``--output-tokens``, which keeps TPOT comparable across engines.
* One warmup request per workload is issued and discarded.

Usage
-----
    python3 bench.py --base-url http://127.0.0.1:30001/v1 --engine vllm \
        --workload c1-8k --out-dir /root/bench/results
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORKLOADS = {
    # name: (prompt_tokens, output_tokens, concurrency)
    "c1-8k": (8192, 256, 1),
    "c8-8k": (8192, 256, 8),
    "c32-2k": (2048, 128, 32),
    "c1-64k": (65536, 256, 1),
}


def make_prompt(n_tokens, seed=1234):
    """Deterministic pseudo-random token ids inside the Qwen vocab."""
    rng = random.Random(seed)
    return [rng.randrange(1000, 100000) for _ in range(n_tokens)]


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(values):
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "p50": pct(values, 50),
        "p95": pct(values, 95),
        "min": min(values),
        "max": max(values),
    }


def one_request(base_url, model, prompt_ids, max_tokens, timeout):
    """Issue one streaming completion; return timing dict."""
    payload = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer bench"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    n_chunks = 0
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    text = choices[0].get("text") or ""
                    if text:
                        n_chunks += 1
                        if ttft is None:
                            ttft = time.perf_counter() - t0
        total = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - report, do not abort the batch
        return {
            "ok": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    out_tokens = None
    prompt_tokens = None
    if usage:
        out_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
    if not out_tokens:
        out_tokens = n_chunks  # one token per content chunk is the norm
    if ttft is None:
        return {"ok": False, "error": "no content chunk received", "elapsed_ms": total * 1000.0}

    tpot = (total - ttft) / (out_tokens - 1) if out_tokens > 1 else None
    return {
        "ok": True,
        "ttft_ms": ttft * 1000.0,
        "total_ms": total * 1000.0,
        "tpot_ms": tpot * 1000.0 if tpot is not None else None,
        "output_tokens": out_tokens,
        "prompt_tokens": prompt_tokens,
        "chunks": n_chunks,
    }


def run_batch(base_url, model, prompt_ids, max_tokens, concurrency, timeout):
    """Run `concurrency` requests in parallel; return (results, wall_s)."""
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(one_request, base_url, model, prompt_ids, max_tokens, timeout)
            for _ in range(concurrency)
        ]
        results = [f.result() for f in futures]
    wall = time.perf_counter() - t0
    return results, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:30001/v1")
    ap.add_argument("--engine", required=True, help="vllm | sglang | qwen4c")
    ap.add_argument("--engine-version", default="")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--workload", default="c1-8k", choices=sorted(WORKLOADS))
    ap.add_argument("--prompt-tokens", type=int, default=None)
    ap.add_argument("--output-tokens", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--out-dir", default="/root/bench/results")
    ap.add_argument("--gpus", default="")
    ap.add_argument("--tp", type=int, default=0)
    ap.add_argument("--extra", default="", help="free-form note stored in the JSON")
    args = ap.parse_args()

    p_tok, o_tok, conc = WORKLOADS[args.workload]
    if args.prompt_tokens is not None:
        p_tok = args.prompt_tokens
    if args.output_tokens is not None:
        o_tok = args.output_tokens
    if args.concurrency is not None:
        conc = args.concurrency

    prompt_ids = make_prompt(p_tok)
    os.makedirs(args.out_dir, exist_ok=True)

    print("[bench] %s %s prompt=%d out=%d conc=%d repeats=%d url=%s"
          % (args.engine, args.workload, p_tok, o_tok, conc, args.repeats, args.base_url),
          flush=True)

    for i in range(args.warmup):
        res, wall = run_batch(args.base_url, args.model, prompt_ids, o_tok, conc, args.timeout)
        ok = sum(1 for r in res if r.get("ok"))
        print("[bench] warmup %d/%d ok=%d/%d wall=%.2fs"
              % (i + 1, args.warmup, ok, conc, wall), flush=True)
        if ok == 0:
            print("[bench] warmup failed: %s" % json.dumps(res[:2]), flush=True)
            return 2

    all_reqs = []
    per_repeat = []
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for rep in range(args.repeats):
        res, wall = run_batch(args.base_url, args.model, prompt_ids, o_tok, conc, args.timeout)
        ok_res = [r for r in res if r.get("ok")]
        out_tokens = sum(r["output_tokens"] for r in ok_res)
        thr = out_tokens / wall if wall > 0 else None
        per_repeat.append({
            "repeat": rep,
            "wall_s": wall,
            "ok": len(ok_res),
            "failed": len(res) - len(ok_res),
            "output_tokens": out_tokens,
            "throughput_tok_s": thr,
            "ttft_ms": stats([r["ttft_ms"] for r in ok_res]),
            "tpot_ms": stats([r["tpot_ms"] for r in ok_res if r.get("tpot_ms") is not None]),
        })
        all_reqs.extend(res)
        print("[bench] repeat %d/%d ok=%d/%d wall=%.2fs thr=%.1f tok/s ttft_p50=%.1fms tpot_p50=%.2fms"
              % (rep + 1, args.repeats, len(ok_res), conc, wall,
                 thr or 0.0,
                 per_repeat[-1]["ttft_ms"]["p50"] or 0.0,
                 per_repeat[-1]["tpot_ms"]["p50"] or 0.0), flush=True)

    ok_all = [r for r in all_reqs if r.get("ok")]
    ttfts = [r["ttft_ms"] for r in ok_all]
    tpots = [r["tpot_ms"] for r in ok_all if r.get("tpot_ms") is not None]
    thrs = [p["throughput_tok_s"] for p in per_repeat if p["throughput_tok_s"] is not None]
    prompt_tokens_seen = sorted({r.get("prompt_tokens") for r in ok_all if r.get("prompt_tokens")})

    result = {
        "engine": args.engine,
        "engine_version": args.engine_version,
        "model": args.model,
        "workload": args.workload,
        "config": {
            "prompt_tokens": p_tok,
            "output_tokens": o_tok,
            "concurrency": conc,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "temperature": 0.0,
            "ignore_eos": True,
            "prompt_seed": 1234,
        },
        "deployment": {"gpus": args.gpus, "tp": args.tp, "base_url": args.base_url},
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": {
            "requests_ok": len(ok_all),
            "requests_failed": len(all_reqs) - len(ok_all),
            "prompt_tokens_seen": prompt_tokens_seen,
            "ttft_ms": stats(ttfts),
            "tpot_ms": stats(tpots),
            "throughput_tok_s": stats(thrs),
            "per_request_output_tok_s": stats(
                [r["output_tokens"] / (r["total_ms"] / 1000.0) for r in ok_all]
            ),
        },
        "per_repeat": per_repeat,
        "requests": all_reqs,
        "note": args.extra,
    }

    path = os.path.join(args.out_dir, "%s-%s.json" % (args.engine, args.workload))
    with open(path, "w") as fh:
        json.dump(result, fh, indent=2)
    print("[bench] wrote %s" % path, flush=True)
    s = result["summary"]
    print("[bench] SUMMARY %s %s: ttft p50=%.1f p95=%.1f ms | tpot p50=%.2f p95=%.2f ms | thr=%.1f tok/s"
          % (args.engine, args.workload,
             s["ttft_ms"]["p50"] or 0.0, s["ttft_ms"]["p95"] or 0.0,
             s["tpot_ms"]["p50"] or 0.0, s["tpot_ms"]["p95"] or 0.0,
             s["throughput_tok_s"]["mean"] or 0.0), flush=True)
    return 0 if len(ok_all) == len(all_reqs) else 1


if __name__ == "__main__":
    sys.exit(main())
