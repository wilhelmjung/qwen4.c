#!/usr/bin/env python3
"""Pre-flight screen for the frozen C12/64K workload: run one wave (12 concurrent
64K-token prompts, N output tokens each) and report TTFT/TPOT/throughput plus an
estimate of a full evalscope_perf@1 round (120 requests = 10 waves).

Run inside the build container (bridge network) against the candidate proxy:

  docker exec qwen4-build python3 /work/bench/wave_probe.py --url http://172.17.0.1:30008 \
      --concurrency 12 --prompt-tokens 65536 --output-tokens 64

Exit code 0 if the projected round time is under --round-budget (default 1800 s).
"""
import argparse
import json
import sys
import threading
import time
import urllib.request


def one(url, ids, max_tokens, out, k):
    body = json.dumps({"model": "Qwen4-35B-A3B", "prompt": ids, "max_tokens": max_tokens,
                       "temperature": 0, "stream": True, "ignore_eos": True}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"},
                                 method="POST")
    t0 = time.time()
    first = None
    n = 0
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                o = json.loads(line[5:])
                ch = o.get("choices") or []
                if ch and (ch[0].get("token_ids") or ch[0].get("text")):
                    if first is None:
                        first = time.time() - t0
                    n += 1
        out[k] = (first, time.time() - t0, n, None)
    except Exception as exc:  # noqa: BLE001
        out[k] = (first, time.time() - t0, n, repr(exc)[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://172.17.0.1:30008/v1/completions")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--prompt-tokens", type=int, default=65536)
    ap.add_argument("--output-tokens", type=int, default=64)
    ap.add_argument("--round-requests", type=int, default=120)
    ap.add_argument("--round-budget", type=float, default=1800.0)
    a = ap.parse_args()
    ids = [(i * 7919) % 240000 + 1000 for i in range(a.prompt_tokens)]
    out = {}
    th = [threading.Thread(target=one, args=(a.url, ids, a.output_tokens, out, k))
          for k in range(a.concurrency)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    ok = [v for v in out.values() if v[3] is None]
    errs = [v for v in out.values() if v[3]]
    ttfts = sorted(v[0] for v in ok if v[0] is not None)
    toks = sum(v[2] for v in ok)
    tpots = [(v[1] - v[0]) / max(1, v[2] - 1) for v in ok if v[0] is not None and v[2] > 1]
    # Projection: a round is (round_requests / concurrency) waves; each wave's decode
    # time scales with (512 / output_tokens) for the real template.
    scale = 512.0 / a.output_tokens
    waves = a.round_requests / a.concurrency
    # Decode part of this wave (last finisher) scales linearly with output tokens; prefill
    # part is fixed per wave.
    prefill_part = ttfts[-1] if ttfts else wall
    decode_part = max(0.0, wall - prefill_part) * scale
    projected = waves * (prefill_part + decode_part)
    report = {
        "concurrency": a.concurrency, "prompt_tokens": a.prompt_tokens,
        "output_tokens": a.output_tokens, "ok": len(ok), "errors": len(errs),
        "wall_s": wall, "ttft_s_p50": ttfts[len(ttfts) // 2] if ttfts else None,
        "ttft_s_max": ttfts[-1] if ttfts else None,
        "tpot_ms_p50": 1000 * sorted(tpots)[len(tpots) // 2] if tpots else None,
        "output_tok_s": toks / wall if wall > 0 else None,
        "projected_round_s": projected, "round_budget_s": a.round_budget,
        "pass": len(errs) == 0 and len(ok) == a.concurrency and projected <= a.round_budget,
    }
    print("[wave] " + json.dumps(report))
    for v in errs[:3]:
        print("[wave] error:", v[3])
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
