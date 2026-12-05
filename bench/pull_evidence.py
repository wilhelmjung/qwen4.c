#!/usr/bin/env python3
"""Pull rsi-eval run archives (result/manifest/per-round summaries) to the local evidence dir.

Runs on the A800 host inside the rsi-eval container (files are owned by uid 18083):

  docker exec rsi-eval python3 /app/pull_evidence.py <run_id> [<run_id> ...]

Prints a JSON map {relative_path: sha256} for the pulled files; the caller tars
/root/rsi-eval/state/runs/<run_id>/ and copies it back.
"""
import hashlib
import json
import os
import shutil
import sys

KEEP = ("result.json", "manifest.json", "measurement.json", "progress.json", "runner.log",
        "report.md", "questions.jsonl")
KEEP_DIR_SUFFIX = ("benchmark_summary.json", "benchmark_percentile.json",
                   "workload_throughput.json", "command.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(run_ids):
    out = {}
    for run in run_ids:
        src = f"/state/runs/{run}"
        dst = f"/tmp/evidence/{run}"
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst, exist_ok=True)
        for root, _, files in os.walk(src):
            rel = os.path.relpath(root, src)
            for name in files:
                keep = name in KEEP or name.endswith(KEEP_DIR_SUFFIX)
                if not keep:
                    continue
                s = os.path.join(root, name)
                d = os.path.join(dst, rel, name) if rel != "." else os.path.join(dst, name)
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s, d)
                out[os.path.relpath(d, "/tmp/evidence")] = sha(s)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
