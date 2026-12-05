#!/usr/bin/env python3
"""rsi-eval MCP 客户端：提交 / 查询评测。在 rsi-eval 容器内运行。

  python3 rsi_eval_client.py submit <base_url> <template> <commit> <idem_key> [baseline_run_id]
  python3 rsi_eval_client.py status <run_id>
  python3 rsi_eval_client.py result <run_id>      # metrics + validity + details
"""
import asyncio
import json
import sys

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

END = {"succeeded", "failed", "cancelled", "interrupted"}


async def call(session, name, args):
    r = await session.call_tool(name, args)
    if r.isError:
        raise RuntimeError(r.content[0].text if r.content else r)
    return r.structuredContent


async def main(argv):
    token = open("/app/token").read().strip()
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(headers=headers, trust_env=False) as http:
        async with streamable_http_client("http://127.0.0.1:18083/mcp", http_client=http) as (rw, ww, _):
            async with ClientSession(rw, ww) as s:
                await s.initialize()
                cmd = argv[0]
                if cmd == "submit":
                    base, template, commit, key = argv[1:5]
                    req = {"base_url": base, "template": template, "candidate_commit": commit,
                           "idempotency_key": key}
                    if len(argv) > 5:
                        req["baseline_run_id"] = argv[5]
                    out = await call(s, "eval_submit", req)
                    print("SUBMIT:", json.dumps(out, ensure_ascii=False))
                elif cmd == "status":
                    out = await call(s, "eval_status", {"run_id": argv[1]})
                    print("STATUS:", out.get("state"), out.get("phase"), out.get("completed"), "/", out.get("planned"),
                          "drain=", out.get("drain"), "err=", out.get("error"))
                    return 0 if out.get("state") in END else 3
                elif cmd == "result":
                    out = await call(s, "eval_get_result", {"run_id": argv[1]})
                    print("RUN:", argv[1], "validity=", out.get("measurement_validity"), "error=", out.get("error"))
                    print("METRICS:", json.dumps(out.get("metrics"), ensure_ascii=False))
                    print("COMPARISON:", json.dumps(out.get("comparison"), ensure_ascii=False)[:800])
                    d = out.get("details") or {}
                    print("DETAILS:", json.dumps({k: (v if not isinstance(v, list) or len(v) < 30 else f"list[{len(v)}]") for k, v in d.items()}, ensure_ascii=False)[:600])
                elif cmd == "wait":
                    run = argv[1]
                    while True:
                        out = await call(s, "eval_status", {"run_id": run})
                        st = out.get("state")
                        print("STATUS:", st, out.get("phase"), out.get("completed"), "/", out.get("planned"),
                              "drain=", out.get("drain"), "err=", out.get("error"), flush=True)
                        if st in END:
                            return 0
                        await asyncio.sleep(60)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
