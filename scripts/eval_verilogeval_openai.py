#!/usr/bin/env python3
"""Concurrent Official NVlabs/verilog-eval v2 (`Spec-to-RTL`, N=156) Evaluator for OpenAI/vLLM Servers
(e.g. `Qwen4-35B-A3B-NVFP4` served via `vllm serve` on Dual-Blackwell SM120).
Uses the exact same `iverilog -g2012` + `vvp` NVlabs RefModule verifier as `official_upstream_benchmarks.py`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.official_upstream_benchmarks import (
    evaluate_verilogeval_v2_item,
    load_official_verilogeval_v2_tasks,
)


def _call_chat(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    enable_thinking: bool,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k > 0:
        body["top_k"] = top_k
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if reasoning and "<think>" not in content:
        return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
    return content.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--model-label", type=str, required=True)
    ap.add_argument("--repo-dir", type=Path, default=REPO_ROOT / "work" / "upstream_benchmarks" / "verilog-eval")
    ap.add_argument("--eda-bin-dir", type=Path, default=REPO_ROOT / "work" / "tools" / "eda-env" / "bin")
    ap.add_argument("--max-items", type=int, default=156)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    tasks = load_official_verilogeval_v2_tasks(args.repo_dir, max_items=args.max_items, seed=41026)

    done: dict[str, dict[str, Any]] = {}
    if args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        done = dict(prev.get("per_item") or {})

    pending = [t for t in tasks if t["id"] not in done]
    t0 = time.perf_counter()

    def _run_one(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        prompt = task["prompt"] + "\n\nProvide the complete synthesizable Verilog/SystemVerilog `TopModule` inside a ```systemverilog code block."
        try:
            reply = _call_chat(
                endpoint,
                args.model,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                enable_thinking=not args.no_thinking,
            )
            res = evaluate_verilogeval_v2_item(task, reply, eda_bin_dir=args.eda_bin_dir)
            res["reply_chars"] = len(reply)
            return task["id"], res
        except Exception as exc:
            return task["id"], {"passed": False, "reason": f"api_err:{exc}"}

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_run_one, t) for t in pending]
        for fut in as_completed(futs):
            tid, res = fut.result()
            done[tid] = res
            passed_cnt = sum(1 for v in done.values() if v.get("passed"))
            ev_cnt = len(done)
            if ev_cnt % 8 == 0 or ev_cnt == len(tasks):
                print(
                    f"[VerilogEval v2 | {args.model_label}] {ev_cnt:3d}/{len(tasks)} | pass@1 = {100.0*passed_cnt/ev_cnt:.2f}% ({passed_cnt}/{ev_cnt}) | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
                atomic_write_json(
                    args.out_json,
                    {
                        "model_label": args.model_label,
                        "model": args.model,
                        "evaluated": ev_cnt,
                        "passed": passed_cnt,
                        "pass_at_1": round(passed_cnt / max(1, ev_cnt), 4),
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        "per_item": done,
                    },
                )

    passed_cnt = sum(1 for v in done.values() if v.get("passed"))
    ev_cnt = len(done)
    final_obj = {
        "model_label": args.model_label,
        "model": args.model,
        "evaluated": ev_cnt,
        "passed": passed_cnt,
        "pass_at_1": round(passed_cnt / max(1, ev_cnt), 4),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "per_item": done,
    }
    atomic_write_json(args.out_json, final_obj)
    print(f"\n=== FINAL OFFICIAL VERILOGEVAL V2 ({args.model_label}) ===\n  pass@1 = {final_obj['pass_at_1']*100:.2f}% ({passed_cnt}/{ev_cnt}) in {final_obj['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
