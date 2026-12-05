#!/usr/bin/env python3
"""Zero-Contamination Held-Out `ESP32-S3` & Embedded MCU Benchmark Evaluator (Real GCC C11 Sandbox + Bring-Up Diagnostics)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine.qwen4_embedded_mcu_rsi import (
    ESP32_S3_HELD_OUT_EVAL_SUITE,
    evaluate_esp32_diagnostic,
    verify_embedded_c_solution,
)


def _call_chat(api_base: str, model: str, prompt: str, max_tokens: int = 4096) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a senior embedded systems and ESP32-S3 hardware/firmware engineer. Be exact, concise, and verifiable."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.15,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = obj["choices"][0]["message"]
    content = str(msg.get("content") or "")
    rc = str(msg.get("reasoning_content") or "")
    if rc and "<think>" not in content:
        return f"<think>\n{rc}\n</think>\n{content}"
    return content


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Qwen4 on held-out ESP32-S3 / MCU GCC-sandboxed suite")
    ap.add_argument("--api-base", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--tag", type=str, default="scaleup_v2_baseline")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_ESP32_MCU_EVAL.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    c_pass = c_tot = d_pass = d_tot = 0
    for item in ESP32_S3_HELD_OUT_EVAL_SUITE:
        it0 = time.perf_counter()
        reply = _call_chat(args.api_base, args.model, item["prompt"])
        if item["kind"] == "c_sandbox":
            c_tot += 1
            ver = verify_embedded_c_solution(reply, item["harness_c"])
            if ver["passed"]:
                c_pass += 1
        else:
            d_tot += 1
            ver = evaluate_esp32_diagnostic(reply, item)
            if ver["passed"]:
                d_pass += 1
        row = {
            "id": item["id"],
            "kind": item["kind"],
            "passed": bool(ver["passed"]),
            "elapsed_s": round(time.perf_counter() - it0, 2),
            "details": ver,
            "reply_chars": len(reply),
        }
        results.append(row)
        print(f"[ESP32-MCU] {item['id']} ({item['kind']}): {'PASS' if row['passed'] else 'FAIL'} ({row['elapsed_s']}s) {ver}", flush=True)

    tot_pass = c_pass + d_pass
    tot = len(ESP32_S3_HELD_OUT_EVAL_SUITE)
    report = {
        "tag": args.tag,
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "passed": tot_pass,
        "total": tot,
        "pass_rate": round(tot_pass / max(1, tot), 4),
        "c_sandbox_passed": f"{c_pass}/{c_tot}",
        "hw_fw_diagnostic_passed": f"{d_pass}/{d_tot}",
        "results": results,
    }
    atomic_write_json(args.out_json, report)
    print(f"[ESP32-MCU] TOTAL ({args.tag}): {tot_pass}/{tot} ({100*report['pass_rate']:.2f}%) | C-sandbox={c_pass}/{c_tot} | HW-FW={d_pass}/{d_tot}", flush=True)


if __name__ == "__main__":
    main()
