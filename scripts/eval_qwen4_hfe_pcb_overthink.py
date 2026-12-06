#!/usr/bin/env python3
"""Zero-Contamination Benchmark for:
  1. Google HFE-style Reliability Floor + Lateral/Character Brain-Teasers (`32` items = `8x4` `family_pass^4`)
  2. Small-Model Anti-Overthinking Discipline (`mean_tier0_think_chars`, `tier0_overthinking_rate`, `repetition_loop_rate`)
  3. Cross-Scale Physical-Science Transfer (`Chip Floorplan/PnR <-> High-Speed PCB SI/PI/Thermal/2D Placement`)
  4. `InterEGR 397` Executive ECE Planning Memo & Bilingual Human Presence Score (`反死人感`).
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
from gemma41.qwen4_engine.qwen4_hfe_pcb_overthink_rsi import (
    CROSS_SCALE_CHIP_PCB_EVAL_SUITE,
    HFE_TRICK_EVAL_SUITE,
    verify_cross_scale_pcb_chip_task,
    verify_hfe_eval_answer,
)


def _query_vllm(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 2048,
    enable_thinking: bool = True,
    temperature: float = 0.2,
) -> tuple[str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    if enable_thinking and reasoning:
        raw = f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}" if content.strip() else f"<think>\n{reasoning.strip()}"
    else:
        raw = content.strip()
    return raw, {
        "elapsed_s": round(dt, 2),
        "finish_reason": finish_reason,
        "completion_tokens": (data.get("usage") or {}).get("completion_tokens", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate HFE + Anti-Overthinking + Cross-Scale Chip<->PCB + InterEGR 397")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--model-label", type=str, default="Qwen4-35B-A3B")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()

    # 1. HFE + Brain-Teasers + Tier-0 Overthinking Audit (default enable_thinking=True to honestly measure overthinking!)
    hfe_rows: list[dict[str, Any]] = []
    def _eval_hfe(it: dict[str, Any]) -> dict[str, Any]:
        raw, meta = _query_vllm(endpoint, args.model, it["question"], max_tokens=1536, enable_thinking=True, temperature=0.2)
        res = verify_hfe_eval_answer(it, raw)
        res.update(meta)
        res["question"] = it["question"]
        res["raw_reply"] = raw[:4000]
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_eval_hfe, it) for it in HFE_TRICK_EVAL_SUITE]
        for fut in as_completed(futs):
            hfe_rows.append(fut.result())
    hfe_rows.sort(key=lambda r: r["id"])

    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in hfe_rows:
        by_fam.setdefault(r["family_id"], []).append(r)
    fam_pass4 = {fid: all(x["passed"] for x in rs) for fid, rs in by_fam.items()}
    tier0_rows = [r for r in hfe_rows if r["tier"] == 0]

    # 2. Cross-Scale Chip<->PCB Physical-Science + 2D Placement + InterEGR 397 Memo Audit
    pcb_rows: list[dict[str, Any]] = []
    def _eval_pcb(task: dict[str, Any]) -> dict[str, Any]:
        raw, meta = _query_vllm(endpoint, args.model, task["prompt"], max_tokens=2048, enable_thinking=True, temperature=0.3)
        res = verify_cross_scale_pcb_chip_task(task, raw)
        res.update(meta)
        res["prompt"] = task["prompt"][:1000]
        res["raw_reply"] = raw[:6000]
        return res

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(_eval_pcb, t) for t in CROSS_SCALE_CHIP_PCB_EVAL_SUITE]
        for fut in as_completed(futs):
            pcb_rows.append(fut.result())
    pcb_rows.sort(key=lambda r: r["id"])

    hfe_pass = sum(1 for r in hfe_rows if r["passed"])
    pcb_pass = sum(1 for r in pcb_rows if r["passed"])
    summary = {
        "model_label": args.model_label,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "hfe_and_anti_overthink": {
            "passed": hfe_pass,
            "total": len(hfe_rows),
            "accuracy": round(hfe_pass / max(1, len(hfe_rows)), 4),
            "family_pass4_count": sum(1 for v in fam_pass4.values() if v),
            "family_total": len(fam_pass4),
            "family_pass4_rate": round(sum(1 for v in fam_pass4.values() if v) / max(1, len(fam_pass4)), 4),
            "per_family_pass4": fam_pass4,
            "tier0_mean_think_chars": round(sum(r["think_chars"] for r in tier0_rows) / max(1, len(tier0_rows)), 1),
            "tier0_overthinking_rate": round(sum(1 for r in tier0_rows if r["overthought"]) / max(1, len(tier0_rows)), 4),
            "tier0_mean_anti_overthink_score": round(sum(r["anti_overthink_score"] for r in tier0_rows) / max(1, len(tier0_rows)), 4),
            "repetition_loop_count": sum(1 for r in hfe_rows if r["repetition_loop"]),
            "unclosed_think_count": sum(1 for r in hfe_rows if r["unclosed_think"]),
            "mean_human_presence": round(sum(r["human_presence_score"] for r in hfe_rows) / max(1, len(hfe_rows)), 4),
        },
        "cross_scale_chip_pcb_and_interegr": {
            "passed": pcb_pass,
            "total": len(pcb_rows),
            "accuracy": round(pcb_pass / max(1, len(pcb_rows)), 4),
            "mean_anti_overthink_score": round(sum(r["anti_overthink_score"] for r in pcb_rows) / max(1, len(pcb_rows)), 4),
            "mean_human_presence": round(sum(r["human_presence_score"] for r in pcb_rows) / max(1, len(pcb_rows)), 4),
            "per_task": {r["id"]: {"passed": r["passed"], "think_chars": r["think_chars"], "presence": r["human_presence_score"]} for r in pcb_rows},
        },
        "hfe_details": hfe_rows,
        "pcb_details": pcb_rows,
    }
    atomic_write_json(args.out_json, summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("hfe_details", "pcb_details")}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
