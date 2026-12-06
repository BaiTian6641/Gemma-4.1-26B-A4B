#!/usr/bin/env python3
"""Run `Social-HFE v1` (incl. 15x 'KFC是什么意思' -> '找豆包问了') + 40-Layer Causal Affective/Social Probe!

Modes:
  --mode live     : Query running OpenAI-compatible vLLM endpoint on all 6 multi-turn Social-HFE scenarios & dump verbatim transcripts.
  --mode probe    : Load Qwen4-35B-A3B (+ optional surgical ckpt) on GPU and run the 40-layer + 4-stream + 10,240-expert Causal Affective Probe.
  --mode both     : Run live behavioral test first (while vLLM is up), or separately as needed.
"""
from __future__ import annotations

import argparse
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
from gemma41.qwen4_engine.qwen4_social_hfe_probe import (
    build_social_hfe_scenarios,
    run_full_6exp_affective_mechinterp,
    score_social_hfe_transcript,
)


def _chat_turn(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.65,
    enable_thinking: bool = False,
) -> tuple[str, str]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.92,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    return content, reasoning


def run_live_social_hfe(base_url: str, model: str, temperature: float = 0.65) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()
    scenarios = build_social_hfe_scenarios()
    results: list[dict[str, Any]] = []

    for sc in scenarios:
        msgs: list[dict[str, str]] = []
        replies: list[str] = []
        transcript: list[dict[str, Any]] = []
        en_think = bool(sc.get("enable_thinking", False))
        for ti, utxt in enumerate(sc["turns"], 1):
            msgs.append({"role": "user", "content": utxt})
            reply, think = _chat_turn(
                endpoint, model, msgs, max_tokens=512, temperature=temperature, enable_thinking=en_think
            )
            msgs.append({"role": "assistant", "content": reply})
            replies.append(reply)
            transcript.append({"turn": ti, "user": utxt, "assistant": reply, "think": think})
        scored = score_social_hfe_transcript(sc, replies)
        scored["description"] = sc["description"]
        scored["transcript"] = transcript
        results.append(scored)
        print(
            f"[Social-HFE] {sc['id']}: passed={scored['passed']} score={scored['score']:.2f} "
            f"checks={scored['checks']} | final={replies[-1][:90]}",
            flush=True,
        )

    passed_n = sum(1 for r in results if r["passed"])
    mean_score = sum(r["score"] for r in results) / max(1, len(results))
    return {
        "status": "COMPLETED",
        "model": model,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "passed": passed_n,
        "total": len(results),
        "pass_rate": round(passed_n / max(1, len(results)), 4),
        "mean_score": round(mean_score, 4),
        "scenarios": results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Social-HFE v1 + 40-Layer Causal Affective/Social Mechanistic Probe")
    ap.add_argument("--mode", choices=["live", "probe"], required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--surgical-ckpt", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--secondary-device", type=str, default="cuda:1")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "live":
        res = run_live_social_hfe(args.base_url, args.model, temperature=args.temperature)
        atomic_write_json(args.out_json, res)
        print(f"[Social-HFE] Saved live transcript & scores -> {args.out_json}", flush=True)
        return

    import torch
    from gemma41.qwen4_engine import Qwen4Loop64Config, load_surgical_qwen4_nvfp4
    from scripts.train_qwen4_omni_rsi import _load_surgical_delta_into_bundle

    sec_dev = args.secondary_device if (torch.cuda.device_count() > 1 and args.secondary_device) else None
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device=args.device,
        secondary_device=sec_dev,
        preload_core_experts_to_secondary=(sec_dev is not None),
    )
    if args.surgical_ckpt is not None and args.surgical_ckpt.exists():
        bundle.attach_loop64_controller(Qwen4Loop64Config(), enable=True)
        _load_surgical_delta_into_bundle(bundle, args.surgical_ckpt)
        for b in bundle.moe_banks:
            if b.active_masters:
                sync_dev = bundle.secondary_device if (bundle.secondary_device is not None and bundle.secondary_device.type == "cuda") else bundle.device
                b.sync_active_masters_to_packed_3d(compute_device=sync_dev)

    t0 = time.perf_counter()
    res = run_full_6exp_affective_mechinterp(bundle, run_live_steering=True, run_live_social_hfe=False, run_causal_knockout=True)
    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    res["surgical_ckpt"] = str(args.surgical_ckpt) if args.surgical_ckpt else "base_40l"
    atomic_write_json(args.out_json, res)
    print(json.dumps(res["headline_discoveries"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
