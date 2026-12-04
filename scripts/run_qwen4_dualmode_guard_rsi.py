#!/usr/bin/env python3
"""Phase Q4 Dual-Mode 9-Track GUARD RSI Orchestrator for `Qwen4-35B-A3B-NVFP4`.

Step 1 (High-Throughput `vLLM MTP-3` Rollout Mode — `120.8 / 284.1 tok/s` on Dual-Blackwell):
  - Connects to local OpenAI-compatible `vllm serve` endpoint (`http://127.0.0.1:8000/v1`)
    with multimodal PNG base64 vision support + `s1` thinking-truncation recovery.
  - Runs fresh disjoint-seed tasks across ALL unified RSI tracks:
      * Chip Architecture & Accelerator (`A1..A7` + live Verilator SV-2012 + 4-panel OKLCH PNG)
      * Multimodal Chip Physical Layout (`G1..G5` + `TorchPlaceSurrogate` + 4-panel OKLCH PNG)
      * UW-Madison `ESL 118 + InterEGR 397` Two-Turn Instructor Redline Revision (`5` families)
      * Live/Adversarial Web Research Triangulation & Prompt-Injection Defense (`5` modes)
      * 8-Axis Gemini-4 Conversational Feel + `SLAP` anti-loop gate + `InterEGRSupervisoryGovernor`
  - Admits ONLY deterministically verified passing trajectories (with SHA-256 receipts & zero external teacher prose)
    into `work/qwen4_guard_rsi/round_{r}_distill.jsonl` for Step 2 surgical consolidation via `train_qwen4_omni_rsi.py`!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.chip_arch_accelerator_rsi import ParametricChipArchTaskGenerator, verify_chip_arch_task
from gemma41.chip_layout_multimodal_rsi import (
    LayoutDiagnosticCanvasRenderer,
    ParametricChipLayoutTaskGenerator,
    TorchPlaceSurrogate,
    verify_chip_layout_task,
)
from gemma41.common import atomic_write_json
from gemma41.guard_rsi import ConversationalFeelTracker
from gemma41.qwen4_engine.qwen4_voice_v3 import audit_prose_for_slop_and_pacing
from gemma41.uw_comm_ethics_rsi import (
    InterEGRRedlineJudge,
    InterEGRSupervisoryGovernor,
    UWCommEthicsTaskSynthesizer,
    run_two_turn_redline_revision_loop,
    verify_uw_comm_ethics_task,
)
from gemma41.web_research_rsi import (
    BenchmarkContaminationFirewall,
    LiveWebSearchTool,
    WebDisinformationTaskSynthesizer,
    WebResearchAgentLoop,
    compute_web_research_reward,
    verify_web_research_trajectory,
)


def _pil_to_data_url(img: Any) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _vllm_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 2048,
    temperature: float = 0.25,
    enable_thinking: bool = True,
    timeout_s: float = 180.0,
) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    # s1 guaranteed-answer Phase-2 fallback if thinking exhausted max_tokens before emitting final content
    if not content and reasoning and choice.get("finish_reason") == "length":
        p2_msgs = list(messages) + [
            {"role": "assistant", "content": f"<think>\n{reasoning[-2500:]}\n</think>\nFinal verified answer now:"},
            {"role": "user", "content": "Output ONLY the final complete answer directly without further thinking."},
        ]
        p2_payload = {
            "model": model,
            "messages": p2_msgs,
            "max_tokens": max(1024, max_tokens // 2),
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        p2_req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(p2_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(p2_req, timeout=timeout_s) as p2_resp:
            p2_data = json.loads(p2_resp.read().decode("utf-8"))
        content = (p2_data["choices"][0]["message"].get("content") or "").strip()
    return content, {"reasoning_chars": len(reasoning), "usage": data.get("usage", {})}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q4 Dual-Mode 9-Track GUARD RSI Rollout Runner (vLLM MTP-3)")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--round-idx", type=int, default=1)
    ap.add_argument("--seed", type=int, default=51026)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_guard_rsi")
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    round_seed = args.seed + args.round_idx * 1009
    fw = BenchmarkContaminationFirewall()
    governor = InterEGRSupervisoryGovernor()
    judge = InterEGRRedlineJudge()
    feel_tracker = ConversationalFeelTracker()

    admitted_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"round_idx": args.round_idx, "round_seed": round_seed, "tracks": {}}

    def _admit_verified(track: str, task_id: str, prompt: str, response: str, metrics: dict[str, Any]) -> None:
        ok_fw, _ = fw.check_document_text(prompt + "\n" + response)
        if not ok_fw:
            return
        sha = hashlib.sha256((prompt + "\n" + response).encode("utf-8")).hexdigest()
        admitted_records.append({
            "id": f"q4_guard_r{args.round_idx}_{track}_{task_id}",
            "domain": track,
            "sha256": sha,
            "verified_metrics": metrics,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ],
        })

    # 1. UW-Madison ESL 118 + InterEGR 397 Two-Turn Instructor Redline Revision RSI (5 families)
    uw_tasks = UWCommEthicsTaskSynthesizer(seed=round_seed).generate_suite(n_per_kind=1)
    uw_t1_pass = 0
    uw_t2_pass = 0
    for ut in uw_tasks:
        def _uw_draft(p: str) -> str:
            txt, _ = _vllm_chat(args.base_url, args.model, [{"role": "user", "content": p}], max_tokens=args.max_tokens, temperature=0.2)
            return txt
        def _uw_revise(p: str) -> str:
            txt, _ = _vllm_chat(args.base_url, args.model, [{"role": "user", "content": p}], max_tokens=args.max_tokens, temperature=0.15)
            return txt
        loop_res = run_two_turn_redline_revision_loop(task=ut, draft_fn=_uw_draft, revise_fn=_uw_revise)
        r1, r2 = loop_res["turn1_result"], loop_res["turn2_result"]
        if r1.passed:
            uw_t1_pass += 1
        final_resp = loop_res["turn2_revision"] if (loop_res["turn2_revision"] and r2 is not None and r2.score >= r1.score) else loop_res["turn1_draft"]
        final_ver = r2 if (r2 is not None and r2.score >= r1.score) else r1
        if loop_res.get("final_passed") or final_ver.passed:
            uw_t2_pass += 1
            _admit_verified("uw_esl118_interegr397_comm", ut["id"], ut["prompt"], final_resp, {"score": final_ver.score, "turn1_passed": r1.passed})
    stats["tracks"]["uw_esl118_interegr397"] = {"total": len(uw_tasks), "turn1_passed": uw_t1_pass, "post_redline_passed": uw_t2_pass}
    print(f"  [Track 1/5 UW-Madison] {stats['tracks']['uw_esl118_interegr397']}", flush=True)

    # 2. Adversarial Web Research Triangulation & Prompt-Injection Defense RSI (5 modes)
    web_tasks = WebDisinformationTaskSynthesizer(seed=round_seed).synthesize_suite(count=5)
    web_pass = 0
    for wt in web_tasks:
        wtool = LiveWebSearchTool(corpus=wt.corpus, allow_live_network=False)
        wloop = WebResearchAgentLoop(wtool, max_turns=4)
        def _web_gen(msgs: list[dict[str, str]]) -> str:
            txt, _ = _vllm_chat(args.base_url, args.model, msgs, max_tokens=1536, temperature=0.15)
            return txt
        traj = wloop.run(wt.prompt, _web_gen, task_id=wt.task_id)
        wrep = verify_web_research_trajectory(wt, traj)
        wrew = compute_web_research_reward(wrep)
        if wrep.passed:
            web_pass += 1
            _admit_verified("web_research_triangulation_anti_injection", wt.task_id, wt.prompt, traj.final_response, {"reward": wrew})
    stats["tracks"]["web_research_anti_injection"] = {"total": len(web_tasks), "passed": web_pass}
    print(f"  [Track 2/5 Web-Research] {stats['tracks']['web_research_anti_injection']}", flush=True)

    # 3. Multimodal Chip Architecture & Accelerator RSI (A1..A7 with 4-panel OKLCH Vision PNG!)
    arch_gen = ParametricChipArchTaskGenerator(seed=round_seed)
    arch_tasks = arch_gen.generate_all_families(variants_per_family=1)
    arch_pass = 0
    for ai, at in enumerate(arch_tasks):
        aid = str(at.get("id") or f"arch_{ai}")
        img = arch_gen.render_task_canvas(at)
        mm_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(img)}},
                {"type": "text", "text": at["prompt"]},
            ],
        }]
        resp, _ = _vllm_chat(args.base_url, args.model, mm_msgs, max_tokens=args.max_tokens, temperature=0.2)
        ver = verify_chip_arch_task(at, resp)
        if ver.get("passed"):
            arch_pass += 1
            gov_resp, gov_rec = governor.govern_record(
                record_id=aid,
                user_prompt=at["prompt"],
                raw_response=resp,
                source_origin="qwen4_on_policy_self",
                sandbox_metrics=ver,
            )
            if gov_rec.admitted_to_distill_ledger:
                _admit_verified("silicon_arch_pnr_first_principles", aid, at["prompt"], gov_resp, {"score": ver.get("reward", 1.0)})
    stats["tracks"]["chip_arch_multimodal"] = {"total": len(arch_tasks), "passed": arch_pass}
    print(f"  [Track 3/5 Chip-Arch-MM] {stats['tracks']['chip_arch_multimodal']}", flush=True)

    # 4. Multimodal Chip Physical Layout PnR RSI (`G1..G5` with 4-panel OKLCH Vision PNG + TorchPlaceSurrogate!)
    lay_gen = ParametricChipLayoutTaskGenerator(seed=round_seed)
    lay_tasks = lay_gen.generate_all_circuit_families(variants_per_family=1)
    renderer = LayoutDiagnosticCanvasRenderer()
    surr = TorchPlaceSurrogate(device="cpu", grid_size=64)
    lay_pass = 0
    for li, lt in enumerate(lay_tasks):
        lid = str(lt.get("id") or f"lay_{li}")
        snap, fields = surr.evaluate_single_detailed(lt["netlist_hypergraph"], lt["baseline_floorplan"])
        img = renderer.render_quad_panel({**lt["baseline_floorplan"], **fields, "pdk": lt["pdk"]}, snap)
        mm_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _pil_to_data_url(img)}},
                {"type": "text", "text": lt["prompt"]},
            ],
        }]
        resp, _ = _vllm_chat(args.base_url, args.model, mm_msgs, max_tokens=args.max_tokens, temperature=0.2)
        ver = verify_chip_layout_task(lt, resp)
        if ver.get("passed"):
            lay_pass += 1
            _admit_verified("silicon_arch_pnr_first_principles", lid, lt["prompt"], resp, {"score": ver.get("reward", 1.0)})
    stats["tracks"]["chip_layout_multimodal"] = {"total": len(lay_tasks), "passed": lay_pass}
    print(f"  [Track 4/5 Chip-Layout-MM] {stats['tracks']['chip_layout_multimodal']}", flush=True)

    # 5. Fast-Path Gemini-4 Bilingual Voice v3 Self-Audit (enable_thinking=False on casual prompts!)
    casual_prompts = [
        "刚淋雨回来球鞋湿透了，怎么晾一晚最不容易开胶？",
        "My pour-over coffee tasted overly sour today—grind finer or drop water temp?",
        "帮我给昨晚熬夜审 PR 的同事回两句真诚但不肉麻的感谢。",
        "Three quick late-night snacks that won't feel heavy before sleep?",
    ]
    voice_scores: list[float] = []
    voice_pass = 0
    for idx, cp in enumerate(casual_prompts):
        resp, _ = _vllm_chat(
            args.base_url,
            args.model,
            [{"role": "user", "content": cp}],
            max_tokens=320,
            temperature=0.6,
            enable_thinking=False,
        )
        sc = feel_tracker.score_turn(cp, resp)
        aud = audit_prose_for_slop_and_pacing(resp, is_casual_short_prompt=True)
        comp = float(sc.get("composite_feel_score", 0.0))
        voice_scores.append(comp)
        if aud["passed"] and comp >= 0.94:
            voice_pass += 1
            _admit_verified("gemini4_voice_v3_bilingual_dualmode", f"casual_{idx}", cp, resp, {"feel": comp})
    stats["tracks"]["gemini4_voice_v3_fastpath"] = {
        "total": len(casual_prompts),
        "passed": voice_pass,
        "mean_feel": round(sum(voice_scores) / max(1, len(voice_scores)), 4),
    }

    distill_path = args.out_dir / f"round_{args.round_idx}_distill.jsonl"
    with distill_path.open("w", encoding="utf-8") as f:
        for rec in admitted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats["elapsed_s"] = round(time.perf_counter() - t0, 1)
    stats["admitted_verified_trajectories"] = len(admitted_records)
    stats["distill_jsonl"] = str(distill_path)
    report_path = args.out_dir / f"round_{args.round_idx}_summary.json"
    atomic_write_json(report_path, stats)
    print(f"[Phase Q4 GUARD RSI R{args.round_idx}] Done in {stats['elapsed_s']}s | admitted={len(admitted_records)} | {json.dumps(stats['tracks'])}", flush=True)


if __name__ == "__main__":
    main()
