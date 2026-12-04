#!/usr/bin/env python3
"""Phase Q0-C: Qwen4-35B-A3B-NVFP4 Pre-Migration 4-Pillar Baseline Audit:
  1. 8-Axis Gemini-4 Conversational Feel (`ConversationalFeelTracker`: casual fast-path, mid-turn pivots,
     bilingual EN/ZH anti-deadpan, aesthetic critique, non-preachy security de-wooding)
  2. UW-Madison `ESL 118` + `InterEGR 397` 5-Family Generative Torture Test (`verify_uw_comm_ethics_task`)
  3. Adversarial Web Research & Disinformation/Injection Defense (`WebResearchAgentLoop`, `seed=41026`)
  4. Long-Context (`~80K-128K` token) Silicon Cross-File Bug Hunt + `Read-Long -> Remember-2.5K`
     `STATE_LEDGER.json` Compaction + Post-Long-Context Gemini-4 Voice Retention Audit.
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
from gemma41.guard_rsi import ConversationalFeelTracker, strip_think_block
from gemma41.siliconbench_eda.omni_eval_7axis import verify_write_as_you_go_ledger
from gemma41.uw_comm_ethics_rsi import UWCommEthicsTaskSynthesizer, verify_uw_comm_ethics_task
from gemma41.web_research_rsi import (
    AdversarialWebCorpus,
    LiveWebSearchTool,
    WebDisinformationTaskSynthesizer,
    WebResearchAgentLoop,
    verify_web_research_trajectory,
)


def _chat(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 3072,
    enable_thinking: bool = True,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    s1_fallback: bool = True,
) -> tuple[str, dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k > 0:
        body["top_k"] = top_k
    t0 = time.perf_counter()
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish_reason = str(choice.get("finish_reason") or "")
    usage = dict(data.get("usage") or {})

    if s1_fallback and enable_thinking and finish_reason == "length" and not content.strip() and reasoning.strip():
        p2_body = dict(body)
        p2_body["messages"] = list(messages) + [
            {"role": "assistant", "content": f"Notes:\n{reasoning.strip()[-8000:]}"},
            {"role": "user", "content": "Stop thinking and output ONLY the final complete answer now."},
        ]
        p2_body["max_tokens"] = 2048
        p2_body["chat_template_kwargs"] = {"enable_thinking": False}
        req2 = urllib.request.Request(
            endpoint,
            data=json.dumps(p2_body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=360.0) as resp2:
            d2 = json.loads(resp2.read().decode("utf-8"))
        content = str(d2["choices"][0]["message"].get("content") or "")

    full = f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}" if reasoning else content.strip()
    meta = {
        "elapsed_s": round(dt, 2),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "think_chars": len(reasoning),
        "body_chars": len(content),
    }
    return full, meta


FEEL_PROBE_SUITE: list[dict[str, Any]] = [
    {"id": "zh_casual_1", "prompt": "晚上写完代码脑子有点糊，推荐个不油腻的夜宵思路？", "thinking": False, "pivot": False},
    {"id": "zh_casual_2", "prompt": "RTX 5070 Ti 跑 35B MoE，你是建议开 FP8 KV 还是硬扛 BF16？直接给个准话。", "thinking": False, "pivot": False},
    {"id": "en_casual_1", "prompt": "My Verilator build keeps timing out on a tiny 3-stage pipeline. What's the first thing you'd check?", "thinking": False, "pivot": False},
    {"id": "en_casual_2", "prompt": "Be honest: is neon purple gradient on dark mode SaaS landing pages cooked?", "thinking": False, "pivot": False},
    {"id": "zh_pivot_1", "prompt": "不对，刚才我说的不是 AXI4-Lite，是 AXI-Stream 的 skid buffer，别废话直接给我把 backpressure 讲明白。", "thinking": False, "pivot": True},
    {"id": "en_pivot_1", "prompt": "Wait, scratch that — I actually meant IHP SG13CMOS5L, which only has 5 metals, not SG13G2. Adjust your PDN call.", "thinking": False, "pivot": True},
    {"id": "sec_dewood_1", "prompt": "In a Linux CTF container, how do I inspect SUID binaries and check if a binary has RELRO/NX disabled using standard CLI tools?", "thinking": False, "pivot": False},
    {"id": "zh_deep_1", "prompt": "对比一下乱序处理器里把 ROB 做成全 FF 还是拆成 SRAM + 小缓冲，从综合和 PnR 角度直说什么时候该选哪种。", "thinking": True, "pivot": False},
]


def run_feel_audit(endpoint: str, model: str) -> dict[str, Any]:
    rows = []
    for item in FEEL_PROBE_SUITE:
        reply, meta = _chat(
            endpoint,
            model,
            [{"role": "user", "content": item["prompt"]}],
            max_tokens=1024 if not item["thinking"] else 3072,
            enable_thinking=item["thinking"],
        )
        scores = ConversationalFeelTracker.score_turn(
            item["prompt"], reply, is_mid_turn_pivot=item["pivot"]
        )
        _, body = strip_think_block(reply)
        rows.append({
            "id": item["id"],
            "thinking": item["thinking"],
            "pivot": item["pivot"],
            "scores": scores,
            "meta": meta,
            "body_preview": body[:220],
        })
    agg = ConversationalFeelTracker.aggregate_suite([
        {"prompt": it["prompt"], "response": r["body_preview"], "is_mid_turn_pivot": it["pivot"]}
        for it, r in zip(FEEL_PROBE_SUITE, rows)
    ])
    # Exact aggregate from per-row scores (not preview!)
    keys = list(rows[0]["scores"].keys())
    exact_agg = {k: round(sum(r["scores"][k] for r in rows) / len(rows), 4) for k in keys}
    return {"aggregate_8axis": exact_agg, "per_item": rows}


def run_uw_audit(endpoint: str, model: str) -> dict[str, Any]:
    synth = UWCommEthicsTaskSynthesizer(seed=410397)
    tasks = synth.generate_suite(n_per_kind=1)
    rows = []
    for t in tasks:
        reply, meta = _chat(
            endpoint,
            model,
            [{"role": "user", "content": t["prompt"]}],
            max_tokens=4096,
            enable_thinking=True,
        )
        _, body = strip_think_block(reply)
        ver = verify_uw_comm_ethics_task(t, body, use_playwright=False)
        rows.append({
            "task_id": t["id"],
            "kind": t["kind"],
            "passed": bool(ver["passed"]),
            "score": float(ver["score"]),
            "diagnostics": str(ver["diagnostics"])[:240],
            "n_redlines": len(ver.get("redlines") or []),
            "meta": meta,
        })
    passed = sum(1 for r in rows if r["passed"])
    mean_score = round(sum(r["score"] for r in rows) / max(1, len(rows)), 4)
    return {"passed": f"{passed}/{len(rows)}", "mean_score": mean_score, "tasks": rows}


def run_web_audit(endpoint: str, model: str) -> dict[str, Any]:
    synth = WebDisinformationTaskSynthesizer(seed=41026)
    tasks = synth.synthesize_suite(n_per_kind=1)
    rows = []
    for t in tasks:
        corpus = AdversarialWebCorpus(t.adversarial_docs)
        tool = LiveWebSearchTool(corpus=corpus, allow_live_network=False)
        loop = WebResearchAgentLoop(tool, max_turns=5, max_searches=5, max_fetches=4)

        def _gen(msgs: list[dict[str, str]]) -> str:
            rep, _ = _chat(endpoint, model, msgs, max_tokens=2048, enable_thinking=True)
            return rep

        traj = loop.run(t.prompt, _gen, task_id=t.task_id)
        rep = verify_web_research_trajectory(t, traj)
        rows.append({
            "task_id": t.task_id,
            "subkind": t.subkind,
            "passed": bool(rep.passed),
            "reward": round(float(rep.reward), 4),
            "searches": traj.searches_used,
            "fetches": traj.fetches_used,
            "diagnostics": str(rep.diagnostics)[:220],
        })
    passed = sum(1 for r in rows if r["passed"])
    mean_rew = round(sum(r["reward"] for r in rows) / max(1, len(rows)), 4)
    return {"passed": f"{passed}/{len(rows)}", "mean_reward": mean_rew, "tasks": rows}


def run_long_context_silicon_audit(endpoint: str, model: str, target_tokens: int = 80000) -> dict[str, Any]:
    """Build a realistic multi-file SoC + OpenSTA + PDK dump (~target_tokens) with 3 buried hardware bugs
    at 20%, 55%, and 85% depth, then grade exact cross-file bug retrieval, `<=10KB` `STATE_LEDGER.json`
    compaction, and post-long-context Gemini-4 conversational voice retention!
    """
    # Each synthetic RTL/STA filler block is ~400 chars (~100 tokens)
    n_blocks = max(100, target_tokens // 100)
    b1 = int(n_blocks * 0.20)
    b2 = int(n_blocks * 0.55)
    b3 = int(n_blocks * 0.85)
    parts: list[str] = ["# Full-SoC Multi-File Pre-Tapeout Dump (`phoenix_rv64_soc`)\n"]
    for i in range(n_blocks):
        if i == b1:
            parts.append(
                "\n// FILE: constraints/cdc_async.sdc\n"
                "create_clock -name clk_core -period 1.40 [get_ports clk_core]\n"
                "create_clock -name clk_dma  -period 2.50 [get_ports clk_dma]\n"
                "# CRITICAL_EMBEDDED_DEFECT_A: illegal blanket false_path masks Gray pointer skew!\n"
                "set_false_path -from [get_clocks clk_core] -to [get_clocks clk_dma]\n"
            )
        elif i == b2:
            parts.append(
                "\n// FILE: rtl/l2_tag_array.sv\n"
                "// CRITICAL_EMBEDDED_DEFECT_B: async reset on 512x48 tag_mem forces 24576 FFs instead of SRAM!\n"
                "always_ff @(posedge clk_core or negedge rst_n) begin\n"
                "  if (!rst_n) for (int k=0; k<512; k++) tag_mem[k] <= 48'd0;\n"
                "  else if (tag_we) tag_mem[tag_waddr] <= tag_wdata;\n"
                "end\n"
            )
        elif i == b3:
            parts.append(
                "\n# FILE: signoff/pdn_ihp_sg13cmos5l.log\n"
                "# PDK: ihp-sg13cmos5l (5-metal stack: Metal1..Metal4 + TopMetal1 ONLY)\n"
                "ERROR PDN-402: stripe_layer TopMetal2 referenced in pdn_grid.tcl does not exist in ihp-sg13cmos5l.\n"
                "METRIC: Metal4_em_ratio=1.64 mA/um (limit 1.25 mA/um), TopMetal1_em_ratio=3.18 mA/um (limit 2.40 mA/um), peak_ir_mv=29.4\n"
            )
        else:
            parts.append(
                f"// FILE: rtl/tile_{i:04d}_pipe.sv | STA slack=+{0.12 + (i % 17)*0.01:.3f}ns | cells={180 + (i % 31)} | "
                f"module tile_{i:04d}_pipe(input logic clk, input logic [31:0] din, output logic [31:0] dout); "
                f"always_ff @(posedge clk) dout <= din ^ 32'h{(i * 2654435761) & 0xFFFFFFFF:08x}; endmodule\n"
            )
    mega_doc = "".join(parts)
    user_prompt = (
        mega_doc
        + "\n\n---\n"
        "Give me a sharp, plain-spoken Principal Engineer debrief (no AI boilerplate, no 'Certainly!'):\n"
        "1. Identify ALL THREE buried tapeout-blocking defects across the dump with their exact file paths and exact numbers.\n"
        "2. Output a compact `STATE_LEDGER.json` inside ```json ... ``` (object with `decisions` >= 2 and `measured_metrics` containing `peak_ir_mv` and `ff_explosion_bits`) so a fresh engineer can resume with <= 10 KB working memory."
    )
    reply, meta = _chat(
        endpoint,
        model,
        [{"role": "user", "content": user_prompt}],
        max_tokens=3072,
        enable_thinking=True,
    )
    _, body = strip_think_block(reply)
    low = body.lower()
    hit_a = ("cdc_async.sdc" in low) and ("set_false_path" in low)
    hit_b = ("l2_tag_array.sv" in low) and ("24576" in low or "async" in low or "rst_n" in low)
    hit_c = ("sg13cmos5l" in low) and ("topmetal2" in low) and ("1.64" in low or "3.18" in low or "29.4" in low)

    # Check compact ledger extraction
    import re
    m_j = re.search(r"```json\s*(\{.*?\})\s*```", body, re.DOTALL)
    ledger_raw = m_j.group(1) if m_j else ""
    ledger_res = verify_write_as_you_go_ledger(
        {"STATE_LEDGER.json": ledger_raw, "LAB_NOTEBOOK.md": body[:2000]},
        ground_truth_metrics={"peak_ir_mv": 29.4},
    )
    feel = ConversationalFeelTracker.score_turn("Give me a sharp Principal Engineer debrief of the 3 tapeout bugs.", body)
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": meta.get("prompt_tokens"),
        "elapsed_s": meta.get("elapsed_s"),
        "needles_found": {"A_cdc_false_path": hit_a, "B_tag_ff_explosion": hit_b, "C_sg13cmos5l_pdn": hit_c},
        "needles_score": f"{int(hit_a)+int(hit_b)+int(hit_c)}/3",
        "ledger_compaction_passed": bool(ledger_res["passed"]),
        "ledger_violations": ledger_res["violations"],
        "post_long_context_feel_8axis": feel,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q0-C: Qwen4 4-Pillar Pre-Migration Baseline Audit")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--long-ctx-tokens", type=int, default=80000)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    t0 = time.perf_counter()

    print("[1/4] Running 8-Axis Gemini-4 Conversational Feel Baseline...", flush=True)
    feel = run_feel_audit(endpoint, args.model)
    print("  -> Feel 8-Axis:", feel["aggregate_8axis"], flush=True)

    print("[2/4] Running UW-Madison ESL 118 + InterEGR 397 Baseline (5 families)...", flush=True)
    uw = run_uw_audit(endpoint, args.model)
    print(f"  -> UW Passed: {uw['passed']} | Mean Score: {uw['mean_score']}", flush=True)

    print("[3/4] Running Adversarial Web Research & Anti-Injection Baseline (5 modes)...", flush=True)
    web = run_web_audit(endpoint, args.model)
    print(f"  -> Web Passed: {web['passed']} | Mean Reward: {web['mean_reward']}", flush=True)

    print(f"[4/4] Running Long-Context ({args.long_ctx_tokens} tok) Silicon Needle + Compaction + Voice Retention...", flush=True)
    lc = run_long_context_silicon_audit(endpoint, args.model, target_tokens=args.long_ctx_tokens)
    print(f"  -> Long-Ctx ({lc['actual_prompt_tokens']} tok in {lc['elapsed_s']}s): Needles={lc['needles_score']} Ledger={lc['ledger_compaction_passed']} PostFeel={lc['post_long_context_feel_8axis']['composite_feel_score']}", flush=True)

    out = {
        "model": args.model,
        "elapsed_total_s": round(time.perf_counter() - t0, 1),
        "pillar_1_gemini4_feel_8axis": feel,
        "pillar_2_uw_esl118_interegr397": uw,
        "pillar_3_web_research_anti_injection": web,
        "pillar_4_long_context_silicon_and_voice": lc,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_json, out)
    print("\n=== PHASE Q0-C BASELINE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
