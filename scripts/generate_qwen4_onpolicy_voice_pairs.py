#!/usr/bin/env python3
"""100% On-Policy Qwen4 Self-Contrastive Gemini-4 Voice v3 Pair Generator (ZERO External Teacher Prose!).

Connects to local `vllm serve` (`Qwen4-35B-A3B-NVFP4` at `120.8 / 284.1 tok/s`), samples multiple on-policy
completions per bilingual prompt (fast zero-`<think>` warm peer vs default verbose/templated rollout), scores
every candidate with deterministic 8-axis `ConversationalFeelTracker` + `audit_prose_for_slop_and_pacing`,
and saves high-margin `(chosen, rejected)` pairs for Stage-2 `ORPO + FTPO + SLAP`!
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

from gemma41.guard_rsi import ConversationalFeelTracker
from gemma41.qwen4_engine.qwen4_voice_v3 import audit_prose_for_slop_and_pacing

BILINGUAL_VOICE_PROMPTS: list[tuple[str, bool]] = [
    ("刚淋雨走回来，球鞋湿透了，怎么晾一晚上最不容易开胶？", True),
    ("手冲咖啡今天喝着特别酸，是该磨细一点还是把水温调低？", True),
    ("帮我给熬夜审 PR 的同事回两句真诚但别太肉麻的感谢。", True),
    ("周末想看本节奏利落、世界观扎实、别太矫情的科幻小说，有推荐吗？", True),
    ("写代码写到一半脑子完全糊了，硬撑还是先歇会儿？", True),
    ("晚上 11 点饿得睡不着，冰箱里只有鸡蛋、牛奶和燕麦，怎么弄最快最不撑？", True),
    ("刚买的新机械键盘轴体声音太吵，办公室怕打扰同事，最省事的降噪办法是什么？", True),
    ("健身完第二天腿酸得下不了楼梯，今天还该继续练还是歇着？", True),
    ("家里路由器隔了一堵承重墙 5G 信号掉一半，换 Mesh 还是拉根明线？", True),
    ("煮面条总是糊成一坨，核心就差哪一步？", True),
    ("What are three quick late-night snacks that won't sit like a brick before bed?", True),
    ("Two monitors on a shallow desk—what actually frees up space without buying a new desk?", True),
    ("Kyoto in late autumn vs early spring—honest take if I hate shoulder-to-shoulder crowds?", True),
    ("Why does airplane cabin air dry out my throat so fast on a four-hour flight?", True),
    ("My sourdough came out super dense and gummy inside even though the crust looked great—fastest diagnosis?", True),
    ("Best low-effort way to clean a burnt stainless steel pan without scratching it up?", True),
    ("I'm stuck debugging a race condition at 1am—push through or sleep on it?", True),
    ("Give me a plain two-sentence Slack update telling my team a build broke and I'm reverting it now.", True),
    ("调试 OoO 处理器 PnR 后 FF 暴涨，最先该查哪两件事？", False),
    ("RTX 5070 Ti 16GB 和 RTX PRO 4000 24GB 组双卡跑 35B MoE，算力和显存怎么分最合理？", False),
    ("Explain why async reset on a 64KB tag array explodes flip-flop count in synthesis, in one short plain paragraph.", False),
    ("When is a 4-bit NVFP4 QAT run actually worth it over simple PTQ calibration?", False),
]


def _call_qwen4(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data["choices"][0]["message"].get("content") or "").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest 100% Qwen4 on-policy self-contrastive Gemini-4 Voice v3 pairs")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_v2_super_shards" / "voice_v3_orpo_pairs.jsonl")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tracker = ConversationalFeelTracker()
    harvested: list[dict[str, Any]] = []

    peer_sys = (
        "Reply like a sharp, warm, down-to-earth friend or senior teammate. "
        "Match length strictly to the question: 2 to 4 crisp sentences for casual questions, zero bullet lists, "
        "zero robotic openers ('Great question', 'Certainly', '好的没问题', '总而言之'), concrete grounded advice."
    )
    for idx, (prompt, is_casual) in enumerate(BILINGUAL_VOICE_PROMPTS):
        try:
            # Candidate A: Qwen4's own crisp zero-<think> peer rollout
            cand_a = _call_qwen4(
                args.base_url,
                args.model,
                [{"role": "system", "content": peer_sys}, {"role": "user", "content": prompt}],
                temperature=0.65,
                max_tokens=220 if is_casual else 360,
                enable_thinking=False,
            )
            # Candidate B: Qwen4's unguided baseline rollout (often over-bulleted / over-long)
            cand_b = _call_qwen4(
                args.base_url,
                args.model,
                [{"role": "user", "content": prompt}],
                temperature=0.35,
                max_tokens=512,
                enable_thinking=False,
            )
        except Exception as exc:
            print(f"  [Skip] prompt {idx}: {exc}", flush=True)
            continue

        sc_a = tracker.score_turn(prompt, cand_a)
        sc_b = tracker.score_turn(prompt, cand_b)
        aud_a = audit_prose_for_slop_and_pacing(cand_a, is_casual_short_prompt=is_casual)
        fa, fb = float(sc_a.get("composite_feel_score", 0.0)), float(sc_b.get("composite_feel_score", 0.0))
        if aud_a["passed"] and fa >= 0.94 and (fa - fb >= 0.03 or len(cand_b) > len(cand_a) * 1.4):
            harvested.append({
                "id": f"q4_onpolicy_voice_{idx:03d}",
                "source": "qwen4_100pct_on_policy_self_contrastive",
                "prompt": prompt,
                "chosen": cand_a,
                "rejected": cand_b,
                "chosen_feel": round(fa, 4),
                "rejected_feel": round(fb, 4),
                "is_casual_short_prompt": is_casual,
            })

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"
    with args.out_jsonl.open(mode, encoding="utf-8") as f:
        for row in harvested:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[OnPolicy-VoiceV3] Harvested {len(harvested)}/{len(BILINGUAL_VOICE_PROMPTS)} Qwen4 self-contrastive pairs in {time.perf_counter()-t0:.1f}s -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
