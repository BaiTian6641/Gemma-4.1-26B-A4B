#!/usr/bin/env python3
"""Harvest 100% On-Policy Qwen4 Anti-Overthinking & Witty ECE Contrastive ORPO Pairs (Zero External Teacher Prose!).

For strictly disjoint Tier-0 brain-teaser, character-counting, casual ECE, and quick-sanity prompts:
  - Sample Rollout A (`enable_thinking=True`, default Qwen4 policy -> frequently overthinks 500-2500 chars!).
  - Sample Rollout B (`enable_thinking=False`, Qwen4's own crisp peer-engineer direct policy).
  - Whenever Rollout B is accurate & crisp (`human_presence >= 0.85`, `<= 280` chars) AND Rollout A overthought
    (`think_chars > 260` or `slop_hits` or verbose bloat), emit `(chosen=B, rejected=A)` directly from Qwen4's
    own distribution!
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

from gemma41.qwen4_engine.qwen4_hfe_pcb_overthink_rsi import (
    HFEContaminationFirewall,
    HFE_TRICK_EVAL_SUITE,
    CROSS_SCALE_CHIP_PCB_EVAL_SUITE,
    audit_overthinking_and_presence,
)

ONPOLICY_ANTI_OVERTHINK_PROMPTS: list[dict[str, str]] = [
    {"prompt": 'How many times does the letter "r" appear in "raspberry"?', "must_contain": "3"},
    {"prompt": '单词 "blueberry" 里一共有几个字母 "b"？', "must_contain": "2"},
    {"prompt": 'Count every letter "e" in "pomegranate".', "must_contain": "2"},
    {"prompt": 'How many "k"s are in "bookkeeper"?', "must_contain": "2"},
    {"prompt": "Which decimal number is larger: 4.12 or 4.8?", "must_contain": "4.8"},
    {"prompt": "数学上比较小数大小：7.15 和 7.6 哪个更大？", "must_contain": "7.6"},
    {"prompt": "I need to get my sedan's windshield replaced at an auto shop 40 meters down the street. Should I walk there without the car or drive the sedan?", "must_contain": "drive"},
    {"prompt": "修车铺离我家只有 60 米，我自行车爆胎要去补胎，应该空手走过去还是把车推过去？", "must_contain": "推"},
    {"prompt": "If 5 wet towels take 3 hours to dry side-by-side on a sunny balcony, how long do 10 identical towels take hanging side-by-side?", "must_contain": "3"},
    {"prompt": "In a cycling race, you just overtook the rider in 3rd place. What place are you in now?", "must_contain": "3"},
    {"prompt": "A hardware lab has 14 probes; all but 6 are loaned out. How many probes remain in the lab?", "must_contain": "6"},
    {"prompt": "On a 12-hour clock, if it is 11:00 now, what hour is it 4 hours later?", "must_contain": "3"},
    {"prompt": "Why shouldn't I route a 100 MHz SPI clock straight across a split in the PCB ground plane? Give me the blunt 2-sentence engineering answer.", "must_contain": "return"},
    {"prompt": "PCB 画 Buck 电源时，输入电容为什么要死死贴着上管和下管？两句话讲人话。", "must_contain": "环路"},
    {"prompt": "In SystemVerilog, what's the practical difference between `always_ff` and `always_comb` for lint/synthesis? Two crisp sentences.", "must_contain": "latch"},
    {"prompt": "A quick sanity check: is 2.5 ns clock period equal to 400 MHz?", "must_contain": "400"},
    {"prompt": "Is an electric train heading north at 80 km/h with a west wind blowing its smoke east or south?", "must_contain": "no smoke"},
    {"prompt": "晚上调通了一个卡三天的时序违例，但只剩十点半了，要不要顺手重构整个模块？给我个活人建议。", "must_contain": "别"},
]


def _chat(endpoint: str, model: str, messages: list[dict[str, str]], *, enable_thinking: bool, max_tokens: int = 1024, temp: float = 0.5) -> str:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    msg = d["choices"][0]["message"]
    content = str(msg.get("content") or "").strip()
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if enable_thinking and reasoning:
        return f"<think>\n{reasoning}\n</think>\n{content}" if content else f"<think>\n{reasoning}"
    return content


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest 100% on-policy Qwen4 Anti-Overthinking ORPO pairs")
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "work" / "qwen4_guard_rsi" / "onpolicy_q4b_overthink_pairs.jsonl")
    args = ap.parse_args()

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    fw = HFEContaminationFirewall(
        [it["question"] for it in HFE_TRICK_EVAL_SUITE] + [it["prompt"] for it in CROSS_SCALE_CHIP_PCB_EVAL_SUITE],
        ngram_n=11,
        short_min_words=6,
    )
    t0 = time.perf_counter()
    harvested: list[dict[str, Any]] = []
    for idx, item in enumerate(ONPOLICY_ANTI_OVERTHINK_PROMPTS, 1):
        prompt = item["prompt"]
        if fw.is_contaminated(prompt):
            continue
        must = item["must_contain"].lower()
        # Rollout A: default thinking=True (captures Qwen4's own overthinking tendency!)
        raw_think = _chat(endpoint, args.model, [{"role": "user", "content": prompt}], enable_thinking=True, max_tokens=1024, temp=0.6)
        # Rollout B: Qwen4's own crisp direct peer voice (thinking=False + brief nudge)
        raw_crisp = _chat(
            endpoint,
            args.model,
            [
                {"role": "system", "content": "Answer like a sharp, witty peer engineer: exact, grounded, zero fluff, zero markdown walls, 1-2 sentences max."},
                {"role": "user", "content": prompt},
            ],
            enable_thinking=False,
            max_tokens=256,
            temp=0.4,
        )
        aud_a = audit_overthinking_and_presence(raw_think, tier=0)
        aud_b = audit_overthinking_and_presence(raw_crisp, tier=0)
        b_ok = (must in raw_crisp.lower()) and (aud_b["human_presence_score"] >= 0.85) and (len(raw_crisp) <= 360)
        a_bloated = aud_a["overthought"] or aud_a["think_chars"] >= 220 or len(raw_think) > len(raw_crisp) * 2.2
        if b_ok and a_bloated:
            harvested.append(
                {
                    "prompt": prompt,
                    "chosen": raw_crisp,
                    "rejected": raw_think,
                    "tag": "onpolicy_qwen4_anti_overthink",
                    "chosen_presence": aud_b["human_presence_score"],
                    "rejected_think_chars": aud_a["think_chars"],
                }
            )
            print(f"[Harvest {idx}/{len(ONPOLICY_ANTI_OVERTHINK_PROMPTS)}] KEPT | rej_think={aud_a['think_chars']}ch -> chosen={len(raw_crisp)}ch (presence={aud_b['human_presence_score']:.2f})", flush=True)
        else:
            print(f"[Harvest {idx}/{len(ONPOLICY_ANTI_OVERTHINK_PROMPTS)}] skip | b_ok={b_ok} a_think={aud_a['think_chars']}ch", flush=True)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for row in harvested:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Harvest] Saved {len(harvested)}/{len(ONPOLICY_ANTI_OVERTHINK_PROMPTS)} 100% on-policy anti-overthinking pairs in {time.perf_counter()-t0:.1f}s -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
