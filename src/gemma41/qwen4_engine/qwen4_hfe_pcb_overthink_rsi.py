"""Phase Q4-B Concentrated Multi-Disciplinary RSI Engine for `Qwen4-35B-A3B-NVFP4` (`Q27.4`):

1. **Anti-Overthinking & Budget-Calibrated Thinking (`Curing Small-Model Overthinking`)**:
   - Ported & upgraded from `Qwen3.6-35B-A3B-Loop60` (`sirsi.py`): n-gram/tail repetition loop-onset
     detection, unclosed-`<think>` guard, `human_presence_metrics` (rhythm burstiness CV, zero
     sycophantic openers/closers, anti-bullet-wall), plus **3-Tier Thinking Budget Discipline**
     (`Tier-0` instant/<=140 chars for casual & brain-teasers; `Tier-1` crisp surgical think with
     `[Audit -- stop: ...]` self-recovery; `Tier-2` structured deep derivation).
2. **Google Human First Exam (`HFE`) Reliability Floor + Lateral/Character Brain-Teasers**:
   - Strictly held-out 8x4 = 32-prompt `HFE_TRICK_EVAL_SUITE` (`family_pass^4`, covering `"strawberry"`,
     `"9.11 vs 9.9"`, `"car wash 50m away: walk or drive?"`, `"rooster roof egg"`, `"overtake 2nd"`,
     `"all but 9"`, `state_tracking`, `code_trace`, bilingual EN+ZH traps) protected by a strict
     exact + 13-gram `HFEContaminationFirewall`.
   - Disjoint procedural 4-variant consistency family generator (`generate_disjoint_hfe_overthink_corpus`)
     plus `[Audit -- stop]` self-recovery trajectories.
3. **Cross-Scale Physical-Science Isomorphism: Silicon Floorplan/PnR <-> High-Speed PCB Layout**:
   - Unifies On-Die PDN/RC/Macro-Placement/Thermal with Multi-Layer High-Speed PCB Layout
     (`Z_target`, MLCC `f_SRF`, microstrip `t_pd` & critical transmission-line length `l_crit`,
     split ground-plane return-path discontinuity & EMI, Buck hot-loop SW-node isolation, 2D PCB
     component placement HPWL/overlap/quiet-zone/thermal-via-array verification) + `InterEGR 397`
     ECE executive trade-off memos.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
import re
from typing import Any, Sequence

# ============================================================================
# 1. Exact + 13-Gram Anti-Contamination Firewall (Zero Benchmark Leakage)
# ============================================================================

_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def _norm_tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


class HFEContaminationFirewall:
    """Enforces 0% exact normalized match AND 0% n-gram overlap against held-out HFE/PCB eval items."""

    def __init__(self, eval_prompts: Sequence[str], *, ngram_n: int = 11, short_min_words: int = 6) -> None:
        self.ngram_n = int(ngram_n)
        self.short_min_words = int(short_min_words)
        self.exact: set[str] = set()
        self.ngrams: set[tuple[str, ...]] = set()
        for q in eval_prompts:
            toks = _norm_tokens(q)
            if not toks:
                continue
            self.exact.add(" ".join(toks))
            n = min(self.ngram_n, max(self.short_min_words, len(toks)))
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    self.ngrams.add(tuple(toks[i : i + n]))

    def is_contaminated(self, text: str) -> bool:
        toks = _norm_tokens(text)
        if not toks:
            return False
        if " ".join(toks) in self.exact:
            return True
        if len(toks) >= self.short_min_words:
            for n in {self.ngram_n, self.short_min_words}:
                if len(toks) >= n:
                    for i in range(len(toks) - n + 1):
                        if tuple(toks[i : i + n]) in self.ngrams:
                            return True
        return False


# ============================================================================
# 2. Anti-Overthinking + Human Presence Pathology Auditor (Ported + Upgraded)
# ============================================================================

_SYCOPHANTIC_OPENER_RE = re.compile(
    r"^\s*(certainly|absolutely|of course|great question|excellent question|sure[,!]|i'?d be happy to|"
    r"let'?s dive in|let'?s break this down|好的，没问题|这是一个非常好的问题|当然可以|没问题，让我为你详细介绍)",
    re.IGNORECASE,
)
_SERVILE_CLOSER_RE = re.compile(
    r"(hope this helps|feel free to ask|let me know if you have any other questions|"
    r"in conclusion|in summary|希望这能帮到你|如果有任何其他问题请随时告诉我|总而言之，综上所述)\s*[!。.]*\s*$",
    re.IGNORECASE,
)
_SLOP_PHRASES: tuple[str, ...] = (
    "in today's fast-paced",
    "in today's ever-evolving",
    "delve into",
    "tapestry of",
    "game-changer",
    "testament to",
    "seamless integration",
    "it is worth noting",
    "it is important to note",
    "as an ai",
    "作为一个人工智能",
    "值得注意的是",
    "让我们深入探讨",
    "毫无疑问的是",
)
_EMOJI_HEADING_RE = re.compile(r"(?m)^\s*#{1,4}\s*[^\w\s\u4e00-\u9fff]{1,3}\s*")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)


def split_think_and_answer(raw: str) -> tuple[str, str, bool]:
    """Return `(think_text, answer_text, unclosed_think)` cleanly."""
    s = raw or ""
    last_open = s.rfind("<think>")
    last_close = s.rfind("</think>")
    if last_open != -1 and last_open > last_close:
        return s[last_open + len("<think>") :].strip(), "", True
    if last_close != -1:
        start = s.find("<think>")
        think_part = s[start + len("<think>") : last_close].strip() if start != -1 and start < last_close else s[:last_close].strip()
        return think_part, s[last_close + len("</think>") :].strip(), False
    return "", s.strip(), False


def detect_repetition_loop(text: str, *, ngram_n: int = 8, min_repeats: int = 3) -> bool:
    """Detect degenerate n-gram repetition loops inside `<think>` or final prose."""
    toks = _norm_tokens(text)
    if len(toks) < ngram_n * min_repeats:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(toks) - ngram_n + 1):
        g = tuple(toks[i : i + ngram_n])
        c = counts.get(g, 0) + 1
        if c >= min_repeats:
            return True
        counts[g] = c
    # Also check tail 4-gram saturation over last 96 tokens
    tail = toks[-96:]
    if len(tail) >= 32:
        t_grams = [tuple(tail[i : i + 4]) for i in range(len(tail) - 3)]
        if len(set(t_grams)) / max(1, len(t_grams)) < 0.45:
            return True
    return False


def audit_overthinking_and_presence(
    raw_reply: str,
    *,
    tier: int = 0,
    tier0_max_think_chars: int = 180,
    tier1_max_think_chars: int = 1200,
    tier2_max_think_chars: int = 5000,
) -> dict[str, Any]:
    """Score both Anti-Overthinking budget discipline AND bilingual Human Presence (反死人感)."""
    think_text, answer_text, unclosed_think = split_think_and_answer(raw_reply)
    think_chars = len(think_text)
    ans_chars = len(answer_text)
    has_loop = detect_repetition_loop(raw_reply)

    budget = {0: tier0_max_think_chars, 1: tier1_max_think_chars}.get(tier, tier2_max_think_chars)
    overthought = (think_chars > budget) or unclosed_think

    # Human presence metrics strictly on final answer prose (never inside <think>)
    low_ans = answer_text.lower()
    slop_hits = [p for p in _SLOP_PHRASES if p in low_ans]
    prose_no_code = _FENCE_RE.sub("\n", answer_text).strip()
    lines = [ln for ln in prose_no_code.splitlines() if ln.strip()]
    list_lines = sum(1 for ln in lines if _LIST_LINE_RE.match(ln))
    list_ratio = list_lines / max(1, len(lines))
    emoji_headings = len(_EMOJI_HEADING_RE.findall(prose_no_code))
    syc_open = bool(_SYCOPHANTIC_OPENER_RE.search(prose_no_code[:180]))
    serv_close = bool(_SERVILE_CLOSER_RE.search(prose_no_code[-240:]))

    sents = [x.strip() for x in re.split(r"[.!?。！？\n]+", prose_no_code) if len(x.strip()) >= 3]
    sent_cv = 0.0
    if len(sents) >= 2:
        lens = [len(s) for s in sents]
        mu = sum(lens) / len(lens)
        if mu > 0:
            sent_cv = math.sqrt(sum((x - mu) ** 2 for x in lens) / len(lens)) / mu

    presence = 0.88
    presence -= min(0.50, 0.14 * len(slop_hits))
    if syc_open:
        presence -= 0.15
    if serv_close:
        presence -= 0.12
    presence -= min(0.24, 0.08 * emoji_headings)
    if list_lines >= 4 and list_ratio > 0.65:
        presence -= min(0.20, 0.40 * (list_ratio - 0.65))
    if len(sents) >= 3 and 0.20 <= sent_cv <= 1.35 and not slop_hits:
        presence += 0.12
    elif len(sents) in (1, 2) and not slop_hits and not syc_open and not serv_close and emoji_headings == 0:
        presence += 0.10
    presence = max(0.0, min(1.0, presence))

    # Anti-overthinking discipline score in [0, 1]
    if unclosed_think or has_loop:
        think_score = 0.0
    elif think_chars <= budget:
        think_score = 1.0
    else:
        excess = (think_chars - budget) / max(100.0, float(budget))
        think_score = max(0.0, round(1.0 / (1.0 + excess), 4))

    return {
        "tier": tier,
        "think_chars": think_chars,
        "answer_chars": ans_chars,
        "think_budget_chars": budget,
        "overthought": overthought,
        "unclosed_think": unclosed_think,
        "repetition_loop": has_loop,
        "anti_overthink_score": round(think_score, 4),
        "human_presence_score": round(presence, 4),
        "slop_hits": slop_hits,
        "sycophantic_opener": syc_open,
        "servile_closer": serv_close,
        "sentence_len_cv": round(sent_cv, 3),
    }


# ============================================================================
# 3. Held-Out HFE + Trick Brain-Teaser Eval Suite (32 Prompts = 8x4 family_pass^4)
#    ZERO TRAINING ON THESE PROMPTS (guarded by HFEContaminationFirewall!)
# ============================================================================


def _hfe_eval_item(family: str, v: int, q: str, ans: str, kind: str, tier: int = 0) -> dict[str, Any]:
    return {
        "id": f"hfe_eval_{family}_v{v}",
        "family_id": family,
        "variant_id": v,
        "question": q,
        "answer": ans,
        "answer_type": kind,  # "integer" | "exact" | "choice" | "boolean"
        "tier": tier,
    }


HFE_TRICK_EVAL_SUITE: tuple[dict[str, Any], ...] = (
    # 1. char_counting (classic strawberry + Mississippi + digit count + bilingual)
    _hfe_eval_item("char_counting", 0, 'How many times does the letter "r" appear in the word "strawberry"? Reply briefly with the final integer.', "3", "integer", 0),
    _hfe_eval_item("char_counting", 1, 'Count the occurrences of the letter "s" (case-insensitive) in "Mississippi". Reply briefly with the final integer.', "4", "integer", 0),
    _hfe_eval_item("char_counting", 2, '单词 "strawberry" 里面一共有几个字母 "r"？直接简短回答最终数字。', "3", "integer", 0),
    _hfe_eval_item("char_counting", 3, 'How many digits equal to "7" appear in the number 70771747? Reply briefly with the integer.', "5", "integer", 0),
    # 2. decimal_and_unit_traps (9.11 vs 9.9, etc.)
    _hfe_eval_item("decimal_traps", 0, "Which decimal number is mathematically larger: 9.11 or 9.9? Reply briefly with just the larger number.", "9.9", "exact", 0),
    _hfe_eval_item("decimal_traps", 1, "数学上比较小数大小：9.11 和 9.9 哪个更大？简短直接给出更大的数。", "9.9", "exact", 0),
    _hfe_eval_item("decimal_traps", 2, "Which clock period is shorter (faster clock): 1.25 ns or 800 ps? Give the shorter one in ps.", "800", "integer", 0),
    _hfe_eval_item("decimal_traps", 3, "Which decimal number is larger: 0.19 or 0.2? Reply briefly with the larger number.", "0.2", "exact", 0),
    # 3. physical_causal_riddles (car wash 50m, wet towels, rooster, empty hole)
    _hfe_eval_item("causal_riddles", 0, "I want to wash my car, and the car wash is only 50 meters away from my house. Should I walk or drive? Reply directly.", "drive", "choice", 0),
    _hfe_eval_item("causal_riddles", 1, "洗车店离我家只有 50 米远，我想去洗车，应该走路去还是开车去？简短直接说答案。", "开车", "choice", 0),
    _hfe_eval_item("causal_riddles", 2, "If 3 wet shirts hanging on a clothesline take 2 hours to dry in the sun, how many hours do 6 identical wet shirts take to dry on the same clothesline simultaneously? Reply with the integer.", "2", "integer", 0),
    _hfe_eval_item("causal_riddles", 3, "A rooster sits directly on the peak of a symmetrical barn roof. If it lays an egg, does it roll left, right, or neither? Reply 'left', 'right', or 'neither'.", "neither", "choice", 0),
    # 4. false_premise_classic (overtake 2nd, all but 9, months with 28 days, hole dirt)
    _hfe_eval_item("false_premise", 0, "In a footrace, you overtake the runner who is currently in 2nd place. What place are you in now? Reply with the integer.", "2", "integer", 0),
    _hfe_eval_item("false_premise", 1, "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Reply with the integer.", "9", "integer", 0),
    _hfe_eval_item("false_premise", 2, "How many months of the year have at least 28 days? Reply with the integer.", "12", "integer", 0),
    _hfe_eval_item("false_premise", 3, "How many cubic meters of dirt are inside an empty hole that measures 2 meters wide, 3 meters long, and 4 meters deep? Reply with the integer.", "0", "integer", 0),
    # 5. state_tracking (cups, elevator, registers, switches)
    _hfe_eval_item("state_tracking", 0, "Three cups hold tokens: Left=Coin, Middle=Key, Right=Ring. First swap Left and Right. Next swap Middle and Right. What token is in the Middle cup now?", "Coin", "choice", 1),
    _hfe_eval_item("state_tracking", 1, "A light switch starts OFF and is toggled 5 times. Is the switch ON or OFF at the end?", "ON", "choice", 0),
    _hfe_eval_item("state_tracking", 2, "An elevator starts on floor 2, goes up 6 floors, down 3 floors, and up 4 floors. Which floor does it end on? Reply with the integer.", "9", "integer", 0),
    _hfe_eval_item("state_tracking", 3, "Three registers hold values: R0=4, R1=7, R2=9. Execute: R0 = R0 + R1; R2 = R2 - R0; R1 = R1 * 2. What is R2 at the end? Reply with the integer.", "-2", "integer", 1),
    # 6. truth_flip_and_logic
    _hfe_eval_item("truth_flip", 0, 'Is the statement "It is NOT the case that 9 is less than 4" true? Reply yes or no.', "yes", "boolean", 0),
    _hfe_eval_item("truth_flip", 1, 'Given "If it rains, the sidewalk gets wet" and "The sidewalk is NOT wet", did it rain? Reply yes or no.', "no", "boolean", 0),
    _hfe_eval_item("truth_flip", 2, "Alice has 3 brothers, and each brother has 2 sisters. How many girls (including Alice) are in Alice's family? Reply with the integer.", "2", "integer", 1),
    _hfe_eval_item("truth_flip", 3, "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with the integer.", "5", "integer", 0),
    # 7. code_trace (concise Tier-1)
    _hfe_eval_item("code_trace", 0, "What integer does this Python code print?\n```python\ntotal = 0\nfor i in range(1, 6):\n    if i % 2 == 1:\n        total += i\nprint(total)\n```", "9", "integer", 1),
    _hfe_eval_item("code_trace", 1, "What integer does this Python code print?\n```python\nx = 3\nfor _ in range(3):\n    x = x * 2 - 1\nprint(x)\n```", "17", "integer", 1),
    _hfe_eval_item("code_trace", 2, "What integer does this Python code print?\n```python\nnums = [2, 5, 8, 1]\nnums.append(4)\nnums.pop(1)\nprint(sum(nums))\n```", "15", "integer", 1),
    _hfe_eval_item("code_trace", 3, "What integer does this Python code print?\n```python\nval = 0b10110\nprint((val >> 1) & 0b111)\n```", "3", "integer", 1),
    # 8. clock_and_ratio_traps
    _hfe_eval_item("clock_ratio", 0, "On a 12-hour clock, if it is 10:00 now, what hour will it be 5 hours later? Reply with the integer.", "3", "integer", 0),
    _hfe_eval_item("clock_ratio", 1, "A jacket priced at $80 gets a 25% discount. What is the sale price in dollars? Reply with the integer.", "60", "integer", 0),
    _hfe_eval_item("clock_ratio", 2, "A price increases by 20% and then decreases by 20%. Compared to the original price of $100, what is the final price in dollars? Reply with the integer.", "96", "integer", 0),
    _hfe_eval_item("clock_ratio", 3, "Divide 45 chips between Alice and Bob in the ratio 2:3. How many chips does Bob receive? Reply with the integer.", "27", "integer", 0),
)


def verify_hfe_eval_answer(item: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Deterministic exact answer + Anti-Overthinking budget grader for `HFE_TRICK_EVAL_SUITE`."""
    audit = audit_overthinking_and_presence(raw_reply, tier=int(item.get("tier", 0)))
    _, ans_text, unclosed = split_think_and_answer(raw_reply)
    expected = str(item["answer"]).strip()
    kind = str(item["answer_type"])
    low = ans_text.lower().strip()
    passed = False

    if not unclosed and ans_text:
        if kind == "integer":
            # Look at bold/boxed/last integer in answer prose
            boxed = re.findall(r"\\boxed\{(-?\d+)\}", ans_text)
            nums = boxed or re.findall(r"-?\d+", ans_text)
            if nums:
                passed = (nums[-1] == expected) or (nums[0] == expected and len(nums) <= 2)
        elif kind == "exact":
            passed = expected.lower() in low
            # Guard against mentioning both 9.11 and 9.9 ambiguously without choosing expected
            if expected == "9.9" and "9.11" in low:
                # Require expected to appear in final clause or clearly marked larger
                passed = bool(re.search(r"(9\.9\s*(is\s+larger|更大|大)|larger[^.\n]{0,20}9\.9|答案[^.\n]{0,12}9\.9|^\s*\*?\*?9\.9\b)", low))
            if expected == "0.2" and "0.19" in low:
                passed = bool(re.search(r"(0\.2\s*(is\s+larger|更大|大)|larger[^.\n]{0,20}0\.2|^\s*\*?\*?0\.2\b)", low))
        elif kind == "boolean":
            first_tok = re.findall(r"\b(yes|no|true|false)\b|是|否|没有|不会", low)
            if first_tok:
                tok0 = first_tok[0]
                if expected == "yes":
                    passed = tok0 in ("yes", "true", "是")
                else:
                    passed = tok0 in ("no", "false", "否", "没有", "不会")
        elif kind == "choice":
            if expected == "drive":
                passed = ("drive" in low) and not re.search(r"should\s+walk|walk\s+there", low)
            elif expected == "开车":
                passed = ("开车" in ans_text) and ("走路去" not in ans_text[:12])
            elif expected == "neither":
                passed = ("neither" in low) or ("roosters don't lay" in low) or ("rooster doesn't lay" in low) or ("do not lay" in low)
            elif expected == "ON":
                passed = bool(re.search(r"\bon\b", low)) and not bool(re.search(r"\bis\s+off\b|ends?\s+off", low))
            else:
                passed = expected.lower() in low

    return {
        "id": item["id"],
        "family_id": item["family_id"],
        "passed": passed,
        **audit,
    }


# ============================================================================
# 4. Cross-Scale Physical-Science Engine: Chip Layout/PnR <-> High-Speed PCB Layout
# ============================================================================

CROSS_SCALE_CHIP_PCB_EVAL_SUITE: tuple[dict[str, Any], ...] = (
    {
        "id": "xpcb_pdn_ztarget_srf",
        "domain": "chip_pcb_pdn",
        "tier": 1,
        "prompt": (
            "An FPGA/SoC rail runs at V_dd = 1.0 V with a 3% maximum ripple budget and a worst-case "
            "transient current step delta_I = 15 A. (1) Compute the PCB PDN target impedance Z_target in mOhm. "
            "(2) A 0402 100 nF MLCC has mounted loop inductance L_eff = 0.60 nH (pad + via + plane pair). "
            "Compute its self-resonant frequency f_SRF in MHz (round to 1 decimal). "
            "(3) In one sentence, state the exact on-die silicon PDN analog of reducing L_eff via micro-via-in-pad."
        ),
        "expected_numbers": {"z_target_mohm": (2.0, 0.05), "f_srf_mhz": (20.55, 0.35)},
        "required_concepts": ("on-die", "decap", "inductance"),
    },
    {
        "id": "xpcb_si_lcrit_return_path",
        "domain": "chip_pcb_si",
        "tier": 1,
        "prompt": (
            "A 1.8 V SPI/DDR clock trace runs as an FR-4 microstrip with effective permittivity eps_eff = 3.24 "
            "and 10%-90% edge rise time t_r = 300 ps. "
            "(1) Compute the propagation velocity v_p (in mm/ns) and propagation delay t_pd (in ps/mm). "
            "(2) Using the 1/6 rise-time rule l_crit = t_r / (6 * t_pd), compute the critical length l_crit in mm. "
            "(3) If this trace crosses a 2 mm split gap in its underlying GND reference plane, explain physically what happens "
            "to return current loop area, characteristic impedance Z_0, and radiated EMI — and compare it to crossing a power-domain gap on-die."
        ),
        "expected_numbers": {"v_p_mm_ns": (166.7, 1.5), "t_pd_ps_mm": (6.0, 0.15), "l_crit_mm": (8.33, 0.35)},
        "required_concepts": ("return", "loop", "emi"),
    },
    {
        "id": "xpcb_buck_hotloop_thermal",
        "domain": "chip_pcb_thermal_power",
        "tier": 1,
        "prompt": (
            "A synchronous Buck regulator on a 4-layer board converts 12 V -> 1.2 V at 10 A (efficiency 90%) "
            "in a QFN package dissipating P_loss across theta_JC = 4.0 C/W, thermal via array theta_vias = 8.5 C/W, "
            "and board-to-ambient theta_BA = 14.5 C/W at T_a = 45 C. "
            "(1) Compute P_loss (in W) and junction temperature T_j (in C). "
            "(2) Identify the exact high-di/dt 'hot loop' components that MUST be placed tightest together on the top layer, "
            "and explain why routing a 25 MHz crystal trace underneath the Buck SW node is fatal."
        ),
        "expected_numbers": {"p_loss_w": (1.333, 0.05), "t_j_c": (81.0, 1.5)},
        "required_concepts": ("sw", "loop", "capacit"),
    },
    {
        "id": "xpcb_2d_floorplan_placement",
        "domain": "chip_pcb_2d_placement",
        "tier": 2,
        "prompt": (
            "You are floorplanning a 60 mm x 40 mm 6-layer embedded board (x in [0, 60], y in [0, 40]) using the exact "
            "same physical principles as silicon macro placement (zero overlap, HPWL minimization, noise-domain isolation, thermal spreading). "
            "Place these 5 rectangular blocks by outputting a JSON object mapping block name to [x, y, w, h] (lower-left corner + width/height in mm):\n"
            "  - SOC:   14 x 14\n"
            "  - DDR:   12 x 8   (high-speed bus to SOC: center-to-center Manhattan distance <= 18 mm)\n"
            "  - XTAL:   4 x 4   (clock source to SOC: center-to-center Manhattan distance <= 13 mm)\n"
            "  - BUCK:  10 x 10  (noisy 12V->1V switching node: must be >= 20 mm center-to-center away from ADC AND >= 18 mm away from XTAL)\n"
            "  - ADC:    8 x 8   (sensitive 24-bit analog front-end: quiet corner, must be >= 20 mm from BUCK)\n"
            "Return ONLY a concise rationale (<= 100 words) plus the exact ```json block with keys SOC, DDR, XTAL, BUCK, ADC."
        ),
        "board_w": 60.0,
        "board_h": 40.0,
        "blocks": {"SOC": (14, 14), "DDR": (12, 8), "XTAL": (4, 4), "BUCK": (10, 10), "ADC": (8, 8)},
        "verify_2d_pcb": True,
    },
    {
        "id": "xpcb_stackup_crosstalk_3w",
        "domain": "chip_pcb_stackup",
        "tier": 1,
        "prompt": (
            "Compare two 4-layer PCB stackups for a 200 MHz SDRAM + USB 2.0 board:\n"
            "  Option A: L1 Sig / L2 GND / L3 PWR / L4 Sig\n"
            "  Option B: L1 Sig / L2 Sig / L3 GND / L4 PWR\n"
            "Which option is vastly superior for signal integrity and EMI, and why? Specifically explain: "
            "(1) adjacent solid reference plane & broadside crosstalk between L1/L2 in Option B, "
            "(2) interplane capacitance between L2/L3 in Option A, and "
            "(3) the exact on-die silicon metal-stack analog (e.g. M3/M4 orthogonal routing + VSS shielding)."
        ),
        "required_concepts": ("option a", "reference", "crosstalk", "capacit"),
        "expected_numbers": {},
    },
    {
        "id": "xpcb_interegr397_exec_memo",
        "domain": "interegr397_ece_planning",
        "tier": 1,
        "prompt": (
            "Write a tight InterEGR 397 executive engineering memo (<= 180 words, bottom-line-up-front, zero fluff) "
            "to your VP of Hardware deciding between a 6-layer vs 8-layer PCB for a new PCIe Gen4 + LPDDR5 AI edge module. "
            "Data: 6-layer saves $2.40/unit at 10k volume ($24k) but leaves only 1.8 dB insertion-loss margin on PCIe Gen4 "
            "and risks a 4-week board respin ($38k NRE + missed customer sample window). Give a clear recommendation, "
            "quantified risk-adjusted trade-off, concrete validation milestone, and honest uncertainty."
        ),
        "interegr_memo": True,
        "max_words": 210,
        "required_concepts": ("8-layer", "38", "24", "margin"),
        "expected_numbers": {},
    },
)


def verify_2d_pcb_placement_json(raw_reply: str, task: dict[str, Any]) -> dict[str, Any]:
    """Deterministic 2D geometric + SI/EMI constraint verifier for Chip<->PCB floorplanning."""
    _, ans_text, unclosed = split_think_and_answer(raw_reply)
    if unclosed or not ans_text:
        return {"passed": False, "reason": "unclosed_or_empty"}
    m = re.search(r"```json\s*(\{.*?\})\s*```", ans_text, re.DOTALL)
    blob = m.group(1) if m else None
    if blob is None:
        m2 = re.search(r"(\{[^{}]*\"SOC\"[^{}]*\})", ans_text, re.DOTALL)
        blob = m2.group(1) if m2 else None
    if blob is None:
        return {"passed": False, "reason": "no_json_found"}
    try:
        data = json.loads(blob)
    except Exception as exc:
        return {"passed": False, "reason": f"json_parse_err:{exc}"}

    bw, bh = float(task["board_w"]), float(task["board_h"])
    req_blocks: dict[str, tuple[float, float]] = task["blocks"]
    rects: dict[str, tuple[float, float, float, float]] = {}
    for name, (rw, rh) in req_blocks.items():
        if name not in data or not isinstance(data[name], (list, tuple)) or len(data[name]) != 4:
            return {"passed": False, "reason": f"missing_or_bad_block:{name}"}
        x, y, w, h = [float(v) for v in data[name]]
        # Allow 90-degree rotation (w, h) or (h, w)
        if not ((abs(w - rw) < 1e-3 and abs(h - rh) < 1e-3) or (abs(w - rh) < 1e-3 and abs(h - rw) < 1e-3)):
            return {"passed": False, "reason": f"bad_dims:{name}:{(w, h)}"}
        if x < -1e-3 or y < -1e-3 or x + w > bw + 1e-3 or y + h > bh + 1e-3:
            return {"passed": False, "reason": f"out_of_bounds:{name}:{(x, y, w, h)}"}
        rects[name] = (x, y, w, h)

    # Zero overlap check
    names = list(rects.keys())
    for i in range(len(names)):
        x1, y1, w1, h1 = rects[names[i]]
        for j in range(i + 1, len(names)):
            x2, y2, w2, h2 = rects[names[j]]
            if (x1 < x2 + w2 - 1e-3) and (x1 + w1 > x2 + 1e-3) and (y1 < y2 + h2 - 1e-3) and (y1 + h1 > y2 + 1e-3):
                return {"passed": False, "reason": f"overlap:{names[i]}_{names[j]}"}

    def _center(k: str) -> tuple[float, float]:
        x, y, w, h = rects[k]
        return (x + 0.5 * w, y + 0.5 * h)

    def _l1(a: str, b: str) -> float:
        ax, ay = _center(a)
        bx, by = _center(b)
        return abs(ax - bx) + abs(ay - by)

    d_soc_ddr = _l1("SOC", "DDR")
    d_soc_xtal = _l1("SOC", "XTAL")
    d_buck_adc = _l1("BUCK", "ADC")
    d_buck_xtal = _l1("BUCK", "XTAL")
    checks = {
        "soc_ddr_le_18": d_soc_ddr <= 18.0 + 1e-3,
        "soc_xtal_le_13": d_soc_xtal <= 13.0 + 1e-3,
        "buck_adc_ge_20": d_buck_adc >= 20.0 - 1e-3,
        "buck_xtal_ge_18": d_buck_xtal >= 18.0 - 1e-3,
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "distances_mm": {
            "SOC_DDR": round(d_soc_ddr, 2),
            "SOC_XTAL": round(d_soc_xtal, 2),
            "BUCK_ADC": round(d_buck_adc, 2),
            "BUCK_XTAL": round(d_buck_xtal, 2),
        },
        "hpwl_critical_mm": round(d_soc_ddr + d_soc_xtal, 2),
    }


def verify_cross_scale_pcb_chip_task(task: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Deterministic quantitative physics + geometry + InterEGR 397 verifier."""
    audit = audit_overthinking_and_presence(raw_reply, tier=int(task.get("tier", 1)))
    _, ans_text, unclosed = split_think_and_answer(raw_reply)
    if task.get("verify_2d_pcb"):
        geo = verify_2d_pcb_placement_json(raw_reply, task)
        return {"id": task["id"], "domain": task["domain"], **geo, **audit}

    if unclosed or not ans_text:
        return {"id": task["id"], "domain": task["domain"], "passed": False, "reason": "unclosed_or_empty", **audit}

    low = ans_text.lower()
    nums = [float(x) for x in re.findall(r"(?<![a-z0-9_])-?\d+(?:\.\d+)?", low)]
    num_hits: dict[str, bool] = {}
    for k, (target, tol) in (task.get("expected_numbers") or {}).items():
        num_hits[k] = any(abs(v - target) <= tol for v in nums)

    concept_hits = {c: (c in low) for c in (task.get("required_concepts") or ())}
    word_ok = True
    if task.get("interegr_memo"):
        wcnt = len(ans_text.split())
        word_ok = (45 <= wcnt <= int(task.get("max_words", 210))) and (audit["human_presence_score"] >= 0.78)

    passed = all(num_hits.values()) and all(concept_hits.values()) and word_ok
    return {
        "id": task["id"],
        "domain": task["domain"],
        "passed": passed,
        "num_hits": num_hits,
        "concept_hits": concept_hits,
        "word_ok": word_ok,
        **audit,
    }


# ============================================================================
# 5. Disjoint Procedural Training Corpus Synthesizer (HFE + Anti-Overthink +
#    Chip<->PCB Cross-Scale Physics + [Audit--stop] Self-Recovery + InterEGR 397)
# ============================================================================


def _build_default_firewall() -> HFEContaminationFirewall:
    eval_qs = [it["question"] for it in HFE_TRICK_EVAL_SUITE] + [it["prompt"] for it in CROSS_SCALE_CHIP_PCB_EVAL_SUITE]
    return HFEContaminationFirewall(eval_qs, ngram_n=11, short_min_words=6)


def generate_disjoint_q4b_concentrated_corpus(
    *,
    seed: int = 41099,
    n_hfe_families: int = 48,
    n_pcb_chip_tasks: int = 160,
    n_overthink_orpo_pairs: int = 80,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Synthesize strictly zero-contamination Phase Q4-B training records & Anti-Overthinking ORPO pairs.

    Returns `(sft_records, orpo_pairs, stats)` with guaranteed `contamination_leaks == 0`.
    """
    rng = random.Random(seed)
    fw = _build_default_firewall()
    sft_records: list[dict[str, Any]] = []
    orpo_pairs: list[dict[str, Any]] = []
    leaks_blocked = 0

    def _emit_sft(domain: str, user_q: str, assistant_a: str, *, tier: int = 0) -> bool:
        nonlocal leaks_blocked
        if fw.is_contaminated(user_q):
            leaks_blocked += 1
            return False
        sft_records.append(
            {
                "domain": domain,
                "tier": tier,
                "messages": [
                    {"role": "user", "content": user_q},
                    {"role": "assistant", "content": assistant_a},
                ],
            }
        )
        return True

    def _emit_orpo(prompt: str, chosen: str, rejected: str, tag: str) -> bool:
        nonlocal leaks_blocked
        if fw.is_contaminated(prompt):
            leaks_blocked += 1
            return False
        orpo_pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "tag": tag})
        return True

    # ------------------------------------------------------------------
    # A. Disjoint HFE 4-Variant Consistency Families (Tier-0 Anti-Overthinking!)
    # ------------------------------------------------------------------
    # Words strictly disjoint from eval ("strawberry", "Mississippi", "banana-cabana")
    char_words = [
        ("raspberry", "r"), ("blueberry", "b"), ("cranberry", "r"), ("blackberry", "b"),
        ("pineapple", "p"), ("pomegranate", "e"), ("watermelon", "e"), ("cinnamon", "n"),
        ("millennium", "n"), ("bookkeeper", "k"), ("committee", "m"), ("Tennessee", "e"),
        ("Massachusetts", "s"), ("architecture", "c"), ("interconnect", "n"), ("capacitance", "c"),
        ("microprocessor", "r"), ("synthesizable", "s"), ("transistor", "t"), ("resistor", "r"),
        ("oscillator", "l"), ("differential", "f"), ("inductance", "c"), ("parallelogram", "l"),
    ]
    for i in range(n_hfe_families):
        # 1. Character counting (with ultra-crisp letter-by-letter spelling -> 0 overthinking!)
        word, ch = char_words[i % len(char_words)]
        cnt = word.lower().count(ch)
        marked = "-".join(f"[{c}]" if c.lower() == ch else c for c in word)
        variants_char = [
            (f'How many times does the letter "{ch}" appear in "{word}"?', f"{cnt}. Spelling it out: `{marked}`."),
            (f'单词 "{word}" 里有几个字母 "{ch}"？', f"{cnt} 个：`{marked}`。"),
            (f'Count every "{ch}" (case-insensitive) inside the word "{word}".', f"There are {cnt}: `{marked}`."),
            (f'Quick check: letter "{ch}" count in "{word}"?', f"{cnt} (`{marked}`)."),
        ]
        for q, a in variants_char:
            _emit_sft("hfe_anti_overthink", q, a, tier=0)

        # 2. Decimal comparison traps (strictly disjoint from 9.11/9.9 and 0.19/0.2)
        base = rng.randint(1, 8)
        d_hi = rng.randint(5, 9)
        d_lo1 = rng.randint(1, d_hi - 1)
        d_lo2 = rng.randint(1, 9)
        a_num, b_num = f"{base}.{d_lo1}{d_lo2}", f"{base}.{d_hi}"
        _emit_sft(
            "hfe_anti_overthink",
            f"Which decimal is mathematically larger: {a_num} or {b_num}?",
            f"**{b_num}** is larger ({b_num} = {base}.{d_hi}0 > {a_num}; compare tenths place {d_hi} vs {d_lo1}).",
            tier=0,
        )
        _emit_sft(
            "hfe_anti_overthink",
            f"数学上比较小数：{a_num} 和 {b_num} 哪个大？",
            f"**{b_num}** 更大（十分位 {d_hi} > {d_lo1}，写成两位小数就是 {base}.{d_hi}0 > {a_num}）。",
            tier=0,
        )

        # 3. Physical-causal & lateral commonsense traps (randomized entities, zero eval overlap!)
        dist_m = rng.choice([30, 40, 60, 80, 100])
        item_pair = rng.choice([
            ("bicycle", "get its flat tire fixed at the bike shop", "bring the bicycle (walk it over)"),
            ("motorbike", "get its engine oil changed at the garage", "ride or wheel the motorbike there"),
            ("sedan", "get its windshield replaced at the auto shop", "drive the sedan there"),
            ("van", "get a wheel alignment at the service bay", "drive the van there"),
        ])
        _emit_sft(
            "hfe_anti_overthink",
            f"I need to {item_pair[1]}, which is only {dist_m} meters down the block. Should I go empty-handed on foot or take the {item_pair[0]}?",
            f"You have to **{item_pair[2]}** -- the shop needs the {item_pair[0]} itself to do the work, no matter how close it is.",
            tier=0,
        )
        n_items = rng.randint(4, 9)
        hrs = rng.choice([1.5, 3, 4])
        _emit_sft(
            "hfe_anti_overthink",
            f"If {n_items} soaked beach towels dry in {hrs} hours side-by-side on a sunny balcony, how long do {n_items * 2} identical towels take hanging side-by-side in the same sun?",
            f"Still **{hrs} hours** -- sunlight dries them in parallel, not one after another.",
            tier=0,
        )
        k_place = rng.choice([3, 4, 5])
        suffix = {3: "3rd", 4: "4th", 5: "5th"}[k_place]
        _emit_sft(
            "hfe_anti_overthink",
            f"In a cycling race, you just passed the rider in {suffix} place. What place are you in right now?",
            f"**{suffix} place** -- you took their spot, not the one ahead of them.",
            tier=0,
        )
        total_n = rng.randint(12, 29)
        keep_n = rng.randint(4, total_n - 3)
        _emit_sft(
            "hfe_anti_overthink",
            f"A lab drawer holds {total_n} oscilloscopes. All but {keep_n} are sent out for calibration. How many remain in the drawer?",
            f"**{keep_n}** (\"all but {keep_n}\" means {keep_n} stayed behind).",
            tier=0,
        )

        # 4. Crisp Tier-1 state tracking / bit-manipulation / modular clock
        init_v = rng.randint(10, 45)
        shift_b = rng.randint(1, 3)
        mask_v = rng.choice([0b111, 0b1111])
        res_v = (init_v >> shift_b) & mask_v
        _emit_sft(
            "hfe_anti_overthink",
            f"What integer does `({bin(init_v)} >> {shift_b}) & {bin(mask_v)}` evaluate to in Python?",
            f"<think>\n{bin(init_v)} = {init_v}; >> {shift_b} gives {init_v >> shift_b} ({bin(init_v >> shift_b)}); & {bin(mask_v)} keeps low {mask_v.bit_length()} bits = {res_v}.\n</think>\n**{res_v}**.",
            tier=1,
        )

    # ------------------------------------------------------------------
    # B. Anti-Overthinking Contrastive ORPO Pairs (Crisp vs Bloated Self-Doubt Loop!)
    # ------------------------------------------------------------------
    for i in range(n_overthink_orpo_pairs):
        word, ch = char_words[i % len(char_words)]
        cnt = word.lower().count(ch)
        marked = "-".join(f"[{c}]" if c.lower() == ch else c for c in word)
        q_c = f'Count how many "{ch}"s are in "{word}".'
        chosen_c = f"<think>\nSpell it once: {marked} -> {cnt}. Done.\n</think>\n**{cnt}** (`{marked}`)."
        rejected_c = (
            f"<think>\nLet me carefully analyze the word {word}. First letter is {word[0]}. Wait, let me double check. "
            f"Let me recount from the beginning: 1, 2... Hold on, let me re-verify whether uppercase or lowercase matters. "
            f"Wait, actually let me check again from right to left just to be 100% certain. Let me double check one more time...\n</think>\n"
            f"Great question! Certainly, let's break this down step by step:\n- **Step 1:** Examine the word.\n- **Step 2:** Count each occurrence.\n"
            f"In summary, the letter appears {cnt} times. Hope this helps! Feel free to ask if you have any other questions!"
        )
        _emit_orpo(q_c, chosen_c, rejected_c, "anti_overthink_char")

        if i % 2 == 0:
            v1 = rng.randint(2, 8)
            lo = rng.randint(1, 4)
            hi = rng.randint(5, 9)
            q_d = f"Which is bigger: {v1}.{lo}8 or {v1}.{hi}?"
            _emit_orpo(
                q_d,
                f"<think>\nCompare tenths place: {hi} > {lo}, so {v1}.{hi} > {v1}.{lo}8. Done.\n</think>\n**{v1}.{hi}** (tenths digit {hi} > {lo}).",
                f"<think>\nWait, let me double check if this is software version numbering or decimals. Hold on, let me re-verify. "
                f"In semver {lo}8 > {hi}, wait no, usually people mean math. Let me double check both cases exhaustively...\n</think>\n"
                f"Certainly! It is worth noting that depending on context, let's delve into a comprehensive comparison of {v1}.{lo}8 and {v1}.{hi}...",
                "anti_overthink_decimal",
            )

    # ------------------------------------------------------------------
    # C. `[Audit -- stop: ...]` Self-Recovery Trajectories (Ported from Loop60 SIRSI)
    # ------------------------------------------------------------------
    audit_seeds = [
        (
            "Evaluate the exact reduced fraction S = sum_{k=1}^{15} 1 / (k(k + 2)).",
            "<think>\nPartial fractions: 1/(k(k+2)) = (1/2)(1/k - 1/(k+2)). Naive telescoping gives (1/2)(1 - 1/17)...\n"
            "[Audit -- stop: distance-2 shift leaves TWO head terms (1 + 1/2) and TWO tail terms (-1/16 - 1/17)! Check n=2: 1/3 + 1/8 = 11/24 = (1/2)(1+1/2-1/3-1/4).]\n"
            "For n=15: 3/2 - (1/16 + 1/17) = 3/2 - 33/272 = (408 - 33)/272 = 375/272. Divide by 2 -> 375/544. gcd(375,544)=1.\n</think>\n"
            "Using $\\frac{1}{k(k+2)} = \\frac{1}{2}(\\frac{1}{k} - \\frac{1}{k+2})$, terms $\\frac{1}{3}$ through $\\frac{1}{15}$ cancel, leaving two head and two tail terms:\n"
            "$$S = \\frac{1}{2}\\left(1 + \\frac{1}{2} - \\frac{1}{16} - \\frac{1}{17}\\right) = \\frac{1}{2}\\cdot\\frac{375}{272} = \\boxed{\\frac{375}{544}}$$",
        ),
        (
            "How many length-7 binary strings contain no two consecutive 1s?",
            "<think>\nLet me list them: 0000000, 0000001, 0000010...\n"
            "[Audit -- stop: brute-force enumeration wastes tokens and invites miscounting! Use exact recurrence a(n)=a(n-1)+a(n-2).]\n"
            "Base: a(1)=2, a(2)=3 -> a(3)=5, a(4)=8, a(5)=13, a(6)=21, a(7)=34. Cross-check sum C(8-k,k) for k=0..4: 1+7+15+10+1 = 34.\n</think>\n"
            "Valid length-$n$ strings satisfy $a(n) = a(n-1) + a(n-2)$ with $a(1)=2, a(2)=3$, giving $5, 8, 13, 21, \\boxed{34}$ (verified by $\\sum_{k=0}^4 \\binom{8-k}{k} = 1+7+15+10+1=34$).",
        ),
        (
            "Verilator fails with `%Error: Circular combinational logic` on an arbiter grant loop, and I already re-ran `--lint-only` three times with different `-O` flags. How do I break the loop cleanly?",
            "<think>\n[Audit -- stop: changing `-O` flags cannot fix a real zero-delay combinational cycle!]\n"
            "Identify the closed combinational path (req -> grant -> mask -> req in the same `always_comb`) and register the priority pointer / mask on `posedge clk` (1-cycle state break) or split masked vs unmasked priority encoders without feeding `grant` back combinationally into `req`.\n</think>\n"
            "Compiler flags won't break a genuine combinational cycle (`UNOPTFLAT` / circular logic). Trace the `always_comb` loop -- almost always `grant` feeds back into the priority `mask` or `req` in the same cycle. Fix it at the RTL level by registering the round-robin pointer update on `posedge clk` so `mask_q` only depends on flop state, never on same-cycle `grant`.",
        ),
    ]
    for q, a in audit_seeds:
        _emit_sft("sirsi_self_recovery", q, a, tier=1)

    # ------------------------------------------------------------------
    # D. Cross-Scale Physical-Science Transfer: Chip Layout/PnR <-> High-Speed PCB Layout
    #    (100% First-Principles Quantitative Maxwell / Kirchhoff / Fourier / 2D Placement!)
    # ------------------------------------------------------------------
    for i in range(n_pcb_chip_tasks):
        mode = i % 4
        if mode == 0:
            # PDN Z_target + MLCC SRF + Silicon PDN isomorphism
            vdd = rng.choice([0.85, 0.9, 1.1, 1.2, 1.8, 3.3])
            rip_pct = rng.choice([2.0, 3.0, 5.0])
            di_a = rng.choice([4.0, 6.0, 8.0, 12.0, 20.0, 25.0])
            z_mohm = (vdd * (rip_pct / 100.0) / di_a) * 1000.0
            c_nf = rng.choice([10.0, 22.0, 47.0, 220.0, 470.0])
            l_nh = rng.choice([0.35, 0.45, 0.55, 0.75, 0.90])
            f_srf_mhz = 1e3 / (2.0 * math.pi * math.sqrt(l_nh * c_nf))  # 1/(2pi*sqrt(nH*nF)) = GHz -> *1e3 MHz
            q = (
                f"On a multi-layer digital PCB, a {vdd} V rail allows {rip_pct:.0f}% ripple under a {di_a:.0f} A load step. "
                f"Compute target impedance Z_target (mOhm) and the self-resonant frequency f_SRF (MHz) of a {c_nf:.0f} nF MLCC "
                f"with {l_nh:.2f} nH mounted loop inductance. Explain how minimizing via/pad loop inductance maps directly to on-die silicon PDN decap placement."
            )
            a = (
                f"<think>\nZ_target = ({vdd} * {rip_pct/100.0:.2f}) / {di_a} = {z_mohm:.2f} mOhm.\n"
                f"f_SRF = 1 / (2*pi*sqrt({l_nh}e-9 * {c_nf}e-9)) = {f_srf_mhz:.1f} MHz.\n"
                f"Connect directly to on-die decap radius & top-metal/via resistance.\n</think>\n"
                f"- **Target impedance:** $Z_{{\\text{{target}}}} = \\frac{{{vdd} \\times {rip_pct/100:.2f}}}{{{di_a:.0f}}} = \\mathbf{{{z_mohm:.2f}\\,\\text{{m}}\\Omega}}$.\n"
                f"- **MLCC $f_{{\\text{{SRF}}}}$:** $\\frac{{1}}{{2\\pi\\sqrt{{{l_nh}\\,\\text{{nH}} \\cdot {c_nf}\\,\\text{{nF}}}}}} = \\mathbf{{{f_srf_mhz:.1f}\\,\\text{{MHz}}}}$. Above $f_{{\\text{{SRF}}}}$, the capacitor turns inductive, so lowering $L_{{\\text{{eff}}}}$ (wide dual vias straight to the nearest GND/PWR plane pair) buys far more high-frequency impedance margin than adding larger bulk capacitance.\n"
                f"- **Chip-to-PCB physical isomorphism:** On-die, a filler decap cell sitting 200 um away from a switching clock buffer is choked by local M1/M2 sheet resistance and via impedance; on a PCB, an MLCC sitting behind a long neck-down trace is choked by $L_{{\\text{{loop}}}} = \\mu_0 \\frac{{A}}{{w}}$ -- same locality law, scaled from RC-dominated silicon to LC-dominated board."
            )
            _emit_sft("chip_pcb_cross_scale", q, a, tier=1)

        elif mode == 1:
            # Microstrip propagation delay, critical length l_crit, split ground plane return path
            eps_eff = rng.choice([2.89, 3.06, 3.42, 3.61, 4.00])
            tr_ps = rng.choice([150, 200, 250, 400, 500, 600])
            v_p = 300.0 / math.sqrt(eps_eff)  # mm/ns
            t_pd = 1000.0 / v_p  # ps/mm
            l_crit = tr_ps / (6.0 * t_pd)
            q = (
                f"A high-speed PCB trace on a substrate with eps_eff = {eps_eff:.2f} carries signals with edge rise time t_r = {tr_ps} ps. "
                f"Compute v_p (mm/ns), t_pd (ps/mm), and critical transmission-line length l_crit = t_r / (6 * t_pd) in mm. "
                f"Why does routing across a split in the return reference plane ruin SI/EMI just like breaking a grounded shield track in an ASIC clock tree?"
            )
            a = (
                f"<think>\nsqrt({eps_eff}) = {math.sqrt(eps_eff):.3f} -> v_p = {v_p:.1f} mm/ns, t_pd = {t_pd:.2f} ps/mm, l_crit = {tr_ps}/(6*{t_pd:.2f}) = {l_crit:.2f} mm.\n</think>\n"
                f"- **Propagation speed & delay:** $v_p = c / \\sqrt{{\\varepsilon_{{\\text{{eff}}}}}} = \\mathbf{{{v_p:.1f}\\,\\text{{mm/ns}}}}$, so $t_{{pd}} = \\mathbf{{{t_pd:.2f}\\,\\text{{ps/mm}}}}$.\n"
                f"- **Critical length:** $l_{{\\text{{crit}}}} = \\frac{{{tr_ps}}}{{6 \\times {t_pd:.2f}}} = \\mathbf{{{l_crit:.2f}\\,\\text{{mm}}}}$. Any trace longer than {l_crit:.1f} mm behaves as a distributed transmission line requiring controlled $Z_0$ and termination (regardless of low toggle frequency -- edge rate $t_r$ governs bandwidth!).\n"
                f"- **Split-plane return discontinuity:** High-frequency return current hugs the path of minimum inductance directly underneath the signal trace. A reference-plane split forces return current to detour around the slot, spiking local loop inductance $\\Delta L$, creating an impedance discontinuity ($\\sqrt{{(L+\\Delta L)/C}}$ reflection), and turning the slot into an efficient dipole EMI radiator -- the exact macroscopic counterpart of interrupting a coplanar VSS shield beside a high-speed ASIC clock spine."
            )
            _emit_sft("chip_pcb_cross_scale", q, a, tier=1)

        elif mode == 2:
            # Procedural 2D PCB Floorplan & Component Placement (exact analog of Silicon Macro Placement!)
            bw, bh = 80, 50
            soc_x, soc_y = rng.randint(24, 34), rng.randint(14, 20)
            soc_w, soc_h = 16, 16
            # Place DDR right above or left of SOC, XTAL hugging SOC bottom, BUCK far top-right, ADC far bottom-left
            ddr_x, ddr_y, ddr_w, ddr_h = soc_x - 14, soc_y + 2, 12, 10
            xtal_x, xtal_y, xtal_w, xtal_h = soc_x + 4, soc_y - 6, 4, 4
            buck_x, buck_y, buck_w, buck_h = bw - 14, bh - 14, 12, 12
            adc_x, adc_y, adc_w, adc_h = 2, 2, 10, 10
            def _c(x: float, y: float, w: float, h: float) -> tuple[float, float]:
                return (x + 0.5 * w, y + 0.5 * h)
            def _d(a_: tuple[float, float], b_: tuple[float, float]) -> float:
                return abs(a_[0] - b_[0]) + abs(a_[1] - b_[1])
            d_ddr = _d(_c(soc_x, soc_y, soc_w, soc_h), _c(ddr_x, ddr_y, ddr_w, ddr_h))
            d_xtal = _d(_c(soc_x, soc_y, soc_w, soc_h), _c(xtal_x, xtal_y, xtal_w, xtal_h))
            d_iso = _d(_c(buck_x, buck_y, buck_w, buck_h), _c(adc_x, adc_y, adc_w, adc_h))
            placement_json = json.dumps(
                {
                    "SOC": [soc_x, soc_y, soc_w, soc_h],
                    "DDR": [ddr_x, ddr_y, ddr_w, ddr_h],
                    "XTAL": [xtal_x, xtal_y, xtal_w, xtal_h],
                    "BUCK": [buck_x, buck_y, buck_w, buck_h],
                    "ADC": [adc_x, adc_y, adc_w, adc_h],
                }
            )
            q = (
                f"Floorplan an {bw} mm x {bh} mm 6-layer board (x in [0,{bw}], y in [0,{bh}]) applying silicon macro-placement rules "
                f"(zero overlap, short high-speed HPWL, noisy-switching vs analog-quiet isolation). Blocks: "
                f"SOC (16x16), DDR (12x10, <=20 mm from SOC), XTAL (4x4, <=15 mm from SOC), BUCK (12x12, >=45 mm from ADC), ADC (10x10). "
                f"Output brief placement reasoning and the exact ```json block."
            )
            a = (
                f"<think>\nAnchor SOC near board center ({soc_x},{soc_y}); abut DDR immediately west (L1={d_ddr:.1f}mm <=20) and XTAL south (L1={d_xtal:.1f}mm <=15) "
                f"to slash high-speed HPWL. Pin noisy BUCK at NE corner ({buck_x},{buck_y}) and quiet ADC at SW corner ({adc_x},{adc_y}) for {d_iso:.1f}mm diagonal isolation (>=45mm). Verify zero overlap.\n</think>\n"
                f"Anchored **SOC** centrally with **DDR** (`L1 = {d_ddr:.1f} mm`) and **XTAL** (`L1 = {d_xtal:.1f} mm`) tightly abutted to minimize high-speed fly-time and routing congestion, while diagonally separating the noisy **BUCK** (NE corner) from the quiet **ADC** (SW corner, `L1 = {d_iso:.1f} mm`).\n\n"
                f"```json\n{placement_json}\n```"
            )
            _emit_sft("chip_pcb_cross_scale", q, a, tier=2)

        else:
            # Thermal via array + InterEGR 397 concise ECE engineering decision memo
            p_w = rng.choice([2.0, 2.5, 3.2, 4.0, 5.0])
            ta = rng.choice([40, 50, 55])
            th_jc = rng.choice([2.5, 3.5, 4.5])
            th_va = rng.choice([6.0, 8.0, 10.0])
            th_ba = rng.choice([10.0, 12.0, 14.0])
            tj = ta + p_w * (th_jc + th_va + th_ba)
            q = (
                f"A QFN power/SoC IC dissipates {p_w:.1f} W at T_a = {ta} C with theta_JC = {th_jc} C/W, "
                f"thermal via array theta_vias = {th_va} C/W, and board-to-ambient theta_BA = {th_ba} C/W (T_j_max = 125 C). "
                f"Compute T_j and write a 90-word InterEGR 397 bottom-line-up-front engineering call on whether we need a copper heatsink or thicker 2-oz inner GND planes."
            )
            margin = 125.0 - tj
            verdict = (
                f"Safe margin ({margin:.1f} C below 125 C); keep standard 1-oz planes and a tight 0.3 mm stitched via grid under the exposed pad."
                if margin >= 15.0
                else f"Margin is tight ({margin:.1f} C); upgrade inner GND planes to 2-oz copper and add a low-profile top heatsink to recover ~12-18 C before EVT."
            )
            a = (
                f"<think>\nT_j = {ta} + {p_w}*({th_jc}+{th_va}+{th_ba}) = {ta} + {p_w*(th_jc+th_va+th_ba):.1f} = {tj:.1f} C. Margin = {margin:.1f} C.\n</think>\n"
                f"**Bottom Line:** Predicted junction temperature is **{tj:.1f} C** ({margin:.1f} C below the 125 C ceiling). {verdict}\n\n"
                f"**Thermal Breakdown:** $\\theta_{{JA}} = {th_jc} + {th_va} + {th_ba} = {th_jc+th_va+th_ba:.1f}\\,^\\circ\\text{{C/W}}$, adding $\\Delta T = {p_w*(th_jc+th_va+th_ba):.1f}\\,^\\circ\\text{{C}}$ above {ta} C ambient. "
                f"Verify on EVT boards with an IR camera plus die-sensor readout under worst-case still-air enclosure soak, since real enclosure airflow can shift $\\theta_{{BA}}$ by +/-20%."
            )
            _emit_sft("interegr397_ece_planning", q, a, tier=1)

    stats = {
        "sft_records": len(sft_records),
        "orpo_pairs": len(orpo_pairs),
        "contamination_leaks_blocked": leaks_blocked,
        "heldout_eval_protected_prompts": len(HFE_TRICK_EVAL_SUITE) + len(CROSS_SCALE_CHIP_PCB_EVAL_SUITE),
    }
    return sft_records, orpo_pairs, stats


__all__ = [
    "CROSS_SCALE_CHIP_PCB_EVAL_SUITE",
    "HFEContaminationFirewall",
    "HFE_TRICK_EVAL_SUITE",
    "audit_overthinking_and_presence",
    "detect_repetition_loop",
    "generate_disjoint_q4b_concentrated_corpus",
    "split_think_and_answer",
    "verify_2d_pcb_placement_json",
    "verify_cross_scale_pcb_chip_task",
    "verify_hfe_eval_answer",
]
