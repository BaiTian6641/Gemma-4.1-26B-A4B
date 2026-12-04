"""Unit tests for UW-Madison ECE 551 Exponential PPA Scorer, Max-1-Round Revision Scorecard,
Ruthless Tier-to-Tier Stage Progression Gates, and Zero-Hint Starter Contract across all 64 tasks.
"""
from __future__ import annotations

import re

from gemma41.siliconbench_eda import (
    PPAStandardReference,
    SiliconBenchSuite,
    evaluate_stage_progression,
    exponential_axis_score,
    format_two_attempt_scorecard,
    score_ppa_exponential,
)


def test_exponential_ppa_curve_exact_properties() -> None:
    # Lower-is-better axis: std=100, worst=200
    s_std, r_std = exponential_axis_score(100.0, 100.0, 200.0, higher_is_better=False)
    assert s_std == 100.0 and r_std == 0.0

    # Mild degradation (r=0.2) loses only a few points (room near standard)
    s_mild, r_mild = exponential_axis_score(120.0, 100.0, 200.0, higher_is_better=False)
    assert r_mild == 0.2 and 92.0 <= s_mild <= 96.0

    # Steep degradation (r=0.8) accelerates sharply
    s_bad, r_bad = exponential_axis_score(180.0, 100.0, 200.0, higher_is_better=False)
    assert r_bad == 0.8 and 35.0 <= s_bad <= 50.0
    assert (100.0 - s_bad) > 4.0 * (100.0 - s_mild)  # strictly convex exponential penalty!

    # Worst acceptable (r=1.0) => exact 0.0
    s_worst, r_worst = exponential_axis_score(200.0, 100.0, 200.0, higher_is_better=False)
    assert r_worst == 1.0 and s_worst == 0.0

    # Worse than worst acceptable (r=1.2) => strictly negative score!
    s_neg, r_neg = exponential_axis_score(220.0, 100.0, 200.0, higher_is_better=False)
    assert r_neg == 1.2 and s_neg < -50.0

    # Better than standard => reverse convex bonus > 100, and better-still earns progressively MORE!
    s_b1, _ = exponential_axis_score(80.0, 100.0, 200.0, higher_is_better=False)   # g=0.2
    s_b2, _ = exponential_axis_score(60.0, 100.0, 200.0, higher_is_better=False)   # g=0.4
    assert s_b1 > 100.0 and s_b2 > s_b1
    assert (s_b2 - s_b1) > (s_b1 - 100.0)  # strictly convex reverse bonus!

    # Higher-is-better axis (Fmax): std=800, worst=500
    f_std, _ = exponential_axis_score(800.0, 800.0, 500.0, higher_is_better=True)
    f_worst, _ = exponential_axis_score(500.0, 800.0, 500.0, higher_is_better=True)
    f_neg, _ = exponential_axis_score(440.0, 800.0, 500.0, higher_is_better=True)
    f_bon, _ = exponential_axis_score(950.0, 800.0, 500.0, higher_is_better=True)
    assert f_std == 100.0 and f_worst == 0.0 and f_neg < 0.0 and f_bon > 100.0


def test_hard_fail_gate_and_two_attempt_scorecard() -> None:
    ref = PPAStandardReference(
        synth_area_std=20000.0,
        synth_area_worst=50000.0,
        fmax_mhz_std=800.0,
        fmax_mhz_worst=500.0,
        power_mw_std=10.0,
        power_mw_worst=25.0,
        max_ff_limit=450,
    )
    # Functional failure => immediate FAIL (None score), even with great PPA!
    g_fail = score_ppa_exponential(
        functional_passed=False, legal_passed=True,
        area_val=15000.0, fmax_mhz=900.0, power_mw=8.0, ff_count=200, ref=ref,
    )
    assert g_fail["status"] == "FAIL" and not g_fail["passed"] and g_fail["composite_score"] is None

    # FF explosion => immediate FAIL!
    g_ff = score_ppa_exponential(
        functional_passed=True, legal_passed=True,
        area_val=15000.0, fmax_mhz=900.0, power_mw=8.0, ff_count=16448, ref=ref,
    )
    assert g_ff["status"] == "FAIL" and any("FF_EXPLOSION" in r for r in g_ff["reasons"])

    # Attempt 0 mediocre pass -> Attempt 1 improved pass => dual-column scorecard
    g0 = score_ppa_exponential(
        functional_passed=True, legal_passed=True,
        area_val=26000.0, fmax_mhz=740.0, power_mw=13.0, ff_count=300, ref=ref,
    )
    g1 = score_ppa_exponential(
        functional_passed=True, legal_passed=True,
        area_val=18000.0, fmax_mhz=860.0, power_mw=9.0, ff_count=250, ref=ref,
    )
    assert 90.0 < g0["composite_score"] < 96.0
    assert g1["composite_score"] > 102.0
    card = format_two_attempt_scorecard("L4_epic_demo", g0, g1, hint_given_for_rev1="Tighten pipeline stage 1.")
    assert card["attempt_0_zero_hint"]["score"] == g0["composite_score"]
    assert card["attempt_1_after_1_round_revision"]["score"] == g1["composite_score"]
    assert card["delta_from_revision"] == round(g1["composite_score"] - g0["composite_score"], 2)


def test_ruthless_stage_progression_gates() -> None:
    # 1. Failing L1 (< 90%) locks out L2, L3, L4!
    res_l1_fail = {
        "L1_foundation": [{"task_id": f"L1_{i}", "passed": i < 18} for i in range(22)],  # 81.8% < 90%
        "L2_advanced": [{"task_id": f"L2_{i}", "passed": True} for i in range(24)],
        "L3_long_horizon": [{"task_id": f"L3_{i}", "passed": True} for i in range(8)],
        "L4_epic": [{"task_id": f"L4_{i}", "passed": True, "composite_ppa_score": 105.0} for i in range(10)],
    }
    p1 = evaluate_stage_progression(res_l1_fail)
    assert not p1["tapeout_certified"] and p1["eliminated_at"] == "L1_foundation"
    assert p1["tier_reports"]["L2_advanced"]["status"] == "LOCKED_OUT"
    assert p1["tier_reports"]["L4_epic"]["status"] == "LOCKED_OUT"

    # 2. Passing L1 & L2 overall (21/24=87.5%) BUT failing Multi-PDK layout (2/4=50% < 75%) => eliminated at L2!
    l2_rows = [{"task_id": f"L2_other_{i}", "passed": i < 19} for i in range(20)] + [
        {"task_id": f"L2_layout_{i}", "passed": i < 2} for i in range(4)
    ]
    res_l2_lay_fail = {
        "L1_foundation": [{"task_id": f"L1_{i}", "passed": i < 20} for i in range(22)],  # 90.9%
        "L2_advanced": l2_rows,
        "L3_long_horizon": [{"task_id": f"L3_{i}", "passed": True} for i in range(8)],
        "L4_epic": [{"task_id": f"L4_{i}", "passed": True, "composite_ppa_score": 105.0} for i in range(10)],
    }
    p2 = evaluate_stage_progression(res_l2_lay_fail)
    assert not p2["tapeout_certified"] and p2["eliminated_at"] == "L2_advanced"
    assert p2["tier_reports"]["L3_long_horizon"]["status"] == "LOCKED_OUT"

    # 3. Full passing run across all 4 tiers => TAPEOUT_CERTIFIED!
    l4_rows = [
        {"task_id": "L4_epic_ff_explosion_sram_inference_debug", "passed": True, "composite_ppa_score": 102.0},
        {"task_id": "L4_epic_ooo_ff_vs_sram_pnr_equilibrium", "passed": True, "composite_ppa_score": 101.0},
    ] + [{"task_id": f"L4_{i}", "passed": i < 7, "composite_ppa_score": 96.0} for i in range(9)]
    res_pass = {
        "L1_foundation": [{"task_id": f"L1_{i}", "passed": i < 20} for i in range(22)],
        "L2_advanced": [{"task_id": f"L2_other_{i}", "passed": i < 17} for i in range(20)]
        + [{"task_id": f"L2_layout_{i}", "passed": i < 3} for i in range(4)],
        "L3_long_horizon": [{"task_id": f"L3_{i}", "passed": i < 6} for i in range(8)],
        "L4_epic": l4_rows,
    }
    p3 = evaluate_stage_progression(res_pass)
    assert p3["tapeout_certified"] and p3["highest_tier_reached"] == "TAPEOUT_CERTIFIED"


def test_zero_hint_contract_all_80_tasks() -> None:
    suite = SiliconBenchSuite()
    assert len(suite.all_tasks) == 80
    assert len(suite.tier0) == 4
    assert len(suite.tier1) == 22
    assert len(suite.tier2) == 24
    assert len(suite.tier3) == 8
    assert len(suite.tier4) == 14
    assert len(suite.tier5) == 8

    forbidden = re.compile(r"//\s*BUG\b|TAPE-OUT DISASTER|FMAX WALL|BUGGY STARTER", re.IGNORECASE)
    for t in suite.all_tasks:
        for rel, content in t["starter_files"].items():
            assert not forbidden.search(content), f"Leaked spoiler in {t['id']}:{rel}"
        if t["tier"] in ("L4_epic", "L5_omni"):
            assert t.get("hint_level_1"), f"Missing revision-only hint_level_1 in {t['id']}"
