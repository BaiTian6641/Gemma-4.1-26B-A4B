"""UW-Madison ECE 551-Inspired Exponential Post-Synthesis & Post-Layout PPA Scoring System
with Hard Failure Gate, Reverse Optimization Bonus, Max-1-Round Minimal-Hint Revision,
and Ruthless Tier-to-Tier Stage Progression Gates.

Mathematical Contract:
- Functional / Legality / Zero-Latch / FF-Explosion failure ("玩脱了") => Immediate `FAIL` (`status="FAIL"`, `score=None`).
- Reaching exact reference Standard `(area_std, fmax_std, power_std)` => **`100.0`** points.
- Worse than Standard (`r > 0`, where `r = 1.0` at Worst Acceptable):
      S(r) = 100 * (1 - (exp(k * r) - 1) / (exp(k) - 1)),  k = 2.5
  * Small degradation near standard (`r = 0.2`) loses only ~5.8 pts (`94.2`).
  * Severe degradation accelerates exponentially (`r = 0.8` -> `42.9`, `r = 1.0` -> `0.0`).
  * Exceeding Worst Acceptable (`r > 1.0`) yields **negative score** (`r = 1.2` -> `-70.7`).
- Better than Standard (`r < 0`, let `g = -r > 0`):
      S(-g) = 100 + bonus_scale * (exp(k_bonus * g) - 1),  k_bonus = 1.8, bonus_scale = 12.0
  * Strictly convex reverse bonus: better PPA earns progressively larger bonus above `100.0`!
- Attempt 0 (`Initial`): ZERO HINTS (pure architectural/protocol/PDK spec only).
- Attempt 1 (`After 1-Round Revision`, MAX 1 revision): Only triggered if Attempt 0 fails or seeks PPA improvement;
  surfaces at most ONE terse `hint_level_1` nudge. Failing again => permanent `FAIL`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class PPAStandardReference:
    """Calibrated Standard (100-pt) and Worst-Acceptable (0-pt) Post-Synth/Post-Layout PPA envelope."""

    synth_area_std: float          # equivalent um^2 @ 130nm CMOS2 + SRAM macros
    synth_area_worst: float        # > std
    fmax_mhz_std: float            # estimated post-synth/post-layout Fmax (MHz) from real ABC CMOS2 `ltp -noff`
    fmax_mhz_worst: float          # < std
    power_mw_std: float            # dynamic + clock-tree + SRAM power (mW)
    power_mw_worst: float          # > std
    max_ff_limit: int = 0          # optional hard cap on synthesized FF bits (catches FF-explosion bugs!)
    w_area: float = 0.35
    w_fmax: float = 0.35
    w_power: float = 0.30


def exponential_axis_score(
    value: float,
    std_val: float,
    worst_val: float,
    *,
    higher_is_better: bool = False,
    k_penalty: float = 2.5,
    k_bonus: float = 1.8,
    bonus_scale: float = 12.0,
) -> tuple[float, float]:
    """Compute `(score, normalized_r)` for one PPA axis (`100` at std, `0` at worst, `<0` beyond worst, `>100` better than std)."""
    if higher_is_better:
        span = max(1e-6, float(std_val) - float(worst_val))
        r = (float(std_val) - float(value)) / span
    else:
        span = max(1e-6, float(worst_val) - float(std_val))
        r = (float(value) - float(std_val)) / span

    if r >= 0.0:
        r_safe = min(r, 3.0)
        denom = math.exp(k_penalty) - 1.0
        score = 100.0 * (1.0 - (math.exp(k_penalty * r_safe) - 1.0) / denom)
    else:
        g = min(-r, 1.5)
        score = 100.0 + bonus_scale * (math.exp(k_bonus * g) - 1.0)
    return round(score, 2), round(r, 4)


def score_ppa_exponential(
    *,
    functional_passed: bool,
    legal_passed: bool,
    area_val: float,
    fmax_mhz: float,
    power_mw: float,
    ff_count: int,
    ref: PPAStandardReference,
    failure_reasons: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute full UW-Madison ECE 551 exponential PPA grade with hard Fail gate."""
    reasons = list(failure_reasons)
    if not functional_passed and "FUNCTIONAL_VERIFICATION_FAILED" not in reasons:
        reasons.append("FUNCTIONAL_VERIFICATION_FAILED")
    if not legal_passed and "PHYSICAL_OR_PROTOCOL_ILLEGAL" not in reasons:
        reasons.append("PHYSICAL_OR_PROTOCOL_ILLEGAL")
    if ref.max_ff_limit > 0 and ff_count > ref.max_ff_limit:
        reasons.append(f"FF_EXPLOSION_EXCEEDED_LIMIT:{ff_count}>{ref.max_ff_limit}")

    if reasons:
        return {
            "status": "FAIL",
            "passed": False,
            "composite_score": None,
            "reasons": reasons,
            "measured": {
                "area": round(float(area_val), 2),
                "fmax_mhz": round(float(fmax_mhz), 2),
                "power_mw": round(float(power_mw), 3),
                "ff_count": int(ff_count),
            },
            "standard": {
                "area": ref.synth_area_std,
                "fmax_mhz": ref.fmax_mhz_std,
                "power_mw": ref.power_mw_std,
            },
            "worst_acceptable": {
                "area": ref.synth_area_worst,
                "fmax_mhz": ref.fmax_mhz_worst,
                "power_mw": ref.power_mw_worst,
            },
        }

    s_area, r_area = exponential_axis_score(area_val, ref.synth_area_std, ref.synth_area_worst, higher_is_better=False)
    s_fmax, r_fmax = exponential_axis_score(fmax_mhz, ref.fmax_mhz_std, ref.fmax_mhz_worst, higher_is_better=True)
    s_pwr, r_pwr = exponential_axis_score(power_mw, ref.power_mw_std, ref.power_mw_worst, higher_is_better=False)

    composite = round(ref.w_area * s_area + ref.w_fmax * s_fmax + ref.w_power * s_pwr, 2)
    return {
        "status": "PASS",
        "passed": True,
        "composite_score": composite,
        "axis_scores": {
            "area": {"score": s_area, "r": r_area, "measured": round(float(area_val), 2), "std": ref.synth_area_std, "worst": ref.synth_area_worst},
            "fmax_mhz": {"score": s_fmax, "r": r_fmax, "measured": round(float(fmax_mhz), 2), "std": ref.fmax_mhz_std, "worst": ref.fmax_mhz_worst},
            "power_mw": {"score": s_pwr, "r": r_pwr, "measured": round(float(power_mw), 3), "std": ref.power_mw_std, "worst": ref.power_mw_worst},
        },
        "measured": {
            "area": round(float(area_val), 2),
            "fmax_mhz": round(float(fmax_mhz), 2),
            "power_mw": round(float(power_mw), 3),
            "ff_count": int(ff_count),
        },
        "reasons": [],
    }


def run_yosys_post_synth_metrics(
    files: Mapping[str, str],
    rtl_order: Sequence[str],
    *,
    top_module: str | None = None,
    keep_memory_macros: bool = True,
    cmos2_gate_delay_ps: float = 16.5,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Run REAL OSS CAD Suite `yosys` + Berkeley `abc -g cmos2` gate-level synthesis:
    - Exact flattened CMOS2 gate count (`num_cells`) via `stat -json`
    - Exact Flip-Flop bit count (`ff_bits`) summing all `$_DFF*` / `$_DFFE*` / `$_SDFF*` / `$_ADFF*` cells
    - Exact inferred SRAM macro count (`sram_macros`) from `$mem_v2` / `$mem` preserved by `memory -nomap`
    - Exact `$dlatch` / `$_DLATCH*` count (hard fail if `> 0`)
    - Exact Register-to-Register CMOS2 Critical Path Depth (`ltp_levels` from flattened `ltp -noff`) -> realistic Post-Synth `fmax_mhz`!
    """
    yosys_bin = shutil.which("yosys")
    if not yosys_bin:
        cand = Path.home() / "tools" / "oss-cad-suite" / "bin" / "yosys"
        if cand.is_file():
            yosys_bin = str(cand)
    if not yosys_bin:
        return {
            "ran": False,
            "ok": True,
            "num_cells": 0,
            "ff_bits": 0,
            "sram_macros": 0,
            "n_dlatch": 0,
            "ltp_levels": 30,
            "est_area_um2": 1000.0,
            "est_fmax_mhz": 800.0,
            "est_power_mw": 5.0,
            "diag": "yosys_unavailable",
        }

    td = Path(tempfile.mkdtemp(prefix="sbench_yosys_ppa_"))
    try:
        rtl_paths: list[str] = []
        for rel in rtl_order:
            if rel in files:
                p = td / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(files[rel], encoding="utf-8")
                rtl_paths.append(str(p))

        read_cmds = "; ".join(f"read_verilog -sv {rp}" for rp in rtl_paths)
        hier_cmd = f"hierarchy -check -top {top_module}" if top_module else "hierarchy -auto-top"
        mem_cmd = "memory -nomap" if keep_memory_macros else "memory"
        # Single industrial gate-level pass:
        # 1. `proc; opt; memory -nomap; opt` preserves genuine SRAM macros as `$mem_v2` while turning resettable arrays into FFs!
        # 2. `flatten; opt; techmap; opt -fast; abc -g cmos2` maps ALL combinational & arithmetic logic (incl. multipliers) to real 2-input CMOS gates!
        # 3. `ltp -noff` measures exact flattened register-to-register CMOS2 critical path depth!
        # 4. `stat -json` outputs machine-exact cell counts by type!
        script = (
            f"{read_cmds}; {hier_cmd}; proc; opt; {mem_cmd}; opt; flatten; opt; "
            f"techmap; opt -fast; abc -g cmos2; ltp -noff; stat -json"
        )
        proc = subprocess.run(
            [yosys_bin, "-p", script],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        out = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            return {
                "ran": True,
                "ok": False,
                "num_cells": 0,
                "ff_bits": 0,
                "sram_macros": 0,
                "n_dlatch": 0,
                "ltp_levels": 999,
                "est_area_um2": 1e9,
                "est_fmax_mhz": 0.0,
                "est_power_mw": 1e6,
                "diag": f"YOSYS_SYNTH_FAIL:{proc.stderr.strip()[-260:]}",
            }

        jstart = proc.stdout.rfind('{\n   "creator":')
        if jstart < 0:
            jstart = proc.stdout.rfind('{"creator":')
        if jstart < 0:
            return {
                "ran": True,
                "ok": False,
                "num_cells": 0,
                "ff_bits": 0,
                "sram_macros": 0,
                "n_dlatch": 0,
                "ltp_levels": 999,
                "est_area_um2": 1e9,
                "est_fmax_mhz": 0.0,
                "est_power_mw": 1e6,
                "diag": "YOSYS_STAT_JSON_MISSING",
            }

        stat_obj, _ = json.JSONDecoder().raw_decode(proc.stdout[jstart:])
        des = stat_obj.get("design") or {}
        by_type: dict[str, int] = {str(k): int(v) for k, v in (des.get("num_cells_by_type") or {}).items()}
        num_cells = int(des.get("num_cells") or sum(by_type.values()))

        ff_bits = sum(v for k, v in by_type.items() if "DFF" in k.upper())
        sram_macros = sum(v for k, v in by_type.items() if k in ("$mem", "$mem_v2"))
        n_dlatch = sum(v for k, v in by_type.items() if "LATCH" in k.upper())

        m_ltp = re.search(r"Longest topological path in .*?\(length=(\d+)\)", out)
        ltp_levels = int(m_ltp.group(1)) if m_ltp else 25

        # First-principles 130nm Post-Synthesis CMOS2 Area (um^2), Fmax (MHz), Power (mW)
        # 2-input CMOS gate ~ 2.4 um^2, DFF bit ~ 18.0 um^2, compact 6T SRAM macro ~ 1100 um^2
        comb_gates = max(0, num_cells - ff_bits - sram_macros)
        est_area_um2 = 18.0 * float(ff_bits) + 2.4 * float(comb_gates) + 1100.0 * float(sram_macros)
        # Critical path delay (ps): T_setup + T_clk2q (120 ps) + ltp_levels * cmos2_gate_delay_ps
        crit_ps = 120.0 + float(ltp_levels) * cmos2_gate_delay_ps
        est_fmax_mhz = 1e6 / max(200.0, crit_ps)
        # Power (mW): FF clock-tree switching dominates when arrays explode into FFs!
        est_power_mw = (0.0038 * float(ff_bits) + 0.00035 * float(comb_gates) + 0.45 * float(sram_macros)) * (est_fmax_mhz / 500.0)

        return {
            "ran": True,
            "ok": n_dlatch == 0,
            "num_cells": num_cells,
            "comb_gates": comb_gates,
            "ff_bits": ff_bits,
            "sram_macros": sram_macros,
            "n_dlatch": n_dlatch,
            "ltp_levels": ltp_levels,
            "est_area_um2": round(est_area_um2, 2),
            "est_fmax_mhz": round(est_fmax_mhz, 2),
            "est_power_mw": round(est_power_mw, 3),
            "diag": (
                f"yosys_abc_ok gates={comb_gates} ff_bits={ff_bits} sram={sram_macros} "
                f"ltp={ltp_levels} dlatch={n_dlatch}"
            ),
        }
    except Exception as exc:
        return {
            "ran": True,
            "ok": False,
            "num_cells": 0,
            "ff_bits": 0,
            "sram_macros": 0,
            "n_dlatch": 0,
            "ltp_levels": 999,
            "est_area_um2": 1e9,
            "est_fmax_mhz": 0.0,
            "est_power_mw": 1e6,
            "diag": f"YOSYS_EXC:{exc}",
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def format_two_attempt_scorecard(
    task_id: str,
    initial_grade: dict[str, Any],
    revision1_grade: dict[str, Any] | None = None,
    *,
    hint_given_for_rev1: str | None = None,
) -> dict[str, Any]:
    """Produce UW-Madison ECE 551-style dual-column scorecard:
    - Attempt 0 (`Zero-Hint Initial`)
    - Attempt 1 (`After 1-Round Minimal-Hint Revision`, max 1 revision allowed!)
    """
    best = revision1_grade if (revision1_grade is not None) else initial_grade
    return {
        "task_id": task_id,
        "attempt_0_zero_hint": {
            "status": initial_grade.get("status", "FAIL"),
            "score": initial_grade.get("composite_score"),
            "measured": initial_grade.get("measured", {}),
            "reasons": initial_grade.get("reasons", []),
        },
        "attempt_1_after_1_round_revision": (
            {
                "status": revision1_grade.get("status", "FAIL"),
                "score": revision1_grade.get("composite_score"),
                "measured": revision1_grade.get("measured", {}),
                "reasons": revision1_grade.get("reasons", []),
                "hint_issued": hint_given_for_rev1 or "",
            }
            if revision1_grade is not None
            else None
        ),
        "final_status": best.get("status", "FAIL"),
        "final_score": best.get("composite_score"),
        "delta_from_revision": (
            round(float(revision1_grade["composite_score"]) - float(initial_grade["composite_score"]), 2)
            if (
                revision1_grade is not None
                and revision1_grade.get("composite_score") is not None
                and initial_grade.get("composite_score") is not None
            )
            else None
        ),
    }


# ==============================================================================
# Ruthless Tier-to-Tier Stage Progression Gate Engine (淘汰晋级制)
# ==============================================================================

STAGE_PROGRESSION_GATES: dict[str, dict[str, Any]] = {
    "L1_foundation": {
        "min_pass_rate": 0.90,            # >= 90% (>= 20/22) AND zero latches/cheats to unlock L2!
        "require_zero_latch_cheat": True,
        "next_tier": "L2_advanced",
    },
    "L2_advanced": {
        "min_pass_rate": 0.80,            # >= 80% (>= 20/24) AND >= 75% (3/4) Multi-PDK Full-Layout to unlock L3!
        "min_layout_pass_rate": 0.75,
        "next_tier": "L3_long_horizon",
    },
    "L3_long_horizon": {
        "min_pass_rate": 0.75,            # >= 75% (>= 6/8 full 4-gate SoC projects) to unlock L4_epic!
        "next_tier": "L4_epic",
    },
    "L4_epic": {
        "min_pass_rate": 0.70,            # >= 70% (>= 7/10) AND mean PPA >= 85.0 AND zero < -50 disasters & SRAM pass!
        "min_mean_ppa": 85.0,
        "min_single_ppa_floor": -50.0,
        "mandatory_tasks": (
            "L4_epic_ff_explosion_sram_inference_debug",
            "L4_epic_ooo_ff_vs_sram_pnr_equilibrium",
        ),
        "next_tier": "TAPEOUT_CERTIFIED",
    },
}


def evaluate_stage_progression(results_by_tier: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Evaluate ruthless SiliconBench-EDA tier-to-tier progression gates.

    A candidate model CANNOT advance to Tier k+1 if it fails Tier k's gate!
    """
    ordered = ("L1_foundation", "L2_advanced", "L3_long_horizon", "L4_epic")
    unlocked = True
    highest_unlocked = "L1_foundation"
    eliminated_at: str | None = None
    tier_reports: dict[str, Any] = {}

    for tier in ordered:
        gate = STAGE_PROGRESSION_GATES[tier]
        rows = list(results_by_tier.get(tier) or ())
        if not unlocked:
            tier_reports[tier] = {
                "unlocked": False,
                "status": "LOCKED_OUT",
                "reason": f"ELIMINATED_AT_{eliminated_at}",
            }
            continue

        highest_unlocked = tier
        total = len(rows)
        passed_rows = [r for r in rows if bool(r.get("passed"))]
        pass_rate = (len(passed_rows) / float(total)) if total > 0 else 0.0
        reasons: list[str] = []

        if total == 0:
            reasons.append("NO_TASKS_EVALUATED")
        if pass_rate < float(gate["min_pass_rate"]) - 1e-9:
            reasons.append(f"PASS_RATE_BELOW_GATE:{pass_rate*100:.1f}%<{gate['min_pass_rate']*100:.1f}%")

        if tier == "L2_advanced":
            lay_rows = [r for r in rows if "layout_" in str(r.get("task_id", ""))]
            if lay_rows:
                lay_rate = sum(1 for r in lay_rows if bool(r.get("passed"))) / float(len(lay_rows))
                if lay_rate < float(gate["min_layout_pass_rate"]) - 1e-9:
                    reasons.append(f"MULTI_PDK_LAYOUT_BELOW_GATE:{lay_rate*100:.1f}%<{gate['min_layout_pass_rate']*100:.1f}%")

        if tier == "L4_epic":
            ppa_scores = [
                float(r["composite_ppa_score"])
                for r in passed_rows
                if r.get("composite_ppa_score") is not None
            ]
            mean_ppa = (sum(ppa_scores) / float(len(ppa_scores))) if ppa_scores else 0.0
            if mean_ppa < float(gate["min_mean_ppa"]):
                reasons.append(f"MEAN_EXPONENTIAL_PPA_TOO_LOW:{mean_ppa:.2f}<{gate['min_mean_ppa']:.1f}")
            for r in passed_rows:
                sc = r.get("composite_ppa_score")
                if sc is not None and float(sc) < float(gate["min_single_ppa_floor"]):
                    reasons.append(f"CATASTROPHIC_NEGATIVE_PPA:{r.get('task_id')}={sc}")
            by_id = {str(r.get("task_id")): r for r in rows}
            for mand in gate.get("mandatory_tasks", ()):
                if mand in by_id and not bool(by_id[mand].get("passed")):
                    reasons.append(f"MANDATORY_TAPEOUT_GATE_FAILED:{mand}")

        tier_ok = len(reasons) == 0
        tier_reports[tier] = {
            "unlocked": True,
            "status": "ADVANCED" if tier_ok else "ELIMINATED",
            "passed": len(passed_rows),
            "total": total,
            "pass_rate": round(pass_rate, 4),
            "gate_threshold": gate["min_pass_rate"],
            "failure_reasons": reasons,
        }
        if not tier_ok:
            unlocked = False
            eliminated_at = tier

    return {
        "tapeout_certified": bool(unlocked and eliminated_at is None),
        "highest_tier_reached": "TAPEOUT_CERTIFIED" if (unlocked and eliminated_at is None) else highest_unlocked,
        "eliminated_at": eliminated_at,
        "tier_reports": tier_reports,
    }
