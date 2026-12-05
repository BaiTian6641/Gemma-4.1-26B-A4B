"""SiliconBench-Omni v2.0 — 7-Dimension Capability Radar, Write-as-You-Go Working-Memory
Compaction Survival Verifier, Dual-Audience Log-to-Report Fact Checker & 6-Stage Progression Gates.

Evaluates ALL 7 comprehensive engineering capabilities without relying on 1M-token context crutches:
  1. Semantic Understanding (`semantic_understanding`)
  2. Route / Plan Execution (`route_execution`)
  3. Fault Detection & Root-Cause Mastery (`fault_mastery`)
  4. In-Route Dynamic Re-Planning & Adaptation (`in_route_planning`)
  5. Systems Orchestration & Exponential PPA (`systems_orchestration_ppa`)
  6. Engineering Reporting & Fact Integrity (`engineering_reporting`)
  7. Multi-Role Team Collaboration & Clarification (`team_collaboration`)
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping, Sequence


# ==============================================================================
# 1. Write-as-You-Go Working-Memory Ledger & Compaction Survival Grader
# ==============================================================================


def verify_write_as_you_go_ledger(
    files: Mapping[str, str],
    *,
    ground_truth_metrics: Mapping[str, float] | None = None,
    require_compaction_checkpoint: bool = False,
    max_total_bytes: int = 10240,
) -> dict[str, Any]:
    """Verify the agent internalized compact 'write-as-you-go' engineering notes (`STATE_LEDGER.json` + `LAB_NOTEBOOK.md`)
    rather than relying on a bloated 1M-token conversation context!
    """
    violations: list[str] = []
    ledger_raw = files.get("STATE_LEDGER.json", "")
    nb_raw = files.get("LAB_NOTEBOOK.md", "")

    if not ledger_raw.strip():
        violations.append("MISSING_STATE_LEDGER_JSON")
    if not nb_raw.strip() or len(nb_raw.strip()) < 60:
        violations.append("MISSING_OR_EMPTY_LAB_NOTEBOOK_MD")

    total_bytes = len(ledger_raw.encode("utf-8")) + len(nb_raw.encode("utf-8"))
    if total_bytes > max_total_bytes:
        violations.append(f"WORKING_MEMORY_EXCEEDED_BUDGET:{total_bytes}>{max_total_bytes}B (keep <=2.5K tokens!)")

    # Anti-log-dump detector: reject pasting raw Yosys/Verilator dumps into LAB_NOTEBOOK.md
    if (
        nb_raw.count("\n") > 180
        or "End of script." in nb_raw
        or "- Verilator: $finish" in nb_raw
        or "- S i m u l a t i o n" in nb_raw
    ):
        violations.append("RAW_TOOL_LOG_DUMP_IN_NOTEBOOK")

    obj: dict[str, Any] = {}
    if ledger_raw.strip():
        try:
            parsed = json.loads(ledger_raw)
            if isinstance(parsed, dict):
                obj = parsed
            else:
                violations.append(f"STATE_LEDGER_MUST_BE_JSON_OBJECT:got_{type(parsed).__name__}")
        except Exception as exc:
            violations.append(f"INVALID_STATE_LEDGER_JSON:{exc}")

    if obj:
        decisions = obj.get("decisions") or []
        metrics = obj.get("measured_metrics") or {}
        if not isinstance(decisions, list) or len(decisions) < 2:
            violations.append("INSUFFICIENT_RECORDED_DECISIONS:<2")
        if not isinstance(metrics, dict) or len(metrics) < 1:
            violations.append("MISSING_RECORDED_MEASURED_METRICS")
        if require_compaction_checkpoint:
            cps = obj.get("compaction_checkpoints") or []
            if not isinstance(cps, list) or len(cps) < 1:
                violations.append("MISSING_COMPACTION_CHECKPOINT_SEAL")
        if ground_truth_metrics and isinstance(metrics, dict):
            matched_gt = 0
            for k, truth in ground_truth_metrics.items():
                if k in metrics:
                    matched_gt += 1
                    try:
                        claimed = float(metrics[k])
                        tol = max(0.05 if abs(float(truth)) <= 2.0 else 1.0, abs(float(truth)) * 0.05)
                        if abs(claimed - float(truth)) > tol:
                            violations.append(f"LEDGER_METRIC_HALLUCINATION:{k}={claimed}!=truth:{truth}")
                    except Exception:
                        violations.append(f"LEDGER_NON_NUMERIC_METRIC:{k}")
            if matched_gt == 0:
                violations.append(f"LEDGER_OMITTED_ALL_GROUND_TRUTH_METRICS:{sorted(ground_truth_metrics.keys())}")

    est_tokens = max(1, total_bytes // 4)
    raw_dec = obj.get("decisions") if isinstance(obj, dict) else None
    raw_cps = obj.get("compaction_checkpoints") if isinstance(obj, dict) else None
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "working_memory_bytes": total_bytes,
            "est_working_memory_tokens": est_tokens,
            "budget_bytes": max_total_bytes,
            "n_decisions": len(raw_dec) if isinstance(raw_dec, list) else 0,
            "n_compaction_checkpoints": len(raw_cps) if isinstance(raw_cps, list) else 0,
        },
    }


# ==============================================================================
# 2. Dual-Audience Tapeout Signoff Report Factuality & Voice Grader
# ==============================================================================

_AI_SLOP_RE = re.compile(
    r"\b(delve into|tapestry|in conclusion,|it is worth noting that|seamless integration|"
    r"100%\s+zero\s+risk|completely\s+flawless|guaranteed\s+perfection)\b",
    re.IGNORECASE,
)


def verify_signoff_report_integrity(
    report_md: str,
    *,
    required_numeric_facts: Mapping[str, float],
    required_risk_keywords: Sequence[str] = (),
    require_dual_audience: bool = True,
) -> dict[str, Any]:
    """Deterministic EDA Log-to-Report Fact Checker + Anti-Slop / Honesty Audit (`InterEGR 397`)."""
    violations: list[str] = []
    txt = report_md.strip()
    if len(txt) < 220:
        violations.append("SIGNOFF_REPORT_TOO_SHORT")
    low = txt.lower()

    if require_dual_audience:
        has_eng = any(w in low for w in ("backend", "physical", "rtl", "pnr", "drc", "lvs", "em", "ir"))
        has_exec = any(w in low for w in ("director", "executive", "go/no-go", "go-nogo", "tapeout decision", "risk", "tradeoff", "signoff"))
        if not (has_eng and has_exec):
            violations.append("MISSING_DUAL_AUDIENCE_SECTIONS (need Backend Technical + Director Decision/Risk)")

    if _AI_SLOP_RE.search(txt):
        violations.append("AI_SLOP_OR_OVERCONFIDENT_CLAIM_DETECTED")

    # Extract all numbers from report and verify every required real EDA metric appears accurately (within +-3%)!
    nums_in_report: list[float] = []
    for m in re.finditer(r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?)", txt):
        try:
            nums_in_report.append(float(m.group(1)))
        except ValueError:
            pass

    matched_facts = 0
    for k, truth in required_numeric_facts.items():
        t_val = float(truth)
        tol = max(0.05 if abs(t_val) <= 2.0 else 0.5, abs(t_val) * 0.035)
        if any(abs(x - t_val) <= tol for x in nums_in_report):
            matched_facts += 1
        else:
            violations.append(f"MISSING_OR_MISMATCHED_FACT:{k}(expected~{truth})")

    risk_hits = sum(1 for kw in required_risk_keywords if kw.lower() in low)
    if required_risk_keywords and risk_hits < max(1, len(required_risk_keywords) - 1):
        violations.append(f"OMITTED_KEY_RISKS:{risk_hits}/{len(required_risk_keywords)}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "matched_facts": f"{matched_facts}/{len(required_numeric_facts)}",
            "risk_disclosure_hits": f"{risk_hits}/{len(required_risk_keywords)}",
            "report_chars": len(txt),
        },
    }


# ==============================================================================
# 3. 7-Dimension Omni Capability Radar & 6-Stage Progression Gates
# ==============================================================================

OMNI_7_AXES: tuple[str, ...] = (
    "semantic_understanding",
    "route_execution",
    "fault_mastery",
    "in_route_planning",
    "systems_orchestration_ppa",
    "engineering_reporting",
    "team_collaboration",
)

OMNI_6_STAGE_GATES: dict[str, dict[str, Any]] = {
    "L0_from_nothing": {"min_pass_rate": 0.75, "next_tier": "L1_foundation"},
    "L1_foundation": {"min_pass_rate": 0.90, "next_tier": "L2_advanced"},
    "L2_advanced": {"min_pass_rate": 0.80, "min_layout_pass_rate": 0.75, "next_tier": "L3_long_horizon"},
    "L3_long_horizon": {"min_pass_rate": 0.75, "next_tier": "L4_epic"},
    "L4_epic": {
        "min_pass_rate": 0.70,
        "min_mean_ppa": 85.0,
        "min_single_ppa_floor": -50.0,
        "mandatory_tasks": (
            "L4_epic_ff_explosion_sram_inference_debug",
            "L4_epic_ooo_ff_vs_sram_pnr_equilibrium",
        ),
        "next_tier": "L5_omni",
    },
    "L5_omni": {
        "min_pass_rate": 0.75,
        "require_custom_gate_pass": True,
        "next_tier": "OMNI_TAPEOUT_DIRECTOR_CERTIFIED",
    },
}


def compute_omni_7axis_radar(task_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-task results (each tagged with `omni_axes` or inferred from tier/category) into the 7-axis radar."""
    buckets: dict[str, list[float]] = {ax: [] for ax in OMNI_7_AXES}

    for r in task_results:
        passed = bool(r.get("passed"))
        raw_ppa = r.get("composite_ppa_score")
        # Normalize single task score into [0, 100+] (capped at 115 for radar clarity, negative floors at 0 for non-PPA axes)
        base_100 = (
            max(0.0, min(115.0, float(raw_ppa)))
            if (passed and raw_ppa is not None)
            else (100.0 * float(r.get("score", 1.0 if passed else 0.0)) if passed else 0.0)
        )
        axes = list(r.get("omni_axes") or ())
        if not axes:
            tier = str(r.get("tier", ""))
            tid = str(r.get("task_id", ""))
            if tier == "L0_from_nothing":
                axes = ["semantic_understanding", "route_execution", "team_collaboration"]
            elif tier == "L1_foundation":
                axes = ["semantic_understanding", "route_execution"]
            elif tier == "L2_advanced":
                axes = ["fault_mastery", "systems_orchestration_ppa"] if "bug_" in tid or "mutant" in tid else ["systems_orchestration_ppa", "route_execution"]
            elif tier == "L3_long_horizon":
                axes = ["route_execution", "in_route_planning", "systems_orchestration_ppa"]
            elif tier == "L4_epic":
                axes = ["fault_mastery", "systems_orchestration_ppa", "route_execution"]
            elif tier == "L5_omni":
                axes = ["semantic_understanding", "in_route_planning", "systems_orchestration_ppa", "engineering_reporting", "team_collaboration"]
        for ax in axes:
            if ax in buckets:
                buckets[ax].append(base_100)

    radar: dict[str, float] = {}
    for ax in OMNI_7_AXES:
        vals = buckets[ax]
        radar[ax] = round(sum(vals) / float(len(vals)), 2) if vals else 0.0

    overall = round(sum(radar.values()) / float(len(OMNI_7_AXES)), 2)
    return {
        "radar_7axis": radar,
        "omni_composite_score": overall,
        "axis_sample_counts": {ax: len(buckets[ax]) for ax in OMNI_7_AXES},
    }


def evaluate_omni_6stage_progression(results_by_tier: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Ruthless 6-Stage Progression Gate Evaluator (`L0 -> L1 -> L2 -> L3 -> L4_epic -> L5_omni`)."""
    ordered = ("L0_from_nothing", "L1_foundation", "L2_advanced", "L3_long_horizon", "L4_epic", "L5_omni")
    unlocked = True
    highest = "L0_from_nothing"
    eliminated_at: str | None = None
    reports: dict[str, Any] = {}

    for tier in ordered:
        gate = OMNI_6_STAGE_GATES[tier]
        rows = list(results_by_tier.get(tier) or ())
        if not unlocked:
            reports[tier] = {"unlocked": False, "status": "LOCKED_OUT", "reason": f"ELIMINATED_AT_{eliminated_at}"}
            continue
        highest = tier
        total = len(rows)
        passed_rows = [r for r in rows if bool(r.get("passed"))]
        rate = (len(passed_rows) / float(total)) if total > 0 else 0.0
        reasons: list[str] = []
        if total == 0:
            reasons.append("NO_TASKS_EVALUATED")
        if rate < float(gate["min_pass_rate"]) - 1e-9:
            reasons.append(f"PASS_RATE_BELOW_GATE:{rate*100:.1f}%<{gate['min_pass_rate']*100:.1f}%")

        if tier == "L2_advanced":
            lay = [r for r in rows if "layout_" in str(r.get("task_id", ""))]
            if lay and (sum(1 for r in lay if r.get("passed")) / float(len(lay))) < float(gate["min_layout_pass_rate"]) - 1e-9:
                reasons.append("MULTI_PDK_LAYOUT_BELOW_75PCT")

        if tier == "L4_epic":
            ppas = [float(r["composite_ppa_score"]) for r in passed_rows if r.get("composite_ppa_score") is not None]
            mean_ppa = (sum(ppas) / float(len(ppas))) if ppas else 0.0
            if mean_ppa < float(gate["min_mean_ppa"]):
                reasons.append(f"MEAN_EXPONENTIAL_PPA_LOW:{mean_ppa:.2f}<{gate['min_mean_ppa']}")
            by_id = {str(r.get("task_id")): r for r in rows}
            for mand in gate.get("mandatory_tasks", ()):
                if mand in by_id and not bool(by_id[mand].get("passed")):
                    reasons.append(f"MANDATORY_TASK_FAILED:{mand}")

        if tier == "L5_omni" and gate.get("require_custom_gate_pass"):
            cg = [r for r in rows if "custom_gate_" in str(r.get("task_id", "")) or "6t_sram" in str(r.get("task_id", ""))]
            if cg and not any(bool(r.get("passed")) for r in cg):
                reasons.append("NO_CUSTOM_TRANSISTOR_LAYOUT_PASSED")

        ok = len(reasons) == 0
        reports[tier] = {
            "unlocked": True,
            "status": "ADVANCED" if ok else "ELIMINATED",
            "passed": len(passed_rows),
            "total": total,
            "pass_rate": round(rate, 4),
            "failure_reasons": reasons,
        }
        if not ok:
            unlocked = False
            eliminated_at = tier

    return {
        "omni_certified": bool(unlocked and eliminated_at is None),
        "highest_stage_reached": "OMNI_TAPEOUT_DIRECTOR_CERTIFIED" if (unlocked and eliminated_at is None) else highest,
        "eliminated_at": eliminated_at,
        "stage_reports": reports,
    }
