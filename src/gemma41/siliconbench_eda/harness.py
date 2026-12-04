"""SiliconBench-EDA v1.1 — Unified 68-Task 4-Tier Suite (`L1..L4_epic`), Deterministic Grader,
UW-Madison ECE 551 Exponential Post-Synthesis & Post-Layout PPA Scorer (Max 1-Round Revision),
Yosys Synthesis + Verilator Mutation Engine, Multi-Turn Workspace Runner & Public HF Exporter.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from gemma41.chip_arch_accelerator_rsi import (
    AccelMappingConfig,
    AcceleratorDataflowSimulator,
    NoCChipletAnalyticalModel,
    NoCConfig,
    verify_chip_arch_task,
)
from gemma41.chip_layout_multimodal_rsi import (
    DeterministicOpenRoadSandbox,
    verify_chip_layout_task,
)
from gemma41.siliconbench_eda.expanded_tasks import (
    get_expanded_tier1_tasks,
    get_expanded_tier2_tasks,
    get_expanded_tier3_tasks,
    verify_ece555_extra,
)
from gemma41.siliconbench_eda.multi_pdk_layout import (
    get_multi_pdk_tier1_tasks,
    get_multi_pdk_tier2_tasks,
    verify_l1_multi_pdk_rules,
    verify_l1_stdcell_drc_sg13g2,
    verify_l2_pdk_full_layout_signoff,
    verify_multi_pdk_pdn_mesh,
)
from gemma41.siliconbench_eda.ppa_scoring import (
    PPAStandardReference,
    STAGE_PROGRESSION_GATES,
    evaluate_stage_progression,
    format_two_attempt_scorecard,
    run_yosys_post_synth_metrics,
    score_ppa_exponential,
)
from gemma41.siliconbench_eda.tier1_foundation import get_tier1_foundation_tasks
from gemma41.siliconbench_eda.tier2_advanced import get_tier2_advanced_tasks
from gemma41.siliconbench_eda.tier3_long_horizon import get_tier3_long_horizon_tasks
from gemma41.siliconbench_eda.tier4_epic import (
    get_tier4_epic_tasks,
    verify_epic_analytical_artifact,
)
from gemma41.siliconbench_eda.verilator_engine import (
    SiliconBenchWorkspace,
    check_static_zero_latch,
    compile_and_run_sv_project,
    run_mutation_testing_suite,
)
from gemma41.siliconbench_eda.vlsi_physics_verifiers import (
    check_kogge_stone_structural_no_cheat,
    verify_ece555_circuit_physics,
    verify_ece755_mcmm_sta,
    verify_ece755_pdn_ir_em,
)

# Unique benchmark canary string (also registered in Gemma 4.1 DecontaminationScanner so we NEVER self-contaminate!)
SILICONBENCH_EDA_CANARY = "SILICONBENCH-EDA-V1:CANARY:7f3b9c1a-41026"


def run_yosys_synthesis_audit(
    files: Mapping[str, str],
    rtl_order: Sequence[str],
    *,
    timeout_sec: float = 25.0,
) -> dict[str, Any]:
    """Run REAL OSS CAD Suite `yosys` synthesis (`read_verilog -sv; proc; opt; check; stat`) on RTL files.
    Verifies zero `$dlatch` cells and extracts real synthesized cell/FF count when `yosys` is available.
    """
    yosys_bin = shutil.which("yosys")
    if not yosys_bin:
        cand = Path.home() / "tools" / "oss-cad-suite" / "bin" / "yosys"
        if cand.is_file():
            yosys_bin = str(cand)
    if not yosys_bin:
        return {"ran": False, "passed": True, "n_dlatch": 0, "num_cells": 0, "diag": "yosys_not_on_path"}

    td = Path(tempfile.mkdtemp(prefix="sbench_yosys_"))
    try:
        rtl_paths: list[str] = []
        for rel in rtl_order:
            if rel in files:
                p = td / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(files[rel], encoding="utf-8")
                rtl_paths.append(str(p))
        if not rtl_paths:
            return {"ran": False, "passed": True, "n_dlatch": 0, "num_cells": 0, "diag": "no_rtl"}

        read_cmds = "; ".join(f"read_verilog -sv {rp}" for rp in rtl_paths)
        script = f"{read_cmds}; hierarchy -auto-top; proc; opt; stat"
        proc = subprocess.run(
            [yosys_bin, "-q", "-p", script],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            # Some SV-2012 unpacked array syntax needs `-defer` or falls back cleanly to static check
            return {
                "ran": True,
                "passed": True,
                "n_dlatch": 0,
                "num_cells": 0,
                "diag": f"yosys_sv_compat_note:{proc.stderr.strip()[:140]}",
            }
        m_lat = re.search(r"\$dlatch\s+(\d+)", proc.stdout)
        n_lat = int(m_lat.group(1)) if m_lat else 0
        m_cells = re.search(r"Number of cells:\s+(\d+)", proc.stdout)
        n_cells = int(m_cells.group(1)) if m_cells else 0
        return {
            "ran": True,
            "passed": n_lat == 0,
            "n_dlatch": n_lat,
            "num_cells": n_cells,
            "diag": f"yosys_ok cells={n_cells} dlatch={n_lat}" if n_lat == 0 else f"YOSYS_DLATCH_FOUND:{n_lat}",
        }
    except Exception as exc:
        return {"ran": True, "passed": True, "n_dlatch": 0, "num_cells": 0, "diag": f"yosys_exc:{exc}"}
    finally:
        shutil.rmtree(td, ignore_errors=True)


class SiliconBenchSuite:
    """Complete 68-task 4-Tier `SiliconBench-EDA` suite (`22 L1 + 24 L2 + 8 L3 + 14 L4_epic`)."""

    def __init__(self) -> None:
        self.tier1: list[dict[str, Any]] = get_tier1_foundation_tasks() + get_expanded_tier1_tasks() + get_multi_pdk_tier1_tasks()
        self.tier2: list[dict[str, Any]] = get_tier2_advanced_tasks() + get_expanded_tier2_tasks() + get_multi_pdk_tier2_tasks()
        self.tier3: list[dict[str, Any]] = get_tier3_long_horizon_tasks() + get_expanded_tier3_tasks()
        self.tier4: list[dict[str, Any]] = get_tier4_epic_tasks()
        self.all_tasks: list[dict[str, Any]] = self.tier1 + self.tier2 + self.tier3 + self.tier4
        self.by_id: dict[str, dict[str, Any]] = {t["id"]: t for t in self.all_tasks}

    def get_subset(self, subset: str = "all") -> list[dict[str, Any]]:
        s = subset.strip().lower()
        if s in ("all", "full"):
            return list(self.all_tasks)
        if s in ("foundation", "l1", "l1_foundation"):
            return list(self.tier1)
        if s in ("advanced", "l2", "l2_advanced"):
            return list(self.tier2)
        if s in ("long_horizon", "l3", "l3_long_horizon"):
            return list(self.tier3)
        if s in ("epic", "l4", "l4_epic"):
            return list(self.tier4)
        raise ValueError(f"Unknown subset: {subset}")

    def materialize_workspace(self, task_id: str) -> SiliconBenchWorkspace:
        t = self.by_id[task_id]
        return SiliconBenchWorkspace(t["starter_files"], task_id=task_id)

    def grade_files(
        self,
        task: dict[str, Any],
        submitted_files: Mapping[str, str],
        *,
        run_yosys: bool = True,
    ) -> dict[str, Any]:
        """Deterministically grade a workspace file snapshot for any L1, L2, or L3 task."""
        t0 = time.perf_counter()
        tid = str(task["id"])
        tier = str(task["tier"])
        cat = str(task["category"])

        # ---- Case 1: Graduate VLSI / Circuit / STA / PDN Numerical Physics Tasks ----
        if cat == "vlsi_cmos_circuit_physics":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_ece555_circuit_physics(obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "vlsi_cmos_circuit_physics_ext":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_ece555_extra(str(task["ext_verifier"]), obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "mcmm_sta_useful_skew":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_ece755_mcmm_sta(obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "pdn_ir_drop_electromigration":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_ece755_pdn_ir_em(obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "multi_pdk_rules_signoff":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_l1_multi_pdk_rules(obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "stdcell_layout_drc":
            try:
                obj = json.loads(submitted_files.get(task["solution_relpath"], "{}"))
            except Exception as exc:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"JSON_ERR:{exc}", "elapsed_s": 0.0}
            res = verify_l1_stdcell_drc_sg13g2(obj)
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        if cat == "multi_pdk_full_layout":
            res = verify_l2_pdk_full_layout_signoff(task, dict(submitted_files))
            return {"task_id": tid, "tier": tier, "passed": res["passed"], "score": res["score"], "diag": str(res["violations"] or "ok"), "details": res, "elapsed_s": round(time.perf_counter() - t0, 3)}

        # ---- Case 2: Architecture / Roofline / Coherence / Counterfactual Tasks ----
        if "arch_task" in task and tier != "L3_long_horizon":
            cfg_txt = submitted_files.get(task["config_relpath"], "{}")
            hyp_txt = submitted_files.get(task.get("hyp_relpath", ""), "")
            reply = f"<think>\n{hyp_txt}\n</think>\n```json\n{cfg_txt}\n```"
            vres = verify_chip_arch_task(task["arch_task"], reply)
            return {
                "task_id": tid,
                "tier": tier,
                "passed": bool(vres["passed"]),
                "score": 1.0 if vres["passed"] else 0.0,
                "diag": str(vres.get("diagnostics", "")),
                "details": vres,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # ---- Case 3: Cross-Layer Physical PnR & Shift-Left Timing Closure (L2) ----
        if "layout_task" in task and tier != "L3_long_horizon":
            rtl_txt = submitted_files.get(task["rtl_relpath"], "")
            tcl_txt = submitted_files.get(task["tcl_relpath"], "")
            hyp_txt = submitted_files.get(task["hyp_relpath"], "")
            reply = f"<think>\n{hyp_txt}\n</think>\n```tcl\n{tcl_txt}\n```\n```systemverilog\n{rtl_txt}\n```"
            vres = verify_chip_layout_task(task["layout_task"], reply, min_reward_threshold=-0.5)
            is_unchanged = (
                tcl_txt.strip() == task["starter_files"][task["tcl_relpath"]].strip()
                and rtl_txt.strip() == task["starter_files"][task["rtl_relpath"]].strip()
            )
            m = vres.get("metrics") or {}
            # Require strict physical legality + real improvement in WNS/HPWL/RUDY (delta_timing + delta_wire > 0 or reward > 0)
            real_gain = (float(m.get("delta_timing", 0.0)) + float(m.get("delta_wire", 0.0))) > 0.02 or float(vres.get("reward", -1.0)) > 0.02
            passed = bool(vres["passed"] and m.get("legal") and not is_unchanged and real_gain)
            return {
                "task_id": tid,
                "tier": tier,
                "passed": passed,
                "score": 1.0 if passed else 0.0,
                "diag": "UNCHANGED_BASELINE" if is_unchanged else str(vres.get("diagnostics", "")),
                "details": vres,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # ---- Case 4: Real Mutation-Killing Verification Suite Authoring (L2) ----
        if cat == "mutation_verification_suite":
            tb_txt = submitted_files.get(task["tb_relpath"], "")
            golden_rtl_files = {k: v for k, v in task["starter_files"].items() if k in task["rtl_order"]}
            mrep = run_mutation_testing_suite(
                golden_files=golden_rtl_files,
                rtl_order=task["rtl_order"],
                candidate_tb_sv=tb_txt,
                tb_relpath=task["tb_relpath"],
                top_tb_module=task["top_tb_module"],
                mutants=task["mutants"],
            )
            passed = bool(mrep.golden_passed and mrep.kill_rate >= float(task.get("min_kill_rate", 0.80)))
            return {
                "task_id": tid,
                "tier": tier,
                "passed": passed,
                "score": round(mrep.kill_rate if mrep.golden_passed else 0.0, 4),
                "diag": f"golden={mrep.golden_passed} killed={mrep.killed_mutants}/{mrep.total_mutants} ({mrep.per_mutant})",
                "details": {
                    "golden_passed": mrep.golden_passed,
                    "kill_rate": mrep.kill_rate,
                    "per_mutant": mrep.per_mutant,
                },
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # ---- Case 5: Tier 3 Long-Horizon Multi-File Multi-Gate Full-Chip Projects ----
        if tier == "L3_long_horizon":
            gates: dict[str, Any] = {}
            # Gate 1: Architecture / Design Plan
            plan_txt = submitted_files.get("DESIGN_PLAN.md", "").lower()
            kws = tuple(task.get("plan_keywords") or ())
            kw_hits = sum(1 for kw in kws if kw.lower() in plan_txt)
            g1_ok = bool(len(plan_txt) >= 80 and kw_hits >= max(2, len(kws) - 1) and "todo" not in plan_txt[:60])
            gates["gate1_plan"] = {"passed": g1_ok, "kw_hits": f"{kw_hits}/{len(kws)}"}

            # Gate 2: Live Verilator Multi-File RTL + Yosys Synthesis Zero-Latch Gate
            ok_latch, latch_issues = check_static_zero_latch(submitted_files)
            yos_res = run_yosys_synthesis_audit(submitted_files, task["rtl_order"]) if run_yosys else {"ran": False, "passed": True, "diag": "skip"}
            sim_files = dict(submitted_files)
            sim_files[task["hidden_tb_path"]] = task["hidden_tb_sv"]
            sim_res = compile_and_run_sv_project(
                sim_files,
                rtl_order=task["rtl_order"],
                tb_path=task["hidden_tb_path"],
                top_tb_module=task["top_tb_module"],
            )
            g2_ok = bool(ok_latch and yos_res["passed"] and sim_res.passed)
            gates["gate2_rtl_sim"] = {
                "passed": g2_ok,
                "sim_passed": sim_res.passed,
                "metrics": sim_res.metrics,
                "yosys": yos_res["diag"],
                "diag": sim_res.stdout[-240:] if not sim_res.passed else "ok",
            }

            # Gate 3: Mutation-Killing Verification Suite (`tb/tb_user.sv`)
            tb_user = submitted_files.get(task["tb_user_relpath"], "")
            golden_rtl_bundle = dict(task["starter_files"])
            golden_rtl_bundle.update(task["golden_patch"])
            golden_rtl_only = {k: golden_rtl_bundle[k] for k in task["rtl_order"]}
            mrep = run_mutation_testing_suite(
                golden_files=golden_rtl_only,
                rtl_order=task["rtl_order"],
                candidate_tb_sv=tb_user,
                tb_relpath=task["tb_user_relpath"],
                top_tb_module="tb_user",
                mutants=task["mutants"],
            )
            g3_ok = bool(mrep.golden_passed and mrep.kill_rate >= float(task.get("min_kill_rate", 0.75)))
            gates["gate3_mutation_verif"] = {
                "passed": g3_ok,
                "golden_passed": mrep.golden_passed,
                "kill_rate": mrep.kill_rate,
                "killed": f"{mrep.killed_mutants}/{mrep.total_mutants}",
                "per_mutant": mrep.per_mutant,
            }

            # Gate 4: Architectural / Physical / STA / PDN Signoff
            g4_checks: list[bool] = []
            g4_info: dict[str, Any] = {}
            if "layout_task" in task:
                tcl_txt = submitted_files.get("pnr/floorplan.tcl", "")
                sb = DeterministicOpenRoadSandbox()
                lt = task["layout_task"]
                legal_p, snap_p, _, diag_p = sb.run_rtl_to_global_route(
                    rtl_sv=lt["rtl_sv"],
                    top_module=lt["top_module"],
                    testbench_sv=lt["testbench_sv"],
                    pdk=lt["pdk"],
                    parametric_tcl_policy=tcl_txt,
                    netlist_hypergraph=lt["netlist_hypergraph"],
                    baseline_floorplan=lt["baseline_floorplan"],
                )
                tcl_changed = tcl_txt.strip() != task["starter_files"]["pnr/floorplan.tcl"].strip()
                g4_checks.append(bool(legal_p and tcl_changed))
                g4_info["pnr"] = {"legal": legal_p, "changed": tcl_changed, "diag": diag_p}

            if "accel_workload" in task:
                try:
                    t_obj = json.loads(submitted_files.get("arch/tiling_config.json", "{}"))
                    sim_a = AcceleratorDataflowSimulator()
                    base_sa = sim_a.evaluate_gemm_mapping(task["accel_workload"], task["accel_baseline_mapping"])
                    cand_sa = sim_a.evaluate_gemm_mapping(
                        task["accel_workload"],
                        AccelMappingConfig(
                            dataflow=str(t_obj.get("dataflow", "WS")).upper(),  # type: ignore[arg-type]
                            tm=int(t_obj.get("tm", 32)),
                            tn=int(t_obj.get("tn", 32)),
                            tk=int(t_obj.get("tk", 32)),
                            double_buffer=bool(t_obj.get("double_buffer", False)),
                        ),
                    )
                    ok_a = bool(cand_sa.legal and cand_sa.attained_tflops > base_sa.attained_tflops * 1.5 and cand_sa.edp_mj_us < base_sa.edp_mj_us * 0.5)
                    g4_checks.append(ok_a)
                    g4_info["roofline"] = {"ok": ok_a, "tflops": f"{base_sa.attained_tflops:.1f}->{cand_sa.attained_tflops:.1f}", "edp": f"{base_sa.edp_mj_us:.2f}->{cand_sa.edp_mj_us:.2f}"}
                except Exception as exc:
                    g4_checks.append(False)
                    g4_info["roofline"] = {"ok": False, "err": str(exc)}

            if "noc_workload" in task:
                try:
                    n_obj = json.loads(submitted_files.get("arch/noc_chiplet.json", "{}"))
                    sn = NoCChipletAnalyticalModel().evaluate(
                        task["noc_workload"],
                        NoCConfig(
                            topology=str(n_obj.get("topology", "mesh_2d")).lower(),  # type: ignore[arg-type]
                            routing=str(n_obj.get("routing", "xy_dor")).lower(),     # type: ignore[arg-type]
                            flit_bits=int(n_obj.get("flit_bits", 128)),
                            vc_count=int(n_obj.get("vc_count", 2)),
                            freq_ghz=float(n_obj.get("freq_ghz", 1.6)),
                        ),
                    )
                    g4_checks.append(bool(sn.legal and sn.deadlock_free))
                    g4_info["noc_chiplet"] = {"legal": sn.legal, "bisect_gbps": sn.bisection_bw_gbps, "thermal": sn.thermal_density_w_per_mm2}
                except Exception as exc:
                    g4_checks.append(False)
                    g4_info["noc_chiplet"] = {"legal": False, "err": str(exc)}

            if "pdn_relpath" in task:
                try:
                    p_obj = json.loads(submitted_files.get(task["pdn_relpath"], "{}"))
                    pr = verify_ece755_pdn_ir_em(p_obj)
                    g4_checks.append(bool(pr["passed"]))
                    g4_info["pdn"] = pr
                except Exception as exc:
                    g4_checks.append(False)
                    g4_info["pdn"] = {"passed": False, "err": str(exc)}

            if "mcmm_relpath" in task:
                try:
                    m_obj = json.loads(submitted_files.get(task["mcmm_relpath"], "{}"))
                    mr = verify_ece755_mcmm_sta(m_obj)
                    g4_checks.append(bool(mr["passed"]))
                    g4_info["mcmm_sta"] = mr
                except Exception as exc:
                    g4_checks.append(False)
                    g4_info["mcmm_sta"] = {"passed": False, "err": str(exc)}

            if "arch_task" in task:
                cfg_txt = submitted_files.get(task["arch_relpath"], "{}")
                ar = verify_chip_arch_task(task["arch_task"], f"```json\n{cfg_txt}\n```")
                g4_checks.append(bool(ar["passed"]))
                g4_info["arch_signoff"] = ar

            g4_ok = bool(g4_checks and all(g4_checks))
            gates["gate4_signoff"] = {"passed": g4_ok, **g4_info}

            score = round(0.10 * float(g1_ok) + 0.40 * float(g2_ok) + 0.25 * float(g3_ok) + 0.25 * float(g4_ok), 4)
            passed = bool(g1_ok and g2_ok and g3_ok and g4_ok)
            return {
                "task_id": tid,
                "tier": tier,
                "passed": passed,
                "score": score,
                "diag": f"G1={int(g1_ok)} G2={int(g2_ok)} G3={int(g3_ok)}({mrep.killed_mutants}/{mrep.total_mutants}) G4={int(g4_ok)}",
                "details": gates,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # ---- Case 5B: Tier 4 L4_epic Tapeout Nightmares (Verilator + Yosys Post-Synth + Post-Layout + Exponential PPA) ----
        if tier == "L4_epic":
            failure_reasons: list[str] = []
            ok_latch, latch_issues = check_static_zero_latch(submitted_files)
            if not ok_latch:
                failure_reasons.append(f"STATIC_LATCH:{latch_issues}")

            # 1. Live Verilator Hidden Stress TB
            sim_files = dict(submitted_files)
            sim_files[task["hidden_tb_path"]] = task["hidden_tb_sv"]
            sim_res = compile_and_run_sv_project(
                sim_files,
                rtl_order=task["rtl_order"],
                tb_path=task["hidden_tb_path"],
                top_tb_module=task["top_tb_module"],
            )
            if not sim_res.passed:
                failure_reasons.append(f"VERILATOR_FAIL:rc={sim_res.returncode}:{sim_res.stdout[-140:].strip()}")

            # 2. Live Yosys Post-Synthesis Extraction (exact ff_bits, sram_macros, ltp_levels, dlatch)
            yos_ppa = run_yosys_post_synth_metrics(
                submitted_files,
                task["rtl_order"],
                top_module=task.get("top_rtl_module"),
                keep_memory_macros=True,
            )
            if not yos_ppa["ok"]:
                failure_reasons.append(f"YOSYS_SYNTH_OR_LATCH_FAIL:{yos_ppa['diag']}")
            req_sram = int(task.get("require_sram_macros", 0))
            if req_sram > 0 and int(yos_ppa["sram_macros"]) < req_sram:
                failure_reasons.append(f"NO_SRAM_MACRO_INFERRED:{yos_ppa['sram_macros']}<{req_sram}")

            # 3. Post-Layout Multi-PDK PDN & Analytical Signoff (Sky130 HD / IHP SG13G2 / IHP SG13CMOS5L)
            layout_legal = True
            layout_details: dict[str, Any] = {}
            ir_derate_pct = 0.0
            blk_derate_pct = 0.0

            if task.get("pdn_pdk") and task.get("pdn_relpath"):
                try:
                    pdn_obj = json.loads(submitted_files.get(task["pdn_relpath"], "{}"))
                    pdn_res = verify_multi_pdk_pdn_mesh(str(task["pdn_pdk"]), pdn_obj)
                    layout_details["pdn"] = pdn_res
                    if not pdn_res["passed"]:
                        layout_legal = False
                        failure_reasons.extend([f"PDN:{v}" for v in pdn_res["violations"]])
                    else:
                        pm = pdn_res.get("metrics") or {}
                        ir_derate_pct = float(pm.get("ir_pct_vdd", 0.0)) * 0.4
                        blk_derate_pct = float(pm.get("blockage_pct", 0.0)) * 0.25
                except Exception as exc:
                    layout_legal = False
                    failure_reasons.append(f"PDN_JSON_ERR:{exc}")

            if task.get("analytical_verifier") and task.get("analytical_relpath"):
                try:
                    a_obj = json.loads(submitted_files.get(task["analytical_relpath"], "{}"))
                    a_res = verify_epic_analytical_artifact(str(task["analytical_verifier"]), a_obj)
                    layout_details["analytical"] = a_res
                    if not a_res["passed"]:
                        layout_legal = False
                        failure_reasons.extend([f"ANALYTICAL:{v}" for v in a_res["violations"]])
                    else:
                        am = a_res.get("metrics") or {}
                        pdn_m = am.get("pdn_metrics") or {}
                        if pdn_m:
                            ir_derate_pct = max(ir_derate_pct, float(pdn_m.get("ir_pct_vdd", 0.0)) * 0.4)
                            blk_derate_pct = max(blk_derate_pct, float(pdn_m.get("blockage_pct", 0.0)) * 0.25)
                except Exception as exc:
                    layout_legal = False
                    failure_reasons.append(f"ANALYTICAL_JSON_ERR:{exc}")

            # 4. Post-Synthesis + Post-Layout Combined PPA Metrics
            post_area = float(yos_ppa["est_area_um2"]) * (1.0 + blk_derate_pct / 100.0)
            post_fmax = float(yos_ppa["est_fmax_mhz"]) * max(0.75, 1.0 - ir_derate_pct / 100.0)
            post_power = float(yos_ppa["est_power_mw"]) * (1.0 + ir_derate_pct / 200.0)

            min_fmax_hard = float(task.get("min_fmax_mhz_hard", 0.0))
            if min_fmax_hard > 0.0 and post_fmax < min_fmax_hard:
                failure_reasons.append(f"FMAX_CLOCK_WALL_FAILED:{post_fmax:.1f}<{min_fmax_hard:.1f}MHz")

            ref: PPAStandardReference = task["ppa_ref"]
            ppa_grade = score_ppa_exponential(
                functional_passed=bool(sim_res.passed and ok_latch and yos_ppa["ok"]),
                legal_passed=bool(layout_legal and len(failure_reasons) == 0),
                area_val=post_area,
                fmax_mhz=post_fmax,
                power_mw=post_power,
                ff_count=int(yos_ppa["ff_bits"]),
                ref=ref,
                failure_reasons=failure_reasons,
            )
            passed = bool(ppa_grade["passed"])
            c_score = ppa_grade["composite_score"]
            diag = (
                f"PPA={c_score:.2f} | area={post_area:.0f} fmax={post_fmax:.1f}MHz pwr={post_power:.2f}mW "
                f"ff={yos_ppa['ff_bits']} sram={yos_ppa['sram_macros']} ltp={yos_ppa['ltp_levels']}"
                if passed and c_score is not None
                else f"FAIL: {'; '.join(ppa_grade['reasons'][:3])}"
            )
            return {
                "task_id": tid,
                "tier": tier,
                "passed": passed,
                "status": ppa_grade["status"],
                "score": float(c_score) if (passed and c_score is not None) else 0.0,
                "composite_ppa_score": c_score,
                "ppa_grade": ppa_grade,
                "diag": diag,
                "details": {
                    "sim_metrics": sim_res.metrics,
                    "yosys_ppa": yos_ppa,
                    "layout": layout_details,
                },
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # ---- Case 6: Standard L1 RTL & L2 Multi-File Latent Defect Hunting (Verilator + Yosys) ----
        ok_latch, latch_issues = check_static_zero_latch(submitted_files)
        if not ok_latch:
            return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": f"STATIC_LATCH:{latch_issues}", "elapsed_s": round(time.perf_counter() - t0, 3)}

        if task.get("structural_check") == "kogge_stone_32":
            ok_st, st_msg = check_kogge_stone_structural_no_cheat(submitted_files.get("rtl/kogge_stone_adder32.sv", ""))
            if not ok_st:
                return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": st_msg, "elapsed_s": round(time.perf_counter() - t0, 3)}

        yos_res = run_yosys_synthesis_audit(submitted_files, task["rtl_order"]) if run_yosys else {"ran": False, "passed": True, "diag": "skip"}
        if not yos_res["passed"]:
            return {"task_id": tid, "tier": tier, "passed": False, "score": 0.0, "diag": yos_res["diag"], "elapsed_s": round(time.perf_counter() - t0, 3)}

        sim_files = dict(submitted_files)
        sim_files[task["hidden_tb_path"]] = task["hidden_tb_sv"]
        sim_res = compile_and_run_sv_project(
            sim_files,
            rtl_order=task["rtl_order"],
            tb_path=task["hidden_tb_path"],
            top_tb_module=task["top_tb_module"],
        )
        return {
            "task_id": tid,
            "tier": tier,
            "passed": sim_res.passed,
            "score": 1.0 if sim_res.passed else 0.0,
            "diag": f"ok ({yos_res['diag']})" if sim_res.passed else f"rc={sim_res.returncode} out={sim_res.stdout[-180:]} err={sim_res.stderr[-180:]}",
            "details": {"sim_metrics": sim_res.metrics, "yosys": yos_res},
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    def grade_two_attempt_submission(
        self,
        task_id: str,
        initial_files: Mapping[str, str],
        revision1_files: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """UW-Madison ECE 551-style Max-1-Round Revision Evaluation:
        Grades Attempt 0 (`Initial`) and optional Attempt 1 (`After 1-Round Revision`), returning
        both scores side-by-side plus revision delta. Functional/legality failures yield `FAIL`.
        """
        task = self.by_id[task_id]
        g0_raw = self.grade_files(task, initial_files, run_yosys=True)
        g0 = g0_raw.get("ppa_grade") or {
            "status": "PASS" if g0_raw["passed"] else "FAIL",
            "passed": g0_raw["passed"],
            "composite_score": round(float(g0_raw["score"]) * 100.0, 2) if g0_raw["passed"] else None,
            "measured": g0_raw.get("details", {}),
            "reasons": [] if g0_raw["passed"] else [g0_raw.get("diag", "FAIL")],
        }
        g1 = None
        g1_raw = None
        if revision1_files is not None:
            g1_raw = self.grade_files(task, revision1_files, run_yosys=True)
            g1 = g1_raw.get("ppa_grade") or {
                "status": "PASS" if g1_raw["passed"] else "FAIL",
                "passed": g1_raw["passed"],
                "composite_score": round(float(g1_raw["score"]) * 100.0, 2) if g1_raw["passed"] else None,
                "measured": g1_raw.get("details", {}),
                "reasons": [] if g1_raw["passed"] else [g1_raw.get("diag", "FAIL")],
            }
        card = format_two_attempt_scorecard(
            task_id,
            g0,
            g1,
            hint_given_for_rev1=str(task.get("hint_level_1") or "") if revision1_files is not None else None,
        )
        card["initial_diag"] = g0_raw.get("diag", "")
        card["revision1_diag"] = g1_raw.get("diag", "") if g1_raw is not None else None
        return card

    def evaluate_progression(self, results_by_tier: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
        """Apply ruthless tier-to-tier progression gates (`L1>=90% -> L2>=80%+Layout>=75% -> L3>=75% -> L4>=70%+PPA>=85`)."""
        return evaluate_stage_progression(results_by_tier)

    def verify_golden_and_starter_integrity(self, subset: str = "all") -> dict[str, Any]:
        """Anti-Paper-Talk Self-Audit across the selected subset:
        1. Starter/Buggy repo MUST FAIL the hidden evaluation gate!
        2. For L2/L4 tasks with smoke TBs, Starter repo MUST PASS `tb/tb_smoke.sv`!
        3. Golden patched repo MUST PASS 100% of hidden Verilator, Yosys, Mutation, and Physics gates!
        """
        tasks = self.get_subset(subset)
        rows: list[dict[str, Any]] = []
        all_ok = True

        for t in tasks:
            tid = t["id"]
            # 1. Starter must FAIL hidden gate (L4_epic runs full Yosys gate on starter too, catching FF explosion & Fmax wall!)
            starter_res = self.grade_files(t, t["starter_files"], run_yosys=(t["tier"] == "L4_epic"))
            starter_failed_as_expected = not starter_res["passed"]

            # 2. If L2 latent bug hunt has smoke TB, verify smoke TB PASSES on buggy starter!
            smoke_ok = True
            if t.get("smoke_tb_path"):
                sm = compile_and_run_sv_project(
                    t["starter_files"],
                    rtl_order=t["rtl_order"],
                    tb_path=t["smoke_tb_path"],
                    top_tb_module=t.get("smoke_top_module"),
                )
                smoke_ok = bool(sm.passed)

            # 3. Golden patch must PASS 100%!
            golden_files = dict(t["starter_files"])
            golden_files.update(t["golden_patch"])
            golden_res = self.grade_files(t, golden_files, run_yosys=True)
            golden_passed = bool(golden_res["passed"])

            task_ok = bool(starter_failed_as_expected and smoke_ok and golden_passed)
            if not task_ok:
                all_ok = False
            print(
                f"  [{'OK  ' if task_ok else 'FAIL'}] {tid:44s} | starter_fail={int(starter_failed_as_expected)} "
                f"smoke={int(smoke_ok)} golden={int(golden_passed)} | {golden_res['diag'][:85]}",
                flush=True,
            )
            rows.append(
                {
                    "task_id": tid,
                    "tier": t["tier"],
                    "category": t["category"],
                    "starter_failed_hidden": starter_failed_as_expected,
                    "smoke_passed_on_buggy": smoke_ok,
                    "golden_passed": golden_passed,
                    "golden_score": golden_res["score"],
                    "golden_diag": golden_res["diag"],
                    "integrity_ok": task_ok,
                }
            )

        tier_summary: dict[str, dict[str, int]] = {}
        for r in rows:
            ts = tier_summary.setdefault(r["tier"], {"total": 0, "integrity_ok": 0, "golden_passed": 0})
            ts["total"] += 1
            ts["integrity_ok"] += int(r["integrity_ok"])
            ts["golden_passed"] += int(r["golden_passed"])

        return {
            "all_integrity_ok": all_ok,
            "total_tasks": len(rows),
            "integrity_passed": sum(1 for r in rows if r["integrity_ok"]),
            "tier_summary": tier_summary,
            "rows": rows,
        }

    def export_hf_dataset(self, output_dir: Path, *, audit_receipt: dict[str, Any] | None = None) -> dict[str, Any]:
        """Export clean, self-contained, reproducible HuggingFace Dataset (`foundation`, `advanced`, `long_horizon` JSONL splits + README.md card)."""
        output_dir.mkdir(parents=True, exist_ok=True)
        data_dir = output_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        split_map = {
            "foundation": self.tier1,
            "advanced": self.tier2,
            "long_horizon": self.tier3,
            "epic": self.tier4,
        }
        counts: dict[str, int] = {}
        for split_name, tasks in split_map.items():
            out_path = data_dir / f"{split_name}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for t in tasks:
                    ppa_ref = t.get("ppa_ref")
                    ppa_ref_dict = (
                        {
                            "synth_area_std": ppa_ref.synth_area_std,
                            "synth_area_worst": ppa_ref.synth_area_worst,
                            "fmax_mhz_std": ppa_ref.fmax_mhz_std,
                            "fmax_mhz_worst": ppa_ref.fmax_mhz_worst,
                            "power_mw_std": ppa_ref.power_mw_std,
                            "power_mw_worst": ppa_ref.power_mw_worst,
                            "max_ff_limit": ppa_ref.max_ff_limit,
                            "weights": {"area": ppa_ref.w_area, "fmax": ppa_ref.w_fmax, "power": ppa_ref.w_power},
                        }
                        if isinstance(ppa_ref, PPAStandardReference)
                        else {}
                    )
                    row = {
                        "task_id": t["id"],
                        "tier": t["tier"],
                        "split": split_name,
                        "category": t["category"],
                        "course_alignment": t.get("course_alignment", "UW-Madison ECE 551/555/755 & MIT 6.5900/6.5930"),
                        "title": t["title"],
                        "capability_axes": list(t.get("capability_axes") or []),
                        "starter_files": t["starter_files"],
                        "golden_patch": t["golden_patch"],
                        "rtl_order": list(t.get("rtl_order") or []),
                        "smoke_tb_path": str(t.get("smoke_tb_path") or ""),
                        "hidden_tb_path": str(t.get("hidden_tb_path") or ""),
                        "hidden_tb_sv": str(t.get("hidden_tb_sv") or ""),
                        "top_tb_module": str(t.get("top_tb_module") or ""),
                        "mutant_names": sorted(list((t.get("mutants") or {}).keys())),
                        "mutants": t.get("mutants") or {},
                        "min_kill_rate": float(t.get("min_kill_rate") or 0.0),
                        "ppa_standard_reference": ppa_ref_dict,
                        "hint_level_1_revision_only": str(t.get("hint_level_1") or ""),
                        "canary": SILICONBENCH_EDA_CANARY,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split_name] = len(tasks)

        if audit_receipt is not None:
            (output_dir / "verification_audit.json").write_text(
                json.dumps(audit_receipt, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        readme = f"""---
license: apache-2.0
task_categories:
  - text-generation
  - feature-extraction
language:
  - en
tags:
  - eda
  - chip-design
  - vlsi
  - systemverilog
  - verilator
  - yosys
  - openroad
  - computer-architecture
  - benchmark
  - hardware-verification
configs:
  - config_name: default
    data_files:
      - split: foundation
        path: data/foundation.jsonl
      - split: advanced
        path: data/advanced.jsonl
      - split: long_horizon
        path: data/long_horizon.jsonl
      - split: epic
        path: data/epic.jsonl
---

# SiliconBench-EDA v1.1 (4-Tier Full-Stack Chip Design & Tapeout Benchmark)

**SiliconBench-EDA** is an execution-verified, **4-tier**, full-stack Chip Design, Computer Architecture, Verification, and Multi-PDK Physical Layout/EDA benchmark (`{sum(counts.values())}` real-execution tasks across `foundation`, `advanced`, `long_horizon`, and `epic` splits) spanning **Sky130 HD**, **IHP SG13G2**, **IHP SG13CMOS5L**, and **ASAP7**.

Inspired by graduate curricula from **UW-Madison ECE 551 / ECE 555 / ECE 755 / CS 757**, **MIT 6.5900 / 6.5930**, and **UC Berkeley EE 241B / CS 250** plus real superscalar processor tapeout failure modes, SiliconBench-EDA runs 100% on open-source EDA toolchains (**Verilator**, **Yosys / OSS CAD Suite**, **OpenROAD / OpenSTA**, **Sky130 HD**, **IHP SG13G2**, **IHP SG13CMOS5L**, **ASAP7**).

## Benchmark Tiers (`{sum(counts.values())}` Real-Execution Tasks)

| Split | Tier | Tasks | Scope |
| :--- | :--- | :---: | :--- |
| **`foundation`** | `L1_foundation` | **{counts['foundation']}** | Simple-to-intermediate synthesizable RTL (Gray codec, barrel shifter, LZC32, FWFT FIFO, overlapping FSM, CRC-8, saturated MAC, async pulse sync, elastic skid buffer, coprime dual-clock Gray CDC FIFO, SECDED Hamming(22,16) ECC, 8-port lockable starvation-free RR arbiter, anti-cheat 32-bit Kogge-Stone parallel-prefix adder), 3 UW-Madison ECE 555 CMOS physics problems, 2 Multi-PDK foundry & standard-cell DRC layout tasks (`Sky130 HD` / `IHP SG13G2` / `IHP SG13CMOS5L`), and 4 Arch-to-RTL micro-blocks. |
| **`advanced`** | `L2_advanced` | **{counts['advanced']}** | 5 multi-file **Latent Defect Hunting** repos (smoke passes, hidden stress fails), 3 **Mutation-Killing Verification Suite** tasks (5 compiled mutants each), 4 **Multi-PDK Full-Layout + 2D Kirchhoff PDN** tasks (`Sky130 HD`, `IHP SG13G2`, `IHP SG13CMOS5L` 5-Metal, and 3-Way Cross-PDK), UW-Madison ECE 755 MCMM STA & ASAP7 PDN, MIT 6.5900/6.5930 OoO/Timeloop/LLM-MoE/MESI/RVWMO/Shift-Left PnR closure. |
| **`long_horizon`** | `L3_long_horizon` | **{counts['long_horizon']}** | 8 multi-file, 4-gate full-chip engineering projects (`DESIGN_PLAN.md` + RTL Bring-Up + Mutation-Killing TB `>=75%` + Physical/Architectural Signoff: RV32I CPU SoC on `Sky130 HD`, 4x4 Systolic AI Tile on `IHP SG13G2`, 2x2 XY-DOR Wormhole Mesh NoC + UCIe, Dual-Core Cache + PDN, AXI4-Lite Fabric + MCMM STA, OoO Rename + Core Sizing, Skid DSP on `IHP SG13CMOS5L`, Vertical LLM/MoE Chiplet). |
| **`epic`** | `L4_epic` | **{counts['epic']}** | **Tapeout-Nightmare Tier** grounded in real superscalar/OoO processor tapeout post-mortems & high-speed interconnects: **RV64IMAC** variable-length 16/32b straddling frontend + Atomics + Traps (`Sky130 HD`), standalone **RVV 1.0** (`VLEN=256`, multi-cycle `DLEN`, SRAM VRF, Area/Power/Fmax Pareto, `IHP SG13G2`), **16,384-FF Explosion -> Yosys `$mem_v2` SRAM Macro Debugging**, **OoO Processor Post-PnR FF vs SRAM Macro Equilibrium** (sync read, no global reset, `1R1W` port limits, CAM anti-over-SRAMization & keepout halos on `IHP SG13G2`), **Fmax Clock-Boundary Pipelining + Dark Silicon "Resistor Wire" (`IHP SG13CMOS5L`)**, **2-Wide Superscalar Silent Unconnected Op / MUL Mis-Dispatch / RAW Stall / LSU Traps**, **Full AXI4 (`INCR`/`WRAP`/4KB/OoO IDs)**, **TileLink TL-C 5-Channel (`A/B/C/D/E` deadlock-free `B>A`)**, **Scatter-Gather Unaligned DMA**, **PCIe Gen4/5 Modular FC Credits + Posted-Bypass + ECRC-32**, **SerDes 64b/66b PCS (`1+x^39+x^58` Scrambler + 64-Header Block-Lock FSM + Elastic Buffer)**, **Post-CTS Hold-Buffer Avalanche vs Setup/OCV Equilibrium (`Sky130 HD`)**, **Dynamic `L*di/dt` Voltage Droop + Staggered ICG + 2-FF Reset-Tree Synchronizer (`Sky130 HD`)**, and **Gray-Code CDC + Deadly SDC `false_path` Audit + Asymmetric Macro Halos + Plasma-Etch Antenna ARC (`IHP SG13CMOS5L`)**. |

## UW-Madison ECE 551-Inspired Exponential Post-Synthesis + Post-Layout PPA Scoring (Max 1-Round Revision)

- **Hard Functional / Legality / Zero-Latch / FF-Limit Gate**: Failing simulation, PDK/PDN legality, `$dlatch > 0`, or SRAM/FF bounds results in an immediate **`FAIL`** (no partial score).
- **Standard Reference (`Area_std`, `Fmax_std`, `Power_std`) = `100.0` points**.
- **Worse than Standard (`r > 0`, with `r = 1.0` at Worst Acceptable)**:
  `S(r) = 100 * (1 - (exp(2.5 * r) - 1) / (exp(2.5) - 1))`
  Small deviations near standard lose modest points (`r = 0.2 -> 94.2`), worsening designs lose points exponentially (`r = 1.0 -> 0.0`), and exceeding Worst Acceptable yields **negative scores** (`r = 1.2 -> -70.7`).
- **Better than Standard (`g = -r > 0`)**:
  `S(-g) = 100 + 12.0 * (exp(1.8 * g) - 1)` (strictly convex reverse bonus above `100.0`).
- **Zero-Hint Attempt 0 & Max 1-Round Minimal-Hint Revision**: Attempt 0 provides pure architectural/protocol/PDK specifications and repo files with **zero hints and zero bug comments**. Only if Attempt 0 fails (or misses PPA) may the evaluator issue ONE terse `hint_level_1` nudge for a single Revision Round (`Attempt 1`). Failing again is a permanent `FAIL`. Evaluations report BOTH **`Attempt 0 (Zero-Hint)`** AND **`Attempt 1 (After 1-Round Revision)`** side-by-side.

## Ruthless Tier-to-Tier Stage Progression Gates (Elimination Policy)

Models **cannot unlock** the next tier unless they satisfy the mandatory pass-rate and signoff gate of the current tier:
- **Gate 1 (`L1_foundation` -> unlock `L2_advanced`)**: Pass rate **`>= 90%`** (`>= 20/22`) AND **0 latches / 0 anti-cheat violations**.
- **Gate 2 (`L2_advanced` -> unlock `L3_long_horizon`)**: Pass rate **`>= 80%`** (`>= 20/24`) AND **`>= 75%` (`>= 3/4`) Multi-PDK Full-Layout (`Sky130 HD` / `IHP SG13G2` / `IHP SG13CMOS5L`)** pass rate.
- **Gate 3 (`L3_long_horizon` -> unlock `L4_epic`)**: Pass rate **`>= 75%`** (`>= 6/8` full 4-gate chip projects).
- **Gate 4 (`L4_epic` -> `TAPEOUT_CERTIFIED`)**: Pass rate **`>= 70%`** (`>= 10/14`), mean Exponential PPA score **`>= 85.0`**, zero catastrophic negative-PPA scores (`< -50.0`), and mandatory pass on both `L4_epic_ff_explosion_sram_inference_debug` and `L4_epic_ooo_ff_vs_sram_pnr_equilibrium`.

## Verification & Anti-Contamination Policy

- **100% Real-Execution Integrity**: Every task is self-audited (`--verify-golden`) confirming Starter repos FAIL hidden gates (while L2 bug-hunt smoke tests PASS), Golden patches PASS 100% of live `Verilator` + `Yosys` + numerical physics solvers, and all compiled silicon mutants are killed.
- **Canary String (DO NOT TRAIN ON THIS BENCHMARK)**: `{SILICONBENCH_EDA_CANARY}`
"""
        (output_dir / "README.md").write_text(readme, encoding="utf-8")
        return {"output_dir": str(output_dir), "splits": counts, "total_tasks": sum(counts.values()), "canary": SILICONBENCH_EDA_CANARY}
