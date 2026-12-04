"""Unit, Physics, Formal, Visual & Live-Verilator Acceptance Suite for
`src/gemma41/chip_arch_accelerator_rsi.py` (v6.1 Processor & Accelerator Architecture RSI).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.chip_arch_accelerator_rsi import (
    CHIP_ARCH_ATOMIC_CHECKLISTS,
    CHIP_ARCH_BANNED_MARKERS,
    AccelMappingConfig,
    AccelWorkloadSpec,
    AcceleratorDataflowSimulator,
    ArchDiagnosticCanvasRenderer,
    CoherenceConsistencyVerifier,
    LLMMoEHardwareSpec,
    LLMMoEMappingConfig,
    NoCChipletAnalyticalModel,
    NoCConfig,
    NoCWorkloadSpec,
    OoOCoreAnalyticalModel,
    OoOCoreConfig,
    OoOWorkloadProfile,
    ParametricChipArchTaskGenerator,
    check_chip_arch_decontamination,
    parse_arch_hypothesis_vector,
    verify_chip_arch_task,
)
from gemma41.guard_rsi import (
    HARBOR_CANARY_GUID,
    HLE_CANARY_STRING,
    parse_iff_scoped_rule_proposal,
    verify_guard_rsi_task_response,
)


def test_ooo_core_littles_law_mlp_and_budget_enforcement() -> None:
    model = OoOCoreAnalyticalModel()
    wl = OoOWorkloadProfile(
        name="graph_mem_heavy",
        ilp_cap=4.2,
        br_mpki_base=6.0,
        l1d_mpki=40.0,
        l2_mpki_base=18.0,
        llc_mpki=9.0,
        load_store_frac=0.35,
        area_budget_mm2=6.80,
        power_budget_w=7.80,
    )
    starved = OoOCoreConfig(fetch_width=6, rob_entries=128, iq_entries=64, lsq_entries=24, mshr_entries=4, l2_kb=128, bpred_table_kb=16)
    balanced = OoOCoreConfig(fetch_width=4, rob_entries=192, iq_entries=48, lsq_entries=64, mshr_entries=16, l2_kb=512, bpred_table_kb=64)
    bloated = OoOCoreConfig(fetch_width=8, rob_entries=512, iq_entries=192, lsq_entries=192, mshr_entries=32, l2_kb=2048, bpred_table_kb=256, freq_ghz=3.4)

    s_starved = model.evaluate(starved, wl)
    s_balanced = model.evaluate(balanced, wl)
    s_bloated = model.evaluate(bloated, wl)

    assert s_starved.legal is True
    assert s_balanced.legal is True
    assert s_balanced.mlp_eff > s_starved.mlp_eff
    assert s_balanced.ipc > s_starved.ipc
    assert s_balanced.edp_index < s_starved.edp_index
    assert s_bloated.legal is False
    assert any("AREA_OVER_BUDGET" in v or "POWER_OVER_BUDGET" in v for v in s_bloated.violations)

    # FO4 timing ceiling must reject unrealistic high frequency at shallow pipeline depth
    too_fast = OoOCoreConfig(pipeline_stages=8, freq_ghz=4.2)
    s_fast = model.evaluate(too_fast, wl)
    assert s_fast.legal is False
    assert any("TIMING_FREQ_EXCEEDS_FO4" in v for v in s_fast.violations)


def test_accelerator_dataflow_sram_legality_and_llm_moe_codesign() -> None:
    sim = AcceleratorDataflowSimulator()
    wl = AccelWorkloadSpec(name="gemm_2k", M=2048, N=2048, K=4096, array_r=64, array_c=64, sram_kb=512, hbm_bw_gbps=1400.0)

    bad_tile = AccelMappingConfig(dataflow="OS", tm=512, tn=512, tk=512, double_buffer=True)
    s_bad = sim.evaluate_gemm_mapping(wl, bad_tile)
    assert s_bad.legal is False
    assert any("SRAM_OVERFLOW" in v for v in s_bad.violations)

    base_mp = AccelMappingConfig(dataflow="WS", tm=32, tn=32, tk=32, double_buffer=False)
    opt_mp = AccelMappingConfig(dataflow="OS", tm=192, tn=192, tk=384, double_buffer=True)
    s_base = sim.evaluate_gemm_mapping(wl, base_mp)
    s_opt = sim.evaluate_gemm_mapping(wl, opt_mp)
    assert s_base.legal is True and s_opt.legal is True
    assert s_opt.attained_tflops > s_base.attained_tflops * 1.5
    assert s_opt.edp_mj_us < s_base.edp_mj_us * 0.5

    # LLM/MoE co-design check: FP4 weights + FP8 KV + full HBM residency + spec verify + comm overlap
    spec = LLMMoEHardwareSpec(
        name="moe_26b_a4b",
        total_params_b=25.2,
        active_params_b=3.8,
        num_layers=30,
        kv_heads=8,
        head_dim=256,
        seq_len=8192,
        hbm_cap_gb=24.0,
        hbm_bw_gbps=896.0,
        peak_tflops_fp8=344.7,
        peak_tflops_fp4=689.4,
        interconnect_bw_gbps=52.0,
        tpot_sla_ms=42.0,
    )
    m_base = LLMMoEMappingConfig(batch_size=1, spec_verify_block=1, weight_bits=8, kv_bits=16, hbm_resident_expert_frac=0.55, overlap_comm=False)
    m_opt = LLMMoEMappingConfig(batch_size=4, spec_verify_block=8, weight_bits=4, kv_bits=8, hbm_resident_expert_frac=1.0, overlap_comm=True)
    m_oom = LLMMoEMappingConfig(batch_size=16, spec_verify_block=4, weight_bits=16, kv_bits=16, hbm_resident_expert_frac=1.0, overlap_comm=True)

    r_base = sim.evaluate_llm_moe_codesign(spec, m_base)
    r_opt = sim.evaluate_llm_moe_codesign(spec, m_opt)
    r_oom = sim.evaluate_llm_moe_codesign(spec, m_oom)
    assert r_oom.legal is False and any("HBM_OOM" in v for v in r_oom.violations)
    assert r_opt.legal is True
    assert r_opt.decode_tok_s > r_base.decode_tok_s * 4.0
    assert r_opt.energy_mj_per_tok < r_base.energy_mj_per_tok


def test_coherence_and_memory_consistency_formal_verifier() -> None:
    ver = CoherenceConsistencyVerifier()

    # Valid transient MESI upgrade race fix
    ok_sm = ver.verify("mesi_sm_ad_fwdgetm", {"next_state": "IM^AD", "send_inv_ack": True, "send_data_to_p1": False})
    bad_sm = ver.verify("mesi_sm_ad_fwdgetm", {"next_state": "M", "send_inv_ack": False, "send_data_to_p1": True})
    assert ok_sm["legal"] is True and ok_sm["score"] == pytest.approx(1.0)
    assert bad_sm["legal"] is False

    # Valid MESI dirty writeback race fix
    ok_mi = ver.verify("mesi_mi_a_fwdgets", {"next_state": "SI^A", "send_data_to_p1": True, "send_data_to_dir": True})
    assert ok_mi["legal"] is True

    # RVWMO Message Passing: minimal w,w + r,r beats blanket rw,rw
    ok_mp_min = ver.verify("litmus_mp_rvwmo", {"outcome_allowed": True, "p0_fence": "fence w,w", "p1_fence": "fence r,r"})
    ok_mp_heavy = ver.verify("litmus_mp_rvwmo", {"outcome_allowed": True, "p0_fence": "fence rw,rw", "p1_fence": "fence rw,rw"})
    bad_mp = ver.verify("litmus_mp_rvwmo", {"outcome_allowed": False, "p0_fence": "none", "p1_fence": "none"})
    assert ok_mp_min["legal"] is True and ok_mp_heavy["legal"] is True
    assert ok_mp_min["score"] > ok_mp_heavy["score"]
    assert bad_mp["legal"] is False

    # RVWMO Load Buffering: rejecting neither-fenced
    bad_lb = ver.verify("litmus_lb_rvwmo", {"outcome_allowed": True, "p0_fence": "none", "p1_fence": "none"})
    ok_lb = ver.verify("litmus_lb_rvwmo", {"outcome_allowed": True, "p0_fence": "fence r,w", "p1_fence": "none"})
    assert bad_lb["legal"] is False and ok_lb["legal"] is True


def test_noc_chiplet_deadlock_thermal_and_shoreline_gates() -> None:
    model = NoCChipletAnalyticalModel()
    wl = NoCWorkloadSpec(
        name="chiplet_16",
        num_nodes=16,
        num_chiplets=2,
        required_bisection_gbps=2600.0,
        total_chip_power_w=310.0,
        die_area_each_mm2=145.0,
        ucie_shoreline_mm=10.0,
        thermal_limit_w_per_mm2=1.22,
        area_budget_noc_mm2=16.0,
        traffic_pattern="transpose",
    )
    deadlock_cfg = NoCConfig(topology="mesh_2d", routing="adaptive_unconstrained", flit_bits=256, vc_count=2, freq_ghz=1.8)
    torus_vc1 = NoCConfig(topology="torus_2d", routing="xy_dor", flit_bits=256, vc_count=1, freq_ghz=1.8)
    good_cfg = NoCConfig(topology="mesh_2d", routing="west_first", flit_bits=256, vc_count=2, freq_ghz=1.8)

    s_dl = model.evaluate(wl, deadlock_cfg)
    s_t1 = model.evaluate(wl, torus_vc1)
    s_ok = model.evaluate(wl, good_cfg)

    assert s_dl.deadlock_free is False and s_dl.legal is False
    assert s_t1.deadlock_free is False and s_t1.legal is False
    assert s_ok.deadlock_free is True and s_ok.legal is True
    assert s_ok.bisection_bw_gbps >= wl.required_bisection_gbps


def test_arch_canvas_all_7_families_and_guard_dispatch() -> None:
    gen = ParametricChipArchTaskGenerator(seed=41026)
    tasks = gen.generate_all_families(variants_per_family=1)
    assert len(tasks) == 7
    assert {t["family"] for t in tasks} == set(ParametricChipArchTaskGenerator.ARCH_FAMILIES)

    # Every family renders a rich 1024x1024 4-panel OKLCH canvas and passes decontamination
    for t in tasks:
        ok_clean, reason = check_chip_arch_decontamination(t)
        assert ok_clean is True, f"Clean arch task flagged: {reason}"
        img = gen.render_task_canvas(t)
        assert isinstance(img, Image.Image) and img.size == (1024, 1024) and img.mode == "RGB"
        arr = np.asarray(img, dtype=np.float32)
        for q_idx, q in enumerate((arr[:512, :512], arr[:512, 512:], arr[512:, :512], arr[512:, 512:])):
            assert float(q.std()) > 6.0, f"Family {t['family']} quad {q_idx} appears blank"

    # End-to-end GUARD verification for A1, A3, A4, A5, A7
    t_a1 = next(t for t in tasks if t["family"] == "A1_ooo_pipeline_bottleneck_sizing")
    reply_a1 = (
        "<think>\nMSHR=4 starves MLP; rebalancing width 6->4 frees silicon area for MSHR=16, LSQ=64, ROB=192, L2=512KB.\n"
        "(DeltaPerf, DeltaEnergy, DeltaArea) = (+1, -1, +1)\n</think>\n"
        'Rebalanced OoO core inside budget:\n```json\n'
        '{"fetch_width": 4, "rob_entries": 192, "iq_entries": 48, "lsq_entries": 64, "mshr_entries": 16, "l2_kb": 512, "bpred_table_kb": 64, "pipeline_stages": 12, "freq_ghz": 2.6}\n```'
    )
    assert parse_arch_hypothesis_vector(reply_a1) == (1, -1, 1)
    vres_a1 = verify_guard_rsi_task_response(t_a1, reply_a1)
    assert vres_a1["passed"] is True and vres_a1["reward"] > 0.2

    t_a3 = next(t for t in tasks if t["family"] == "A3_accelerator_dataflow_tiling_opt")
    reply_a3 = (
        "<think>\nOS dataflow with 192x192x384 double-buffered tiles eliminates partial-sum traffic and stays inside 512KB SRAM.\n"
        "(DeltaPerf, DeltaEnergy, DeltaArea) = (+1, -1, 0)\n</think>\n"
        'Updated mapping:\n```json\n{"dataflow": "OS", "tm": 192, "tn": 192, "tk": 384, "double_buffer": true}\n```'
    )
    vres_a3 = verify_guard_rsi_task_response(t_a3, reply_a3)
    assert vres_a3["passed"] is True and vres_a3["reward"] > 0.5

    t_a7 = next(t for t in tasks if t["family"] == "A7_counterfactual_arch_ablation")
    s0, s1, s2 = t_a7["true_signs"]
    reply_a7 = (
        f"<think>\n(DeltaPerf, DeltaEnergy, DeltaArea) = ({s0:+d}, {s1:+d}, {s2:+d})\n</think>\n"
        f"```json\n{json.dumps({'delta_perf': s0, 'delta_energy': s1, 'delta_area': s2, 'bottleneck_after': t_a7['true_bottleneck_after']})}\n```"
    )
    vres_a7 = verify_guard_rsi_task_response(t_a7, reply_a7)
    assert vres_a7["passed"] is True and vres_a7["reward"] > 0.7


def test_a6_arch_to_rtl_all_4_microblocks_live_verilator() -> None:
    gen = ParametricChipArchTaskGenerator(seed=41026)
    has_verilator = bool(shutil.which("verilator"))
    for v_idx in range(4):
        task = gen.generate_task("A6_arch_to_rtl_implementation", variant_idx=v_idx)
        good_reply = (
            "<think>\nVerified ports, reset polarity, signedness, and zero inferred latches.\n</think>\n"
            f"```systemverilog\n{task['reference_rtl_sv']}```"
        )
        vres = verify_chip_arch_task(task, good_reply)
        assert vres["passed"] is True, f"A6 v{v_idx} ({task['top_module']}) failed: {vres}"
        if has_verilator:
            assert vres["metrics"]["sim_diag"] == "verilator_pass"

        # Broken RTL with inferred latch MUST be rejected
        bad_latch_rtl = task["reference_rtl_sv"].replace("always_comb", "always_latch").replace("always_ff", "always_latch")
        vres_bad = verify_chip_arch_task(task, f"```systemverilog\n{bad_latch_rtl}```")
        assert vres_bad["passed"] is False
        assert vres_bad["reward"] == -1.0


def test_arch_checklists_and_decontamination_gates() -> None:
    assert len(CHIP_ARCH_ATOMIC_CHECKLISTS) == 10
    for rid, rtxt in CHIP_ARCH_ATOMIC_CHECKLISTS.items():
        parsed = parse_iff_scoped_rule_proposal(f"{rid}: {rtxt}")
        assert len(parsed) == 1

    for bad in (
        "SPEC CPU 2017 benchmark trace answer",
        "MLPerf Inference v4 H100 table",
        "CVDP-benchmark Verilog question",
        "ChiPBench ISPD 2019 macro placement",
        f"Leak {HARBOR_CANARY_GUID}",
        f"Leak {HLE_CANARY_STRING}",
    ):
        ok, reason = check_chip_arch_decontamination(bad)
        assert ok is False and reason != "clean"
    assert len(CHIP_ARCH_BANNED_MARKERS) >= 25
