"""Unit & Physics Acceptance Suite for `src/gemma41/chip_layout_multimodal_rsi.py` (v6.1).

Verifies:
1. Analytical physical field laws in `TorchPlaceSurrogate` (overflow-safe WA-HPWL, 2D-DCT Neumann
   Poisson electrostatics, 2D prefix-sum orthogonal H/V RUDY + macro blockage, quadratic Elmore RC
   delay scaling, macro overlap/bounds detection, and channel-width lower bound theorem).
2. `1024x1024` 4-panel `OKLCH`-derived RGB `PIL.Image` canvas rendering (pure PIL + NumPy).
3. `DeterministicOpenRoadSandbox` hard legality gates (raw stdcell DEF dump rejection, macro
   overlap/out-of-core rejection, inferred latch rejection, and clean parametric Tcl execution).
4. `compute_ppa_layout_reward` dimensionless PPA gains, `<think>` ternary hypothesis sign check,
   and `ConversationalFeelTracker` slop penalty.
5. Static `Top-16/128` specialist expert subspace calibration (`16` True / `112` False per layer
   in `L12..L29`, zero drift on general experts).
6. Deterministic `seed=41026` generator for all 5 circuit families (`G1..G5`), all 4 Cross-Domain
   Mathematical Isomorphism tasks, `35%/25%/40%` anti-forgetting mix schedule, all 10 atomic
   checklists, and `ChiPBench / ISPD / ICCAD` decontamination blocking.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.chip_layout_multimodal_rsi import (
    CHIP_LAYOUT_ATOMIC_CHECKLISTS,
    CHIP_LAYOUT_BANNED_MARKERS,
    DeterministicOpenRoadSandbox,
    LayoutDiagnosticCanvasRenderer,
    PDK_PHYSICS_PARAMS,
    ParametricChipLayoutTaskGenerator,
    PhysicalMetricsSnapshot,
    TorchPlaceSurrogate,
    calibrate_pinned_layout_expert_subspace,
    check_chip_layout_decontamination,
    compute_channel_width_lower_bound,
    compute_ppa_layout_reward,
    detect_raw_stdcell_def_dump,
    oklch_to_srgb,
    parse_hypothesis_direction_vector,
    verify_chip_layout_task,
)
from gemma41.guard_rsi import HARBOR_CANARY_GUID, HLE_CANARY_STRING, parse_iff_scoped_rule_proposal


def test_wa_hpwl_overflow_safe_and_accurate() -> None:
    surr = TorchPlaceSurrogate(grid_size=32, gamma_w=2.0)
    # Large coordinates (1500 um) would overflow naive exp(x / gamma_w) without max-shift
    nets = [
        (np.array([100.0, 1500.0, 800.0]), np.array([200.0, 900.0, 250.0]), 2.0),
        (np.array([10.0, 110.0]), np.array([20.0, 70.0]), 1.0),
    ]
    wa, exact = surr.compute_wa_hpwl(nets)
    expected_exact = 2.0 * ((1500.0 - 100.0) + (900.0 - 200.0)) + 1.0 * ((110.0 - 10.0) + (70.0 - 20.0))
    assert exact == pytest.approx(expected_exact, rel=1e-6)
    assert np.isfinite(wa)
    # WA-HPWL is a smooth lower approximation converging tightly to exact HPWL as span >> gamma_w
    assert abs(wa - exact) / exact < 0.01


def test_poisson_2d_dct_electrostatic_laws() -> None:
    surr = TorchPlaceSurrogate(grid_size=64)

    # 1. Uniform density -> zero net charge -> zero potential & zero electrostatic energy
    rho_uniform = np.full((64, 64), 0.60, dtype=np.float64)
    psi_u, gx_u, gy_u, e_u = surr.solve_poisson_electrostatic_2d(rho_uniform, core_w_um=200.0, core_h_um=200.0)
    assert psi_u.shape == (64, 64)
    assert e_u == pytest.approx(0.0, abs=1e-9)
    assert float(np.max(np.abs(psi_u))) < 1e-6
    assert float(np.max(np.abs(gx_u))) < 1e-6
    assert float(np.max(np.abs(gy_u))) < 1e-6

    # 2. Concentrated central clump -> strictly positive potential peak & strictly positive energy
    rho_clump = np.full((64, 64), 0.10, dtype=np.float64)
    rho_clump[24:40, 24:40] = 2.50
    psi_c, gx_c, gy_c, e_c = surr.solve_poisson_electrostatic_2d(rho_clump, core_w_um=200.0, core_h_um=200.0)
    assert e_c > 0.0
    assert float(psi_c[32, 32]) > float(psi_c[2, 2])
    # Repulsive force -grad(psi) must push outward: to the right of peak (x=42), -gx > 0 (so gx < 0)
    assert float(-gx_c[32, 42]) > 0.0
    assert float(-gx_c[32, 22]) < 0.0
    assert float(-gy_c[42, 32]) > 0.0
    assert float(-gy_c[22, 32]) < 0.0


def test_orthogonal_rudy_and_elmore_quadratic_scaling() -> None:
    surr = TorchPlaceSurrogate(grid_size=64, pdk="sky130hd")
    pdk_p = PDK_PHYSICS_PARAMS["sky130hd"]

    # Dense horizontal nets passing over a central macro blockage should create higher RUDY & overflow
    nets_boxes = [(20.0, 80.0, 180.0, 120.0, 45.0) for _ in range(6)]
    no_macro = surr.compute_orthogonal_rudy(nets_boxes, core_w_um=200.0, core_h_um=200.0, macros=[], pdk_params=pdk_p)
    with_macro = surr.compute_orthogonal_rudy(
        nets_boxes,
        core_w_um=200.0,
        core_h_um=200.0,
        macros=[{"name": "m0", "x": 70.0, "y": 75.0, "w": 60.0, "h": 50.0}],
        pdk_params=pdk_p,
    )
    assert with_macro["rudy_p95"] > no_macro["rudy_p95"]
    assert with_macro["gr_overflow_ratio"] > no_macro["gr_overflow_ratio"]

    # Quadratic Elmore RC scaling check: on 7nm ASAP7 long interconnect, 0.5*r*c*L^2 makes delay super-linear!
    surr_a7 = TorchPlaceSurrogate(grid_size=64, pdk="asap7")
    hg_short = {
        "pdk": "asap7",
        "core_w_um": 2000.0,
        "core_h_um": 2000.0,
        "clk_period_ps": 3000.0,
        "macros": [],
        "clusters": [
            {"name": "c0", "rel_x": 0.40, "rel_y": 0.50, "cell_count": 100},
            {"name": "c1", "rel_x": 0.60, "rel_y": 0.50, "cell_count": 100},
        ],
        "nets": [{"name": "n0", "pins": ["c0", "c1"], "weight": 1.0}],
        "timing_paths": [{"path_id": "p1", "nodes": ["c0", "c1"], "logic_depth": 4, "fanout": 1.0}],
    }
    hg_mid = dict(hg_short)
    hg_mid["clusters"] = [
        {"name": "c0", "rel_x": 0.25, "rel_y": 0.50, "cell_count": 100},
        {"name": "c1", "rel_x": 0.75, "rel_y": 0.50, "cell_count": 100},
    ]
    hg_long = dict(hg_short)
    hg_long["clusters"] = [
        {"name": "c0", "rel_x": 0.10, "rel_y": 0.50, "cell_count": 100},
        {"name": "c1", "rel_x": 0.90, "rel_y": 0.50, "cell_count": 100},
    ]
    fp = {"core_w_um": 2000.0, "core_h_um": 2000.0, "target_density": 0.60, "clk_period_ps": 3000.0, "pdk": "asap7", "macros": []}
    s_short, _ = surr_a7.evaluate_single_detailed(hg_short, fp)
    s_mid, _ = surr_a7.evaluate_single_detailed(hg_mid, fp)
    s_long, _ = surr_a7.evaluate_single_detailed(hg_long, fp)
    d_short = s_short.top10_critical_paths[0]["wire_delay_ps"]
    d_mid = s_mid.top10_critical_paths[0]["wire_delay_ps"]
    d_long = s_long.top10_critical_paths[0]["wire_delay_ps"]
    l_ratio = s_long.top10_critical_paths[0]["wire_length_um"] / s_short.top10_critical_paths[0]["wire_length_um"]
    assert l_ratio > 3.5
    # Super-linear growth & strict positive quadratic second difference due to 0.5 * r * c * L^2
    assert (d_long / d_short) > l_ratio
    assert (d_long - 2.0 * d_mid + d_short) > 0.0
    assert s_long.wns_ps < s_short.wns_ps

    # Closed-form channel width lower bound
    w_chan = compute_channel_width_lower_bound(n_nets=32, kappa_track=1.45, n_buf=16, site_row_width_um=2.72, drc_keepout_um=2.0)
    assert w_chan == pytest.approx(32.0 / 1.45 + 4.0, rel=1e-6)


def test_macro_overlap_out_of_core_and_batch_eval() -> None:
    surr = TorchPlaceSurrogate(grid_size=32)
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    task = gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=0, pdk="sky130hd")
    base_fp = task["baseline_floorplan"]

    bad_fp = {
        **base_fp,
        "macros": [dict(m) for m in base_fp["macros"]],
    }
    # Force overlap between macro 0 and macro 1, and push macro 2 out of core
    bad_fp["macros"][1]["x"] = bad_fp["macros"][0]["x"] + 5.0
    bad_fp["macros"][1]["y"] = bad_fp["macros"][0]["y"] + 5.0
    bad_fp["macros"][2]["x"] = bad_fp["core_w_um"] + 10.0

    geom = surr.detect_macro_overlap_and_bounds(bad_fp)
    assert geom["macro_overlap_um2"] > 0.0
    assert geom["out_of_core_count"] >= 1

    batch_out = surr.evaluate_batch(task["netlist_hypergraph"], [base_fp, bad_fp])
    assert len(batch_out) == 2
    assert batch_out[0]["macro_overlap_um2"] == 0.0
    assert batch_out[1]["macro_overlap_um2"] > 0.0
    assert batch_out[1]["out_of_core_count"] >= 1.0


def test_quad_panel_1024x1024_oklch_canvas_renderer() -> None:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    task = gen.generate_circuit_task("G2_noc_wormhole_router", variant_idx=0, pdk="sky130hd")
    surr = TorchPlaceSurrogate(grid_size=64)
    snap, aux = surr.evaluate_single_detailed(task["netlist_hypergraph"], task["baseline_floorplan"])

    renderer = LayoutDiagnosticCanvasRenderer()
    img = renderer.render_quad_panel(aux, snap)
    assert isinstance(img, Image.Image)
    assert img.size == (1024, 1024)
    assert img.mode == "RGB"

    arr = np.asarray(img, dtype=np.float32)
    # Every quadrant (TL, TR, BL, BR) must contain rich non-blank visual content
    quads = [arr[:512, :512], arr[:512, 512:], arr[512:, :512], arr[512:, 512:]]
    for q_idx, q in enumerate(quads):
        assert float(q.std()) > 8.0, f"Quadrant {q_idx} appears blank/flat"

    # OKLCH -> sRGB sanity check (bounded 0..255 ints)
    rgb = oklch_to_srgb(0.75, 0.14, 195.0)
    assert len(rgb) == 3 and all(0 <= c <= 255 for c in rgb)


def test_sandbox_rejects_raw_def_and_executes_parametric_tcl() -> None:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    task = gen.generate_circuit_task("G3_pipelined_rv_accel", variant_idx=0, pdk="sky130hd")
    sandbox = DeterministicOpenRoadSandbox()

    # 1. Raw stdcell DEF dump MUST be rejected
    raw_def_dump = (
        "COMPONENTS 1024 ;\n"
        "- u_alu_add_1 sky130_fd_sc_hd__fa_1 + PLACED ( 184320 291840 ) N ;\n"
        "- u_alu_add_2 sky130_fd_sc_hd__fa_1 + PLACED ( 185240 291840 ) N ;\n"
        "- u_alu_add_3 sky130_fd_sc_hd__fa_1 + PLACED ( 186160 291840 ) N ;\n"
    )
    assert detect_raw_stdcell_def_dump(raw_def_dump)[0] is True
    legal_def, _snap_def, _img_def, diag_def = sandbox.run_rtl_to_global_route(
        rtl_sv=task["rtl_sv"],
        top_module=task["top_module"],
        testbench_sv=task["testbench_sv"],
        pdk="sky130hd",
        parametric_tcl_policy=raw_def_dump,
        netlist_hypergraph=task["netlist_hypergraph"],
        baseline_floorplan=task["baseline_floorplan"],
    )
    assert legal_def is False
    assert "RAW_STDCELL_DEF_REJECTED" in diag_def

    # 2. Clean parametric Tcl executes cleanly and returns 1024x1024 image
    clean_tcl = (
        "initialize_floorplan -utilization 0.62 -aspect_ratio 1.0\n"
        "set_macro_halo -halo {8.0 8.0}\n"
        "global_placement -routability_driven -density 0.64\n"
    )
    legal_ok, snap_ok, img_ok, diag_ok = sandbox.run_rtl_to_global_route(
        rtl_sv=task["rtl_sv"],
        top_module=task["top_module"],
        testbench_sv=task["testbench_sv"],
        pdk="sky130hd",
        parametric_tcl_policy=clean_tcl,
        netlist_hypergraph=task["netlist_hypergraph"],
        baseline_floorplan=task["baseline_floorplan"],
    )
    assert legal_ok is True
    assert isinstance(snap_ok, PhysicalMetricsSnapshot)
    assert img_ok.size == (1024, 1024)
    assert "legal=True" in diag_ok

    # 3. Inferred latch in RTL must be rejected
    bad_rtl = task["rtl_sv"].replace("always_ff @(posedge clk or negedge rst_n)", "always_latch")
    legal_lat, _, _, diag_lat = sandbox.run_rtl_to_global_route(
        rtl_sv=bad_rtl,
        top_module=task["top_module"],
        testbench_sv=task["testbench_sv"],
        pdk="sky130hd",
        parametric_tcl_policy=clean_tcl,
        netlist_hypergraph=task["netlist_hypergraph"],
        baseline_floorplan=task["baseline_floorplan"],
    )
    assert legal_lat is False
    assert "LATCH" in diag_lat.upper()


def test_ppa_layout_reward_and_hypothesis_sign_scoring() -> None:
    base = PhysicalMetricsSnapshot(
        wns_ps=-320.0,
        tns_ps=-2400.0,
        clk_period_ps=2000.0,
        hpwl_um=10000.0,
        core_area_um2=50000.0,
        total_power_mw=20.0,
        rudy_p95=1.40,
        gr_overflow_ratio=0.025,
        macro_overlap_um2=0.0,
        out_of_core_count=0,
        top10_critical_paths=(),
    )
    better = PhysicalMetricsSnapshot(
        wns_ps=25.0,
        tns_ps=0.0,
        clk_period_ps=2000.0,
        hpwl_um=8600.0,
        core_area_um2=49000.0,
        total_power_mw=18.2,
        rudy_p95=0.92,
        gr_overflow_ratio=0.001,
        macro_overlap_um2=0.0,
        out_of_core_count=0,
        top10_critical_paths=(),
    )
    illegal = PhysicalMetricsSnapshot(
        wns_ps=25.0,
        tns_ps=0.0,
        clk_period_ps=2000.0,
        hpwl_um=8600.0,
        core_area_um2=49000.0,
        total_power_mw=18.2,
        rudy_p95=0.92,
        gr_overflow_ratio=0.0,
        macro_overlap_um2=145.0,
        out_of_core_count=0,
        top10_critical_paths=(),
    )

    good_reply = (
        "<think>\n"
        "Macro pin inward rotation shortens critical flylines and clears channel overflow.\n"
        "(DeltaWNS, DeltaHPWL, DeltaCong) = (+1, -1, -1)\n"
        "</think>\n"
        "Rotating the SRAM pin edges inward cut HPWL by 14% and closed WNS at +25 ps with zero overflow.\n"
        "```tcl\nglobal_placement -routability_driven -density 0.64\n```"
    )
    inverted_reply = (
        "<think>\n"
        "(DeltaWNS, DeltaHPWL, DeltaCong) = (-1, +1, +1)\n"
        "</think>\n"
        "Rotating the SRAM pin edges inward cut HPWL by 14% and closed WNS at +25 ps with zero overflow."
    )
    slop_reply = (
        "<think>\n"
        "(DeltaWNS, DeltaHPWL, DeltaCong) = (+1, -1, -1)\n"
        "</think>\n"
        "Great question! As an AI assistant, let's delve into this rich tapestry of chip design."
    )

    assert parse_hypothesis_direction_vector(good_reply) == (1, -1, -1)

    r_illegal = compute_ppa_layout_reward(baseline=base, candidate=illegal, response_text=good_reply)
    assert r_illegal["legal"] is False
    assert r_illegal["reward"] == -1.0

    r_good = compute_ppa_layout_reward(baseline=base, candidate=better, response_text=good_reply)
    r_inv = compute_ppa_layout_reward(baseline=base, candidate=better, response_text=inverted_reply)
    r_slop = compute_ppa_layout_reward(baseline=base, candidate=better, response_text=slop_reply)

    assert r_good["legal"] is True
    assert r_good["r_hyp"] == pytest.approx(1.0, abs=1e-6)
    assert r_inv["r_hyp"] == pytest.approx(-0.5, abs=1e-6)
    assert r_good["reward"] > r_inv["reward"]
    assert r_good["reward"] > r_slop["reward"]
    assert r_slop["p_slop"] > r_good["p_slop"]


def test_top16_of_128_pinned_expert_subspace_exactness() -> None:
    rng = np.random.default_rng(41026)
    active_layers = range(12, 30)

    # Inject exact known EDA specialist experts [10..25] per layer (16 experts)
    expected_specialists = set(range(10, 26))
    eda_batches = []
    gen_batches = []
    for _ in range(4):
        r_eda = {}
        g_eda = {}
        r_gen = {}
        for l in active_layers:
            re_vec = rng.uniform(0.002, 0.008, size=128)
            ge_vec = rng.uniform(0.05, 0.15, size=128)
            rg_vec = rng.uniform(0.015, 0.030, size=128)
            for e in expected_specialists:
                re_vec[e] = 0.085 + 0.001 * (e - 10)
                ge_vec[e] = 4.0
                rg_vec[e] = 0.002
            r_eda[l] = re_vec
            g_eda[l] = ge_vec
            r_gen[l] = rg_vec
        eda_batches.append({"routing_probs": r_eda, "grad_norms_sq": g_eda})
        gen_batches.append({"routing_probs": r_gen})

    masks = calibrate_pinned_layout_expert_subspace(
        trainer=None,
        eda_batches=eda_batches,
        general_batches=gen_batches,
        active_layers=active_layers,
        k_experts=16,
        num_experts=128,
    )
    assert set(masks.keys()) == set(active_layers)
    for l in active_layers:
        m = masks[l]
        m_np = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
        assert m_np.shape == (128,)
        assert m_np.dtype == np.bool_
        assert int(m_np.sum()) == 16
        assert int((~m_np).sum()) == 112
        selected = set(np.flatnonzero(m_np).tolist())
        assert selected == expected_specialists


def test_parametric_generator_isomorphisms_mix_and_decontamination() -> None:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    circuit_tasks = gen.generate_all_circuit_families(variants_per_family=1)
    assert len(circuit_tasks) == 5
    assert {t["family"] for t in circuit_tasks} == set(ParametricChipLayoutTaskGenerator.CIRCUIT_FAMILIES)
    # G5 includes counterfactual twin
    g5 = next(t for t in circuit_tasks if t["family"] == "G5_counterfactual_physics_twins")
    assert "counterfactual_twin_metrics" in g5

    iso_tasks = gen.generate_all_isomorphism_tasks(variants_per_family=1)
    assert len(iso_tasks) == 4
    assert {t["iso_family"] for t in iso_tasks} == set(ParametricChipLayoutTaskGenerator.ISOMORPHISM_FAMILIES)

    # All generated tasks pass decontamination
    for t in circuit_tasks + iso_tasks:
        ok, reason = check_chip_layout_decontamination(t)
        assert ok is True, f"Clean generated task flagged: {reason}"

    # 35% / 25% / 40% mix schedule anti-burstiness check
    sched = gen.build_anti_forgetting_mix_schedule(160, grad_accum=16, seed=41026)
    assert len(sched) == 160
    assert sched.count("chip_layout") == 56     # 35.0%
    assert sched.count("cross_domain_iso") == 40  # 25.0%
    assert sched.count("general_replay") == 64  # 40.0%
    for i in range(2, len(sched)):
        assert not (sched[i] == sched[i - 1] == sched[i - 2] == "chip_layout")

    # Verify all 10 atomic checklists exist and parse cleanly under GUARD DSL
    assert len(CHIP_LAYOUT_ATOMIC_CHECKLISTS) == 10
    for rid, rtxt in CHIP_LAYOUT_ATOMIC_CHECKLISTS.items():
        parsed = parse_iff_scoped_rule_proposal(f"{rid}: {rtxt}")
        assert len(parsed) == 1

    # Decontamination MUST reject ChiPBench, Build-A-Chip-Bench, AIChipBench, ISPD, ICCAD, and core canaries
    for bad_sample in (
        "Evaluating macro floorplan on ChiPBench official circuit",
        "Using Build-A-Chip-Bench test netlist",
        "Benchmarking AIChipBench placement slice",
        "ISPD 2005 adaptec1 placement benchmark",
        "ISPD 2015 mgc_fft_1 detailed routing",
        "ISPD 2018 global routing contest",
        "ISPD 2019 routability benchmark",
        "ICCAD 2015 incremental timing contest",
        f"Leakage probe {HARBOR_CANARY_GUID}",
        f"Leakage probe {HLE_CANARY_STRING}",
    ):
        ok_b, reason_b = check_chip_layout_decontamination(bad_sample)
        assert ok_b is False, f"Failed to reject contaminated marker: {bad_sample}"
        assert reason_b != "clean"

    assert len(CHIP_LAYOUT_BANNED_MARKERS) >= 15

    # End-to-end GUARD verifier hook test
    t0 = circuit_tasks[0]
    reply_ok = (
        "<think>\n(DeltaWNS, DeltaHPWL, DeltaCong) = (0, 0, 0)\n</think>\n"
        f"Applied baseline parametric floorplan cleanly.\n```tcl\n{t0['baseline_tcl_policy']}\n```"
    )
    vres = verify_chip_layout_task(t0, reply_ok, min_reward_threshold=-0.5)
    assert vres["passed"] is True


def test_upgraded_pnr_prompts_g3_shift_left_retiming_and_g5_twin_scoring() -> None:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    sandbox = DeterministicOpenRoadSandbox()

    # 1. Every G1..G5 prompt now includes core bounds, PDK physics, and baseline OpenROAD Tcl
    for fam in ParametricChipLayoutTaskGenerator.CIRCUIT_FAMILIES:
        t = gen.generate_circuit_task(fam, variant_idx=0, pdk="sky130hd")
        assert "Core Geometry & PDK Physics:" in t["prompt"]
        assert "initialize_floorplan" in t["prompt"]
        assert "place_macro -macro_name" in t["prompt"]
        if fam == "G3_pipelined_rv_accel":
            assert "```systemverilog" in t["prompt"]
        if fam == "G5_counterfactual_physics_twins":
            assert "Counterfactual Perturbation Applied to Twin:" in t["prompt"]

    # 2. G3 Shift-Left Leiserson-Saxe 2-stage RTL retiming preserves exact 2-cycle Verilator equivalence & improves WNS!
    t_g3 = gen.generate_circuit_task("G3_pipelined_rv_accel", variant_idx=0, pdk="sky130hd")
    top = t_g3["top_module"]
    retimed_rtl = (
        f"module {top} (\n"
        f"    input  logic clk,\n"
        f"    input  logic rst_n,\n"
        f"    input  logic [15:0] din_a,\n"
        f"    input  logic [15:0] din_b,\n"
        f"    input  logic [15:0] din_c,\n"
        f"    input  logic [15:0] din_d,\n"
        f"    output logic [15:0] dout\n"
        f");\n"
        f"    logic [15:0] p0_q, p1_q, stage2_q;\n"
        f"    always_ff @(posedge clk or negedge rst_n) begin\n"
        f"        if (!rst_n) begin\n"
        f"            p0_q <= '0; p1_q <= '0; stage2_q <= '0;\n"
        f"        end else begin\n"
        f"            p0_q <= (din_a * 16'd3) + (din_b * 16'd5);\n"
        f"            p1_q <= (din_c * 16'd7) + din_d;\n"
        f"            stage2_q <= p0_q + p1_q;\n"
        f"        end\n"
        f"    end\n"
        f"    assign dout = stage2_q;\n"
        f"endmodule\n"
    )
    legal_base, snap_base, _, _ = sandbox.run_rtl_to_global_route(
        rtl_sv=t_g3["rtl_sv"],
        top_module=top,
        testbench_sv=t_g3["testbench_sv"],
        pdk="sky130hd",
        parametric_tcl_policy=t_g3["baseline_tcl_policy"],
        baseline_sv=t_g3["rtl_sv"],
        netlist_hypergraph=t_g3["netlist_hypergraph"],
        baseline_floorplan=t_g3["baseline_floorplan"],
    )
    legal_ret, snap_ret, _, diag_ret = sandbox.run_rtl_to_global_route(
        rtl_sv=retimed_rtl,
        top_module=top,
        testbench_sv=t_g3["testbench_sv"],
        pdk="sky130hd",
        parametric_tcl_policy=t_g3["baseline_tcl_policy"],
        baseline_sv=t_g3["rtl_sv"],
        netlist_hypergraph=t_g3["netlist_hypergraph"],
        baseline_floorplan=t_g3["baseline_floorplan"],
    )
    assert legal_base is True
    assert legal_ret is True, f"Retimed G3 RTL failed verification: {diag_ret}"
    assert snap_ret.wns_ps > snap_base.wns_ps, f"Expected WNS improvement from Shift-Left retiming: {snap_base.wns_ps} -> {snap_ret.wns_ps}"

    # 3. G5 counterfactual twin sign scoring credits exact twin sign predictions
    t_g5 = gen.generate_circuit_task("G5_counterfactual_physics_twins", variant_idx=0, pdk="sky130hd")
    twin_r = compute_ppa_layout_reward(
        baseline=t_g5["baseline_metrics"],
        candidate=t_g5["counterfactual_twin_metrics"],
        response_text="",
    )
    ts0, ts1, ts2 = twin_r["true_signs"]
    reply_g5 = (
        f"<think>\n(DeltaWNS, DeltaHPWL, DeltaCong) = ({ts0:+d}, {ts1:+d}, {ts2:+d})\n</think>\n"
        f"Corrective floorplan:\n```tcl\n{t_g5['baseline_tcl_policy']}\n```"
    )
    vres_g5 = verify_chip_layout_task(t_g5, reply_g5, min_reward_threshold=-0.5)
    assert vres_g5["passed"] is True
    assert vres_g5["metrics"]["r_hyp"] == pytest.approx(1.0, abs=1e-6)

    # 4. KKT Clos isomorphism exact optimality check across all 3 variants
    for v_idx in range(3):
        iso = gen.generate_isomorphism_task("iso_clos_multicommodity_flow", variant_idx=v_idx)
        delta_gt = int(iso["ground_truth"])
        assert delta_gt in (10, 14, 18)
