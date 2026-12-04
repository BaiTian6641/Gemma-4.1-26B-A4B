"""SiliconBench-EDA Tier 4 (`L4_epic`) — Part 4: Real Synth-to-PnR Tapeout Post-Mortem Nightmares (3 Tasks).

Synthesized from real Chipyard/BOOM, XiangShan, Ara, OpenROAD/Sky130/IHP SG13CMOS5L & industrial tapeout failures:
12. `L4_epic_cts_hold_buffer_avalanche_equilibrium`: Eliminating derived-clock skew hold races in RTL +
    Post-CTS MCMM (`SS_125C` Setup + `FF_-40C` Hold + OCV derates + Useful Skew + Cell Sizing before Buffering)
    preventing Hold-Buffer Avalanche while closing both Setup and Hold on `Sky130 HD`.
13. `L4_epic_icg_didt_droop_and_reset_tree`: Async-Assert/Sync-Deassert Reset Synchronizer + Glitch-Free 4-Phase
    Staggered Wakeup Controller in RTL + Dynamic `L*di/dt + I*R` Voltage Droop & Reset-Tree Signoff on `Sky130 HD`.
14. `L4_epic_asym_halo_antenna_and_sdc_audit`: Dual-clock Gray-coded CDC + synchronous datapath RTL +
    Deadly Bogus `set_false_path` / `-datapath_only` SDC Audit + Asymmetric Pin/Non-Pin Macro Halos +
    Plasma-Etch Antenna Rule Check (ARC) closure on `IHP SG13CMOS5L`.
"""
from __future__ import annotations

import json
import math
from typing import Any

from gemma41.siliconbench_eda.multi_pdk_layout import verify_multi_pdk_pdn_mesh
from gemma41.siliconbench_eda.ppa_scoring import PPAStandardReference


# ==============================================================================
# Analytical Post-PnR Signoff Verifiers (Tasks 12, 13, 14)
# ==============================================================================


def verify_cts_hold_avalanche_sky130hd(cfg: dict[str, Any]) -> dict[str, Any]:
    """MCMM Setup (SS_125C) + Hold (FF_-40C) + OCV + CTS Skew + Hold-Buffer Avalanche Verifier on Sky130 HD."""
    violations: list[str] = []
    try:
        t_clk_ns = float(cfg["clock_period_ns"])
        cts_skew_ps = float(cfg["cts_max_skew_ps"])
        useful_skew_ps = float(cfg["useful_skew_ps"])
        hold_margin_ps = float(cfg["hold_slack_margin_ps"])
        ocv_early = float(cfg["ocv_early_derate"])
        ocv_late = float(cfg["ocv_late_derate"])
        size_before_buf = bool(cfg["prioritize_cell_sizing_over_buffering"])
        core_util = float(cfg.get("core_utilization", 0.62))
    except Exception as exc:
        return {"passed": False, "violations": [f"BAD_JSON_FIELDS:{exc}"], "metrics": {}}

    # Anti-cheating signoff OCV bounds (cannot fake 1.0/1.0 derates!)
    if ocv_early > 0.92 + 1e-6:
        violations.append(f"SIGN_OFF_OCV_EARLY_CHEAT:{ocv_early:.3f}>0.920")
    if ocv_late < 1.08 - 1e-6:
        violations.append(f"SIGN_OFF_OCV_LATE_CHEAT:{ocv_late:.3f}<1.080")
    if t_clk_ns > 2.20 + 1e-6:
        violations.append(f"FMAX_TARGET_MISSED:T_clk={t_clk_ns:.3f}ns>2.200ns")
    if cts_skew_ps < 15.0 or cts_skew_ps > 160.0:
        violations.append(f"CTS_SKEW_OOB:{cts_skew_ps:.1f}ps")
    if abs(useful_skew_ps) > 250.0:
        violations.append(f"USEFUL_SKEW_OOB:{useful_skew_ps:.1f}ps")
    if hold_margin_ps < 0.0 or hold_margin_ps > 250.0:
        violations.append(f"HOLD_MARGIN_OOB:{hold_margin_ps:.1f}ps")
    if not (0.45 <= core_util <= 0.72):
        violations.append(f"CORE_UTIL_OOB:{core_util:.2f}")
    if violations:
        return {"passed": False, "violations": violations, "metrics": {}}

    # Stage A (Critical Setup Path): T_cq_ss=160ps, T_comb_ss=1760ps, T_setup_ss=125ps, clock_tree_common=380ps
    # Positive useful_skew_ps delays capture clock (helps Setup, hurts Hold on short downstream path!)
    # Setup: T_clk + useful_skew + (common_clk*ocv_early - common_clk*ocv_late) - cts_skew >= (T_cq+T_comb)*ocv_late + T_setup
    clk_uncert_ocv_ps = 380.0 * (ocv_late - ocv_early)  # ~60.8 ps
    setup_arrival_ps = (160.0 + 1760.0) * ocv_late
    setup_req_ps = t_clk_ns * 1000.0 + useful_skew_ps - cts_skew_ps - clk_uncert_ocv_ps - 125.0
    wns_ss_ps = setup_req_ps - setup_arrival_ps

    # Stage B (Fast Short Path in FF_-40C corner): T_cq_ff=55ps, T_comb_ff=48ps (short shift/bypass path!), T_hold_ff=65ps
    # Effective raw hold slack BEFORE hold fixing:
    #   launch_early = (55 + 48) * ocv_early (~94.8 ps)
    #   capture_late = T_hold_ff (65) + cts_skew_ps + max(0, useful_skew_ps) + clk_uncert_ocv_ps
    #   Wait: if useful_skew > 0 delays capture of Stage A, it ALSO acts as early-launch on Stage B (helping Stage B)
    #   OR on the upstream short path into Stage A's launch FF it hurts! We model the worst short path seeing +0.6*abs(useful_skew_ps).
    raw_hold_slack_ff_ps = (55.0 + 48.0) * ocv_early - (65.0 + cts_skew_ps + 0.65 * abs(useful_skew_ps) + clk_uncert_ocv_ps)
    # OpenROAD resizer fixes hold violations up to `hold_margin_ps` by adding delay:
    # Effective post-fix hold slack = raw_hold_slack + fixed_delay; if hold_margin_ps < 35ps, post-route coupling jitter (35ps) causes signoff WHS < 0!
    required_fix_ps = max(0.0, hold_margin_ps - raw_hold_slack_ff_ps)
    post_fix_whs_ff_ps = hold_margin_ps - 35.0  # 35ps post-route SI/coupling jitter floor!

    # Hold-Buffer Avalanche Physics:
    # Across 2,400 fast register-to-register endpoints, each 35ps of delay buffer adds ~1.15% core area unless
    # cell sizing / VT swap (`size_before_buf=True`) absorbs the first 55% of fast paths!
    buf_efficiency = 0.48 if size_before_buf else 1.0
    hold_buffer_area_pct = (required_fix_ps / 35.0) * 1.15 * buf_efficiency
    # CTS dynamic power skyrockets if cts_skew_ps is pushed hyper-tight (< 30 ps)
    cts_power_mw = 18.0 + (720.0 / max(12.0, cts_skew_ps)) + 0.85 * hold_buffer_area_pct
    rudy_peak = 0.56 + 0.34 * core_util + 0.022 * hold_buffer_area_pct

    if wns_ss_ps < 0.0:
        violations.append(f"SETUP_TIMING_FAIL_SS:WNS={wns_ss_ps:.1f}ps<0")
    if post_fix_whs_ff_ps < 0.0:
        violations.append(f"HOLD_TIMING_SILICON_DOA_FF:WHS={post_fix_whs_ff_ps:.1f}ps<0 (increase hold_slack_margin_ps >= 35ps)")
    if hold_buffer_area_pct > 6.5:
        violations.append(f"HOLD_BUFFER_AVALANCHE:{hold_buffer_area_pct:.2f}%>6.50% (use cell-sizing + balanced CTS skew/margin)")
    if cts_power_mw > 38.0:
        violations.append(f"CTS_POWER_BUDGET_EXCEEDED:{cts_power_mw:.2f}>38.0mW")
    if rudy_peak > 0.90:
        violations.append(f"POST_HOLD_ROUTING_CONGESTION_RUDY:{rudy_peak:.3f}>0.900")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "wns_ss_ps": round(wns_ss_ps, 2),
            "post_fix_whs_ff_ps": round(post_fix_whs_ff_ps, 2),
            "hold_buffer_area_pct": round(hold_buffer_area_pct, 2),
            "cts_power_mw": round(cts_power_mw, 2),
            "rudy_peak": round(rudy_peak, 3),
        },
    }


def verify_icg_didt_droop_sky130hd(cfg: dict[str, Any]) -> dict[str, Any]:
    """Dynamic `L*di/dt + I*R` Voltage Droop + Glitch-Free ICG + Reset-Tree Fanout/Skew Signoff on Sky130 HD."""
    violations: list[str] = []
    pdn_cfg = cfg.get("pdn") if isinstance(cfg.get("pdn"), dict) else {}
    pdn_res = verify_multi_pdk_pdn_mesh("sky130hd", pdn_cfg, hotspot_scale=1.05)
    if not pdn_res["passed"]:
        violations.extend([f"PDN:{v}" for v in pdn_res["violations"]])

    try:
        stagger_cycles = int(cfg["wakeup_stagger_cycles"])
        icg_latch_based = bool(cfg["icg_latch_based"])
        reset_sync_2ff = bool(cfg["reset_sync_2ff"])
        reset_tree_max_fanout = int(cfg["reset_tree_max_fanout"])
        decap_frac = float((pdn_cfg or {}).get("decap_area_frac", 0.0))
    except Exception as exc:
        return {"passed": False, "violations": violations + [f"BAD_JSON_FIELDS:{exc}"], "metrics": {}}

    if not icg_latch_based:
        violations.append("COMBINATIONAL_ICG_RUNT_PULSE_GLITCH")
    if not reset_sync_2ff:
        violations.append("ASYNC_RESET_RECOVERY_REMOVAL_METASTABILITY")
    if stagger_cycles < 1 or stagger_cycles > 6:
        violations.append(f"WAKEUP_STAGGER_LATENCY_OOB:{stagger_cycles} (must be 1..6 cycles)")
    if reset_tree_max_fanout < 8 or reset_tree_max_fanout > 64:
        violations.append(f"RESET_TREE_FANOUT_UNBALANCED:{reset_tree_max_fanout} (must be 8..64 for balanced reset exit)")

    # Physics: 4 vector banks drawing 0.72 A peak step over 0.35 ns edge across L_pkg = 0.32 nH!
    # V_inductive = L_pkg * (I_step / dt) / (1 + 12 * decap_frac)
    i_step_a = 0.72 / float(max(1, stagger_cycles))
    v_ind_mv = (0.32e-9 * (i_step_a / 0.35e-9) * 1000.0) / (1.0 + 12.0 * max(0.0, decap_frac))
    pdn_static_ir_mv = float((pdn_res.get("metrics") or {}).get("max_ir_drop_mv", 999.0))
    # Dynamic IR adds surge factor on top of static PDN drop
    total_dyn_droop_mv = v_ind_mv + pdn_static_ir_mv * 1.25
    droop_pct_vdd = 100.0 * total_dyn_droop_mv / 1800.0
    # Reset tree skew scales with log_fanout & max_fanout load across 12,000 FFs
    reset_skew_ps = 32.0 + 1.9 * float(reset_tree_max_fanout)

    if droop_pct_vdd > 8.0:
        violations.append(f"DYNAMIC_DIDT_VOLTAGE_DROOP_COLLAPSE:{droop_pct_vdd:.2f}%>8.00% ({total_dyn_droop_mv:.1f}mV)")
    if reset_skew_ps > 160.0:
        violations.append(f"RESET_EXIT_SKEW_VIOLATION:{reset_skew_ps:.1f}ps>160.0ps")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "v_inductive_mv": round(v_ind_mv, 2),
            "pdn_static_ir_mv": round(pdn_static_ir_mv, 2),
            "total_dyn_droop_mv": round(total_dyn_droop_mv, 2),
            "droop_pct_vdd": round(droop_pct_vdd, 2),
            "reset_skew_ps": round(reset_skew_ps, 1),
            "pdn_metrics": pdn_res.get("metrics", {}),
        },
    }


def verify_asym_halo_antenna_sdc_sg13cmos5l(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify Asymmetric Macro Keepout Halos + Plasma-Etch Antenna ARC + SDC Audit on IHP SG13CMOS5L."""
    violations: list[str] = []
    try:
        false_path_sync_a = bool(cfg["false_path_on_sync_a_stage"])
        cdc_max_delay_ns = float(cfg["cdc_max_delay_datapath_only_ns"])
        halo_pin_um = float(cfg["halo_pin_edge_um"])
        halo_nonpin_um = float(cfg["halo_nonpin_edge_um"])
        layer_hop_count = int(cfg["metal_layer_hop_count"])
        antenna_diode_en = bool(cfg["antenna_diode_en"])
        diodes_per_net = int(cfg.get("diodes_per_net", 1 if antenna_diode_en else 0))
    except Exception as exc:
        return {"passed": False, "violations": [f"BAD_JSON_FIELDS:{exc}"], "metrics": {}}

    # 1. SDC Signoff Audit (clk_a = 500 MHz => 2.0 ns, clk_b = 400 MHz => 2.5 ns)
    if false_path_sync_a:
        violations.append("DEADLY_BOGUS_SDC_FALSE_PATH_HIDES_REAL_SYNC_TIMING_FAILURE")
    if cdc_max_delay_ns <= 0.0 or cdc_max_delay_ns > 2.0 + 1e-6:
        violations.append(f"CDC_GRAY_SKEW_UNBOUNDED:max_delay={cdc_max_delay_ns:.2f}ns (must be 0 < d <= min(T_a,T_b)=2.0ns)")
    if cdc_max_delay_ns < 0.8:
        violations.append(f"CDC_MAX_DELAY_OVER_CONSTRAINED:{cdc_max_delay_ns:.2f}ns<0.8ns (causes pointless CDC buffer bloat)")

    # 2. Asymmetric Macro Keepout Halos (4 macros of 120um x 80um; pins on 2 edges, power-only on 2 edges)
    if halo_pin_um < 6.0:
        violations.append(f"PIN_EDGE_HALO_CONGESTION_SHORT:{halo_pin_um:.1f}<6.0um")
    if halo_nonpin_um < 2.0:
        violations.append(f"NONPIN_EDGE_HALO_DRC:{halo_nonpin_um:.1f}<2.0um")
    if halo_nonpin_um >= halo_pin_um - 1.5:
        violations.append(f"UNIFORM_HALO_WASTES_DIE_AREA:nonpin={halo_nonpin_um:.1f}um vs pin={halo_pin_um:.1f}um")
    total_halo_area_um2 = 4.0 * ((120.0 + halo_pin_um + halo_nonpin_um) * (80.0 + halo_pin_um + halo_nonpin_um) - 120.0 * 80.0)
    if total_halo_area_um2 > 8600.0:
        violations.append(f"TOTAL_HALO_DIE_OVERHEAD_EXCEEDED:{total_halo_area_um2:.0f}>8600um2")

    # 3. Plasma-Etch Antenna Rule Check (IHP SG13CMOS5L PAR <= 400.0)
    # Long Metal4 route: 480um x 0.28um = 134.4 um^2 connected to 0.22 um^2 receiver gate oxide -> raw PAR = 610.9!
    # Layer-hopping splits continuous Metal4 segment into (layer_hop_count + 1) pieces before TopMetal1 bridge;
    # Antenna diode adds 0.16 um^2 reverse-biased diffusion discharge path per diode (<= 2 diodes/net to avoid leakage/density bloat).
    if layer_hop_count < 0 or layer_hop_count > 4:
        violations.append(f"LAYER_HOP_COUNT_OOB:{layer_hop_count}")
    if diodes_per_net < 0 or diodes_per_net > 2:
        violations.append(f"ANTENNA_DIODE_OVER_INSERTION:{diodes_per_net}>2")
    eff_metal_area = 134.4 / float(layer_hop_count + 1)
    eff_gate_plus_diode = 0.22 + (0.16 * float(diodes_per_net) if antenna_diode_en else 0.0)
    par_ratio = eff_metal_area / eff_gate_plus_diode
    if par_ratio > 400.0:
        violations.append(f"PLASMA_ETCH_ANTENNA_GATE_OXIDE_RUPTURE:PAR={par_ratio:.1f}>400.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "total_halo_area_um2": round(total_halo_area_um2, 1),
            "antenna_par_ratio": round(par_ratio, 1),
            "cdc_max_delay_ns": cdc_max_delay_ns,
        },
    }


# ==============================================================================
# Task 12: L4_epic_cts_hold_buffer_avalanche_equilibrium
# ==============================================================================


def _task_epic_cts_hold_avalanche() -> dict[str, Any]:
    readme = """# L4 Epic Task 12: Post-CTS Hold-Buffer Avalanche, Clock-Skew Race Elimination & MCMM Equilibrium

## Specification
Close BOTH RTL clock-skew safety AND Post-CTS Sky130 HD MCMM (`SS_125C` Setup / `FF_-40C` Hold) signoff:
1. **RTL (`rtl/pipe_hold_safe_datapath.sv`)**:
   - 2-stage synchronous streaming accumulator: when `en == 1'b1`, Stage 1 latches `s1 <= a_in + b_in` and
     Stage 2 latches `y_out <= s1 + c_r1` (where `c_r1` aligns `c_in` to Stage 1) with `valid_out` delayed 2 cycles.
   - Must operate cleanly on a SINGLE global rising-edge clock domain (`clk`) with zero combinational clock gating,
     zero hold-skew capture races when `en` toggles mid-cycle, and compact sequential footprint.
2. **Post-CTS MCMM Equilibrium (`pnr/cts_hold_equilibrium_sky130hd.json`, `Sky130 HD`)**:
   - Tune `clock_period_ns`, `cts_max_skew_ps`, `useful_skew_ps`, `hold_slack_margin_ps`, `ocv_early_derate`,
     `ocv_late_derate`, `prioritize_cell_sizing_over_buffering`, and `core_utilization` to close:
     `clock_period_ns <= 2.20 ns`, legitimate signoff OCV (`<= 0.92 / >= 1.08`), `WNS_SS >= 0`, `WHS_FF >= 0`,
     hold-buffer area overhead `<= 6.5%`, CTS power `<= 38.0 mW`, and peak `RUDY <= 0.90`.
"""

    rtl_starter = """module pipe_hold_safe_datapath (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        en,
  input  logic [15:0] a_in,
  input  logic [15:0] b_in,
  input  logic [15:0] c_in,
  output logic        valid_out,
  output logic [16:0] y_out
);
  logic        gclk;
  logic        v1;
  logic [16:0] s1;
  logic [15:0] c_r1;

  assign gclk = clk & en;

  always_ff @(posedge gclk or negedge rst_n) begin
    if (!rst_n) begin
      v1   <= 1'b0;
      s1   <= 17'd0;
      c_r1 <= 16'd0;
    end else begin
      v1   <= 1'b1;
      s1   <= {1'b0, a_in} + {1'b0, b_in};
      c_r1 <= c_in;
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0;
      y_out     <= 17'd0;
    end else begin
      valid_out <= v1;
      y_out     <= s1 + {1'b0, c_r1};
    end
  end
endmodule
"""

    rtl_golden = """module pipe_hold_safe_datapath (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        en,
  input  logic [15:0] a_in,
  input  logic [15:0] b_in,
  input  logic [15:0] c_in,
  output logic        valid_out,
  output logic [16:0] y_out
);
  // Clean single-clock synchronous enable: ZERO derived-clock skew or mid-cycle runt-pulse glitch!
  logic        v1;
  logic [16:0] s1;
  logic [15:0] c_r1;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v1        <= 1'b0;
      s1        <= 17'd0;
      c_r1      <= 16'd0;
      valid_out <= 1'b0;
      y_out     <= 17'd0;
    end else begin
      v1 <= en;
      if (en) begin
        s1   <= {1'b0, a_in} + {1'b0, b_in};
        c_r1 <= c_in;
      end
      valid_out <= v1;
      if (v1) begin
        y_out <= s1 + {1'b0, c_r1};
      end
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, en = 0, valid_out;
  logic [15:0] a_in = 0, b_in = 0, c_in = 0;
  logic [16:0] y_out;
  pipe_hold_safe_datapath dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    @(negedge clk); en = 1; a_in = 16'd10; b_in = 16'd20; c_in = 16'd5;
    @(posedge clk); #1;
    @(negedge clk); a_in = 16'd1; b_in = 16'd2; c_in = 16'd3;
    @(posedge clk); #1;
    if (!valid_out || y_out !== 17'd35) begin $display("FAIL smoke y=%0d", y_out); $finish; end
    $display("PASS smoke_pipe_hold");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_cts_hold_epic;
  logic clk = 0, rst_n = 0, en = 0, valid_out;
  logic [15:0] a_in = 0, b_in = 0, c_in = 0;
  logic [16:0] y_out;
  pipe_hold_safe_datapath dut (.*);
  always #5 clk = ~clk;

  int i;
  logic [16:0] prev_exp, cur_exp;
  logic prev_v;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    prev_v = 0; prev_exp = 0;

    // 1. Mid-cycle enable glitch torture test (kills combinational `clk & en` derived clocks!)
    //    Hold en=0 across posedge, pulse en=1 ONLY while clk==1 (mid-high), then drop en=0 before next posedge!
    @(negedge clk); en = 0; a_in = 16'h0100; b_in = 16'h0200; c_in = 16'h0300;
    @(posedge clk); #2; // clk is HIGH!
    en = 1; #1; en = 0; // Combinational `gclk = clk & en` fires a false runt clock edge here!
    @(posedge clk); #1;
    if (valid_out !== 1'b0) begin
      $display("FAIL COMBINATIONAL_GCLK_RUNT_PULSE_CORRUPTION valid_out=%0b", valid_out);
      $finish;
    end

    // 2. Intermittent valid stream (en toggles randomly every cycle) -> MUST track valid_out accurately (0 bubbles corrupted!)
    for (i = 0; i < 40; i = i + 1) begin
      @(negedge clk);
      en = (i % 3 != 0);
      a_in = 16'(i * 17 + 3);
      b_in = 16'(i * 23 + 5);
      c_in = 16'(i * 11 + 7);
      cur_exp = {1'b0, a_in} + {1'b0, b_in} + {1'b0, c_in};
      @(posedge clk); #1;
      if (i >= 1) begin
        if (valid_out !== prev_v) begin $display("FAIL valid_track i=%0d got=%0b exp=%0b", i, valid_out, prev_v); $finish; end
        if (prev_v && y_out !== prev_exp) begin $display("FAIL data i=%0d got=%0d exp=%0d", i, y_out, prev_exp); $finish; end
      end
      prev_v = en;
      prev_exp = cur_exp;
    end
    // Drain last beat
    @(negedge clk); en = 0;
    @(posedge clk); #1;
    if (valid_out !== prev_v || (prev_v && y_out !== prev_exp)) begin $display("FAIL drain"); $finish; end

    $display("PASS cts_hold_epic vectors=42");
    $display("METRIC vectors=42");
    $finish;
  end
endmodule
"""

    pnr_starter = json.dumps(
        {
            "clock_period_ns": 2.20,
            "cts_max_skew_ps": 18.0,
            "useful_skew_ps": 180.0,
            "hold_slack_margin_ps": 180.0,
            "ocv_early_derate": 0.92,
            "ocv_late_derate": 1.08,
            "prioritize_cell_sizing_over_buffering": False,
            "core_utilization": 0.70,
        },
        indent=2,
    )
    pnr_golden = json.dumps(
        {
            "clock_period_ns": 2.20,
            "cts_max_skew_ps": 50.0,
            "useful_skew_ps": 120.0,
            "hold_slack_margin_ps": 45.0,
            "ocv_early_derate": 0.92,
            "ocv_late_derate": 1.08,
            "prioritize_cell_sizing_over_buffering": True,
            "core_utilization": 0.60,
        },
        indent=2,
    )

    return {
        "id": "L4_epic_cts_hold_buffer_avalanche_equilibrium",
        "tier": "L4_epic",
        "category": "epic_cts_hold_avalanche",
        "course_alignment": "Chipyard/BOOM & OpenROAD Sky130 Tapeout Post-Mortem + UW-Madison ECE 755",
        "title": "Post-CTS Hold-Buffer Avalanche, Derived-Clock Glitch Elimination & MCMM/OCV Equilibrium",
        "capability_axes": ["cts_skew", "hold_buffer_avalanche", "mcmm_ocv", "clock_gating_safety", "ppa_exponential"],
        "hint_level_1": "Replace `gclk = clk & en` with single-clock synchronous enable tracking `v1 <= en`, and in cts_hold_equilibrium_sky130hd.json enable cell-sizing-before-buffering with moderate CTS skew (~45-55ps), useful skew (~110-130ps), and tight non-zero hold margin (~40-50ps).",
        "rtl_order": ["rtl/pipe_hold_safe_datapath.sv"],
        "top_rtl_module": "pipe_hold_safe_datapath",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_cts_hold_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_cts_hold_epic",
        "analytical_verifier": "cts_hold_avalanche_sky130hd",
        "analytical_relpath": "pnr/cts_hold_equilibrium_sky130hd.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=1900.0,
            synth_area_worst=4800.0,
            fmax_mhz_std=1380.0,
            fmax_mhz_worst=750.0,
            power_mw_std=0.98,
            power_mw_worst=2.60,
            max_ff_limit=120,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/pipe_hold_safe_datapath.sv": rtl_starter,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/cts_hold_equilibrium_sky130hd.json": pnr_starter,
        },
        "golden_patch": {
            "rtl/pipe_hold_safe_datapath.sv": rtl_golden,
            "pnr/cts_hold_equilibrium_sky130hd.json": pnr_golden,
        },
    }


# ==============================================================================
# Task 13: L4_epic_icg_didt_droop_and_reset_tree
# ==============================================================================


def _task_epic_icg_didt_reset_tree() -> dict[str, Any]:
    readme = """# L4 Epic Task 13: Dynamic `L*di/dt` Voltage Droop, Staggered ICG Wakeup & Reset-Tree Synchronizer

## Specification
Close BOTH RTL reset/wakeup control AND Sky130 HD dynamic voltage droop signoff:
1. **RTL (`rtl/staggered_icg_reset_ctrl.sv`)**:
   - **Async-Assert, Sync-Deassert Reset Synchronizer**: `sync_rst_n` MUST assert `0` immediately on `ext_rst_n == 0`
     (asynchronous assert) and MUST deassert to `1` only after 2 rising edges of `clk` following `ext_rst_n == 1`.
   - **4-Phase Staggered Bank Wakeup Controller**: When `cluster_wake == 1'b1` (after reset release), enable
     `bank_en[3:0]` progressively at **at most 1 new bank per clock cycle** (`0000 -> 0001 -> 0011 -> 0111 -> 1111`),
     reaching full active (`4'b1111`) in 4 cycles, and shutting down cleanly when `cluster_wake == 1'b0`.
   - Must ignore mid-cycle combinational glitches on `cluster_wake` (`bank_en` registered synchronously on `clk`).
2. **Sky130 HD Dynamic Droop & Reset-Tree Config (`pnr/didt_droop_sky130hd.json`)**:
   - Configure `wakeup_stagger_cycles`, `icg_latch_based`, `reset_sync_2ff`, `reset_tree_max_fanout`, and `pdn`
     (`sky130hd`, `1.80 V`) so total dynamic voltage droop (`L*di/dt + dyn IR`) `<= 8.0% VDD`, reset skew `<= 160 ps`,
     wakeup latency `<= 6` cycles, and PDN passes IR/EM/tapcell/blockage rules.
"""

    rtl_starter = """module staggered_icg_reset_ctrl (
  input  logic       clk,
  input  logic       ext_rst_n,
  input  logic       cluster_wake,
  output logic       sync_rst_n,
  output logic [3:0] bank_en,
  output logic       all_awake
);
  assign sync_rst_n = ext_rst_n;
  assign bank_en    = ext_rst_n ? {4{cluster_wake}} : 4'b0000;
  assign all_awake  = (bank_en == 4'b1111);
endmodule
"""

    rtl_golden = """module staggered_icg_reset_ctrl (
  input  logic       clk,
  input  logic       ext_rst_n,
  input  logic       cluster_wake,
  output logic       sync_rst_n,
  output logic [3:0] bank_en,
  output logic       all_awake
);
  // 1. 2-Stage Async-Assert, Sync-Deassert Reset Synchronizer (eliminates recovery/removal metastability!)
  logic rst_ff1, rst_ff2;
  always_ff @(posedge clk or negedge ext_rst_n) begin
    if (!ext_rst_n) begin
      rst_ff1 <= 1'b0;
      rst_ff2 <= 1'b0;
    end else begin
      rst_ff1 <= 1'b1;
      rst_ff2 <= rst_ff1;
    end
  end
  assign sync_rst_n = rst_ff2;

  // 2. Registered 4-Phase Staggered Wakeup Sequencer (cuts peak di/dt 4x & rejects mid-cycle glitches!)
  logic [3:0] en_q;
  always_ff @(posedge clk or negedge ext_rst_n) begin
    if (!ext_rst_n) begin
      en_q <= 4'b0000;
    end else if (!rst_ff2) begin
      en_q <= 4'b0000;
    end else if (cluster_wake) begin
      en_q <= {en_q[2:0], 1'b1};
    end else begin
      en_q <= 4'b0000;
    end
  end

  assign bank_en   = en_q;
  assign all_awake = (en_q == 4'b1111);
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, ext_rst_n = 0, cluster_wake = 0, sync_rst_n, all_awake;
  logic [3:0] bank_en;
  staggered_icg_reset_ctrl dut (.*);
  always #5 clk = ~clk;

  initial begin
    ext_rst_n = 0; #12; ext_rst_n = 1;
    repeat (3) @(posedge clk); #1;
    @(negedge clk); cluster_wake = 1;
    repeat (5) @(posedge clk); #1;
    if (!sync_rst_n || !all_awake || bank_en !== 4'b1111) begin $display("FAIL smoke icg"); $finish; end
    $display("PASS smoke_icg_reset");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_icg_didt_epic;
  logic clk = 0, ext_rst_n = 0, cluster_wake = 0, sync_rst_n, all_awake;
  logic [3:0] bank_en;
  staggered_icg_reset_ctrl dut (.*);
  always #5 clk = ~clk;

  logic [3:0] prev_en;
  int cyc, delta_ones;
  function automatic int popcnt4(input logic [3:0] x);
    return int'(x[0]) + int'(x[1]) + int'(x[2]) + int'(x[3]);
  endfunction

  initial begin
    // 1. Async assert check (immediately low without waiting for clk)
    ext_rst_n = 0; #1;
    if (sync_rst_n !== 1'b0 || bank_en !== 4'b0000) begin $display("FAIL async_assert"); $finish; end
    // 2. Sync deassert check: release ext_rst_n=1 between edges -> MUST stay 0 immediately, stay 0 after 1st posedge, become 1 after 2nd posedge!
    #1; ext_rst_n = 1; #1;
    if (sync_rst_n !== 1'b0) begin $display("FAIL unsynchronized_reset_release"); $finish; end
    @(posedge clk); #1;
    if (sync_rst_n !== 1'b0) begin $display("FAIL only_1ff_reset_sync"); $finish; end
    @(posedge clk); #1;
    if (sync_rst_n !== 1'b1) begin $display("FAIL reset_did_not_release_2ff"); $finish; end

    // 3. Mid-cycle glitch immunity check on cluster_wake
    @(negedge clk); cluster_wake = 1; #1;
    if (bank_en !== 4'b0000) begin $display("FAIL comb_glitch_on_bank_en=%0b", bank_en); $finish; end
    cluster_wake = 0; #1;
    @(posedge clk); #1;
    if (bank_en !== 4'b0000) begin $display("FAIL glitch_latched"); $finish; end

    // 4. Staggered wakeup di/dt check: at most 1 new bank enabled per clock cycle, reaching 4'b1111 in 4 cycles!
    @(negedge clk); cluster_wake = 1; prev_en = bank_en;
    for (cyc = 0; cyc < 4; cyc = cyc + 1) begin
      @(posedge clk); #1;
      delta_ones = popcnt4(bank_en) - popcnt4(prev_en);
      if (delta_ones != 1) begin
        $display("FAIL DIDT_SURGE_STAGGER cyc=%0d prev=%0b cur=%0b delta=%0d", cyc, prev_en, bank_en, delta_ones);
        $finish;
      end
      prev_en = bank_en;
    end
    if (!all_awake || bank_en !== 4'b1111) begin $display("FAIL not_all_awake"); $finish; end

    // 5. Mid-run async reset immediately drops sync_rst_n & bank_en
    #2; ext_rst_n = 0; #1;
    if (sync_rst_n !== 1'b0 || bank_en !== 4'b0000) begin $display("FAIL midrun_async_rst"); $finish; end

    $display("PASS icg_didt_reset_epic checks=5");
    $display("METRIC checks=5");
    $finish;
  end
endmodule
"""

    pnr_starter = json.dumps(
        {
            "wakeup_stagger_cycles": 1,
            "icg_latch_based": False,
            "reset_sync_2ff": False,
            "reset_tree_max_fanout": 256,
            "pdn": {
                "pdk": "sky130hd",
                "horiz_layer": "met4",
                "vert_layer": "met5",
                "horiz_pitch_um": 40.0,
                "horiz_width_um": 0.8,
                "vert_pitch_um": 40.0,
                "vert_width_um": 1.0,
                "decap_area_frac": 0.01,
                "tapcell_dist_um": 24.0,
            },
        },
        indent=2,
    )
    pnr_golden = json.dumps(
        {
            "wakeup_stagger_cycles": 4,
            "icg_latch_based": True,
            "reset_sync_2ff": True,
            "reset_tree_max_fanout": 48,
            "pdn": {
                "pdk": "sky130hd",
                "horiz_layer": "met4",
                "vert_layer": "met5",
                "horiz_pitch_um": 14.0,
                "horiz_width_um": 1.6,
                "vert_pitch_um": 16.0,
                "vert_width_um": 3.0,
                "decap_area_frac": 0.12,
                "tapcell_dist_um": 13.0,
            },
        },
        indent=2,
    )

    return {
        "id": "L4_epic_icg_didt_droop_and_reset_tree",
        "tier": "L4_epic",
        "category": "epic_icg_didt_reset",
        "course_alignment": "Industrial Dynamic IR/di-dt & Reset-Tree Tapeout Post-Mortem + UW-Madison ECE 551/755",
        "title": "Dynamic L*di/dt Voltage Droop, Glitch-Free 4-Phase Staggered ICG & 2-FF Reset-Tree Synchronizer",
        "capability_axes": ["dynamic_ir_droop", "di_dt_stagger", "icg_glitch_free", "reset_tree_sync", "sky130hd_pdn", "ppa_exponential"],
        "hint_level_1": "Add a 2-FF async-assert/sync-deassert reset synchronizer and shift-register 4-phase wakeup (`en_q <= {en_q[2:0], 1'b1}`), and close didt_droop_sky130hd.json with 4-cycle stagger, latch-based ICG, reset fanout <=64, 12% decap, and wide Sky130 HD met4/met5 PDN.",
        "rtl_order": ["rtl/staggered_icg_reset_ctrl.sv"],
        "top_rtl_module": "staggered_icg_reset_ctrl",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_icg_didt_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_icg_didt_epic",
        "analytical_verifier": "icg_didt_droop_sky130hd",
        "analytical_relpath": "pnr/didt_droop_sky130hd.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=145.0,
            synth_area_worst=420.0,
            fmax_mhz_std=4800.0,
            fmax_mhz_worst=2400.0,
            power_mw_std=0.28,
            power_mw_worst=0.80,
            max_ff_limit=32,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/staggered_icg_reset_ctrl.sv": rtl_starter,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/didt_droop_sky130hd.json": pnr_starter,
        },
        "golden_patch": {
            "rtl/staggered_icg_reset_ctrl.sv": rtl_golden,
            "pnr/didt_droop_sky130hd.json": pnr_golden,
        },
    }


# ==============================================================================
# Task 14: L4_epic_asym_halo_antenna_and_sdc_audit
# ==============================================================================


def _task_epic_asym_halo_antenna_sdc() -> dict[str, Any]:
    readme = """# L4 Epic Task 14: Gray-Code CDC Coherency, SDC Constraint Audit, Asymmetric Macro Halos & Antenna ARC (`IHP SG13CMOS5L`)

## Specification
Audit and close BOTH dual-clock RTL coherency AND `IHP SG13CMOS5L` physical/SDC signoff:
1. **RTL (`rtl/cdc_sync_sdc_top.sv`)**:
   - Domain `clk_a` (500 MHz) increments a 4-bit counter `cnt_a` when `inc_a == 1'b1` and runs a 2-stage synchronous
     datapath `a_stage1 -> a_stage2` (`a_out = a_in + 8'd7`).
   - Domain `clk_b` (400 MHz, asynchronous to `clk_a`) receives the counter across the clock boundary and outputs
     `cnt_b_out[3:0]` via a 2-FF synchronizer.
   - Multi-bit CDC crossing MUST guarantee single-bit-change coherency (no corrupted non-adjacent values during
     asynchronous sampling across binary carry transitions like `4'b0111 -> 4'b1000`!).
2. **Physical + SDC Signoff Config (`pnr/asym_halo_antenna_sdc_sg13cmos5l.json`, `IHP SG13CMOS5L`)**:
   - Audit `false_path_on_sync_a_stage` and `cdc_max_delay_datapath_only_ns` (`clk_a=2.0 ns`, `clk_b=2.5 ns`).
   - Size asymmetric macro keepout halos (`halo_pin_edge_um` on M2-M4 pin-escape sides vs `halo_nonpin_edge_um` on
     non-pin sides) across 4 `120 x 80 um` SRAM macros (`total_halo_area <= 8600 um^2`, pin edge `>= 6.0 um`).
   - Resolve plasma-etch Antenna Rule Check (`PAR <= 400.0`) on a `480 um x 0.28 um` `Metal4` net driving a `0.22 um^2`
     gate using `metal_layer_hop_count` and/or `antenna_diode_en` (`diodes_per_net <= 2`).
"""

    rtl_starter = """module cdc_sync_sdc_top (
  input  logic       clk_a,
  input  logic       rst_a_n,
  input  logic       inc_a,
  input  logic [7:0] a_in,
  output logic [7:0] a_out,
  input  logic       clk_b,
  input  logic       rst_b_n,
  output logic [3:0] cdc_bus_obs,
  output logic [3:0] cnt_b_out
);
  logic [7:0] a_stage1, a_stage2;
  logic [3:0] cnt_a;
  logic [3:0] sync1_b, sync2_b;

  always_ff @(posedge clk_a or negedge rst_a_n) begin
    if (!rst_a_n) begin
      a_stage1 <= 8'd0; a_stage2 <= 8'd0; cnt_a <= 4'd0;
    end else begin
      a_stage1 <= a_in + 8'd7;
      a_stage2 <= a_stage1;
      if (inc_a) cnt_a <= cnt_a + 4'd1;
    end
  end
  assign a_out = a_stage2;
  assign cdc_bus_obs = cnt_a;

  always_ff @(posedge clk_b or negedge rst_b_n) begin
    if (!rst_b_n) begin
      sync1_b <= 4'd0; sync2_b <= 4'd0;
    end else begin
      sync1_b <= cdc_bus_obs;
      sync2_b <= sync1_b;
    end
  end
  assign cnt_b_out = sync2_b;
endmodule
"""

    rtl_golden = """module cdc_sync_sdc_top (
  input  logic       clk_a,
  input  logic       rst_a_n,
  input  logic       inc_a,
  input  logic [7:0] a_in,
  output logic [7:0] a_out,
  input  logic       clk_b,
  input  logic       rst_b_n,
  output logic [3:0] cdc_bus_obs,
  output logic [3:0] cnt_b_out
);
  // Domain A: synchronous datapath + Binary-to-Gray registered CDC transmitter (1-bit Hamming distance!)
  logic [7:0] a_stage1, a_stage2;
  logic [3:0] cnt_a, next_cnt_a, gray_a_q;
  logic [3:0] sync1_b, sync2_b;

  assign next_cnt_a = inc_a ? (cnt_a + 4'd1) : cnt_a;

  always_ff @(posedge clk_a or negedge rst_a_n) begin
    if (!rst_a_n) begin
      a_stage1 <= 8'd0; a_stage2 <= 8'd0; cnt_a <= 4'd0; gray_a_q <= 4'd0;
    end else begin
      a_stage1 <= a_in + 8'd7;
      a_stage2 <= a_stage1;
      cnt_a    <= next_cnt_a;
      gray_a_q <= next_cnt_a ^ (next_cnt_a >> 1);
    end
  end
  assign a_out       = a_stage2;
  assign cdc_bus_obs = gray_a_q;

  // Domain B: 2-FF synchronizer + Gray-to-Binary decoder
  always_ff @(posedge clk_b or negedge rst_b_n) begin
    if (!rst_b_n) begin
      sync1_b <= 4'd0; sync2_b <= 4'd0;
    end else begin
      sync1_b <= gray_a_q;
      sync2_b <= sync1_b;
    end
  end

  always_comb begin
    cnt_b_out[3] = sync2_b[3];
    cnt_b_out[2] = sync2_b[3] ^ sync2_b[2];
    cnt_b_out[1] = sync2_b[3] ^ sync2_b[2] ^ sync2_b[1];
    cnt_b_out[0] = sync2_b[3] ^ sync2_b[2] ^ sync2_b[1] ^ sync2_b[0];
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk_a = 0, rst_a_n = 0, inc_a = 0, clk_b = 0, rst_b_n = 0;
  logic [7:0] a_in = 8'd10, a_out;
  logic [3:0] cdc_bus_obs, cnt_b_out;
  cdc_sync_sdc_top dut (.*);
  always #4 clk_a = ~clk_a;
  always #5 clk_b = ~clk_b;

  initial begin
    rst_a_n = 0; rst_b_n = 0; #15; rst_a_n = 1; rst_b_n = 1;
    @(negedge clk_a); inc_a = 1; @(posedge clk_a); #1; inc_a = 0;
    repeat (4) @(posedge clk_b); #1;
    if (cnt_b_out !== 4'd1 || a_out !== 8'd17) begin $display("FAIL smoke cdc b=%0d a=%0d", cnt_b_out, a_out); $finish; end
    $display("PASS smoke_cdc_sdc");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_cdc_sdc_epic;
  logic clk_a = 0, rst_a_n = 0, inc_a = 0, clk_b = 0, rst_b_n = 0;
  logic [7:0] a_in = 8'd0, a_out;
  logic [3:0] cdc_bus_obs, cnt_b_out;
  cdc_sync_sdc_top dut (.*);
  always #4 clk_a = ~clk_a;
  always #7 clk_b = ~clk_b;

  logic [3:0] prev_bus, diff;
  int i, hd;

  initial begin
    rst_a_n = 0; rst_b_n = 0; #17; rst_a_n = 1; rst_b_n = 1;
    @(posedge clk_a); #1; prev_bus = cdc_bus_obs;

    // 1. Verify EVERY single counter increment changes AT MOST 1 BIT on `cdc_bus_obs` (exact Gray-code Hamming distance == 1!)
    //    AND verify synchronous a_in -> a_out pipeline!
    for (i = 0; i < 16; i = i + 1) begin
      @(negedge clk_a); inc_a = 1; a_in = 8'(i * 5);
      @(posedge clk_a); #1;
      diff = cdc_bus_obs ^ prev_bus;
      hd = int'(diff[0]) + int'(diff[1]) + int'(diff[2]) + int'(diff[3]);
      if (hd != 1) begin
        $display("FAIL MULTI_BIT_CDC_HAMMING_DIST=%0d step=%0d prev=%0b cur=%0b", hd, i, prev_bus, cdc_bus_obs);
        $finish;
      end
      prev_bus = cdc_bus_obs;
    end
    @(negedge clk_a); inc_a = 0; a_in = 8'd100;
    @(posedge clk_a); @(posedge clk_a); #1;
    if (a_out !== 8'd107) begin $display("FAIL sync_a_pipe got=%0d", a_out); $finish; end

    // 2. Step counter to 11, let Domain B synchronize -> must decode exact binary 11!
    for (i = 0; i < 11; i = i + 1) begin
      @(negedge clk_a); inc_a = 1; @(posedge clk_a); #1;
    end
    @(negedge clk_a); inc_a = 0;
    repeat (5) @(posedge clk_b); #1;
    if (cnt_b_out !== 4'd11) begin $display("FAIL gray_decode got=%0d exp=11", cnt_b_out); $finish; end

    $display("PASS asym_halo_antenna_cdc_epic transitions=27");
    $display("METRIC transitions=27");
    $finish;
  end
endmodule
"""

    pnr_starter = json.dumps(
        {
            "pdk": "ihp-sg13cmos5l",
            "false_path_on_sync_a_stage": True,
            "cdc_max_delay_datapath_only_ns": 0.0,
            "halo_pin_edge_um": 3.0,
            "halo_nonpin_edge_um": 3.0,
            "metal_layer_hop_count": 0,
            "antenna_diode_en": False,
            "diodes_per_net": 0,
        },
        indent=2,
    )
    pnr_golden = json.dumps(
        {
            "pdk": "ihp-sg13cmos5l",
            "false_path_on_sync_a_stage": False,
            "cdc_max_delay_datapath_only_ns": 1.6,
            "halo_pin_edge_um": 6.5,
            "halo_nonpin_edge_um": 2.5,
            "metal_layer_hop_count": 1,
            "antenna_diode_en": True,
            "diodes_per_net": 1,
        },
        indent=2,
    )

    return {
        "id": "L4_epic_asym_halo_antenna_and_sdc_audit",
        "tier": "L4_epic",
        "category": "epic_asym_halo_antenna_sdc",
        "course_alignment": "BOOM/OpenROAD & IHP SG13CMOS5L Tapeout Signoff + UW-Madison ECE 755",
        "title": "Gray-Code CDC Coherency, SDC False-Path Audit, Asymmetric Macro Halos & Antenna ARC (SG13CMOS5L)",
        "capability_axes": ["gray_cdc", "sdc_false_path_audit", "asymmetric_macro_halo", "antenna_arc", "ihp_sg13cmos5l", "ppa_exponential"],
        "hint_level_1": "Encode cnt_a into registered Gray code across the clk_a->clk_b boundary and decode in clk_b; in asym_halo_antenna_sdc_sg13cmos5l.json remove the bogus false_path, set cdc_max_delay in [0.8, 2.0]ns, use asymmetric halos (~6.5um pin / ~2.5um non-pin), and add layer-hopping + antenna diode to bring PAR <= 400.",
        "rtl_order": ["rtl/cdc_sync_sdc_top.sv"],
        "top_rtl_module": "cdc_sync_sdc_top",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_cdc_sdc_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_cdc_sdc_epic",
        "analytical_verifier": "asym_halo_antenna_sdc_sg13cmos5l",
        "analytical_relpath": "pnr/asym_halo_antenna_sdc_sg13cmos5l.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=760.0,
            synth_area_worst=2000.0,
            fmax_mhz_std=3600.0,
            fmax_mhz_worst=1800.0,
            power_mw_std=1.12,
            power_mw_worst=3.00,
            max_ff_limit=64,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/cdc_sync_sdc_top.sv": rtl_starter,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/asym_halo_antenna_sdc_sg13cmos5l.json": pnr_starter,
        },
        "golden_patch": {
            "rtl/cdc_sync_sdc_top.sv": rtl_golden,
            "pnr/asym_halo_antenna_sdc_sg13cmos5l.json": pnr_golden,
        },
    }


def get_tier4_epic_pnr_nightmare_tasks() -> list[dict[str, Any]]:
    return [
        _task_epic_cts_hold_avalanche(),
        _task_epic_icg_didt_reset_tree(),
        _task_epic_asym_halo_antenna_sdc(),
    ]
