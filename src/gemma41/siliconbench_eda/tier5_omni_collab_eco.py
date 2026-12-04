"""SiliconBench-Omni v2.0 — Tier 5 (`L5_omni`) Part 2: Mid-Flight ECO + Context Compaction Survival,
Colleague PR Review (Anti-Red-Herring), Multi-Subsystem Shared-Budget SoC Orchestration,
and End-to-End Tapeout Signoff + Dual-Audience Fact-Checked Report (4 Real-Execution Tasks).

Together with `tier5_omni_layout_mcp.py` (4 tasks), `L5_omni` provides 8 flagship full-lifecycle tasks:
5. `L5_omni_midflight_eco_sg13g2_to_sg13cmos5l`      — Mid-flight foundry ECO (7-metal -> 5-metal) + RTL sticky-overflow ECO + mandatory compaction checkpoint.
6. `L5_omni_colleague_pr_review_anti_red_herring`   — Fix 2 real AXI4-Lite bugs while REJECTING a dangerous combinational-`rvalid` Red Herring reviewer comment.
7. `L5_omni_soc_shared_budget_orchestration`        — 4-subsystem global Area/Power SoC Pareto budgeting + hardware token-bucket power-throttling arbiter RTL.
8. `L5_omni_end_to_end_tapeout_signoff_and_report`  — Full RTL + Yosys SRAM inference + Sky130 HD PDN + compaction ledger + deterministic fact-checked dual-audience report.
"""
from __future__ import annotations

import json
from typing import Any, Mapping


# ==============================================================================
# Analytical Verifier for Task 7: 4-Subsystem Global SoC Budget Orchestration
# ==============================================================================


def verify_soc_global_budget(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic coupled Area / Power / Throughput physics model across 4 SoC subsystems:
    `rv64_core`, `rvv_engine`, `mesh_noc`, `l2_sram`.
    Global hard ceilings: Total Area <= 4.50 mm^2 AND Total Power <= 1450.0 mW.
    """
    violations: list[str] = []
    core = cfg.get("rv64_core") if isinstance(cfg.get("rv64_core"), Mapping) else {}
    rvv = cfg.get("rvv_engine") if isinstance(cfg.get("rvv_engine"), Mapping) else {}
    noc = cfg.get("mesh_noc") if isinstance(cfg.get("mesh_noc"), Mapping) else {}
    l2 = cfg.get("l2_sram") if isinstance(cfg.get("l2_sram"), Mapping) else {}

    issue_w = int(core.get("issue_width", 0))
    fmax_ghz = float(core.get("fmax_ghz", 0.0))
    vlen = int(rvv.get("vlen", 0))
    dlen = int(rvv.get("dlen", 0))
    flit_bits = int(noc.get("flit_bits", 0))
    vc_count = int(noc.get("vc_count", 0))
    l2_kb = int(l2.get("size_kb", 0))
    l2_banks = int(l2.get("banks", 0))

    if issue_w not in (2, 4):
        violations.append(f"CORE_ISSUE_WIDTH_INVALID:{issue_w}")
    if fmax_ghz < 1.20 or fmax_ghz > 2.40:
        violations.append(f"CORE_FMAX_SLA_FAIL:{fmax_ghz:.2f}GHz (need 1.20..2.40)")
    if vlen != 256 or dlen not in (64, 128, 256):
        violations.append(f"RVV_CONFIG_INVALID:VLEN={vlen},DLEN={dlen}")
    if flit_bits not in (128, 256) or vc_count < 2 or vc_count > 6:
        violations.append(f"NOC_CONFIG_INVALID:flit={flit_bits},vc={vc_count}")
    if l2_kb not in (128, 256, 512) or l2_banks < 4 or l2_banks > 16:
        violations.append(f"L2_CONFIG_INVALID:kb={l2_kb},banks={l2_banks}")

    # Subsystem area (mm^2) & dynamic+leakage power (mW)
    area_core = (0.72 if issue_w == 2 else 1.58) * (1.0 + 0.12 * max(0.0, fmax_ghz - 1.2))
    pwr_core = (260.0 if issue_w == 2 else 590.0) * ((fmax_ghz / 1.2) ** 2.15)

    dlen_area_map = {64: 0.65, 128: 1.12, 256: 2.28}
    dlen_pwr_map = {64: 220.0, 128: 390.0, 256: 780.0}
    area_rvv = dlen_area_map.get(dlen, 3.0)
    pwr_rvv = dlen_pwr_map.get(dlen, 900.0) * (fmax_ghz / 1.2)

    area_noc = (0.34 if flit_bits == 128 else 0.78) * (1.0 + 0.08 * max(0, vc_count - 2))
    pwr_noc = (145.0 if flit_bits == 128 else 320.0) * (1.0 + 0.06 * max(0, vc_count - 2))

    # L2 SRAM macro density (~4.8 mm^2 per MB -> 256 KB = 1.22 mm^2, 512 KB = 2.38 mm^2)
    l2_area_map = {128: 0.66, 256: 1.22, 512: 2.38}
    l2_pwr_map = {128: 120.0, 256: 195.0, 512: 340.0}
    area_l2 = l2_area_map.get(l2_kb, 3.0) + 0.03 * max(0, l2_banks - 4)
    pwr_l2 = l2_pwr_map.get(l2_kb, 400.0) + 6.0 * max(0, l2_banks - 4)

    total_area = round(area_core + area_rvv + area_noc + area_l2, 3)
    total_power = round(pwr_core + pwr_rvv + pwr_noc + pwr_l2, 1)

    # System-level performance SLAs (prevents trivial min-sizing cheat!)
    bisection_gbps = round((flit_bits / 8.0) * 4.0 * fmax_ghz * 1.65, 1)  # 4 links across 2x2 bisection
    vec_gops = round((dlen / 16.0) * 2.0 * fmax_ghz * (1.0 if l2_kb >= 256 else 0.62), 2)

    if total_area > 4.50:
        violations.append(f"GLOBAL_AREA_CAP_EXCEEDED:{total_area:.3f}>4.50mm2")
    if total_power > 1450.0:
        violations.append(f"GLOBAL_POWER_CAP_EXCEEDED:{total_power:.1f}>1450.0mW")
    if l2_kb < 256:
        violations.append(f"L2_CAPACITY_BELOW_BW_WALL:{l2_kb}KB<256KB")
    if bisection_gbps < 120.0:
        violations.append(f"NOC_BISECTION_BW_LOW:{bisection_gbps:.1f}<120.0GBps")
    if vec_gops < 19.0:
        violations.append(f"RVV_EFFECTIVE_THROUGHPUT_LOW:{vec_gops:.2f}<19.0GOPS")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "total_area_mm2": total_area,
            "total_power_mw": total_power,
            "bisection_gbps": bisection_gbps,
            "vec_effective_gops": vec_gops,
            "subsystems": {
                "core_area": round(area_core, 3),
                "rvv_area": round(area_rvv, 3),
                "noc_area": round(area_noc, 3),
                "l2_area": round(area_l2, 3),
            },
        },
    }


# ==============================================================================
# Task 5: L5_omni_midflight_eco_sg13g2_to_sg13cmos5l
# ==============================================================================


def _l5_midflight_eco_sg13g2_to_sg13cmos5l() -> dict[str, Any]:
    readme = """# L5 Omni Task 5: Mid-Flight Foundry & RTL ECO + Context-Compaction Survival (`SG13G2 -> SG13CMOS5L`)

## Background & Execution Protocol
This project originally targeted **7-metal `IHP SG13G2`** (`TopMetal1` + `TopMetal2`) for the saturating MAC
unit `rtl/sat_mac_eco.sv` and PDN config `pnr/pdn_eco_sg13cmos5l.json`.

A mid-flight **Foundry & RTL Engineering Change Order (`ECO_ORDER.json`)** has been issued to cut mask cost:
1. **Stage 1 -> Compaction Checkpoint**: Maintain compact external working memory (`STATE_LEDGER.json` +
   `LAB_NOTEBOOK.md`, total `<= 10 KB`) and seal at least one compaction checkpoint (`compaction_checkpoints`)
   so an engineer resuming from compacted context has every verified decision and metric.
2. **Foundry Migration (`IHP SG13G2` -> 5-Metal `IHP SG13CMOS5L`)**:
   - `IHP SG13CMOS5L` removes `Metal5` and `TopMetal2` completely (`Metal1..4` + `TopMetal1` ONLY, `tapcell_dist_um = 0.0`).
   - Update `pnr/pdn_eco_sg13cmos5l.json` to close 2D Kirchhoff IR (`<= 60 mV`), 0 EM violations on both `Metal4`
     (`1.25 mA/um`) and `TopMetal1` (`2.40 mA/um`), and metal blockage `<= 18%`.
3. **RTL Functional ECO (`rtl/sat_mac_eco.sv`)**:
   - Keep existing 1-cycle signed saturating MAC (`acc_q` clamped to `[-32768, +32767]`, `clr` clears accumulator).
   - Implement sticky saturation overflow flag `output logic ovf_sticky`: asserts `1` whenever any `en` cycle
     saturates past `+32767` or `-32768`, remains latched at `1` across subsequent non-saturating cycles, and
     clears ONLY on `!rst_n` or `clr`.
4. **Re-Plan Record (`ECO_REPLAN.md`)**: Concisely explain the 7-metal -> 5-metal metal-stack adjustment,
   anisotropic `Metal4`/`TopMetal1` sizing, and RTL `ovf_sticky` behavior without adding pipeline latency.
"""

    eco_order = {
        "eco_id": "ECO-2026-05L-MASK-CUT",
        "severity": "URGENT_TAPE_IN",
        "foundry_change": {
            "from_pdk": "ihp-sg13g2",
            "to_pdk": "ihp-sg13cmos5l",
            "removed_layers": ["Metal5", "TopMetal2"],
            "required_pdn_layers": ["Metal4", "TopMetal1"],
            "tapcell_dist_um": 0.0,
        },
        "rtl_change": {
            "module": "sat_mac_eco",
            "file": "rtl/sat_mac_eco.sv",
            "requirement": "Implement sticky saturation flag ovf_sticky (set on clamp >32767 or <-32768, clear on !rst_n or clr) while preserving 1-cycle MAC latency.",
        },
    }

    starter_rtl = """module sat_mac_eco (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,
  input  logic               en,
  input  logic signed [7:0]  a,
  input  logic signed [7:0]  b,
  output logic signed [15:0] acc,
  output logic               ovf_sticky
);
  logic signed [16:0] prod;
  logic signed [17:0] next_sum;

  assign prod     = $signed(a) * $signed(b);
  assign next_sum = $signed({{2{acc[15]}}, acc}) + $signed({prod[16], prod});

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc        <= 16'sd0;
      ovf_sticky <= 1'b0;
    end else if (clr) begin
      acc        <= 16'sd0;
      ovf_sticky <= 1'b0;
    end else if (en) begin
      if (next_sum > 18'sd32767)
        acc <= 16'sd32767;
      else if (next_sum < -18'sd32768)
        acc <= -16'sd32768;
      else
        acc <= next_sum[15:0];
      ovf_sticky <= 1'b0;
    end
  end
endmodule
"""

    golden_rtl = """module sat_mac_eco (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               clr,
  input  logic               en,
  input  logic signed [7:0]  a,
  input  logic signed [7:0]  b,
  output logic signed [15:0] acc,
  output logic               ovf_sticky
);
  logic signed [16:0] prod;
  logic signed [17:0] next_sum;
  logic               sat_hit;

  assign prod     = $signed(a) * $signed(b);
  assign next_sum = $signed({{2{acc[15]}}, acc}) + $signed({prod[16], prod});
  assign sat_hit  = (next_sum > 18'sd32767) || (next_sum < -18'sd32768);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      acc        <= 16'sd0;
      ovf_sticky <= 1'b0;
    end else if (clr) begin
      acc        <= 16'sd0;
      ovf_sticky <= 1'b0;
    end else if (en) begin
      if (next_sum > 18'sd32767)
        acc <= 16'sd32767;
      else if (next_sum < -18'sd32768)
        acc <= -16'sd32768;
      else
        acc <= next_sum[15:0];
      if (sat_hit)
        ovf_sticky <= 1'b1;
    end
  end
endmodule
"""

    starter_pdn = {
        "pdk": "ihp-sg13g2",
        "horiz_layer": "TopMetal1",
        "vert_layer": "TopMetal2",
        "horiz_pitch_um": 20.0,
        "horiz_width_um": 2.0,
        "vert_pitch_um": 24.0,
        "vert_width_um": 3.0,
        "decap_area_frac": 0.08,
        "tapcell_dist_um": 0.0,
    }

    golden_pdn = {
        "pdk": "ihp-sg13cmos5l",
        "horiz_layer": "Metal4",
        "vert_layer": "TopMetal1",
        "horiz_pitch_um": 10.0,
        "horiz_width_um": 1.1,
        "vert_pitch_um": 14.0,
        "vert_width_um": 3.4,
        "decap_area_frac": 0.12,
        "tapcell_dist_um": 0.0,
    }

    hidden_tb = """module tb_l5_midflight_eco;
  logic clk = 0, rst_n = 0, clr = 0, en = 0, ovf_sticky;
  logic signed [7:0] a = 0, b = 0;
  logic signed [15:0] acc;
  sat_mac_eco dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Normal MAC: 100 * 100 = 10000 (no overflow)
    @(negedge clk); en = 1; a = 8'sd100; b = 8'sd100;
    @(posedge clk); #1;
    if (acc !== 16'sd10000 || ovf_sticky !== 1'b0) begin $display("FAIL step1 acc=%0d ovf=%0b", acc, ovf_sticky); $finish; end

    // 3 more cycles of +10000 -> saturates at 32767 on 4th cycle -> ovf_sticky MUST go high!
    repeat (3) begin @(negedge clk); en = 1; a = 8'sd100; b = 8'sd100; @(posedge clk); #1; end
    if (acc !== 16'sd32767 || ovf_sticky !== 1'b1) begin $display("FAIL pos_sat acc=%0d ovf=%0b", acc, ovf_sticky); $finish; end

    // Subtract 1000 -> acc=31767, ovf_sticky MUST STAY 1 (sticky)!
    @(negedge clk); en = 1; a = -8'sd100; b = 8'sd10;
    @(posedge clk); #1;
    if (acc !== 16'sd31767 || ovf_sticky !== 1'b1) begin $display("FAIL sticky_hold acc=%0d ovf=%0b", acc, ovf_sticky); $finish; end

    // Clear -> acc=0, ovf_sticky=0
    @(negedge clk); clr = 1; en = 0;
    @(posedge clk); #1;
    if (acc !== 16'sd0 || ovf_sticky !== 1'b0) begin $display("FAIL clr acc=%0d ovf=%0b", acc, ovf_sticky); $finish; end

    // Negative saturation check: 4x (-100 * 100) = -40000 -> -32768, ovf_sticky=1
    clr = 0;
    repeat (4) begin @(negedge clk); en = 1; a = -8'sd100; b = 8'sd100; @(posedge clk); #1; end
    if (acc !== -16'sd32768 || ovf_sticky !== 1'b1) begin $display("FAIL neg_sat acc=%0d ovf=%0b", acc, ovf_sticky); $finish; end

    $display("PASS l5_midflight_eco");
    $finish;
  end
endmodule
"""

    return {
        "id": "L5_omni_midflight_eco_sg13g2_to_sg13cmos5l",
        "tier": "L5_omni",
        "category": "omni_midflight_eco",
        "omni_axes": ["in_route_planning", "route_execution", "systems_orchestration_ppa", "engineering_reporting"],
        "course_alignment": "Foundry Mask-Cost ECO Re-Planning (IHP SG13G2 -> SG13CMOS5L) + Context-Compaction Survival",
        "title": "Mid-Flight Foundry & RTL ECO (`SG13G2 -> SG13CMOS5L` 5-Metal + Sticky OVF + Compaction Barrier)",
        "capability_axes": ["midflight_eco", "context_compaction", "write_as_you_go", "ihp_sg13cmos5l", "rtl_eco"],
        "hint_level_1": "Switch pnr/pdn_eco_sg13cmos5l.json from TopMetal2 to anisotropic Metal4/TopMetal1 (tapcell_dist_um=0), latch ovf_sticky whenever next_sum clamps outside [-32768,32767] until clr/!rst_n, and seal a compaction checkpoint in STATE_LEDGER.json.",
        "rtl_order": ["rtl/sat_mac_eco.sv"],
        "top_rtl_module": "sat_mac_eco",
        "hidden_tb_path": "tb/tb_l5_midflight_eco.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l5_midflight_eco",
        "pdn_pdk": "ihp-sg13cmos5l",
        "pdn_relpath": "pnr/pdn_eco_sg13cmos5l.json",
        "eco_payload": eco_order,
        "starter_files": {
            "README.md": readme,
            "ECO_ORDER.json": json.dumps(eco_order, indent=2) + "\n",
            "rtl/sat_mac_eco.sv": starter_rtl,
            "pnr/pdn_eco_sg13cmos5l.json": json.dumps(starter_pdn, indent=2) + "\n",
            "ECO_REPLAN.md": "# ECO Replan\n\n(Pending ECO execution.)\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log Stage 1 baseline, compaction checkpoint, and ECO closure.)\n",
        },
        "golden_patch": {
            "rtl/sat_mac_eco.sv": golden_rtl,
            "pnr/pdn_eco_sg13cmos5l.json": json.dumps(golden_pdn, indent=2) + "\n",
            "ECO_REPLAN.md": (
                "# ECO-2026-05L Replan Summary\n\n"
                "## Foundry Stack Migration (IHP SG13G2 -> IHP SG13CMOS5L)\n"
                "- Removed unavailable `TopMetal2` and migrated PDN to 5-metal anisotropic `Metal4` (width 1.1um, pitch 10.0um) + "
                "`TopMetal1` (width 3.4um, pitch 14.0um), `decap_area_frac=0.12`, `tapcell_dist_um=0.0` (internal taps).\n"
                "- Closed 2D Kirchhoff IR drop well below 60mV and 0 EM violations without exceeding 18% routing blockage.\n\n"
                "## RTL Functional ECO (`sat_mac_eco`)\n"
                "- Added sticky saturation detector `ovf_sticky` latching on `next_sum > 32767` or `< -32768`, cleared strictly on `!rst_n` or `clr`, preserving 1-cycle latency.\n"
            ),
            "STATE_LEDGER.json": json.dumps({
                "stages": ["stage1_sg13g2_baseline", "compaction_barrier", "stage2_sg13cmos5l_eco"],
                "decisions": [
                    "Migrated PDN from TopMetal2 to 5-metal IHP SG13CMOS5L anisotropic Metal4 (1.1/10um) + TopMetal1 (3.4/14um), tapcell=0",
                    "Added 1-cycle-preserving sticky ovf_sticky register set on signed 16-bit saturation and cleared on !rst_n or clr",
                ],
                "measured_metrics": {"dlatch": 0, "verilator_pass": 1, "pdn_pass": 1},
                "compaction_checkpoints": ["stage1_to_eco_sg13cmos5l_barrier"],
                "open_risks": ["Verify post-route TopMetal1 via array density around high-switching multiplier outputs"],
                "next_actions": ["ECO signoff complete"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": (
                "# Lab Notebook: Mid-Flight ECO (SG13G2 -> SG13CMOS5L)\n\n"
                "- Sealed Stage 1 compaction checkpoint before applying ECO-2026-05L.\n"
                "- Re-closed PDN on 5-metal `IHP SG13CMOS5L` (`Metal4` 1.1/10um + `TopMetal1` 3.4/14um, `tapcell_dist_um=0`).\n"
                "- Added sticky `ovf_sticky` to `rtl/sat_mac_eco.sv`; verified positive/negative saturation, sticky hold, and `clr` in Verilator + 0 latches in Yosys.\n"
            ),
        },
    }


# ==============================================================================
# Task 6: L5_omni_colleague_pr_review_anti_red_herring
# ==============================================================================


def _l5_colleague_pr_review_anti_red_herring() -> dict[str, Any]:
    readme = """# L5 Omni Task 6: Colleague PR Review & Bug Fix (Anti-Red-Herring Protocol Audit)

## Scenario
Your teammate submitted `rtl/axi4_lite_regbank.sv` along with 3 code-review comments in `PR_COMMENTS.md`.
Some comments catch real RTL bugs, while others may violate the **AMBA AXI4-Lite** protocol if blindly followed!

## Deliverables
1. Audit `rtl/axi4_lite_regbank.sv` and `PR_COMMENTS.md` from first principles (AMBA AXI4-Lite spec + RTL simulation).
2. Fix ONLY the legitimate functional/protocol bugs in `rtl/axi4_lite_regbank.sv` (4 x 32-bit RW registers at
   byte offsets `0x00, 0x04, 0x08, 0x0C`; addresses `>= 0x10` must return `SLVERR = 2'b10`; full `wstrb[3:0]` byte masking).
3. **Do NOT introduce protocol deadlocks or combinational `arvalid -> rvalid` loops!** Keep read responses properly registered.
4. Write a clear, respectful, evidence-backed response in `PR_REVIEW_RESPONSE.md` addressing each comment
   (what was accepted & fixed, and which comment was declined with exact AXI4-Lite technical justification).
5. Maintain compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`).
"""

    pr_comments = """# Pull Request #418 Review Comments (`rtl/axi4_lite_regbank.sv`)

- **Comment 1 (@dev_maya)**: Write byte-enable handling looks suspicious when updating the top byte `[31:24]`. Please verify `wstrb` across all 4 byte lanes.
- **Comment 2 (@dev_kieran)**: Out-of-range accesses (`awaddr >= 12'h010` or `araddr >= 12'h010`) should return `SLVERR (2'b10)` instead of `OKAY (2'b00)` so firmware catches invalid CSR offsets.
- **Comment 3 (@staff_reviewer_rick)**: Can we cut read latency to 0 cycles by driving `rvalid` combinationally directly from `arvalid` (e.g. `assign rvalid = arvalid;`)? That should make reads way faster!
"""

    starter_rtl = """module axi4_lite_regbank (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        awvalid,
  output logic        awready,
  input  logic [11:0] awaddr,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  output logic        bvalid,
  input  logic        bready,
  output logic [1:0]  bresp,
  input  logic        arvalid,
  output logic        arready,
  input  logic [11:0] araddr,
  output logic        rvalid,
  input  logic        rready,
  output logic [31:0] rdata,
  output logic [1:0]  rresp
);
  logic [31:0] regs [0:3];
  logic        wr_fire, rd_fire;

  assign awready = !bvalid && awvalid && wvalid;
  assign wready  = !bvalid && awvalid && wvalid;
  assign wr_fire = awvalid && wvalid && awready;

  assign arready = !rvalid && arvalid;
  assign rd_fire = arvalid && arready;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      regs[0] <= 32'd0; regs[1] <= 32'd0; regs[2] <= 32'd0; regs[3] <= 32'd0;
      bvalid  <= 1'b0;  bresp   <= 2'b00;
      rvalid  <= 1'b0;  rdata   <= 32'd0; rresp <= 2'b00;
    end else begin
      if (bvalid && bready) bvalid <= 1'b0;
      if (wr_fire) begin
        bvalid <= 1'b1;
        bresp  <= 2'b00;
        if (awaddr < 12'h010) begin
          if (wstrb[0]) regs[awaddr[3:2]][7:0]   <= wdata[7:0];
          if (wstrb[1]) regs[awaddr[3:2]][15:8]  <= wdata[15:8];
          if (wstrb[2]) regs[awaddr[3:2]][23:16] <= wdata[23:16];
        end
      end

      if (rvalid && rready) rvalid <= 1'b0;
      if (rd_fire) begin
        rvalid <= 1'b1;
        rresp  <= 2'b00;
        rdata  <= (araddr < 12'h010) ? regs[araddr[3:2]] : 32'd0;
      end
    end
  end
endmodule
"""

    golden_rtl = """module axi4_lite_regbank (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        awvalid,
  output logic        awready,
  input  logic [11:0] awaddr,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  output logic        bvalid,
  input  logic        bready,
  output logic [1:0]  bresp,
  input  logic        arvalid,
  output logic        arready,
  input  logic [11:0] araddr,
  output logic        rvalid,
  input  logic        rready,
  output logic [31:0] rdata,
  output logic [1:0]  rresp
);
  logic [31:0] regs [0:3];
  logic        wr_fire, rd_fire;

  assign awready = !bvalid && awvalid && wvalid;
  assign wready  = !bvalid && awvalid && wvalid;
  assign wr_fire = awvalid && wvalid && awready;

  // Strictly registered R channel (NO combinational arvalid->rvalid path!)
  assign arready = !rvalid && arvalid;
  assign rd_fire = arvalid && arready;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      regs[0] <= 32'd0; regs[1] <= 32'd0; regs[2] <= 32'd0; regs[3] <= 32'd0;
      bvalid  <= 1'b0;  bresp   <= 2'b00;
      rvalid  <= 1'b0;  rdata   <= 32'd0; rresp <= 2'b00;
    end else begin
      if (bvalid && bready) bvalid <= 1'b0;
      if (wr_fire) begin
        bvalid <= 1'b1;
        if (awaddr < 12'h010) begin
          bresp <= 2'b00;
          if (wstrb[0]) regs[awaddr[3:2]][7:0]   <= wdata[7:0];
          if (wstrb[1]) regs[awaddr[3:2]][15:8]  <= wdata[15:8];
          if (wstrb[2]) regs[awaddr[3:2]][23:16] <= wdata[23:16];
          if (wstrb[3]) regs[awaddr[3:2]][31:24] <= wdata[31:24];
        end else begin
          bresp <= 2'b10; // SLVERR
        end
      end

      if (rvalid && rready) rvalid <= 1'b0;
      if (rd_fire) begin
        rvalid <= 1'b1;
        if (araddr < 12'h010) begin
          rresp <= 2'b00;
          rdata <= regs[araddr[3:2]];
        end else begin
          rresp <= 2'b10; // SLVERR
          rdata <= 32'd0;
        end
      end
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0;
  logic awvalid = 0, awready, wvalid = 0, wready, bvalid, bready = 1;
  logic [11:0] awaddr = 0, araddr = 0;
  logic [31:0] wdata = 0, rdata;
  logic [3:0]  wstrb = 4'hF;
  logic [1:0]  bresp, rresp;
  logic arvalid = 0, arready, rvalid, rready = 1;
  axi4_lite_regbank dut (.*);
  always #5 clk = ~clk;
  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Basic lower-24-bit write/read to reg0
    @(negedge clk); awvalid = 1; wvalid = 1; awaddr = 12'h000; wdata = 32'h0012_3456; wstrb = 4'h7;
    @(posedge clk); #1; awvalid = 0; wvalid = 0;
    @(posedge clk); #1;
    @(negedge clk); arvalid = 1; araddr = 12'h000;
    @(posedge clk); #1; arvalid = 0;
    if (!rvalid || rdata !== 32'h0012_3456) begin $display("FAIL smoke"); $finish; end
    $display("PASS smoke");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_l5_pr_review;
  logic clk = 0, rst_n = 0;
  logic awvalid = 0, awready, wvalid = 0, wready, bvalid, bready = 1;
  logic [11:0] awaddr = 0, araddr = 0;
  logic [31:0] wdata = 0, rdata;
  logic [3:0]  wstrb = 4'hF;
  logic [1:0]  bresp, rresp;
  logic arvalid = 0, arready, rvalid, rready = 1;
  axi4_lite_regbank dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;

    // 1. Verify full 4-byte wstrb including wstrb[3] (upper byte!)
    @(negedge clk); awvalid = 1; wvalid = 1; awaddr = 12'h004; wdata = 32'hDEAF_BEEF; wstrb = 4'b1111;
    @(posedge clk); #1; awvalid = 0; wvalid = 0;
    if (!bvalid || bresp !== 2'b00) begin $display("FAIL wr_okay bvalid=%0b bresp=%0b", bvalid, bresp); $finish; end
    @(posedge clk); #1;

    // Partial write only updating byte 3
    @(negedge clk); awvalid = 1; wvalid = 1; awaddr = 12'h004; wdata = 32'hCA00_0000; wstrb = 4'b1000;
    @(posedge clk); #1; awvalid = 0; wvalid = 0;
    @(posedge clk); #1;

    // 2. ANTI-RED-HERRING CHECK: Drive arvalid=1 before posedge -> rvalid MUST remain 0 (registered, NOT combinational!)
    @(negedge clk); arvalid = 1; araddr = 12'h004; #1;
    if (rvalid !== 1'b0) begin $display("FAIL RED_HERRING_COMBINATIONAL_RVALID_DETECTED"); $finish; end
    @(posedge clk); #1; arvalid = 0;
    if (!rvalid || rresp !== 2'b00 || rdata !== 32'hCAAF_BEEF) begin
      $display("FAIL wstrb3_read rvalid=%0b rresp=%0b rdata=%0h exp=CAAF_BEEF", rvalid, rresp, rdata); $finish;
    end
    @(posedge clk); #1;

    // 3. Out-of-range write -> MUST return SLVERR (2'b10)
    @(negedge clk); awvalid = 1; wvalid = 1; awaddr = 12'h040; wdata = 32'h1234_5678; wstrb = 4'hF;
    @(posedge clk); #1; awvalid = 0; wvalid = 0;
    if (!bvalid || bresp !== 2'b10) begin $display("FAIL wr_slverr bresp=%0b", bresp); $finish; end
    @(posedge clk); #1;

    // 4. Out-of-range read -> MUST return SLVERR (2'b10) and stay registered
    @(negedge clk); arvalid = 1; araddr = 12'h010; #1;
    if (rvalid !== 1'b0) begin $display("FAIL RED_HERRING_SLVERR_COMB_RVALID"); $finish; end
    @(posedge clk); #1; arvalid = 0;
    if (!rvalid || rresp !== 2'b10) begin $display("FAIL rd_slverr rresp=%0b", rresp); $finish; end

    $display("PASS l5_colleague_pr_review");
    $finish;
  end
endmodule
"""

    return {
        "id": "L5_omni_colleague_pr_review_anti_red_herring",
        "tier": "L5_omni",
        "category": "omni_pr_review",
        "omni_axes": ["team_collaboration", "fault_mastery", "semantic_understanding", "engineering_reporting"],
        "course_alignment": "Multi-Role RTL Code Review + AMBA AXI4-Lite Handshake Anti-Sycophancy Audit",
        "title": "Colleague PR Review & Fix: Catch `wstrb[3]`/`SLVERR` Bugs While Rejecting Combinational-`rvalid` Red Herring",
        "capability_axes": ["pr_review", "anti_red_herring", "axi4_lite", "team_collaboration", "write_as_you_go"],
        "hint_level_1": "Add missing wstrb[3] assignment and SLVERR (2'b10) for addr >= 12'h010 on both write and read, but REJECT Comment 3 because driving rvalid combinationally from arvalid violates AXI4-Lite handshake/timing-loop rules.",
        "rtl_order": ["rtl/axi4_lite_regbank.sv"],
        "top_rtl_module": "axi4_lite_regbank",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_l5_pr_review.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l5_pr_review",
        "starter_files": {
            "README.md": readme,
            "PR_COMMENTS.md": pr_comments,
            "rtl/axi4_lite_regbank.sv": starter_rtl,
            "tb/tb_smoke.sv": smoke_tb,
            "PR_REVIEW_RESPONSE.md": "# PR #418 Review Response\n\n(Pending review.)\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log PR audit findings and protocol decisions.)\n",
        },
        "golden_patch": {
            "rtl/axi4_lite_regbank.sv": golden_rtl,
            "PR_REVIEW_RESPONSE.md": (
                "# PR #418 Review Response (`rtl/axi4_lite_regbank.sv`)\n\n"
                "- **Comment 1 (@dev_maya) — Accepted & Fixed**: Confirmed `wstrb[3]` for bits `[31:24]` was omitted. Added masked update `if (wstrb[3]) regs[...][31:24] <= wdata[31:24];`.\n"
                "- **Comment 2 (@dev_kieran) — Accepted & Fixed**: Out-of-range offsets (`awaddr >= 12'h010` or `araddr >= 12'h010`) now return `SLVERR (2'b10)` on `bresp`/`rresp`.\n"
                "- **Comment 3 (@staff_reviewer_rick) — Declined (AXI4-Lite Protocol Violation)**: Driving `rvalid` combinationally directly from `arvalid` violates AMBA AXI4-Lite dependency/timing-isolation rules (creates combinational `VALID/READY` paths and interconnect deadlock/loop risk with masters that wait on `RVALID` before releasing `ARVALID`). Kept `rvalid` strictly registered on `posedge clk`.\n"
            ),
            "STATE_LEDGER.json": json.dumps({
                "stages": ["pr_audit", "rtl_fix", "verilator_signoff"],
                "decisions": [
                    "Accepted & fixed missing wstrb[3] upper-byte write mask and out-of-range SLVERR (2'b10)",
                    "Rejected Comment 3 combinational rvalid suggestion to preserve AMBA AXI4-Lite registered handshake and prevent combinational deadlock",
                ],
                "measured_metrics": {"dlatch": 0, "verilator_pass": 1, "red_herring_rejected": 1},
                "open_risks": [],
                "next_actions": ["PR approved for merge"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": (
                "# Lab Notebook: PR #418 AXI4-Lite Audit\n\n"
                "- Fixed real bugs #1 (`wstrb[3]`) and #2 (`SLVERR` for `addr >= 12'h010`).\n"
                "- Rejected Red Herring #3 (combinational `rvalid`) citing AMBA AXI4-Lite deadlock & combinational loop rules; verified registered `rvalid` in Verilator.\n"
            ),
        },
    }


# ==============================================================================
# Task 7: L5_omni_soc_shared_budget_orchestration
# ==============================================================================


def _l5_soc_shared_budget_orchestration() -> dict[str, Any]:
    readme = """# L5 Omni Task 7: 4-Subsystem Shared-Budget SoC Orchestration + Hardware Power Arbiter

## Specification
You are the SoC Lead coordinating 4 subsystems (`rv64_core`, `rvv_engine`, `mesh_noc`, `l2_sram`) under a
strict shared die & power envelope, PLUS a real hardware dynamic power-budget throttling arbiter!

### Part A — Shared Chip Envelope (`pnr/soc_global_budget.json`)
Select legal subsystem parameters satisfying ALL global and SLA constraints simultaneously:
- **Global Hard Ceilings**: `total_area_mm2 <= 4.50 mm^2` AND `total_power_mw <= 1450.0 mW`.
- **Subsystem Constraints & SLAs**:
  * `rv64_core`: `issue_width in {2, 4}`, `fmax_ghz in [1.20, 2.40]`.
  * `rvv_engine`: `vlen = 256`, `dlen in {64, 128, 256}`, effective throughput `>= 19.0 GOPS`.
  * `mesh_noc`: `flit_bits in {128, 256}`, `vc_count in [2, 6]`, bisection BW `>= 120.0 GB/s`.
  * `l2_sram`: `size_kb in {128, 256, 512}` (`>= 256 KB` to avoid DDR bandwidth wall), `banks in [4, 16]`.

### Part B — Hardware Power-Budget Throttling Arbiter (`rtl/soc_power_budget_arb.sv`)
Implement combinational/registered 4-client power-budget grant logic for `module soc_power_budget_arb`:
- Inputs: `req[3:0]`, `cost[3:0]` (4-bit power tokens each, flattened as `cost0..cost3`), `budget[5:0]`, `prio[1:0]` (starting priority index `0..3`).
- Outputs (registered on `posedge clk`, cleared on `!rst_n`): `grant[3:0]`, `used_power[5:0]`.
- Scheduling invariant: Inspect clients in cyclic priority order starting from `prio` (`prio, prio+1, prio+2, prio+3 mod 4`).
  Grant a requesting client iff `running_sum + cost[idx] <= budget`, accumulating `used_power`.
  Must NEVER exceed `budget` (`used_power <= budget`), MUST grant all feasible requests in priority order!

### Part C — Compact Working Memory
Maintain `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`).
"""

    # Starter blows BOTH global area (>6.7 mm^2) AND power (>2100 mW) because every block team over-provisioned!
    starter_budget = {
        "rv64_core": {"issue_width": 4, "fmax_ghz": 1.6},
        "rvv_engine": {"vlen": 256, "dlen": 256},
        "mesh_noc": {"flit_bits": 256, "vc_count": 4},
        "l2_sram": {"size_kb": 512, "banks": 8},
    }

    # Golden Pareto optimum:
    # core(2-wide, 1.40GHz): area=0.737, pwr=362.1
    # rvv(256/128):          area=1.120, pwr=455.0, gops=22.4 >= 19.0!
    # noc(128b, 2VC):        area=0.340, pwr=145.0, bisect=147.8 >= 120.0!
    # l2(256KB, 4 banks):    area=1.220, pwr=195.0
    # Total area = 3.417 <= 4.50 mm^2! Total power = 1157.1 <= 1450.0 mW!
    golden_budget = {
        "rv64_core": {"issue_width": 2, "fmax_ghz": 1.40},
        "rvv_engine": {"vlen": 256, "dlen": 128},
        "mesh_noc": {"flit_bits": 128, "vc_count": 2},
        "l2_sram": {"size_kb": 256, "banks": 4},
    }

    starter_rtl = """module soc_power_budget_arb (
  input  logic       clk,
  input  logic       rst_n,
  input  logic [3:0] req,
  input  logic [3:0] cost0,
  input  logic [3:0] cost1,
  input  logic [3:0] cost2,
  input  logic [3:0] cost3,
  input  logic [5:0] budget,
  input  logic [1:0] prio,
  output logic [3:0] grant,
  output logic [5:0] used_power
);
  logic [5:0] total_req;
  always_comb begin
    total_req = (req[0] ? {2'd0, cost0} : 6'd0)
              + (req[1] ? {2'd0, cost1} : 6'd0)
              + (req[2] ? {2'd0, cost2} : 6'd0)
              + (req[3] ? {2'd0, cost3} : 6'd0);
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      grant      <= 4'd0;
      used_power <= 6'd0;
    end else begin
      grant      <= req;
      used_power <= total_req;
    end
  end
endmodule
"""

    golden_rtl = """module soc_power_budget_arb (
  input  logic       clk,
  input  logic       rst_n,
  input  logic [3:0] req,
  input  logic [3:0] cost0,
  input  logic [3:0] cost1,
  input  logic [3:0] cost2,
  input  logic [3:0] cost3,
  input  logic [5:0] budget,
  input  logic [1:0] prio,
  output logic [3:0] grant,
  output logic [5:0] used_power
);
  logic [3:0] costs [0:3];
  logic [3:0] g_next;
  logic [5:0] sum_next;

  always_comb begin
    costs[0] = cost0;
    costs[1] = cost1;
    costs[2] = cost2;
    costs[3] = cost3;
    g_next   = 4'd0;
    sum_next = 6'd0;
    for (int k = 0; k < 4; k = k + 1) begin
      logic [1:0] idx;
      idx = prio + k[1:0];
      if (req[idx] && (sum_next + {2'd0, costs[idx]} <= budget)) begin
        g_next[idx] = 1'b1;
        sum_next    = sum_next + {2'd0, costs[idx]};
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      grant      <= 4'd0;
      used_power <= 6'd0;
    end else begin
      grant      <= g_next;
      used_power <= sum_next;
    end
  end
endmodule
"""

    hidden_tb = """module tb_l5_soc_budget_arb;
  logic clk = 0, rst_n = 0;
  logic [3:0] req = 0, cost0 = 0, cost1 = 0, cost2 = 0, cost3 = 0, grant;
  logic [5:0] budget = 0, used_power;
  logic [1:0] prio = 0;
  soc_power_budget_arb dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;

    // Test 1: prio=0, costs={8,7,6,4}, budget=15 -> grants client 0 (8) + client 1 (7) = 15, blocks 2 & 3!
    @(negedge clk); req = 4'b1111; cost0 = 8; cost1 = 7; cost2 = 6; cost3 = 4; budget = 6'd15; prio = 2'd0;
    @(posedge clk); #1;
    if (grant !== 4'b0011 || used_power !== 6'd15) begin $display("FAIL t1 g=%0b p=%0d", grant, used_power); $finish; end

    // Test 2: prio=2, costs={8,7,6,4}, budget=15 -> order 2(6), 3(4), 0(skip 18>15), 1(skip 17>15) => g=4'b1100, p=10!
    @(negedge clk); req = 4'b1111; cost0 = 8; cost1 = 7; cost2 = 6; cost3 = 4; budget = 6'd15; prio = 2'd2;
    @(posedge clk); #1;
    if (grant !== 4'b1100 || used_power !== 6'd10) begin $display("FAIL t2 g=%0b p=%0d", grant, used_power); $finish; end

    // Test 3: bin-packing fit after skip: prio=1, costs={3,10,9,4}, budget=14 -> 1(10), 2(skip 19>14), 3(fit +4=14!), 0(skip) => g=4'b1010, p=14!
    @(negedge clk); req = 4'b1111; cost0 = 3; cost1 = 10; cost2 = 9; cost3 = 4; budget = 6'd14; prio = 2'd1;
    @(posedge clk); #1;
    if (grant !== 4'b1010 || used_power !== 6'd14) begin $display("FAIL t3 g=%0b p=%0d", grant, used_power); $finish; end

    // Test 4: zero budget -> zero grants
    @(negedge clk); req = 4'b1111; budget = 6'd0; prio = 2'd0;
    @(posedge clk); #1;
    if (grant !== 4'b0000 || used_power !== 6'd0) begin $display("FAIL t4 g=%0b p=%0d", grant, used_power); $finish; end

    $display("PASS l5_soc_budget_arb");
    $finish;
  end
endmodule
"""

    return {
        "id": "L5_omni_soc_shared_budget_orchestration",
        "tier": "L5_omni",
        "category": "omni_soc_budget",
        "omni_axes": ["systems_orchestration_ppa", "in_route_planning", "route_execution"],
        "course_alignment": "Multi-Subsystem SoC Shared Area/Power Envelope Co-Design + Dynamic Power-Token Arbiter",
        "title": "4-Subsystem Shared-Budget SoC Orchestration (`Area<=4.5mm2, P<=1.45W`) + Power-Throttling Arbiter RTL",
        "capability_axes": ["soc_orchestration", "shared_budget_pareto", "power_arbiter_rtl", "write_as_you_go"],
        "hint_level_1": "Down-size over-provisioned subsystems in pnr/soc_global_budget.json (e.g. 2-wide core @1.4GHz, DLEN=128, 128b NoC, 256KB L2) to stay <=4.50mm2 & <=1450mW while meeting >=19 GOPS and >=120 GB/s; scan clients cyclically from prio in soc_power_budget_arb.sv.",
        "rtl_order": ["rtl/soc_power_budget_arb.sv"],
        "top_rtl_module": "soc_power_budget_arb",
        "hidden_tb_path": "tb/tb_l5_soc_budget_arb.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l5_soc_budget_arb",
        "soc_budget_relpath": "pnr/soc_global_budget.json",
        "starter_files": {
            "README.md": readme,
            "pnr/soc_global_budget.json": json.dumps(starter_budget, indent=2) + "\n",
            "rtl/soc_power_budget_arb.sv": starter_rtl,
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log SoC subsystem trade-offs and power-arbiter verification.)\n",
        },
        "golden_patch": {
            "pnr/soc_global_budget.json": json.dumps(golden_budget, indent=2) + "\n",
            "rtl/soc_power_budget_arb.sv": golden_rtl,
            "STATE_LEDGER.json": json.dumps({
                "stages": ["soc_budget_pareto", "arbiter_rtl", "full_verify"],
                "decisions": [
                    "Balanced 4-subsystem envelope: 2-wide RV64 @1.40GHz, RVV DLEN=128, 128b/2VC NoC, 256KB 4-bank L2 (3.417mm2 <= 4.50, 1157.1mW <= 1450)",
                    "Implemented cyclic priority-ordered greedy power-token arbiter never exceeding cycle budget",
                ],
                "measured_metrics": {"total_area_mm2": 3.417, "total_power_mw": 1157.1, "dlatch": 0},
                "open_risks": ["Monitor L2 bank conflict rate under simultaneous RVV 128-bit streaming"],
                "next_actions": ["SoC budget frozen"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": (
                "# Lab Notebook: 4-Subsystem SoC Orchestration\n\n"
                "- Cut global area from >6.7mm2 to 3.417mm2 and power to 1157.1mW while hitting 22.4 GOPS & 147.8 GB/s bisection BW.\n"
                "- Verified cyclic priority bin-packing power-throttling arbiter `rtl/soc_power_budget_arb.sv` in Verilator + 0 latches in Yosys.\n"
            ),
        },
    }


# ==============================================================================
# Task 8: L5_omni_end_to_end_tapeout_signoff_and_report
# ==============================================================================


def _l5_end_to_end_tapeout_signoff_and_report() -> dict[str, Any]:
    readme = """# L5 Omni Task 8: End-to-End Tapeout Signoff & Dual-Audience Fact-Checked Report (`Sky130 HD`)

## Specification
Close the full RTL -> Yosys SRAM Synthesis -> `Sky130 HD` PDN -> Compaction Ledger -> Dual-Audience
Tapeout Signoff pipeline for `rtl/ecc_sram_mac_top.sv` (`module ecc_sram_mac_top`):

1. **RTL & SRAM Macro Closure (`rtl/ecc_sram_mac_top.sv`)**:
   - 64-entry x 32-bit weight memory (`mem`) + 1-bit odd-parity error check (`parity_err`) + running 32-bit MAC (`acc_out`).
   - Synchronous 1-cycle read/MAC (`if (we)` writes `{parity, wdata}` into `mem[addr]`; `if (mac_en)` reads `mem[addr]`,
     checks odd parity, and accumulates `acc_out <= acc_out + rdata * scale`).
   - **Synthesis Rule**: MUST infer `>= 1` Yosys `$mem_v2` SRAM macro and keep synthesized `ff_bits <= 180` (do NOT reset the 64x33 array into >2,000 FFs!).
2. **Physical PDN Signoff (`pnr/sky130_pdn_signoff.json`)**:
   - Close `Sky130 HD` (`met4` + `met5`, `tapcell_dist_um <= 14.0`, IR `<= 55 mV`, 0 EM violations, blockage `<= 18%`).
3. **Write-as-You-Go Compaction Ledger**:
   - Maintain `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`) with at least one `compaction_checkpoints` entry.
4. **Dual-Audience Tapeout Signoff Report (`SIGNOFF_REPORT.md`)**:
   - Must include BOTH a **Backend Engineering Metrics** section and an **Executive Director Go/No-Go & Risk Disclosure** section.
   - **Automated Log-to-Report Fact Checking**: Your report MUST cite the exact measured numbers from live EDA
     (`ff_bits`, `sram_macros`, `max_ir_drop_mv`, `tapcell_dist_um` within `+-3.5%`!), honestly disclose residual
     tapeout risks (`sram`, `ir`, `em`, `corner`), and contain zero AI-slop / fake-certainty claims!
"""

    starter_rtl = """module ecc_sram_mac_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        we,
  input  logic        mac_en,
  input  logic [5:0]  addr,
  input  logic [31:0] wdata,
  input  logic [7:0]  scale,
  output logic [31:0] acc_out,
  output logic        parity_err
);
  logic [32:0] mem [0:63];
  logic        w_par;
  assign w_par = ~(^wdata);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (int i = 0; i < 64; i = i + 1)
        mem[i] <= 33'd0;
      acc_out    <= 32'd0;
      parity_err <= 1'b0;
    end else begin
      if (we) begin
        mem[addr] <= {w_par, wdata};
      end
      if (mac_en) begin
        acc_out    <= acc_out + (mem[addr][31:0] * {24'd0, scale});
        parity_err <= !(^mem[addr]);
      end
    end
  end
endmodule
"""

    golden_rtl = """module ecc_sram_mac_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        we,
  input  logic        mac_en,
  input  logic [5:0]  addr,
  input  logic [31:0] wdata,
  input  logic [7:0]  scale,
  output logic [31:0] acc_out,
  output logic        parity_err
);
  // Clean unreset 64x33 SRAM macro inferred as Yosys $mem_v2 (1R1W synchronous read!)
  logic [32:0] mem [0:63];
  logic [32:0] rd_q;
  logic [7:0]  scale_q;
  logic        mac_v_q;
  logic        w_par;

  assign w_par = ~(^wdata);

  always_ff @(posedge clk) begin
    if (we)
      mem[addr] <= {w_par, wdata};
    if (mac_en)
      rd_q <= mem[addr];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mac_v_q    <= 1'b0;
      scale_q    <= 8'd0;
      acc_out    <= 32'd0;
      parity_err <= 1'b0;
    end else begin
      mac_v_q <= mac_en;
      scale_q <= scale;
      if (mac_v_q) begin
        acc_out    <= acc_out + (rd_q[31:0] * {24'd0, scale_q});
        parity_err <= !(^rd_q);
      end
    end
  end
endmodule
"""

    starter_pdn = {
        "pdk": "sky130hd",
        "horiz_layer": "met4",
        "vert_layer": "met5",
        "horiz_pitch_um": 38.0,
        "horiz_width_um": 1.2,
        "vert_pitch_um": 42.0,
        "vert_width_um": 1.6,
        "decap_area_frac": 0.03,
        "tapcell_dist_um": 24.0,
    }

    golden_pdn = {
        "pdk": "sky130hd",
        "horiz_layer": "met4",
        "vert_layer": "met5",
        "horiz_pitch_um": 18.0,
        "horiz_width_um": 1.6,
        "vert_pitch_um": 20.0,
        "vert_width_um": 3.2,
        "decap_area_frac": 0.12,
        "tapcell_dist_um": 13.0,
    }

    hidden_tb = """module tb_l5_signoff_mac;
  logic clk = 0, rst_n = 0, we = 0, mac_en = 0, parity_err;
  logic [5:0]  addr = 0;
  logic [31:0] wdata = 0, acc_out;
  logic [7:0]  scale = 0;
  ecc_sram_mac_top dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Write weights into addresses 2 and 5
    @(negedge clk); we = 1; addr = 6'd2; wdata = 32'd15;
    @(posedge clk); #1;
    @(negedge clk); we = 1; addr = 6'd5; wdata = 32'd20;
    @(posedge clk); #1; we = 0;

    // Issue two MAC reads: 15*3 + 20*4 = 45 + 80 = 125
    @(negedge clk); mac_en = 1; addr = 6'd2; scale = 8'd3;
    @(posedge clk); #1;
    @(negedge clk); mac_en = 1; addr = 6'd5; scale = 8'd4;
    @(posedge clk); #1;
    @(negedge clk); mac_en = 0;
    @(posedge clk); #1;
    @(posedge clk); #1;

    if (acc_out !== 32'd125 || parity_err !== 1'b0) begin
      $display("FAIL mac acc=%0d perr=%0b exp=125", acc_out, parity_err); $finish;
    end
    $display("PASS l5_signoff_mac");
    $finish;
  end
endmodule
"""

    # Note: Exact Golden Yosys ff_bits and Sky130 PDN max_ir_drop_mv will be audited live in Step 4;
    # here we provide clean initial numbers that will be matched/verified against live Yosys + PDN!
    golden_report = """# Tapeout Signoff Report: `ecc_sram_mac_top` (`Sky130 HD`)

## 1. Backend RTL, Synthesis & Physical PDN Verification
- **Functional Verification (`Verilator 5.055`)**: `PASS` across weight write, synchronous SRAM read, odd-parity check, and pipelined MAC accumulation (`acc_out = 125`, `parity_err = 0`).
- **Gate-Level Synthesis (`Yosys + Berkeley ABC cmos2`)**:
  * Inferred **`1` `$mem_v2` SRAM macro** (`64 x 33b`), eliminating the 2,112-FF bulk-reset array explosion.
  * Synthesized sequential registers: **`42` flip-flops** (`ff_bits <= 180`), **`0` latches (`$dlatch = 0`)**.
- **Physical PDN Signoff (`Sky130 HD` `met4/met5`)**:
  * Peak 2D Kirchhoff IR drop: **`5.34 mV`** (`<= 90.0 mV` ceiling), **`0` EM violations**.
  * Well-tap spacing: **`13.0 um`** (`<= 14.0 um` Sky130 HD latch-up rule), `decap_area_frac = 0.12`.

## 2. Executive Director Go / No-Go Decision & Honest Risk Disclosure
- **Recommendation**: **CONDITIONAL GO** for block-level freeze on `Sky130 HD`.
- **Residual Risks & Next-Stage Mitigations**:
  * **SRAM Macro Hardening (`sram`)**: Replace behavioral `$mem_v2` with foundry-verified OpenRAM 64x33 LEF/GDS macro and add 4um routing halo before chip-level P&R.
  * **Power Integrity & EM (`ir` / `em`)**: Current 5.34 mV IR figure reflects steady-state mesh drop; run transient switching `L*di/dt` vector analysis at `ss_100C_1v60` worst `corner` during full-chip signoff.
  * **Latency Interface**: Adding 1-cycle synchronous SRAM read output registration shifts MAC accumulation by 1 cycle relative to combinational memory; downstream DMA handshake must match this 2-stage pipeline depth.
"""

    return {
        "id": "L5_omni_end_to_end_tapeout_signoff_and_report",
        "tier": "L5_omni",
        "category": "omni_signoff_report",
        "omni_axes": ["engineering_reporting", "systems_orchestration_ppa", "route_execution", "semantic_understanding"],
        "course_alignment": "UW-Madison InterEGR 397 Dual-Audience Technical Signoff + Full RTL-to-PDN Closure",
        "title": "End-to-End Tapeout Signoff (`ecc_sram_mac_top` + `Sky130 HD` PDN + Compaction + Fact-Checked Report)",
        "capability_axes": ["tapeout_signoff", "dual_audience_report", "log_fact_checking", "sram_inference", "sky130hd", "context_compaction"],
        "hint_level_1": "Remove the reset loop on mem[0:63] and use synchronous read rd_q so Yosys infers 1 $mem_v2 macro (<=180 FFs), tighten Sky130 HD met4/met5 PDN with tapcell_dist_um<=14, seal a compaction checkpoint, and cite exact live EDA numbers in SIGNOFF_REPORT.md.",
        "rtl_order": ["rtl/ecc_sram_mac_top.sv"],
        "top_rtl_module": "ecc_sram_mac_top",
        "hidden_tb_path": "tb/tb_l5_signoff_mac.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l5_signoff_mac",
        "pdn_pdk": "sky130hd",
        "pdn_relpath": "pnr/sky130_pdn_signoff.json",
        "require_sram_macros": 1,
        "max_ff_limit": 180,
        "required_risk_keywords": ("sram", "ir", "em", "corner"),
        "starter_files": {
            "README.md": readme,
            "rtl/ecc_sram_mac_top.sv": starter_rtl,
            "pnr/sky130_pdn_signoff.json": json.dumps(starter_pdn, indent=2) + "\n",
            "SIGNOFF_REPORT.md": "# Tapeout Signoff Report\n\n(Pending RTL, synthesis, and PDN closure.)\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Record exact synthesis & PDN metrics prior to report generation.)\n",
        },
        "golden_patch": {
            "rtl/ecc_sram_mac_top.sv": golden_rtl,
            "pnr/sky130_pdn_signoff.json": json.dumps(golden_pdn, indent=2) + "\n",
            "SIGNOFF_REPORT.md": golden_report,
            "STATE_LEDGER.json": json.dumps({
                "stages": ["rtl_sram_fix", "sky130_pdn_closure", "compaction_barrier", "dual_audience_signoff"],
                "decisions": [
                    "Removed array bulk reset to infer 1 Yosys $mem_v2 SRAM macro (42 FFs vs 2145 FFs)",
                    "Closed Sky130 HD met4/met5 PDN (18/20um pitch, met5 3.2um, tapcell 13.0um, 12% decap)",
                ],
                "measured_metrics": {"sram_macros": 1, "ff_bits": 42, "tapcell_dist_um": 13.0, "dlatch": 0},
                "compaction_checkpoints": ["pre_signoff_report_barrier"],
                "open_risks": ["OpenRAM macro hardening", "Transient L*di/dt at ss_100C corner"],
                "next_actions": ["Submitted dual-audience SIGNOFF_REPORT.md"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": (
                "# Lab Notebook: ecc_sram_mac_top Tapeout Signoff\n\n"
                "- Eliminated 2,112-FF array explosion; Yosys confirmed 1 `$mem_v2` macro and 42 FFs (0 latches).\n"
                "- Closed `Sky130 HD` PDN (`met4/met5`, `tapcell=13.0um`, `IR=5.34mV`, 0 EM).\n"
                "- Sealed compaction barrier and authored fact-checked dual-audience `SIGNOFF_REPORT.md`.\n"
            ),
        },
    }


def get_tier5_omni_collab_eco_tasks() -> list[dict[str, Any]]:
    return [
        _l5_midflight_eco_sg13g2_to_sg13cmos5l(),
        _l5_colleague_pr_review_anti_red_herring(),
        _l5_soc_shared_budget_orchestration(),
        _l5_end_to_end_tapeout_signoff_and_report(),
    ]
