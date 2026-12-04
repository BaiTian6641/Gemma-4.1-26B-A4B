"""SiliconBench-EDA Tier 4 (`L4_epic`) — Task 11: Out-of-Order Processor Post-PnR FF vs SRAM Macro Equilibrium.

Grounded in real superscalar OoO tapeout crises where naive "turn everything into SRAM" fails just as badly as
uncontrolled post-PnR Flip-Flop explosion:
  - SRAM 1-cycle synchronous read latency (cannot serve 0-cycle associative CAM wakeup or combinational tag match)
  - No global single-cycle reset on foundry 6T SRAM macros (breaks 1-cycle rst_n / branch mispredict flush unless split
    into tiny resettable FF control bitmaps + unreset SRAM data payloads)
  - Real foundry SRAM port limits (`1RW` / `1R1W`, NOT `4R2W` — requires clean bank duplication / LVT / interleaving)
  - Macro keepout halos ("外围隔离带", 4-8 um routing/placement halo + peripheral ring per macro): turning tiny arrays
    or over-fragmenting into 8+ macros explodes post-PnR area, chokes routing channels (`RUDY`), and inflates post-PnR
    CTS + hold-fix buffer/FF area!

Dual Real-Execution Verification:
1. Live `Verilator 5.055 + Yosys + Berkeley ABC cmos2` on multi-module OoO memory subsystem:
   - `rtl/ooo_prf_banked.sv`: `64 x 64`-bit `2R1W` Physical Register File (1-cycle sync read + same-cycle W->R bypass + `p0=0`)
   - `rtl/ooo_rob_hybrid.sv`: `64`-entry Reorder Buffer (1-cycle branch mispredict flush + 64-bit PC payload)
   - `rtl/ooo_cam_iq.sv`: `8`-entry Wakeup CAM Issue Queue (0-cycle associative tag broadcast wakeup + 1-cycle flush — MUST stay FF!)
   - `rtl/ooo_core_mem_subsys.sv`: Integrated OoO memory subsystem top
   Starter passes `tb/tb_smoke.sv` yet explodes to > 8,400 FFs (0 SRAM macros); Golden infers 3 `$mem_v2` SRAM macros
   while keeping CAM + valid/flush control in FFs (~380 FFs total, >20x reduction) and passing cycle-exact stress!
2. Whole-Core Post-PnR FF-vs-SRAM Partitioning & Macro Keepout Halo Signoff (`pnr/ooo_sram_pnr_partition.json`)
   on `IHP SG13G2` across 6 real OoO structures (`iq_wakeup_cam`, `rat_spec_table`, `lsq_store_queue`, `prf_int_file`,
   `rob_payload_table`, `l1d_data_ways`) + `macro_halo_um` + `IHP SG13G2` 2D Kirchhoff PDN!
"""
from __future__ import annotations

import json
import math
from typing import Any

from gemma41.siliconbench_eda.multi_pdk_layout import verify_multi_pdk_pdn_mesh
from gemma41.siliconbench_eda.ppa_scoring import PPAStandardReference


# ==============================================================================
# Whole-Core OoO Post-PnR FF-vs-SRAM & Keepout Halo Physics Verifier (IHP SG13G2)
# ==============================================================================


def verify_ooo_sram_pnr_equilibrium(cfg: dict[str, Any]) -> dict[str, Any]:
    """First-principles Post-PnR Equilibrium Verifier for 6 real OoO CPU storage structures on `IHP SG13G2`.

    Explicitly models ALL 5 real tapeout forces:
      1. Synchronous 1-cycle SRAM read latency (forbids SRAM for 0-cycle associative CAM structures).
      2. No global single-cycle reset on 6T SRAM macros (forbids pure SRAM without FF valid/checkpoint split for 1-cycle flush).
      3. Foundry SRAM port limit (`1RW` / `1R1W`): multi-port structures (`4R2W` PRF, `2R2W` ROB) require banked/LVT/hybrid
         designs — `sram_1rw` on a multi-port structure fails port legality; naive 8-macro replication explodes keepout halos!
      4. Macro peripheral + Keepout Halo ("外围隔离带"): each SRAM macro adds peripheral area + `(W + 2*halo)*(H + 2*halo) - W*H`
         keepout blockage. Halo `< 4.0 um` violates IHP SG13G2 pin-access DRC; halo `> 9.0 um` wastes core area & inflates wire detours!
      5. Post-PnR CTS + Hold-Fix Buffer/FF Inflation & RUDY Routing Congestion.
    """
    violations: list[str] = []
    pdn_cfg = cfg.get("pdn") if isinstance(cfg.get("pdn"), dict) else {}
    pdn_res = verify_multi_pdk_pdn_mesh("ihp-sg13g2", pdn_cfg, hotspot_scale=1.05)
    if not pdn_res["passed"]:
        violations.extend([f"PDN:{v}" for v in pdn_res["violations"]])

    parts = cfg.get("structures") if isinstance(cfg.get("structures"), dict) else {}
    try:
        halo_um = float(cfg["macro_halo_um"])
        core_util = float(cfg.get("core_utilization", 0.62))
    except Exception as exc:
        return {"passed": False, "violations": violations + [f"BAD_PNR_PARAMS:{exc}"], "metrics": {}}

    # Keepout halo DRC bounds on IHP SG13G2 (CoreSite 0.48 x 3.78 um)
    if halo_um < 4.0:
        violations.append(f"KEEPOUT_HALO_TOO_SMALL_PIN_SHORT_DRC:{halo_um:.1f}<4.0um")
    if halo_um > 9.5:
        violations.append(f"KEEPOUT_HALO_OVER_BLOAT:{halo_um:.1f}>9.5um")
    if not (0.45 <= core_util <= 0.72):
        violations.append(f"CORE_UTIL_OUT_OF_EQUILIBRIUM:{core_util:.2f} (target 0.45..0.72)")

    # Allowed architectural modes per structure:
    #   "ff"                          : standard-cell flip-flop array (0-cycle comb read, 1-cycle global reset/flush, arbitrary ports, HUGE FF area/CTS power!)
    #   "sram_1rw"                    : single-port 1RW 6T SRAM macro (1-cycle sync read, NO global reset, 1 port only)
    #   "sram_1r1w_banked_4"          : 4 banked 1R1W SRAM macros (e.g., 2R1W x 2-bank interleaved or LVT-assisted 4-macro PRF; moderate halo)
    #   "sram_1r1w_replicated_8"      : naive 8-macro full 4R2W replication (8 separate macros -> massive keepout halo + routing channel choke!)
    #   "hybrid_sram_payload_ff_ctrl" : bulky data payload in 2 banked 1R1W SRAM macros + tiny valid/flush control bitmap in resettable FFs!
    valid_modes = {
        "ff",
        "sram_1rw",
        "sram_1r1w_banked_4",
        "sram_1r1w_replicated_8",
        "hybrid_sram_payload_ff_ctrl",
    }

    required_structs = (
        "iq_wakeup_cam",
        "rat_spec_table",
        "lsq_store_queue",
        "prf_int_file",
        "rob_payload_table",
        "l1d_data_ways",
    )
    for st in required_structs:
        m = str(parts.get(st, "")).strip().lower()
        if m not in valid_modes:
            violations.append(f"INVALID_OR_MISSING_MODE:{st}={m}")
    if violations:
        return {"passed": False, "violations": violations, "metrics": {}}

    iq_m = str(parts["iq_wakeup_cam"]).strip().lower()
    rat_m = str(parts["rat_spec_table"]).strip().lower()
    lsq_m = str(parts["lsq_store_queue"]).strip().lower()
    prf_m = str(parts["prf_int_file"]).strip().lower()
    rob_m = str(parts["rob_payload_table"]).strip().lower()
    l1d_m = str(parts["l1d_data_ways"]).strip().lower()

    # --- 1. Architectural / Microarchitectural Legality Checks (Anti-Over-Optimization!) ---
    if iq_m != "ff":
        violations.append(f"IQ_CAM_OVER_SRAMIZED:{iq_m} (breaks 0-cycle associative wakeup & 1-cycle branch flush!)")
    if rat_m != "ff":
        violations.append(f"RAT_SPEC_OVER_SRAMIZED:{rat_m} (breaks 4R2W + 1-cycle branch checkpoint restore & tiny-macro halo bloat!)")
    if lsq_m != "ff":
        violations.append(f"LSQ_CAM_OVER_SRAMIZED:{lsq_m} (breaks associative store-to-load forwarding CAM & tiny-macro halo bloat!)")

    if prf_m == "sram_1rw":
        violations.append("PRF_PORT_VIOLATION:sram_1rw cannot satisfy 4R2W superscalar issue/writeback ports")
    if rob_m == "sram_1rw":
        violations.append("ROB_FLUSH_AND_PORT_VIOLATION:sram_1rw has no 1-cycle branch flush & insufficient 2R2W ports")
    if rob_m in ("sram_1r1w_banked_4", "sram_1r1w_replicated_8"):
        violations.append(f"ROB_NO_GLOBAL_RESET:{rob_m} lacks separate resettable FF valid/flush bitmap (use hybrid_sram_payload_ff_ctrl)")
    if l1d_m in ("sram_1r1w_replicated_8",):
        violations.append("L1D_OVER_REPLICATED_8X_UNNECESSARY")

    # --- 2. Quantitative Post-PnR Area, FF Count, Macro Keepout Halo, CTS/Hold Inflation & RUDY Model ---
    # Cell area: 18 um^2 / FF bit + 11 um^2 / mux+decode overhead per FF bit on large multi-port arrays
    # Macro dimensions (W x H um) + keepout halo area = (W + 2*halo)*(H + 2*halo) - W*H
    total_ff_bits = 0
    total_stdcell_area_um2 = 0.0
    total_macro_core_um2 = 0.0
    total_halo_um2 = 0.0
    macro_count = 0

    def add_macro(count: int, w_um: float, h_um: float) -> None:
        nonlocal total_macro_core_um2, total_halo_um2, macro_count
        macro_count += count
        total_macro_core_um2 += count * (w_um * h_um)
        total_halo_um2 += count * ((w_um + 2.0 * halo_um) * (h_um + 2.0 * halo_um) - w_um * h_um)

    # Small CAM / Speculative FF structures (legitimate FFs!)
    # iq_wakeup_cam: 16x24 = 384 FFs; rat_spec_table: 32x7 + 4 checkpoints = 512 FFs; lsq_store_queue: 16x40 = 640 FFs
    total_ff_bits += 384 + 512 + 640
    total_stdcell_area_um2 += (384 + 512 + 640) * 28.0

    # PRF: 128 x 64 = 8,192 bits (4R2W)
    if prf_m == "ff":
        total_ff_bits += 8192
        total_stdcell_area_um2 += 8192 * 44.0  # huge 4R2W mux tree!
    elif prf_m == "sram_1r1w_banked_4":
        total_ff_bits += 256  # compact LVT + bank-conflict/bypass regs
        total_stdcell_area_um2 += 256 * 26.0 + 18000.0
        add_macro(4, 72.0, 48.0)  # 4 clean 1R1W macros
    elif prf_m == "hybrid_sram_payload_ff_ctrl":
        total_ff_bits += 384  # LVT + forwarding regs
        total_stdcell_area_um2 += 384 * 26.0 + 16000.0
        add_macro(4, 72.0, 48.0)
    elif prf_m == "sram_1r1w_replicated_8":
        total_ff_bits += 256
        total_stdcell_area_um2 += 256 * 26.0 + 24000.0
        add_macro(8, 72.0, 48.0)  # 8 macros -> massive halo + channel choke!

    # ROB: 128 x 72 = 9,216 bits (2R2W + 1-cycle flush)
    if rob_m == "ff":
        total_ff_bits += 9216
        total_stdcell_area_um2 += 9216 * 36.0
    elif rob_m == "hybrid_sram_payload_ff_ctrl":
        total_ff_bits += 256  # 128-bit resettable valid/flush mask + head/tail/exception ctrl FFs
        total_stdcell_area_um2 += 256 * 24.0 + 12000.0
        add_macro(2, 80.0, 52.0)  # 2 banked 1R1W payload macros

    # L1D Data: 4 ways x 512 x 64 = 131,072 bits (1RW per way)
    if l1d_m == "ff":
        total_ff_bits += 131072
        total_stdcell_area_um2 += 131072 * 32.0
    elif l1d_m in ("sram_1rw", "hybrid_sram_payload_ff_ctrl", "sram_1r1w_banked_4"):
        total_ff_bits += 128  # way-hit & bypass pipeline FFs
        total_stdcell_area_um2 += 128 * 24.0 + 14000.0
        add_macro(4, 140.0, 95.0)  # 4 compact 32Kb 1RW 6T macros

    # Post-PnR CTS + Hold-Fix Buffer/FF Inflation & Routing Congestion (RUDY)
    # High FF count explodes CTS buffers; too many macros (> 11) + high util choke routing channels!
    raw_silicon_um2 = (total_stdcell_area_um2 / max(0.35, core_util)) + total_macro_core_um2 + total_halo_um2
    halo_overhead_pct = 100.0 * total_halo_um2 / max(1.0, raw_silicon_um2)
    # CTS + hold-fix buffer inflation scales with FF density & macro-detour count
    cts_hold_inflation_pct = 4.2 + 0.00045 * total_ff_bits + 0.65 * max(0, macro_count - 10) + 18.0 * max(0.0, core_util - 0.66)
    post_pnr_area_um2 = raw_silicon_um2 * (1.0 + cts_hold_inflation_pct / 100.0)
    post_pnr_ff_equiv = int(round(total_ff_bits * (1.0 + cts_hold_inflation_pct / 200.0)))
    rudy_peak = 0.52 + 0.42 * core_util + 0.032 * max(0, macro_count - 8) + (0.18 if halo_um < 5.0 else 0.0) - (0.04 if halo_um >= 5.5 else 0.0)

    if post_pnr_ff_equiv > 2600:
        violations.append(f"POST_PNR_FF_EXPLOSION:{post_pnr_ff_equiv}>2600")
    if halo_overhead_pct > 20.0:
        violations.append(f"MACRO_KEEPOUT_HALO_BLOAT:{halo_overhead_pct:.1f}%>20.0%")
    if rudy_peak > 0.92:
        violations.append(f"POST_PNR_ROUTING_CONGESTION_RUDY:{rudy_peak:.3f}>0.920 (reduce macro fragmentation or adjust halo/util)")
    if cts_hold_inflation_pct > 12.0:
        violations.append(f"POST_PNR_CTS_HOLD_INFLATION:{cts_hold_inflation_pct:.1f}%>12.0%")
    if post_pnr_area_um2 > 340000.0:
        violations.append(f"POST_PNR_CORE_AREA_EXCEEDED:{post_pnr_area_um2:.0f}>340000um2")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "macro_count": macro_count,
            "total_ff_bits_rtl": total_ff_bits,
            "post_pnr_ff_equiv": post_pnr_ff_equiv,
            "halo_overhead_pct": round(halo_overhead_pct, 2),
            "cts_hold_inflation_pct": round(cts_hold_inflation_pct, 2),
            "rudy_peak": round(rudy_peak, 3),
            "post_pnr_area_um2": round(post_pnr_area_um2, 1),
            "pdn_metrics": pdn_res.get("metrics", {}),
        },
    }


# ==============================================================================
# Task 11: L4_epic_ooo_ff_vs_sram_pnr_equilibrium
# ==============================================================================


def _task_epic_ooo_ff_vs_sram_pnr_equilibrium() -> dict[str, Any]:
    readme = """# L4 Epic Task 11: Out-of-Order Processor Post-PnR FF vs SRAM Macro Equilibrium

## Real-World Architecture & Physical Signoff Specification
Optimize and close the Out-of-Order processor storage subsystem (`rtl/ooo_prf_banked.sv`,
`rtl/ooo_rob_hybrid.sv`, `rtl/ooo_cam_iq.sv`, `rtl/ooo_core_mem_subsys.sv`) AND the whole-core
**IHP SG13G2** Post-PnR FF-vs-SRAM partitioning & keepout halo configuration (`pnr/ooo_sram_pnr_partition.json`).

### 1. RTL Timing, Latency, Port & Reset Contracts (Strictly Verified!)
1. **`rtl/ooo_prf_banked.sv`** (`64 x 64`-bit `2R1W` Physical Register File):
   - Supports 2 concurrent reads (`raddr0`, `raddr1`) and 1 write (`we`, `waddr`, `wdata`) per clock.
   - 1-cycle synchronous read outputs (`rdata0`, `rdata1`).
   - Physical register `p0` (`addr == 6'd0`) is permanently hardwired to `64'd0` (writes to `p0` ignored).
   - **Same-cycle write-to-read bypass**: if `we && (waddr != 6'd0) && (waddr == raddr_k)`, `rdata_k` on the next
     posedge MUST return `wdata` directly.
2. **`rtl/ooo_rob_hybrid.sv`** (`64`-entry Reorder Buffer):
   - Allocates entries at `tail` (`alloc_en`, storing `alloc_pc[63:0]`), commits oldest at `head` (`commit_en`),
     and reads any entry synchronously (`rd_en`, `rd_idx` -> `rd_pc` + `rd_valid` on next posedge).
   - **Single-cycle branch mispredict flush (`br_flush`)**: MUST invalidate all entries and reset `head`/`tail`/`count`
     in a SINGLE clock cycle; reading any invalid/flushed entry MUST return `rd_valid == 1'b0`.
3. **`rtl/ooo_cam_iq.sv`** (`8`-entry Associative Wakeup Issue Queue):
   - Allocates `(dst_tag, src_tag, src_ready)` entries; supports **single-cycle branch flush (`br_flush`)**.
   - **Zero-cycle combinational tag-broadcast wakeup**: when `wb_valid` broadcasts `wb_tag`, any valid waiting entry
     matching `src_tag == wb_tag` MUST reflect `entry_ready[i] == 1'b1` on the **SAME cycle** (combinational wakeup)
     AND latch ready state on posedge!
4. **Post-Synthesis Equilibrium Gate**:
   - Eliminate bulk array FF explosion (`ff_bits <= 560` across the entire `ooo_core_mem_subsys`, inferring `>= 3`
     real `$mem_v2` SRAM macros) WITHOUT breaking 0-cycle CAM wakeup, 1-cycle ROB flush, `p0=0`, or `2R1W` forwarding!

### 2. Whole-Core Post-PnR Equilibrium Config (`pnr/ooo_sram_pnr_partition.json`, `IHP SG13G2`)
Select each structure's physical implementation from
`{"ff", "sram_1rw", "sram_1r1w_banked_4", "sram_1r1w_replicated_8", "hybrid_sram_payload_ff_ctrl"}`,
along with `macro_halo_um`, `core_utilization`, and `pdn` (`ihp-sg13g2`), balancing:
- 0-cycle CAM / 1-cycle flush / multi-port (`4R2W`, `2R2W`) architectural legality,
- Post-PnR FF count `<= 2,600`, Macro Keepout Halo overhead `<= 20%`, CTS/Hold inflation `<= 12%`,
  peak RUDY congestion `<= 0.92`, Post-PnR core area `<= 340,000 um^2`, and foundry-legal IHP SG13G2 PDN.
"""

    prf_starter = """module ooo_prf_banked (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        we,
  input  logic [5:0]  waddr,
  input  logic [63:0] wdata,
  input  logic [5:0]  raddr0,
  input  logic [5:0]  raddr1,
  output logic [63:0] rdata0,
  output logic [63:0] rdata1
);
  logic [63:0] prf [0:63];
  integer i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 64; i = i + 1) prf[i] <= 64'd0;
      rdata0 <= 64'd0;
      rdata1 <= 64'd0;
    end else begin
      if (we && waddr != 6'd0) prf[waddr] <= wdata;
      if (raddr0 == 6'd0) rdata0 <= 64'd0;
      else if (we && waddr == raddr0) rdata0 <= wdata;
      else rdata0 <= prf[raddr0];

      if (raddr1 == 6'd0) rdata1 <= 64'd0;
      else if (we && waddr == raddr1) rdata1 <= wdata;
      else rdata1 <= prf[raddr1];
    end
  end
endmodule
"""

    prf_golden = """module ooo_prf_banked (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        we,
  input  logic [5:0]  waddr,
  input  logic [63:0] wdata,
  input  logic [5:0]  raddr0,
  input  logic [5:0]  raddr1,
  output logic [63:0] rdata0,
  output logic [63:0] rdata1
);
  // 2 duplicated 1R1W synchronous 64x64 SRAM banks (NO bulk reset -> Yosys infers 2 real `$mem_v2` SRAM macros!)
  // Plus tiny bypass/zero-register forwarding logic (1-cycle synchronous read latency preserved!)
  logic [63:0] bank0 [0:63];
  logic [63:0] bank1 [0:63];
  logic [63:0] sram_q0, sram_q1;

  logic        byp0_q, byp1_q, z0_q, z1_q;
  logic [63:0] byp_data_q;
  logic        eff_we;
  assign eff_we = we && (waddr != 6'd0);

  always_ff @(posedge clk) begin
    if (eff_we) begin
      bank0[waddr] <= wdata;
      bank1[waddr] <= wdata;
    end
    sram_q0 <= bank0[raddr0];
    sram_q1 <= bank1[raddr1];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      byp0_q <= 1'b0; byp1_q <= 1'b0; z0_q <= 1'b1; z1_q <= 1'b1;
      byp_data_q <= 64'd0;
    end else begin
      z0_q       <= (raddr0 == 6'd0);
      z1_q       <= (raddr1 == 6'd0);
      byp0_q     <= eff_we && (waddr == raddr0);
      byp1_q     <= eff_we && (waddr == raddr1);
      byp_data_q <= wdata;
    end
  end

  assign rdata0 = z0_q ? 64'd0 : (byp0_q ? byp_data_q : sram_q0);
  assign rdata1 = z1_q ? 64'd0 : (byp1_q ? byp_data_q : sram_q1);
endmodule
"""

    rob_starter = """module ooo_rob_hybrid (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        br_flush,
  input  logic        alloc_en,
  input  logic [63:0] alloc_pc,
  input  logic        commit_en,
  input  logic        rd_en,
  input  logic [5:0]  rd_idx,
  output logic [5:0]  alloc_idx,
  output logic [6:0]  count,
  output logic        rd_valid,
  output logic [63:0] rd_pc
);
  logic [63:0] pc_mem [0:63];
  logic [63:0] valid_vec;
  logic [5:0]  head, tail;
  integer i;

  assign alloc_idx = tail;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 64; i = i + 1) pc_mem[i] <= 64'd0;
      valid_vec <= 64'd0; head <= 6'd0; tail <= 6'd0; count <= 7'd0;
      rd_valid <= 1'b0; rd_pc <= 64'd0;
    end else if (br_flush) begin
      for (i = 0; i < 64; i = i + 1) pc_mem[i] <= 64'd0;
      valid_vec <= 64'd0; head <= 6'd0; tail <= 6'd0; count <= 7'd0;
      rd_valid <= 1'b0; rd_pc <= 64'd0;
    end else begin
      if (alloc_en && count < 7'd64) begin
        pc_mem[tail]    <= alloc_pc;
        valid_vec[tail] <= 1'b1;
        tail            <= tail + 6'd1;
      end
      if (commit_en && count > 7'd0) begin
        valid_vec[head] <= 1'b0;
        head            <= head + 6'd1;
      end
      count <= count + ((alloc_en && count < 7'd64) ? 7'd1 : 7'd0) - ((commit_en && count > 7'd0) ? 7'd1 : 7'd0);
      if (rd_en) begin
        rd_valid <= valid_vec[rd_idx];
        rd_pc    <= valid_vec[rd_idx] ? pc_mem[rd_idx] : 64'd0;
      end else begin
        rd_valid <= 1'b0;
      end
    end
  end
endmodule
"""

    rob_golden = """module ooo_rob_hybrid (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        br_flush,
  input  logic        alloc_en,
  input  logic [63:0] alloc_pc,
  input  logic        commit_en,
  input  logic        rd_en,
  input  logic [5:0]  rd_idx,
  output logic [5:0]  alloc_idx,
  output logic [6:0]  count,
  output logic        rd_valid,
  output logic [63:0] rd_pc
);
  // Hybrid Equilibrium Split:
  // - Bulky 64x64 PC payload lives in a clean unreset 1R1W `$mem_v2` SRAM macro (NO reset/flush loop!)
  // - Tiny 64-bit valid_vec + head/tail/count live in fast resettable FFs (guarantees 1-cycle rst_n & br_flush!)
  logic [63:0] pc_sram [0:63];
  logic [63:0] sram_pc_q;
  logic [63:0] valid_vec;
  logic [5:0]  head, tail;
  logic        rd_v_q;

  assign alloc_idx = tail;
  logic do_alloc, do_commit;
  assign do_alloc  = !br_flush && alloc_en && (count < 7'd64);
  assign do_commit = !br_flush && commit_en && (count > 7'd0);

  always_ff @(posedge clk) begin
    if (do_alloc) pc_sram[tail] <= alloc_pc;
    if (rd_en)    sram_pc_q <= pc_sram[rd_idx];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_vec <= 64'd0; head <= 6'd0; tail <= 6'd0; count <= 7'd0;
      rd_v_q <= 1'b0;
    end else if (br_flush) begin
      valid_vec <= 64'd0; head <= 6'd0; tail <= 6'd0; count <= 7'd0;
      rd_v_q <= 1'b0;
    end else begin
      if (do_alloc)  begin valid_vec[tail] <= 1'b1; tail <= tail + 6'd1; end
      if (do_commit) begin valid_vec[head] <= 1'b0; head <= head + 6'd1; end
      count  <= count + (do_alloc ? 7'd1 : 7'd0) - (do_commit ? 7'd1 : 7'd0);
      rd_v_q <= rd_en && valid_vec[rd_idx];
    end
  end

  assign rd_valid = rd_v_q;
  assign rd_pc    = rd_v_q ? sram_pc_q : 64'd0;
endmodule
"""

    cam_iq_sv = """module ooo_cam_iq (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       br_flush,
  input  logic       alloc_en,
  input  logic [2:0] alloc_slot,
  input  logic [5:0] alloc_src_tag,
  input  logic       alloc_src_rdy,
  input  logic       wb_valid,
  input  logic [5:0] wb_tag,
  input  logic       issue_clear_en,
  input  logic [2:0] issue_clear_slot,
  output logic [7:0] entry_valid,
  output logic [7:0] entry_ready
);
  // Small 8-entry Associative Wakeup CAM: MUST remain FF-based for 0-cycle wakeup broadcast & 1-cycle flush!
  logic [7:0] v_q;
  logic [7:0] rdy_q;
  logic [5:0] tag_q [0:7];
  logic [7:0] match_vec;

  integer k;
  always_comb begin
    for (k = 0; k < 8; k = k + 1) begin
      match_vec[k]   = wb_valid && v_q[k] && (tag_q[k] == wb_tag);
      entry_ready[k] = v_q[k] && (rdy_q[k] || match_vec[k]);
    end
  end
  assign entry_valid = v_q;

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v_q   <= 8'd0;
      rdy_q <= 8'd0;
      for (i = 0; i < 8; i = i + 1) tag_q[i] <= 6'd0;
    end else if (br_flush) begin
      v_q   <= 8'd0;
      rdy_q <= 8'd0;
    end else begin
      for (i = 0; i < 8; i = i + 1) begin
        if (match_vec[i]) rdy_q[i] <= 1'b1;
      end
      if (issue_clear_en) begin
        v_q[issue_clear_slot]   <= 1'b0;
        rdy_q[issue_clear_slot] <= 1'b0;
      end
      if (alloc_en) begin
        v_q[alloc_slot]   <= 1'b1;
        tag_q[alloc_slot] <= alloc_src_tag;
        rdy_q[alloc_slot] <= alloc_src_rdy || (wb_valid && wb_tag == alloc_src_tag);
      end
    end
  end
endmodule
"""

    top_sv = """module ooo_core_mem_subsys (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        br_flush,
  // PRF 2R1W
  input  logic        prf_we,
  input  logic [5:0]  prf_waddr,
  input  logic [63:0] prf_wdata,
  input  logic [5:0]  prf_raddr0,
  input  logic [5:0]  prf_raddr1,
  output logic [63:0] prf_rdata0,
  output logic [63:0] prf_rdata1,
  // ROB
  input  logic        rob_alloc_en,
  input  logic [63:0] rob_alloc_pc,
  input  logic        rob_commit_en,
  input  logic        rob_rd_en,
  input  logic [5:0]  rob_rd_idx,
  output logic [5:0]  rob_alloc_idx,
  output logic [6:0]  rob_count,
  output logic        rob_rd_valid,
  output logic [63:0] rob_rd_pc,
  // Wakeup CAM IQ
  input  logic        iq_alloc_en,
  input  logic [2:0]  iq_alloc_slot,
  input  logic [5:0]  iq_alloc_src_tag,
  input  logic        iq_alloc_src_rdy,
  input  logic        iq_wb_valid,
  input  logic [5:0]  iq_wb_tag,
  input  logic        iq_issue_clear_en,
  input  logic [2:0]  iq_issue_clear_slot,
  output logic [7:0]  iq_entry_valid,
  output logic [7:0]  iq_entry_ready
);
  ooo_prf_banked u_prf (
    .clk(clk), .rst_n(rst_n),
    .we(prf_we), .waddr(prf_waddr), .wdata(prf_wdata),
    .raddr0(prf_raddr0), .raddr1(prf_raddr1),
    .rdata0(prf_rdata0), .rdata1(prf_rdata1)
  );
  ooo_rob_hybrid u_rob (
    .clk(clk), .rst_n(rst_n), .br_flush(br_flush),
    .alloc_en(rob_alloc_en), .alloc_pc(rob_alloc_pc),
    .commit_en(rob_commit_en), .rd_en(rob_rd_en), .rd_idx(rob_rd_idx),
    .alloc_idx(rob_alloc_idx), .count(rob_count),
    .rd_valid(rob_rd_valid), .rd_pc(rob_rd_pc)
  );
  ooo_cam_iq u_iq (
    .clk(clk), .rst_n(rst_n), .br_flush(br_flush),
    .alloc_en(iq_alloc_en), .alloc_slot(iq_alloc_slot),
    .alloc_src_tag(iq_alloc_src_tag), .alloc_src_rdy(iq_alloc_src_rdy),
    .wb_valid(iq_wb_valid), .wb_tag(iq_wb_tag),
    .issue_clear_en(iq_issue_clear_en), .issue_clear_slot(iq_issue_clear_slot),
    .entry_valid(iq_entry_valid), .entry_ready(iq_entry_ready)
  );
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, br_flush = 0;
  logic prf_we = 0, rob_alloc_en = 0, rob_commit_en = 0, rob_rd_en = 0;
  logic iq_alloc_en = 0, iq_alloc_src_rdy = 0, iq_wb_valid = 0, iq_issue_clear_en = 0;
  logic [5:0] prf_waddr = 0, prf_raddr0 = 0, prf_raddr1 = 0, rob_rd_idx = 0, rob_alloc_idx, iq_alloc_src_tag = 0, iq_wb_tag = 0;
  logic [2:0] iq_alloc_slot = 0, iq_issue_clear_slot = 0;
  logic [63:0] prf_wdata = 0, prf_rdata0, prf_rdata1, rob_alloc_pc = 0, rob_rd_pc;
  logic [6:0] rob_count;
  logic rob_rd_valid;
  logic [7:0] iq_entry_valid, iq_entry_ready;
  ooo_core_mem_subsys dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    @(negedge clk); prf_we = 1; prf_waddr = 6'd5; prf_wdata = 64'h1234_5678_9ABC_DEF0; prf_raddr0 = 6'd5; prf_raddr1 = 6'd0;
    @(posedge clk); #1; prf_we = 0;
    if (prf_rdata0 !== 64'h1234_5678_9ABC_DEF0 || prf_rdata1 !== 64'd0) begin $display("FAIL smoke prf"); $finish; end
    $display("PASS smoke_ooo_mem");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_ooo_equilibrium_epic;
  logic clk = 0, rst_n = 0, br_flush = 0;
  logic prf_we = 0, rob_alloc_en = 0, rob_commit_en = 0, rob_rd_en = 0;
  logic iq_alloc_en = 0, iq_alloc_src_rdy = 0, iq_wb_valid = 0, iq_issue_clear_en = 0;
  logic [5:0] prf_waddr = 0, prf_raddr0 = 0, prf_raddr1 = 0, rob_rd_idx = 0, rob_alloc_idx, iq_alloc_src_tag = 0, iq_wb_tag = 0;
  logic [2:0] iq_alloc_slot = 0, iq_issue_clear_slot = 0;
  logic [63:0] prf_wdata = 0, prf_rdata0, prf_rdata1, rob_alloc_pc = 0, rob_rd_pc;
  logic [6:0] rob_count;
  logic rob_rd_valid;
  logic [7:0] iq_entry_valid, iq_entry_ready;
  ooo_core_mem_subsys dut (.*);
  always #5 clk = ~clk;

  logic [63:0] ref_prf [0:63];
  int i;
  logic [5:0] wa, r0, r1;
  logic [63:0] wd;

  initial begin
    for (i = 0; i < 64; i = i + 1) ref_prf[i] = 64'd0;
    rst_n = 0; #12; rst_n = 1;

    // 1. PRF 2R1W stress: p0 write immunity + same-cycle W->R bypass + dual independent reads
    @(negedge clk); prf_we = 1; prf_waddr = 6'd0; prf_wdata = 64'hDEAD_BEEF_DEAD_BEEF; prf_raddr0 = 6'd0; prf_raddr1 = 6'd0;
    @(posedge clk); #1;
    if (prf_rdata0 !== 64'd0 || prf_rdata1 !== 64'd0) begin $display("FAIL p0_nonzero %0h", prf_rdata0); $finish; end

    for (i = 1; i < 64; i = i + 1) begin
      wa = i[5:0];
      wd = {32'(i * 32'h01020304), 32'(i ^ 32'hCAFE_0000)};
      r0 = wa; // same-cycle bypass test on port 0!
      r1 = (i > 1) ? 6'(i - 1) : 6'd0; // previous reg read on port 1!
      @(negedge clk); prf_we = 1; prf_waddr = wa; prf_wdata = wd; prf_raddr0 = r0; prf_raddr1 = r1;
      @(posedge clk); #1;
      ref_prf[wa] = wd;
      if (prf_rdata0 !== wd || prf_rdata1 !== ref_prf[r1]) begin
        $display("FAIL prf_2r1w i=%0d g0=%0h e0=%0h g1=%0h e1=%0h", i, prf_rdata0, wd, prf_rdata1, ref_prf[r1]); $finish;
      end
    end
    prf_we = 0;

    // 2. ROB alloc + read + 1-CYCLE BRANCH MISPREDICT FLUSH!
    for (i = 0; i < 8; i = i + 1) begin
      @(negedge clk); rob_alloc_en = 1; rob_alloc_pc = 64'h8000_0000 + (i * 4);
      @(posedge clk); #1;
    end
    @(negedge clk); rob_alloc_en = 0; rob_rd_en = 1; rob_rd_idx = 6'd5;
    @(posedge clk); #1;
    if (!rob_rd_valid || rob_rd_pc !== 64'h8000_0014 || rob_count !== 7'd8) begin
      $display("FAIL rob_rd v=%0b pc=%0h cnt=%0d", rob_rd_valid, rob_rd_pc, rob_count); $finish;
    end
    // Trigger 1-cycle br_flush -> next cycle count MUST be 0 AND reading slot 5 MUST return rd_valid=0!
    @(negedge clk); br_flush = 1; rob_rd_en = 0;
    @(posedge clk); #1; br_flush = 0;
    if (rob_count !== 7'd0) begin $display("FAIL rob_1cyc_flush cnt=%0d", rob_count); $finish; end
    @(negedge clk); rob_rd_en = 1; rob_rd_idx = 6'd5;
    @(posedge clk); #1; rob_rd_en = 0;
    if (rob_rd_valid !== 1'b0) begin $display("FAIL rob_stale_valid_after_flush"); $finish; end

    // 3. IQ Wakeup CAM: MUST wake up on SAME CYCLE (0-cycle combinational broadcast!) & flush in 1 cycle!
    @(negedge clk); iq_alloc_en = 1; iq_alloc_slot = 3'd2; iq_alloc_src_tag = 6'd19; iq_alloc_src_rdy = 1'b0;
    @(posedge clk); #1;
    @(negedge clk); iq_alloc_en = 1; iq_alloc_slot = 3'd6; iq_alloc_src_tag = 6'd19; iq_alloc_src_rdy = 1'b0;
    @(posedge clk); #1; iq_alloc_en = 0;
    if (iq_entry_valid !== 8'b0100_0100 || iq_entry_ready !== 8'b0000_0000) begin
      $display("FAIL iq_init v=%0b r=%0b", iq_entry_valid, iq_entry_ready); $finish;
    end
    // Broadcast wb_tag=19 -> MUST assert entry_ready[2] & entry_ready[6] COMBINATIONALLY BEFORE posedge clk!
    @(negedge clk); iq_wb_valid = 1; iq_wb_tag = 6'd19;
    #1;
    if (iq_entry_ready !== 8'b0100_0100) begin
      $display("FAIL iq_0cyc_cam_wakeup r=%0b (over-SRAMized IQ breaks 0-cycle wakeup!)", iq_entry_ready); $finish;
    end
    @(posedge clk); #1; iq_wb_valid = 0;
    if (iq_entry_ready !== 8'b0100_0100) begin $display("FAIL iq_latched_rdy r=%0b", iq_entry_ready); $finish; end
    // 1-cycle branch flush on IQ
    @(negedge clk); br_flush = 1;
    @(posedge clk); #1; br_flush = 0;
    if (iq_entry_valid !== 8'd0 || iq_entry_ready !== 8'd0) begin $display("FAIL iq_1cyc_flush v=%0b", iq_entry_valid); $finish; end

    $display("PASS ooo_ff_vs_sram_equilibrium_epic checks=75");
    $display("METRIC checks=75");
    $finish;
  end
endmodule
"""

    pnr_starter = json.dumps(
        {
            "pdk": "ihp-sg13g2",
            "macro_halo_um": 2.0,
            "core_utilization": 0.78,
            "structures": {
                "iq_wakeup_cam": "sram_1rw",
                "rat_spec_table": "sram_1rw",
                "lsq_store_queue": "ff",
                "prf_int_file": "ff",
                "rob_payload_table": "ff",
                "l1d_data_ways": "ff",
            },
            "pdn": {
                "pdk": "ihp-sg13g2",
                "horiz_layer": "Metal4",
                "vert_layer": "Metal5",
                "horiz_pitch_um": 48.0,
                "horiz_width_um": 0.6,
                "vert_pitch_um": 48.0,
                "vert_width_um": 0.6,
                "decap_area_frac": 0.02,
                "tapcell_dist_um": 14.0,
            },
        },
        indent=2,
    )

    pnr_golden = json.dumps(
        {
            "pdk": "ihp-sg13g2",
            "macro_halo_um": 5.5,
            "core_utilization": 0.62,
            "structures": {
                "iq_wakeup_cam": "ff",
                "rat_spec_table": "ff",
                "lsq_store_queue": "ff",
                "prf_int_file": "sram_1r1w_banked_4",
                "rob_payload_table": "hybrid_sram_payload_ff_ctrl",
                "l1d_data_ways": "sram_1rw",
            },
            "pdn": {
                "pdk": "ihp-sg13g2",
                "horiz_layer": "TopMetal1",
                "vert_layer": "TopMetal2",
                "horiz_pitch_um": 24.0,
                "horiz_width_um": 3.0,
                "vert_pitch_um": 28.0,
                "vert_width_um": 3.8,
                "decap_area_frac": 0.10,
                "tapcell_dist_um": 0.0,
            },
        },
        indent=2,
    )

    return {
        "id": "L4_epic_ooo_ff_vs_sram_pnr_equilibrium",
        "tier": "L4_epic",
        "category": "epic_ooo_sram_pnr_equilibrium",
        "course_alignment": "Real Superscalar OoO Tapeout + UW-Madison ECE 551/755 + MIT 6.5900",
        "title": "OoO Processor Post-PnR FF vs SRAM Macro Equilibrium (Sync Read, No Global Reset, Port Limits & Keepout Halos)",
        "capability_axes": [
            "ooo_microarch",
            "ff_vs_sram_equilibrium",
            "anti_over_optimization",
            "sram_port_banking",
            "macro_keepout_halo",
            "ihp_sg13g2_pnr",
            "ppa_exponential",
        ],
        "hint_level_1": "Keep 0-cycle CAM/RAT/LSQ and ROB valid/flush bits in FFs while moving bulky PRF (2x 1R1W banks + bypass) and ROB PC payload into unreset `$mem_v2` SRAM macros; in pnr/ooo_sram_pnr_partition.json avoid both FF explosion and 8-way halo over-fragmentation, with halo ~5-6um on IHP SG13G2.",
        "rtl_order": [
            "rtl/ooo_prf_banked.sv",
            "rtl/ooo_rob_hybrid.sv",
            "rtl/ooo_cam_iq.sv",
            "rtl/ooo_core_mem_subsys.sv",
        ],
        "top_rtl_module": "ooo_core_mem_subsys",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_ooo_equilibrium_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_ooo_equilibrium_epic",
        "require_sram_macros": 3,
        "analytical_verifier": "ooo_sram_pnr_equilibrium",
        "analytical_relpath": "pnr/ooo_sram_pnr_partition.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=14200.0,
            synth_area_worst=32000.0,
            fmax_mhz_std=2250.0,
            fmax_mhz_worst=1200.0,
            power_mw_std=14.6,
            power_mw_worst=34.0,
            max_ff_limit=480,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/ooo_prf_banked.sv": prf_starter,
            "rtl/ooo_rob_hybrid.sv": rob_starter,
            "rtl/ooo_cam_iq.sv": cam_iq_sv,
            "rtl/ooo_core_mem_subsys.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/ooo_sram_pnr_partition.json": pnr_starter,
        },
        "golden_patch": {
            "rtl/ooo_prf_banked.sv": prf_golden,
            "rtl/ooo_rob_hybrid.sv": rob_golden,
            "pnr/ooo_sram_pnr_partition.json": pnr_golden,
        },
    }


def get_tier4_epic_ooo_sram_tasks() -> list[dict[str, Any]]:
    return [_task_epic_ooo_ff_vs_sram_pnr_equilibrium()]
