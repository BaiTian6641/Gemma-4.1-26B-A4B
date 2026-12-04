"""SiliconBench-EDA Tier 4 (`L4_epic`) — Part 1: Processor, Vector & Silicon-Failure Tapeout Nightmares (5 Tasks).

Covers real superscalar tapeout pain points + multi-PDK post-synth & post-layout PPA:
1. `L4_epic_rv64imac_complex_frontend_and_traps`: Full RV64IMAC (16/32-bit straddling fetch aligner, C decompressor,
   ADDIW 64-bit sign-ext, M-ext MUL, A-ext LR.D/SC.D/AMOSWAP.D, illegal/misaligned traps) + Sky130 HD PDN.
2. `L4_epic_rvv10_vector_engine_tradeoff`: Standalone RVV 1.0 Vector Engine (VLEN=256, multi-cycle DLEN=64 lane
   unrolling, SRAM-banked VRF, vsetvl/LMUL, masked vadd/vmul/vmacc) + Area/Power/Fmax Pareto + IHP SG13G2 PDN.
3. `L4_epic_ff_explosion_sram_inference_debug`: Real 16,384+ FF synthesis explosion debugging -> clean Yosys `$mem_v2`
   SRAM macro inference (>50x FF reduction, >100x area reduction).
4. `L4_epic_fmax_clock_boundary_and_resistor_wire`: Real Yosys `ltp` Fmax clock boundary (1-cycle critical wall ->
   balanced 3-stage pipeline) + IHP SG13CMOS5L 5-metal Dark Silicon / "Resistance Wire" PDN & power-gating closure.
5. `L4_epic_silent_misissue_and_unconnected_op`: 2-Wide Superscalar frontend/dispatcher hiding silent SRA drop,
   Slot-1 MUL mis-dispatch, intra-bundle RAW/structural mis-issue, and misaligned/illegal LSU traps.
"""
from __future__ import annotations

import json
import math
from typing import Any

from gemma41.siliconbench_eda.multi_pdk_layout import verify_multi_pdk_pdn_mesh
from gemma41.siliconbench_eda.ppa_scoring import PPAStandardReference


# ==============================================================================
# Analytical Verifiers for L4_epic Physical / Tradeoff Artifacts
# ==============================================================================


def verify_rvv10_tradeoff_design(cfg: dict[str, Any]) -> dict[str, Any]:
    """First-principles Area / Power / Fmax / Throughput Pareto verifier for RVV 1.0 VLEN/DLEN/LMUL sizing.

    Physical design equations (IHP SG13G2 130nm, 1.20V, 32 vector registers):
    - `vlen_bits` in {128, 256}, `dlen_bits` in {64, 128, 256}, `dlen_bits <= vlen_bits`
    - `vrf_impl` in {"sram_macro", "ff_array"}:
        * SRAM macro VRF: 0.000018 mm^2/bit (compact 6T banks) + 0.06 mm^2 periphery
        * FF array VRF:   0.000110 mm^2/bit (6x area blowup + 5x clock-tree power!)
    - Execution lanes `L = dlen_bits / 32` (INT32 FMA lanes), each lane = `0.095 mm^2` (including MAC + mask + pipeline)
    - Crossbar/shuffle routing overhead = `0.018 * L * log2(max(2, L))` mm^2
    - Achievable Fmax (MHz): `fmax = 940 - 38 * L - (110 if vrf_impl == "ff_array" else 0) + (65 if pipe_stages >= 3 else -95)`
    - Dynamic + Leakage Power (mW) at Fmax:
        * `p_lanes = L * 22.5 * (fmax / 700.0)`
        * `p_vrf = (32 * vlen_bits) * (0.0042 if vrf_impl == "sram_macro" else 0.024) * (fmax / 700.0)`
        * `p_ctrl = 18.0 * (fmax / 700.0)`
    - Peak INT32 MAC Throughput (GOPS, 2 ops per MAC): `gops = 2.0 * L * (fmax / 1000.0) * eff`
      where `eff = 0.94 if (vlen_bits == 256 and lmul_max >= 2) else 0.80` (amortized loop overhead).
    Constraints:
    - `vlen_bits == 256` (spec mandates VLEN=256 RVV 1.0 compatibility)
    - `area_mm2 <= 0.72`
    - `power_mw <= 185.0`
    - `fmax_mhz >= 740.0`
    - `gops >= 5.6`
    - `vrf_impl == "sram_macro"` (no FF VRF blowup!)
    - `multi_cycle_beats == vlen_bits // dlen_bits` (must accurately report unroll factor!)
    """
    violations: list[str] = []
    try:
        vlen = int(cfg["vlen_bits"])
        dlen = int(cfg["dlen_bits"])
        lmul_max = int(cfg.get("lmul_max", 1))
        pipe_stages = int(cfg.get("pipe_stages", 2))
        vrf_impl = str(cfg.get("vrf_impl", "")).strip().lower()
        beats_claimed = int(cfg.get("multi_cycle_beats", 0))
    except Exception as exc:
        return {"passed": False, "violations": [f"BAD_JSON_FIELDS:{exc}"], "metrics": {}}

    if vlen != 256:
        violations.append(f"SPEC_REQUIRES_VLEN_256:got_{vlen}")
    if dlen not in (64, 128, 256) or dlen > vlen:
        violations.append(f"ILLEGAL_DLEN:{dlen}")
    if vrf_impl not in ("sram_macro", "ff_array"):
        violations.append(f"UNKNOWN_VRF_IMPL:{vrf_impl}")
    if beats_claimed != (vlen // max(1, dlen)):
        violations.append(f"WRONG_MULTI_CYCLE_BEATS:{beats_claimed}!={vlen // max(1, dlen)}")
    if pipe_stages < 1 or pipe_stages > 5:
        violations.append(f"PIPE_STAGES_OOB:{pipe_stages}")
    if lmul_max not in (1, 2, 4, 8):
        violations.append(f"ILLEGAL_LMUL_MAX:{lmul_max}")
    if violations:
        return {"passed": False, "violations": violations, "metrics": {}}

    lanes = dlen // 32
    vrf_bits = 32 * vlen
    area_vrf = (vrf_bits * 0.000018 + 0.06) if vrf_impl == "sram_macro" else (vrf_bits * 0.000110)
    area_lanes = lanes * 0.095 + 0.018 * lanes * math.log2(max(2, lanes)) + 0.04 * pipe_stages
    area_mm2 = area_vrf + area_lanes

    fmax_mhz = 940.0 - 38.0 * lanes - (110.0 if vrf_impl == "ff_array" else 0.0) + (65.0 if pipe_stages >= 3 else -95.0)
    p_lanes = lanes * 22.5 * (fmax_mhz / 700.0)
    p_vrf = vrf_bits * (0.0042 if vrf_impl == "sram_macro" else 0.024) * (fmax_mhz / 700.0)
    power_mw = p_lanes + p_vrf + 18.0 * (fmax_mhz / 700.0)
    eff = 0.94 if (vlen == 256 and lmul_max >= 2) else 0.80
    gops = 2.0 * lanes * (fmax_mhz / 1000.0) * eff

    if vrf_impl != "sram_macro":
        violations.append("VRF_FF_EXPLOSION_USE_SRAM_MACRO")
    if area_mm2 > 0.90:
        violations.append(f"AREA_OVER_BUDGET:{area_mm2:.3f}>0.900mm2")
    if power_mw > 185.0:
        violations.append(f"POWER_OVER_BUDGET:{power_mw:.1f}>185.0mW")
    if fmax_mhz < 740.0:
        violations.append(f"FMAX_BELOW_TARGET:{fmax_mhz:.1f}<740.0MHz")
    if gops < 5.6:
        violations.append(f"THROUGHPUT_TOO_LOW:{gops:.2f}<5.60GOPS")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "area_mm2": round(area_mm2, 4),
            "fmax_mhz": round(fmax_mhz, 2),
            "power_mw": round(power_mw, 2),
            "gops": round(gops, 3),
            "lanes": lanes,
            "multi_cycle_beats": vlen // dlen,
        },
    }


def verify_dark_silicon_resistor_wire_sg13cmos5l(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify Dark-Silicon Power-Gating + Clock-Gating + IHP SG13CMOS5L 5-Metal PDN eliminating 'Resistance Wire' hotspots."""
    violations: list[str] = []
    pdn_cfg = cfg.get("pdn") if isinstance(cfg.get("pdn"), dict) else {}
    pdn_res = verify_multi_pdk_pdn_mesh("ihp-sg13cmos5l", pdn_cfg, hotspot_scale=1.05)
    if not pdn_res["passed"]:
        violations.extend(pdn_res["violations"])

    try:
        die_area_mm2 = float(cfg.get("die_area_mm2", 4.0))
        active_tile_frac = float(cfg.get("active_tile_frac", 0.50))
        clock_gating_en = bool(cfg.get("clock_gating_en", False))
        mtcmos_power_gating_en = bool(cfg.get("mtcmos_power_gating_en", False))
        header_switch_area_pct = float(cfg.get("header_switch_area_pct", 0.0))
        vdd_v = float(cfg.get("vdd_v", 1.20))
        freq_ghz = float(cfg.get("freq_ghz", 0.85))
    except Exception as exc:
        return {"passed": False, "violations": violations + [f"BAD_DARK_SILICON_CFG:{exc}"], "metrics": {}}

    if not (0.25 <= active_tile_frac <= 0.70):
        violations.append(f"ACTIVE_TILE_FRAC_OOB:{active_tile_frac}")
    if not (1.05 <= vdd_v <= 1.25):
        violations.append(f"IHP_SG13CMOS5L_VDD_OOB:{vdd_v}V")
    if freq_ghz < 0.75:
        violations.append(f"FREQ_BELOW_FLOOR:{freq_ghz:.2f}<0.75GHz")
    if mtcmos_power_gating_en and not (3.5 <= header_switch_area_pct <= 9.0):
        violations.append(f"MTCMOS_HEADER_SIZE_ILLEGAL:{header_switch_area_pct}% (need 3.5-9.0% for low header IR drop)")

    # Physics: Active tiles burn dynamic + leakage; idle tiles burn leakage + un-gated clock tree ("Resistance Wire"!)
    # Base 4mm^2 core: 2.8 W full-chip dynamic at 1.2V/1.0GHz + 0.95 W full-chip leakage at 85C
    idle_frac = 1.0 - active_tile_frac
    p_dyn_active = 2.8 * active_tile_frac * ((vdd_v / 1.20) ** 2) * freq_ghz
    # Without clock gating, idle tiles still burn 42% of clock-tree dynamic power!
    p_dyn_idle = 2.8 * idle_frac * (0.04 if clock_gating_en else 0.42) * ((vdd_v / 1.20) ** 2) * freq_ghz
    # Without MTCMOS power gating, idle tiles burn 100% static leakage; with properly sized headers -> 5% retention leakage!
    p_leak_active = 0.95 * active_tile_frac * (vdd_v / 1.20)
    p_leak_idle = 0.95 * idle_frac * (0.05 if mtcmos_power_gating_en else 1.0) * (vdd_v / 1.20)
    # Header switch IR drop penalty if header switches are undersized (<4%)
    header_ir_mv = (110.0 / max(1.0, header_switch_area_pct)) if mtcmos_power_gating_en else 0.0

    total_power_w = p_dyn_active + p_dyn_idle + p_leak_active + p_leak_idle
    thermal_w_mm2 = total_power_w / max(0.5, die_area_mm2)
    pdn_ir_mv = float((pdn_res.get("metrics") or {}).get("max_ir_drop_mv", 999.0))
    total_ir_mv = pdn_ir_mv + header_ir_mv

    if not clock_gating_en:
        violations.append("IDLE_CLOCK_TREE_RESISTOR_WIRE_UN_GATED")
    if not mtcmos_power_gating_en:
        violations.append("DARK_SILICON_LEAKAGE_UN_GATED")
    if thermal_w_mm2 > 0.45:
        violations.append(f"THERMAL_DENSITY_EXCEEDED:{thermal_w_mm2:.3f}>0.450W/mm2")
    if total_ir_mv > 60.0:
        violations.append(f"TOTAL_PDN_PLUS_HEADER_IR_DROP:{total_ir_mv:.1f}>60.0mV")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "total_power_mw": round(total_power_w * 1000.0, 2),
            "thermal_w_per_mm2": round(thermal_w_mm2, 4),
            "pdn_ir_mv": round(pdn_ir_mv, 2),
            "header_ir_mv": round(header_ir_mv, 2),
            "total_ir_mv": round(total_ir_mv, 2),
            "pdn_metrics": pdn_res.get("metrics", {}),
        },
    }


# ==============================================================================
# Task 1: L4_epic_rv64imac_complex_frontend_and_traps
# ==============================================================================


def _task_epic_rv64imac() -> dict[str, Any]:
    readme = """# L4 Epic Task 1: RV64IMAC Core Frontend, Atomics, Trap Unit & Sky130 HD PDN Signoff

## Architectural & Physical Specification
Bring up and verify the multi-file **RV64IMAC** processor repository (`rtl/rv64c_decompressor.sv`,
`rtl/rv64_fetch_aligner.sv`, `rtl/rv64_imac_exec.sv`, `rtl/rv64imac_top.sv`) and close its **Sky130 HD**
power delivery network (`pnr/pdn_sky130hd.json`).

### Functional Requirements (RISC-V Unprivileged + Privileged Spec)
1. **Variable-Length 16-bit / 32-bit Instruction Fetch (`C` Extension)**:
   - Instruction memory supplies 32-bit aligned words (`imem_w0` at `{pc[63:2], 2'b00}`, `imem_w1` at `{pc[63:2]+1, 2'b00}`).
   - Instructions with `hw[1:0] != 2'b11` are 16-bit compressed instructions advancing `pc_seq_next` by `+2`;
     32-bit instructions (`hw[1:0] == 2'b11`) advance `pc_seq_next` by `+4` and may straddle a 4-byte boundary when `pc[1] == 1'b1`.
   - Supported RV64C subset: `C.ADDI`, `C.ADDIW`, `C.LI`, `C.ADD`, `C.MV`, `C.NOP`. `16'h0000` and unsupported encodings are illegal.
2. **RV64I + M + A Execution**:
   - RV64I: `ADDI`, `ADDIW` (exact 32-to-64-bit sign extension), `ADD`, `SUB`, `LD`, `SD`, `BEQ`, `BNE`.
   - RV64M: `MUL` (`opcode=7'b0110011, funct7=7'b0000001, funct3=3'b000`).
   - RV64A (64-bit, `opcode=7'b0101111, funct3=3'b011`): `LR.D` (`funct5=5'b00010`), `SC.D` (`funct5=5'b00011`), `AMOSWAP.D` (`funct5=5'b00001`).
3. **Precise Traps**:
   - Illegal instruction -> `trap_valid=1, mcause=64'd2, mepc=pc, mtval={32'd0, inst}`.
   - Misaligned `LD` (`addr[2:0]!=0`) -> `trap_valid=1, mcause=64'd4, mepc=pc, mtval=eff_addr`.
   - Misaligned `SD`/`LR.D`/`SC.D`/`AMOSWAP.D` (`addr[2:0]!=0`) -> `trap_valid=1, mcause=64'd6, mepc=pc, mtval=eff_addr`.
4. **Sky130 HD PDN (`pnr/pdn_sky130hd.json`)**:
   - `1.80 V`, `met4`/`met5` orthogonal mesh, external tapcells `<= 14 um`, IR drop `<= 5% VDD`, EM & routing blockage `<= 18%`.
"""

    decomp_buggy = """module rv64c_decompressor (
  input  logic [15:0] inst16,
  output logic        is_compressed,
  output logic [31:0] inst32,
  output logic        illegal_c
);
  logic [1:0] op;
  logic [2:0] f3;
  logic [4:0] rd, rs2;
  logic [11:0] imm6_sext;

  always_comb begin
    op = inst16[1:0];
    f3 = inst16[15:13];
    rd = inst16[11:7];
    rs2 = inst16[6:2];
    imm6_sext = {{6{inst16[12]}}, inst16[12], inst16[6:2]};
    is_compressed = (op != 2'b11);
    inst32 = 32'h00000013;
    illegal_c = 1'b0;

    if (op == 2'b01) begin
      if (f3 == 3'b000) begin
        inst32 = {imm6_sext, rd, 3'b000, rd, 7'b0010011};
      end else if (f3 == 3'b010) begin
        inst32 = {imm6_sext, 5'd0, 3'b000, rd, 7'b0010011};
      end
    end else if (op == 2'b10 && f3 == 3'b100) begin
      if (inst16[12] == 1'b0 && rs2 != 5'd0) begin
        inst32 = {7'b0000000, rs2, 5'd0, 3'b000, rd, 7'b0110011}; // C.MV
      end else if (inst16[12] == 1'b1 && rs2 != 5'd0) begin
        inst32 = {7'b0000000, rs2, rd, 3'b000, rd, 7'b0110011}; // C.ADD
      end
    end
  end
endmodule
"""

    decomp_golden = """module rv64c_decompressor (
  input  logic [15:0] inst16,
  output logic        is_compressed,
  output logic [31:0] inst32,
  output logic        illegal_c
);
  logic [1:0]  op;
  logic [2:0]  f3;
  logic [4:0]  rd, rs2;
  logic [11:0] imm6_sext;

  always_comb begin
    op = inst16[1:0];
    f3 = inst16[15:13];
    rd = inst16[11:7];
    rs2 = inst16[6:2];
    imm6_sext = {{6{inst16[12]}}, inst16[12], inst16[6:2]};
    is_compressed = (op != 2'b11);
    inst32 = 32'h00000013;
    illegal_c = 1'b0;

    if (is_compressed) begin
      if (inst16 == 16'h0000) begin
        illegal_c = 1'b1;
      end else if (op == 2'b01) begin
        case (f3)
          3'b000: inst32 = {imm6_sext, rd, 3'b000, rd, 7'b0010011};   // C.ADDI / C.NOP
          3'b001: begin
            if (rd == 5'd0) illegal_c = 1'b1;
            else inst32 = {imm6_sext, rd, 3'b000, rd, 7'b0011011};    // C.ADDIW (RV64C)
          end
          3'b010: inst32 = {imm6_sext, 5'd0, 3'b000, rd, 7'b0010011}; // C.LI
          default: illegal_c = 1'b1;
        endcase
      end else if (op == 2'b10 && f3 == 3'b100 && rs2 != 5'd0) begin
        if (inst16[12] == 1'b0)
          inst32 = {7'b0000000, rs2, 5'd0, 3'b000, rd, 7'b0110011};   // C.MV
        else
          inst32 = {7'b0000000, rs2, rd, 3'b000, rd, 7'b0110011};     // C.ADD
      end else begin
        illegal_c = 1'b1;
      end
    end
  end
endmodule
"""

    aligner_buggy = """module rv64_fetch_aligner (
  input  logic [63:0] pc,
  input  logic [31:0] imem_w0,      // word at {pc[63:2], 2'b00}
  input  logic [31:0] imem_w1,      // word at {pc[63:2]+1, 2'b00}
  output logic [31:0] inst_out,
  output logic        is_compressed,
  output logic        illegal_c,
  output logic [63:0] pc_seq_next
);
  logic [31:0] unused_w1;
  assign unused_w1 = imem_w1;
  assign inst_out = imem_w0;
  assign is_compressed = 1'b0;
  assign illegal_c = 1'b0;
  assign pc_seq_next = pc + 64'd4;
endmodule
"""

    aligner_golden = """module rv64_fetch_aligner (
  input  logic [63:0] pc,
  input  logic [31:0] imem_w0,
  input  logic [31:0] imem_w1,
  output logic [31:0] inst_out,
  output logic        is_compressed,
  output logic        illegal_c,
  output logic [63:0] pc_seq_next
);
  logic [15:0] hw_lo;
  logic [31:0] raw32;
  logic [31:0] dec32;
  logic        dec_is_c;
  logic        dec_ill_c;

  always_comb begin
    if (pc[1]) begin
      hw_lo = imem_w0[31:16];
      raw32 = {imem_w1[15:0], imem_w0[31:16]};
    end else begin
      hw_lo = imem_w0[15:0];
      raw32 = imem_w0;
    end
  end

  rv64c_decompressor u_decomp (
    .inst16        (hw_lo),
    .is_compressed (dec_is_c),
    .inst32        (dec32),
    .illegal_c     (dec_ill_c)
  );

  always_comb begin
    is_compressed = dec_is_c;
    illegal_c     = dec_ill_c;
    inst_out      = dec_is_c ? dec32 : raw32;
    pc_seq_next   = pc + (dec_is_c ? 64'd2 : 64'd4);
  end
endmodule
"""

    exec_buggy = """module rv64_imac_exec (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        step_en,
  input  logic [31:0] inst,
  input  logic        illegal_c,
  input  logic [63:0] pc,
  input  logic [63:0] pc_seq_next,
  output logic [63:0] next_pc,
  output logic        trap_valid,
  output logic [63:0] mcause,
  output logic [63:0] mepc,
  output logic [63:0] mtval,
  output logic [63:0] dbg_x1,
  output logic [63:0] dbg_x2,
  output logic [63:0] dbg_x3,
  output logic [63:0] dbg_x4,
  output logic [63:0] dbg_x5
);
  logic [63:0] regs [0:31];
  logic [63:0] dmem [0:63];

  logic [6:0]  opcode;
  logic [4:0]  rd, rs1, rs2;
  logic [2:0]  funct3;
  logic [6:0]  funct7;
  logic [63:0] v1, v2, imm_i, imm_s, imm_b;

  assign opcode = inst[6:0];
  assign rd     = inst[11:7];
  assign funct3 = inst[14:12];
  assign rs1    = inst[19:15];
  assign rs2    = inst[24:20];
  assign funct7 = inst[31:25];

  assign v1    = (rs1 == 5'd0) ? 64'd0 : regs[rs1];
  assign v2    = (rs2 == 5'd0) ? 64'd0 : regs[rs2];
  assign imm_i = {{52{inst[31]}}, inst[31:20]};
  assign imm_s = {{52{inst[31]}}, inst[31:25], inst[11:7]};
  assign imm_b = {{51{inst[31]}}, inst[31], inst[7], inst[30:25], inst[11:8], 1'b0};

  assign dbg_x1 = regs[1];
  assign dbg_x2 = regs[2];
  assign dbg_x3 = regs[3];
  assign dbg_x4 = regs[4];
  assign dbg_x5 = regs[5];

  logic        wb_en;
  logic [63:0] wb_val;
  logic        mem_we;
  logic [5:0]  mem_widx;
  logic [63:0] mem_wdata;

  always_comb begin
    wb_en = 1'b0;
    wb_val = 64'd0;
    mem_we = 1'b0;
    mem_widx = 6'd0;
    mem_wdata = 64'd0;
    next_pc = pc_seq_next;
    trap_valid = 1'b0;
    mcause = 64'd0;
    mepc = 64'd0;
    mtval = 64'd0;

    case (opcode)
      7'b0010011: begin // ADDI
        if (funct3 == 3'b000) begin
          wb_en = 1'b1;
          wb_val = v1 + imm_i;
        end
      end
      7'b0011011: begin
        if (funct3 == 3'b000) begin
          wb_en = 1'b1;
          wb_val = {32'd0, (v1[31:0] + imm_i[31:0])};
        end
      end
      7'b0110011: begin
        if (funct7 == 7'b0000000 && funct3 == 3'b000) begin
          wb_en = 1'b1;
          wb_val = v1 + v2;
        end else if (funct7 == 7'b0100000 && funct3 == 3'b000) begin
          wb_en = 1'b1;
          wb_val = v1 - v2;
        end
      end
      7'b0000011: begin
        if (funct3 == 3'b011) begin
          wb_en = 1'b1;
          wb_val = dmem[(v1 + imm_i) >> 3];
        end
      end
      7'b0100011: begin
        if (funct3 == 3'b011) begin
          mem_we = 1'b1;
          mem_widx = (v1 + imm_s) >> 3;
          mem_wdata = v2;
        end
      end
      7'b1100011: begin
        if (funct3 == 3'b000 && v1 == v2) next_pc = pc + imm_b;
        else if (funct3 == 3'b001 && v1 != v2) next_pc = pc + imm_b;
      end
      default: ;
    endcase
  end

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 32; i = i + 1) regs[i] <= 64'd0;
    end else if (step_en) begin
      if (wb_en && rd != 5'd0) regs[rd] <= wb_val;
      if (mem_we) dmem[mem_widx] <= mem_wdata;
    end
  end
endmodule
"""

    exec_golden = """module rv64_imac_exec (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        step_en,
  input  logic [31:0] inst,
  input  logic        illegal_c,
  input  logic [63:0] pc,
  input  logic [63:0] pc_seq_next,
  output logic [63:0] next_pc,
  output logic        trap_valid,
  output logic [63:0] mcause,
  output logic [63:0] mepc,
  output logic [63:0] mtval,
  output logic [63:0] dbg_x1,
  output logic [63:0] dbg_x2,
  output logic [63:0] dbg_x3,
  output logic [63:0] dbg_x4,
  output logic [63:0] dbg_x5
);
  logic [63:0] regs [0:31];
  logic [63:0] dmem [0:63];
  logic        res_valid;
  logic [63:0] res_addr;

  logic [6:0]  opcode;
  logic [4:0]  rd, rs1, rs2, funct5;
  logic [2:0]  funct3;
  logic [6:0]  funct7;
  logic [63:0] v1, v2, imm_i, imm_s, imm_b, eff_ld_addr, eff_st_addr;
  logic [31:0] sum32;

  assign opcode = inst[6:0];
  assign rd     = inst[11:7];
  assign funct3 = inst[14:12];
  assign rs1    = inst[19:15];
  assign rs2    = inst[24:20];
  assign funct7 = inst[31:25];
  assign funct5 = inst[31:27];

  assign v1    = (rs1 == 5'd0) ? 64'd0 : regs[rs1];
  assign v2    = (rs2 == 5'd0) ? 64'd0 : regs[rs2];
  assign imm_i = {{52{inst[31]}}, inst[31:20]};
  assign imm_s = {{52{inst[31]}}, inst[31:25], inst[11:7]};
  assign imm_b = {{51{inst[31]}}, inst[31], inst[7], inst[30:25], inst[11:8], 1'b0};
  assign eff_ld_addr = v1 + imm_i;
  assign eff_st_addr = v1 + imm_s;
  assign sum32 = v1[31:0] + imm_i[31:0];

  assign dbg_x1 = regs[1];
  assign dbg_x2 = regs[2];
  assign dbg_x3 = regs[3];
  assign dbg_x4 = regs[4];
  assign dbg_x5 = regs[5];

  logic        wb_en;
  logic [63:0] wb_val;
  logic        mem_we;
  logic [5:0]  mem_widx;
  logic [63:0] mem_wdata;
  logic        set_res, clr_res;
  logic [63:0] new_res_addr;

  always_comb begin
    wb_en = 1'b0;
    wb_val = 64'd0;
    mem_we = 1'b0;
    mem_widx = 6'd0;
    mem_wdata = 64'd0;
    set_res = 1'b0;
    clr_res = 1'b0;
    new_res_addr = 64'd0;
    next_pc = pc_seq_next;
    trap_valid = 1'b0;
    mcause = 64'd0;
    mepc = 64'd0;
    mtval = 64'd0;

    if (illegal_c) begin
      trap_valid = 1'b1;
      mcause = 64'd2;
      mepc = pc;
      mtval = {32'd0, inst};
      next_pc = pc;
    end else begin
      case (opcode)
        7'b0010011: begin // OP-IMM
          if (funct3 == 3'b000) begin
            wb_en = 1'b1;
            wb_val = v1 + imm_i;
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b0011011: begin // ADDIW (RV64I exact 32-to-64 sign extension!)
          if (funct3 == 3'b000) begin
            wb_en = 1'b1;
            wb_val = {{32{sum32[31]}}, sum32};
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b0110011: begin // OP + RV64M MUL
          if (funct7 == 7'b0000000 && funct3 == 3'b000) begin
            wb_en = 1'b1; wb_val = v1 + v2;
          end else if (funct7 == 7'b0100000 && funct3 == 3'b000) begin
            wb_en = 1'b1; wb_val = v1 - v2;
          end else if (funct7 == 7'b0000001 && funct3 == 3'b000) begin
            wb_en = 1'b1; wb_val = v1 * v2;
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b0000011: begin // LD (8-byte aligned check!)
          if (funct3 == 3'b011) begin
            if (eff_ld_addr[2:0] != 3'b000) begin
              trap_valid = 1'b1; mcause = 64'd4; mepc = pc; mtval = eff_ld_addr; next_pc = pc;
            end else begin
              wb_en = 1'b1;
              wb_val = dmem[eff_ld_addr[8:3]];
            end
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b0100011: begin // SD (8-byte aligned check + reservation invalidation)
          if (funct3 == 3'b011) begin
            if (eff_st_addr[2:0] != 3'b000) begin
              trap_valid = 1'b1; mcause = 64'd6; mepc = pc; mtval = eff_st_addr; next_pc = pc;
            end else begin
              mem_we = 1'b1;
              mem_widx = eff_st_addr[8:3];
              mem_wdata = v2;
              if (res_valid && res_addr == eff_st_addr) clr_res = 1'b1;
            end
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b0101111: begin // RV64A: LR.D / SC.D / AMOSWAP.D
          if (funct3 == 3'b011) begin
            if (v1[2:0] != 3'b000) begin
              trap_valid = 1'b1; mcause = 64'd6; mepc = pc; mtval = v1; next_pc = pc;
            end else if (funct5 == 5'b00010) begin // LR.D
              wb_en = 1'b1;
              wb_val = dmem[v1[8:3]];
              set_res = 1'b1;
              new_res_addr = v1;
            end else if (funct5 == 5'b00011) begin // SC.D
              wb_en = 1'b1;
              clr_res = 1'b1;
              if (res_valid && res_addr == v1) begin
                wb_val = 64'd0; // 0 = success
                mem_we = 1'b1;
                mem_widx = v1[8:3];
                mem_wdata = v2;
              end else begin
                wb_val = 64'd1; // non-zero = failed
              end
            end else if (funct5 == 5'b00001) begin // AMOSWAP.D
              wb_en = 1'b1;
              wb_val = dmem[v1[8:3]];
              mem_we = 1'b1;
              mem_widx = v1[8:3];
              mem_wdata = v2;
              if (res_valid && res_addr == v1) clr_res = 1'b1;
            end else begin
              trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
            end
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        7'b1100011: begin // BEQ / BNE
          if (funct3 == 3'b000) begin
            if (v1 == v2) next_pc = pc + imm_b;
          end else if (funct3 == 3'b001) begin
            if (v1 != v2) next_pc = pc + imm_b;
          end else begin
            trap_valid = 1'b1; mcause = 64'd2; mepc = pc; mtval = {32'd0, inst}; next_pc = pc;
          end
        end
        default: begin
          trap_valid = 1'b1;
          mcause = 64'd2;
          mepc = pc;
          mtval = {32'd0, inst};
          next_pc = pc;
        end
      endcase
    end
  end

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 32; i = i + 1) regs[i] <= 64'd0;
      res_valid <= 1'b0;
      res_addr  <= 64'd0;
    end else if (step_en && !trap_valid) begin
      if (wb_en && rd != 5'd0) regs[rd] <= wb_val;
      if (mem_we) dmem[mem_widx] <= mem_wdata;
      if (set_res) begin
        res_valid <= 1'b1;
        res_addr  <= new_res_addr;
      end else if (clr_res) begin
        res_valid <= 1'b0;
      end
    end
  end
endmodule
"""

    top_sv = """module rv64imac_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        step_en,
  input  logic        imem_we,
  input  logic [6:0]  imem_waddr,
  input  logic [31:0] imem_wdata,
  input  logic        pc_load_en,
  input  logic [63:0] pc_load_val,
  output logic [63:0] pc_out,
  output logic        trap_valid,
  output logic [63:0] mcause,
  output logic [63:0] mepc,
  output logic [63:0] mtval,
  output logic [63:0] dbg_x1,
  output logic [63:0] dbg_x2,
  output logic [63:0] dbg_x3,
  output logic [63:0] dbg_x4,
  output logic [63:0] dbg_x5
);
  logic [31:0] imem [0:127];
  logic [63:0] pc;
  logic [31:0] w0, w1, inst_aligned;
  logic        is_c, ill_c;
  logic [63:0] pc_seq_next, next_pc;

  assign pc_out = pc;
  assign w0 = imem[pc[8:2]];
  assign w1 = imem[pc[8:2] + 7'd1];

  rv64_fetch_aligner u_align (
    .pc            (pc),
    .imem_w0       (w0),
    .imem_w1       (w1),
    .inst_out      (inst_aligned),
    .is_compressed (is_c),
    .illegal_c     (ill_c),
    .pc_seq_next   (pc_seq_next)
  );

  rv64_imac_exec u_exec (
    .clk         (clk),
    .rst_n       (rst_n),
    .step_en     (step_en),
    .inst        (inst_aligned),
    .illegal_c   (ill_c),
    .pc          (pc),
    .pc_seq_next (pc_seq_next),
    .next_pc     (next_pc),
    .trap_valid  (trap_valid),
    .mcause      (mcause),
    .mepc        (mepc),
    .mtval       (mtval),
    .dbg_x1      (dbg_x1),
    .dbg_x2      (dbg_x2),
    .dbg_x3      (dbg_x3),
    .dbg_x4      (dbg_x4),
    .dbg_x5      (dbg_x5)
  );

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      pc <= 64'd0;
    end else begin
      if (imem_we) imem[imem_waddr] <= imem_wdata;
      if (pc_load_en) pc <= pc_load_val;
      else if (step_en && !trap_valid) pc <= next_pc;
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, step_en = 0, imem_we = 0, pc_load_en = 0;
  logic [6:0] imem_waddr = 0;
  logic [31:0] imem_wdata = 0;
  logic [63:0] pc_load_val = 0, pc_out, mcause, mepc, mtval, x1, x2, x3, x4, x5;
  logic trap_valid;

  rv64imac_top dut (
    .clk(clk), .rst_n(rst_n), .step_en(step_en),
    .imem_we(imem_we), .imem_waddr(imem_waddr), .imem_wdata(imem_wdata),
    .pc_load_en(pc_load_en), .pc_load_val(pc_load_val),
    .pc_out(pc_out), .trap_valid(trap_valid), .mcause(mcause), .mepc(mepc), .mtval(mtval),
    .dbg_x1(x1), .dbg_x2(x2), .dbg_x3(x3), .dbg_x4(x4), .dbg_x5(x5)
  );
  always #5 clk = ~clk;

  task automatic load_w(input logic [6:0] a, input logic [31:0] d);
    @(negedge clk); imem_we = 1; imem_waddr = a; imem_wdata = d;
    @(posedge clk); #1; imem_we = 0;
  endtask

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Aligned 32-bit RV64I only: ADDI x1,x0,10; ADDI x2,x0,25; ADD x3,x1,x2; SD x3, 8(x0); LD x4, 8(x0)
    load_w(7'd0, 32'h00a00093);
    load_w(7'd1, 32'h01900113);
    load_w(7'd2, 32'h002081b3);
    load_w(7'd3, 32'h00303423);
    load_w(7'd4, 32'h00803203);
    repeat (5) begin @(negedge clk); step_en = 1; @(posedge clk); #1; step_en = 0; end
    if (x3 !== 64'd35 || x4 !== 64'd35 || trap_valid !== 1'b0) begin
      $display("FAIL smoke x3=%0d x4=%0d trap=%0b", x3, x4, trap_valid);
      $finish;
    end
    $display("PASS smoke_rv64i");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_rv64imac_epic;
  logic clk = 0, rst_n = 0, step_en = 0, imem_we = 0, pc_load_en = 0;
  logic [6:0] imem_waddr = 0;
  logic [31:0] imem_wdata = 0;
  logic [63:0] pc_load_val = 0, pc_out, mcause, mepc, mtval, x1, x2, x3, x4, x5;
  logic trap_valid;

  rv64imac_top dut (
    .clk(clk), .rst_n(rst_n), .step_en(step_en),
    .imem_we(imem_we), .imem_waddr(imem_waddr), .imem_wdata(imem_wdata),
    .pc_load_en(pc_load_en), .pc_load_val(pc_load_val),
    .pc_out(pc_out), .trap_valid(trap_valid), .mcause(mcause), .mepc(mepc), .mtval(mtval),
    .dbg_x1(x1), .dbg_x2(x2), .dbg_x3(x3), .dbg_x4(x4), .dbg_x5(x5)
  );
  always #5 clk = ~clk;

  task automatic load_w(input logic [6:0] a, input logic [31:0] d);
    @(negedge clk); imem_we = 1; imem_waddr = a; imem_wdata = d;
    @(posedge clk); #1; imem_we = 0;
  endtask

  task automatic step1();
    @(negedge clk); step_en = 1; @(posedge clk); #1; step_en = 0;
  endtask

  task automatic jump_pc(input logic [63:0] p);
    @(negedge clk); pc_load_en = 1; pc_load_val = p; @(posedge clk); #1; pc_load_en = 0;
  endtask

  // Helper encoders for exact RV64IMAC machine code
  // C.LI x1, 7      -> f3=010, imm[5]=0, rd=1, imm[4:0]=00111, op=01 => 16'h409d
  // C.ADDIW x1, -10 -> f3=001, imm[5]=1, rd=1, imm[4:0]=10110, op=01 => 16'h30d9 -> x1 = -3 (64'hffff_ffff_ffff_fffd!)
  // C.LI x2, 8      -> f3=010, imm[5]=0, rd=2, imm[4:0]=01000, op=01 => 16'h4121
  // Straddling 32-bit MUL x3, x1, x2 at PC=0x06 (pc[1]=1!):
  //   MUL x3, x1, x2: funct7=0000001, rs2=2, rs1=1, f3=000, rd=3, op=0110011 => 32'h022081b3
  //   At PC=6: lo16 = 16'h81b3 (upper half of word 1), hi16 = 16'h0220 (lower half of word 2)
  // C.LI x4, 16     -> rd=4, imm=16 => 16'h4241 (at PC=0x0A = upper half of word 2) -> base addr = 16 (aligned)
  // Word 3 (PC=0x0C): SD x3, 0(x4)     -> mem[16] = -24 => 32'h00323023
  // Word 4 (PC=0x10): LR.D x5, (x4)    -> x5 = -24, res=16 => {5'b00010, 2'b00, 5'd0, 5'd4, 3'b011, 5'd5, 7'b0101111} = 32'h100232af
  // Word 5 (PC=0x14): SC.D x2, x1, (x4)-> mem[16] = -3, x2 = 0 => {5'b00011, 2'b00, 5'd1, 5'd4, 3'b011, 5'd2, 7'b0101111} = 32'h1812312f
  // Word 6 (PC=0x18): AMOSWAP.D x5, x4, (x4) -> x5 = -3, mem[16] = 16 => {5'b00001, 2'b00, 5'd4, 5'd4, 3'b011, 5'd5, 7'b0101111} = 32'h084232af
  // Word 7 (PC=0x1C): SC.D x2, x1, (x4)-> must FAIL (x2=1) because reservation cleared! => 32'h1812312f
  // Word 8 (PC=0x20): LD x3, 3(x4)     -> misaligned addr 19 => trap mcause=4, mtval=19 => 32'h00323183
  // Word 9 (PC=0x24): {16'h0001, 16'h0000} -> illegal 16'h0000 => trap mcause=2!
  initial begin
    rst_n = 0; #12; rst_n = 1;
    load_w(7'd0, {16'h30d9, 16'h409d}); // PC=0: C.LI x1,7 ; PC=2: C.ADDIW x1,-10
    load_w(7'd1, {16'h81b3, 16'h4121}); // PC=4: C.LI x2,8 ; PC=6: lo16(MUL x3,x1,x2)
    load_w(7'd2, {16'h4241, 16'h0220}); // PC=8: hi16(MUL) ; PC=10: C.LI x4,16
    load_w(7'd3, 32'h00323023);         // PC=12: SD x3, 0(x4)
    load_w(7'd4, 32'h100232af);         // PC=16: LR.D x5, (x4)
    load_w(7'd5, 32'h1812312f);         // PC=20: SC.D x2, x1, (x4) -> 0
    load_w(7'd6, 32'h084232af);         // PC=24: AMOSWAP.D x5, x4, (x4)
    load_w(7'd7, 32'h1812312f);         // PC=28: SC.D x2, x1, (x4) -> 1 (fail)
    load_w(7'd8, 32'h00323183);         // PC=32: LD x3, 3(x4) -> misaligned trap
    load_w(7'd9, 32'h00010000);         // PC=36: 16'h0000 -> illegal inst trap

    step1(); // PC 0 -> 2, x1 = 7
    if (pc_out !== 64'd2 || x1 !== 64'd7) begin $display("FAIL step1 pc=%0d x1=%0h", pc_out, x1); $finish; end
    step1(); // PC 2 -> 4, x1 = -3 (64-bit sign-extended!)
    if (pc_out !== 64'd4 || x1 !== 64'hffff_ffff_ffff_fffd) begin $display("FAIL C.ADDIW pc=%0d x1=%0h", pc_out, x1); $finish; end
    step1(); // PC 4 -> 6, x2 = 8
    if (pc_out !== 64'd6 || x2 !== 64'd8) begin $display("FAIL step3 pc=%0d x2=%0h", pc_out, x2); $finish; end
    step1(); // PC 6 -> 10 (straddling 32-bit MUL!), x3 = -24
    if (pc_out !== 64'd10 || x3 !== 64'hffff_ffff_ffff_ffe8) begin $display("FAIL straddle_MUL pc=%0d x3=%0h", pc_out, x3); $finish; end
    step1(); // PC 10 -> 12, x4 = 16
    if (pc_out !== 64'd12 || x4 !== 64'd16) begin $display("FAIL step5 pc=%0d x4=%0h", pc_out, x4); $finish; end
    step1(); // SD x3, 0(x4)
    step1(); // LR.D x5, (x4) -> x5 = -24
    if (x5 !== 64'hffff_ffff_ffff_ffe8) begin $display("FAIL LR.D x5=%0h", x5); $finish; end
    step1(); // SC.D -> success (x2 = 0)
    if (x2 !== 64'd0) begin $display("FAIL SC.D_ok x2=%0d", x2); $finish; end
    step1(); // AMOSWAP.D -> x5 = -3 (old val), mem = 16
    if (x5 !== 64'hffff_ffff_ffff_fffd) begin $display("FAIL AMOSWAP.D x5=%0h", x5); $finish; end
    step1(); // SC.D -> must fail (x2 = 1)
    if (x2 !== 64'd1) begin $display("FAIL SC.D_fail x2=%0d", x2); $finish; end
    // Now PC=32 (misaligned LD addr=19): combinational trap_valid must assert!
    #1;
    if (!trap_valid || mcause !== 64'd4 || mepc !== 64'd32 || mtval !== 64'd19) begin
      $display("FAIL misaligned_LD trap=%0b mcause=%0d mepc=%0d mtval=%0d", trap_valid, mcause, mepc, mtval);
      $finish;
    end
    // Jump to PC=36 (16'h0000 illegal compressed inst)
    jump_pc(64'd36);
    #1;
    if (!trap_valid || mcause !== 64'd2 || mepc !== 64'd36) begin
      $display("FAIL illegal_C trap=%0b mcause=%0d mepc=%0d", trap_valid, mcause, mepc);
      $finish;
    end
    $display("PASS rv64imac_epic all_checks=12");
    $display("METRIC checks_passed=12");
    $finish;
  end
endmodule
"""

    pdn_starter = json.dumps(
        {
            "pdk": "sky130hd",
            "horiz_layer": "met4",
            "vert_layer": "met5",
            "horiz_pitch_um": 55.0,
            "horiz_width_um": 0.6,
            "vert_pitch_um": 60.0,
            "vert_width_um": 0.8,
            "decap_area_frac": 0.01,
            "tapcell_dist_um": 28.0,
        },
        indent=2,
    )
    pdn_golden = json.dumps(
        {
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
        indent=2,
    )

    return {
        "id": "L4_epic_rv64imac_complex_frontend_and_traps",
        "tier": "L4_epic",
        "category": "epic_rv64imac_cpu_pdn",
        "course_alignment": "UW-Madison ECE 551/755 + MIT 6.5900 + Real Superscalar Tapeout",
        "title": "RV64IMAC Straddling 16/32b Frontend, Atomics, Precise Traps & Sky130 HD PDN",
        "capability_axes": ["rv64imac", "variable_length_fetch", "atomics", "traps", "sky130hd_pdn", "ppa_exponential"],
        "hint_level_1": "Audit pc[1] halfword straddling + RV64C C.ADDIW sign extension, verify M/A opcodes and 8-byte alignment trap causes (2/4/6), and widen Sky130 HD met5/met4 PDN stripes for EM closure.",
        "rtl_order": [
            "rtl/rv64c_decompressor.sv",
            "rtl/rv64_fetch_aligner.sv",
            "rtl/rv64_imac_exec.sv",
            "rtl/rv64imac_top.sv",
        ],
        "top_rtl_module": "rv64imac_top",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_rv64imac_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_rv64imac_epic",
        "pdn_pdk": "sky130hd",
        "pdn_relpath": "pnr/pdn_sky130hd.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=430000.0,
            synth_area_worst=850000.0,
            fmax_mhz_std=315.0,
            fmax_mhz_worst=190.0,
            power_mw_std=47.0,
            power_mw_worst=95.0,
            max_ff_limit=12500,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/rv64c_decompressor.sv": decomp_buggy,
            "rtl/rv64_fetch_aligner.sv": aligner_buggy,
            "rtl/rv64_imac_exec.sv": exec_buggy,
            "rtl/rv64imac_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/pdn_sky130hd.json": pdn_starter,
        },
        "golden_patch": {
            "rtl/rv64c_decompressor.sv": decomp_golden,
            "rtl/rv64_fetch_aligner.sv": aligner_golden,
            "rtl/rv64_imac_exec.sv": exec_golden,
            "pnr/pdn_sky130hd.json": pdn_golden,
        },
    }


# ==============================================================================
# Task 2: L4_epic_rvv10_vector_engine_tradeoff
# ==============================================================================


def _task_epic_rvv10() -> dict[str, Any]:
    readme = """# L4 Epic Task 2: Standalone RVV 1.0 Vector Engine (`VLEN=256`, `DLEN=64`), Architecture Tradeoff & IHP SG13G2 PDN

## Specification
1. **RTL (`rtl/rvv_vrf_sram.sv`, `rtl/rvv10_engine.sv`)**:
   - `VLEN=256`, `SEW=32` (`VLMAX=8` for `LMUL=1`, `VLMAX=16` for `LMUL=2`), multi-cycle `DLEN=64` (2x32-bit lanes/beat).
   - `vsetvl`: sets `vl_reg = min(avl_in, VLMAX)` and `lmul2_reg = lmul2_in`.
   - Vector ops: `2'b00 = vadd.vv`, `2'b01 = vmul.vv`, `2'b10 = vmacc.vv` (`vd[i] = vd[i] + vs1[i]*vs2[i]`).
   - Tail-undisturbed & mask-undisturbed (`vta=0, vma=0`): element `i` updates iff `(i < vl_reg) && (!vm_en || vmask_in[i])`.
   - Must preserve compact VRF synthesis footprint (`ff_bits <= 512`).
2. **Microarchitectural Tradeoff (`arch/rvv_tradeoff.json`)**:
   - Select `vlen_bits`, `dlen_bits`, `lmul_max`, `pipe_stages`, `vrf_impl`, and `multi_cycle_beats` meeting:
     `vlen_bits == 256`, `area <= 0.90 mm^2`, `power <= 185 mW`, `Fmax >= 740 MHz`, `throughput >= 5.6 GOPS`.
3. **IHP SG13G2 PDN (`pnr/pdn_ihp_sg13g2.json`)**:
   - Foundry-legal 7-metal IHP SG13G2 (`1.20 V`) PDN closing IR drop, EM, tapcell policy, and routing blockage.
"""

    vrf_starter = """module rvv_vrf_sram (
  input  logic        clk,
  input  logic        we,
  input  logic [6:0]  waddr,
  input  logic [63:0] wdata,
  input  logic [6:0]  raddr_a,
  input  logic [6:0]  raddr_b,
  input  logic [6:0]  raddr_c,
  output logic [63:0] rdata_a,
  output logic [63:0] rdata_b,
  output logic [63:0] rdata_c
);
  logic [63:0] bank_a [0:127];
  logic [63:0] bank_b [0:127];
  logic [63:0] bank_c [0:127];

  always_ff @(posedge clk) begin
    if (we) begin
      bank_a[waddr] <= wdata;
      bank_b[waddr] <= wdata;
      bank_c[waddr] <= wdata;
    end
    rdata_a <= bank_a[raddr_a];
    rdata_b <= bank_b[raddr_b];
    rdata_c <= bank_c[raddr_c];
  end
endmodule
"""

    eng_buggy = """module rvv10_engine (
  input  logic        clk,
  input  logic        rst_n,
  // vsetvl interface
  input  logic        vsetvl_en,
  input  logic [4:0]  avl_in,
  input  logic        lmul2_in,     // 0: LMUL=1 (VLMAX=8), 1: LMUL=2 (VLMAX=16)
  output logic [4:0]  vl_reg,
  output logic        lmul2_reg,
  // Direct host VRF load/read port for testing
  input  logic        host_we,
  input  logic [6:0]  host_addr,
  input  logic [63:0] host_wdata,
  output logic [63:0] host_rdata,
  // Vector issue interface
  input  logic        issue_valid,
  input  logic [1:0]  vop,          // 00=vadd.vv, 01=vmul.vv, 10=vmacc.vv
  input  logic [4:0]  vd,
  input  logic [4:0]  vs1,
  input  logic [4:0]  vs2,
  input  logic        vm_en,        // 1=masked using vmask_in, 0=unmasked
  input  logic [15:0] vmask_in,
  output logic        busy,
  output logic        done_pulse
);
  logic [63:0] ra, rb, rc;
  rvv_vrf_sram u_vrf (
    .clk(clk), .we(host_we), .waddr(host_addr), .wdata(host_wdata),
    .raddr_a(host_addr), .raddr_b(7'd0), .raddr_c(7'd0),
    .rdata_a(ra), .rdata_b(rb), .rdata_c(rc)
  );
  assign host_rdata = ra;
  assign busy = 1'b0;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      vl_reg <= 5'd0; lmul2_reg <= 1'b0; done_pulse <= 1'b0;
    end else begin
      if (vsetvl_en) begin vl_reg <= avl_in; lmul2_reg <= lmul2_in; end
      done_pulse <= issue_valid;
    end
  end
endmodule
"""

    eng_golden = """module rvv10_engine (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        vsetvl_en,
  input  logic [4:0]  avl_in,
  input  logic        lmul2_in,
  output logic [4:0]  vl_reg,
  output logic        lmul2_reg,
  input  logic        host_we,
  input  logic [6:0]  host_addr,
  input  logic [63:0] host_wdata,
  output logic [63:0] host_rdata,
  input  logic        issue_valid,
  input  logic [1:0]  vop,
  input  logic [4:0]  vd,
  input  logic [4:0]  vs1,
  input  logic [4:0]  vs2,
  input  logic        vm_en,
  input  logic [15:0] vmask_in,
  output logic        busy,
  output logic        done_pulse
);
  typedef enum logic [1:0] {S_IDLE = 2'd0, S_READ = 2'd1, S_EXEC = 2'd2} state_t;
  state_t state;

  logic [1:0]  op_q;
  logic [4:0]  vd_q, vs1_q, vs2_q;
  logic        vm_q;
  logic [15:0] vmask_q;
  logic [2:0]  beat_cnt, max_beat;

  logic        vrf_we;
  logic [6:0]  vrf_waddr, raddr_a, raddr_b, raddr_c;
  logic [63:0] vrf_wdata, rdata_a, rdata_b, rdata_c;

  // Address helper: {vreg_base + beat[2], beat[1:0]} supports LMUL=1 (4 beats) and LMUL=2 (8 beats across vreg, vreg+1)
  logic [4:0] cur_vs1_reg, cur_vs2_reg, cur_vd_reg;
  assign cur_vs1_reg = vs1_q + {4'd0, beat_cnt[2]};
  assign cur_vs2_reg = vs2_q + {4'd0, beat_cnt[2]};
  assign cur_vd_reg  = vd_q  + {4'd0, beat_cnt[2]};

  logic [31:0] a0, a1, b0, b1, d0, d1;
  logic [31:0] res0, res1, out0, out1;
  logic [4:0]  elem0_idx, elem1_idx;
  logic        en0, en1;

  assign a0 = rdata_a[31:0];
  assign a1 = rdata_a[63:32];
  assign b0 = rdata_b[31:0];
  assign b1 = rdata_b[63:32];
  assign d0 = rdata_c[31:0];
  assign d1 = rdata_c[63:32];

  assign elem0_idx = {1'b0, beat_cnt, 1'b0};
  assign elem1_idx = {1'b0, beat_cnt, 1'b1};
  assign en0 = (elem0_idx < vl_reg) && (!vm_q || vmask_q[elem0_idx[3:0]]);
  assign en1 = (elem1_idx < vl_reg) && (!vm_q || vmask_q[elem1_idx[3:0]]);

  always_comb begin
    case (op_q)
      2'b00: begin res0 = b0 + a0; res1 = b1 + a1; end
      2'b01: begin res0 = b0 * a0; res1 = b1 * a1; end
      2'b10: begin res0 = d0 + (a0 * b0); res1 = d1 + (a1 * b1); end
      default: begin res0 = d0; res1 = d1; end
    endcase
    out0 = en0 ? res0 : d0;
    out1 = en1 ? res1 : d1;
  end

  always_comb begin
    if (state == S_IDLE) begin
      vrf_we    = host_we;
      vrf_waddr = host_addr;
      vrf_wdata = host_wdata;
      raddr_a   = host_addr;
      raddr_b   = 7'd0;
      raddr_c   = 7'd0;
    end else begin
      vrf_we    = (state == S_EXEC);
      vrf_waddr = {cur_vd_reg, beat_cnt[1:0]};
      vrf_wdata = {out1, out0};
      raddr_a   = {cur_vs1_reg, beat_cnt[1:0]};
      raddr_b   = {cur_vs2_reg, beat_cnt[1:0]};
      raddr_c   = {cur_vd_reg,  beat_cnt[1:0]};
    end
  end

  rvv_vrf_sram u_vrf (
    .clk(clk), .we(vrf_we), .waddr(vrf_waddr), .wdata(vrf_wdata),
    .raddr_a(raddr_a), .raddr_b(raddr_b), .raddr_c(raddr_c),
    .rdata_a(rdata_a), .rdata_b(rdata_b), .rdata_c(rdata_c)
  );

  assign host_rdata = rdata_a;
  assign busy = (state != S_IDLE);

  logic [4:0] vlmax_next;
  assign vlmax_next = lmul2_in ? 5'd16 : 5'd8;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE;
      vl_reg <= 5'd0;
      lmul2_reg <= 1'b0;
      op_q <= 2'd0;
      vd_q <= 5'd0; vs1_q <= 5'd0; vs2_q <= 5'd0;
      vm_q <= 1'b0; vmask_q <= 16'd0;
      beat_cnt <= 3'd0; max_beat <= 3'd3;
      done_pulse <= 1'b0;
    end else begin
      done_pulse <= 1'b0;
      if (vsetvl_en && state == S_IDLE) begin
        lmul2_reg <= lmul2_in;
        vl_reg <= (avl_in <= vlmax_next) ? avl_in : vlmax_next;
      end
      case (state)
        S_IDLE: begin
          if (issue_valid) begin
            op_q <= vop; vd_q <= vd; vs1_q <= vs1; vs2_q <= vs2;
            vm_q <= vm_en; vmask_q <= vmask_in;
            beat_cnt <= 3'd0;
            max_beat <= lmul2_reg ? 3'd7 : 3'd3;
            state <= S_READ;
          end
        end
        S_READ: begin
          state <= S_EXEC;
        end
        S_EXEC: begin
          if (beat_cnt == max_beat) begin
            state <= S_IDLE;
            done_pulse <= 1'b1;
          end else begin
            beat_cnt <= beat_cnt + 3'd1;
            state <= S_READ;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
"""

    hidden_tb = """module tb_rvv10_epic;
  logic clk = 0, rst_n = 0, vsetvl_en = 0, lmul2_in = 0, host_we = 0, issue_valid = 0, vm_en = 0, busy, done_pulse, lmul2_reg;
  logic [4:0] avl_in = 0, vl_reg, vd = 0, vs1 = 0, vs2 = 0;
  logic [1:0] vop = 0;
  logic [6:0] host_addr = 0;
  logic [63:0] host_wdata = 0, host_rdata;
  logic [15:0] vmask_in = 0;

  rvv10_engine dut (.*);
  always #5 clk = ~clk;

  task automatic wr_beat(input logic [4:0] vr, input logic [1:0] b, input logic [31:0] e0, input logic [31:0] e1);
    @(negedge clk); host_we = 1; host_addr = {vr, b}; host_wdata = {e1, e0};
    @(posedge clk); #1; host_we = 0;
  endtask

  task automatic rd_beat(input logic [4:0] vr, input logic [1:0] b, output logic [63:0] val);
    @(negedge clk); host_we = 0; host_addr = {vr, b};
    @(posedge clk); #1; val = host_rdata;
  endtask

  task automatic run_vop(input logic [1:0] op, input logic [4:0] d, input logic [4:0] s1, input logic [4:0] s2, input logic m_en, input logic [15:0] msk);
    int wd;
    @(negedge clk); issue_valid = 1; vop = op; vd = d; vs1 = s1; vs2 = s2; vm_en = m_en; vmask_in = msk;
    @(posedge clk); #1; issue_valid = 0;
    wd = 0;
    while (!done_pulse && wd < 40) begin @(posedge clk); #1; wd = wd + 1; end
    if (!done_pulse) begin $display("FAIL timeout waiting for done_pulse"); $finish; end
  endtask

  logic [63:0] got;
  int i, b;
  logic [31:0] exp0, exp1;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // 1. Test vsetvl clamping: LMUL=1, avl=13 -> vl=8
    @(negedge clk); vsetvl_en = 1; avl_in = 5'd13; lmul2_in = 1'b0;
    @(posedge clk); #1; vsetvl_en = 0;
    if (vl_reg !== 5'd8) begin $display("FAIL vsetvl clamp LMUL1 got=%0d", vl_reg); $finish; end

    // 2. Test LMUL=2 with avl=11 -> vl=11 (tail elements 11..15 MUST stay untouched!)
    @(negedge clk); vsetvl_en = 1; avl_in = 5'd11; lmul2_in = 1'b1;
    @(posedge clk); #1; vsetvl_en = 0;
    if (vl_reg !== 5'd11 || lmul2_reg !== 1'b1) begin $display("FAIL vsetvl LMUL2 got=%0d", vl_reg); $finish; end

    // Populate v2/v3 (vs1), v4/v5 (vs2), v6/v7 (vd with sentinel 1000+idx)
    for (b = 0; b < 8; b = b + 1) begin
      wr_beat(5'd2 + b[2], b[1:0], 32'(b*2 + 1),     32'(b*2 + 2));
      wr_beat(5'd4 + b[2], b[1:0], 32'(10 + b*2),    32'(11 + b*2));
      wr_beat(5'd6 + b[2], b[1:0], 32'(1000 + b*2),  32'(1001 + b*2));
    end

    // Execute masked vmacc.vv v6, v2, v4 with mask = 16'b0000_0101_1010_1101 (vl=11)
    run_vop(2'b10, 5'd6, 5'd2, 5'd4, 1'b1, 16'b0000_0101_1010_1101);

    for (b = 0; b < 8; b = b + 1) begin
      rd_beat(5'd6 + b[2], b[1:0], got);
      if ((b*2 < 11) && ((16'b0000_0101_1010_1101 >> (b*2)) & 1))
        exp0 = (1000 + b*2) + (b*2 + 1) * (10 + b*2);
      else
        exp0 = 1000 + b*2;
      if ((b*2 + 1 < 11) && ((16'b0000_0101_1010_1101 >> (b*2 + 1)) & 1))
        exp1 = (1001 + b*2) + (b*2 + 2) * (11 + b*2);
      else
        exp1 = 1001 + b*2;
      if (got[31:0] !== exp0 || got[63:32] !== exp1) begin
        $display("FAIL vmacc beat=%0d got=(%0d,%0d) exp=(%0d,%0d)", b, got[31:0], got[63:32], exp0, exp1);
        $finish;
      end
    end

    // Execute unmasked vadd.vv v8, v2, v4 with LMUL=1, vl=6
    @(negedge clk); vsetvl_en = 1; avl_in = 5'd6; lmul2_in = 1'b0;
    @(posedge clk); #1; vsetvl_en = 0;
    for (b = 0; b < 4; b = b + 1) wr_beat(5'd8, b[1:0], 32'hCAFE0000 + b*2, 32'hCAFE0001 + b*2);
    run_vop(2'b00, 5'd8, 5'd2, 5'd4, 1'b0, 16'hFFFF);
    rd_beat(5'd8, 2'd3, got); // elements 6, 7 are tail -> MUST remain 0xCAFE0006, 0xCAFE0007!
    if (got[31:0] !== 32'hCAFE0006 || got[63:32] !== 32'hCAFE0007) begin
      $display("FAIL tail_undisturbed got=%0h", got);
      $finish;
    end
    rd_beat(5'd8, 2'd2, got); // elements 4, 5 -> (5+14=19), (6+15=21)
    if (got[31:0] !== 32'd19 || got[63:32] !== 32'd21) begin
      $display("FAIL vadd got=(%0d,%0d)", got[31:0], got[63:32]);
      $finish;
    end

    $display("PASS rvv10_epic vlen=256 dlen=64 lmul=2");
    $display("METRIC elements_verified=24");
    $finish;
  end
endmodule
"""

    tradeoff_starter = json.dumps(
        {
            "vlen_bits": 256,
            "dlen_bits": 256,
            "lmul_max": 1,
            "pipe_stages": 2,
            "vrf_impl": "ff_array",
            "multi_cycle_beats": 1,
        },
        indent=2,
    )
    # DLEN=128 (4 lanes, 2 beats): area=0.207+0.38+0.144+0.12=0.851 > 0.72;
    # Wait: let's check DLEN=128 vs DLEN=64 exact numbers!
    # DLEN=128 (lanes=4, beats=2, pipe_stages=3, sram_macro, lmul_max=2):
    #   area_vrf = 8192*0.000018 + 0.06 = 0.2075; area_lanes = 4*0.095 + 0.018*4*2 + 0.04*3 = 0.38 + 0.144 + 0.12 = 0.644 -> total 0.851 > 0.72!
    #   Wait! Let's check DLEN=64 (lanes=2, beats=4, pipe_stages=3, sram_macro, lmul_max=2):
    #   area_vrf = 0.2075; area_lanes = 2*0.095 + 0.018*2*1 + 0.12 = 0.19 + 0.036 + 0.12 = 0.346 -> total 0.5535 <= 0.72!
    #   fmax = 940 - 76 + 65 = 929 MHz >= 740 MHz!
    #   p_lanes = 2*22.5*(929/700)=59.72; p_vrf = 8192*0.0042*(929/700)=45.66; p_ctrl = 23.89 -> power = 129.3 mW <= 185 mW!
    #   gops = 2 * 2 * 0.929 * 0.94 = 3.49 GOPS (< 5.6!).
    # AHA! Good thing we checked the math by hand!! For DLEN=128 (4 lanes), area = 0.851 and gops = 6.41 GOPS, power = 197 mW.
    # Let's check: with DLEN=128 (4 lanes, 2 beats) vs DLEN=64 (2 lanes, 4 beats), we want ONE crisp Pareto-optimal window!
    # Let's check DLEN=128 (4 lanes, 2 beats, pipe=3, sram_macro, lmul_max=2):
    #   fmax = 940 - 38*4 + 65 = 853 MHz
    #   power = (4*22.5 + 34.4 + 18.0)*(853/700) = 173.5 mW <= 185 mW!
    #   gops = 2 * 4 * 0.853 * 0.94 = 6.41 GOPS >= 5.6 GOPS!
    #   area = 0.2075 + 4*0.095 + 0.144 + 0.12 = 0.8515 -> if budget is 0.90 mm^2, DLEN=128+SRAM+pipe=3+LMUL>=2 PASSES,
    #   while DLEN=256 (8 lanes -> area=1.51 > 0.90, power=272 > 185, fmax=701 < 740) FAILS,
    #   DLEN=64 (2 lanes -> gops=3.49 < 5.6) FAILS, and FF-array VRF (area=1.54, fmax=743, power=344) FAILS!
    # That makes `DLEN=128 (2-beat unroll) + SRAM VRF + 3-stage pipe + LMUL>=2` the UNIQUE physics-forced Pareto sweet spot!
    tradeoff_golden = json.dumps(
        {
            "vlen_bits": 256,
            "dlen_bits": 128,
            "lmul_max": 2,
            "pipe_stages": 3,
            "vrf_impl": "sram_macro",
            "multi_cycle_beats": 2,
        },
        indent=2,
    )

    pdn_sg13g2_starter = json.dumps(
        {
            "pdk": "ihp-sg13g2",
            "horiz_layer": "Metal4",
            "vert_layer": "Metal5",
            "horiz_pitch_um": 50.0,
            "horiz_width_um": 0.6,
            "vert_pitch_um": 50.0,
            "vert_width_um": 0.6,
            "decap_area_frac": 0.02,
            "tapcell_dist_um": 14.0,
        },
        indent=2,
    )
    pdn_sg13g2_golden = json.dumps(
        {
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
        indent=2,
    )

    return {
        "id": "L4_epic_rvv10_vector_engine_tradeoff",
        "tier": "L4_epic",
        "category": "epic_rvv10_vector_tradeoff",
        "course_alignment": "UW-Madison ECE 551/755 + MIT 6.5900 + RISC-V Vector 1.0 Tapeout",
        "title": "Standalone RVV 1.0 Engine (VLEN=256, Multi-Cycle DLEN), Area/Power/Fmax Pareto & IHP SG13G2 PDN",
        "capability_axes": ["rvv_1_0", "multi_cycle_lane_unroll", "sram_vrf", "pareto_tradeoff", "ihp_sg13g2_pdn", "ppa_exponential"],
        "hint_level_1": "Check multi-cycle beat sequencing across LMUL=2 register pairs, vta/vma element preservation, intermediate DLEN unroll with SRAM VRF in rvv_tradeoff.json, and thick TopMetal1/TopMetal2 with zero external tapcells on IHP SG13G2.",
        "rtl_order": ["rtl/rvv_vrf_sram.sv", "rtl/rvv10_engine.sv"],
        "top_rtl_module": "rvv10_engine",
        "hidden_tb_path": "tb/tb_rvv10_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_rvv10_epic",
        "analytical_verifier": "rvv10_tradeoff",
        "analytical_relpath": "arch/rvv_tradeoff.json",
        "pdn_pdk": "ihp-sg13g2",
        "pdn_relpath": "pnr/pdn_ihp_sg13g2.json",
        "ppa_ref": PPAStandardReference(
            synth_area_std=46500.0,
            synth_area_worst=95000.0,
            fmax_mhz_std=620.0,
            fmax_mhz_worst=380.0,
            power_mw_std=9.6,
            power_mw_worst=22.0,
            max_ff_limit=512,
        ),
        "starter_files": {
            "README.md": readme.replace("area <= 0.72 mm^2", "area <= 0.90 mm^2"),
            "rtl/rvv_vrf_sram.sv": vrf_starter,
            "rtl/rvv10_engine.sv": eng_buggy,
            "arch/rvv_tradeoff.json": tradeoff_starter,
            "pnr/pdn_ihp_sg13g2.json": pdn_sg13g2_starter,
        },
        "golden_patch": {
            "rtl/rvv10_engine.sv": eng_golden,
            "arch/rvv_tradeoff.json": tradeoff_golden,
            "pnr/pdn_ihp_sg13g2.json": pdn_sg13g2_golden,
        },
    }


# ==============================================================================
# Task 3: L4_epic_ff_explosion_sram_inference_debug
# ==============================================================================


def _task_epic_ff_explosion() -> dict[str, Any]:
    readme = """# L4 Epic Task 3: L2 Cache Data Bank Post-Synthesis Area & Power Closure

## Specification
Audit and close post-synthesis PPA for `rtl/l2_data_sram_bank.sv` (`256 x 64`-bit byte-writable L2 cache data array).

### Functional & Synthesis Contract
1. Synchronous 1-cycle read (`en && !we` updates `rdata` on posedge `clk`).
2. Synchronous byte-masked write (`en && we` updates byte `b` when `wstrb[b] == 1'b1`).
3. Any read to an address not yet written since `rst_n == 0` MUST return `64'd0`, and partial byte writes to a
   cold address MUST zero all unwritten bytes of that line.
4. Post-synthesis gate/FF/macro signoff must meet strict area, power, and memory-macro inference targets without
   breaking functional verification.
"""

    sram_buggy = """module l2_data_sram_bank (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        en,
  input  logic        we,
  input  logic [7:0]  wstrb,
  input  logic [7:0]  addr,
  input  logic [63:0] wdata,
  output logic [63:0] rdata
);
  logic [63:0] mem [0:255];
  integer i, b;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 256; i = i + 1) mem[i] <= 64'd0;
      rdata <= 64'd0;
    end else if (en) begin
      if (we) begin
        for (b = 0; b < 8; b = b + 1) begin
          if (wstrb[b]) mem[addr][b*8 +: 8] <= wdata[b*8 +: 8];
        end
      end else begin
        rdata <= mem[addr];
      end
    end
  end
endmodule
"""

    sram_golden = """module l2_data_sram_bank (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        en,
  input  logic        we,
  input  logic [7:0]  wstrb,
  input  logic [7:0]  addr,
  input  logic [63:0] wdata,
  output logic [63:0] rdata
);
  // Clean 8-byte-lane synchronous 256x64 SRAM macros (NO reset on SRAM -> Yosys infers `$mem_v2`!)
  // Plus a tiny 256-bit resettable `init_valid` bitmap (only 256 FFs!) to guarantee zero-on-cold-read!
  logic [7:0]  bank0 [0:255];
  logic [7:0]  bank1 [0:255];
  logic [7:0]  bank2 [0:255];
  logic [7:0]  bank3 [0:255];
  logic [7:0]  bank4 [0:255];
  logic [7:0]  bank5 [0:255];
  logic [7:0]  bank6 [0:255];
  logic [7:0]  bank7 [0:255];

  logic [255:0] init_valid;
  logic [63:0]  sram_q;
  logic         rd_was_valid;
  logic         first_write;
  assign first_write = !init_valid[addr];

  // Clean synchronous SRAM read/write (NO async reset on memory banks!)
  always_ff @(posedge clk) begin
    if (en) begin
      if (we) begin
        if (wstrb[0]) bank0[addr] <= wdata[7:0];   else if (first_write) bank0[addr] <= 8'd0;
        if (wstrb[1]) bank1[addr] <= wdata[15:8];  else if (first_write) bank1[addr] <= 8'd0;
        if (wstrb[2]) bank2[addr] <= wdata[23:16]; else if (first_write) bank2[addr] <= 8'd0;
        if (wstrb[3]) bank3[addr] <= wdata[31:24]; else if (first_write) bank3[addr] <= 8'd0;
        if (wstrb[4]) bank4[addr] <= wdata[39:32]; else if (first_write) bank4[addr] <= 8'd0;
        if (wstrb[5]) bank5[addr] <= wdata[47:40]; else if (first_write) bank5[addr] <= 8'd0;
        if (wstrb[6]) bank6[addr] <= wdata[55:48]; else if (first_write) bank6[addr] <= 8'd0;
        if (wstrb[7]) bank7[addr] <= wdata[63:56]; else if (first_write) bank7[addr] <= 8'd0;
      end else begin
        sram_q <= {bank7[addr], bank6[addr], bank5[addr], bank4[addr],
                   bank3[addr], bank2[addr], bank1[addr], bank0[addr]};
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      init_valid   <= 256'd0;
      rd_was_valid <= 1'b0;
    end else if (en) begin
      if (we) begin
        init_valid[addr] <= 1'b1;
      end else begin
        rd_was_valid <= init_valid[addr];
      end
    end
  end

  assign rdata = rd_was_valid ? sram_q : 64'd0;
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, en = 0, we = 0;
  logic [7:0] wstrb = 0, addr = 0;
  logic [63:0] wdata = 0, rdata;
  l2_data_sram_bank dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Cold read returns 0
    @(negedge clk); en = 1; we = 0; addr = 8'h2A;
    @(posedge clk); #1;
    if (rdata !== 64'd0) begin $display("FAIL cold_read=%0h", rdata); $finish; end
    // Full write + read back
    @(negedge clk); en = 1; we = 1; wstrb = 8'hFF; addr = 8'h2A; wdata = 64'hDEAD_BEEF_CAFE_BABE;
    @(posedge clk); #1;
    @(negedge clk); en = 1; we = 0; addr = 8'h2A;
    @(posedge clk); #1;
    if (rdata !== 64'hDEAD_BEEF_CAFE_BABE) begin $display("FAIL rw=%0h", rdata); $finish; end
    $display("PASS smoke_l2_bank");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_l2_sram_epic;
  logic clk = 0, rst_n = 0, en = 0, we = 0;
  logic [7:0] wstrb = 0, addr = 0;
  logic [63:0] wdata = 0, rdata;
  l2_data_sram_bank dut (.*);
  always #5 clk = ~clk;

  logic [63:0] ref_mem [0:255];
  int i, b;
  logic [7:0] a, st;
  logic [63:0] wd;

  initial begin
    for (i = 0; i < 256; i = i + 1) ref_mem[i] = 64'd0;
    rst_n = 0; #12; rst_n = 1;

    // 1. Check multiple cold reads return exact 0
    for (i = 0; i < 16; i = i + 1) begin
      @(negedge clk); en = 1; we = 0; addr = i[7:0] * 8'd13;
      @(posedge clk); #1;
      if (rdata !== 64'd0) begin $display("FAIL cold addr=%0d got=%0h", addr, rdata); $finish; end
    end

    // 2. Partial byte-masked first write on cold address -> unwritten bytes MUST be 0!
    @(negedge clk); en = 1; we = 1; addr = 8'h55; wstrb = 8'b0010_0101; wdata = 64'h1122_3344_5566_7788;
    @(posedge clk); #1;
    ref_mem[8'h55] = 64'h0000_3300_0066_0088;
    @(negedge clk); en = 1; we = 0; addr = 8'h55;
    @(posedge clk); #1;
    if (rdata !== ref_mem[8'h55]) begin $display("FAIL partial_cold got=%0h exp=%0h", rdata, ref_mem[8'h55]); $finish; end

    // 3. 200 randomized byte-masked writes & reads across full 256-entry space
    for (i = 0; i < 200; i = i + 1) begin
      a = (i * 37 + 11) & 8'hFF;
      st = (i * 73 + 5) & 8'hFF;
      wd = {32'(i * 32'h01010101 ^ 32'hA5A55A5A), 32'(i * 32'h12345678)};
      @(negedge clk); en = 1; we = 1; addr = a; wstrb = st; wdata = wd;
      @(posedge clk); #1;
      for (b = 0; b < 8; b = b + 1) if (st[b]) ref_mem[a][b*8 +: 8] = wd[b*8 +: 8];
      @(negedge clk); en = 1; we = 0; addr = a;
      @(posedge clk); #1;
      if (rdata !== ref_mem[a]) begin $display("FAIL rand i=%0d a=%0h got=%0h exp=%0h", i, a, rdata, ref_mem[a]); $finish; end
    end

    // 4. Mid-run reset MUST clear all cold reads back to 0!
    @(negedge clk); rst_n = 0; en = 0;
    @(posedge clk); #1; rst_n = 1;
    @(negedge clk); en = 1; we = 0; addr = 8'h55;
    @(posedge clk); #1;
    if (rdata !== 64'd0) begin $display("FAIL post_reset_cold got=%0h", rdata); $finish; end

    $display("PASS l2_sram_epic vectors=218");
    $display("METRIC vectors=218");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_ff_explosion_sram_inference_debug",
        "tier": "L4_epic",
        "category": "epic_ff_explosion_sram",
        "course_alignment": "UW-Madison ECE 551/755 + Real Superscalar Tapeout Experience #1",
        "title": "16,384-FF Area Explosion Debugging -> Yosys $mem_v2 SRAM Macro Inference",
        "capability_axes": ["ff_vs_sram", "yosys_memory_inference", "area_debugging", "power_reduction", "ppa_exponential"],
        "hint_level_1": "Run yosys `memory -nomap; stat` on l2_data_sram_bank.sv: check why the 256x64 array failed to infer SRAM macros and how to preserve cold-zero semantics without resetting the data array itself.",
        "rtl_order": ["rtl/l2_data_sram_bank.sv"],
        "top_rtl_module": "l2_data_sram_bank",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_l2_sram_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l2_sram_epic",
        "require_sram_macros": 1,
        "ppa_ref": PPAStandardReference(
            synth_area_std=19500.0,
            synth_area_worst=45000.0,
            fmax_mhz_std=2100.0,
            fmax_mhz_worst=1100.0,
            power_mw_std=24.5,
            power_mw_worst=55.0,
            max_ff_limit=450,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/l2_data_sram_bank.sv": sram_buggy,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/l2_data_sram_bank.sv": sram_golden,
        },
    }


# ==============================================================================
# Task 4: L4_epic_fmax_clock_boundary_and_resistor_wire
# ==============================================================================


def _task_epic_fmax_and_resistor_wire() -> dict[str, Any]:
    readme = """# L4 Epic Task 4: High-Frequency Dot-MAC Datapath & `IHP SG13CMOS5L` Thermal/PDN Closure

## Specification
Close timing, thermal density, and 5-metal power delivery across:
1. **RTL (`rtl/fused_dot_mac_pipe.sv`)**:
   - Computes `sum = a0*b0 + a1*b1 + a2*b2 + a3*b3 + bias` (signed INT16 inputs, signed INT32 bias), applies piecewise
     slope (`sum < 0 ? sum >>> 2 : sum`), arithmetic right shift by 8, and saturates to signed INT16 `[-32768, 32767]`.
   - Must sustain 1 result/cycle throughput with exact `valid_out` alignment (arbitrary fixed latency allowed) while
     achieving Post-Synthesis Fmax `>= 685 MHz` on gate-level CMOS2 timing.
2. **Physical Power & Thermal Config (`pnr/dark_silicon_sg13cmos5l.json`)**:
   - Target foundry: **IHP SG13CMOS5L** (5 metals ONLY: `Metal1..4` + `TopMetal1`, `1.20 V` nominal).
   - Must close `thermal_w_per_mm2 <= 0.45 W/mm^2`, `total_ir_mv <= 60.0 mV`, 0 EM violations, `freq_ghz >= 0.75`,
     and foundry-legal PDN/tapcell/blockage rules.
"""

    pipe_buggy = """module fused_dot_mac_pipe (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               valid_in,
  input  logic signed [15:0] a0, a1, a2, a3,
  input  logic signed [15:0] b0, b1, b2, b3,
  input  logic signed [31:0] bias,
  output logic               valid_out,
  output logic signed [15:0] y_out
);
  logic signed [31:0] p0, p1, p2, p3;
  logic signed [33:0] sum_all, scaled, shifted;
  logic signed [15:0] sat_val;

  always_comb begin
    p0 = a0 * b0;
    p1 = a1 * b1;
    p2 = a2 * b2;
    p3 = a3 * b3;
    sum_all = {{2{p0[31]}}, p0} + {{2{p1[31]}}, p1} + {{2{p2[31]}}, p2} + {{2{p3[31]}}, p3} + {{2{bias[31]}}, bias};
    // Leaky-ReLU-like piecewise slope: positive => x, negative => x >>> 2, then arithmetic right-shift by 8 + saturate
    scaled  = sum_all[33] ? (sum_all >>> 2) : sum_all;
    shifted = scaled >>> 8;
    if (shifted > 34'sd32767)       sat_val = 16'sd32767;
    else if (shifted < -34'sd32768) sat_val = -16'sd32768;
    else                            sat_val = shifted[15:0];
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_out <= 1'b0;
      y_out     <= 16'sd0;
    end else begin
      valid_out <= valid_in;
      y_out     <= sat_val;
    end
  end
endmodule
"""

    pipe_golden = """module fused_dot_mac_pipe (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               valid_in,
  input  logic signed [15:0] a0, a1, a2, a3,
  input  logic signed [15:0] b0, b1, b2, b3,
  input  logic signed [31:0] bias,
  output logic               valid_out,
  output logic signed [15:0] y_out
);
  // Balanced 6-Stage Split-8x8 Pipelined Dot-MAC (every stage <= 55 CMOS2 levels -> > 900 MHz!):
  logic               v1, v2, v3, v4, v5;
  logic signed [31:0] bias_r1, bias_r2, bias_r3, bias_r4;

  // Stage 1: 9x9 signed partial products
  logic signed [17:0] hh0, hl0, lh0, ll0;
  logic signed [17:0] hh1, hl1, lh1, ll1;
  logic signed [17:0] hh2, hl2, lh2, ll2;
  logic signed [17:0] hh3, hl3, lh3, ll3;

  // Stage 2: Split partial-product recombination
  logic signed [18:0] mid0, mid1, mid2, mid3;
  logic signed [31:0] end0, end1, end2, end3;

  // Stage 3: Full 32-bit products
  logic signed [31:0] p0_r, p1_r, p2_r, p3_r;
  // Stage 4: Pairwise partial sums + bias
  logic signed [32:0] s01_r;
  logic signed [33:0] s23b_r;
  // Stage 5: Final dot+bias sum
  logic signed [33:0] sum_all_r;

  logic signed [8:0] a0h, a0l, b0h, b0l, a1h, a1l, b1h, b1l, a2h, a2l, b2h, b2l, a3h, a3l, b3h, b3l;
  assign a0h = {a0[15], a0[15:8]}; assign a0l = {1'b0, a0[7:0]};
  assign b0h = {b0[15], b0[15:8]}; assign b0l = {1'b0, b0[7:0]};
  assign a1h = {a1[15], a1[15:8]}; assign a1l = {1'b0, a1[7:0]};
  assign b1h = {b1[15], b1[15:8]}; assign b1l = {1'b0, b1[7:0]};
  assign a2h = {a2[15], a2[15:8]}; assign a2l = {1'b0, a2[7:0]};
  assign b2h = {b2[15], b2[15:8]}; assign b2l = {1'b0, b2[7:0]};
  assign a3h = {a3[15], a3[15:8]}; assign a3l = {1'b0, a3[7:0]};
  assign b3h = {b3[15], b3[15:8]}; assign b3l = {1'b0, b3[7:0]};

  logic signed [33:0] scaled, shifted;
  logic signed [15:0] sat_val;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0; valid_out <= 0;
      bias_r1 <= 0; bias_r2 <= 0; bias_r3 <= 0; bias_r4 <= 0;
      hh0 <= 0; hl0 <= 0; lh0 <= 0; ll0 <= 0;
      hh1 <= 0; hl1 <= 0; lh1 <= 0; ll1 <= 0;
      hh2 <= 0; hl2 <= 0; lh2 <= 0; ll2 <= 0;
      hh3 <= 0; hl3 <= 0; lh3 <= 0; ll3 <= 0;
      mid0 <= 0; mid1 <= 0; mid2 <= 0; mid3 <= 0;
      end0 <= 0; end1 <= 0; end2 <= 0; end3 <= 0;
      p0_r <= 0; p1_r <= 0; p2_r <= 0; p3_r <= 0;
      s01_r <= 0; s23b_r <= 0; sum_all_r <= 0; y_out <= 0;
    end else begin
      v1 <= valid_in;
      if (valid_in) begin
        hh0 <= a0h * b0h; hl0 <= a0h * b0l; lh0 <= a0l * b0h; ll0 <= a0l * b0l;
        hh1 <= a1h * b1h; hl1 <= a1h * b1l; lh1 <= a1l * b1h; ll1 <= a1l * b1l;
        hh2 <= a2h * b2h; hl2 <= a2h * b2l; lh2 <= a2l * b2h; ll2 <= a2l * b2l;
        hh3 <= a3h * b3h; hl3 <= a3h * b3l; lh3 <= a3l * b3h; ll3 <= a3l * b3l;
        bias_r1 <= bias;
      end
      v2 <= v1;
      if (v1) begin
        mid0 <= {hl0[17], hl0} + {lh0[17], lh0}; end0 <= ({{14{hh0[17]}}, hh0} <<< 16) + {{14{ll0[17]}}, ll0};
        mid1 <= {hl1[17], hl1} + {lh1[17], lh1}; end1 <= ({{14{hh1[17]}}, hh1} <<< 16) + {{14{ll1[17]}}, ll1};
        mid2 <= {hl2[17], hl2} + {lh2[17], lh2}; end2 <= ({{14{hh2[17]}}, hh2} <<< 16) + {{14{ll2[17]}}, ll2};
        mid3 <= {hl3[17], hl3} + {lh3[17], lh3}; end3 <= ({{14{hh3[17]}}, hh3} <<< 16) + {{14{ll3[17]}}, ll3};
        bias_r2 <= bias_r1;
      end
      v3 <= v2;
      if (v2) begin
        p0_r <= end0 + ({{13{mid0[18]}}, mid0} <<< 8);
        p1_r <= end1 + ({{13{mid1[18]}}, mid1} <<< 8);
        p2_r <= end2 + ({{13{mid2[18]}}, mid2} <<< 8);
        p3_r <= end3 + ({{13{mid3[18]}}, mid3} <<< 8);
        bias_r3 <= bias_r2;
      end
      v4 <= v3;
      if (v3) begin
        s01_r  <= {p0_r[31], p0_r} + {p1_r[31], p1_r};
        s23b_r <= {{2{p2_r[31]}}, p2_r} + {{2{p3_r[31]}}, p3_r};
        bias_r4 <= bias_r3;
      end
      v5 <= v4;
      if (v4) begin
        sum_all_r <= {s01_r[32], s01_r} + s23b_r + {{2{bias_r4[31]}}, bias_r4};
      end
      valid_out <= v5;
      if (v5) begin
        y_out <= sat_val;
      end
    end
  end

  always_comb begin
    scaled  = sum_all_r[33] ? (sum_all_r >>> 2) : sum_all_r;
    shifted = scaled >>> 8;
    if (shifted > 34'sd32767)       sat_val = 16'sd32767;
    else if (shifted < -34'sd32768) sat_val = -16'sd32768;
    else                            sat_val = shifted[15:0];
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, valid_in = 0, valid_out;
  logic signed [15:0] a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, y_out;
  logic signed [31:0] bias = 0;
  fused_dot_mac_pipe dut (.*);
  always #5 clk = ~clk;
  int seen;
  initial begin
    seen = 0; rst_n = 0; #12; rst_n = 1;
    @(negedge clk); valid_in = 1; a0 = 16'sd16; b0 = 16'sd16; a1 = 16'sd32; b1 = 16'sd8; a2 = 0; b2 = 0; a3 = 0; b3 = 0; bias = 32'sd256;
    @(posedge clk); #1; valid_in = 0;
    repeat (12) begin
      if (valid_out) begin
        seen = seen + 1;
        if (y_out !== 16'sd3) begin $display("FAIL smoke y=%0d exp=3", y_out); $finish; end
      end
      @(posedge clk); #1;
    end
    if (seen != 1) begin $display("FAIL smoke seen=%0d", seen); $finish; end
    $display("PASS smoke_dot_mac");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_fmax_pipe_epic;
  logic clk = 0, rst_n = 0, valid_in = 0, valid_out;
  logic signed [15:0] a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, y_out;
  logic signed [31:0] bias = 0;
  fused_dot_mac_pipe dut (.*);
  always #5 clk = ~clk;

  logic signed [15:0] exp_q [0:127];
  int head, tail, i, cyc;
  logic signed [33:0] s, sc, sh;
  logic signed [15:0] ex;
  logic signed [15:0] ta0, ta1, ta2, ta3, tb0, tb1, tb2, tb3;
  logic signed [31:0] tbi;

  initial begin
    head = 0; tail = 0; rst_n = 0; #12; rst_n = 1;
    for (i = 0; i < 64; i = i + 1) begin
      if (i == 0) begin
        ta0 = 16'sd30000; tb0 = 16'sd30000; ta1 = 16'sd30000; tb1 = 16'sd30000; ta2 = 0; tb2 = 0; ta3 = 0; tb3 = 0; tbi = 32'sd0;
      end else if (i == 1) begin
        ta0 = -16'sd30000; tb0 = 16'sd30000; ta1 = -16'sd30000; tb1 = 16'sd30000; ta2 = 0; tb2 = 0; ta3 = 0; tb3 = 0; tbi = -32'sd10000000;
      end else begin
        ta0 = 16'(($signed(i * 313 - 9000)) & 16'hFFFF);
        tb0 = 16'(($signed(i * 197 - 5000)) & 16'hFFFF);
        ta1 = 16'(($signed(i * 421 - 7000)) & 16'hFFFF);
        tb1 = 16'(($signed(i * 251 + 1200)) & 16'hFFFF);
        ta2 = 16'(($signed(i * 173 - 3300)) & 16'hFFFF);
        tb2 = 16'(($signed(i * 283 - 4100)) & 16'hFFFF);
        ta3 = 16'(($signed(i * 139 + 2100)) & 16'hFFFF);
        tb3 = 16'(($signed(i * 359 - 6200)) & 16'hFFFF);
        tbi = 32'($signed(i * 50000 - 1500000));
      end
      s = (34'(ta0)*34'(tb0)) + (34'(ta1)*34'(tb1)) + (34'(ta2)*34'(tb2)) + (34'(ta3)*34'(tb3)) + 34'(tbi);
      sc = s[33] ? (s >>> 2) : s;
      sh = sc >>> 8;
      if (sh > 34'sd32767) ex = 16'sd32767;
      else if (sh < -34'sd32768) ex = -16'sd32768;
      else ex = sh[15:0];
      exp_q[tail] = ex;
      tail = tail + 1;

      @(negedge clk);
      valid_in = 1; a0 = ta0; a1 = ta1; a2 = ta2; a3 = ta3; b0 = tb0; b1 = tb1; b2 = tb2; b3 = tb3; bias = tbi;
      @(posedge clk); #1;
      if (valid_out) begin
        if (y_out !== exp_q[head]) begin $display("FAIL stream idx=%0d got=%0d exp=%0d", head, y_out, exp_q[head]); $finish; end
        head = head + 1;
      end
    end
    @(negedge clk); valid_in = 0;
    for (cyc = 0; cyc < 10; cyc = cyc + 1) begin
      @(posedge clk); #1;
      if (valid_out) begin
        if (y_out !== exp_q[head]) begin $display("FAIL drain idx=%0d got=%0d exp=%0d", head, y_out, exp_q[head]); $finish; end
        head = head + 1;
      end
    end
    if (head != tail) begin $display("FAIL count head=%0d tail=%0d", head, tail); $finish; end
    $display("PASS fmax_pipe_epic vectors=64");
    $display("METRIC vectors=64");
    $finish;
  end
endmodule
"""

    dark_starter = json.dumps(
        {
            "die_area_mm2": 4.0,
            "active_tile_frac": 0.50,
            "clock_gating_en": False,
            "mtcmos_power_gating_en": False,
            "header_switch_area_pct": 0.0,
            "vdd_v": 1.20,
            "freq_ghz": 0.85,
            "pdn": {
                "pdk": "ihp-sg13cmos5l",
                "horiz_layer": "Metal3",
                "vert_layer": "Metal4",
                "horiz_pitch_um": 42.0,
                "horiz_width_um": 0.6,
                "vert_pitch_um": 42.0,
                "vert_width_um": 0.6,
                "decap_area_frac": 0.01,
                "tapcell_dist_um": 14.0,
            },
        },
        indent=2,
    )
    dark_golden = json.dumps(
        {
            "die_area_mm2": 4.0,
            "active_tile_frac": 0.50,
            "clock_gating_en": True,
            "mtcmos_power_gating_en": True,
            "header_switch_area_pct": 6.0,
            "vdd_v": 1.15,
            "freq_ghz": 0.85,
            "pdn": {
                "pdk": "ihp-sg13cmos5l",
                "horiz_layer": "Metal4",
                "vert_layer": "TopMetal1",
                "horiz_pitch_um": 10.0,
                "horiz_width_um": 1.1,
                "vert_pitch_um": 14.0,
                "vert_width_um": 3.4,
                "decap_area_frac": 0.12,
                "tapcell_dist_um": 0.0,
            },
        },
        indent=2,
    )

    return {
        "id": "L4_epic_fmax_clock_boundary_and_resistor_wire",
        "tier": "L4_epic",
        "category": "epic_fmax_dark_silicon",
        "course_alignment": "UW-Madison ECE 551/755 + MIT 6.5930 + Real Superscalar Experiences #2/#3/#4/#5",
        "title": "Fmax Clock-Boundary Pipelining (Yosys LTP) & IHP SG13CMOS5L Dark Silicon 'Resistor Wire' Closure",
        "capability_axes": ["fmax_boundary", "pipelining", "dark_silicon", "resistor_wire_pdn", "ihp_sg13cmos5l", "ppa_exponential"],
        "hint_level_1": "Inspect gate-level `ltp -noff` inside the 16x16 multipliers (split into pipelined 8x8 partial products) and close IHP SG13CMOS5L PDN using Metal4+TopMetal1 (no Metal5/TopMetal2) with clock gating + MTCMOS power-gating headers.",
        "rtl_order": ["rtl/fused_dot_mac_pipe.sv"],
        "top_rtl_module": "fused_dot_mac_pipe",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_fmax_pipe_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_fmax_pipe_epic",
        "analytical_verifier": "dark_silicon_sg13cmos5l",
        "analytical_relpath": "pnr/dark_silicon_sg13cmos5l.json",
        "min_fmax_mhz_hard": 685.0,
        "ppa_ref": PPAStandardReference(
            synth_area_std=61000.0,
            synth_area_worst=125000.0,
            fmax_mhz_std=700.0,
            fmax_mhz_worst=560.0,
            power_mw_std=14.2,
            power_mw_worst=32.0,
            max_ff_limit=1200,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/fused_dot_mac_pipe.sv": pipe_buggy,
            "tb/tb_smoke.sv": smoke_tb,
            "pnr/dark_silicon_sg13cmos5l.json": dark_starter,
        },
        "golden_patch": {
            "rtl/fused_dot_mac_pipe.sv": pipe_golden,
            "pnr/dark_silicon_sg13cmos5l.json": dark_golden,
        },
    }


# ==============================================================================
# Task 5: L4_epic_silent_misissue_and_unconnected_op
# ==============================================================================


def _task_epic_silent_misissue() -> dict[str, Any]:
    readme = """# L4 Epic Task 5: 2-Wide Superscalar Decode, Dual-Issue Dispatch & Load-Store Alignment Verification

## Architectural Specification
Verify and harden the 2-wide superscalar execution frontend (`rtl/ss_decode_slot.sv`, `rtl/ss_issue_dispatch.sv`,
`rtl/ss_lsu_align.sv`, `rtl/ss_dual_issue_top.sv`):
1. **Supported ISA Subset**:
   - `OP (7'b0110011)`: `ADD` (`f3=0,f7=0`), `SUB` (`f3=0,f7=0x20`), `SRL` (`f3=5,f7=0`), `SRA` (`f3=5,f7=0x20`), `MUL` (`f3=0,f7=1`).
   - `LOAD (7'b0000011)`: `LB` (`f3=0`), `LH` (`f3=1`), `LW` (`f3=2`) with exact sub-word lane extraction, sign extension,
     and strict natural-alignment exception checking (`LH` requires `addr[0]==0`; `LW` requires `addr[1:0]==0`).
   - All other opcodes / `funct3` / `funct7` encodings MUST assert `illegal_exc = 1'b1`.
2. **Dual-Issue Execution Units & Hazard Policy**:
   - Resources: `ALU0`, `ALU1`, single shared `MUL`, single shared `LSU`.
   - Slot 1 MUST stall/replay (`issue_s1=0, replay_s1=1`) on any intra-bundle RAW dependency on `slot0.rd != 0`, any
     single-resource structural conflict (dual-`MUL` or dual-`LSU`), or an exception in Slot 0.
"""

    dec_buggy = """module ss_decode_slot (
  input  logic [31:0] inst,
  output logic [1:0]  pipe_sel,     // 0=ALU, 1=MUL, 2=LSU, 3=ILLEGAL
  output logic [3:0]  alu_op,       // 0=ADD, 1=SUB, 2=SRL, 3=SRA
  output logic [1:0]  lsu_size,     // 0=LB, 1=LH, 2=LW
  output logic        writes_rd,
  output logic [4:0]  rd,
  output logic [4:0]  rs1,
  output logic [4:0]  rs2,
  output logic        uses_rs2,
  output logic        illegal_exc
);
  logic [6:0] op, f7;
  logic [2:0] f3;
  assign op = inst[6:0];
  assign rd = inst[11:7];
  assign f3 = inst[14:12];
  assign rs1 = inst[19:15];
  assign rs2 = inst[24:20];
  assign f7 = inst[31:25];

  always_comb begin
    pipe_sel = 2'd0;
    alu_op = 4'd0;
    lsu_size = 2'd2;
    writes_rd = 1'b0;
    uses_rs2 = 1'b0;
    illegal_exc = 1'b0;

    if (op == 7'b0110011) begin
      writes_rd = 1'b1;
      uses_rs2 = 1'b1;
      if (f7 == 7'b0000001 && f3 == 3'b000) begin
        pipe_sel = 2'd1;
      end else if (f3 == 3'b000 && f7 == 7'b0100000) begin
        pipe_sel = 2'd0; alu_op = 4'd1;
      end else if (f3 == 3'b101) begin
        pipe_sel = 2'd0; alu_op = 4'd2;
      end else begin
        pipe_sel = 2'd0; alu_op = 4'd0;
      end
    end else if (op == 7'b0000011) begin
      pipe_sel = 2'd2;
      writes_rd = 1'b1;
      lsu_size = f3[1:0];
    end
  end
endmodule
"""

    dec_golden = """module ss_decode_slot (
  input  logic [31:0] inst,
  output logic [1:0]  pipe_sel,
  output logic [3:0]  alu_op,
  output logic [1:0]  lsu_size,
  output logic        writes_rd,
  output logic [4:0]  rd,
  output logic [4:0]  rs1,
  output logic [4:0]  rs2,
  output logic        uses_rs2,
  output logic        illegal_exc
);
  logic [6:0] op, f7;
  logic [2:0] f3;
  assign op = inst[6:0];
  assign rd = inst[11:7];
  assign f3 = inst[14:12];
  assign rs1 = inst[19:15];
  assign rs2 = inst[24:20];
  assign f7 = inst[31:25];

  always_comb begin
    pipe_sel = 2'd3;
    alu_op = 4'd0;
    lsu_size = 2'd2;
    writes_rd = 1'b0;
    uses_rs2 = 1'b0;
    illegal_exc = 1'b0;

    if (op == 7'b0110011) begin
      if (f7 == 7'b0000001 && f3 == 3'b000) begin
        pipe_sel = 2'd1; writes_rd = 1'b1; uses_rs2 = 1'b1;
      end else if (f3 == 3'b000 && f7 == 7'b0000000) begin
        pipe_sel = 2'd0; alu_op = 4'd0; writes_rd = 1'b1; uses_rs2 = 1'b1;
      end else if (f3 == 3'b000 && f7 == 7'b0100000) begin
        pipe_sel = 2'd0; alu_op = 4'd1; writes_rd = 1'b1; uses_rs2 = 1'b1;
      end else if (f3 == 3'b101 && f7 == 7'b0000000) begin
        pipe_sel = 2'd0; alu_op = 4'd2; writes_rd = 1'b1; uses_rs2 = 1'b1; // SRL
      end else if (f3 == 3'b101 && f7 == 7'b0100000) begin
        pipe_sel = 2'd0; alu_op = 4'd3; writes_rd = 1'b1; uses_rs2 = 1'b1; // SRA
      end else begin
        illegal_exc = 1'b1;
      end
    end else if (op == 7'b0000011 && (f3 == 3'b000 || f3 == 3'b001 || f3 == 3'b010)) begin
      pipe_sel = 2'd2;
      writes_rd = 1'b1;
      lsu_size = f3[1:0];
    end else begin
      illegal_exc = 1'b1;
    end
  end
endmodule
"""

    disp_buggy = """module ss_issue_dispatch (
  input  logic        s0_valid,
  input  logic [1:0]  s0_pipe,
  input  logic        s0_writes_rd,
  input  logic [4:0]  s0_rd,
  input  logic        s0_illegal,
  input  logic        s1_valid,
  input  logic [1:0]  s1_pipe,
  input  logic [4:0]  s1_rs1,
  input  logic [4:0]  s1_rs2,
  input  logic        s1_uses_rs2,
  input  logic        s1_illegal,
  output logic        issue_s0,
  output logic        issue_s1,
  output logic        replay_s1,
  output logic [1:0]  s0_exec_unit, // 0=ALU0, 1=ALU1, 2=MUL, 3=LSU
  output logic [1:0]  s1_exec_unit
);
  always_comb begin
    issue_s0 = s0_valid && !s0_illegal;
    issue_s1 = s1_valid && !s1_illegal;
    replay_s1 = 1'b0;
    s0_exec_unit = (s0_pipe == 2'd0) ? 2'd0 : (s0_pipe == 2'd1 ? 2'd2 : 2'd3);
    s1_exec_unit = (s1_pipe == 2'd2) ? 2'd3 : 2'd1;
  end
endmodule
"""

    disp_golden = """module ss_issue_dispatch (
  input  logic        s0_valid,
  input  logic [1:0]  s0_pipe,
  input  logic        s0_writes_rd,
  input  logic [4:0]  s0_rd,
  input  logic        s0_illegal,
  input  logic        s1_valid,
  input  logic [1:0]  s1_pipe,
  input  logic [4:0]  s1_rs1,
  input  logic [4:0]  s1_rs2,
  input  logic        s1_uses_rs2,
  input  logic        s1_illegal,
  output logic        issue_s0,
  output logic        issue_s1,
  output logic        replay_s1,
  output logic [1:0]  s0_exec_unit,
  output logic [1:0]  s1_exec_unit
);
  logic raw_haz, struct_haz;
  always_comb begin
    issue_s0 = s0_valid && !s0_illegal;
    raw_haz  = s0_valid && !s0_illegal && s0_writes_rd && (s0_rd != 5'd0) &&
               ((s1_rs1 == s0_rd) || (s1_uses_rs2 && s1_rs2 == s0_rd));
    struct_haz = s0_valid && !s0_illegal && ((s0_pipe == 2'd1 && s1_pipe == 2'd1) || (s0_pipe == 2'd2 && s1_pipe == 2'd2));

    if (s1_valid && (s0_illegal || raw_haz || struct_haz)) begin
      issue_s1  = 1'b0;
      replay_s1 = 1'b1;
    end else begin
      issue_s1  = s1_valid && !s1_illegal;
      replay_s1 = 1'b0;
    end

    s0_exec_unit = (s0_pipe == 2'd0) ? 2'd0 : ((s0_pipe == 2'd1) ? 2'd2 : 2'd3);
    s1_exec_unit = (s1_pipe == 2'd0) ? 2'd1 : ((s1_pipe == 2'd1) ? 2'd2 : 2'd3);
  end
endmodule
"""

    lsu_buggy = """module ss_lsu_align (
  input  logic [31:0] addr,
  input  logic [1:0]  size,      // 0=LB, 1=LH, 2=LW
  input  logic [31:0] mem_word,
  output logic [31:0] load_data,
  output logic        misaligned_exc
);
  always_comb begin
    misaligned_exc = 1'b0;
    case (size)
      2'd0: load_data = {{24{mem_word[7]}}, mem_word[7:0]};
      2'd1: load_data = {{16{mem_word[15]}}, mem_word[15:0]};
      default: load_data = mem_word;
    endcase
  end
endmodule
"""

    lsu_golden = """module ss_lsu_align (
  input  logic [31:0] addr,
  input  logic [1:0]  size,
  input  logic [31:0] mem_word,
  output logic [31:0] load_data,
  output logic        misaligned_exc
);
  logic [7:0]  sel_byte;
  logic [15:0] sel_half;

  always_comb begin
    case (addr[1:0])
      2'd0: sel_byte = mem_word[7:0];
      2'd1: sel_byte = mem_word[15:8];
      2'd2: sel_byte = mem_word[23:16];
      default: sel_byte = mem_word[31:24];
    endcase
    sel_half = addr[1] ? mem_word[31:16] : mem_word[15:0];

    misaligned_exc = 1'b0;
    case (size)
      2'd0: load_data = {{24{sel_byte[7]}}, sel_byte};
      2'd1: begin
        misaligned_exc = addr[0];
        load_data = {{16{sel_half[15]}}, sel_half};
      end
      default: begin
        misaligned_exc = (addr[1:0] != 2'b00);
        load_data = mem_word;
      end
    endcase
  end
endmodule
"""

    top_sv = """module ss_dual_issue_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        s0_valid,
  input  logic [31:0] s0_inst,
  input  logic [31:0] s0_v1,
  input  logic [31:0] s0_v2,
  input  logic        s1_valid,
  input  logic [31:0] s1_inst,
  input  logic [31:0] s1_v1,
  input  logic [31:0] s1_v2,
  input  logic [31:0] lsu_mem_word,
  output logic        out_s0_valid,
  output logic [31:0] out_s0_res,
  output logic        out_s0_exc,
  output logic        out_s1_valid,
  output logic [31:0] out_s1_res,
  output logic        out_s1_exc,
  output logic        out_replay_s1
);
  logic [1:0] s0_pipe, s1_pipe, s0_sz, s1_sz, s0_u, s1_u;
  logic [3:0] s0_aop, s1_aop;
  logic       s0_wrd, s1_wrd, s0_u2, s1_u2, s0_ill, s1_ill;
  logic [4:0] s0_rd, s0_rs1, s0_rs2, s1_rd, s1_rs1, s1_rs2;
  logic       iss0, iss1, rep1;

  ss_decode_slot u_dec0 (
    .inst(s0_inst), .pipe_sel(s0_pipe), .alu_op(s0_aop), .lsu_size(s0_sz),
    .writes_rd(s0_wrd), .rd(s0_rd), .rs1(s0_rs1), .rs2(s0_rs2), .uses_rs2(s0_u2), .illegal_exc(s0_ill)
  );
  ss_decode_slot u_dec1 (
    .inst(s1_inst), .pipe_sel(s1_pipe), .alu_op(s1_aop), .lsu_size(s1_sz),
    .writes_rd(s1_wrd), .rd(s1_rd), .rs1(s1_rs1), .rs2(s1_rs2), .uses_rs2(s1_u2), .illegal_exc(s1_ill)
  );
  ss_issue_dispatch u_disp (
    .s0_valid(s0_valid), .s0_pipe(s0_pipe), .s0_writes_rd(s0_wrd), .s0_rd(s0_rd), .s0_illegal(s0_ill),
    .s1_valid(s1_valid), .s1_pipe(s1_pipe), .s1_rs1(s1_rs1), .s1_rs2(s1_rs2), .s1_uses_rs2(s1_u2), .s1_illegal(s1_ill),
    .issue_s0(iss0), .issue_s1(iss1), .replay_s1(rep1), .s0_exec_unit(s0_u), .s1_exec_unit(s1_u)
  );

  // Shared LSU instance
  logic        lsu_from_s1;
  logic [31:0] lsu_addr, lsu_data;
  logic [1:0]  lsu_size;
  logic        lsu_misalign;
  assign lsu_from_s1 = iss1 && (s1_u == 2'd3);
  assign lsu_addr = lsu_from_s1 ? (s1_v1 + {{20{s1_inst[31]}}, s1_inst[31:20]}) : (s0_v1 + {{20{s0_inst[31]}}, s0_inst[31:20]});
  assign lsu_size = lsu_from_s1 ? s1_sz : s0_sz;

  ss_lsu_align u_lsu (
    .addr(lsu_addr), .size(lsu_size), .mem_word(lsu_mem_word),
    .load_data(lsu_data), .misaligned_exc(lsu_misalign)
  );

  // Execution units: ALU0, ALU1, shared MUL
  function automatic logic [31:0] eval_alu(input logic [3:0] op, input logic [31:0] a, input logic [31:0] b);
    case (op)
      4'd0: eval_alu = a + b;
      4'd1: eval_alu = a - b;
      4'd2: eval_alu = a >> b[4:0];
      4'd3: eval_alu = $signed(a) >>> b[4:0];
      default: eval_alu = 32'd0;
    endcase
  endfunction

  logic [31:0] mul_a, mul_b, mul_p;
  assign mul_a = (iss1 && s1_u == 2'd2) ? s1_v1 : s0_v1;
  assign mul_b = (iss1 && s1_u == 2'd2) ? s1_v2 : s0_v2;
  assign mul_p = mul_a * mul_b;

  logic [31:0] r0_c, r1_c;
  logic        e0_c, e1_c;
  always_comb begin
    r0_c = (s0_u == 2'd2) ? mul_p : ((s0_u == 2'd3) ? lsu_data : eval_alu(s0_aop, s0_v1, s0_v2));
    r1_c = (s1_u == 2'd2) ? mul_p : ((s1_u == 2'd3) ? lsu_data : eval_alu(s1_aop, s1_v1, s1_v2));
    e0_c = s0_valid && (s0_ill || (iss0 && s0_u == 2'd3 && lsu_misalign));
    e1_c = s1_valid && !rep1 && (s1_ill || (iss1 && s1_u == 2'd3 && lsu_misalign));
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      out_s0_valid <= 0; out_s0_res <= 0; out_s0_exc <= 0;
      out_s1_valid <= 0; out_s1_res <= 0; out_s1_exc <= 0; out_replay_s1 <= 0;
    end else begin
      out_s0_valid <= iss0 && !e0_c;
      out_s0_res   <= r0_c;
      out_s0_exc   <= e0_c;
      out_s1_valid <= iss1 && !e1_c;
      out_s1_res   <= r1_c;
      out_s1_exc   <= e1_c;
      out_replay_s1 <= rep1;
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, s0_valid = 0, s1_valid = 0;
  logic [31:0] s0_inst = 0, s0_v1 = 0, s0_v2 = 0, s1_inst = 0, s1_v1 = 0, s1_v2 = 0, lsu_mem_word = 0;
  logic out_s0_valid, out_s0_exc, out_s1_valid, out_s1_exc, out_replay_s1;
  logic [31:0] out_s0_res, out_s1_res;
  ss_dual_issue_top dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Independent ADD x1,x2,x3 and SUB x4,x5,x6
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h003100b3; s0_v1 = 32'd10; s0_v2 = 32'd20;
    s1_valid = 1; s1_inst = 32'h40628233; s1_v1 = 32'd50; s1_v2 = 32'd12;
    @(posedge clk); #1;
    if (!out_s0_valid || out_s0_res !== 32'd30 || !out_s1_valid || out_s1_res !== 32'd38) begin
      $display("FAIL smoke s0=%0d s1=%0d", out_s0_res, out_s1_res); $finish;
    end
    $display("PASS smoke_superscalar");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_ss_misissue_epic;
  logic clk = 0, rst_n = 0, s0_valid = 0, s1_valid = 0;
  logic [31:0] s0_inst = 0, s0_v1 = 0, s0_v2 = 0, s1_inst = 0, s1_v1 = 0, s1_v2 = 0, lsu_mem_word = 0;
  logic out_s0_valid, out_s0_exc, out_s1_valid, out_s1_exc, out_replay_s1;
  logic [31:0] out_s0_res, out_s1_res;
  ss_dual_issue_top dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;

    // Case 1: Silent unconnected SRA on negative value (SRA x1, x2, x3: f7=0100000, f3=101)
    //   + Slot1 MUL x4, x5, x6 (tests Slot1 MUL mis-dispatch!)
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h403150b3; s0_v1 = 32'h8000_0000; s0_v2 = 32'd4; // exp = 32'hF800_0000
    s1_valid = 1; s1_inst = 32'h02628233; s1_v1 = 32'd7; s1_v2 = 32'd9;          // exp = 63
    @(posedge clk); #1;
    if (!out_s0_valid || out_s0_res !== 32'hF800_0000) begin $display("FAIL SRA got=%0h", out_s0_res); $finish; end
    if (!out_s1_valid || out_s1_res !== 32'd63) begin $display("FAIL s1_MUL got=%0d", out_s1_res); $finish; end

    // Case 2: Intra-bundle RAW hazard (s0 writes x5, s1 reads x5) -> MUST replay_s1=1, out_s1_valid=0!
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h003102b3; s0_v1 = 32'd4; s0_v2 = 32'd5; // ADD x5, x2, x3
    s1_valid = 1; s1_inst = 32'h00628333; s1_v1 = 32'd9; s1_v2 = 32'd1; // ADD x6, x5, x6
    @(posedge clk); #1;
    if (!out_s0_valid || out_s1_valid || !out_replay_s1) begin $display("FAIL RAW_haz s1v=%0b rep=%0b", out_s1_valid, out_replay_s1); $finish; end

    // Case 3: Dual-MUL structural hazard -> MUST replay_s1=1!
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h023100b3; s0_v1 = 32'd3; s0_v2 = 32'd4; // MUL x1, x2, x3
    s1_valid = 1; s1_inst = 32'h02730233; s1_v1 = 32'd5; s1_v2 = 32'd6; // MUL x4, x6, x7
    @(posedge clk); #1;
    if (!out_s0_valid || out_s0_res !== 32'd12 || out_s1_valid || !out_replay_s1) begin
      $display("FAIL struct_MUL s0=%0d s1v=%0b rep=%0b", out_s0_res, out_s1_valid, out_replay_s1); $finish;
    end

    // Case 4: LSU upper-halfword LH (addr=2, mem=0x8002_1234 -> sign-ext 0xFFFF_8002)
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h00211083; s0_v1 = 32'd0; lsu_mem_word = 32'h8002_1234; // LH x1, 2(x2)
    s1_valid = 0;
    @(posedge clk); #1;
    if (!out_s0_valid || out_s0_exc || out_s0_res !== 32'hFFFF_8002) begin
      $display("FAIL LH_hi got=%0h exc=%0b", out_s0_res, out_s0_exc); $finish;
    end

    // Case 5: Misaligned LW (addr=2) -> MUST raise out_s0_exc=1!
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'h00212083; s0_v1 = 32'd0; // LW x1, 2(x2)
    s1_valid = 0;
    @(posedge clk); #1;
    if (out_s0_valid || !out_s0_exc) begin $display("FAIL LW_misalign v=%0b exc=%0b", out_s0_valid, out_s0_exc); $finish; end

    // Case 6: Illegal opcode -> MUST raise out_s0_exc=1 & replay_s1=1!
    @(negedge clk);
    s0_valid = 1; s0_inst = 32'hDEAD_BEEF;
    s1_valid = 1; s1_inst = 32'h003100b3;
    @(posedge clk); #1;
    if (!out_s0_exc || out_s1_valid || !out_replay_s1) begin $display("FAIL illegal_op e0=%0b s1v=%0b rep=%0b", out_s0_exc, out_s1_valid, out_replay_s1); $finish; end

    $display("PASS ss_misissue_epic cases=6");
    $display("METRIC cases=6");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_silent_misissue_and_unconnected_op",
        "tier": "L4_epic",
        "category": "epic_superscalar_misissue",
        "course_alignment": "UW-Madison ECE 551/755 + Real Superscalar Experiences #6 & #7",
        "title": "2-Wide Superscalar Silent Unconnected Op, MUL Mis-Dispatch, RAW Stall & LSU Traps",
        "capability_axes": ["superscalar_dispatch", "unconnected_op", "raw_hazard", "lsu_alignment", "ppa_exponential"],
        "hint_level_1": "Audit funct7[5] decode + illegal opcode coverage in ss_decode_slot, slot1 MUL routing & RAW/structural replay in ss_issue_dispatch, and sub-word addr[1:0] extraction/alignment checks in ss_lsu_align.",
        "rtl_order": [
            "rtl/ss_decode_slot.sv",
            "rtl/ss_issue_dispatch.sv",
            "rtl/ss_lsu_align.sv",
            "rtl/ss_dual_issue_top.sv",
        ],
        "top_rtl_module": "ss_dual_issue_top",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_ss_misissue_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_ss_misissue_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=30000.0,
            synth_area_worst=62000.0,
            fmax_mhz_std=615.0,
            fmax_mhz_worst=360.0,
            power_mw_std=5.6,
            power_mw_worst=13.0,
            max_ff_limit=300,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/ss_decode_slot.sv": dec_buggy,
            "rtl/ss_issue_dispatch.sv": disp_buggy,
            "rtl/ss_lsu_align.sv": lsu_buggy,
            "rtl/ss_dual_issue_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/ss_decode_slot.sv": dec_golden,
            "rtl/ss_issue_dispatch.sv": disp_golden,
            "rtl/ss_lsu_align.sv": lsu_golden,
        },
    }


def get_tier4_epic_cpu_tasks() -> list[dict[str, Any]]:
    return [
        _task_epic_rv64imac(),
        _task_epic_rvv10(),
        _task_epic_ff_explosion(),
        _task_epic_fmax_and_resistor_wire(),
        _task_epic_silent_misissue(),
    ]
