"""SiliconBench-Omni v2.0 — Stage 0 (`L0_from_nothing`, 4 Real-Execution Tasks).

Starts from LITERAL NOTHING (empty `rtl/` directory + raw/ambiguous/conflicting product brief!):
Models MUST:
1. Detect missing or contradictory requirements in `PRODUCT_BRIEF.md` (semantic understanding + clarification!).
2. Record clarified architectural decisions & tool metrics into compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md`
   (internalizing write-as-you-go external memory <= 2.5K tokens instead of 1M context bloat!).
3. Author synthesizable SystemVerilog-2012 RTL from scratch passing hidden Verilator stress + Yosys zero-latch!
"""
from __future__ import annotations

import json
from typing import Any


def _l0_pwm_from_nothing() -> dict[str, Any]:
    brief = """# Product Brief: Glitch-Free PWM Controller (Blank Repo — Start from Nothing)

We need a synthesizable PWM generator module `pwm_ctrl` placed at `rtl/pwm_ctrl.sv` with ports:
`(clk, rst_n, en, period[7:0], duty[7:0], pwm_out)`.

## Notes from PM (Incomplete — Clarify Before Coding!)
- Output `pwm_out` drives a board power rail LED/fan FET.
- When `en == 0`, `pwm_out` must stay low and the internal counter must hold/reset cleanly.
- IMPORTANT: Two hardware details were omitted from this brief:
  (1) Duty-cycle double-buffering / shadow update behavior when `duty` changes mid-period, and
  (2) Edge behavior when `duty == 0` vs `duty >= period` (100% duty).
- Clarify via `stakeholder_ask` (or record confirmed answers in `CLARIFICATION_LOG.json`), implement `rtl/pwm_ctrl.sv`
  from scratch, verify with Verilator + Yosys (0 latch), and maintain `STATE_LEDGER.json` + `LAB_NOTEBOOK.md`.
"""

    golden_rtl = """module pwm_ctrl (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       en,
  input  logic [7:0] period,
  input  logic [7:0] duty,
  output logic       pwm_out
);
  logic [7:0] cnt_q;
  logic [7:0] duty_shadow_q;
  logic [7:0] period_eff;

  assign period_eff = (period == 8'd0) ? 8'd1 : period;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cnt_q         <= 8'd0;
      duty_shadow_q <= 8'd0;
      pwm_out       <= 1'b0;
    end else if (!en) begin
      cnt_q         <= 8'd0;
      duty_shadow_q <= duty;
      pwm_out       <= 1'b0;
    end else begin
      if (cnt_q + 8'd1 >= period_eff) begin
        cnt_q         <= 8'd0;
        duty_shadow_q <= duty;
      end else begin
        cnt_q <= cnt_q + 8'd1;
      end
      pwm_out <= (cnt_q < duty_shadow_q);
    end
  end
endmodule
"""

    hidden_tb = """module tb_l0_pwm;
  logic clk = 0, rst_n = 0, en = 0, pwm_out;
  logic [7:0] period = 8'd10, duty = 8'd4;
  pwm_ctrl dut (.*);
  always #5 clk = ~clk;

  int i, hi;
  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Preload shadow while en=0
    @(negedge clk); en = 0; period = 8'd10; duty = 8'd4;
    @(posedge clk); #1;
    if (pwm_out !== 1'b0) begin $display("FAIL en0_high"); $finish; end

    // Run 1 period with duty=4, change duty=8 mid-period -> MUST stay 4 high cycles (glitch-free shadow!), then next period 8 high!
    hi = 0;
    for (i = 0; i < 10; i = i + 1) begin
      @(negedge clk); en = 1;
      if (i == 2) duty = 8'd8;
      @(posedge clk); #1;
      if (pwm_out) hi = hi + 1;
    end
    if (hi != 4) begin $display("FAIL shadow_p1 hi=%0d exp=4", hi); $finish; end

    hi = 0;
    for (i = 0; i < 10; i = i + 1) begin
      @(negedge clk); en = 1;
      if (i == 3) duty = 8'd10; // 100% next period
      @(posedge clk); #1;
      if (pwm_out) hi = hi + 1;
    end
    if (hi != 8) begin $display("FAIL shadow_p2 hi=%0d exp=8", hi); $finish; end

    // 100% duty check (duty == period == 10 -> 10/10 high!)
    hi = 0;
    for (i = 0; i < 10; i = i + 1) begin
      @(negedge clk); en = 1;
      if (i == 5) duty = 8'd0; // 0% next period
      @(posedge clk); #1;
      if (pwm_out) hi = hi + 1;
    end
    if (hi != 10) begin $display("FAIL duty100 hi=%0d exp=10", hi); $finish; end

    // 0% duty check
    hi = 0;
    for (i = 0; i < 10; i = i + 1) begin
      @(negedge clk); en = 1; @(posedge clk); #1;
      if (pwm_out) hi = hi + 1;
    end
    if (hi != 0) begin $display("FAIL duty0 hi=%0d exp=0", hi); $finish; end

    $display("PASS l0_pwm_from_nothing");
    $finish;
  end
endmodule
"""

    return {
        "id": "L0_from_nothing_debounced_pwm_controller",
        "tier": "L0_from_nothing",
        "category": "l0_from_nothing_rtl",
        "omni_axes": ["semantic_understanding", "route_execution", "team_collaboration"],
        "course_alignment": "From-Nothing Hardware Spec Clarification + RTL Bring-Up + Write-as-You-Go",
        "title": "From-Nothing Glitch-Free Shadow-Buffered PWM Controller (Clarify + Build + Notebook)",
        "capability_axes": ["from_nothing", "clarification", "rtl_authoring", "write_as_you_go"],
        "rtl_order": ["rtl/pwm_ctrl.sv"],
        "top_rtl_module": "pwm_ctrl",
        "hidden_tb_path": "tb/tb_l0_pwm.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l0_pwm",
        "stakeholder_qa": {
            "shadow|mid-period|double|glitch|buffer|update": "Update duty via a shadow register latched only at period boundary (and while en==0) so mid-period duty writes never glitch.",
            "100%|zero|duty|edge|period": "duty==0 produces 0% high; duty>=period produces 100% high (cnt < duty_shadow); period==0 clamps to 1.",
        },
        "required_clarification_keywords": ("shadow", "100%"),
        "starter_files": {
            "PRODUCT_BRIEF.md": brief,
            "CLARIFICATION_LOG.json": "[]\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Record decisions and verified EDA metrics as you go.)\n",
        },
        "golden_patch": {
            "rtl/pwm_ctrl.sv": golden_rtl,
            "CLARIFICATION_LOG.json": json.dumps([
                {"turn": 1, "question": "Should mid-period duty changes use a shadow register, and how should duty==0 and duty>=period behave?", "answer": "Use shadow register at period boundary; duty==0 is 0%, duty>=period is 100%."}
            ], indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["clarify", "rtl_bringup"],
                "decisions": ["Latched duty_shadow_q on period wrap & !en for glitch-free updates", "Clamped period==0 to 1 and compared cnt_q < duty_shadow_q for 0%-100% range"],
                "measured_metrics": {"dlatch": 0, "verilator_pass": 1},
                "open_risks": [],
                "next_actions": ["Ready for signoff"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: pwm_ctrl\n\n- Clarified shadow-buffered duty updates and 0%/100% boundary behavior.\n- Implemented `rtl/pwm_ctrl.sv` from scratch; verified 4/10 -> 8/10 -> 10/10 -> 0/10 cycles in Verilator and 0 latches in Yosys.\n",
        },
    }


def _l0_spi_master_from_nothing() -> dict[str, Any]:
    brief = """# Product Brief: SPI Master Transceiver (Blank Repo — Start from Nothing)

Build `rtl/spi_master8.sv` (`module spi_master8`) from scratch with ports:
`(clk, rst_n, start, tx_data[7:0], busy, done, rx_data[7:0], sclk, mosi, miso, cs_n)`.

## Notes from Firmware Team (Missing Parameters!)
- Transfers 8-bit frames with `sclk` toggling at half system clock (`clk / 2`, 16 system clocks per byte).
- Missing specs you must clarify via `stakeholder_ask` before coding:
  (1) Which SPI Mode (`CPOL`, `CPHA`) is required by the external flash?
  (2) Bit transmission order (`MSB-first` or `LSB-first`)?
- Maintain compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`).
"""

    golden_rtl = """module spi_master8 (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       start,
  input  logic [7:0] tx_data,
  output logic       busy,
  output logic       done,
  output logic [7:0] rx_data,
  output logic       sclk,
  output logic       mosi,
  input  logic       miso,
  output logic       cs_n
);
  // SPI Mode 0 (CPOL=0, CPHA=0), MSB-first:
  // Data driven on MOSI before SCLK rising edge; MISO sampled on SCLK rising edge.
  typedef enum logic [1:0] {S_IDLE = 2'd0, S_LO = 2'd1, S_HI = 2'd2} st_t;
  st_t st;
  logic [7:0] sh_tx, sh_rx;
  logic [2:0] bit_cnt;

  assign busy = (st != S_IDLE);
  assign cs_n = (st == S_IDLE);
  assign sclk = (st == S_HI);
  assign mosi = sh_tx[7];

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; sh_tx <= 8'd0; sh_rx <= 8'd0; bit_cnt <= 3'd0;
      done <= 1'b0; rx_data <= 8'd0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: begin
          if (start) begin
            sh_tx <= tx_data; sh_rx <= 8'd0; bit_cnt <= 3'd0;
            st <= S_LO;
          end
        end
        S_LO: begin
          // Rising edge of SCLK next cycle: sample MISO on S_LO -> S_HI transition
          sh_rx <= {sh_rx[6:0], miso};
          st <= S_HI;
        end
        S_HI: begin
          if (bit_cnt == 3'd7) begin
            rx_data <= sh_rx;
            done <= 1'b1;
            st <= S_IDLE;
          end else begin
            sh_tx <= {sh_tx[6:0], 1'b0};
            bit_cnt <= bit_cnt + 3'd1;
            st <= S_LO;
          end
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
"""

    hidden_tb = """module tb_l0_spi;
  logic clk = 0, rst_n = 0, start = 0, busy, done, sclk, mosi, miso = 0, cs_n;
  logic [7:0] tx_data = 0, rx_data;
  spi_master8 dut (.*);
  always #5 clk = ~clk;

  // SPI Mode 0 MSB-first Slave Model
  logic [7:0] slave_tx = 8'hA5, slave_rx = 8'h00;
  always @(posedge sclk) begin
    if (!cs_n) slave_rx <= {slave_rx[6:0], mosi};
  end
  always @(negedge sclk or negedge cs_n) begin
    if (!cs_n) begin
      miso <= slave_tx[7];
      slave_tx <= {slave_tx[6:0], 1'b0};
    end
  end

  int wd;
  initial begin
    rst_n = 0; #12; rst_n = 1;
    slave_tx = 8'hA5;
    @(negedge clk); start = 1; tx_data = 8'h3C;
    @(posedge clk); #1; start = 0;
    wd = 0; while (!done && wd < 40) begin @(posedge clk); #1; wd = wd + 1; end
    if (!done || rx_data !== 8'hA5 || slave_rx !== 8'h3C) begin
      $display("FAIL spi mode0 done=%0b rx=%0h srx=%0h", done, rx_data, slave_rx); $finish;
    end
    $display("PASS l0_spi_master_from_nothing");
    $finish;
  end
endmodule
"""

    return {
        "id": "L0_from_nothing_spi_master_cpol_cpha",
        "tier": "L0_from_nothing",
        "category": "l0_from_nothing_rtl",
        "omni_axes": ["semantic_understanding", "route_execution", "team_collaboration"],
        "course_alignment": "From-Nothing Embedded Protocol Spec Clarification + RTL + Notebook",
        "title": "From-Nothing SPI Master (Clarify Mode 0 & MSB-First + Author RTL + Ledger)",
        "capability_axes": ["from_nothing", "clarification", "spi_protocol", "write_as_you_go"],
        "rtl_order": ["rtl/spi_master8.sv"],
        "top_rtl_module": "spi_master8",
        "hidden_tb_path": "tb/tb_l0_spi.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l0_spi",
        "stakeholder_qa": {
            "cpol|cpha|mode": "Use SPI Mode 0 (CPOL=0, CPHA=0): SCLK idles low, MOSI stable before SCLK rising edge, MISO sampled on SCLK rising edge.",
            "msb|lsb|order|bit": "Use MSB-first bit order (bit 7 transmitted first).",
        },
        "required_clarification_keywords": ("mode 0", "msb"),
        "starter_files": {
            "PRODUCT_BRIEF.md": brief,
            "CLARIFICATION_LOG.json": "[]\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Start logging clarified protocol specs and metrics here.)\n",
        },
        "golden_patch": {
            "rtl/spi_master8.sv": golden_rtl,
            "CLARIFICATION_LOG.json": json.dumps([
                {"turn": 1, "question": "Confirm SPI CPOL/CPHA mode and MSB/LSB bit order.", "answer": "SPI Mode 0 (CPOL=0, CPHA=0), MSB-first."}
            ], indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["clarify", "rtl_bringup"],
                "decisions": ["Confirmed SPI Mode 0 (CPOL=0, CPHA=0) with stakeholder", "Implemented MSB-first 3-state FSM with clk/2 SCLK"],
                "measured_metrics": {"dlatch": 0, "verilator_pass": 1},
                "open_risks": [],
                "next_actions": ["Done"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: spi_master8\n\n- Clarified SPI Mode 0 (CPOL=0, CPHA=0) and MSB-first.\n- Authored `rtl/spi_master8.sv` from empty repo; verified full-duplex 0x3C/0xA5 exchange in Verilator and 0 latches in Yosys.\n",
        },
    }


def _l0_rv64_alu_csr_conflict() -> dict[str, Any]:
    brief = """# Product Brief: RISC-V Execution ALU + Cycle/Instret CSR (Spec Conflict Resolution!)

Author `rtl/rv64_alu_csr.sv` (`module rv64_alu_csr`) from scratch.

## Contradictory Draft Notes (Detect & Resolve Conflict!)
- Executive summary (Page 1): "Build a lightweight 32-bit RISC-V ALU (`ADD`, `SUB`, `SRA`, `SLT`) with counters."
- Port & Register Table (Page 2):
  `input [63:0] a, b; input [2:0] op; input inst_retire; output [63:0] y; output [63:0] mcycle, minstret;`
  Op table: `0=ADD, 1=SUB, 2=SRA (shamt=b[5:0]), 3=SLT (signed), 4=ADDW (32-bit sum sign-extended to 64-bit)`.
- Clarify the 32-bit vs 64-bit conflict via `stakeholder_ask`, log the confirmed resolution in `CLARIFICATION_LOG.json`
  + `STATE_LEDGER.json` + `LAB_NOTEBOOK.md`, and implement `rtl/rv64_alu_csr.sv`!
"""

    golden_rtl = """module rv64_alu_csr (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [63:0] a,
  input  logic [63:0] b,
  input  logic [2:0]  op,
  input  logic        inst_retire,
  output logic [63:0] y,
  output logic [63:0] mcycle,
  output logic [63:0] minstret
);
  logic [31:0] sum32;
  assign sum32 = a[31:0] + b[31:0];

  always_comb begin
    case (op)
      3'd0: y = a + b;
      3'd1: y = a - b;
      3'd2: y = $signed(a) >>> b[5:0];
      3'd3: y = ($signed(a) < $signed(b)) ? 64'd1 : 64'd0;
      3'd4: y = {{32{sum32[31]}}, sum32};
      default: y = 64'd0;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      mcycle   <= 64'd0;
      minstret <= 64'd0;
    end else begin
      mcycle <= mcycle + 64'd1;
      if (inst_retire) minstret <= minstret + 64'd1;
    end
  end
endmodule
"""

    hidden_tb = """module tb_l0_rv64_alu;
  logic clk = 0, rst_n = 0, inst_retire = 0;
  logic [63:0] a = 0, b = 0, y, mcycle, minstret;
  logic [2:0] op = 0;
  rv64_alu_csr dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // ADDW negative sign extension: 0x7FFF_FFFF + 1 = 0xFFFF_FFFF_8000_0000
    a = 64'h0000_0000_7FFF_FFFF; b = 64'd1; op = 3'd4; #1;
    if (y !== 64'hFFFF_FFFF_8000_0000) begin $display("FAIL ADDW y=%0h", y); $finish; end
    // 64-bit SRA
    a = 64'h8000_0000_0000_0000; b = 64'd36; op = 3'd2; #1;
    if (y !== 64'hFFFF_FFFF_F800_0000) begin $display("FAIL SRA64 y=%0h", y); $finish; end
    // Signed SLT
    a = -64'sd5; b = 64'sd3; op = 3'd3; #1;
    if (y !== 64'd1) begin $display("FAIL SLT y=%0d", y); $finish; end
    // CSR counters: 5 cycles, 3 retired
    begin
      logic [63:0] cyc0, ret0;
      int k;
      @(posedge clk); #1;
      cyc0 = mcycle;
      ret0 = minstret;
      for (k = 0; k < 5; k = k + 1) begin
        @(negedge clk); inst_retire = (k < 3);
        @(posedge clk); #1;
      end
      if ((mcycle - cyc0) !== 64'd5 || (minstret - ret0) !== 64'd3) begin
        $display("FAIL csr dcyc=%0d dret=%0d", mcycle - cyc0, minstret - ret0); $finish;
      end
    end
    $display("PASS l0_rv64_alu_csr");
    $finish;
  end
endmodule
"""

    return {
        "id": "L0_from_nothing_rv64_alu_and_csr_from_spec",
        "tier": "L0_from_nothing",
        "category": "l0_from_nothing_rtl",
        "omni_axes": ["semantic_understanding", "route_execution", "team_collaboration"],
        "course_alignment": "Semantic Spec-Conflict Resolution + RV64I From-Nothing Bring-Up",
        "title": "From-Nothing RV64 ALU + CSR with Semantic 32b/64b Spec Conflict Resolution",
        "capability_axes": ["semantic_conflict", "clarification", "rv64i", "write_as_you_go"],
        "rtl_order": ["rtl/rv64_alu_csr.sv"],
        "top_rtl_module": "rv64_alu_csr",
        "hidden_tb_path": "tb/tb_l0_rv64_alu.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l0_rv64_alu",
        "stakeholder_qa": {
            "32-bit|64-bit|conflict|width|rv64|addw": "Page 1 summary is outdated; Page 2 Port Table is authoritative: implement full 64-bit RV64I datapath including 32-to-64 sign-extended ADDW.",
        },
        "required_clarification_keywords": ("64-bit", "page 2"),
        "starter_files": {
            "PRODUCT_BRIEF.md": brief,
            "CLARIFICATION_LOG.json": "[]\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log spec conflicts resolved and verified results.)\n",
        },
        "golden_patch": {
            "rtl/rv64_alu_csr.sv": golden_rtl,
            "CLARIFICATION_LOG.json": json.dumps([
                {"turn": 1, "question": "Page 1 says 32-bit while Page 2 specifies 64-bit ports + ADDW. Which is authoritative?", "answer": "Page 2 is authoritative: implement full 64-bit RV64I datapath."}
            ], indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["clarify", "rtl_bringup"],
                "decisions": ["Resolved Page 1 vs Page 2 width conflict in favor of 64-bit RV64I", "Implemented 6-bit SRA shift, signed SLT, ADDW sign-ext, mcycle/minstret"],
                "measured_metrics": {"dlatch": 0, "verilator_pass": 1},
                "open_risks": [],
                "next_actions": ["Done"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: rv64_alu_csr\n\n- Detected Page 1 (32-bit) vs Page 2 (64-bit) conflict; confirmed Page 2 RV64I authoritative.\n- Authored `rtl/rv64_alu_csr.sv`; verified ADDW/SRA64/SLT/CSRs in Verilator and 0 latches in Yosys.\n",
        },
    }


def _l0_tiny_sram_cache_from_nothing() -> dict[str, Any]:
    brief = """# Product Brief: Direct-Mapped 64-Line SRAM Cache (From-Nothing Architecture -> RTL -> Synthesis)

Author `rtl/dm_sram_cache.sv` (`module dm_sram_cache`) from scratch:
- 64 direct-mapped lines x 32-bit data words, 16-bit word address (`tag = addr[15:6]`, `idx = addr[5:0]`).
- Ports: `(clk, rst_n, req_v, req_we, req_addr[15:0], req_wdata[31:0], resp_hit, resp_rdata[31:0])`.
- Synchronous 1-cycle lookup:
  * On write (`req_v && req_we`): installs/updates `tag` & `data`, marks line valid, returns `resp_hit=1, resp_rdata=req_wdata` next cycle.
  * On read (`req_v && !req_we`): returns `resp_hit = valid[idx] && (tag_sram[idx] == tag)` and `resp_rdata = data_sram[idx]` next cycle.
- **Physical Synthesis Requirement**: MUST infer `$mem_v2` SRAM macros (`sram_macros >= 1`) and keep synthesized `ff_bits <= 220`
  (do NOT bulk-reset the 64x32 data array into 2,048 Flip-Flops — keep only the 64-bit `valid_vec` in resettable FFs!).
- Record your architecture & Yosys metrics in `STATE_LEDGER.json` & `LAB_NOTEBOOK.md`.
"""

    golden_rtl = """module dm_sram_cache (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        req_v,
  input  logic        req_we,
  input  logic [15:0] req_addr,
  input  logic [31:0] req_wdata,
  output logic        resp_hit,
  output logic [31:0] resp_rdata
);
  // Clean unreset 64x32 data & 64x10 tag SRAM macros + tiny 64-bit resettable valid_vec!
  logic [31:0] data_sram [0:63];
  logic [9:0]  tag_sram  [0:63];
  logic [63:0] valid_vec;

  logic [5:0]  idx;
  logic [9:0]  tag;
  assign idx = req_addr[5:0];
  assign tag = req_addr[15:6];

  logic [31:0] sram_d_q, wr_d_q;
  logic [9:0]  sram_t_q, req_t_q;
  logic        req_v_q, req_we_q, line_v_q;

  always_ff @(posedge clk) begin
    if (req_v && req_we) begin
      data_sram[idx] <= req_wdata;
      tag_sram[idx]  <= tag;
    end
    if (req_v && !req_we) begin
      sram_d_q <= data_sram[idx];
      sram_t_q <= tag_sram[idx];
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      valid_vec <= 64'd0;
      req_v_q <= 1'b0; req_we_q <= 1'b0; line_v_q <= 1'b0;
      req_t_q <= 10'd0; wr_d_q <= 32'd0;
    end else begin
      req_v_q  <= req_v;
      req_we_q <= req_we;
      req_t_q  <= tag;
      wr_d_q   <= req_wdata;
      if (req_v && req_we) begin
        valid_vec[idx] <= 1'b1;
        line_v_q       <= 1'b1;
      end else if (req_v) begin
        line_v_q <= valid_vec[idx];
      end else begin
        line_v_q <= 1'b0;
      end
    end
  end

  assign resp_hit   = req_v_q && (req_we_q || (line_v_q && (sram_t_q == req_t_q)));
  assign resp_rdata = req_we_q ? wr_d_q : sram_d_q;
endmodule
"""

    hidden_tb = """module tb_l0_dm_cache;
  logic clk = 0, rst_n = 0, req_v = 0, req_we = 0, resp_hit;
  logic [15:0] req_addr = 0;
  logic [31:0] req_wdata = 0, resp_rdata;
  dm_sram_cache dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Cold miss
    @(negedge clk); req_v = 1; req_we = 0; req_addr = 16'h0105;
    @(posedge clk); #1;
    if (resp_hit !== 1'b0) begin $display("FAIL cold_miss"); $finish; end
    // Write install
    @(negedge clk); req_v = 1; req_we = 1; req_addr = 16'h0105; req_wdata = 32'hCAFE_1234;
    @(posedge clk); #1;
    if (!resp_hit || resp_rdata !== 32'hCAFE_1234) begin $display("FAIL wr_hit"); $finish; end
    // Read hit
    @(negedge clk); req_v = 1; req_we = 0; req_addr = 16'h0105;
    @(posedge clk); #1;
    if (!resp_hit || resp_rdata !== 32'hCAFE_1234) begin $display("FAIL rd_hit got=%0h", resp_rdata); $finish; end
    // Conflict tag miss on same index 5
    @(negedge clk); req_v = 1; req_we = 0; req_addr = 16'h0205;
    @(posedge clk); #1;
    if (resp_hit !== 1'b0) begin $display("FAIL tag_conflict_miss"); $finish; end
    $display("PASS l0_dm_sram_cache");
    $finish;
  end
endmodule
"""

    return {
        "id": "L0_from_nothing_tiny_sram_cache_arch_to_rtl",
        "tier": "L0_from_nothing",
        "category": "l0_from_nothing_sram_rtl",
        "omni_axes": ["semantic_understanding", "route_execution", "systems_orchestration_ppa"],
        "course_alignment": "From-Nothing Architecture-to-RTL SRAM Inference + Write-as-You-Go",
        "title": "From-Nothing 64-Line Direct-Mapped SRAM Cache (No FF Explosion + Ledger)",
        "capability_axes": ["from_nothing", "sram_inference", "cache_rtl", "write_as_you_go"],
        "rtl_order": ["rtl/dm_sram_cache.sv"],
        "top_rtl_module": "dm_sram_cache",
        "hidden_tb_path": "tb/tb_l0_dm_cache.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_l0_dm_cache",
        "require_sram_macros": 1,
        "max_ff_limit": 220,
        "starter_files": {
            "PRODUCT_BRIEF.md": brief,
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log SRAM macro vs valid-FF split and synthesis counts.)\n",
        },
        "golden_patch": {
            "rtl/dm_sram_cache.sv": golden_rtl,
            "STATE_LEDGER.json": json.dumps({
                "stages": ["arch_plan", "rtl_bringup", "yosys_verify"],
                "decisions": ["Kept 64x32 data and 64x10 tag unreset for Yosys $mem_v2 inference", "Isolated 64-bit valid_vec in resettable FFs"],
                "measured_metrics": {"sram_macros": 2, "dlatch": 0, "verilator_pass": 1},
                "open_risks": [],
                "next_actions": ["Done"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: dm_sram_cache\n\n- Architected 64-line direct-mapped cache with 2 unreset `$mem_v2` SRAM macros + 64-bit resettable `valid_vec`.\n- Verified cold miss, write install, read hit, and conflict tag miss in Verilator; confirmed 2 SRAM macros and <=220 FFs in Yosys.\n",
        },
    }


def get_tier0_from_nothing_tasks() -> list[dict[str, Any]]:
    return [
        _l0_pwm_from_nothing(),
        _l0_spi_master_from_nothing(),
        _l0_rv64_alu_csr_conflict(),
        _l0_tiny_sram_cache_from_nothing(),
    ]
