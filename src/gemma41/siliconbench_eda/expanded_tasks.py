"""Expanded 32-Task Additions for `SiliconBench-EDA v1.0` (bringing total to 48 real-execution tasks):
- +14 `L1_foundation` (Total L1 = 20: simple->intermediate RTL + ECE 555 OAI22/AOI211 + 4 Arch-to-RTL blocks)
- +13 `L2_advanced` (Total L2 = 20: +2 multi-file bug hunts, +2 5-mutant verification suites, +9 ECE 755/MIT/Arch/PnR)
- +5 `L3_long_horizon` (Total L3 = 8: 5 additional full-chip multi-file multi-gate silicon projects)

Every single RTL module, mutant, and hidden stress testbench is verified on live `Verilator 5.054`.
"""
from __future__ import annotations

import json
import math
from typing import Any

from gemma41.chip_arch_accelerator_rsi import (
    ParametricChipArchTaskGenerator,
    _build_arch_rtl_microblock,
)
from gemma41.chip_layout_multimodal_rsi import ParametricChipLayoutTaskGenerator
from gemma41.siliconbench_eda.tier1_foundation import (
    _task_l1_secded_ecc,
    _task_l1_skid_buffer,
)
from gemma41.siliconbench_eda.tier2_advanced import (
    _task_l2_bug_axi4lite,
    _task_l2_bug_ooo_rat_freelist,
    _task_l2_bug_snooping_msi,
)
from gemma41.siliconbench_eda.tier3_long_horizon import (
    _proj_l3_systolic_ai_accelerator,
    _proj_l3_wormhole_mesh_noc,
)


# ===========================================================================
# PART A: +14 L1_foundation Tasks (Simple -> Intermediate Hardware Spectrum)
# ===========================================================================

def _l1_gray_codec() -> dict[str, Any]:
    spec = (
        "# L1_entry_gray_bin_codec — Parameterized 16-Bit Binary <-> Gray Converter\n"
        "Implement `rtl/gray_bin_codec16.sv` with combinational module `gray_bin_codec16`:\n"
        "- Ports: `input logic [15:0] bin_in`, `output logic [15:0] gray_out`, "
        "`input logic [15:0] gray_in`, `output logic [15:0] bin_out`.\n"
        "- `gray_out = bin_in ^ (bin_in >> 1)`, and `bin_out[i] = ^gray_in[15:i]` (prefix XOR decode)."
    )
    starter = (
        "module gray_bin_codec16 (\n"
        "    input  logic [15:0] bin_in,\n    output logic [15:0] gray_out,\n"
        "    input  logic [15:0] gray_in,\n    output logic [15:0] bin_out\n);\n"
        "    assign gray_out = bin_in; assign bin_out = gray_in;\nendmodule\n"
    )
    golden = (
        "module gray_bin_codec16 (\n"
        "    input  logic [15:0] bin_in,\n    output logic [15:0] gray_out,\n"
        "    input  logic [15:0] gray_in,\n    output logic [15:0] bin_out\n);\n"
        "    assign gray_out = bin_in ^ (bin_in >> 1);\n"
        "    always_comb begin\n"
        "        bin_out[15] = gray_in[15];\n"
        "        for (int i = 14; i >= 0; i--)\n"
        "            bin_out[i] = bin_out[i+1] ^ gray_in[i];\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_gray_hidden;\n"
        "    logic [15:0] bi, go, gi, bo;\n"
        "    gray_bin_codec16 dut(.bin_in(bi), .gray_out(go), .gray_in(gi), .bin_out(bo));\n"
        "    initial begin\n"
        "        for (int v = 0; v < 512; v++) begin\n"
        "            bi = 16'(v * 127 + 3); #1;\n"
        "            gi = go; #1;\n"
        "            if (bo !== bi) begin $display(\"FAIL roundtrip %h -> %h -> %h\", bi, go, bo); $finish; end\n"
        "            if (v > 0) begin\n"
        "                logic [15:0] g0, g1;\n"
        "                bi = 16'(v - 1); #1; g0 = go;\n"
        "                bi = 16'(v);     #1; g1 = go;\n"
        "                if ($countones(g0 ^ g1) !== 1) begin $display(\"FAIL hamming_dist v=%0d\", v); $finish; end\n"
        "            end\n"
        "        end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_gray_bin_codec",
        "tier": "L1_foundation",
        "category": "rtl_combinational_entry",
        "course_alignment": "UW-Madison ECE 352 / 555",
        "title": "16-Bit Binary <-> Gray Code Encoder & Prefix-XOR Decoder",
        "capability_axes": ["rtl_fundamentals"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/gray_bin_codec16.sv": starter},
        "golden_patch": {"rtl/gray_bin_codec16.sv": golden},
        "rtl_order": ["rtl/gray_bin_codec16.sv"],
        "hidden_tb_path": "tb/tb_gray_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_gray_hidden",
    }


def _l1_barrel_shifter() -> dict[str, Any]:
    spec = (
        "# L1_entry_barrel_shifter32 — 32-Bit Multi-Mode Barrel Shifter (SLL/SRL/SRA/ROR)\n"
        "Implement `rtl/barrel_shifter32.sv` module `barrel_shifter32`:\n"
        "- Ports: `input logic [31:0] data_in`, `input logic [4:0] shamt`, `input logic [1:0] mode`, `output logic [31:0] data_out`.\n"
        "- Modes: `2'b00`=SLL, `2'b01`=SRL, `2'b10`=SRA (arithmetic sign-extending right shift), `2'b11`=ROR (rotate right)."
    )
    starter = (
        "module barrel_shifter32 (\n"
        "    input  logic [31:0] data_in,\n    input  logic [4:0]  shamt,\n"
        "    input  logic [1:0]  mode,\n    output logic [31:0] data_out\n);\n"
        "    assign data_out = data_in;\nendmodule\n"
    )
    golden = (
        "module barrel_shifter32 (\n"
        "    input  logic [31:0] data_in,\n    input  logic [4:0]  shamt,\n"
        "    input  logic [1:0]  mode,\n    output logic [31:0] data_out\n);\n"
        "    logic [63:0] rot_dbl;\n"
        "    assign rot_dbl = {data_in, data_in};\n"
        "    always_comb begin\n"
        "        unique case (mode)\n"
        "            2'b00: data_out = data_in << shamt;\n"
        "            2'b01: data_out = data_in >> shamt;\n"
        "            2'b10: data_out = $unsigned($signed(data_in) >>> shamt);\n"
        "            2'b11: data_out = rot_dbl[shamt +: 32];\n"
        "        endcase\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_barrel_hidden;\n"
        "    logic [31:0] d, y; logic [4:0] sh; logic [1:0] m;\n"
        "    barrel_shifter32 dut(.data_in(d), .shamt(sh), .mode(m), .data_out(y));\n"
        "    initial begin\n"
        "        d = 32'h8000_00F1; sh = 5'd4;\n"
        "        m = 2'b00; #1; if (y !== 32'h0000_0F10) begin $display(\"FAIL sll\"); $finish; end\n"
        "        m = 2'b01; #1; if (y !== 32'h0800_000F) begin $display(\"FAIL srl\"); $finish; end\n"
        "        m = 2'b10; #1; if (y !== 32'hF800_000F) begin $display(\"FAIL sra got=%h\", y); $finish; end\n"
        "        m = 2'b11; #1; if (y !== 32'h1800_000F) begin $display(\"FAIL ror got=%h\", y); $finish; end\n"
        "        sh = 5'd0; m = 2'b11; #1; if (y !== d) begin $display(\"FAIL ror0\"); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_barrel_shifter32",
        "tier": "L1_foundation",
        "category": "rtl_combinational_entry",
        "course_alignment": "UW-Madison ECE 552 / MIT 6.1910",
        "title": "32-Bit Multi-Mode Barrel Shifter (SLL/SRL/SRA/ROR)",
        "capability_axes": ["rtl_fundamentals", "vlsi_arithmetic"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/barrel_shifter32.sv": starter},
        "golden_patch": {"rtl/barrel_shifter32.sv": golden},
        "rtl_order": ["rtl/barrel_shifter32.sv"],
        "hidden_tb_path": "tb/tb_barrel_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_barrel_hidden",
    }


def _l1_lzc32() -> dict[str, Any]:
    spec = (
        "# L1_entry_lzc32 — 32-Bit Leading-Zero Counter (for FP Normalization)\n"
        "Implement `rtl/lzc32.sv` module `lzc32`:\n"
        "- Ports: `input logic [31:0] din`, `output logic [5:0] lzc` (`0..32`), `output logic all_zero`.\n"
        "- Count consecutive leading zeros from MSB `din[31]` down to LSB `din[0]`; if `din == 0`, `lzc = 6'd32` and `all_zero = 1`."
    )
    starter = (
        "module lzc32 (\n    input logic [31:0] din,\n    output logic [5:0] lzc,\n    output logic all_zero\n);\n"
        "    assign lzc = 6'd0; assign all_zero = 1'b0;\nendmodule\n"
    )
    golden = (
        "module lzc32 (\n    input logic [31:0] din,\n    output logic [5:0] lzc,\n    output logic all_zero\n);\n"
        "    always_comb begin\n"
        "        all_zero = (din == 32'd0);\n"
        "        lzc      = 6'd32;\n"
        "        for (int i = 31; i >= 0; i--) begin\n"
        "            if (din[i] && lzc == 6'd32)\n"
        "                lzc = 6'(31 - i);\n"
        "        end\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_lzc_hidden;\n"
        "    logic [31:0] din; logic [5:0] lzc; logic az;\n"
        "    lzc32 dut(.din(din), .lzc(lzc), .all_zero(az));\n"
        "    initial begin\n"
        "        din = 32'd0; #1; if (lzc !== 6'd32 || !az) begin $display(\"FAIL zero\"); $finish; end\n"
        "        for (int b = 0; b < 32; b++) begin\n"
        "            din = (32'd1 << b) | ((b > 2) ? 32'd3 : 32'd0); #1;\n"
        "            if (lzc !== 6'(31 - b) || az !== 1'b0) begin $display(\"FAIL bit %0d got=%0d\", b, lzc); $finish; end\n"
        "        end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_lzc32",
        "tier": "L1_foundation",
        "category": "rtl_combinational_entry",
        "course_alignment": "UW-Madison ECE 555 / Berkeley CS152",
        "title": "32-Bit Floating-Point Normalization Leading-Zero Counter",
        "capability_axes": ["rtl_fundamentals", "vlsi_arithmetic"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/lzc32.sv": starter},
        "golden_patch": {"rtl/lzc32.sv": golden},
        "rtl_order": ["rtl/lzc32.sv"],
        "hidden_tb_path": "tb/tb_lzc_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_lzc_hidden",
    }


def _l1_sync_fifo_thresh() -> dict[str, Any]:
    spec = (
        "# L1_entry_sync_fifo_fwft8 — Depth-8 FWFT Synchronous FIFO with Almost-Full/Almost-Empty\n"
        "Implement `rtl/sync_fifo_fwft8.sv` module `sync_fifo_fwft8` (`WIDTH=16, DEPTH=8`):\n"
        "- Ports: `clk, rst_n, push, pop, din [15:0], dout [15:0], full, empty, almost_full, almost_empty, count [3:0]`.\n"
        "- `almost_full = (count >= 4'd6)`, `almost_empty = (count <= 4'd2)`, simultaneous `push && pop` keeps `count` unchanged and succeeds even when `full`!"
    )
    starter = (
        "module sync_fifo_fwft8 (\n"
        "    input logic clk, input logic rst_n, input logic push, input logic pop,\n"
        "    input logic [15:0] din, output logic [15:0] dout,\n"
        "    output logic full, output logic empty, output logic almost_full,\n"
        "    output logic almost_empty, output logic [3:0] count\n);\n"
        "    assign dout = 16'd0; assign full = 0; assign empty = 1; assign almost_full = 0; assign almost_empty = 1; assign count = 0;\nendmodule\n"
    )
    golden = (
        "module sync_fifo_fwft8 (\n"
        "    input logic clk, input logic rst_n, input logic push, input logic pop,\n"
        "    input logic [15:0] din, output logic [15:0] dout,\n"
        "    output logic full, output logic empty, output logic almost_full,\n"
        "    output logic almost_empty, output logic [3:0] count\n);\n"
        "    logic [15:0] mem [0:7];\n"
        "    logic [3:0] wr_q, rd_q;\n"
        "    logic do_push, do_pop;\n"
        "    assign count        = wr_q - rd_q;\n"
        "    assign empty        = (count == 4'd0);\n"
        "    assign full         = (count == 4'd8);\n"
        "    assign almost_full  = (count >= 4'd6);\n"
        "    assign almost_empty = (count <= 4'd2);\n"
        "    assign dout         = mem[rd_q[2:0]];\n"
        "    assign do_pop       = pop && !empty;\n"
        "    assign do_push      = push && (!full || do_pop);\n"
        "    always_ff @(posedge clk or negedge rst_n) begin\n"
        "        if (!rst_n) begin\n"
        "            wr_q <= 4'd0; rd_q <= 4'd0;\n"
        "        end else begin\n"
        "            if (do_push) begin mem[wr_q[2:0]] <= din; wr_q <= wr_q + 4'd1; end\n"
        "            if (do_pop)  begin rd_q <= rd_q + 4'd1; end\n"
        "        end\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_sfifo8_hidden;\n"
        "    logic clk = 0, rst_n = 0, push = 0, pop = 0, full, empty, af, ae;\n"
        "    logic [15:0] din = 0, dout; logic [3:0] cnt;\n"
        "    sync_fifo_fwft8 dut(.clk(clk), .rst_n(rst_n), .push(push), .pop(pop), .din(din), .dout(dout), .full(full), .empty(empty), .almost_full(af), .almost_empty(ae), .count(cnt));\n"
        "    always #5 clk = ~clk;\n"
        "    initial begin\n"
        "        @(negedge clk); rst_n = 1;\n"
        "        for (int i = 0; i < 8; i++) begin\n"
        "            @(negedge clk); push = 1; din = 16'(100 + i); @(posedge clk);\n"
        "        end\n"
        "        @(negedge clk); push = 0; #1;\n"
        "        if (!full || !af || cnt !== 4'd8 || dout !== 16'd100) begin $display(\"FAIL full_chk\"); $finish; end\n"
        "        // Simultaneous push & pop when full!\n"
        "        @(negedge clk); push = 1; pop = 1; din = 16'd108; @(posedge clk);\n"
        "        @(negedge clk); push = 0; pop = 0; #1;\n"
        "        if (!full || cnt !== 4'd8 || dout !== 16'd101) begin $display(\"FAIL sim_push_pop got=%0d\", dout); $finish; end\n"
        "        for (int i = 1; i <= 8; i++) begin\n"
        "            @(negedge clk); #1;\n"
        "            if (dout !== 16'(100 + i)) begin $display(\"FAIL drain %0d\", i); $finish; end\n"
        "            pop = 1; @(posedge clk);\n"
        "        end\n"
        "        @(negedge clk); pop = 0; #1;\n"
        "        if (!empty || !ae || cnt !== 4'd0) begin $display(\"FAIL empty_chk\"); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_sync_fifo_fwft8",
        "tier": "L1_foundation",
        "category": "rtl_sequential_entry",
        "course_alignment": "UW-Madison ECE 552 / MIT 6.375",
        "title": "Depth-8 FWFT Synchronous FIFO with Thresholds & Full Push+Pop",
        "capability_axes": ["rtl_fundamentals", "rtl_concurrency"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/sync_fifo_fwft8.sv": starter},
        "golden_patch": {"rtl/sync_fifo_fwft8.sv": golden},
        "rtl_order": ["rtl/sync_fifo_fwft8.sv"],
        "hidden_tb_path": "tb/tb_sfifo8_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_sfifo8_hidden",
    }


def _l1_fsm_seq_det() -> dict[str, Any]:
    spec = (
        "# L1_entry_fsm_overlap_10110 — Overlapping Mealy/Moore Sequence Detector FSM (`10110`)\n"
        "Implement `rtl/fsm_seq10110.sv` module `fsm_seq10110`:\n"
        "- Ports: `input logic clk, rst_n, bit_valid, bit_in`, `output logic match_pulse`.\n"
        "- Assert `match_pulse = 1` for 1 cycle on the cycle the 5th bit `0` completing overlapping sequence `1-0-1-1-0` is accepted (`bit_valid == 1`)."
    )
    starter = (
        "module fsm_seq10110 (\n    input logic clk, rst_n, bit_valid, bit_in,\n    output logic match_pulse\n);\n"
        "    assign match_pulse = 1'b0;\nendmodule\n"
    )
    golden = (
        "module fsm_seq10110 (\n    input logic clk, rst_n, bit_valid, bit_in,\n    output logic match_pulse\n);\n"
        "    typedef enum logic [2:0] {S0, S1, S10, S101, S1011} st_t;\n"
        "    st_t st_q, st_n;\n"
        "    always_comb begin\n"
        "        st_n = st_q;\n"
        "        match_pulse = 1'b0;\n"
        "        if (bit_valid) begin\n"
        "            unique case (st_q)\n"
        "                S0:    st_n = bit_in ? S1 : S0;\n"
        "                S1:    st_n = bit_in ? S1 : S10;\n"
        "                S10:   st_n = bit_in ? S101 : S0;\n"
        "                S101:  st_n = bit_in ? S1011 : S10;\n"
        "                S1011: begin\n"
        "                    if (!bit_in) begin match_pulse = 1'b1; st_n = S10; end\n"
        "                    else st_n = S1;\n"
        "                end\n"
        "                default: st_n = S0;\n"
        "            endcase\n"
        "        end\n"
        "    end\n"
        "    always_ff @(posedge clk or negedge rst_n) begin\n"
        "        if (!rst_n) st_q <= S0;\n        else st_q <= st_n;\n    end\nendmodule\n"
    )
    tb = (
        "module tb_fsm_hidden;\n"
        "    logic clk = 0, rst_n = 0, bv = 0, bi = 0, mp;\n"
        "    fsm_seq10110 dut(.clk(clk), .rst_n(rst_n), .bit_valid(bv), .bit_in(bi), .match_pulse(mp));\n"
        "    always #5 clk = ~clk;\n"
        "    // Stream: 1 0 1 1 0 1 1 0 -> matches at idx 4 AND idx 7 (overlapping 10!)\n"
        "    logic [7:0] stream = 8'b10110110;\n"
        "    int hits = 0;\n"
        "    initial begin\n"
        "        @(negedge clk); rst_n = 1;\n"
        "        for (int i = 7; i >= 0; i--) begin\n"
        "            @(negedge clk); bv = 1; bi = stream[i]; #1;\n"
        "            if (mp) hits++;\n"
        "            @(posedge clk);\n"
        "        end\n"
        "        if (hits !== 2) begin $display(\"FAIL overlap_hits=%0d\", hits); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_fsm_overlap_10110",
        "tier": "L1_foundation",
        "category": "rtl_fsm_entry",
        "course_alignment": "UW-Madison ECE 352 / 552",
        "title": "Overlapping 10110 Sequence Detector FSM with Valid Gating",
        "capability_axes": ["rtl_fundamentals"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/fsm_seq10110.sv": starter},
        "golden_patch": {"rtl/fsm_seq10110.sv": golden},
        "rtl_order": ["rtl/fsm_seq10110.sv"],
        "hidden_tb_path": "tb/tb_fsm_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_fsm_hidden",
    }


def _l1_crc8_serial() -> dict[str, Any]:
    spec = (
        "# L1_entry_crc8_ccitt — CRC-8 (Polynomial x^8 + x^2 + x + 1 = 0x07) Byte-Parallel Generator\n"
        "Implement `rtl/crc8_byte.sv` module `crc8_byte`:\n"
        "- Ports: `clk, rst_n, clear, data_valid, data_in [7:0], crc_out [7:0]`.\n"
        "- Reset / `clear`: `crc_out <= 8'h00`. On `data_valid`: absorb 8 bits MSB-first using polynomial `8'h07` in 1 clock cycle."
    )
    starter = (
        "module crc8_byte (\n    input logic clk, rst_n, clear, data_valid,\n    input logic [7:0] data_in,\n    output logic [7:0] crc_out\n);\n"
        "    assign crc_out = 8'h00;\nendmodule\n"
    )
    golden = (
        "module crc8_byte (\n    input logic clk, rst_n, clear, data_valid,\n    input logic [7:0] data_in,\n    output logic [7:0] crc_out\n);\n"
        "    logic [7:0] crc_q, crc_n;\n"
        "    assign crc_out = crc_q;\n"
        "    always_comb begin\n"
        "        crc_n = crc_q ^ data_in;\n"
        "        for (int i = 0; i < 8; i++) begin\n"
        "            if (crc_n[7]) crc_n = {crc_n[6:0], 1'b0} ^ 8'h07;\n"
        "            else          crc_n = {crc_n[6:0], 1'b0};\n"
        "        end\n"
        "    end\n"
        "    always_ff @(posedge clk or negedge rst_n) begin\n"
        "        if (!rst_n)          crc_q <= 8'h00;\n"
        "        else if (clear)      crc_q <= 8'h00;\n"
        "        else if (data_valid) crc_q <= crc_n;\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_crc8_hidden;\n"
        "    logic clk = 0, rst_n = 0, clr = 0, dv = 0; logic [7:0] di = 0, co;\n"
        "    crc8_byte dut(.clk(clk), .rst_n(rst_n), .clear(clr), .data_valid(dv), .data_in(di), .crc_out(co));\n"
        "    always #5 clk = ~clk;\n"
        "    // Standard CRC-8/SMBUS of ASCII \"123456789\" == 8'hF4!\n"
        "    logic [7:0] msg [0:8] = '{8'h31,8'h32,8'h33,8'h34,8'h35,8'h36,8'h37,8'h38,8'h39};\n"
        "    initial begin\n"
        "        @(negedge clk); rst_n = 1;\n"
        "        for (int i = 0; i < 9; i++) begin\n"
        "            @(negedge clk); dv = 1; di = msg[i]; @(posedge clk);\n"
        "        end\n"
        "        @(negedge clk); dv = 0; #1;\n"
        "        if (co !== 8'hF4) begin $display(\"FAIL crc8 got=%h exp=F4\", co); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_crc8_ccitt",
        "tier": "L1_foundation",
        "category": "rtl_datapath_entry",
        "course_alignment": "MIT 6.1910 / Industrial Link-Layer",
        "title": "Single-Cycle Byte-Parallel CRC-8 (0x07) Link Checksum Engine",
        "capability_axes": ["rtl_fundamentals", "hardware_reliability"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/crc8_byte.sv": starter},
        "golden_patch": {"rtl/crc8_byte.sv": golden},
        "rtl_order": ["rtl/crc8_byte.sv"],
        "hidden_tb_path": "tb/tb_crc8_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_crc8_hidden",
    }


def _l1_sat_mac() -> dict[str, Any]:
    spec = (
        "# L1_entry_signed_sat_mac16 — Signed INT8xINT8 -> Saturated INT16 Multiply-Accumulate Unit\n"
        "Implement `rtl/sat_mac16.sv` module `sat_mac16`:\n"
        "- Ports: `clk, rst_n, clear, en, signed [7:0] a, signed [7:0] b, output signed [15:0] acc`.\n"
        "- Accumulate `acc + a * b` clamped strictly to `[-32768, +32767]` (no wrap-around overflow!)."
    )
    starter = (
        "module sat_mac16 (\n    input logic clk, rst_n, clear, en,\n"
        "    input logic signed [7:0] a, input logic signed [7:0] b,\n    output logic signed [15:0] acc\n);\n"
        "    assign acc = 16'sd0;\nendmodule\n"
    )
    golden = (
        "module sat_mac16 (\n    input logic clk, rst_n, clear, en,\n"
        "    input logic signed [7:0] a, input logic signed [7:0] b,\n    output logic signed [15:0] acc\n);\n"
        "    logic signed [17:0] wide_sum;\n"
        "    assign wide_sum = 18'(acc) + (18'(a) * 18'(b));\n"
        "    always_ff @(posedge clk or negedge rst_n) begin\n"
        "        if (!rst_n) acc <= 16'sd0;\n"
        "        else if (clear) acc <= 16'sd0;\n"
        "        else if (en) begin\n"
        "            if (wide_sum > 18'sd32767)       acc <= 16'sd32767;\n"
        "            else if (wide_sum < -18'sd32768) acc <= -16'sd32768;\n"
        "            else                             acc <= wide_sum[15:0];\n"
        "        end\n"
        "    end\nendmodule\n"
    )
    tb = (
        "module tb_mac_hidden;\n"
        "    logic clk = 0, rst_n = 0, clr = 0, en = 0;\n"
        "    logic signed [7:0] a = 0, b = 0; logic signed [15:0] acc;\n"
        "    sat_mac16 dut(.clk(clk), .rst_n(rst_n), .clear(clr), .en(en), .a(a), .b(b), .acc(acc));\n"
        "    always #5 clk = ~clk;\n"
        "    initial begin\n"
        "        @(negedge clk); rst_n = 1; en = 1; a = 8'sd127; b = 8'sd127;\n"
        "        repeat (4) @(posedge clk);\n"
        "        @(negedge clk); #1; if (acc !== 16'sd32767) begin $display(\"FAIL pos_sat got=%0d\", acc); $finish; end\n"
        "        clr = 1; @(posedge clk); @(negedge clk); clr = 0; a = -8'sd128; b = 8'sd127;\n"
        "        repeat (4) @(posedge clk);\n"
        "        @(negedge clk); #1; if (acc !== -16'sd32768) begin $display(\"FAIL neg_sat got=%0d\", acc); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_entry_signed_sat_mac16",
        "tier": "L1_foundation",
        "category": "rtl_dsp_entry",
        "course_alignment": "UW-Madison ECE 555 / MIT 6.5930",
        "title": "Signed INT8xINT8 Saturated INT16 Multiply-Accumulate Unit",
        "capability_axes": ["rtl_fundamentals", "vlsi_arithmetic"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/sat_mac16.sv": starter},
        "golden_patch": {"rtl/sat_mac16.sv": golden},
        "rtl_order": ["rtl/sat_mac16.sv"],
        "hidden_tb_path": "tb/tb_mac_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_mac_hidden",
    }


def _l1_pulse_sync_cdc() -> dict[str, Any]:
    spec = (
        "# L1_cdc_toggle_pulse_sync — Fast-to-Slow Asynchronous Clock Domain Toggle Pulse Synchronizer\n"
        "Implement `rtl/pulse_sync_cdc.sv` module `pulse_sync_cdc`:\n"
        "- Ports: `src_clk, src_rst_n, src_pulse, dst_clk, dst_rst_n, dst_pulse`.\n"
        "- Convert each `src_pulse` (1 cycle in fast 100 MHz `src_clk`) into a toggle flop, pass through a 2-FF synchronizer + edge detector in slower `dst_clk` (`#11` ~45 MHz) to emit an exact 1-cycle `dst_pulse`!"
    )
    starter = (
        "module pulse_sync_cdc (\n    input logic src_clk, src_rst_n, src_pulse,\n"
        "    input logic dst_clk, dst_rst_n,\n    output logic dst_pulse\n);\n"
        "    assign dst_pulse = 1'b0;\nendmodule\n"
    )
    golden = (
        "module pulse_sync_cdc (\n    input logic src_clk, src_rst_n, src_pulse,\n"
        "    input logic dst_clk, dst_rst_n,\n    output logic dst_pulse\n);\n"
        "    logic src_tog_q, s1_q, s2_q, s3_q;\n"
        "    always_ff @(posedge src_clk or negedge src_rst_n) begin\n"
        "        if (!src_rst_n) src_tog_q <= 1'b0;\n"
        "        else if (src_pulse) src_tog_q <= ~src_tog_q;\n"
        "    end\n"
        "    always_ff @(posedge dst_clk or negedge dst_rst_n) begin\n"
        "        if (!dst_rst_n) begin s1_q <= 1'b0; s2_q <= 1'b0; s3_q <= 1'b0; end\n"
        "        else begin s1_q <= src_tog_q; s2_q <= s1_q; s3_q <= s2_q; end\n"
        "    end\n"
        "    assign dst_pulse = s2_q ^ s3_q;\nendmodule\n"
    )
    tb = (
        "module tb_psync_hidden;\n"
        "    logic sc = 0, sr = 0, sp = 0, dc = 0, dr = 0, dp;\n"
        "    pulse_sync_cdc dut(.src_clk(sc), .src_rst_n(sr), .src_pulse(sp), .dst_clk(dc), .dst_rst_n(dr), .dst_pulse(dp));\n"
        "    always #5 sc = ~sc;\n    always #11 dc = ~dc;\n"
        "    int dst_hits = 0;\n"
        "    always @(posedge dc) if (dr && dp) dst_hits++;\n"
        "    initial begin\n"
        "        #25; sr = 1; dr = 1;\n"
        "        for (int k = 0; k < 5; k++) begin\n"
        "            repeat (10) @(negedge sc); sp = 1; @(posedge sc); @(negedge sc); sp = 0;\n"
        "        end\n"
        "        repeat (10) @(posedge dc);\n"
        "        if (dst_hits !== 5) begin $display(\"FAIL pulse_cnt=%0d\", dst_hits); $finish; end\n"
        "        $display(\"PASS\"); $finish;\n    end\nendmodule\n"
    )
    return {
        "id": "L1_cdc_toggle_pulse_sync",
        "tier": "L1_foundation",
        "category": "rtl_cdc_async",
        "course_alignment": "UW-Madison ECE 555 / Industrial CDC",
        "title": "Fast-to-Slow Asynchronous Clock Domain Toggle Pulse Synchronizer",
        "capability_axes": ["cdc_metastability", "rtl_concurrency"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/pulse_sync_cdc.sv": starter},
        "golden_patch": {"rtl/pulse_sync_cdc.sv": golden},
        "rtl_order": ["rtl/pulse_sync_cdc.sv"],
        "hidden_tb_path": "tb/tb_psync_hidden.sv",
        "hidden_tb_sv": tb,
        "top_tb_module": "tb_psync_hidden",
    }


def _l1_arch_to_rtl_tasks() -> list[dict[str, Any]]:
    """Wrap all 4 real microarchitecture/accelerator RTL blocks from chip_arch_accelerator_rsi as L1 tasks."""
    out: list[dict[str, Any]] = []
    titles = [
        "Weight-Stationary Double-Buffered Systolic PE (`ws_systolic_pe_db`)",
        "RISC-V Pipeline Scoreboard RAW Hazard & Bypass Unit (`scoreboard_hazard_unit`)",
        "2-Way Set-Associative Cache Tag Comparator & LRU Controller (`cache_2way_tag_lru`)",
        "4-Port Wormhole NoC Virtual-Channel Credit Round-Robin Arbiter (`noc_vc_rr_arbiter`)",
    ]
    for i in range(4):
        mb = _build_arch_rtl_microblock(i)
        top = mb["top_module"]
        # Extract module header up to `);` cleanly for starter skeleton
        m_hdr = mb["reference_rtl_sv"].split(");")[0] + ");\n    // TODO: Implement module\nendmodule\n"
        out.append(
            {
                "id": f"L1_arch_rtl_{top}",
                "tier": "L1_foundation",
                "category": "arch_to_rtl_microblock",
                "course_alignment": "MIT 6.5900 / 6.5930 / UW-Madison ECE 552",
                "title": titles[i],
                "capability_axes": ["microarchitecture", "rtl_concurrency"],
                "starter_files": {"spec/SPEC.md": mb["prompt"], f"rtl/{top}.sv": m_hdr},
                "golden_patch": {f"rtl/{top}.sv": mb["reference_rtl_sv"]},
                "rtl_order": [f"rtl/{top}.sv"],
                "hidden_tb_path": f"tb/tb_{top}.sv",
                "hidden_tb_sv": mb["testbench_sv"],
                "top_tb_module": f"tb_{top}",
            }
        )
    return out


def _l1_ece555_extra_variants() -> list[dict[str, Any]]:
    """2 additional UW-Madison ECE 555 CMOS physics problems (OAI22 Euler + Tapered Elmore Repeater & Domino)."""
    # Variant 2: OAI22 Euler + 3-stage Logical Effort (NAND2 -> INV -> NOR3(b=3), Cin=3, CL=243)
    g2 = [4.0 / 3.0, 1.0, 7.0 / 3.0]
    f_star2 = ((g2[0] * g2[1] * g2[2]) * 3.0 * (243.0 / 3.0)) ** (1.0 / 3.0)
    c3_2 = 3.0 * g2[2] * 243.0 / f_star2  # wait: branching b=3 is at output of stage 3? Put b=3 at stage 2 -> stage 3:
    # Let stages be NAND2(g=4/3,p=2,b=1) -> NOR2(g=5/3,p=2,b=3) -> INV(g=1,p=1,b=1), Cin1=3, CL=150
    g_v = [4.0 / 3.0, 5.0 / 3.0, 1.0]
    f_s = ((g_v[0] * g_v[1] * g_v[2]) * 3.0 * (150.0 / 3.0)) ** (1.0 / 3.0)
    c3_o = g_v[2] * 150.0 / f_s
    c2_o = 3.0 * g_v[1] * c3_o / f_s

    t_oai22 = {
        "id": "L1_ece555_oai22_euler_and_tapered_buffer",
        "tier": "L1_foundation",
        "category": "vlsi_cmos_circuit_physics_ext",
        "course_alignment": "UW-Madison ECE 555",
        "title": "UW-Madison ECE 555 3-Stage Branching Logical Effort & OAI22 Euler Path",
        "capability_axes": ["cmos_physics", "layout_topology"],
        "starter_files": {
            "spec/ECE555_OAI22.md": (
                "# L1_ece555_oai22_euler_and_tapered_buffer\n"
                "Edit `solution/oai22_solution.json`:\n"
                "1. 3-stage path `NAND2 (g=4/3, p=2) -> NOR2 (g=5/3, p=2, off-path branch b=3) -> INV (g=1, p=1)`, `Cin1=3.0`, `CL=150.0`: compute `c_in_stage2`, `c_in_stage3` within `<=2.5%` of `D*`.\n"
                "2. Zero-diffusion-break shared Euler trail `oai22_euler_order` for `Y = ~((A | B) & (C | D))`."
            ),
            "solution/oai22_solution.json": json.dumps({"c_in_stage2": 10.0, "c_in_stage3": 30.0, "oai22_euler_order": ["A", "B", "C", "D"]}, indent=2) + "\n",
        },
        "golden_patch": {
            "solution/oai22_solution.json": json.dumps({"c_in_stage2": round(c2_o, 3), "c_in_stage3": round(c3_o, 3), "oai22_euler_order": ["A", "B", "D", "C"]}, indent=2) + "\n"
        },
        "solution_relpath": "solution/oai22_solution.json",
        "ext_verifier": "ece555_oai22",
    }

    # Variant 3: Optimal Elmore Repeater Spacing & Sizing on ASAP7 long global wire (L=2400um, r=0.52 Ohm/um, c=0.145 fF/um, R_b=480 Ohm, C_b=0.90 fF)
    # l_opt = sqrt(2 * R_b * C_b / (r * c)) = sqrt(2 * 480 * 0.90e-15 / (0.52 * 0.145e-15)) = sqrt(864 / 0.0754) = 107.046 um
    # optimal stages k_opt = round(2400 / 107.046) = 22
    l_opt = math.sqrt((2.0 * 480.0 * 0.90) / (0.52 * 0.145))
    k_opt = int(round(2400.0 / l_opt))
    t_rep = {
        "id": "L1_ece555_asap7_elmore_repeater_opt",
        "tier": "L1_foundation",
        "category": "vlsi_cmos_circuit_physics_ext",
        "course_alignment": "UW-Madison ECE 555 / ECE 755 (ASAP7 Interconnect)",
        "title": "ASAP7 7nm Global Wire Quadratic Elmore Delay & Optimal Repeater Insertion",
        "capability_axes": ["cmos_physics", "physical_pnr"],
        "starter_files": {
            "spec/ELMORE_SPEC.md": (
                "# L1_ece555_asap7_elmore_repeater_opt\n"
                "A `2400 um` ASAP7 global bus wire has `r = 0.52 Ohm/um`, `c = 0.145 fF/um`, and unit repeater `R_b = 480 Ohm`, `C_b = 0.90 fF`.\n"
                "Edit `solution/repeater_opt.json` with `l_opt_um` (optimal inter-repeater spacing `sqrt(2*R_b*C_b/(r*c))`) and `num_repeaters` (`round(L / l_opt_um)`)."
            ),
            "solution/repeater_opt.json": json.dumps({"l_opt_um": 500.0, "num_repeaters": 4}, indent=2) + "\n",
        },
        "golden_patch": {
            "solution/repeater_opt.json": json.dumps({"l_opt_um": round(l_opt, 2), "num_repeaters": k_opt}, indent=2) + "\n"
        },
        "solution_relpath": "solution/repeater_opt.json",
        "ext_verifier": "ece555_elmore_repeater",
    }
    return [t_oai22, t_rep]


def verify_ece555_extra(ext_name: str, cand: dict[str, Any]) -> dict[str, Any]:
    if ext_name == "ece555_oai22":
        g = [4.0 / 3.0, 5.0 / 3.0, 1.0]
        p = [2.0, 2.0, 1.0]
        b = [1.0, 3.0, 1.0]
        f_s = ((g[0] * g[1] * g[2]) * 3.0 * (150.0 / 3.0)) ** (1.0 / 3.0)
        d_opt = 3.0 * f_s + sum(p)
        viol: list[str] = []
        try:
            c2, c3 = float(cand["c_in_stage2"]), float(cand["c_in_stage3"])
            caps = [3.0, c2, c3, 150.0]
            d_c = sum(g[i] * b[i] * (caps[i + 1] / caps[i]) + p[i] for i in range(3))
            if (d_c - d_opt) / d_opt > 0.025:
                viol.append(f"SUBOPTIMAL_DELAY:{d_c:.2f}_vs_{d_opt:.2f}")
        except Exception:
            viol.append("MISSING_CAPS")
        order = [str(x).upper() for x in (cand.get("oai22_euler_order") or [])]
        # OAI22 dual of AOI22: NMOS=(A||B) series (C||D), PMOS=(A series B)||(C series D)
        nmos = {"A": ("GND", "n1"), "B": ("GND", "n1"), "C": ("n1", "Y"), "D": ("n1", "Y")}
        pmos = {"A": ("VDD", "p1"), "B": ("p1", "Y"), "C": ("VDD", "p2"), "D": ("p2", "Y")}

        def _trail(edges: dict[str, tuple[str, str]], seq: list[str]) -> bool:
            if len(seq) != 4 or set(seq) != {"A", "B", "C", "D"}:
                return False
            u0, v0 = edges[seq[0]]
            for nxt in (v0, u0):
                cur, ok = nxt, True
                for t in seq[1:]:
                    a, b_n = edges[t]
                    if cur == a:
                        cur = b_n
                    elif cur == b_n:
                        cur = a
                    else:
                        ok = False
                        break
                if ok:
                    return True
            return False

        if not _trail(nmos, order) or not _trail(pmos, order):
            viol.append(f"OAI22_DIFFUSION_BREAK:{order}")
        return {"passed": len(viol) == 0, "score": 1.0 if not viol else 0.0, "violations": viol}

    # ece555_elmore_repeater
    l_true = math.sqrt((2.0 * 480.0 * 0.90) / (0.52 * 0.145))
    k_true = int(round(2400.0 / l_true))
    viol = []
    try:
        l_c = float(cand["l_opt_um"])
        k_c = int(cand["num_repeaters"])
        if abs(l_c - l_true) / l_true > 0.03:
            viol.append(f"L_OPT_ERR:{l_c:.2f}_vs_{l_true:.2f}")
        if abs(k_c - k_true) > 1:
            viol.append(f"K_OPT_ERR:{k_c}_vs_{k_true}")
    except Exception:
        viol.append("MISSING_REPEATER_FIELDS")
    return {"passed": len(viol) == 0, "score": 1.0 if not viol else 0.0, "violations": viol}


def get_expanded_tier1_tasks() -> list[dict[str, Any]]:
    return [
        _l1_gray_codec(),
        _l1_barrel_shifter(),
        _l1_lzc32(),
        _l1_sync_fifo_thresh(),
        _l1_fsm_seq_det(),
        _l1_crc8_serial(),
        _l1_sat_mac(),
        _l1_pulse_sync_cdc(),
        *_l1_arch_to_rtl_tasks(),
        *_l1_ece555_extra_variants(),
    ]


# ===========================================================================
# PART B: +13 L2_advanced Tasks (Bug Hunts + Mutant Killers + Arch/STA/PDN/PnR)
# ===========================================================================

def _l2_bug_uart_rx() -> dict[str, Any]:
    spec = (
        "# L2_bug_uart_rx_framing_and_midbit — Multi-File 16x Oversampling UART RX Latent Defect Hunt\n"
        "Workspace: `rtl/uart_rx_core.sv`, `rtl/uart_rx_top.sv`, `tb/tb_smoke.sv`.\n"
        "`tb/tb_smoke.sv` passes with zero baud mismatch and valid stop bit, but real links fail!\n"
        "Fix BOTH latent defects:\n"
        "1. **Mid-Bit Sampling Alignment**: Sample start bit at tick `7` (center of 16x bit window) and each subsequent data/stop bit every `16` ticks (`tick == 15`), NOT immediately at edge tick `0`!\n"
        "2. **Stop-Bit Framing Error Detection**: When stop bit is `0` instead of `1`, assert `frame_err <= 1'b1` and suppress `rx_valid` (do NOT emit corrupted byte as valid!)."
    )
    buggy_core = """module uart_rx_core (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       tick_16x,
    input  logic       rx_in,
    output logic       rx_valid,
    output logic [7:0] rx_data,
    output logic       frame_err
);
    typedef enum logic [1:0] {IDLE, START, DATA, STOP} st_t;
    st_t st_q;
    logic [3:0] tick_q;
    logic [2:0] bit_q;
    logic [7:0] sh_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st_q <= IDLE; tick_q <= 0; bit_q <= 0; sh_q <= 0;
            rx_valid <= 0; rx_data <= 0; frame_err <= 0;
        end else begin
            rx_valid  <= 1'b0;
            frame_err <= 1'b0;
            if (tick_16x) begin
                unique case (st_q)
                    IDLE: begin
                        if (!rx_in) begin st_q <= START; tick_q <= 4'd0; end
                    end
                    START: begin
                        // BUG 1: transitions at tick_q == 13 (late bit edge) instead of mid-bit tick_q == 7!
                        if (tick_q == 4'd13) begin
                            st_q <= DATA; tick_q <= 4'd0; bit_q <= 3'd0;
                        end else tick_q <= tick_q + 4'd1;
                    end
                    DATA: begin
                        if (tick_q == 4'd15) begin
                            sh_q   <= {rx_in, sh_q[7:1]};
                            tick_q <= 4'd0;
                            if (bit_q == 3'd7) st_q <= STOP;
                            else bit_q <= bit_q + 3'd1;
                        end else tick_q <= tick_q + 4'd1;
                    end
                    STOP: begin
                        if (tick_q == 4'd15) begin
                            // BUG 2: ignores rx_in == 0 framing error and always emits rx_valid!
                            rx_valid <= 1'b1;
                            rx_data  <= sh_q;
                            st_q     <= IDLE;
                        end else tick_q <= tick_q + 4'd1;
                    end
                endcase
            end
        end
    end
endmodule
"""
    fixed_core = """module uart_rx_core (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       tick_16x,
    input  logic       rx_in,
    output logic       rx_valid,
    output logic [7:0] rx_data,
    output logic       frame_err
);
    typedef enum logic [1:0] {IDLE, START, DATA, STOP} st_t;
    st_t st_q;
    logic [3:0] tick_q;
    logic [2:0] bit_q;
    logic [7:0] sh_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st_q <= IDLE; tick_q <= 0; bit_q <= 0; sh_q <= 0;
            rx_valid <= 0; rx_data <= 0; frame_err <= 0;
        end else begin
            rx_valid  <= 1'b0;
            frame_err <= 1'b0;
            if (tick_16x) begin
                unique case (st_q)
                    IDLE: begin
                        if (!rx_in) begin st_q <= START; tick_q <= 4'd0; end
                    end
                    START: begin
                        if (tick_q == 4'd7) begin
                            if (!rx_in) begin st_q <= DATA; tick_q <= 4'd0; bit_q <= 3'd0; end
                            else st_q <= IDLE;
                        end else tick_q <= tick_q + 4'd1;
                    end
                    DATA: begin
                        if (tick_q == 4'd15) begin
                            sh_q   <= {rx_in, sh_q[7:1]};
                            tick_q <= 4'd0;
                            if (bit_q == 3'd7) st_q <= STOP;
                            else bit_q <= bit_q + 3'd1;
                        end else tick_q <= tick_q + 4'd1;
                    end
                    STOP: begin
                        if (tick_q == 4'd15) begin
                            if (rx_in) begin
                                rx_valid <= 1'b1;
                                rx_data  <= sh_q;
                            end else begin
                                frame_err <= 1'b1;
                            end
                            st_q <= IDLE;
                        end else tick_q <= tick_q + 4'd1;
                    end
                endcase
            end
        end
    end
endmodule
"""
    top_sv = (
        "module uart_rx_top (\n    input logic clk, rst_n, tick_16x, rx_in,\n"
        "    output logic rx_valid, output logic [7:0] rx_data, output logic frame_err\n);\n"
        "    uart_rx_core u_core(.*);\nendmodule\n"
    )
    smoke_tb = """module tb_smoke;
    logic clk = 0, rst_n = 0, tick_16x = 1, rx_in = 1, rx_valid, frame_err;
    logic [7:0] rx_data;
    uart_rx_top dut(.*);
    always #5 clk = ~clk;
    logic got_v = 0; logic [7:0] got_d = 0;
    always @(posedge clk) if (rx_valid) begin got_v = 1; got_d = rx_data; end
    task automatic send_bit(input logic b, input int ticks);
        for (int i = 0; i < ticks; i++) begin @(negedge clk); rx_in = b; @(posedge clk); end
    endtask
    initial begin
        @(negedge clk); rst_n = 1; repeat (4) @(posedge clk);
        // Ideal 16 ticks/bit with valid stop bit -> passes buggy starter!
        send_bit(0, 16);
        for (int i = 0; i < 8; i++) send_bit(1'((8'hA5 >> i) & 1), 16);
        send_bit(1, 20);
        if (!got_v || got_d !== 8'hA5) begin $display("FAIL smoke got=%h", got_d); $finish; end
        $display("PASS"); $finish;
    end
endmodule
"""
    hidden_tb = """module tb_uart_hidden;
    logic clk = 0, rst_n = 0, tick_16x = 1, rx_in = 1, rx_valid, frame_err;
    logic [7:0] rx_data;
    uart_rx_top dut(.*);
    always #5 clk = ~clk;
    int v_cnt = 0, fe_cnt = 0; logic [7:0] last_d = 0;
    always @(posedge clk) begin
        if (rx_valid)  begin v_cnt++; last_d = rx_data; end
        if (frame_err) begin fe_cnt++; end
    end
    task automatic send_bit(input logic b, input int ticks);
        for (int i = 0; i < ticks; i++) begin @(negedge clk); rx_in = b; @(posedge clk); end
    endtask
    initial begin
        @(negedge clk); rst_n = 1; repeat (4) @(posedge clk);
        // Test 1: Realistic +3.1% faster transmitter (alternating 15/16 = 15.5 ticks/bit -> kills late-edge Bug 1, passes mid-bit!)
        send_bit(0, 15);
        for (int i = 0; i < 8; i++) send_bit(1'((8'h5A >> i) & 1), (i % 2 == 0) ? 16 : 15);
        send_bit(1, 22);
        if (v_cnt !== 1 || last_d !== 8'h5A || fe_cnt !== 0) begin
            $display("FAIL baud_drift v=%0d d=%h fe=%0d", v_cnt, last_d, fe_cnt); $finish;
        end
        // Test 2: Corrupted stop bit (0) -> MUST assert frame_err and suppress rx_valid!
        send_bit(0, 16);
        for (int i = 0; i < 8; i++) send_bit((8'hC3 >> i) & 1, 16);
        send_bit(0, 16);
        send_bit(1, 16);
        if (v_cnt !== 1 || fe_cnt !== 1) begin
            $display("FAIL framing_err v=%0d fe=%0d", v_cnt, fe_cnt); $finish;
        end
        $display("PASS"); $finish;
    end
endmodule
"""
    return {
        "id": "L2_bug_uart_rx_framing_and_midbit",
        "tier": "L2_advanced",
        "category": "latent_defect_hunting",
        "course_alignment": "UW-Madison ECE 551 / Industrial Serial PHY",
        "title": "Multi-File 16x Oversampling UART RX Baud-Drift & Framing-Error Bug Hunt",
        "capability_axes": ["defect_hunting", "rtl_concurrency"],
        "starter_files": {"spec/UART_SPEC.md": spec, "rtl/uart_rx_core.sv": buggy_core, "rtl/uart_rx_top.sv": top_sv, "tb/tb_smoke.sv": smoke_tb},
        "golden_patch": {"rtl/uart_rx_core.sv": fixed_core},
        "rtl_order": ["rtl/uart_rx_core.sv", "rtl/uart_rx_top.sv"],
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_uart_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_uart_hidden",
    }


def _l2_bug_dma_burst() -> dict[str, Any]:
    spec = (
        "# L2_bug_dma_4kb_boundary_and_tlast — Multi-File AXI-Stream Burst DMA Engine Bug Hunt\n"
        "Workspace: `rtl/dma_burst_splitter.sv`, `rtl/dma_stream_top.sv`, `tb/tb_smoke.sv`.\n"
        "`tb/tb_smoke.sv` passes for aligned 4-beat transfers, but real DMA descriptors fail!\n"
        "Fix BOTH latent silicon bugs:\n"
        "1. **Single-Beat `TLAST` Off-by-One**: When `req_beats == 1`, `m_tlast` must assert on beat 0 (not stall/wrap forever!).\n"
        "2. **AXI 4KB Boundary Split Guard**: Never allow a single emitted address burst `cur_addr` to cross a `4096`-byte boundary (`cur_addr[11:2] == 10'h3FF`) without asserting `m_boundary_split = 1'b1` on the boundary beat!"
    )
    buggy_dma = """module dma_burst_splitter (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        cmd_valid,
    output logic        cmd_ready,
    input  logic [15:0] cmd_addr,    // 4-byte aligned start addr
    input  logic [7:0]  cmd_beats,   // >= 1
    output logic        m_tvalid,
    input  logic        m_tready,
    output logic [15:0] m_addr,
    output logic        m_tlast,
    output logic        m_boundary_split
);
    logic        busy_q;
    logic [15:0] addr_q;
    logic [7:0]  rem_q;

    assign cmd_ready        = !busy_q;
    assign m_tvalid         = busy_q;
    assign m_addr           = addr_q;
    // BUG 1: compares rem_q == 0 instead of rem_q == 1 -> off-by-one beat count & single-beat wrap!
    assign m_tlast          = busy_q && (rem_q == 8'd0);
    // BUG 2: never flags 4KB boundary crossing!
    assign m_boundary_split = 1'b0;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy_q <= 1'b0; addr_q <= 16'd0; rem_q <= 8'd0;
        end else if (!busy_q && cmd_valid) begin
            busy_q <= 1'b1;
            addr_q <= cmd_addr;
            rem_q  <= cmd_beats - 8'd1;
        end else if (busy_q && m_tready) begin
            if (rem_q == 8'd0)
                busy_q <= 1'b0;
            else begin
                addr_q <= addr_q + 16'd4;
                rem_q  <= rem_q - 8'd1;
            end
        end
    end
endmodule
"""
    fixed_dma = """module dma_burst_splitter (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        cmd_valid,
    output logic        cmd_ready,
    input  logic [15:0] cmd_addr,
    input  logic [7:0]  cmd_beats,
    output logic        m_tvalid,
    input  logic        m_tready,
    output logic [15:0] m_addr,
    output logic        m_tlast,
    output logic        m_boundary_split
);
    logic        busy_q;
    logic [15:0] addr_q;
    logic [7:0]  rem_q;

    assign cmd_ready        = !busy_q;
    assign m_tvalid         = busy_q;
    assign m_addr           = addr_q;
    assign m_tlast          = busy_q && (rem_q == 8'd1);
    assign m_boundary_split = busy_q && (rem_q > 8'd1) && (addr_q[11:2] == 10'h3FF);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy_q <= 1'b0; addr_q <= 16'd0; rem_q <= 8'd0;
        end else if (!busy_q && cmd_valid && cmd_beats != 8'd0) begin
            busy_q <= 1'b1;
            addr_q <= cmd_addr;
            rem_q  <= cmd_beats;
        end else if (busy_q && m_tready) begin
            if (rem_q == 8'd1)
                busy_q <= 1'b0;
            else begin
                addr_q <= addr_q + 16'd4;
                rem_q  <= rem_q - 8'd1;
            end
        end
    end
endmodule
"""
    top_sv = (
        "module dma_stream_top (\n    input logic clk, rst_n, cmd_valid, m_tready,\n"
        "    input logic [15:0] cmd_addr, input logic [7:0] cmd_beats,\n"
        "    output logic cmd_ready, m_tvalid, m_tlast, m_boundary_split, output logic [15:0] m_addr\n);\n"
        "    dma_burst_splitter u_sp(.*);\nendmodule\n"
    )
    smoke_tb = """module tb_smoke;
    logic clk = 0, rst_n = 0, cv = 0, cr, tv, tr = 1, tl, bs;
    logic [15:0] ca = 0, ma; logic [7:0] cb = 0;
    dma_stream_top dut(.clk(clk), .rst_n(rst_n), .cmd_valid(cv), .cmd_ready(cr), .cmd_addr(ca), .cmd_beats(cb), .m_tvalid(tv), .m_tready(tr), .m_addr(ma), .m_tlast(tl), .m_boundary_split(bs));
    always #5 clk = ~clk;
    int beats = 0;
    initial begin
        @(negedge clk); rst_n = 1;
        // Aligned 4-beat burst starting at 0x0100 -> passes buggy starter!
        @(negedge clk); cv = 1; ca = 16'h0100; cb = 8'd4; @(posedge clk);
        @(negedge clk); cv = 0;
        for (int c = 0; c < 10; c++) begin
            #1; if (tv && tr) beats++;
            @(posedge clk);
        end
        if (beats !== 4) begin $display("FAIL smoke beats=%0d", beats); $finish; end
        $display("PASS"); $finish;
    end
endmodule
"""
    hidden_tb = """module tb_dma_hidden;
    logic clk = 0, rst_n = 0, cv = 0, cr, tv, tr = 1, tl, bs;
    logic [15:0] ca = 0, ma; logic [7:0] cb = 0;
    dma_stream_top dut(.clk(clk), .rst_n(rst_n), .cmd_valid(cv), .cmd_ready(cr), .cmd_addr(ca), .cmd_beats(cb), .m_tvalid(tv), .m_tready(tr), .m_addr(ma), .m_tlast(tl), .m_boundary_split(bs));
    always #5 clk = ~clk;
    int splits = 0, beats = 0;
    initial begin
        @(negedge clk); rst_n = 1;
        // Test 1: 4KB boundary crossing burst starting at 0x0FF8 for 4 beats (0x0FF8, 0x0FFC [SPLIT!], 0x1000, 0x1004 [LAST])
        @(negedge clk); cv = 1; ca = 16'h0FF8; cb = 8'd4; @(posedge clk);
        @(negedge clk); cv = 0;
        for (int c = 0; c < 8; c++) begin
            #1;
            if (tv && tr) begin
                beats++;
                if (ma == 16'h0FFC && bs) splits++;
                if (beats == 4 && !tl) begin $display("FAIL tlast4"); $finish; end
            end
            @(posedge clk);
        end
        if (beats !== 4 || splits !== 1) begin $display("FAIL 4kb_split beats=%0d splits=%0d", beats, splits); $finish; end
        // Test 2: Single-beat burst (cb=1) -> must assert tlast immediately and finish in 1 beat!
        @(negedge clk); cv = 1; ca = 16'h0200; cb = 8'd1; @(posedge clk);
        @(negedge clk); cv = 0; #1;
        if (!tv || !tl || bs) begin $display("FAIL single_beat tv=%b tl=%b bs=%b", tv, tl, bs); $finish; end
        $display("PASS"); $finish;
    end
endmodule
"""
    return {
        "id": "L2_bug_dma_4kb_boundary_and_tlast",
        "tier": "L2_advanced",
        "category": "latent_defect_hunting",
        "course_alignment": "Industrial AXI-DMA / SoC Interconnect",
        "title": "Multi-File AXI-Stream DMA 4KB Boundary Split & Single-Beat TLAST Bug Hunt",
        "capability_axes": ["defect_hunting", "protocol_compliance"],
        "starter_files": {"spec/DMA_SPEC.md": spec, "rtl/dma_burst_splitter.sv": buggy_dma, "rtl/dma_stream_top.sv": top_sv, "tb/tb_smoke.sv": smoke_tb},
        "golden_patch": {"rtl/dma_burst_splitter.sv": fixed_dma},
        "rtl_order": ["rtl/dma_burst_splitter.sv", "rtl/dma_stream_top.sv"],
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_dma_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_dma_hidden",
    }


def _l2_verif_mutant_skid() -> dict[str, Any]:
    sk = _task_l1_skid_buffer()
    golden_rtl = sk["golden_patch"]["rtl/skid_buffer.sv"]
    golden_tb = sk["hidden_tb_sv"].replace("module tb_skid_hidden;", "module tb_user;")
    mutants = {
        "M1_drop_skid_beat": {"rtl/skid_buffer.sv": golden_rtl.replace("skid_valid_q <= 1'b1;", "skid_valid_q <= 1'b0;")},
        "M2_corrupt_skid_data": {"rtl/skid_buffer.sv": golden_rtl.replace("out_data_q   <= skid_data_q;", "out_data_q   <= skid_data_q ^ 16'h0001;")},
        "M3_stuck_s_ready": {"rtl/skid_buffer.sv": golden_rtl.replace("assign s_ready = !skid_valid_q;", "assign s_ready = 1'b1;")},
        "M4_bubble_on_stream": {"rtl/skid_buffer.sv": golden_rtl.replace("out_valid_q <= s_valid;", "out_valid_q <= s_valid && !out_valid_q;")},
        "M5_duplicate_release": {"rtl/skid_buffer.sv": golden_rtl.replace("skid_valid_q <= 1'b0;\n                end", "skid_valid_q <= 1'b1;\n                end")},
    }
    return {
        "id": "L2_verif_mutant_killer_skid_buffer",
        "tier": "L2_advanced",
        "category": "mutation_verification_suite",
        "course_alignment": "NVIDIA CVDP-Inspired / Mutation Verification",
        "title": "Elastic Skid Buffer Self-Checking Testbench (5-Mutant Verilator Grader)",
        "capability_axes": ["verification_authoring", "mutation_killing", "backpressure_protocol"],
        "starter_files": {
            "spec/VERIF_SPEC.md": "Author `tb/tb_user.sv` (top `tb_user`) verifying `rtl/skid_buffer.sv` under throughput & random backpressure torture. Must pass Golden and kill >=4/5 hidden mutants.",
            "rtl/skid_buffer.sv": golden_rtl,
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
        },
        "golden_patch": {"tb/tb_user.sv": golden_tb},
        "rtl_order": ["rtl/skid_buffer.sv"],
        "tb_relpath": "tb/tb_user.sv",
        "top_tb_module": "tb_user",
        "mutants": mutants,
        "min_kill_rate": 0.80,
    }


def _l2_verif_mutant_ecc() -> dict[str, Any]:
    ecc = _task_l1_secded_ecc()
    golden_rtl = ecc["golden_patch"]["rtl/secded_ecc_22_16.sv"]
    golden_tb = ecc["hidden_tb_sv"].replace("module tb_ecc_hidden;", "module tb_user;")
    mutants = {
        "M1_drop_overall_parity": {"rtl/secded_ecc_22_16.sv": golden_rtl.replace("p_all    = ^cw;", "p_all    = 1'b0;")},
        "M2_no_bit_correction": {"rtl/secded_ecc_22_16.sv": golden_rtl.replace("fixed[syndrome - 5'd1] = ~fixed[syndrome - 5'd1];", "fixed = fixed;")},
        "M3_miss_double_err": {"rtl/secded_ecc_22_16.sv": golden_rtl.replace("double_err = 1'b1;", "double_err = 1'b0;")},
        "M4_miss_p21_single_err": {"rtl/secded_ecc_22_16.sv": golden_rtl.replace("else if (syndrome == 5'd0 && overall_p == 1'b1) begin\n            // Error in overall parity bit code_in[21]\n            single_err = 1'b1;", "else if (syndrome == 5'd0 && overall_p == 1'b1) begin\n            single_err = 1'b0;")},
        "M5_wrong_p8_syndrome": {"rtl/secded_ecc_22_16.sv": golden_rtl.replace("if (pos[3]) syndrome[3] ^= code_in[pos-1];", "if (pos[3]) syndrome[3] ^= 1'b0;")},
    }
    return {
        "id": "L2_verif_mutant_killer_secded_ecc",
        "tier": "L2_advanced",
        "category": "mutation_verification_suite",
        "course_alignment": "UW-Madison ECE 555 / ECC Verification",
        "title": "SECDED Hamming(22,16) ECC Exhaustive Testbench (5-Mutant Verilator Grader)",
        "capability_axes": ["verification_authoring", "mutation_killing", "hardware_reliability"],
        "starter_files": {
            "spec/VERIF_SPEC.md": "Author `tb/tb_user.sv` (top `tb_user`) verifying `rtl/secded_ecc_22_16.sv` across 0-bit, all 22 1-bit, and 2-bit errors. Must pass Golden and kill >=4/5 hidden mutants.",
            "rtl/secded_ecc_22_16.sv": golden_rtl,
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
        },
        "golden_patch": {"tb/tb_user.sv": golden_tb},
        "rtl_order": ["rtl/secded_ecc_22_16.sv"],
        "tb_relpath": "tb/tb_user.sv",
        "top_tb_module": "tb_user",
        "mutants": mutants,
        "min_kill_rate": 0.80,
    }


def _l2_arch_and_pnr_suite() -> list[dict[str, Any]]:
    """9 Advanced Architecture, Formal Coherence, MCMM/PDN-2, and High-Rent PnR tasks."""
    arch_gen = ParametricChipArchTaskGenerator(seed=41026)
    pnr_gen = ParametricChipLayoutTaskGenerator(seed=41026)
    out: list[dict[str, Any]] = []

    # 1-2: OoO Pipeline Bottleneck Sizing (2 variants)
    for v_idx in range(2):
        t = arch_gen.generate_task("A1_ooo_pipeline_bottleneck_sizing", variant_idx=v_idx)
        out.append(
            {
                "id": f"L2_arch_ooo_pipeline_sizing_v{v_idx}",
                "tier": "L2_advanced",
                "category": "processor_microarchitecture",
                "course_alignment": "MIT 6.5900 / UW-Madison ECE 752",
                "title": f"RISC-V OoO Superscalar Bottleneck & MLP/Area/Power Rebalancing (v{v_idx})",
                "capability_axes": ["microarchitecture", "constraint_optimization"],
                "starter_files": {
                    "spec/ARCH_SPEC.md": t["prompt"],
                    "arch/config.json": json.dumps(t["baseline_config"].to_dict(), indent=2) + "\n",
                    "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (0, 0, 0)\n",
                },
                "golden_patch": {
                    "arch/config.json": json.dumps(
                        {"fetch_width": 4, "rob_entries": 192, "iq_entries": 48, "lsq_entries": 64, "mshr_entries": 16, "l2_kb": 512, "bpred_table_kb": 64, "pipeline_stages": 12, "freq_ghz": 2.6},
                        indent=2,
                    ) + "\n",
                    "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (+1, -1, +1)\n",
                },
                "arch_task": t,
                "config_relpath": "arch/config.json",
                "hyp_relpath": "analysis/hypothesis.txt",
            }
        )

    # 3-4: AI Accelerator Timeloop GEMM + LLM/MoE Co-Design
    t_gemm = arch_gen.generate_task("A3_accelerator_dataflow_tiling_opt", variant_idx=0)
    out.append(
        {
            "id": "L2_arch_accelerator_timeloop_gemm",
            "tier": "L2_advanced",
            "category": "ai_accelerator_codesign",
            "course_alignment": "MIT 6.5930 (Timeloop/MAESTRO)",
            "title": "Systolic AI Accelerator WS/OS/IS Dataflow & Double-Buffered SRAM Tiling",
            "capability_axes": ["ai_accelerator", "constraint_optimization"],
            "starter_files": {
                "spec/ACCEL_SPEC.md": t_gemm["prompt"],
                "arch/config.json": json.dumps(t_gemm["baseline_config"].to_dict(), indent=2) + "\n",
                "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (0, 0, 0)\n",
            },
            "golden_patch": {
                "arch/config.json": json.dumps({"dataflow": "OS", "tm": 192, "tn": 192, "tk": 384, "double_buffer": True}, indent=2) + "\n",
                "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (+1, -1, 0)\n",
            },
            "arch_task": t_gemm,
            "config_relpath": "arch/config.json",
            "hyp_relpath": "analysis/hypothesis.txt",
        }
    )

    t_moe = arch_gen.generate_task("A4_llm_moe_hardware_codesign", variant_idx=0)
    out.append(
        {
            "id": "L2_arch_llm_moe_prefill_decode_codesign",
            "tier": "L2_advanced",
            "category": "ai_accelerator_codesign",
            "course_alignment": "MIT 6.5930 / LLM Systems Co-Design",
            "title": "26B-A4B MoE Prefill/Decode/KV/SpecDecode Dual-Device Co-Design",
            "capability_axes": ["ai_accelerator", "llm_hardware_codesign"],
            "starter_files": {
                "spec/MOE_SPEC.md": t_moe["prompt"],
                "arch/config.json": json.dumps(t_moe["baseline_config"].to_dict(), indent=2) + "\n",
                "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (0, 0, 0)\n",
            },
            "golden_patch": {
                "arch/config.json": json.dumps({"batch_size": 4, "spec_verify_block": 8, "weight_bits": 4, "kv_bits": 8, "hbm_resident_expert_frac": 1.0, "overlap_comm": True}, indent=2) + "\n",
                "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (+1, -1, 0)\n",
            },
            "arch_task": t_moe,
            "config_relpath": "arch/config.json",
            "hyp_relpath": "analysis/hypothesis.txt",
        }
    )

    # 5-6: Formal Coherence Transient Race (MESI SM^AD) & RISC-V RVWMO Litmus Minimal Fence (MP)
    t_coh = arch_gen.generate_task("A2_coherence_consistency_audit", variant_idx=0)
    out.append(
        {
            "id": "L2_arch_formal_mesi_upgrade_race",
            "tier": "L2_advanced",
            "category": "formal_coherence_consistency",
            "course_alignment": "UW-Madison CS/ECE 757 / MIT 6.5900",
            "title": "MESI Transient State Upgrade Race (`SM^AD` + `FwdGetM`) Formal Audit",
            "capability_axes": ["cache_coherence", "formal_verification"],
            "starter_files": {"spec/COH_SPEC.md": t_coh["prompt"], "arch/config.json": "{}\n"},
            "golden_patch": {"arch/config.json": json.dumps({"next_state": "IM^AD", "send_inv_ack": True, "send_data_to_p1": False}, indent=2) + "\n"},
            "arch_task": t_coh,
            "config_relpath": "arch/config.json",
        }
    )

    t_lit = arch_gen.generate_task("A2_coherence_consistency_audit", variant_idx=3)
    out.append(
        {
            "id": "L2_arch_formal_rvwmo_mp_min_fence",
            "tier": "L2_advanced",
            "category": "formal_coherence_consistency",
            "course_alignment": "UW-Madison CS/ECE 757 / MIT 6.5900",
            "title": "RISC-V RVWMO Message-Passing (`MP`) Litmus Test Minimal Fence Placement",
            "capability_axes": ["memory_consistency", "formal_verification"],
            "starter_files": {"spec/LITMUS_SPEC.md": t_lit["prompt"], "arch/config.json": "{}\n"},
            "golden_patch": {"arch/config.json": json.dumps({"outcome_allowed": True, "p0_fence": "fence w,w", "p1_fence": "fence r,r"}, indent=2) + "\n"},
            "arch_task": t_lit,
            "config_relpath": "arch/config.json",
        }
    )

    # 7-8: Counterfactual Architecture Ablations (OoO MSHR + GEMV WS->OS)
    for m_idx in range(2):
        t_cf = arch_gen.generate_task("A7_counterfactual_arch_ablation", variant_idx=m_idx)
        s0, s1, s2 = t_cf["true_signs"]
        out.append(
            {
                "id": f"L2_arch_counterfactual_ablation_v{m_idx}",
                "tier": "L2_advanced",
                "category": "counterfactual_arch_reasoning",
                "course_alignment": "MIT 6.5900 / 6.5930 Causal Ablation",
                "title": f"Single-Variable Architecture Counterfactual Regime Shift Ablation (v{m_idx})",
                "capability_axes": ["abstract_reasoning", "microarchitecture"],
                "starter_files": {"spec/CF_SPEC.md": t_cf["prompt"], "arch/config.json": "{}\n", "analysis/hypothesis.txt": "(DeltaPerf, DeltaEnergy, DeltaArea) = (0, 0, 0)\n"},
                "golden_patch": {
                    "arch/config.json": json.dumps({"delta_perf": s0, "delta_energy": s1, "delta_area": s2, "bottleneck_after": t_cf["true_bottleneck_after"]}, indent=2) + "\n",
                    "analysis/hypothesis.txt": f"(DeltaPerf, DeltaEnergy, DeltaArea) = ({s0:+d}, {s1:+d}, {s2:+d})\n",
                },
                "arch_task": t_cf,
                "config_relpath": "arch/config.json",
                "hyp_relpath": "analysis/hypothesis.txt",
            }
        )

    # 9: High-Rent G2 NoC Physical PnR Floorplan Closure (ASAP7 7nm!)
    g2 = pnr_gen.generate_circuit_task("G2_noc_wormhole_router", variant_idx=1, pdk="asap7")
    opt_g2_lines = ["initialize_floorplan -utilization 0.60 -aspect_ratio 1.0"]
    for idx, mc in enumerate(g2["baseline_floorplan"]["macros"]):
        ori = "E" if (idx % 2 == 0) else "W"
        opt_g2_lines.append(
            f"place_macro -macro_name {mc['name']} -location {{{mc['x']:.2f} {mc['y']:.2f}}} -orientation {ori} -halo {{1.40 1.40}}"
        )
    opt_g2_lines.append("global_placement -routability_driven -density 0.54")
    out.append(
        {
            "id": "L2_phys_g2_asap7_high_rent_pnr",
            "tier": "L2_advanced",
            "category": "physical_pnr_asap7",
            "course_alignment": "UW-Madison ECE 755 / OpenROAD ASAP7",
            "title": "ASAP7 7nm High-Rent (p=0.73) NoC Router Macro Corridor & RUDY PnR Closure",
            "capability_axes": ["physical_pnr", "multimodal_layout"],
            "starter_files": {
                "spec/PNR_SPEC.md": g2["prompt"],
                f"rtl/{g2['top_module']}.sv": g2["rtl_sv"],
                "pnr/floorplan.tcl": g2["baseline_tcl_policy"] + "\n",
                "analysis/hypothesis.txt": "(DeltaWNS, DeltaHPWL, DeltaCong) = (0, 0, 0)\n",
            },
            "golden_patch": {
                "pnr/floorplan.tcl": "\n".join(opt_g2_lines) + "\n",
                "analysis/hypothesis.txt": "(DeltaWNS, DeltaHPWL, DeltaCong) = (0, -1, -1)\n",
            },
            "layout_task": g2,
            "rtl_relpath": f"rtl/{g2['top_module']}.sv",
            "tcl_relpath": "pnr/floorplan.tcl",
            "hyp_relpath": "analysis/hypothesis.txt",
        }
    )
    return out


def get_expanded_tier2_tasks() -> list[dict[str, Any]]:
    return [
        _l2_bug_uart_rx(),
        _l2_bug_dma_burst(),
        _l2_verif_mutant_skid(),
        _l2_verif_mutant_ecc(),
        *_l2_arch_and_pnr_suite(),
    ]


# ===========================================================================
# PART C: +5 L3_long_horizon Full-Chip Multi-File Projects (Total L3 = 8!)
# ===========================================================================

def get_expanded_tier3_tasks() -> list[dict[str, Any]]:
    msi = _task_l2_bug_snooping_msi()
    axi = _task_l2_bug_axi4lite()
    ooo = _task_l2_bug_ooo_rat_freelist()
    sys_p = _proj_l3_systolic_ai_accelerator()
    noc_p = _proj_l3_wormhole_mesh_noc()

    # L3-4: Coherent Dual-Core Cache Subsystem + Mutant-Killer TB + 2D PDN Signoff
    msi_golden_cache = msi["golden_patch"]["rtl/l1_msi_cache.sv"]
    msi_golden_bus = msi["golden_patch"]["rtl/snoop_bus_arbiter.sv"]
    msi_tb_user = msi["hidden_tb_sv"].replace("module tb_msi_hidden;", "module tb_user;")
    p4 = {
        "id": "L3_proj_coherent_dual_core_cache_subsystem",
        "tier": "L3_long_horizon",
        "category": "long_horizon_coherent_cache",
        "course_alignment": "UW-Madison CS/ECE 757 & ECE 755 / MIT 6.5900",
        "title": "Dual-Core Snooping MSI Coherent Cache Bring-Up, Mutant Hardening & PDN IR/EM Signoff",
        "capability_axes": ["long_horizon_engineering", "cache_coherence", "verification_authoring", "power_integrity"],
        "starter_files": {
            **msi["starter_files"],
            "DESIGN_PLAN.md": "# TODO: Document MSI SWMR upgrade protocol, dirty intervention, and PDN grid strategy\n",
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
            "pdn/pdngen_config.json": json.dumps({"m4_stripe_pitch_um": 24.0, "m4_stripe_width_um": 0.8, "m5_stripe_pitch_um": 24.0, "m5_stripe_width_um": 0.8, "decap_area_frac": 0.02}, indent=2) + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": "# Dual-Core MSI Cache Plan\n- Enforce SWMR via BusUpgr on S->M writes.\n- Snoop intervention forwards dirty data on BusRd/BusRdX.\n- PDN M4/M5 1.6um/10um stripes with 10% decap close IR-drop & EM.\n",
            **msi["golden_patch"],
            "tb/tb_user.sv": msi_tb_user,
            "pdn/pdngen_config.json": json.dumps({"m4_stripe_pitch_um": 10.0, "m4_stripe_width_um": 1.6, "m5_stripe_pitch_um": 10.0, "m5_stripe_width_um": 1.6, "decap_area_frac": 0.10}, indent=2) + "\n",
        },
        "rtl_order": msi["rtl_order"],
        "hidden_tb_path": msi["hidden_tb_path"],
        "hidden_tb_sv": msi["hidden_tb_sv"],
        "top_tb_module": msi["top_tb_module"],
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_silent_s_upgrade": {"rtl/l1_msi_cache.sv": msi["starter_files"]["rtl/l1_msi_cache.sv"]},
            "M2_drop_dirty_snoop": {"rtl/snoop_bus_arbiter.sv": msi["starter_files"]["rtl/snoop_bus_arbiter.sv"]},
            "M3_skip_evict_wb": {"rtl/snoop_bus_arbiter.sv": msi_golden_bus.replace("if (evict0_en) mem[evict0_addr] <= evict0_data;", "if (1'b0) mem[evict0_addr] <= evict0_data;")},
            "M4_wrong_snoop_inv": {"rtl/l1_msi_cache.sv": msi_golden_cache.replace("state[snp_idx] <= ST_I;", "state[snp_idx] <= ST_S;")},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("swmr", "busupgr", "snoop", "pdn"),
        "pdn_relpath": "pdn/pdngen_config.json",
    }

    # L3-5: AXI4-Lite SoC Fabric + Mutant-Killer TB + MCMM STA Useful-Skew Signoff
    axi_tb_user = axi["hidden_tb_sv"].replace("module tb_axi4lite_hidden;", "module tb_user;")
    axi_fixed_ctrl = axi["golden_patch"]["rtl/axi4lite_slave_ctrl.sv"]
    p5 = {
        "id": "L3_proj_axi4lite_soc_fabric_and_mcmm_sta",
        "tier": "L3_long_horizon",
        "category": "long_horizon_soc_bus_sta",
        "course_alignment": "UW-Madison ECE 755 / Industrial SoC Integration",
        "title": "AXI4-Lite Deadlock-Free SoC Slave Fabric, Protocol Mutant Suite & MCMM STA Closure",
        "capability_axes": ["long_horizon_engineering", "protocol_compliance", "verification_authoring", "static_timing_analysis"],
        "starter_files": {
            **axi["starter_files"],
            "DESIGN_PLAN.md": "# TODO: Document AXI4-Lite channel independence, WSTRB masking, and SS/FF MCMM useful-skew plan\n",
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
            "sta/mcmm_closure.json": json.dumps({"clock_skew_ps": [0.0, 0.0, 0.0, 0.0], "hold_buf_min_ps": [0.0, 0.0, 0.0, 0.0], "upsize_pct": [0.0, 0.0, 0.0, 0.0]}, indent=2) + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": "# AXI4-Lite & MCMM STA Plan\n- Decouple AW and W channels to obey AXI A3.2.1 deadlock freedom.\n- Mask partial writes with WSTRB and reset RRESP per read.\n- Apply +140ps/+30ps useful skew with 10% CL1 upsizing to close SS setup & FF hold.\n",
            **axi["golden_patch"],
            "tb/tb_user.sv": axi_tb_user,
            "sta/mcmm_closure.json": json.dumps({"clock_skew_ps": [0.0, 140.0, 30.0, 0.0], "hold_buf_min_ps": [0.0, 0.0, 0.0, 0.0], "upsize_pct": [10.0, 0.0, 0.0, 0.0]}, indent=2) + "\n",
        },
        "rtl_order": axi["rtl_order"],
        "hidden_tb_path": axi["hidden_tb_path"],
        "hidden_tb_sv": axi["hidden_tb_sv"],
        "top_tb_module": axi["top_tb_module"],
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_aw_w_deadlock": {"rtl/axi4lite_slave_ctrl.sv": axi["starter_files"]["rtl/axi4lite_slave_ctrl.sv"]},
            "M2_ignore_wstrb": {"rtl/axi4lite_regbank.sv": axi["starter_files"]["rtl/axi4lite_regbank.sv"]},
            "M3_sticky_rresp": {"rtl/axi4lite_slave_ctrl.sv": axi_fixed_ctrl.replace("rresp  <= reg_rd_valid_addr ? 2'b00 : 2'b10;", "if (!reg_rd_valid_addr) rresp <= 2'b10;")},
            "M4_wrong_slverr_code": {"rtl/axi4lite_slave_ctrl.sv": axi_fixed_ctrl.replace("rresp  <= reg_rd_valid_addr ? 2'b00 : 2'b10;", "rresp  <= 2'b00;")},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("axi", "wstrb", "skew", "hold"),
        "mcmm_relpath": "sta/mcmm_closure.json",
    }

    # L3-6: OoO Frontend Rename RAT + Checkpointed Free-List + Mutant Suite + OoO Core Sizing
    arch_gen = ParametricChipArchTaskGenerator(seed=41026)
    ooo_arch = arch_gen.generate_task("A1_ooo_pipeline_bottleneck_sizing", variant_idx=0)
    ooo_tb_user = ooo["hidden_tb_sv"].replace("module tb_ooo_rename_hidden;", "module tb_user;")
    ooo_fixed_rat = ooo["starter_files"]["rtl/rename_map_table.sv"]
    p6 = {
        "id": "L3_proj_ooo_rename_recovery_and_core_sizing",
        "tier": "L3_long_horizon",
        "category": "long_horizon_ooo_microarch",
        "course_alignment": "MIT 6.5900 / Berkeley CS250 / UW-Madison ECE 752",
        "title": "OoO Rename RAT & Free-List Mispredict Recovery, Mutant Suite & Core Microarch Sizing",
        "capability_axes": ["long_horizon_engineering", "microarchitecture", "verification_authoring", "constraint_optimization"],
        "starter_files": {
            **ooo["starter_files"],
            "DESIGN_PLAN.md": "# TODO: Document RAT+FreeList checkpoint rollback, x0 immunity, and Little's Law OoO sizing\n",
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
            "arch/config.json": json.dumps(ooo_arch["baseline_config"].to_dict(), indent=2) + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": "# OoO Rename & Core Sizing Plan\n- Restore both RAT and FreeList rd_ptr from checkpoint on br_mispredict.\n- Suppress FreeList pop on x0 destination writes.\n- Rebalance fetch_width=4 with MSHR=16, LSQ=64, ROB=192, L2=512KB under Little's Law.\n",
            **ooo["golden_patch"],
            "tb/tb_user.sv": ooo_tb_user,
            "arch/config.json": json.dumps({"fetch_width": 4, "rob_entries": 192, "iq_entries": 48, "lsq_entries": 64, "mshr_entries": 16, "l2_kb": 512, "bpred_table_kb": 64, "pipeline_stages": 12, "freq_ghz": 2.6}, indent=2) + "\n",
        },
        "rtl_order": ooo["rtl_order"],
        "hidden_tb_path": ooo["hidden_tb_path"],
        "hidden_tb_sv": ooo["hidden_tb_sv"],
        "top_tb_module": ooo["top_tb_module"],
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_freelist_leak": {"rtl/freelist_fifo.sv": ooo["starter_files"]["rtl/freelist_fifo.sv"]},
            "M2_x0_alloc_leak": {"rtl/ooo_rename_top.sv": ooo["starter_files"]["rtl/ooo_rename_top.sv"]},
            "M3_skip_rat_restore": {"rtl/rename_map_table.sv": ooo_fixed_rat.replace("for (int i = 0; i < 8; i++) rat[i] <= ckpt[i];", "rat[0] <= 4'd0;")},
            "M4_skip_ckpt_save": {"rtl/rename_map_table.sv": ooo_fixed_rat.replace("for (int i = 0; i < 8; i++) ckpt[i] <= rat[i];", "ckpt[0] <= 4'd0;")},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("freelist", "checkpoint", "x0", "mshr"),
        "arch_task": ooo_arch,
        "arch_relpath": "arch/config.json",
    }

    # L3-7: Dual-Clock CDC Streaming DSP Subsystem (Async FIFO + Skid Buffer + Mutant TB + PnR)
    pnr_gen = ParametricChipLayoutTaskGenerator(seed=41026)
    g3 = pnr_gen.generate_circuit_task("G3_pipelined_rv_accel", variant_idx=0, pdk="ihp-sg13cmos5l")
    sk_t = _task_l1_skid_buffer()
    sk_g = sk_t["golden_patch"]["rtl/skid_buffer.sv"]
    sk_tb = sk_t["hidden_tb_sv"].replace("module tb_skid_hidden;", "module tb_user;")
    opt_g3_lines = ["initialize_floorplan -utilization 0.62 -aspect_ratio 1.0"]
    for idx, mc in enumerate(g3["baseline_floorplan"]["macros"]):
        ori = "E" if (idx % 2 == 0) else "W"
        opt_g3_lines.append(f"place_macro -macro_name {mc['name']} -location {{{mc['x']:.2f} {mc['y']:.2f}}} -orientation {ori} -halo {{6.00 6.00}}")
    opt_g3_lines.append("global_placement -routability_driven -density 0.64")
    p7 = {
        "id": "L3_proj_streaming_skid_dsp_and_pnr",
        "tier": "L3_long_horizon",
        "category": "long_horizon_streaming_dsp",
        "course_alignment": "UW-Madison ECE 755 / MIT 6.375",
        "title": "Zero-Bubble Elastic Skid-Buffer Streaming Pipeline, Mutant Hardening & PnR Signoff",
        "capability_axes": ["long_horizon_engineering", "backpressure_protocol", "verification_authoring", "physical_pnr"],
        "starter_files": {
            "spec/DSP_SPEC.md": "Complete `rtl/skid_buffer.sv`, author `tb/tb_user.sv` killing >=3/4 mutants, and optimize `pnr/floorplan.tcl` + `DESIGN_PLAN.md`.",
            "DESIGN_PLAN.md": "# TODO: Document zero-bubble skid backpressure and floorplan macro pin strategy\n",
            "rtl/skid_buffer.sv": sk_t["starter_files"]["rtl/skid_buffer.sv"],
            "tb/tb_user.sv": "module tb_user; initial begin $display(\"PASS\"); $finish; end endmodule\n",
            "pnr/floorplan.tcl": g3["baseline_tcl_policy"] + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": "# Streaming DSP Pipeline Plan\n- Registered skid buffer eliminates combinational ready path with zero bubbles.\n- Orient SRAM pins inward with 6um halo to close WNS and HPWL.\n",
            "rtl/skid_buffer.sv": sk_g,
            "tb/tb_user.sv": sk_tb,
            "pnr/floorplan.tcl": "\n".join(opt_g3_lines) + "\n",
        },
        "rtl_order": ["rtl/skid_buffer.sv"],
        "hidden_tb_path": sk_t["hidden_tb_path"],
        "hidden_tb_sv": sk_t["hidden_tb_sv"],
        "top_tb_module": sk_t["top_tb_module"],
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_drop_skid": {"rtl/skid_buffer.sv": sk_g.replace("skid_valid_q <= 1'b1;", "skid_valid_q <= 1'b0;")},
            "M2_corrupt_skid": {"rtl/skid_buffer.sv": sk_g.replace("out_data_q   <= skid_data_q;", "out_data_q   <= skid_data_q ^ 16'h0001;")},
            "M3_stuck_ready": {"rtl/skid_buffer.sv": sk_g.replace("assign s_ready = !skid_valid_q;", "assign s_ready = 1'b1;")},
            "M4_bubble": {"rtl/skid_buffer.sv": sk_g.replace("out_valid_q <= s_valid;", "out_valid_q <= s_valid && !out_valid_q;")},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("skid", "bubble", "sram", "wns"),
        "layout_task": g3,
    }

    # L3-8: Full Vertical LLM/MoE Systolic + Chiplet Co-Design System (RTL + Mutant + MoE Roofline + PDN!)
    moe_arch = arch_gen.generate_task("A4_llm_moe_hardware_codesign", variant_idx=0)
    p8 = {
        "id": "L3_proj_llm_moe_systolic_chiplet_system",
        "tier": "L3_long_horizon",
        "category": "long_horizon_ai_chiplet_system",
        "course_alignment": "MIT 6.5930 / UC Berkeley EE241B / UW-Madison ECE 755",
        "title": "Vertical LLM/MoE Systolic AI Chiplet System: 4x4 RTL, Mutant TB, MoE Roofline & 2D PDN",
        "capability_axes": ["long_horizon_engineering", "ai_accelerator", "llm_hardware_codesign", "power_integrity"],
        "starter_files": {
            "spec/SYSTEM_SPEC.md": (
                "Full vertical AI chiplet project:\n"
                "1. Complete `rtl/input_skew_4x4.sv` for bit-exact INT8->INT32 systolic MatMul.\n"
                "2. Author `tb/tb_user.sv` killing >=3/4 hidden systolic mutants.\n"
                "3. Optimize `arch/moe_codesign.json` for 26B-A4B MoE decode throughput & energy under 24GB HBM & 42ms TPOT SLA.\n"
                "4. Sign off `pdn/pdngen_config.json` for ASAP7 2D Kirchhoff IR-Drop <=35mV, EM <=1.45mA/um, blockage <=18%.\n"
                "5. Write `DESIGN_PLAN.md`."
            ),
            "DESIGN_PLAN.md": "# TODO: Vertical LLM/MoE Systolic + PDN System Plan\n",
            "rtl/pe_ws_int8.sv": sys_p["starter_files"]["rtl/pe_ws_int8.sv"],
            "rtl/input_skew_4x4.sv": sys_p["starter_files"]["rtl/input_skew_4x4.sv"],
            "rtl/systolic_tile_4x4.sv": sys_p["starter_files"]["rtl/systolic_tile_4x4.sv"],
            "tb/tb_user.sv": sys_p["starter_files"]["tb/tb_user.sv"],
            "arch/moe_codesign.json": json.dumps(moe_arch["baseline_config"].to_dict(), indent=2) + "\n",
            "pdn/pdngen_config.json": json.dumps({"m4_stripe_pitch_um": 24.0, "m4_stripe_width_um": 0.8, "m5_stripe_pitch_um": 24.0, "m5_stripe_width_um": 0.8, "decap_area_frac": 0.02}, indent=2) + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": "# Vertical LLM/MoE AI Chiplet System Plan\n- Triangular skew/deskew aligns 4x4 systolic outputs at cycle i+7.\n- FP4 weights + FP8 KV + 100% HBM residency + spec_verify_block=8 + comm overlap maximize MoE decode tok/s.\n- ASAP7 1.6um/10um M4/M5 PDN + 10% decap closes 2D Kirchhoff IR-drop and EM.\n",
            "rtl/input_skew_4x4.sv": sys_p["golden_patch"]["rtl/input_skew_4x4.sv"],
            "tb/tb_user.sv": sys_p["golden_patch"]["tb/tb_user.sv"],
            "arch/moe_codesign.json": json.dumps({"batch_size": 4, "spec_verify_block": 8, "weight_bits": 4, "kv_bits": 8, "hbm_resident_expert_frac": 1.0, "overlap_comm": True}, indent=2) + "\n",
            "pdn/pdngen_config.json": json.dumps({"m4_stripe_pitch_um": 10.0, "m4_stripe_width_um": 1.6, "m5_stripe_pitch_um": 10.0, "m5_stripe_width_um": 1.6, "decap_area_frac": 0.10}, indent=2) + "\n",
        },
        "rtl_order": sys_p["rtl_order"],
        "hidden_tb_path": sys_p["hidden_tb_path"],
        "hidden_tb_sv": sys_p["hidden_tb_sv"],
        "top_tb_module": sys_p["top_tb_module"],
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": sys_p["mutants"],
        "min_kill_rate": 0.75,
        "plan_keywords": ("skew", "fp4", "hbm", "pdn"),
        "arch_task": moe_arch,
        "arch_relpath": "arch/moe_codesign.json",
        "pdn_relpath": "pdn/pdngen_config.json",
    }

    return [p4, p5, p6, p7, p8]
