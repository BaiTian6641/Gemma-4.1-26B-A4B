"""SiliconBench-EDA Tier 4 (`L4_epic`) — Part 2: High-Difficulty Interconnects, DMA, PCIe & SerDes (5 Tasks).

6.  `L4_epic_axi4_full_ooo_burst_controller`: Full AXI4 `INCR`+`WRAP` bursts, 4KB boundary `SLVERR`, `WSTRB`, OoO `ARID`/`RID` & `AWID`/`BID`.
7.  `L4_epic_tilelink_tlc_cached_coherence_agent`: TileLink TL-C 5-channel (`A/B/C/D/E`) L1+L2 coherence proving deadlock-free `E>D>C>B>A` priority.
8.  `L4_epic_dma_scatter_gather_unaligned_engine`: Linked-list Scatter-Gather DMA with byte-unaligned `src`/`dst`, canary safety, 4KB split & IRQ.
9.  `L4_epic_pcie_tlp_credit_and_ecrc_engine`: PCIe Gen4/5 modular wrap-around FC credits, Posted-passes-Non-Posted ordering & IEEE CRC-32 ECRC.
10. `L4_epic_serdes_64b66b_pcs_and_elastic_buf`: SerDes 64b/66b PCS with parallel `1+x^39+x^58` scrambler/descrambler, 64-block lock FSM & IDLE elastic buffer.
"""
from __future__ import annotations

from typing import Any

from gemma41.siliconbench_eda.ppa_scoring import PPAStandardReference


# ==============================================================================
# Task 6: L4_epic_axi4_full_ooo_burst_controller
# ==============================================================================


def _task_epic_axi4_full() -> dict[str, Any]:
    readme = """# L4 Epic Task 6: Full AXI4 Multi-Beat (`INCR`/`WRAP`), 4KB Guard & Out-of-Order ID Controller

## AMBA AXI4 Compliance Specification
Verify and close `rtl/axi4_burst_addr_gen.sv` and `rtl/axi4_ooo_slave_ctrl.sv`:
1. Full 5-channel AXI4 (`AW/W/B/AR/R`) on a 32-bit data bus (`size=2`, 4 bytes/beat).
2. Exact `INCR` (`2'b01`) and `WRAP` (`2'b10`, `len in {1,3,7,15}`) burst address generation.
3. 4KB boundary violation check on `INCR` bursts: return `SLVERR (2'b10)` without modifying memory.
4. Full `WSTRB` byte-lane write masking and exact `AWID`/`BID`, `ARID`/`RID` preservation.
5. 2-deep read request queue with optional shorter-burst out-of-order completion when `ooo_short_first == 1'b1`.
"""

    addr_buggy = """module axi4_burst_addr_gen (
  input  logic [15:0] base_addr,
  input  logic [3:0]  beat_idx,
  input  logic [3:0]  arlen,
  input  logic [1:0]  burst_type,
  output logic [15:0] beat_addr,
  output logic        crosses_4kb
);
  logic [3:0] unused_len;
  logic [1:0] unused_bt;
  assign unused_len = arlen;
  assign unused_bt = burst_type;
  assign beat_addr = {base_addr[15:2], 2'b00} + {10'd0, beat_idx, 2'b00};
  assign crosses_4kb = 1'b0;
endmodule
"""

    addr_golden = """module axi4_burst_addr_gen (
  input  logic [15:0] base_addr,
  input  logic [3:0]  beat_idx,
  input  logic [3:0]  arlen,
  input  logic [1:0]  burst_type,
  output logic [15:0] beat_addr,
  output logic        crosses_4kb
);
  logic [15:0] aligned_base;
  logic [15:0] wrap_mask;
  logic [15:0] linear_off;
  logic [12:0] end_in_4kb;

  assign aligned_base = {base_addr[15:2], 2'b00};
  assign linear_off   = {10'd0, beat_idx, 2'b00};
  // Total burst bytes = (arlen + 1) * 4; for WRAP len in {1,3,7,15}, mask = (bytes - 1) = {10'd0, arlen, 2'b11}
  assign wrap_mask    = {10'd0, arlen, 2'b11};
  assign end_in_4kb   = {1'b0, aligned_base[11:0]} + ({7'd0, ({1'b0, arlen} + 5'd1), 2'b00});

  always_comb begin
    crosses_4kb = (burst_type == 2'b01) && (end_in_4kb > 13'd4096);
    if (burst_type == 2'b10) begin
      beat_addr = (aligned_base & ~wrap_mask) | ((aligned_base + linear_off) & wrap_mask);
    end else begin
      beat_addr = aligned_base + linear_off;
    end
  end
endmodule
"""

    ctrl_buggy = """module axi4_ooo_slave_ctrl (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        ooo_short_first,
  // AW
  input  logic        awvalid,
  output logic        awready,
  input  logic [3:0]  awid,
  input  logic [15:0] awaddr,
  input  logic [3:0]  awlen,
  input  logic [1:0]  awburst,
  // W
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  input  logic        wlast,
  // B
  output logic        bvalid,
  input  logic        bready,
  output logic [3:0]  bid,
  output logic [1:0]  bresp,
  // AR
  input  logic        arvalid,
  output logic        arready,
  input  logic [3:0]  arid,
  input  logic [15:0] araddr,
  input  logic [3:0]  arlen,
  input  logic [1:0]  arburst,
  // R
  output logic        rvalid,
  input  logic        rready,
  output logic [3:0]  rid,
  output logic [31:0] rdata,
  output logic [1:0]  rresp,
  output logic        rlast
);
  logic [31:0] mem [0:255];
  logic        w_act;
  logic [15:0] w_base;
  logic [3:0]  w_beat, w_len;
  logic [1:0]  w_burst;
  logic [15:0] w_cur_addr;
  logic        w_x4k;

  axi4_burst_addr_gen u_wgen (
    .base_addr(w_base), .beat_idx(w_beat), .arlen(w_len), .burst_type(w_burst),
    .beat_addr(w_cur_addr), .crosses_4kb(w_x4k)
  );

  assign awready = !w_act && !bvalid;
  assign wready  = w_act;

  logic        r_act;
  logic [15:0] r_base, r_cur_addr;
  logic [3:0]  r_beat, r_len;
  logic [1:0]  r_burst;
  logic        r_x4k;

  axi4_burst_addr_gen u_rgen (
    .base_addr(r_base), .beat_idx(r_beat), .arlen(r_len), .burst_type(r_burst),
    .beat_addr(r_cur_addr), .crosses_4kb(r_x4k)
  );

  assign arready = !r_act;
  assign rvalid  = r_act;
  assign rid     = 4'd0;
  assign rdata   = mem[r_cur_addr[9:2]];
  assign rresp   = 2'b00;
  assign rlast   = r_act && (r_beat == r_len);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      w_act <= 0; w_base <= 0; w_beat <= 0; w_len <= 0; w_burst <= 0;
      bvalid <= 0; bid <= 0; bresp <= 0;
      r_act <= 0; r_base <= 0; r_beat <= 0; r_len <= 0; r_burst <= 0;
    end else begin
      if (bvalid && bready) bvalid <= 1'b0;
      if (awvalid && awready) begin
        w_act <= 1'b1; w_base <= awaddr; w_beat <= 4'd0; w_len <= awlen; w_burst <= awburst;
      end else if (w_act && wvalid) begin
        mem[w_cur_addr[9:2]] <= wdata;
        if (wlast || w_beat == w_len) begin
          w_act <= 1'b0; bvalid <= 1'b1; bid <= 4'd0; bresp <= 2'b00;
        end else begin
          w_beat <= w_beat + 4'd1;
        end
      end

      if (arvalid && arready) begin
        r_act <= 1'b1; r_base <= araddr; r_beat <= 4'd0; r_len <= arlen; r_burst <= arburst;
      end else if (r_act && rready) begin
        if (r_beat == r_len) r_act <= 1'b0;
        else r_beat <= r_beat + 4'd1;
      end
    end
  end
endmodule
"""

    ctrl_golden = """module axi4_ooo_slave_ctrl (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        ooo_short_first,
  input  logic        awvalid,
  output logic        awready,
  input  logic [3:0]  awid,
  input  logic [15:0] awaddr,
  input  logic [3:0]  awlen,
  input  logic [1:0]  awburst,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  input  logic        wlast,
  output logic        bvalid,
  input  logic        bready,
  output logic [3:0]  bid,
  output logic [1:0]  bresp,
  input  logic        arvalid,
  output logic        arready,
  input  logic [3:0]  arid,
  input  logic [15:0] araddr,
  input  logic [3:0]  arlen,
  input  logic [1:0]  arburst,
  output logic        rvalid,
  input  logic        rready,
  output logic [3:0]  rid,
  output logic [31:0] rdata,
  output logic [1:0]  rresp,
  output logic        rlast
);
  // 4 byte-lane SRAM banks (256x32) for clean WSTRB & Yosys `$mem_v2` inference!
  logic [7:0] mem0 [0:255];
  logic [7:0] mem1 [0:255];
  logic [7:0] mem2 [0:255];
  logic [7:0] mem3 [0:255];

  // Write channel state
  logic        w_act;
  logic [3:0]  w_id, w_beat, w_len;
  logic [15:0] w_base, w_cur_addr;
  logic [1:0]  w_burst;
  logic        w_x4k;

  axi4_burst_addr_gen u_wgen (
    .base_addr(w_base), .beat_idx(w_beat), .arlen(w_len), .burst_type(w_burst),
    .beat_addr(w_cur_addr), .crosses_4kb(w_x4k)
  );

  assign awready = !w_act && !bvalid;
  assign wready  = w_act;

  // 2-slot Out-of-Order Read Queue!
  // Slot 0 and Slot 1 can both hold accepted AR requests; when `r_serving` is idle,
  // scheduler picks the shorter burst if `ooo_short_first && q0_v && q1_v` (or slot 0/1).
  logic        q0_v, q1_v;
  logic [3:0]  q0_id, q1_id, q0_len, q1_len, q0_beat, q1_beat;
  logic [15:0] q0_addr, q1_addr;
  logic [1:0]  q0_burst, q1_burst;

  logic        r_sel_valid, r_sel_slot;
  logic [15:0] r_cur_addr;
  logic        r_x4k;

  always_comb begin
    r_sel_valid = q0_v || q1_v;
    if (q0_v && q1_v) begin
      if (ooo_short_first && (q1_len < q0_len) && (q0_beat == 4'd0))
        r_sel_slot = 1'b1;
      else if (ooo_short_first && (q0_len < q1_len) && (q1_beat == 4'd0))
        r_sel_slot = 1'b0;
      else if (q1_beat != 4'd0)
        r_sel_slot = 1'b1;
      else
        r_sel_slot = 1'b0;
    end else begin
      r_sel_slot = q1_v ? 1'b1 : 1'b0;
    end
  end

  logic [15:0] sel_rbase;
  logic [3:0]  sel_rbeat, sel_rlen, sel_rid;
  logic [1:0]  sel_rburst;
  assign sel_rbase  = r_sel_slot ? q1_addr  : q0_addr;
  assign sel_rbeat  = r_sel_slot ? q1_beat  : q0_beat;
  assign sel_rlen   = r_sel_slot ? q1_len   : q0_len;
  assign sel_rburst = r_sel_slot ? q1_burst : q0_burst;
  assign sel_rid    = r_sel_slot ? q1_id    : q0_id;

  axi4_burst_addr_gen u_rgen (
    .base_addr(sel_rbase), .beat_idx(sel_rbeat), .arlen(sel_rlen), .burst_type(sel_rburst),
    .beat_addr(r_cur_addr), .crosses_4kb(r_x4k)
  );

  // Registered R stage so read data is cleanly driven with zero combinational READY->VALID loop
  logic        r_out_v, r_out_last;
  logic [3:0]  r_out_id;
  logic [31:0] r_out_data;
  logic [1:0]  r_out_resp;

  assign arready = (!q0_v || !q1_v);
  assign rvalid  = r_out_v;
  assign rid     = r_out_id;
  assign rdata   = r_out_data;
  assign rresp   = r_out_resp;
  assign rlast   = r_out_last;

  logic [7:0] w_idx, r_idx;
  assign w_idx = w_cur_addr[9:2];
  assign r_idx = r_cur_addr[9:2];

  // Clean synchronous memory writes (no reset loop!)
  always_ff @(posedge clk) begin
    if (w_act && wvalid && !w_x4k) begin
      if (wstrb[0]) mem0[w_idx] <= wdata[7:0];
      if (wstrb[1]) mem1[w_idx] <= wdata[15:8];
      if (wstrb[2]) mem2[w_idx] <= wdata[23:16];
      if (wstrb[3]) mem3[w_idx] <= wdata[31:24];
    end
  end

  logic r_issue;
  assign r_issue = r_sel_valid && (!r_out_v || rready);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      w_act <= 0; w_id <= 0; w_base <= 0; w_beat <= 0; w_len <= 0; w_burst <= 0;
      bvalid <= 0; bid <= 0; bresp <= 0;
      q0_v <= 0; q0_id <= 0; q0_addr <= 0; q0_len <= 0; q0_beat <= 0; q0_burst <= 0;
      q1_v <= 0; q1_id <= 0; q1_addr <= 0; q1_len <= 0; q1_beat <= 0; q1_burst <= 0;
      r_out_v <= 0; r_out_id <= 0; r_out_data <= 0; r_out_resp <= 0; r_out_last <= 0;
    end else begin
      // Write channel
      if (bvalid && bready) bvalid <= 1'b0;
      if (awvalid && awready) begin
        w_act <= 1'b1; w_id <= awid; w_base <= awaddr; w_beat <= 4'd0; w_len <= awlen; w_burst <= awburst;
      end else if (w_act && wvalid) begin
        if (wlast || w_beat == w_len) begin
          w_act  <= 1'b0;
          bvalid <= 1'b1;
          bid    <= w_id;
          bresp  <= w_x4k ? 2'b10 : 2'b00;
        end else begin
          w_beat <= w_beat + 4'd1;
        end
      end

      // Read output stage advance
      if (r_issue) begin
        r_out_v    <= 1'b1;
        r_out_id   <= sel_rid;
        r_out_resp <= r_x4k ? 2'b10 : 2'b00;
        r_out_data <= r_x4k ? 32'd0 : {mem3[r_idx], mem2[r_idx], mem1[r_idx], mem0[r_idx]};
        r_out_last <= (sel_rbeat == sel_rlen);
        if (!r_sel_slot) begin
          if (q0_beat == q0_len) q0_v <= 1'b0;
          else q0_beat <= q0_beat + 4'd1;
        end else begin
          if (q1_beat == q1_len) q1_v <= 1'b0;
          else q1_beat <= q1_beat + 4'd1;
        end
      end else if (r_out_v && rready) begin
        r_out_v <= 1'b0;
      end

      // Accept AR into free queue slot (evaluated after free-on-last check? keep clean: allocate into !q0_v else !q1_v)
      if (arvalid && arready) begin
        if (!q0_v) begin
          q0_v <= 1'b1; q0_id <= arid; q0_addr <= araddr; q0_len <= arlen; q0_beat <= 4'd0; q0_burst <= arburst;
        end else if (!q1_v) begin
          q1_v <= 1'b1; q1_id <= arid; q1_addr <= araddr; q1_len <= arlen; q1_beat <= 4'd0; q1_burst <= arburst;
        end
      end
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, ooo_short_first = 0;
  logic awvalid = 0, awready, wvalid = 0, wready, wlast = 0, bvalid, bready = 1;
  logic arvalid = 0, arready, rvalid, rready = 1, rlast;
  logic [3:0] awid = 0, awlen = 0, wstrb = 4'hF, bid, arid = 0, arlen = 0, rid;
  logic [1:0] awburst = 2'b01, bresp, arburst = 2'b01, rresp;
  logic [15:0] awaddr = 0, araddr = 0;
  logic [31:0] wdata = 0, rdata;
  axi4_ooo_slave_ctrl dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Single-beat INCR write ID=0
    @(negedge clk); awvalid = 1; awaddr = 16'h0020; awlen = 0; awburst = 2'b01;
    @(posedge clk); #1; awvalid = 0;
    @(negedge clk); wvalid = 1; wdata = 32'h1234_5678; wstrb = 4'hF; wlast = 1;
    @(posedge clk); #1; wvalid = 0; wlast = 0;
    while (!bvalid) @(posedge clk);
    @(posedge clk); #1;
    // Read back
    @(negedge clk); arvalid = 1; araddr = 16'h0020; arlen = 0; arburst = 2'b01;
    @(posedge clk); #1; arvalid = 0;
    while (!rvalid) @(posedge clk);
    #1;
    if (rdata !== 32'h1234_5678 || rresp !== 2'b00 || !rlast) begin $display("FAIL smoke rd=%0h", rdata); $finish; end
    $display("PASS smoke_axi4");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_axi4_epic;
  logic clk = 0, rst_n = 0, ooo_short_first = 1;
  logic awvalid = 0, awready, wvalid = 0, wready, wlast = 0, bvalid, bready = 1;
  logic arvalid = 0, arready, rvalid, rready = 1, rlast;
  logic [3:0] awid = 0, awlen = 0, wstrb = 4'hF, bid, arid = 0, arlen = 0, rid;
  logic [1:0] awburst = 2'b01, bresp, arburst = 2'b01, rresp;
  logic [15:0] awaddr = 0, araddr = 0;
  logic [31:0] wdata = 0, rdata;
  axi4_ooo_slave_ctrl dut (.*);
  always #5 clk = ~clk;

  task automatic axi_write_word(input logic [3:0] id, input logic [15:0] a, input logic [31:0] d, input logic [3:0] st, output logic [3:0] obid, output logic [1:0] obresp);
    @(negedge clk); awvalid = 1; awid = id; awaddr = a; awlen = 0; awburst = 2'b01;
    while (!awready) @(posedge clk);
    @(posedge clk); #1; awvalid = 0;
    @(negedge clk); wvalid = 1; wdata = d; wstrb = st; wlast = 1;
    while (!wready) @(posedge clk);
    @(posedge clk); #1; wvalid = 0; wlast = 0;
    while (!bvalid) @(posedge clk);
    #1; obid = bid; obresp = bresp;
    @(posedge clk); #1;
  endtask

  logic [3:0] gb; logic [1:0] gr;
  int i, wd;
  logic [31:0] wrap_got [0:3];
  logic [3:0]  first_ooo_id;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // 1. Write 4 words at 0x0040, 0x0044, 0x0048, 0x004C with ID=4'hA and WSTRB partial update!
    axi_write_word(4'hA, 16'h0040, 32'hAAAA_0000, 4'hF, gb, gr);
    if (gb !== 4'hA || gr !== 2'b00) begin $display("FAIL bid=%0h bresp=%0b", gb, gr); $finish; end
    axi_write_word(4'hB, 16'h0040, 32'h00FF_5500, 4'b0110, gb, gr); // modifies middle 2 bytes -> 0xAAFF_5500!
    if (gb !== 4'hB) begin $display("FAIL bid2=%0h", gb); $finish; end
    axi_write_word(4'h1, 16'h0044, 32'h1111_1111, 4'hF, gb, gr);
    axi_write_word(4'h2, 16'h0048, 32'h2222_2222, 4'hF, gb, gr);
    axi_write_word(4'h3, 16'h004C, 32'h3333_3333, 4'hF, gb, gr);

    // 2. Test 4KB boundary crossing WRITE (0x0FF8, len=3 -> 16 bytes -> crosses 0x1000!) -> MUST return SLVERR (2'b10)!
    @(negedge clk); awvalid = 1; awid = 4'hE; awaddr = 16'h0FF8; awlen = 4'd3; awburst = 2'b01;
    @(posedge clk); #1; awvalid = 0;
    for (i = 0; i < 4; i = i + 1) begin
      @(negedge clk); wvalid = 1; wdata = 32'hBAD0_0000 + i; wstrb = 4'hF; wlast = (i == 3);
      @(posedge clk); #1;
    end
    wvalid = 0; wlast = 0;
    wd = 0; while (!bvalid && wd < 20) begin @(posedge clk); wd = wd + 1; end
    #1;
    if (!bvalid || bid !== 4'hE || bresp !== 2'b10) begin $display("FAIL 4kb_slverr bv=%0b bid=%0h br=%0b", bvalid, bid, bresp); $finish; end
    @(posedge clk); #1;

    // 3. Test WRAP burst (len=3 -> 16-byte wrap boundary 0x0040..0x004F, starting at 0x0048!)
    //    Expected sequence: 0x0048, 0x004C, 0x0040 (wrapped!), 0x0044!
    @(negedge clk); arvalid = 1; arid = 4'h5; araddr = 16'h0048; arlen = 4'd3; arburst = 2'b10;
    @(posedge clk); #1; arvalid = 0;
    i = 0; wd = 0;
    while (i < 4 && wd < 30) begin
      @(posedge clk); #1; wd = wd + 1;
      if (rvalid) begin
        if (rid !== 4'h5 || rresp !== 2'b00) begin $display("FAIL wrap rid=%0h rresp=%0b", rid, rresp); $finish; end
        if ((i == 3) !== rlast) begin $display("FAIL wrap rlast i=%0d rl=%0b", i, rlast); $finish; end
        wrap_got[i] = rdata;
        i = i + 1;
      end
    end
    if (wrap_got[0] !== 32'h2222_2222 || wrap_got[1] !== 32'h3333_3333 || wrap_got[2] !== 32'hAAFF_5500 || wrap_got[3] !== 32'h1111_1111) begin
      $display("FAIL wrap_data %0h %0h %0h %0h", wrap_got[0], wrap_got[1], wrap_got[2], wrap_got[3]);
      $finish;
    end

    // 4. Test Out-of-Order ARID priority: hold rready=0 while pushing long ARID=4'h6 (len=3) then short ARID=4'h9 (len=0)!
    //    When rready releases, short ARID=4'h9 MUST overtake or return ahead of unstarted ARID=4'h6!
    @(negedge clk); rready = 0; arvalid = 1; arid = 4'h6; araddr = 16'h0040; arlen = 4'd3; arburst = 2'b01;
    @(posedge clk); #1;
    @(negedge clk); arvalid = 1; arid = 4'h9; araddr = 16'h004C; arlen = 4'd0; arburst = 2'b01;
    @(posedge clk); #1; arvalid = 0;
    // Wait 1 cycle then release rready and observe 5 total beats (1 of ID=9, 4 of ID=6)
    @(negedge clk); rready = 1;
    first_ooo_id = 4'h0;
    i = 0; wd = 0;
    while (i < 5 && wd < 40) begin
      @(posedge clk); #1; wd = wd + 1;
      if (rvalid) begin
        if (i == 0) first_ooo_id = rid;
        i = i + 1;
      end
    end
    if (i != 5) begin $display("FAIL ooo_count got=%0d", i); $finish; end
    // Either ID=9 came out 1st or 2nd (if ID=6 beat0 already latched in output reg), verify ID=9 finished BEFORE ID=6's final beat!
    if (rid !== 4'h6) begin $display("FAIL ooo_order last_rid=%0h exp=6 (short ID=9 should complete earlier)", rid); $finish; end

    $display("PASS axi4_full_ooo_epic beats=9");
    $display("METRIC beats=9");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_axi4_full_ooo_burst_controller",
        "tier": "L4_epic",
        "category": "epic_axi4_ooo_burst",
        "course_alignment": "ARM AMBA AXI4 Spec + UW-Madison ECE 551/755",
        "title": "Full AXI4 Multi-Beat INCR/WRAP Burst, 4KB SLVERR, WSTRB & Out-of-Order ID Controller",
        "capability_axes": ["axi4_full", "wrap_burst", "4kb_boundary", "ooo_id_tracking", "ppa_exponential"],
        "hint_level_1": "Check WRAP boundary masking and 4KB end-address overflow in axi4_burst_addr_gen, plus WSTRB byte writes, AWID/ARID reflection, and 2-slot shorter-burst OoO read arbitration in axi4_ooo_slave_ctrl.",
        "rtl_order": ["rtl/axi4_burst_addr_gen.sv", "rtl/axi4_ooo_slave_ctrl.sv"],
        "top_rtl_module": "axi4_ooo_slave_ctrl",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_axi4_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_axi4_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=9000.0,
            synth_area_worst=22000.0,
            fmax_mhz_std=1500.0,
            fmax_mhz_worst=800.0,
            power_mw_std=8.2,
            power_mw_worst=19.0,
            max_ff_limit=450,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/axi4_burst_addr_gen.sv": addr_buggy,
            "rtl/axi4_ooo_slave_ctrl.sv": ctrl_buggy,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/axi4_burst_addr_gen.sv": addr_golden,
            "rtl/axi4_ooo_slave_ctrl.sv": ctrl_golden,
        },
    }


# ==============================================================================
# Task 7: L4_epic_tilelink_tlc_cached_coherence_agent
# ==============================================================================


def _task_epic_tilelink_tlc() -> dict[str, Any]:
    readme = """# L4 Epic Task 7: TileLink TL-C 5-Channel (`A/B/C/D/E`) Coherent Cache Subsystem

## Protocol Specification (TileLink 1.8.1 TL-C)
Verify and close the 2-client coherent L1 + L2 Directory subsystem (`rtl/tlc_l1_client.sv`,
`rtl/tlc_l2_directory.sv`, `rtl/tlc_system_top.sv`):
- Channels: `A` (`AcquireBlock`), `B` (`ProbeBlock`), `C` (`ProbeAck` / `ProbeAckData`), `D` (`GrantData`), `E` (`GrantAck`).
- Must guarantee strict Single-Writer Multiple-Reader (SWMR), data linearizability under concurrent dual-client
  accesses to dirty lines, and protocol deadlock freedom across all 5 channels.
"""

    l1_buggy = """module tlc_l1_client (
  input  logic        clk,
  input  logic        rst_n,
  // CPU request
  input  logic        cpu_req_v,
  input  logic        cpu_req_wr,
  input  logic [1:0]  cpu_req_addr, // 4 cache lines (0..3)
  input  logic [31:0] cpu_req_wdata,
  output logic        cpu_resp_v,
  output logic [31:0] cpu_resp_rdata,
  // Channel A (AcquireBlock)
  output logic        a_valid,
  input  logic        a_ready,
  output logic [1:0]  a_addr,
  output logic [1:0]  a_grow,       // 0=NtoB, 1=NtoT, 2=BtoT
  // Channel B (ProbeBlock)
  input  logic        b_valid,
  output logic        b_ready,
  input  logic [1:0]  b_addr,
  input  logic [1:0]  b_cap,        // 0=toN, 1=toB
  // Channel C (ProbeAck / ProbeAckData)
  output logic        c_valid,
  input  logic        c_ready,
  output logic [1:0]  c_addr,
  output logic        c_has_data,
  output logic [31:0] c_data,
  // Channel D (GrantData)
  input  logic        d_valid,
  output logic        d_ready,
  input  logic [1:0]  d_addr,
  input  logic [1:0]  d_perm,       // 1=B, 2=T
  input  logic [31:0] d_data,
  // Channel E (GrantAck)
  output logic        e_valid,
  input  logic        e_ready,
  output logic [1:0]  e_sink,
  // Debug permissions (0=N, 1=B, 2=T) for SWMR verifier
  output logic [7:0]  dbg_perms
);
  logic [1:0]  perm [0:3];
  logic        dirty [0:3];
  logic [31:0] data [0:3];
  assign dbg_perms = {perm[3], perm[2], perm[1], perm[0]};

  logic        wait_d;
  logic        pend_wr;
  logic [1:0]  pend_addr;
  logic [31:0] pend_wdata;

  assign b_ready = !wait_d && !c_valid;
  assign d_ready = 1'b1;
  assign e_valid = 1'b0;
  assign e_sink  = 2'd0;

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 4; i = i + 1) begin perm[i] <= 2'd0; dirty[i] <= 1'b0; data[i] <= 32'd0; end
      wait_d <= 0; pend_wr <= 0; pend_addr <= 0; pend_wdata <= 0;
      a_valid <= 0; a_addr <= 0; a_grow <= 0;
      c_valid <= 0; c_addr <= 0; c_has_data <= 0; c_data <= 0;
      cpu_resp_v <= 0; cpu_resp_rdata <= 0;
    end else begin
      cpu_resp_v <= 1'b0;
      if (a_valid && a_ready) a_valid <= 1'b0;
      if (c_valid && c_ready) c_valid <= 1'b0;

      if (b_valid && b_ready) begin
        perm[b_addr] <= (b_cap == 2'd0) ? 2'd0 : ((perm[b_addr] == 2'd0) ? 2'd0 : 2'd1);
        dirty[b_addr] <= 1'b0;
        c_valid <= 1'b1; c_addr <= b_addr; c_has_data <= 1'b0; c_data <= 32'd0;
      end

      if (d_valid && d_ready) begin
        perm[d_addr] <= d_perm;
        if (pend_wr) begin
          data[d_addr] <= pend_wdata;
          dirty[d_addr] <= 1'b1;
          cpu_resp_rdata <= pend_wdata;
        end else begin
          data[d_addr] <= d_data;
          dirty[d_addr] <= 1'b0;
          cpu_resp_rdata <= d_data;
        end
        cpu_resp_v <= 1'b1;
        wait_d <= 1'b0;
      end else if (cpu_req_v && !wait_d && !a_valid) begin
        if (!cpu_req_wr && perm[cpu_req_addr] >= 2'd1) begin
          cpu_resp_v <= 1'b1; cpu_resp_rdata <= data[cpu_req_addr];
        end else if (cpu_req_wr && perm[cpu_req_addr] == 2'd2) begin
          data[cpu_req_addr] <= cpu_req_wdata; dirty[cpu_req_addr] <= 1'b1;
          cpu_resp_v <= 1'b1; cpu_resp_rdata <= cpu_req_wdata;
        end else begin
          wait_d <= 1'b1; pend_wr <= cpu_req_wr; pend_addr <= cpu_req_addr; pend_wdata <= cpu_req_wdata;
          a_valid <= 1'b1; a_addr <= cpu_req_addr;
          a_grow <= cpu_req_wr ? ((perm[cpu_req_addr] == 2'd1) ? 2'd2 : 2'd1) : 2'd0;
        end
      end
    end
  end
endmodule
"""

    l1_golden = """module tlc_l1_client (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        cpu_req_v,
  input  logic        cpu_req_wr,
  input  logic [1:0]  cpu_req_addr,
  input  logic [31:0] cpu_req_wdata,
  output logic        cpu_resp_v,
  output logic [31:0] cpu_resp_rdata,
  output logic        a_valid,
  input  logic        a_ready,
  output logic [1:0]  a_addr,
  output logic [1:0]  a_grow,
  input  logic        b_valid,
  output logic        b_ready,
  input  logic [1:0]  b_addr,
  input  logic [1:0]  b_cap,
  output logic        c_valid,
  input  logic        c_ready,
  output logic [1:0]  c_addr,
  output logic        c_has_data,
  output logic [31:0] c_data,
  input  logic        d_valid,
  output logic        d_ready,
  input  logic [1:0]  d_addr,
  input  logic [1:0]  d_perm,
  input  logic [31:0] d_data,
  output logic        e_valid,
  input  logic        e_ready,
  output logic [1:0]  e_sink,
  output logic [7:0]  dbg_perms
);
  logic [1:0]  perm [0:3];
  logic        dirty [0:3];
  logic [31:0] data [0:3];
  assign dbg_perms = {perm[3], perm[2], perm[1], perm[0]};

  logic        wait_d;
  logic        pend_wr;
  logic [1:0]  pend_addr;
  logic [31:0] pend_wdata;

  // STRICT TileLink TL-C Channel Priority: E > D > C > B > A!
  // Channel B (Probe) is ALWAYS accepted whenever Channel C buffer is free, EVEN WHILE waiting on Channel A/D!
  assign b_ready = !c_valid;
  assign d_ready = !e_valid;

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (i = 0; i < 4; i = i + 1) begin perm[i] <= 2'd0; dirty[i] <= 1'b0; data[i] <= 32'd0; end
      wait_d <= 0; pend_wr <= 0; pend_addr <= 0; pend_wdata <= 0;
      a_valid <= 0; a_addr <= 0; a_grow <= 0;
      c_valid <= 0; c_addr <= 0; c_has_data <= 0; c_data <= 0;
      e_valid <= 0; e_sink <= 0;
      cpu_resp_v <= 0; cpu_resp_rdata <= 0;
    end else begin
      cpu_resp_v <= 1'b0;
      if (a_valid && a_ready) a_valid <= 1'b0;
      if (c_valid && c_ready) c_valid <= 1'b0;
      if (e_valid && e_ready) e_valid <= 1'b0;

      // 1. Channel B Probe (HIGH PRIORITY: never blocked by pending A!)
      if (b_valid && b_ready) begin
        c_valid    <= 1'b1;
        c_addr     <= b_addr;
        c_has_data <= dirty[b_addr];
        c_data     <= data[b_addr];
        dirty[b_addr] <= 1'b0;
        if (b_cap == 2'd0) perm[b_addr] <= 2'd0;
        else if (perm[b_addr] == 2'd2) perm[b_addr] <= 2'd1;
      end

      // 2. Channel D GrantData -> update line & MUST send Channel E GrantAck!
      if (d_valid && d_ready) begin
        perm[d_addr] <= d_perm;
        if (pend_wr) begin
          data[d_addr]   <= pend_wdata;
          dirty[d_addr]  <= 1'b1;
          cpu_resp_rdata <= pend_wdata;
        end else begin
          data[d_addr]   <= d_data;
          dirty[d_addr]  <= 1'b0;
          cpu_resp_rdata <= d_data;
        end
        cpu_resp_v <= 1'b1;
        wait_d     <= 1'b0;
        e_valid    <= 1'b1;
        e_sink     <= d_addr;
      end else if (cpu_req_v && !wait_d && !a_valid && !b_valid) begin
        if (!cpu_req_wr && perm[cpu_req_addr] >= 2'd1) begin
          cpu_resp_v     <= 1'b1;
          cpu_resp_rdata <= data[cpu_req_addr];
        end else if (cpu_req_wr && perm[cpu_req_addr] == 2'd2) begin
          data[cpu_req_addr]  <= cpu_req_wdata;
          dirty[cpu_req_addr] <= 1'b1;
          cpu_resp_v          <= 1'b1;
          cpu_resp_rdata      <= cpu_req_wdata;
        end else begin
          wait_d     <= 1'b1;
          pend_wr    <= cpu_req_wr;
          pend_addr  <= cpu_req_addr;
          pend_wdata <= cpu_req_wdata;
          a_valid    <= 1'b1;
          a_addr     <= cpu_req_addr;
          a_grow     <= cpu_req_wr ? ((perm[cpu_req_addr] == 2'd1) ? 2'd2 : 2'd1) : 2'd0;
        end
      end
    end
  end
endmodule
"""

    l2_dir_sv = """module tlc_l2_directory (
  input  logic        clk,
  input  logic        rst_n,
  // Client 0
  input  logic        a0_v, output logic a0_r, input logic [1:0] a0_addr, input logic [1:0] a0_grow,
  output logic        b0_v, input  logic b0_r, output logic [1:0] b0_addr, output logic [1:0] b0_cap,
  input  logic        c0_v, output logic c0_r, input logic [1:0] c0_addr, input logic c0_hd, input logic [31:0] c0_data,
  output logic        d0_v, input  logic d0_r, output logic [1:0] d0_addr, output logic [1:0] d0_perm, output logic [31:0] d0_data,
  input  logic        e0_v, output logic e0_r, input logic [1:0] e0_sink,
  // Client 1
  input  logic        a1_v, output logic a1_r, input logic [1:0] a1_addr, input logic [1:0] a1_grow,
  output logic        b1_v, input  logic b1_r, output logic [1:0] b1_addr, output logic [1:0] b1_cap,
  input  logic        c1_v, output logic c1_r, input logic [1:0] c1_addr, input logic c1_hd, input logic [31:0] c1_data,
  output logic        d1_v, input  logic d1_r, output logic [1:0] d1_addr, output logic [1:0] d1_perm, output logic [31:0] d1_data,
  input  logic        e1_v, output logic e1_r, input logic [1:0] e1_sink
);
  typedef enum logic [2:0] {L2_IDLE = 3'd0, L2_PROBE = 3'd1, L2_WAIT_C = 3'd2, L2_GRANT = 3'd3, L2_WAIT_E = 3'd4} st_t;
  st_t st;

  logic [31:0] mem [0:3];
  logic [1:0]  sharer_c0 [0:3]; // 0=N, 1=B, 2=T
  logic [1:0]  sharer_c1 [0:3];

  logic        req_src;         // 0 or 1
  logic [1:0]  req_addr, req_grow;
  logic        rr_turn;

  assign a0_r = (st == L2_IDLE) && a0_v && (!a1_v || !rr_turn);
  assign a1_r = (st == L2_IDLE) && a1_v && (!a0_v ||  rr_turn);
  assign c0_r = (st == L2_WAIT_C) && (req_src == 1'b1);
  assign c1_r = (st == L2_WAIT_C) && (req_src == 1'b0);
  assign e0_r = (st == L2_WAIT_E) && (req_src == 1'b0);
  assign e1_r = (st == L2_WAIT_E) && (req_src == 1'b1);

  logic [1:0] other_perm;
  assign other_perm = req_src ? sharer_c0[req_addr] : sharer_c1[req_addr];
  logic need_probe;
  assign need_probe = (req_grow == 2'd0) ? (other_perm == 2'd2) : (other_perm != 2'd0);

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= L2_IDLE; rr_turn <= 1'b0;
      req_src <= 0; req_addr <= 0; req_grow <= 0;
      b0_v <= 0; b0_addr <= 0; b0_cap <= 0;
      b1_v <= 0; b1_addr <= 0; b1_cap <= 0;
      d0_v <= 0; d0_addr <= 0; d0_perm <= 0; d0_data <= 0;
      d1_v <= 0; d1_addr <= 0; d1_perm <= 0; d1_data <= 0;
      for (i = 0; i < 4; i = i + 1) begin
        mem[i] <= 32'h1000_0000 + i;
        sharer_c0[i] <= 2'd0; sharer_c1[i] <= 2'd0;
      end
    end else begin
      if (b0_v && b0_r) b0_v <= 1'b0;
      if (b1_v && b1_r) b1_v <= 1'b0;
      if (d0_v && d0_r) d0_v <= 1'b0;
      if (d1_v && d1_r) d1_v <= 1'b0;

      case (st)
        L2_IDLE: begin
          if (a0_v && a0_r) begin
            req_src <= 1'b0; req_addr <= a0_addr; req_grow <= a0_grow; rr_turn <= 1'b1;
            if ((a0_grow == 2'd0 && sharer_c1[a0_addr] == 2'd2) || (a0_grow != 2'd0 && sharer_c1[a0_addr] != 2'd0)) begin
              b1_v <= 1'b1; b1_addr <= a0_addr; b1_cap <= (a0_grow == 2'd0) ? 2'd1 : 2'd0;
              st <= L2_PROBE;
            end else begin
              st <= L2_GRANT;
            end
          end else if (a1_v && a1_r) begin
            req_src <= 1'b1; req_addr <= a1_addr; req_grow <= a1_grow; rr_turn <= 1'b0;
            if ((a1_grow == 2'd0 && sharer_c0[a1_addr] == 2'd2) || (a1_grow != 2'd0 && sharer_c0[a1_addr] != 2'd0)) begin
              b0_v <= 1'b1; b0_addr <= a1_addr; b0_cap <= (a1_grow == 2'd0) ? 2'd1 : 2'd0;
              st <= L2_PROBE;
            end else begin
              st <= L2_GRANT;
            end
          end
        end
        L2_PROBE: begin
          if ((req_src == 1'b0 && b1_v && b1_r) || (req_src == 1'b1 && b0_v && b0_r)) begin
            st <= L2_WAIT_C;
          end
        end
        L2_WAIT_C: begin
          if (req_src == 1'b0 && c1_v && c1_r) begin
            if (c1_hd) mem[c1_addr] <= c1_data;
            sharer_c1[c1_addr] <= (req_grow == 2'd0) ? 2'd1 : 2'd0;
            st <= L2_GRANT;
          end else if (req_src == 1'b1 && c0_v && c0_r) begin
            if (c0_hd) mem[c0_addr] <= c0_data;
            sharer_c0[c0_addr] <= (req_grow == 2'd0) ? 2'd1 : 2'd0;
            st <= L2_GRANT;
          end
        end
        L2_GRANT: begin
          if (req_src == 1'b0) begin
            d0_v <= 1'b1; d0_addr <= req_addr; d0_perm <= (req_grow == 2'd0) ? 2'd1 : 2'd2; d0_data <= mem[req_addr];
            sharer_c0[req_addr] <= (req_grow == 2'd0) ? 2'd1 : 2'd2;
          end else begin
            d1_v <= 1'b1; d1_addr <= req_addr; d1_perm <= (req_grow == 2'd0) ? 2'd1 : 2'd2; d1_data <= mem[req_addr];
            sharer_c1[req_addr] <= (req_grow == 2'd0) ? 2'd1 : 2'd2;
          end
          st <= L2_WAIT_E;
        end
        L2_WAIT_E: begin
          if ((req_src == 1'b0 && e0_v && e0_r) || (req_src == 1'b1 && e1_v && e1_r)) begin
            st <= L2_IDLE;
          end
        end
        default: st <= L2_IDLE;
      endcase
    end
  end
endmodule
"""

    top_sv = """module tlc_system_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        c0_req_v, input logic c0_req_wr, input logic [1:0] c0_req_addr, input logic [31:0] c0_req_wdata,
  output logic        c0_resp_v, output logic [31:0] c0_resp_rdata,
  input  logic        c1_req_v, input logic c1_req_wr, input logic [1:0] c1_req_addr, input logic [31:0] c1_req_wdata,
  output logic        c1_resp_v, output logic [31:0] c1_resp_rdata,
  output logic [7:0]  dbg_c0_perms,
  output logic [7:0]  dbg_c1_perms
);
  logic a0_v, a0_r, b0_v, b0_r, c0_v, c0_r, c0_hd, d0_v, d0_r, e0_v, e0_r;
  logic [1:0] a0_addr, a0_grow, b0_addr, b0_cap, c0_addr, d0_addr, d0_perm, e0_sink;
  logic [31:0] c0_data, d0_data;

  logic a1_v, a1_r, b1_v, b1_r, c1_v, c1_r, c1_hd, d1_v, d1_r, e1_v, e1_r;
  logic [1:0] a1_addr, a1_grow, b1_addr, b1_cap, c1_addr, d1_addr, d1_perm, e1_sink;
  logic [31:0] c1_data, d1_data;

  tlc_l1_client u_c0 (
    .clk(clk), .rst_n(rst_n),
    .cpu_req_v(c0_req_v), .cpu_req_wr(c0_req_wr), .cpu_req_addr(c0_req_addr), .cpu_req_wdata(c0_req_wdata),
    .cpu_resp_v(c0_resp_v), .cpu_resp_rdata(c0_resp_rdata),
    .a_valid(a0_v), .a_ready(a0_r), .a_addr(a0_addr), .a_grow(a0_grow),
    .b_valid(b0_v), .b_ready(b0_r), .b_addr(b0_addr), .b_cap(b0_cap),
    .c_valid(c0_v), .c_ready(c0_r), .c_addr(c0_addr), .c_has_data(c0_hd), .c_data(c0_data),
    .d_valid(d0_v), .d_ready(d0_r), .d_addr(d0_addr), .d_perm(d0_perm), .d_data(d0_data),
    .e_valid(e0_v), .e_ready(e0_r), .e_sink(e0_sink),
    .dbg_perms(dbg_c0_perms)
  );

  tlc_l1_client u_c1 (
    .clk(clk), .rst_n(rst_n),
    .cpu_req_v(c1_req_v), .cpu_req_wr(c1_req_wr), .cpu_req_addr(c1_req_addr), .cpu_req_wdata(c1_req_wdata),
    .cpu_resp_v(c1_resp_v), .cpu_resp_rdata(c1_resp_rdata),
    .a_valid(a1_v), .a_ready(a1_r), .a_addr(a1_addr), .a_grow(a1_grow),
    .b_valid(b1_v), .b_ready(b1_r), .b_addr(b1_addr), .b_cap(b1_cap),
    .c_valid(c1_v), .c_ready(c1_r), .c_addr(c1_addr), .c_has_data(c1_hd), .c_data(c1_data),
    .d_valid(d1_v), .d_ready(d1_r), .d_addr(d1_addr), .d_perm(d1_perm), .d_data(d1_data),
    .e_valid(e1_v), .e_ready(e1_r), .e_sink(e1_sink),
    .dbg_perms(dbg_c1_perms)
  );

  tlc_l2_directory u_l2 (.*);
endmodule
"""

    hidden_tb = """module tb_tlc_epic;
  logic clk = 0, rst_n = 0;
  logic c0_req_v = 0, c0_req_wr = 0, c1_req_v = 0, c1_req_wr = 0, c0_resp_v, c1_resp_v;
  logic [1:0] c0_req_addr = 0, c1_req_addr = 0;
  logic [31:0] c0_req_wdata = 0, c1_req_wdata = 0, c0_resp_rdata, c1_resp_rdata;
  logic [7:0] dbg_c0_perms, dbg_c1_perms;
  tlc_system_top dut (.*);
  always #5 clk = ~clk;

  // Continuous SWMR invariant monitor: no line may be T (2) on both cores or T on one and B on other simultaneously after probe!
  int swmr_checks;
  int ln;
  always @(posedge clk) begin
    if (rst_n) begin
      for (ln = 0; ln < 4; ln = ln + 1) begin
        if (dbg_c0_perms[ln*2 +: 2] == 2'd2 && dbg_c1_perms[ln*2 +: 2] == 2'd2) begin
          $display("FAIL SWMR_DUAL_TIP line=%0d", ln);
          $finish;
        end
      end
      swmr_checks = swmr_checks + 1;
    end
  end

  task automatic c0_op(input logic wr, input logic [1:0] a, input logic [31:0] wd, output logic [31:0] rd);
    int w;
    @(negedge clk); c0_req_v = 1; c0_req_wr = wr; c0_req_addr = a; c0_req_wdata = wd;
    w = 0;
    while (w < 30) begin
      @(posedge clk); #1;
      if (c0_resp_v) begin c0_req_v = 0; rd = c0_resp_rdata; return; end
      w = w + 1;
    end
    $display("FAIL c0_deadlock addr=%0d", a); $finish;
  endtask

  task automatic c1_op(input logic wr, input logic [1:0] a, input logic [31:0] wd, output logic [31:0] rd);
    int w;
    @(negedge clk); c1_req_v = 1; c1_req_wr = wr; c1_req_addr = a; c1_req_wdata = wd;
    w = 0;
    while (w < 30) begin
      @(posedge clk); #1;
      if (c1_resp_v) begin c1_req_v = 0; rd = c1_resp_rdata; return; end
      w = w + 1;
    end
    $display("FAIL c1_deadlock addr=%0d", a); $finish;
  endtask

  logic [31:0] r0, r1;
  logic [31:0] gold [0:3];
  int k, wd;
  logic d0_done, d1_done;

  initial begin
    swmr_checks = 0;
    for (k = 0; k < 4; k = k + 1) gold[k] = 32'h1000_0000 + k;
    rst_n = 0; #12; rst_n = 1;

    // 1. C0 writes dirty 0xCAFE_0001 to line 0; C1 writes dirty 0xBEEF_0002 to line 1
    c0_op(1, 2'd0, 32'hCAFE_0001, r0); gold[0] = 32'hCAFE_0001;
    c1_op(1, 2'd1, 32'hBEEF_0002, r1); gold[1] = 32'hBEEF_0002;

    // 2. SIMULTANEOUS CROSS-ACQUIRE DEADLOCK TORTURE TEST!
    //    C0 requests line 1 (dirty in C1) AT THE EXACT SAME CYCLE C1 requests line 0 (dirty in C0)!
    //    Both must service Channel B Probe + C ProbeAckData while their Channel A waits!
    @(negedge clk);
    c0_req_v = 1; c0_req_wr = 0; c0_req_addr = 2'd1;
    c1_req_v = 1; c1_req_wr = 0; c1_req_addr = 2'd0;
    d0_done = 0; d1_done = 0; wd = 0;
    while (!(d0_done && d1_done) && wd < 60) begin
      @(posedge clk); #1; wd = wd + 1;
      if (c0_resp_v) begin r0 = c0_resp_rdata; d0_done = 1; c0_req_v = 0; end
      if (c1_resp_v) begin r1 = c1_resp_rdata; d1_done = 1; c1_req_v = 0; end
    end
    if (!d0_done || !d1_done) begin $display("FAIL CROSS_ACQUIRE_DEADLOCK d0=%0b d1=%0b", d0_done, d1_done); $finish; end
    if (r0 !== 32'hBEEF_0002 || r1 !== 32'hCAFE_0001) begin
      $display("FAIL DIRTY_PROBE_DATA r0=%0h r1=%0h", r0, r1); $finish;
    end

    // 3. 32 randomized alternating reads/writes across both cores verifying strict linearizability!
    for (k = 0; k < 32; k = k + 1) begin
      if (k % 2 == 0) begin
        if (k % 4 == 0) begin
          c0_op(1, k[1:0], 32'hA000_0000 + k, r0);
          gold[k[1:0]] = 32'hA000_0000 + k;
        end else begin
          c0_op(0, k[1:0], 32'd0, r0);
          if (r0 !== gold[k[1:0]]) begin $display("FAIL lin c0 k=%0d got=%0h exp=%0h", k, r0, gold[k[1:0]]); $finish; end
        end
      end else begin
        if (k % 3 == 0) begin
          c1_op(1, k[1:0], 32'hB000_0000 + k, r1);
          gold[k[1:0]] = 32'hB000_0000 + k;
        end else begin
          c1_op(0, k[1:0], 32'd0, r1);
          if (r1 !== gold[k[1:0]]) begin $display("FAIL lin c1 k=%0d got=%0h exp=%0h", k, r1, gold[k[1:0]]); $finish; end
        end
      end
    end

    $display("PASS tilelink_tlc_epic ops=36 swmr_cycles=%0d", swmr_checks);
    $display("METRIC ops=36");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_tilelink_tlc_cached_coherence_agent",
        "tier": "L4_epic",
        "category": "epic_tilelink_tlc",
        "course_alignment": "UC Berkeley CS 250 / SiFive TileLink 1.8.1 TL-C + UW-Madison CS 757",
        "title": "TileLink TL-C 5-Channel (A/B/C/D/E) Cached Coherence, Deadlock-Free B>A Priority & SWMR",
        "capability_axes": ["tilelink_tlc", "cache_coherence", "deadlock_freedom", "swmr", "ppa_exponential"],
        "hint_level_1": "Check TileLink TL-C channel ordering E>D>C>B>A in tlc_l1_client (servicing Channel B probes while Channel A/D is pending, returning dirty data on Channel C, and completing Channel E GrantAck).",
        "rtl_order": ["rtl/tlc_l1_client.sv", "rtl/tlc_l2_directory.sv", "rtl/tlc_system_top.sv"],
        "top_rtl_module": "tlc_system_top",
        "hidden_tb_path": "tb/tb_tlc_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_tlc_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=31500.0,
            synth_area_worst=65000.0,
            fmax_mhz_std=1950.0,
            fmax_mhz_worst=1050.0,
            power_mw_std=22.0,
            power_mw_worst=48.0,
            max_ff_limit=1100,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/tlc_l1_client.sv": l1_buggy,
            "rtl/tlc_l2_directory.sv": l2_dir_sv,
            "rtl/tlc_system_top.sv": top_sv,
        },
        "golden_patch": {
            "rtl/tlc_l1_client.sv": l1_golden,
        },
    }


# ==============================================================================
# Task 8: L4_epic_dma_scatter_gather_unaligned_engine
# ==============================================================================


def _task_epic_sg_dma() -> dict[str, Any]:
    readme = """# L4 Epic Task 8: Linked-List Scatter-Gather Unaligned Byte-Stream DMA Engine

## Hardware Specification
Verify and complete `rtl/sg_dma_engine.sv` over the 32-bit byte-strobed synchronous memory port
(`mem_req_v`, `mem_we`, `mem_addr[15:0]` word-aligned, `mem_wstrb[3:0]`, `mem_wdata[31:0]`, `mem_rdata[31:0]`
where `mem_rdata` reflects `mem_addr` on the rising clock edge following `mem_req_v && !mem_we`):
- Linked-list 128-bit descriptors starting at `desc_head_addr`:
  * Word 0: `src_addr[15:0]` (arbitrary byte address)
  * Word 1: `dst_addr[15:0]` (arbitrary byte address)
  * Word 2: `{flags[15:0], length_bytes[15:0]}` (`flags[0]=chain_en`, `flags[1]=irq_en`)
  * Word 3: `next_desc_addr[15:0]`
- Must copy exact `length_bytes` for arbitrary byte alignments and non-word lengths without modifying ANY byte
  outside `[dst_addr, dst_addr + length_bytes - 1]`, follow chained descriptors, count completed descriptors in
  `desc_completed_cnt`, and pulse `irq_done` on final completion when `irq_en == 1'b1`.
"""

    dma_buggy = """module sg_dma_engine (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [15:0] desc_head_addr,
  output logic        busy,
  output logic        irq_done,
  output logic [3:0]  desc_completed_cnt,
  output logic        mem_req_v,
  output logic        mem_we,
  output logic [15:0] mem_addr,
  output logic [3:0]  mem_wstrb,
  output logic [31:0] mem_wdata,
  input  logic [31:0] mem_rdata
);
  typedef enum logic [2:0] {S_IDLE, S_D0, S_D1, S_D2, S_RD, S_WR, S_DONE} st_t;
  st_t st;
  logic [15:0] d_ptr, src_p, dst_p, rem;

  assign busy = (st != S_IDLE);

  always_comb begin
    mem_req_v = 1'b0; mem_we = 1'b0; mem_addr = 16'd0; mem_wstrb = 4'h0; mem_wdata = 32'd0;
    case (st)
      S_D0: begin mem_req_v = 1'b1; mem_addr = d_ptr; end
      S_D1: begin mem_req_v = 1'b1; mem_addr = d_ptr + 16'd4; end
      S_D2: begin mem_req_v = 1'b1; mem_addr = d_ptr + 16'd8; end
      S_RD: begin mem_req_v = 1'b1; mem_addr = {src_p[15:2], 2'b00}; end
      S_WR: begin mem_req_v = 1'b1; mem_we = 1'b1; mem_addr = {dst_p[15:2], 2'b00}; mem_wstrb = 4'hF; mem_wdata = mem_rdata; end
      default: ;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; irq_done <= 0; desc_completed_cnt <= 0;
      d_ptr <= 0; src_p <= 0; dst_p <= 0; rem <= 0;
    end else begin
      irq_done <= 1'b0;
      case (st)
        S_IDLE: if (start) begin d_ptr <= desc_head_addr; desc_completed_cnt <= 4'd0; st <= S_D0; end
        S_D0:   begin st <= S_D1; end
        S_D1:   begin src_p <= mem_rdata[15:0]; st <= S_D2; end
        S_D2:   begin dst_p <= mem_rdata[15:0]; st <= S_RD; end
        S_RD:   begin
          // Capture length on first entry via rem==0 check
          if (rem == 16'd0) begin
            rem <= mem_rdata[15:0];
            if (mem_rdata[15:0] == 16'd0) st <= S_DONE;
            else st <= S_RD;
          end else begin
            st <= S_WR;
          end
        end
        S_WR: begin
          src_p <= src_p + 16'd4; dst_p <= dst_p + 16'd4;
          if (rem <= 16'd4) begin rem <= 16'd0; st <= S_DONE; end
          else begin rem <= rem - 16'd4; st <= S_RD; end
        end
        S_DONE: begin
          desc_completed_cnt <= desc_completed_cnt + 4'd1;
          irq_done <= 1'b1;
          st <= S_IDLE;
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
"""

    dma_golden = """module sg_dma_engine (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  logic [15:0] desc_head_addr,
  output logic        busy,
  output logic        irq_done,
  output logic [3:0]  desc_completed_cnt,
  output logic        mem_req_v,
  output logic        mem_we,
  output logic [15:0] mem_addr,
  output logic [3:0]  mem_wstrb,
  output logic [31:0] mem_wdata,
  input  logic [31:0] mem_rdata
);
  typedef enum logic [3:0] {
    S_IDLE  = 4'd0,
    S_D0_RQ = 4'd1,
    S_D1_RQ = 4'd2,
    S_D2_RQ = 4'd3,
    S_D3_RQ = 4'd4,
    S_D3_CP = 4'd5,
    S_RD_RQ = 4'd6,
    S_RD_CP = 4'd7,
    S_WR_B  = 4'd8,
    S_NEXT  = 4'd9
  } st_t;
  st_t st;

  logic [15:0] d_ptr, next_ptr, src_p, dst_p, rem;
  logic        chain_en, irq_en;
  logic [31:0] cur_word;
  logic [13:0] cached_src_waddr;
  logic        cache_valid;
  logic [7:0]  cur_byte;

  assign busy = (st != S_IDLE);

  always_comb begin
    case (src_p[1:0])
      2'd0: cur_byte = cur_word[7:0];
      2'd1: cur_byte = cur_word[15:8];
      2'd2: cur_byte = cur_word[23:16];
      default: cur_byte = cur_word[31:24];
    endcase
  end

  always_comb begin
    mem_req_v = 1'b0; mem_we = 1'b0; mem_addr = 16'd0; mem_wstrb = 4'h0; mem_wdata = 32'd0;
    case (st)
      S_D0_RQ: begin mem_req_v = 1'b1; mem_addr = d_ptr; end
      S_D1_RQ: begin mem_req_v = 1'b1; mem_addr = d_ptr + 16'd4; end
      S_D2_RQ: begin mem_req_v = 1'b1; mem_addr = d_ptr + 16'd8; end
      S_D3_RQ: begin mem_req_v = 1'b1; mem_addr = d_ptr + 16'd12; end
      S_RD_RQ: begin mem_req_v = 1'b1; mem_addr = {src_p[15:2], 2'b00}; end
      S_WR_B:  begin
        mem_req_v = 1'b1;
        mem_we    = 1'b1;
        mem_addr  = {dst_p[15:2], 2'b00};
        mem_wstrb = (4'b0001 << dst_p[1:0]);
        mem_wdata = {cur_byte, cur_byte, cur_byte, cur_byte};
      end
      default: ;
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; irq_done <= 1'b0; desc_completed_cnt <= 4'd0;
      d_ptr <= 0; next_ptr <= 0; src_p <= 0; dst_p <= 0; rem <= 0;
      chain_en <= 0; irq_en <= 0; cur_word <= 0; cached_src_waddr <= 0; cache_valid <= 0;
    end else begin
      irq_done <= 1'b0;
      case (st)
        S_IDLE: begin
          if (start) begin
            d_ptr <= desc_head_addr;
            desc_completed_cnt <= 4'd0;
            st <= S_D0_RQ;
          end
        end
        S_D0_RQ: begin st <= S_D1_RQ; end
        S_D1_RQ: begin src_p <= mem_rdata[15:0]; st <= S_D2_RQ; end
        S_D2_RQ: begin dst_p <= mem_rdata[15:0]; st <= S_D3_RQ; end
        S_D3_RQ: begin
          rem      <= mem_rdata[15:0];
          chain_en <= mem_rdata[16];
          irq_en   <= mem_rdata[17];
          st       <= S_D3_CP;
        end
        S_D3_CP: begin
          next_ptr    <= mem_rdata[15:0];
          cache_valid <= 1'b0;
          if (rem == 16'd0) st <= S_NEXT;
          else st <= S_RD_RQ;
        end
        S_RD_RQ: begin st <= S_RD_CP; end
        S_RD_CP: begin
          cur_word         <= mem_rdata;
          cached_src_waddr <= src_p[15:2];
          cache_valid      <= 1'b1;
          st               <= S_WR_B;
        end
        S_WR_B: begin
          src_p <= src_p + 16'd1;
          dst_p <= dst_p + 16'd1;
          rem   <= rem - 16'd1;
          if (rem == 16'd1) begin
            st <= S_NEXT;
          end else if (src_p[1:0] == 2'b11) begin
            cache_valid <= 1'b0;
            st <= S_RD_RQ;
          end else begin
            st <= S_WR_B;
          end
        end
        S_NEXT: begin
          desc_completed_cnt <= desc_completed_cnt + 4'd1;
          if (chain_en) begin
            d_ptr <= next_ptr;
            st <= S_D0_RQ;
          end else begin
            irq_done <= irq_en;
            st <= S_IDLE;
          end
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, start = 0, busy, irq_done, mem_req_v, mem_we;
  logic [15:0] desc_head_addr = 0, mem_addr;
  logic [3:0] desc_completed_cnt, mem_wstrb;
  logic [31:0] mem_wdata, mem_rdata;
  sg_dma_engine dut (.*);
  always #5 clk = ~clk;

  logic [31:0] ram [0:255];
  int b;
  always_ff @(posedge clk) begin
    if (mem_req_v) begin
      if (mem_we) begin
        for (b = 0; b < 4; b = b + 1)
          if (mem_wstrb[b]) ram[mem_addr[9:2]][b*8 +: 8] <= mem_wdata[b*8 +: 8];
      end else begin
        mem_rdata <= ram[mem_addr[9:2]];
      end
    end
  end

  int wd;
  initial begin
    // Single aligned 8-byte copy: src=0x40, dst=0x80, len=8, flags=irq_en(2)
    ram[0] = 32'h0000_0040; ram[1] = 32'h0000_0080; ram[2] = 32'h0002_0008; ram[3] = 32'd0;
    ram[16] = 32'h1122_3344; ram[17] = 32'h5566_7788;
    rst_n = 0; #12; rst_n = 1;
    @(negedge clk); start = 1; desc_head_addr = 16'h0000;
    @(posedge clk); #1; start = 0;
    wd = 0; while (!irq_done && wd < 200) begin @(posedge clk); #1; wd = wd + 1; end
    if (!irq_done || ram[32] !== 32'h1122_3344 || ram[33] !== 32'h5566_7788) begin
      $display("FAIL smoke dma %0h %0h", ram[32], ram[33]); $finish;
    end
    $display("PASS smoke_sg_dma");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_sg_dma_epic;
  logic clk = 0, rst_n = 0, start = 0, busy, irq_done, mem_req_v, mem_we;
  logic [15:0] desc_head_addr = 0, mem_addr;
  logic [3:0] desc_completed_cnt, mem_wstrb;
  logic [31:0] mem_wdata, mem_rdata;
  sg_dma_engine dut (.*);
  always #5 clk = ~clk;

  logic [7:0] ram [0:1023];
  int b;
  always_ff @(posedge clk) begin
    if (mem_req_v) begin
      if (mem_we) begin
        for (b = 0; b < 4; b = b + 1)
          if (mem_wstrb[b]) ram[{mem_addr[9:2], 2'b00} + b] <= mem_wdata[b*8 +: 8];
      end else begin
        mem_rdata <= {ram[{mem_addr[9:2], 2'b00}+3], ram[{mem_addr[9:2], 2'b00}+2],
                      ram[{mem_addr[9:2], 2'b00}+1], ram[{mem_addr[9:2], 2'b00}+0]};
      end
    end
  end

  task automatic wr_word(input int byte_addr, input logic [31:0] v);
    ram[byte_addr+0] = v[7:0]; ram[byte_addr+1] = v[15:8];
    ram[byte_addr+2] = v[23:16]; ram[byte_addr+3] = v[31:24];
  endtask

  int i, wd;
  initial begin
    for (i = 0; i < 1024; i = i + 1) ram[i] = 8'hCC; // Canary sentinel EVERYWHERE!
    // Source buffer 1 at 0x101..0x10D (13 bytes, unaligned!)
    for (i = 0; i < 13; i = i + 1) ram[16'h101 + i] = 8'h10 + i[7:0];
    // Source buffer 2 at 0x143..0x155 (19 bytes, unaligned!)
    for (i = 0; i < 19; i = i + 1) ram[16'h143 + i] = 8'h50 + i[7:0];

    // Descriptor 0 @ 0x000: src=0x101, dst=0x203, len=13, flags=chain_en(1), next=0x020
    wr_word(0,  32'h0000_0101);
    wr_word(4,  32'h0000_0203);
    wr_word(8,  32'h0001_000D);
    wr_word(12, 32'h0000_0020);
    // Descriptor 1 @ 0x020: src=0x143, dst=0x282, len=19, flags=irq_en(2), next=0
    wr_word(32, 32'h0000_0143);
    wr_word(36, 32'h0000_0282);
    wr_word(40, 32'h0002_0013);
    wr_word(44, 32'h0000_0000);

    rst_n = 0; #12; rst_n = 1;
    @(negedge clk); start = 1; desc_head_addr = 16'h0000;
    @(posedge clk); #1; start = 0;
    wd = 0; while (!irq_done && wd < 600) begin @(posedge clk); #1; wd = wd + 1; end
    if (!irq_done || desc_completed_cnt !== 4'd2) begin
      $display("FAIL dma_chain irq=%0b cnt=%0d", irq_done, desc_completed_cnt); $finish;
    end
    // Verify Buffer 1 exact bytes AND surrounding canaries!
    if (ram[16'h202] !== 8'hCC || ram[16'h203 + 13] !== 8'hCC) begin $display("FAIL canary1 clobbered!"); $finish; end
    for (i = 0; i < 13; i = i + 1)
      if (ram[16'h203 + i] !== (8'h10 + i[7:0])) begin $display("FAIL buf1[%0d]=%0h", i, ram[16'h203+i]); $finish; end
    // Verify Buffer 2 exact bytes AND surrounding canaries!
    if (ram[16'h281] !== 8'hCC || ram[16'h282 + 19] !== 8'hCC) begin $display("FAIL canary2 clobbered!"); $finish; end
    for (i = 0; i < 19; i = i + 1)
      if (ram[16'h282 + i] !== (8'h50 + i[7:0])) begin $display("FAIL buf2[%0d]=%0h", i, ram[16'h282+i]); $finish; end

    $display("PASS sg_dma_unaligned_epic descs=2 bytes=32");
    $display("METRIC bytes_copied=32");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_dma_scatter_gather_unaligned_engine",
        "tier": "L4_epic",
        "category": "epic_sg_dma",
        "course_alignment": "Industrial SoC DMA Tapeout + UW-Madison ECE 551/755",
        "title": "Scatter-Gather Linked-List Unaligned Byte-Stream DMA with Canary Safety & IRQ",
        "capability_axes": ["scatter_gather_dma", "unaligned_bytes", "wstrb_safety", "descriptor_ring", "ppa_exponential"],
        "hint_level_1": "Support arbitrary src_addr[1:0] -> dst_addr[1:0] byte-lane extraction with per-byte WSTRB masking so neighboring bytes remain untouched, and follow Word-3 next_desc_addr when flags[0] (chain_en) is set.",
        "rtl_order": ["rtl/sg_dma_engine.sv"],
        "top_rtl_module": "sg_dma_engine",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_sg_dma_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_sg_dma_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=5000.0,
            synth_area_worst=12000.0,
            fmax_mhz_std=1950.0,
            fmax_mhz_worst=1050.0,
            power_mw_std=3.6,
            power_mw_worst=8.5,
            max_ff_limit=300,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/sg_dma_engine.sv": dma_buggy,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/sg_dma_engine.sv": dma_golden,
        },
    }


# ==============================================================================
# Task 9: L4_epic_pcie_tlp_credit_and_ecrc_engine
# ==============================================================================


def _task_epic_pcie_tlp() -> dict[str, Any]:
    readme = """# L4 Epic Task 9: PCIe Gen4/5 TLP Flow-Control Credit Manager, Ordering & ECRC-32

## PCIe Base Specification Contract
Verify and close `rtl/pcie_ecrc32.sv`, `rtl/pcie_fc_ordering.sv`, and `rtl/pcie_tlp_engine_top.sv`:
1. **Flow-Control Credit Accounting (PCIe Base Spec Sec 2.6.1)**:
   - 8-bit Header credits (`PH`, `NPH`) and 12-bit Data credits (`PD`), compliant across full counter wrap-around.
2. **Transaction Ordering (PCIe Base Spec Sec 2.4)**:
   - Posted (`MWr`) transactions must preserve P-over-P order and must not deadlock behind stalled Non-Posted (`MRd`) transactions.
3. **ECRC-32**:
   - Exact IEEE 802.3 reflected CRC-32 (`0xEDB88320`, LSB-first) over 32-bit TLP dwords.
"""

    ecrc_buggy = """module pcie_ecrc32 (
  input  logic [31:0] data_in,
  input  logic [31:0] crc_in,
  output logic [31:0] crc_out
);
  assign crc_out = crc_in ^ data_in;
endmodule
"""

    ecrc_golden = """module pcie_ecrc32 (
  input  logic [31:0] data_in,
  input  logic [31:0] crc_in,
  output logic [31:0] crc_out
);
  // Exact 32-bit parallel IEEE 802.3 reflected CRC-32 (poly = 32'hEDB88320, LSB-first)
  logic [31:0] c;
  integer i;
  always_comb begin
    c = crc_in ^ data_in;
    for (i = 0; i < 32; i = i + 1) begin
      if (c[0]) c = (c >> 1) ^ 32'hEDB88320;
      else      c = (c >> 1);
    end
    crc_out = c;
  end
endmodule
"""

    fc_buggy = """module pcie_fc_ordering (
  input  logic        clk,
  input  logic        rst_n,
  // Credit limits updated by receiver DLLP
  input  logic [7:0]  ph_lim,
  input  logic [11:0] pd_lim,
  input  logic [7:0]  nph_lim,
  // Optional preload of consumed counters for wrap-around testing
  input  logic        fc_init_en,
  input  logic [7:0]  ph_con_init,
  input  logic [11:0] pd_con_init,
  input  logic [7:0]  nph_con_init,
  // Enqueue TLP (is_posted=1 => MWr needing 1 PH + req_pd PD; is_posted=0 => MRd needing 1 NPH)
  input  logic        enq_v,
  input  logic        enq_is_posted,
  input  logic [7:0]  enq_tag,
  input  logic [11:0] enq_pd_need,
  // Issued TLP
  output logic        tx_v,
  output logic        tx_is_posted,
  output logic [7:0]  tx_tag,
  output logic [7:0]  ph_con_out,
  output logic [11:0] pd_con_out,
  output logic [7:0]  nph_con_out
);
  logic        q_v [0:3];
  logic        q_p [0:3];
  logic [7:0]  q_tag [0:3];
  logic [11:0] q_pd [0:3];
  logic [1:0]  head, tail;
  logic [2:0]  cnt;
  logic [7:0]  ph_con, nph_con;
  logic [11:0] pd_con;

  assign ph_con_out = ph_con;
  assign pd_con_out = pd_con;
  assign nph_con_out = nph_con;

  logic head_ok;
  always_comb begin
    if (cnt == 3'd0) head_ok = 1'b0;
    else if (q_p[head]) head_ok = ((ph_con + 8'd1) <= ph_lim) && ((pd_con + q_pd[head]) <= pd_lim);
    else                head_ok = ((nph_con + 8'd1) <= nph_lim);
  end

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      head <= 0; tail <= 0; cnt <= 0;
      ph_con <= 0; pd_con <= 0; nph_con <= 0;
      tx_v <= 0; tx_is_posted <= 0; tx_tag <= 0;
      for (i = 0; i < 4; i = i + 1) begin q_v[i] <= 0; q_p[i] <= 0; q_tag[i] <= 0; q_pd[i] <= 0; end
    end else if (fc_init_en) begin
      ph_con <= ph_con_init; pd_con <= pd_con_init; nph_con <= nph_con_init;
      tx_v <= 1'b0;
    end else begin
      tx_v <= 1'b0;
      if (head_ok) begin
        tx_v <= 1'b1; tx_is_posted <= q_p[head]; tx_tag <= q_tag[head];
        if (q_p[head]) begin ph_con <= ph_con + 8'd1; pd_con <= pd_con + q_pd[head]; end
        else           begin nph_con <= nph_con + 8'd1; end
        head <= head + 2'd1;
      end
      if (enq_v && cnt < 3'd4) begin
        q_v[tail] <= 1'b1; q_p[tail] <= enq_is_posted; q_tag[tail] <= enq_tag; q_pd[tail] <= enq_pd_need;
        tail <= tail + 2'd1;
      end
      cnt <= cnt + (enq_v && cnt < 3'd4 ? 3'd1 : 3'd0) - (head_ok ? 3'd1 : 3'd0);
    end
  end
endmodule
"""

    fc_golden = """module pcie_fc_ordering (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [7:0]  ph_lim,
  input  logic [11:0] pd_lim,
  input  logic [7:0]  nph_lim,
  input  logic        fc_init_en,
  input  logic [7:0]  ph_con_init,
  input  logic [11:0] pd_con_init,
  input  logic [7:0]  nph_con_init,
  input  logic        enq_v,
  input  logic        enq_is_posted,
  input  logic [7:0]  enq_tag,
  input  logic [11:0] enq_pd_need,
  output logic        tx_v,
  output logic        tx_is_posted,
  output logic [7:0]  tx_tag,
  output logic [7:0]  ph_con_out,
  output logic [11:0] pd_con_out,
  output logic [7:0]  nph_con_out
);
  // Separate Posted & Non-Posted FIFOs -> Posted can ALWAYS bypass stalled Non-Posted, while preserving strict P-over-P order!
  logic [7:0]  pq_tag [0:3];
  logic [11:0] pq_pd  [0:3];
  logic [1:0]  p_head, p_tail;
  logic [2:0]  p_cnt;

  logic [7:0]  npq_tag [0:3];
  logic [1:0]  np_head, np_tail;
  logic [2:0]  np_cnt;

  logic [7:0]  ph_con, nph_con;
  logic [11:0] pd_con;
  assign ph_con_out  = ph_con;
  assign pd_con_out  = pd_con;
  assign nph_con_out = nph_con;

  // Exact PCIe Base Spec Sec 2.6.1 Modular Wrap-Around Credit Comparison!
  // Available iff `(limit - (consumed + req)) mod 2^N < 2^(N-1)` => MSB == 1'b0!
  logic [7:0]  ph_diff, nph_diff;
  logic [11:0] pd_diff;
  logic        p_cred_ok, np_cred_ok, issue_p, issue_np;

  assign ph_diff   = ph_lim  - (ph_con  + 8'd1);
  assign pd_diff   = pd_lim  - (pd_con  + pq_pd[p_head]);
  assign nph_diff  = nph_lim - (nph_con + 8'd1);

  assign p_cred_ok  = (p_cnt  != 3'd0) && !ph_diff[7]  && !pd_diff[11];
  assign np_cred_ok = (np_cnt != 3'd0) && !nph_diff[7];

  // Prioritize Posted when ready (guaranteed bypass past stalled Non-Posted!), else issue Non-Posted
  assign issue_p  = p_cred_ok;
  assign issue_np = !p_cred_ok && np_cred_ok;

  integer i;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      p_head <= 0; p_tail <= 0; p_cnt <= 0;
      np_head <= 0; np_tail <= 0; np_cnt <= 0;
      ph_con <= 0; pd_con <= 0; nph_con <= 0;
      tx_v <= 0; tx_is_posted <= 0; tx_tag <= 0;
      for (i = 0; i < 4; i = i + 1) begin pq_tag[i] <= 0; pq_pd[i] <= 0; npq_tag[i] <= 0; end
    end else if (fc_init_en) begin
      ph_con <= ph_con_init; pd_con <= pd_con_init; nph_con <= nph_con_init;
      tx_v <= 1'b0;
    end else begin
      tx_v <= 1'b0;
      if (issue_p) begin
        tx_v <= 1'b1; tx_is_posted <= 1'b1; tx_tag <= pq_tag[p_head];
        ph_con <= ph_con + 8'd1;
        pd_con <= pd_con + pq_pd[p_head];
        p_head <= p_head + 2'd1;
      end else if (issue_np) begin
        tx_v <= 1'b1; tx_is_posted <= 1'b0; tx_tag <= npq_tag[np_head];
        nph_con <= nph_con + 8'd1;
        np_head <= np_head + 2'd1;
      end

      if (enq_v && enq_is_posted && p_cnt < 3'd4) begin
        pq_tag[p_tail] <= enq_tag; pq_pd[p_tail] <= enq_pd_need;
        p_tail <= p_tail + 2'd1;
      end
      if (enq_v && !enq_is_posted && np_cnt < 3'd4) begin
        npq_tag[np_tail] <= enq_tag;
        np_tail <= np_tail + 2'd1;
      end

      p_cnt  <= p_cnt  + ((enq_v &&  enq_is_posted && p_cnt  < 3'd4) ? 3'd1 : 3'd0) - (issue_p  ? 3'd1 : 3'd0);
      np_cnt <= np_cnt + ((enq_v && !enq_is_posted && np_cnt < 3'd4) ? 3'd1 : 3'd0) - (issue_np ? 3'd1 : 3'd0);
    end
  end
endmodule
"""

    top_sv = """module pcie_tlp_engine_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic [7:0]  ph_lim,
  input  logic [11:0] pd_lim,
  input  logic [7:0]  nph_lim,
  input  logic        fc_init_en,
  input  logic [7:0]  ph_con_init,
  input  logic [11:0] pd_con_init,
  input  logic [7:0]  nph_con_init,
  input  logic        enq_v,
  input  logic        enq_is_posted,
  input  logic [7:0]  enq_tag,
  input  logic [11:0] enq_pd_need,
  output logic        tx_v,
  output logic        tx_is_posted,
  output logic [7:0]  tx_tag,
  output logic [7:0]  ph_con_out,
  output logic [11:0] pd_con_out,
  output logic [7:0]  nph_con_out,
  // Combinational ECRC-32 unit
  input  logic [31:0] ecrc_data_in,
  input  logic [31:0] ecrc_crc_in,
  output logic [31:0] ecrc_crc_out
);
  pcie_fc_ordering u_fc (
    .clk(clk), .rst_n(rst_n),
    .ph_lim(ph_lim), .pd_lim(pd_lim), .nph_lim(nph_lim),
    .fc_init_en(fc_init_en), .ph_con_init(ph_con_init), .pd_con_init(pd_con_init), .nph_con_init(nph_con_init),
    .enq_v(enq_v), .enq_is_posted(enq_is_posted), .enq_tag(enq_tag), .enq_pd_need(enq_pd_need),
    .tx_v(tx_v), .tx_is_posted(tx_is_posted), .tx_tag(tx_tag),
    .ph_con_out(ph_con_out), .pd_con_out(pd_con_out), .nph_con_out(nph_con_out)
  );
  pcie_ecrc32 u_ecrc (
    .data_in(ecrc_data_in), .crc_in(ecrc_crc_in), .crc_out(ecrc_crc_out)
  );
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, fc_init_en = 0, enq_v = 0, enq_is_posted = 0, tx_v, tx_is_posted;
  logic [7:0] ph_lim = 8'd16, nph_lim = 8'd16, ph_con_init = 0, nph_con_init = 0, enq_tag = 0, tx_tag, ph_con_out, nph_con_out;
  logic [11:0] pd_lim = 12'd64, pd_con_init = 0, enq_pd_need = 0, pd_con_out;
  logic [31:0] ecrc_data_in = 0, ecrc_crc_in = 0, ecrc_crc_out;
  pcie_tlp_engine_top dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    @(negedge clk); enq_v = 1; enq_is_posted = 1; enq_tag = 8'h42; enq_pd_need = 12'd4;
    @(posedge clk); #1; enq_v = 0;
    @(posedge clk); #1;
    if (!tx_v || !tx_is_posted || tx_tag !== 8'h42) begin $display("FAIL smoke pcie"); $finish; end
    $display("PASS smoke_pcie");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_pcie_epic;
  logic clk = 0, rst_n = 0, fc_init_en = 0, enq_v = 0, enq_is_posted = 0, tx_v, tx_is_posted;
  logic [7:0] ph_lim = 8'd16, nph_lim = 8'd16, ph_con_init = 0, nph_con_init = 0, enq_tag = 0, tx_tag, ph_con_out, nph_con_out;
  logic [11:0] pd_lim = 12'd64, pd_con_init = 0, enq_pd_need = 0, pd_con_out;
  logic [31:0] ecrc_data_in = 0, ecrc_crc_in = 32'hFFFF_FFFF, ecrc_crc_out;
  pcie_tlp_engine_top dut (.*);
  always #5 clk = ~clk;

  logic [31:0] ref_crc;
  int b;
  function automatic logic [31:0] sw_crc32(input logic [31:0] d, input logic [31:0] prev);
    logic [31:0] c;
    int k;
    c = prev ^ d;
    for (k = 0; k < 32; k = k + 1) c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
    return c;
  endfunction

  initial begin
    rst_n = 0; #12; rst_n = 1;

    // 1. IEEE 802.3 CRC-32 ECRC check over 2 TLP dwords (exact bit-for-bit match + 1-bit flip detection!)
    ecrc_crc_in = 32'hFFFF_FFFF; ecrc_data_in = 32'h4000_0001; #1;
    ref_crc = sw_crc32(32'h4000_0001, 32'hFFFF_FFFF);
    if (ecrc_crc_out !== ref_crc) begin $display("FAIL ecrc1 got=%0h exp=%0h", ecrc_crc_out, ref_crc); $finish; end
    ecrc_crc_in = ecrc_crc_out; ecrc_data_in = 32'hDEAD_BEEF; #1;
    ref_crc = sw_crc32(32'hDEAD_BEEF, ref_crc);
    if (ecrc_crc_out !== ref_crc) begin $display("FAIL ecrc2 got=%0h exp=%0h", ecrc_crc_out, ref_crc); $finish; end

    // 2. Modular Wrap-Around Credit Test + Posted-Passes-Non-Posted Deadlock Avoidance!
    //    Set ph_con=254, ph_lim=4 (6 header credits available across 8-bit wrap!),
    //    pd_con=4090, pd_lim=20 (26 data credits available across 12-bit wrap!),
    //    nph_con=255, nph_lim=255 (0 NP credits -> Non-Posted MUST stall!).
    @(negedge clk);
    fc_init_en = 1; ph_con_init = 8'd254; pd_con_init = 12'd4090; nph_con_init = 8'd255;
    ph_lim = 8'd4; pd_lim = 12'd20; nph_lim = 8'd255;
    @(posedge clk); #1; fc_init_en = 0;

    // Enqueue older Non-Posted MRd (tag=0xA1) FIRST -> blocked on NPH=0!
    @(negedge clk); enq_v = 1; enq_is_posted = 0; enq_tag = 8'hA1; enq_pd_need = 12'd0;
    @(posedge clk); #1;
    // Enqueue two Posted MWr (tag=0xB1 needs 10 PD, tag=0xB2 needs 10 PD) -> MUST bypass stalled 0xA1 in strict order B1 then B2!
    @(negedge clk); enq_v = 1; enq_is_posted = 1; enq_tag = 8'hB1; enq_pd_need = 12'd10;
    @(posedge clk); #1;
    @(negedge clk); enq_v = 1; enq_is_posted = 1; enq_tag = 8'hB2; enq_pd_need = 12'd10;
    @(posedge clk); #1; enq_v = 0;
    // Note: B1 may already have issued on the cycle B2 was enqueued! Wait & check both B1 and B2 issue cleanly across wrap!
    if (!tx_v || !tx_is_posted || tx_tag !== 8'hB1) begin
      @(posedge clk); #1;
      if (!tx_v || !tx_is_posted || tx_tag !== 8'hB1) begin $display("FAIL P_bypass_B1 tv=%0b tag=%0h", tx_v, tx_tag); $finish; end
    end
    @(posedge clk); #1;
    if (!tx_v || !tx_is_posted || tx_tag !== 8'hB2) begin $display("FAIL P_order_B2 tv=%0b tag=%0h", tx_v, tx_tag); $finish; end
    // Wrapped counters must now be ph_con=0 (254+2 mod 256), pd_con=14 (4090+20 mod 4096)!
    if (ph_con_out !== 8'd0 || pd_con_out !== 12'd14) begin
      $display("FAIL wrap_cnt ph=%0d pd=%0d", ph_con_out, pd_con_out); $finish;
    end
    // Now release 1 NPH credit wrapping 255 -> 0 -> stalled Non-Posted 0xA1 MUST now issue!
    @(negedge clk); nph_lim = 8'd0;
    @(posedge clk); #1;
    if (!tx_v || tx_is_posted || tx_tag !== 8'hA1) begin $display("FAIL NP_release tv=%0b p=%0b tag=%0h", tx_v, tx_is_posted, tx_tag); $finish; end

    $display("PASS pcie_tlp_epic wrap_and_ordering_ok=1");
    $display("METRIC checks=5");
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_pcie_tlp_credit_and_ecrc_engine",
        "tier": "L4_epic",
        "category": "epic_pcie_tlp",
        "course_alignment": "PCIe Gen4/5 Base Spec Sec 2.4 & 2.6.1 + UW-Madison ECE 551/755",
        "title": "PCIe Gen4/5 Modular Flow-Control Credit Wrap-Around, Posted-Bypass Ordering & ECRC-32",
        "capability_axes": ["pcie_fc_credits", "posted_bypass_ordering", "crc32_ecrc", "deadlock_avoidance", "ppa_exponential"],
        "hint_level_1": "Use modular signed difference MSB checks `(lim - (con + req))[W-1] == 0` for 8b/12b credits, separate Posted/Non-Posted FIFOs so Posted bypasses stalled Non-Posted, and implement reflected CRC-32 `0xEDB88320`.",
        "rtl_order": ["rtl/pcie_ecrc32.sv", "rtl/pcie_fc_ordering.sv", "rtl/pcie_tlp_engine_top.sv"],
        "top_rtl_module": "pcie_tlp_engine_top",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_pcie_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_pcie_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=10000.0,
            synth_area_worst=24000.0,
            fmax_mhz_std=870.0,
            fmax_mhz_worst=480.0,
            power_mw_std=3.0,
            power_mw_worst=7.5,
            max_ff_limit=350,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/pcie_ecrc32.sv": ecrc_buggy,
            "rtl/pcie_fc_ordering.sv": fc_buggy,
            "rtl/pcie_tlp_engine_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/pcie_ecrc32.sv": ecrc_golden,
            "rtl/pcie_fc_ordering.sv": fc_golden,
        },
    }


# ==============================================================================
# Task 10: L4_epic_serdes_64b66b_pcs_and_elastic_buf
# ==============================================================================


def _task_epic_serdes_pcs() -> dict[str, Any]:
    readme = """# L4 Epic Task 10: High-Speed SerDes 64b/66b PCS (IEEE 802.3 Clause 49) & Elastic Buffer

## Standard Specification
Verify and close `rtl/serdes_scrambler64.sv`, `rtl/serdes_block_lock_fsm.sv`, `rtl/serdes_elastic_buf.sv`,
and `rtl/serdes_pcs_top.sv`:
1. **Self-Synchronizing 64-bit Parallel Scrambler & Descrambler**: IEEE 802.3 Clause 49 polynomial `1 + x^39 + x^58` (LSB-first).
2. **64b/66b Sync-Header Block-Lock FSM**:
   - Valid headers `2'b01`/`2'b10`; invalid `2'b00`/`2'b11`.
   - Locks after 64 consecutive valid headers; when unlocked on invalid header asserts `rx_slip`; when locked drops lock
     if 16 invalid headers occur within a 64-block window.
3. **16-Entry Clock-Compensation Elastic Buffer**:
   - IDLE/SKP block: `sync_hdr == 2'b10 && payload[7:0] == 8'h1E`.
   - High watermark `>= 11`: delete incoming IDLE/SKP to prevent overflow; low watermark `<= 4`: insert IDLE/SKP on read
     to prevent underflow, preserving all data blocks in exact order.
"""

    scram_buggy = """module serdes_scrambler64 (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        is_descrambler,
  input  logic        en,
  input  logic [57:0] seed_init,
  input  logic [63:0] data_in,
  output logic [63:0] data_out
);
  logic [57:0] state, next_state;
  logic [63:0] y;
  integer i;

  always_comb begin
    next_state = state;
    for (i = 0; i < 64; i = i + 1) begin
      y[i] = data_in[i] ^ next_state[37] ^ next_state[57];
      next_state = {next_state[56:0], (is_descrambler ? y[i] : y[i])};
    end
  end

  assign data_out = y;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) state <= seed_init;
    else if (en) state <= next_state;
  end
endmodule
"""

    scram_golden = """module serdes_scrambler64 (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        is_descrambler,
  input  logic        en,
  input  logic [57:0] seed_init,
  input  logic [63:0] data_in,
  output logic [63:0] data_out
);
  // Exact IEEE 802.3 Clause 49 self-synchronizing 1 + x^39 + x^58 scrambler / descrambler!
  logic [57:0] state, next_state;
  logic [63:0] y;
  logic        fb_bit;
  integer i;

  always_comb begin
    next_state = state;
    for (i = 0; i < 64; i = i + 1) begin
      y[i]       = data_in[i] ^ next_state[38] ^ next_state[57];
      fb_bit     = is_descrambler ? data_in[i] : y[i];
      next_state = {next_state[56:0], fb_bit};
    end
  end

  assign data_out = y;
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) state <= seed_init;
    else if (en) state <= next_state;
  end
endmodule
"""

    lock_buggy = """module serdes_block_lock_fsm (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       sh_valid_in,
  input  logic [1:0] sync_hdr,
  output logic       block_lock,
  output logic       rx_slip
);
  logic hdr_ok;
  assign hdr_ok = (sync_hdr == 2'b01) || (sync_hdr == 2'b10);
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin block_lock <= 0; rx_slip <= 0; end
    else if (sh_valid_in) begin
      rx_slip <= !hdr_ok;
      if (hdr_ok) block_lock <= 1'b1;
    end
  end
endmodule
"""

    lock_golden = """module serdes_block_lock_fsm (
  input  logic       clk,
  input  logic       rst_n,
  input  logic       sh_valid_in,
  input  logic [1:0] sync_hdr,
  output logic       block_lock,
  output logic       rx_slip
);
  logic       hdr_ok;
  logic [6:0] sh_cnt;
  logic [4:0] sh_invalid_cnt;
  assign hdr_ok = (sync_hdr == 2'b01) || (sync_hdr == 2'b10);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      block_lock <= 1'b0;
      rx_slip <= 1'b0;
      sh_cnt <= 7'd0;
      sh_invalid_cnt <= 5'd0;
    end else begin
      rx_slip <= 1'b0;
      if (sh_valid_in) begin
        if (!block_lock) begin
          if (hdr_ok) begin
            if (sh_cnt == 7'd63) begin
              block_lock     <= 1'b1;
              sh_cnt         <= 7'd0;
              sh_invalid_cnt <= 5'd0;
            end else begin
              sh_cnt <= sh_cnt + 7'd1;
            end
          end else begin
            sh_cnt  <= 7'd0;
            rx_slip <= 1'b1;
          end
        end else begin
          // Locked: monitor 64-block window for >= 16 invalid headers
          if (!hdr_ok && (sh_invalid_cnt == 5'd15)) begin
            block_lock     <= 1'b0;
            sh_cnt         <= 7'd0;
            sh_invalid_cnt <= 5'd0;
            rx_slip        <= 1'b1;
          end else if (sh_cnt == 7'd63) begin
            sh_cnt         <= 7'd0;
            sh_invalid_cnt <= 5'd0;
          end else begin
            sh_cnt <= sh_cnt + 7'd1;
            if (!hdr_ok) sh_invalid_cnt <= sh_invalid_cnt + 5'd1;
          end
        end
      end
    end
  end
endmodule
"""

    ebuf_buggy = """module serdes_elastic_buf (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        wr_en,
  input  logic [65:0] wr_block,
  input  logic        rd_en,
  output logic [65:0] rd_block,
  output logic        overflow_err,
  output logic        underflow_err,
  output logic [4:0]  occ_out,
  output logic        skp_deleted,
  output logic        skp_inserted
);
  logic [65:0] mem [0:15];
  logic [3:0]  wptr, rptr;
  logic [4:0]  cnt;
  assign occ_out = cnt;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wptr <= 0; rptr <= 0; cnt <= 0;
      rd_block <= 66'd0; overflow_err <= 0; underflow_err <= 0; skp_deleted <= 0; skp_inserted <= 0;
    end else begin
      skp_deleted <= 0; skp_inserted <= 0;
      if (wr_en && cnt == 5'd16) overflow_err <= 1'b1;
      if (rd_en && cnt == 5'd0)  underflow_err <= 1'b1;
      if (wr_en && cnt < 5'd16) begin mem[wptr] <= wr_block; wptr <= wptr + 4'd1; end
      if (rd_en && cnt > 5'd0)  begin rd_block <= mem[rptr]; rptr <= rptr + 4'd1; end
      cnt <= cnt + ((wr_en && cnt < 5'd16) ? 5'd1 : 5'd0) - ((rd_en && cnt > 5'd0) ? 5'd1 : 5'd0);
    end
  end
endmodule
"""

    ebuf_golden = """module serdes_elastic_buf (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        wr_en,
  input  logic [65:0] wr_block,
  input  logic        rd_en,
  output logic [65:0] rd_block,
  output logic        overflow_err,
  output logic        underflow_err,
  output logic [4:0]  occ_out,
  output logic        skp_deleted,
  output logic        skp_inserted
);
  localparam logic [65:0] IDLE_SKP_BLK = {2'b10, 56'd0, 8'h1E};
  logic [65:0] mem [0:15];
  logic [3:0]  wptr, rptr;
  logic [4:0]  cnt;
  assign occ_out = cnt;

  logic wr_is_skp, do_del_skp, do_wr, do_ins_skp, do_rd;
  assign wr_is_skp  = (wr_block[65:64] == 2'b10) && (wr_block[7:0] == 8'h1E);
  assign do_del_skp = wr_en && wr_is_skp && (cnt >= 5'd11);
  assign do_wr      = wr_en && !do_del_skp && (cnt < 5'd16);
  assign do_ins_skp = rd_en && (cnt <= 5'd4);
  assign do_rd      = rd_en && !do_ins_skp && (cnt > 5'd0);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wptr <= 0; rptr <= 0; cnt <= 0;
      rd_block <= IDLE_SKP_BLK;
      overflow_err <= 0; underflow_err <= 0;
      skp_deleted <= 0; skp_inserted <= 0;
    end else begin
      skp_deleted  <= do_del_skp;
      skp_inserted <= do_ins_skp;
      if (wr_en && !do_del_skp && cnt == 5'd16) overflow_err <= 1'b1;
      if (rd_en && !do_ins_skp && cnt == 5'd0)  underflow_err <= 1'b1;

      if (do_wr) begin
        mem[wptr] <= wr_block;
        wptr <= wptr + 4'd1;
      end
      if (do_ins_skp) begin
        rd_block <= IDLE_SKP_BLK;
      end else if (do_rd) begin
        rd_block <= mem[rptr];
        rptr <= rptr + 4'd1;
      end
      cnt <= cnt + (do_wr ? 5'd1 : 5'd0) - (do_rd ? 5'd1 : 5'd0);
    end
  end
endmodule
"""

    top_sv = """module serdes_pcs_top (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        tx_en,
  input  logic [57:0] tx_seed,
  input  logic [63:0] tx_plain,
  output logic [63:0] tx_scrambled,
  input  logic        rx_en,
  input  logic [57:0] rx_seed,
  input  logic [1:0]  rx_sync_hdr,
  input  logic [63:0] rx_scrambled_in,
  output logic [63:0] rx_plain_out,
  output logic        block_lock,
  output logic        rx_slip,
  input  logic        eb_wr_en,
  input  logic [65:0] eb_wr_block,
  input  logic        eb_rd_en,
  output logic [65:0] eb_rd_block,
  output logic        eb_overflow,
  output logic        eb_underflow,
  output logic [4:0]  eb_occ,
  output logic        eb_skp_del,
  output logic        eb_skp_ins
);
  serdes_scrambler64 u_tx (
    .clk(clk), .rst_n(rst_n), .is_descrambler(1'b0), .en(tx_en),
    .seed_init(tx_seed), .data_in(tx_plain), .data_out(tx_scrambled)
  );
  serdes_scrambler64 u_rx (
    .clk(clk), .rst_n(rst_n), .is_descrambler(1'b1), .en(rx_en),
    .seed_init(rx_seed), .data_in(rx_scrambled_in), .data_out(rx_plain_out)
  );
  serdes_block_lock_fsm u_lock (
    .clk(clk), .rst_n(rst_n), .sh_valid_in(rx_en), .sync_hdr(rx_sync_hdr),
    .block_lock(block_lock), .rx_slip(rx_slip)
  );
  serdes_elastic_buf u_eb (
    .clk(clk), .rst_n(rst_n), .wr_en(eb_wr_en), .wr_block(eb_wr_block),
    .rd_en(eb_rd_en), .rd_block(eb_rd_block),
    .overflow_err(eb_overflow), .underflow_err(eb_underflow),
    .occ_out(eb_occ), .skp_deleted(eb_skp_del), .skp_inserted(eb_skp_ins)
  );
endmodule
"""

    smoke_tb = """module tb_smoke;
  logic clk = 0, rst_n = 0, tx_en = 0, rx_en = 0, eb_wr_en = 0, eb_rd_en = 0;
  logic [57:0] tx_seed = 58'h123456789ABCDEF, rx_seed = 58'h123456789ABCDEF;
  logic [63:0] tx_plain = 0, tx_scrambled, rx_scrambled_in, rx_plain_out;
  logic [1:0]  rx_sync_hdr = 2'b01;
  logic        block_lock, rx_slip, eb_overflow, eb_underflow, eb_skp_del, eb_skp_ins;
  logic [65:0] eb_wr_block = 0, eb_rd_block;
  logic [4:0]  eb_occ;
  assign rx_scrambled_in = tx_scrambled;
  serdes_pcs_top dut (.*);
  always #5 clk = ~clk;

  initial begin
    rst_n = 0; #12; rst_n = 1;
    // Basic PCS smoke check
    @(negedge clk); tx_en = 1; rx_en = 1; tx_plain = 64'h0;
    @(posedge clk); #1;
    if (eb_overflow || eb_underflow) begin $display("FAIL smoke eb"); $finish; end
    $display("PASS smoke_serdes");
    $finish;
  end
endmodule
"""

    hidden_tb = """module tb_serdes_epic;
  logic clk = 0, rst_n = 0, tx_en = 0, rx_en = 0, eb_wr_en = 0, eb_rd_en = 0;
  // Intentionally DIFFERENT TX and RX seeds to prove self-synchronizing Clause 49 scrambler!
  logic [57:0] tx_seed = 58'h3FF_CAFE_BABE_1234;
  logic [57:0] rx_seed = 58'h000_0000_0000_0001;
  logic [63:0] tx_plain = 0, tx_scrambled, rx_scrambled_in, rx_plain_out;
  logic [1:0]  rx_sync_hdr = 2'b01;
  logic        block_lock, rx_slip, eb_overflow, eb_underflow, eb_skp_del, eb_skp_ins;
  logic [65:0] eb_wr_block = 0, eb_rd_block;
  logic [4:0]  eb_occ;
  assign rx_scrambled_in = tx_scrambled;
  serdes_pcs_top dut (.*);
  always #5 clk = ~clk;

  int i, del_cnt, ins_cnt, data_rx;
  logic [63:0] pat;

  initial begin
    rst_n = 0; #12; rst_n = 1;

    // 1. Self-synchronizing scrambler test + 64-header Block-Lock FSM!
    //    First block warms up the 58-bit shift register; blocks 1..63 MUST match bit-for-bit!
    //    block_lock MUST stay 0 through block 62, and assert 1 on block 63 (64th consecutive valid header)!
    for (i = 0; i < 64; i = i + 1) begin
      pat = {32'(i * 32'h9E37_79B9), 32'(i ^ 32'hA5A5_5A5A)};
      @(negedge clk); tx_en = 1; rx_en = 1; tx_plain = pat; rx_sync_hdr = (i % 3 == 0) ? 2'b10 : 2'b01;
      #1;
      if (i >= 1 && rx_plain_out !== pat) begin
        $display("FAIL scram_selfsync i=%0d got=%0h exp=%0h", i, rx_plain_out, pat); $finish;
      end
      @(posedge clk); #1;
      if (i < 63 && block_lock !== 1'b0) begin $display("FAIL premature_lock i=%0d", i); $finish; end
      if (i == 63 && block_lock !== 1'b1) begin $display("FAIL missed_lock_at_64"); $finish; end
    end

    // 2. Inject 16 invalid sync headers (2'b00 / 2'b11) inside 64-block window -> MUST drop block_lock!
    for (i = 0; i < 16; i = i + 1) begin
      @(negedge clk); rx_sync_hdr = (i % 2 == 0) ? 2'b00 : 2'b11;
      @(posedge clk); #1;
    end
    if (block_lock !== 1'b0) begin $display("FAIL lock_did_not_drop_after_16_errs"); $finish; end

    // 3. Elastic Buffer Fast-TX (high-watermark IDLE/SKP deletion) + Slow-TX (low-watermark IDLE/SKP insertion)
    tx_en = 0; rx_en = 0; del_cnt = 0; ins_cnt = 0; data_rx = 0;
    // Fill to 12 entries (8 data + 4 IDLE), then push 6 more IDLEs while not reading -> MUST delete IDLEs without overflow!
    for (i = 0; i < 12; i = i + 1) begin
      @(negedge clk); eb_wr_en = 1; eb_rd_en = 0;
      eb_wr_block = (i < 8) ? {2'b01, 64'hD000_0000_0000_0000 + i} : {2'b10, 56'd0, 8'h1E};
      @(posedge clk); #1;
      if (eb_skp_del) del_cnt = del_cnt + 1;
    end
    for (i = 0; i < 6; i = i + 1) begin
      @(negedge clk); eb_wr_en = 1; eb_rd_en = 0; eb_wr_block = {2'b10, 56'd0, 8'h1E};
      @(posedge clk); #1;
      if (eb_skp_del) del_cnt = del_cnt + 1;
    end
    if (eb_overflow || del_cnt < 5) begin $display("FAIL eb_del ovf=%0b del=%0d", eb_overflow, del_cnt); $finish; end

    // Drain until low watermark -> MUST insert IDLE/SKP without underflow and preserve ALL 8 data blocks in exact order!
    @(negedge clk); eb_wr_en = 0;
    for (i = 0; i < 18; i = i + 1) begin
      @(negedge clk); eb_rd_en = 1;
      @(posedge clk); #1;
      if (eb_skp_ins) ins_cnt = ins_cnt + 1;
      if (eb_rd_block[65:64] == 2'b01) begin
        if (eb_rd_block[63:0] !== (64'hD000_0000_0000_0000 + data_rx)) begin
          $display("FAIL eb_data_order got=%0h exp=%0d", eb_rd_block[63:0], data_rx); $finish;
        end
        data_rx = data_rx + 1;
      end
    end
    if (eb_underflow || ins_cnt < 3 || data_rx < 6) begin
      $display("FAIL eb_ins udf=%0b ins=%0d drx=%0d", eb_underflow, ins_cnt, data_rx); $finish;
    end

    $display("PASS serdes_64b66b_pcs_epic del=%0d ins=%0d drx=%0d", del_cnt, ins_cnt, data_rx);
    $display("METRIC skp_del=%0d", del_cnt);
    $finish;
  end
endmodule
"""

    return {
        "id": "L4_epic_serdes_64b66b_pcs_and_elastic_buf",
        "tier": "L4_epic",
        "category": "epic_serdes_pcs",
        "course_alignment": "IEEE 802.3 Clause 49 High-Speed SerDes PCS + UW-Madison ECE 551/755",
        "title": "High-Speed SerDes 64b/66b PCS (1+x^39+x^58 Scrambler, 64-Header Lock FSM & Elastic Buffer)",
        "capability_axes": ["serdes_64b66b", "clause49_scrambler", "block_lock_fsm", "elastic_buffer", "ppa_exponential"],
        "hint_level_1": "Check Clause 49 tap index (38 vs 37) and descrambler feedback source (scrambled data_in[i], not y[i]), implement the 64-valid / 16-invalid-in-64 FSM counters, and gate IDLE/SKP delete/insert on watermarks >=11 and <=4.",
        "rtl_order": [
            "rtl/serdes_scrambler64.sv",
            "rtl/serdes_block_lock_fsm.sv",
            "rtl/serdes_elastic_buf.sv",
            "rtl/serdes_pcs_top.sv",
        ],
        "top_rtl_module": "serdes_pcs_top",
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_serdes_epic.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_serdes_epic",
        "ppa_ref": PPAStandardReference(
            synth_area_std=35500.0,
            synth_area_worst=72000.0,
            fmax_mhz_std=2300.0,
            fmax_mhz_worst=1200.0,
            power_mw_std=32.0,
            power_mw_worst=68.0,
            max_ff_limit=1600,
        ),
        "starter_files": {
            "README.md": readme,
            "rtl/serdes_scrambler64.sv": scram_buggy,
            "rtl/serdes_block_lock_fsm.sv": lock_buggy,
            "rtl/serdes_elastic_buf.sv": ebuf_buggy,
            "rtl/serdes_pcs_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/serdes_scrambler64.sv": scram_golden,
            "rtl/serdes_block_lock_fsm.sv": lock_golden,
            "rtl/serdes_elastic_buf.sv": ebuf_golden,
        },
    }


def get_tier4_epic_io_tasks() -> list[dict[str, Any]]:
    return [
        _task_epic_axi4_full(),
        _task_epic_tilelink_tlc(),
        _task_epic_sg_dma(),
        _task_epic_pcie_tlp(),
        _task_epic_serdes_pcs(),
    ]
