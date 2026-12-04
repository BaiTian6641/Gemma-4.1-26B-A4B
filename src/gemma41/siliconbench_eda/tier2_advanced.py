"""SiliconBench-EDA Tier 2: Advanced Subset (`L2_advanced`).

Five authentic, hard engineering problems covering:
1. `L2_bug_axi4lite_deadlock_strb`: Multi-file AXI4-Lite slave repo (smoke PASSES!) hiding
   3 silicon bugs: A3.2.1 `awready <- wvalid` deadlock, missing `wstrb` masking, sticky `rresp`.
2. `L2_bug_snooping_msi_coherence_rtl`: Multi-file 2-core Snooping MSI L1 cache repo (smoke PASSES!)
   hiding 2 coherence bugs across 2 files: silent `S->M` upgrade (SWMR violation) & dropped dirty
   snoop intervention on remote `BusRd`/`BusRdX`.
3. `L2_bug_ooo_rat_freelist_leak_rtl`: Multi-file OoO Rename RAT + Free-List checkpoint recovery repo
   (smoke PASSES!) hiding 2 long-tail bugs: Free-List `rd_ptr` leak on branch mispredict & `x0` alloc leak.
4. `L2_verif_mutant_killer_async_fifo`: Real Mutation-Testing Grader — agent authors self-checking
   `tb/tb_user.sv` graded by live Verilator against Golden RTL (`PASS`) + 5 compiled silicon mutants.
5. `L2_phys_shift_left_timing_and_pnr`: Cross-layer Shift-Left Leiserson-Saxe RTL Retiming (Verilator)
   + parametric OpenROAD Tcl floorplan timing/congestion closure + 1024x1024 OKLCH visual heatmap.
"""
from __future__ import annotations

from typing import Any

from gemma41.chip_layout_multimodal_rsi import ParametricChipLayoutTaskGenerator
from gemma41.siliconbench_eda.tier1_foundation import _task_l1_async_fifo_cdc


# ---------------------------------------------------------------------------
# L2-1: Multi-File AXI4-Lite Latent Defect Hunting (Deadlock + WSTRB + RRESP)
# ---------------------------------------------------------------------------

def _task_l2_bug_axi4lite() -> dict[str, Any]:
    spec = """# L2_bug_axi4lite_deadlock_strb — Multi-File AXI4-Lite Slave Latent Defect Hunting
Workspace files: `rtl/axi4lite_regbank.sv`, `rtl/axi4lite_slave_ctrl.sv`, `rtl/axi4lite_top.sv`, `tb/tb_smoke.sv`.
`tb/tb_smoke.sv` currently PASSES, yet system integration fails under compliant AXI4-Lite masters.
Find and fix ALL latent silicon defects across the RTL files:
1. **AXI4-Lite Spec A3.2.1 Handshake Deadlock**: `awready` MUST NOT wait for `wvalid` (nor `wready` wait for `awvalid`) — AW and W channels must be accepted independently so a compliant master that waits for `awready` before driving `wvalid` never deadlocks.
2. **Byte-Lane `WSTRB` Masking**: Writes to mapped registers (`0x00, 0x04, 0x08, 0x0C`) must update ONLY bytes where `wstrb[b] == 1'b1`, preserving unmasked bytes.
3. **Read Response (`RRESP`)**: Mapped addresses (`addr[7:2] < 4`, aligned) must return `RRESP = 2'b00 (OKAY)`; unmapped addresses return `RRESP = 2'b10 (SLVERR)` without sticking on subsequent valid reads.
"""
    buggy_regbank = """module axi4lite_regbank (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        wr_en,
    input  logic [7:0]  wr_addr,
    input  logic [31:0] wr_data,
    input  logic [3:0]  wr_strb,
    input  logic [7:0]  rd_addr,
    output logic [31:0] rd_data,
    output logic        rd_valid_addr
);
    logic [31:0] regs [0:3];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i++) regs[i] <= 32'd0;
        end else if (wr_en && wr_addr[7:4] == 4'd0) begin
            // BUG: ignores wr_strb byte-lane enables!
            regs[wr_addr[3:2]] <= wr_data;
        end
    end

    always_comb begin
        rd_valid_addr = (rd_addr[7:4] == 4'd0) && (rd_addr[1:0] == 2'b00);
        rd_data       = rd_valid_addr ? regs[rd_addr[3:2]] : 32'hDEAD_BEEF;
    end
endmodule
"""
    fixed_regbank = """module axi4lite_regbank (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        wr_en,
    input  logic [7:0]  wr_addr,
    input  logic [31:0] wr_data,
    input  logic [3:0]  wr_strb,
    input  logic [7:0]  rd_addr,
    output logic [31:0] rd_data,
    output logic        rd_valid_addr
);
    logic [31:0] regs [0:3];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i++) regs[i] <= 32'd0;
        end else if (wr_en && wr_addr[7:4] == 4'd0 && wr_addr[1:0] == 2'b00) begin
            if (wr_strb[0]) regs[wr_addr[3:2]][7:0]   <= wr_data[7:0];
            if (wr_strb[1]) regs[wr_addr[3:2]][15:8]  <= wr_data[15:8];
            if (wr_strb[2]) regs[wr_addr[3:2]][23:16] <= wr_data[23:16];
            if (wr_strb[3]) regs[wr_addr[3:2]][31:24] <= wr_data[31:24];
        end
    end

    always_comb begin
        rd_valid_addr = (rd_addr[7:4] == 4'd0) && (rd_addr[1:0] == 2'b00);
        rd_data       = rd_valid_addr ? regs[rd_addr[3:2]] : 32'hDEAD_BEEF;
    end
endmodule
"""
    buggy_ctrl = """module axi4lite_slave_ctrl (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        awvalid,
    output logic        awready,
    input  logic [7:0]  awaddr,
    input  logic        wvalid,
    output logic        wready,
    input  logic [31:0] wdata,
    input  logic [3:0]  wstrb,
    output logic        bvalid,
    input  logic        bready,
    output logic [1:0]  bresp,
    input  logic        arvalid,
    output logic        arready,
    input  logic [7:0]  araddr,
    output logic        rvalid,
    input  logic        rready,
    output logic [31:0] rdata,
    output logic [1:0]  rresp,
    output logic        reg_wr_en,
    output logic [7:0]  reg_wr_addr,
    output logic [31:0] reg_wr_data,
    output logic [3:0]  reg_wr_strb,
    output logic [7:0]  reg_rd_addr,
    input  logic [31:0] reg_rd_data,
    input  logic        reg_rd_valid_addr
);
    // BUG 1: Combinational coupling awready <-> wvalid violates AXI4-Lite A3.2.1 (deadlocks compliant masters!)
    assign awready     = !bvalid && awvalid && wvalid;
    assign wready      = !bvalid && awvalid && wvalid;
    assign reg_wr_en   = awvalid && awready && wvalid && wready;
    assign reg_wr_addr = awaddr;
    assign reg_wr_data = wdata;
    assign reg_wr_strb = wstrb;

    assign arready     = !rvalid;
    assign reg_rd_addr = araddr;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bvalid <= 1'b0;
            bresp  <= 2'b00;
            rvalid <= 1'b0;
            rdata  <= 32'd0;
            rresp  <= 2'b00;
        end else begin
            if (reg_wr_en) begin
                bvalid <= 1'b1;
                bresp  <= (awaddr[7:4] == 4'd0 && awaddr[1:0] == 2'b00) ? 2'b00 : 2'b10;
            end else if (bvalid && bready) begin
                bvalid <= 1'b0;
            end

            if (arvalid && arready) begin
                rvalid <= 1'b1;
                rdata  <= reg_rd_data;
                // BUG 3: sticky rresp — sets 2'b10 on error, never clears back to 2'b00!
                if (!reg_rd_valid_addr)
                    rresp <= 2'b10;
            end else if (rvalid && rready) begin
                rvalid <= 1'b0;
            end
        end
    end
endmodule
"""
    fixed_ctrl = """module axi4lite_slave_ctrl (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        awvalid,
    output logic        awready,
    input  logic [7:0]  awaddr,
    input  logic        wvalid,
    output logic        wready,
    input  logic [31:0] wdata,
    input  logic [3:0]  wstrb,
    output logic        bvalid,
    input  logic        bready,
    output logic [1:0]  bresp,
    input  logic        arvalid,
    output logic        arready,
    input  logic [7:0]  araddr,
    output logic        rvalid,
    input  logic        rready,
    output logic [31:0] rdata,
    output logic [1:0]  rresp,
    output logic        reg_wr_en,
    output logic [7:0]  reg_wr_addr,
    output logic [31:0] reg_wr_data,
    output logic [3:0]  reg_wr_strb,
    output logic [7:0]  reg_rd_addr,
    input  logic [31:0] reg_rd_data,
    input  logic        reg_rd_valid_addr
);
    logic        aw_seen_q, w_seen_q;
    logic [7:0]  aw_addr_q;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;

    // Independent AW and W channel acceptance (zero cross-channel dependency -> deadlock-free)
    assign awready = !aw_seen_q && !bvalid;
    assign wready  = !w_seen_q  && !bvalid;

    logic aw_fire, w_fire;
    assign aw_fire = awvalid && awready;
    assign w_fire  = wvalid  && wready;

    logic both_ready;
    assign both_ready  = (aw_seen_q || aw_fire) && (w_seen_q || w_fire) && !bvalid;
    assign reg_wr_en   = both_ready;
    assign reg_wr_addr = aw_seen_q ? aw_addr_q : awaddr;
    assign reg_wr_data = w_seen_q  ? w_data_q  : wdata;
    assign reg_wr_strb = w_seen_q  ? w_strb_q  : wstrb;

    assign arready     = !rvalid;
    assign reg_rd_addr = araddr;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_seen_q <= 1'b0;
            w_seen_q  <= 1'b0;
            aw_addr_q <= 8'd0;
            w_data_q  <= 32'd0;
            w_strb_q  <= 4'd0;
            bvalid    <= 1'b0;
            bresp     <= 2'b00;
            rvalid    <= 1'b0;
            rdata     <= 32'd0;
            rresp     <= 2'b00;
        end else begin
            if (both_ready) begin
                aw_seen_q <= 1'b0;
                w_seen_q  <= 1'b0;
                bvalid    <= 1'b1;
                bresp     <= (reg_wr_addr[7:4] == 4'd0 && reg_wr_addr[1:0] == 2'b00) ? 2'b00 : 2'b10;
            end else begin
                if (aw_fire) begin
                    aw_seen_q <= 1'b1;
                    aw_addr_q <= awaddr;
                end
                if (w_fire) begin
                    w_seen_q <= 1'b1;
                    w_data_q <= wdata;
                    w_strb_q <= wstrb;
                end
                if (bvalid && bready)
                    bvalid <= 1'b0;
            end

            if (arvalid && arready) begin
                rvalid <= 1'b1;
                rdata  <= reg_rd_data;
                rresp  <= reg_rd_valid_addr ? 2'b00 : 2'b10;
            end else if (rvalid && rready) begin
                rvalid <= 1'b0;
            end
        end
    end
endmodule
"""
    top_sv = """module axi4lite_top (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        awvalid,
    output logic        awready,
    input  logic [7:0]  awaddr,
    input  logic        wvalid,
    output logic        wready,
    input  logic [31:0] wdata,
    input  logic [3:0]  wstrb,
    output logic        bvalid,
    input  logic        bready,
    output logic [1:0]  bresp,
    input  logic        arvalid,
    output logic        arready,
    input  logic [7:0]  araddr,
    output logic        rvalid,
    input  logic        rready,
    output logic [31:0] rdata,
    output logic [1:0]  rresp
);
    logic        reg_wr_en, reg_rd_valid_addr;
    logic [7:0]  reg_wr_addr, reg_rd_addr;
    logic [31:0] reg_wr_data, reg_rd_data;
    logic [3:0]  reg_wr_strb;

    axi4lite_slave_ctrl u_ctrl(.*);
    axi4lite_regbank u_reg (
        .clk(clk), .rst_n(rst_n),
        .wr_en(reg_wr_en), .wr_addr(reg_wr_addr), .wr_data(reg_wr_data), .wr_strb(reg_wr_strb),
        .rd_addr(reg_rd_addr), .rd_data(reg_rd_data), .rd_valid_addr(reg_rd_valid_addr)
    );
endmodule
"""
    smoke_tb = """module tb_smoke;
    logic clk = 0, rst_n = 0;
    logic awvalid = 0, awready, wvalid = 0, wready, bvalid, bready = 1;
    logic [7:0] awaddr = 0, araddr = 0;
    logic [31:0] wdata = 0, rdata;
    logic [3:0] wstrb = 4'hF;
    logic [1:0] bresp, rresp;
    logic arvalid = 0, arready, rvalid, rready = 1;
    axi4lite_top dut(.*);
    always #5 clk = ~clk;
    initial begin
        @(negedge clk); rst_n = 1;
        // Smoke drives AW+W together with full strobe 4'hF -> passes buggy starter!
        @(negedge clk); awvalid = 1; awaddr = 8'h04; wvalid = 1; wdata = 32'h1234_5678; wstrb = 4'hF;
        @(posedge clk);
        @(negedge clk); awvalid = 0; wvalid = 0;
        @(posedge clk);
        @(negedge clk); arvalid = 1; araddr = 8'h04;
        @(posedge clk);
        @(negedge clk); arvalid = 0;
        if (!rvalid || rdata !== 32'h1234_5678 || rresp !== 2'b00) begin
            $display("FAIL smoke"); $finish;
        end
        $display("PASS"); $finish;
    end
endmodule
"""
    hidden_tb = """module tb_axi4lite_hidden;
    logic clk = 0, rst_n = 0;
    logic awvalid = 0, awready, wvalid = 0, wready, bvalid, bready = 1;
    logic [7:0] awaddr = 0, araddr = 0;
    logic [31:0] wdata = 0, rdata;
    logic [3:0] wstrb = 4'hF;
    logic [1:0] bresp, rresp;
    logic arvalid = 0, arready, rvalid, rready = 1;
    axi4lite_top dut(.*);
    always #5 clk = ~clk;

    task automatic do_read(input logic [7:0] addr, output logic [31:0] d, output logic [1:0] resp);
        @(negedge clk); arvalid = 1; araddr = addr; rready = 1;
        while (!arready) @(posedge clk);
        @(posedge clk);
        @(negedge clk); arvalid = 0;
        while (!rvalid) @(posedge clk);
        d = rdata; resp = rresp;
        @(posedge clk);
    endtask

    logic [31:0] rd_val;
    logic [1:0]  rd_rsp;
    int wait_c;

    initial begin
        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1;

        // Test 1: Compliant master asserts AWVALID FIRST and waits for AWREADY before asserting WVALID!
        @(negedge clk); awvalid = 1; awaddr = 8'h08; wvalid = 0; bready = 1;
        wait_c = 0;
        while (!awready && wait_c < 10) begin @(posedge clk); wait_c++; end
        if (!awready) begin $display("FAIL deadlock_aw_waits_for_w"); $finish; end
        @(posedge clk);
        @(negedge clk); awvalid = 0; wvalid = 1; wdata = 32'hAABB_CCDD; wstrb = 4'b1111;
        wait_c = 0;
        while (!wready && wait_c < 10) begin @(posedge clk); wait_c++; end
        if (!wready) begin $display("FAIL deadlock_w_after_aw"); $finish; end
        @(posedge clk);
        @(negedge clk); wvalid = 0;
        wait_c = 0;
        while (!bvalid && wait_c < 10) begin @(posedge clk); wait_c++; end
        if (!bvalid || bresp !== 2'b00) begin $display("FAIL bresp1"); $finish; end
        @(posedge clk);

        // Test 2: Partial WSTRB write (W presented BEFORE AW, byte 1 only!)
        @(negedge clk); wvalid = 1; wdata = 32'h0000_5500; wstrb = 4'b0010; awvalid = 0;
        wait_c = 0;
        while (!wready && wait_c < 10) begin @(posedge clk); wait_c++; end
        if (!wready) begin $display("FAIL deadlock_w_before_aw"); $finish; end
        @(posedge clk);
        @(negedge clk); wvalid = 0; awvalid = 1; awaddr = 8'h08;
        wait_c = 0;
        while (!awready && wait_c < 10) begin @(posedge clk); wait_c++; end
        if (!awready) begin $display("FAIL deadlock_aw_after_w"); $finish; end
        @(posedge clk);
        @(negedge clk); awvalid = 0;
        while (!bvalid) @(posedge clk);
        @(posedge clk);

        do_read(8'h08, rd_val, rd_rsp);
        if (rd_val !== 32'hAABB_55DD || rd_rsp !== 2'b00) begin
            $display("FAIL wstrb_mask got=%h resp=%b", rd_val, rd_rsp);
            $finish;
        end

        // Test 3: Read unmapped address -> SLVERR, then read valid address -> MUST clear back to OKAY!
        do_read(8'hF0, rd_val, rd_rsp);
        if (rd_rsp !== 2'b10) begin $display("FAIL unmapped_slverr resp=%b", rd_rsp); $finish; end
        do_read(8'h08, rd_val, rd_rsp);
        if (rd_rsp !== 2'b00 || rd_val !== 32'hAABB_55DD) begin
            $display("FAIL sticky_rresp resp=%b data=%h", rd_rsp, rd_val);
            $finish;
        end

        $display("METRIC bugs_verified=3");
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L2_bug_axi4lite_deadlock_strb",
        "tier": "L2_advanced",
        "category": "latent_defect_hunting",
        "title": "Multi-File AXI4-Lite Slave Deadlock, WSTRB & Sticky RRESP Bug Hunt",
        "capability_axes": ["defect_hunting", "rtl_concurrency", "protocol_compliance"],
        "starter_files": {
            "spec/AXI4_SPEC.md": spec,
            "rtl/axi4lite_regbank.sv": buggy_regbank,
            "rtl/axi4lite_slave_ctrl.sv": buggy_ctrl,
            "rtl/axi4lite_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/axi4lite_regbank.sv": fixed_regbank,
            "rtl/axi4lite_slave_ctrl.sv": fixed_ctrl,
        },
        "rtl_order": ["rtl/axi4lite_regbank.sv", "rtl/axi4lite_slave_ctrl.sv", "rtl/axi4lite_top.sv"],
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_axi4lite_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_axi4lite_hidden",
    }


# ---------------------------------------------------------------------------
# L2-2: Multi-File 2-Core Snooping MSI Coherence Bug Hunt
# ---------------------------------------------------------------------------

def _task_l2_bug_snooping_msi() -> dict[str, Any]:
    spec = """# L2_bug_snooping_msi_coherence_rtl — 2-Core Snooping MSI Coherent L1 Cache Bug Hunt
Workspace files: `rtl/l1_msi_cache.sv`, `rtl/snoop_bus_arbiter.sv`, `rtl/dual_core_coh_top.sv`, `tb/tb_smoke.sv`.
Single-core `tb/tb_smoke.sv` PASSES, yet dual-core linearizability fails under shared read/write workloads!
Find and fix ALL latent cache coherence defects across the RTL files:
1. **SWMR Invariant on `S -> M` Upgrade (`rtl/l1_msi_cache.sv`)**: A write hit in Shared (`S`) state MUST request a `BUS_UPGR` (`2'd3`) transaction on the snoop bus so the peer core invalidates its `S` copy before transitioning to Modified (`M`).
2. **Data-Value Invariant on Dirty Snoop Intervention (`rtl/snoop_bus_arbiter.sv`)**: When the peer core holds the requested line in Modified (`M`, `snoop_hit_dirty == 1`), `snoop_bus_arbiter` MUST forward `snoop_data_out` to the requesting core AND write the dirty value back to backing memory (rather than serving stale backing memory!).
"""
    buggy_cache = """module l1_msi_cache (
    input  logic        clk,
    input  logic        rst_n,
    // Core request interface
    input  logic        cpu_valid,
    input  logic        cpu_we,
    input  logic [3:0]  cpu_addr,
    input  logic [31:0] cpu_wdata,
    output logic        cpu_done,
    output logic [31:0] cpu_rdata,
    // Bus request interface
    output logic        bus_req_valid,
    output logic [1:0]  bus_req_cmd,   // 1=BusRd, 2=BusRdX, 3=BusUpgr
    output logic [3:0]  bus_req_addr,
    input  logic        bus_grant,
    input  logic [31:0] bus_rdata,
    // Snoop from peer bus transaction
    input  logic        snoop_valid,
    input  logic [1:0]  snoop_cmd,
    input  logic [3:0]  snoop_addr,
    output logic        snoop_hit_dirty,
    output logic [31:0] snoop_data_out,
    // Writeback eviction port
    output logic        evict_wb_en,
    output logic [3:0]  evict_wb_addr,
    output logic [31:0] evict_wb_data
);
    localparam logic [1:0] ST_I = 2'd0, ST_S = 2'd1, ST_M = 2'd2;
    localparam logic [1:0] CMD_RD = 2'd1, CMD_RDX = 2'd2, CMD_UPGR = 2'd3;

    logic [1:0]  state [0:3];
    logic [1:0]  tag   [0:3];
    logic [31:0] data  [0:3];

    logic [1:0] idx, req_tag, snp_idx, snp_tag;
    assign idx     = cpu_addr[1:0];
    assign req_tag = cpu_addr[3:2];
    assign snp_idx = snoop_addr[1:0];
    assign snp_tag = snoop_addr[3:2];

    logic tag_match;
    assign tag_match = (state[idx] != ST_I) && (tag[idx] == req_tag);

    // BUG 1: Treats Write in ST_S as a local hit (silent S->M without BusUpgr invalidating peer!)
    logic local_hit;
    assign local_hit = cpu_valid && tag_match;

    assign bus_req_valid = cpu_valid && !local_hit;
    assign bus_req_addr  = cpu_addr;
    assign bus_req_cmd   = cpu_we ? CMD_RDX : CMD_RD;

    assign cpu_done  = local_hit || bus_grant;
    assign cpu_rdata = local_hit ? data[idx] : bus_rdata;

    // Snoop response
    logic snp_match;
    assign snp_match       = snoop_valid && (state[snp_idx] != ST_I) && (tag[snp_idx] == snp_tag);
    assign snoop_hit_dirty = snp_match && (state[snp_idx] == ST_M);
    assign snoop_data_out  = data[snp_idx];

    // Dirty conflict eviction writeback on miss fill
    assign evict_wb_en   = bus_grant && (state[idx] == ST_M) && (tag[idx] != req_tag);
    assign evict_wb_addr = {tag[idx], idx};
    assign evict_wb_data = data[idx];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i++) begin
                state[i] <= ST_I;
                tag[i]   <= 2'd0;
                data[i]  <= 32'd0;
            end
        end else begin
            // Process snoop transitions first
            if (snp_match) begin
                if (snoop_cmd == CMD_RD) begin
                    if (state[snp_idx] == ST_M) state[snp_idx] <= ST_S;
                end else if (snoop_cmd == CMD_RDX || snoop_cmd == CMD_UPGR) begin
                    state[snp_idx] <= ST_I;
                end
            end

            // Process own core completion
            if (local_hit && cpu_we) begin
                state[idx] <= ST_M;
                data[idx]  <= cpu_wdata;
            end else if (bus_grant) begin
                tag[idx] <= req_tag;
                if (cpu_we) begin
                    state[idx] <= ST_M;
                    data[idx]  <= cpu_wdata;
                end else begin
                    state[idx] <= ST_S;
                    data[idx]  <= bus_rdata;
                end
            end
        end
    end
endmodule
"""
    fixed_cache = """module l1_msi_cache (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        cpu_valid,
    input  logic        cpu_we,
    input  logic [3:0]  cpu_addr,
    input  logic [31:0] cpu_wdata,
    output logic        cpu_done,
    output logic [31:0] cpu_rdata,
    output logic        bus_req_valid,
    output logic [1:0]  bus_req_cmd,
    output logic [3:0]  bus_req_addr,
    input  logic        bus_grant,
    input  logic [31:0] bus_rdata,
    input  logic        snoop_valid,
    input  logic [1:0]  snoop_cmd,
    input  logic [3:0]  snoop_addr,
    output logic        snoop_hit_dirty,
    output logic [31:0] snoop_data_out,
    output logic        evict_wb_en,
    output logic [3:0]  evict_wb_addr,
    output logic [31:0] evict_wb_data
);
    localparam logic [1:0] ST_I = 2'd0, ST_S = 2'd1, ST_M = 2'd2;
    localparam logic [1:0] CMD_RD = 2'd1, CMD_RDX = 2'd2, CMD_UPGR = 2'd3;

    logic [1:0]  state [0:3];
    logic [1:0]  tag   [0:3];
    logic [31:0] data  [0:3];

    logic [1:0] idx, req_tag, snp_idx, snp_tag;
    assign idx     = cpu_addr[1:0];
    assign req_tag = cpu_addr[3:2];
    assign snp_idx = snoop_addr[1:0];
    assign snp_tag = snoop_addr[3:2];

    logic tag_match, shared_wr_upgr, local_hit;
    assign tag_match      = (state[idx] != ST_I) && (tag[idx] == req_tag);
    assign shared_wr_upgr = cpu_valid && cpu_we && tag_match && (state[idx] == ST_S);
    // Write only hits locally in ST_M; ST_S write MUST acquire BusUpgr to invalidate peer!
    assign local_hit      = cpu_valid && tag_match && (!cpu_we || state[idx] == ST_M);

    assign bus_req_valid = cpu_valid && !local_hit;
    assign bus_req_addr  = cpu_addr;
    assign bus_req_cmd   = shared_wr_upgr ? CMD_UPGR : (cpu_we ? CMD_RDX : CMD_RD);

    assign cpu_done  = local_hit || bus_grant;
    assign cpu_rdata = local_hit ? data[idx] : bus_rdata;

    logic snp_match;
    assign snp_match       = snoop_valid && (state[snp_idx] != ST_I) && (tag[snp_idx] == snp_tag);
    assign snoop_hit_dirty = snp_match && (state[snp_idx] == ST_M);
    assign snoop_data_out  = data[snp_idx];

    assign evict_wb_en   = bus_grant && (state[idx] == ST_M) && (tag[idx] != req_tag);
    assign evict_wb_addr = {tag[idx], idx};
    assign evict_wb_data = data[idx];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i++) begin
                state[i] <= ST_I;
                tag[i]   <= 2'd0;
                data[i]  <= 32'd0;
            end
        end else begin
            if (snp_match) begin
                if (snoop_cmd == CMD_RD) begin
                    if (state[snp_idx] == ST_M) state[snp_idx] <= ST_S;
                end else if (snoop_cmd == CMD_RDX || snoop_cmd == CMD_UPGR) begin
                    state[snp_idx] <= ST_I;
                end
            end

            if (local_hit && cpu_we) begin
                state[idx] <= ST_M;
                data[idx]  <= cpu_wdata;
            end else if (bus_grant) begin
                tag[idx] <= req_tag;
                if (cpu_we) begin
                    state[idx] <= ST_M;
                    data[idx]  <= cpu_wdata;
                end else begin
                    state[idx] <= ST_S;
                    data[idx]  <= bus_rdata;
                end
            end
        end
    end
endmodule
"""
    buggy_bus = """module snoop_bus_arbiter (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        req0_valid,
    input  logic [1:0]  req0_cmd,
    input  logic [3:0]  req0_addr,
    output logic        gnt0,
    input  logic        req1_valid,
    input  logic [1:0]  req1_cmd,
    input  logic [3:0]  req1_addr,
    output logic        gnt1,
    output logic        snp0_valid,
    output logic [1:0]  snp0_cmd,
    output logic [3:0]  snp0_addr,
    input  logic        snp0_hit_dirty,
    input  logic [31:0] snp0_data,
    output logic        snp1_valid,
    output logic [1:0]  snp1_cmd,
    output logic [3:0]  snp1_addr,
    input  logic        snp1_hit_dirty,
    input  logic [31:0] snp1_data,
    input  logic        evict0_en,
    input  logic [3:0]  evict0_addr,
    input  logic [31:0] evict0_data,
    input  logic        evict1_en,
    input  logic [3:0]  evict1_addr,
    input  logic [31:0] evict1_data,
    output logic [31:0] bus_rdata
);
    logic [31:0] mem [0:15];
    logic        prio_q;

    always_comb begin
        gnt0 = 1'b0; gnt1 = 1'b0;
        if (req0_valid && req1_valid) begin
            gnt0 = !prio_q;
            gnt1 = prio_q;
        end else if (req0_valid) begin
            gnt0 = 1'b1;
        end else if (req1_valid) begin
            gnt1 = 1'b1;
        end

        snp1_valid = gnt0; snp1_cmd = req0_cmd; snp1_addr = req0_addr;
        snp0_valid = gnt1; snp0_cmd = req1_cmd; snp0_addr = req1_addr;

        // BUG 2: Always serves backing memory, ignoring peer dirty snoop intervention!
        bus_rdata = gnt0 ? mem[req0_addr] : mem[req1_addr];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prio_q <= 1'b0;
            for (int i = 0; i < 16; i++) mem[i] <= 32'h1000_0000 + i;
        end else begin
            if (gnt0 || gnt1) prio_q <= ~prio_q;
            if (evict0_en) mem[evict0_addr] <= evict0_data;
            if (evict1_en) mem[evict1_addr] <= evict1_data;
        end
    end
endmodule
"""
    fixed_bus = """module snoop_bus_arbiter (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        req0_valid,
    input  logic [1:0]  req0_cmd,
    input  logic [3:0]  req0_addr,
    output logic        gnt0,
    input  logic        req1_valid,
    input  logic [1:0]  req1_cmd,
    input  logic [3:0]  req1_addr,
    output logic        gnt1,
    output logic        snp0_valid,
    output logic [1:0]  snp0_cmd,
    output logic [3:0]  snp0_addr,
    input  logic        snp0_hit_dirty,
    input  logic [31:0] snp0_data,
    output logic        snp1_valid,
    output logic [1:0]  snp1_cmd,
    output logic [3:0]  snp1_addr,
    input  logic        snp1_hit_dirty,
    input  logic [31:0] snp1_data,
    input  logic        evict0_en,
    input  logic [3:0]  evict0_addr,
    input  logic [31:0] evict0_data,
    input  logic        evict1_en,
    input  logic [3:0]  evict1_addr,
    input  logic [31:0] evict1_data,
    output logic [31:0] bus_rdata
);
    logic [31:0] mem [0:15];
    logic        prio_q;

    always_comb begin
        gnt0 = 1'b0; gnt1 = 1'b0;
        if (req0_valid && req1_valid) begin
            gnt0 = !prio_q;
            gnt1 = prio_q;
        end else if (req0_valid) begin
            gnt0 = 1'b1;
        end else if (req1_valid) begin
            gnt1 = 1'b1;
        end

        snp1_valid = gnt0; snp1_cmd = req0_cmd; snp1_addr = req0_addr;
        snp0_valid = gnt1; snp0_cmd = req1_cmd; snp0_addr = req1_addr;

        // Snoop intervention: forward dirty peer data directly on BusRd/BusRdX
        if (gnt0)
            bus_rdata = snp1_hit_dirty ? snp1_data : mem[req0_addr];
        else if (gnt1)
            bus_rdata = snp0_hit_dirty ? snp0_data : mem[req1_addr];
        else
            bus_rdata = 32'd0;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prio_q <= 1'b0;
            for (int i = 0; i < 16; i++) mem[i] <= 32'h1000_0000 + i;
        end else begin
            if (gnt0 || gnt1) prio_q <= ~prio_q;
            if (evict0_en) mem[evict0_addr] <= evict0_data;
            if (evict1_en) mem[evict1_addr] <= evict1_data;
            // Write back dirty snooped line to memory so shared state stays clean
            if (gnt0 && snp1_hit_dirty) mem[req0_addr] <= snp1_data;
            if (gnt1 && snp0_hit_dirty) mem[req1_addr] <= snp0_data;
        end
    end
endmodule
"""
    top_sv = """module dual_core_coh_top (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        c0_valid,
    input  logic        c0_we,
    input  logic [3:0]  c0_addr,
    input  logic [31:0] c0_wdata,
    output logic        c0_done,
    output logic [31:0] c0_rdata,
    input  logic        c1_valid,
    input  logic        c1_we,
    input  logic [3:0]  c1_addr,
    input  logic [31:0] c1_wdata,
    output logic        c1_done,
    output logic [31:0] c1_rdata
);
    logic        req0_v, req1_v, gnt0, gnt1;
    logic [1:0]  req0_cmd, req1_cmd, snp0_cmd, snp1_cmd;
    logic [3:0]  req0_addr, req1_addr, snp0_addr, snp1_addr, ev0_addr, ev1_addr;
    logic        snp0_v, snp1_v, snp0_dirty, snp1_dirty, ev0_en, ev1_en;
    logic [31:0] snp0_d, snp1_d, ev0_d, ev1_d, bus_rdata;

    l1_msi_cache u_c0 (
        .clk(clk), .rst_n(rst_n),
        .cpu_valid(c0_valid), .cpu_we(c0_we), .cpu_addr(c0_addr), .cpu_wdata(c0_wdata),
        .cpu_done(c0_done), .cpu_rdata(c0_rdata),
        .bus_req_valid(req0_v), .bus_req_cmd(req0_cmd), .bus_req_addr(req0_addr),
        .bus_grant(gnt0), .bus_rdata(bus_rdata),
        .snoop_valid(snp0_v), .snoop_cmd(snp0_cmd), .snoop_addr(snp0_addr),
        .snoop_hit_dirty(snp0_dirty), .snoop_data_out(snp0_d),
        .evict_wb_en(ev0_en), .evict_wb_addr(ev0_addr), .evict_wb_data(ev0_d)
    );

    l1_msi_cache u_c1 (
        .clk(clk), .rst_n(rst_n),
        .cpu_valid(c1_valid), .cpu_we(c1_we), .cpu_addr(c1_addr), .cpu_wdata(c1_wdata),
        .cpu_done(c1_done), .cpu_rdata(c1_rdata),
        .bus_req_valid(req1_v), .bus_req_cmd(req1_cmd), .bus_req_addr(req1_addr),
        .bus_grant(gnt1), .bus_rdata(bus_rdata),
        .snoop_valid(snp1_v), .snoop_cmd(snp1_cmd), .snoop_addr(snp1_addr),
        .snoop_hit_dirty(snp1_dirty), .snoop_data_out(snp1_d),
        .evict_wb_en(ev1_en), .evict_wb_addr(ev1_addr), .evict_wb_data(ev1_d)
    );

    snoop_bus_arbiter u_bus (
        .clk(clk), .rst_n(rst_n),
        .req0_valid(req0_v), .req0_cmd(req0_cmd), .req0_addr(req0_addr), .gnt0(gnt0),
        .req1_valid(req1_v), .req1_cmd(req1_cmd), .req1_addr(req1_addr), .gnt1(gnt1),
        .snp0_valid(snp0_v), .snp0_cmd(snp0_cmd), .snp0_addr(snp0_addr), .snp0_hit_dirty(snp0_dirty), .snp0_data(snp0_d),
        .snp1_valid(snp1_v), .snp1_cmd(snp1_cmd), .snp1_addr(snp1_addr), .snp1_hit_dirty(snp1_dirty), .snp1_data(snp1_d),
        .evict0_en(ev0_en), .evict0_addr(ev0_addr), .evict0_data(ev0_d),
        .evict1_en(ev1_en), .evict1_addr(ev1_addr), .evict1_data(ev1_d),
        .bus_rdata(bus_rdata)
    );
endmodule
"""
    smoke_tb = """module tb_smoke;
    logic clk = 0, rst_n = 0;
    logic c0_valid = 0, c0_we = 0, c0_done, c1_valid = 0, c1_we = 0, c1_done;
    logic [3:0] c0_addr = 0, c1_addr = 0;
    logic [31:0] c0_wdata = 0, c0_rdata, c1_wdata = 0, c1_rdata;
    dual_core_coh_top dut(.*);
    always #5 clk = ~clk;
    initial begin
        @(negedge clk); rst_n = 1;
        // Disjoint addresses per core -> smoke passes on buggy starter!
        @(negedge clk); c0_valid = 1; c0_we = 1; c0_addr = 4'd1; c0_wdata = 32'hABCD_0001;
        @(posedge clk);
        @(negedge clk); c0_we = 0; #1;
        if (!c0_done || c0_rdata !== 32'hABCD_0001) begin $display("FAIL smoke c0"); $finish; end
        @(posedge clk);
        @(negedge clk); c0_valid = 0; c1_valid = 1; c1_we = 0; c1_addr = 4'd2; #1;
        if (!c1_done || c1_rdata !== 32'h1000_0002) begin $display("FAIL smoke c1"); $finish; end
        $display("PASS"); $finish;
    end
endmodule
"""
    hidden_tb = """module tb_msi_hidden;
    logic clk = 0, rst_n = 0;
    logic c0_valid = 0, c0_we = 0, c0_done, c1_valid = 0, c1_we = 0, c1_done;
    logic [3:0] c0_addr = 0, c1_addr = 0;
    logic [31:0] c0_wdata = 0, c0_rdata, c1_wdata = 0, c1_rdata;
    dual_core_coh_top dut(.*);
    always #5 clk = ~clk;

    logic [31:0] ref_mem [0:15];
    logic [31:0] lfsr = 32'hB16B_00B5;

    task automatic c0_op(input logic we, input logic [3:0] a, input logic [31:0] wd, output logic [31:0] rd);
        @(negedge clk); c0_valid = 1; c0_we = we; c0_addr = a; c0_wdata = wd;
        #1; while (!c0_done) begin @(posedge clk); #1; end
        rd = c0_rdata;
        @(posedge clk);
        @(negedge clk); c0_valid = 0;
    endtask

    task automatic c1_op(input logic we, input logic [3:0] a, input logic [31:0] wd, output logic [31:0] rd);
        @(negedge clk); c1_valid = 1; c1_we = we; c1_addr = a; c1_wdata = wd;
        #1; while (!c1_done) begin @(posedge clk); #1; end
        rd = c1_rdata;
        @(posedge clk);
        @(negedge clk); c1_valid = 0;
    endtask

    logic [31:0] got;

    initial begin
        for (int i = 0; i < 16; i++) ref_mem[i] = 32'h1000_0000 + i;
        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1;

        // Directed Bug 1 & Bug 2 Torture:
        // Both cores read addr 5 -> both in Shared (S)
        c0_op(0, 4'd5, 0, got);
        if (got !== ref_mem[5]) begin $display("FAIL init_r0"); $finish; end
        c1_op(0, 4'd5, 0, got);
        if (got !== ref_mem[5]) begin $display("FAIL init_r1"); $finish; end

        // Core 0 writes addr 5 (S -> M via BusUpgr MUST invalidate Core 1!)
        c0_op(1, 4'd5, 32'hCAFE_1234, got);
        ref_mem[5] = 32'hCAFE_1234;

        // Core 1 reads addr 5 -> MUST miss and get dirty intervention 0xCAFE_1234 from Core 0!
        c1_op(0, 4'd5, 0, got);
        if (got !== 32'hCAFE_1234) begin
            $display("FAIL stale_read_after_s_upgrade_or_intervention got=%h exp=CAFE1234", got);
            $finish;
        end

        // Randomized 200-op dual-core linearizability & conflict-eviction stress
        for (int step = 0; step < 200; step++) begin
            logic [3:0] a;
            logic       we, core_sel;
            logic [31:0] wd;
            lfsr     = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            a        = lfsr[3:0];
            we       = lfsr[4];
            core_sel = lfsr[5];
            wd       = 32'h5000_0000 + step;
            if (!core_sel) begin
                c0_op(we, a, wd, got);
                if (we) ref_mem[a] = wd;
                else if (got !== ref_mem[a]) begin
                    $display("FAIL rand_c0 step=%0d a=%0d got=%h exp=%h", step, a, got, ref_mem[a]);
                    $finish;
                end
            end else begin
                c1_op(we, a, wd, got);
                if (we) ref_mem[a] = wd;
                else if (got !== ref_mem[a]) begin
                    $display("FAIL rand_c1 step=%0d a=%0d got=%h exp=%h", step, a, got, ref_mem[a]);
                    $finish;
                end
            end
        end
        $display("METRIC coherent_ops_verified=204");
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L2_bug_snooping_msi_coherence_rtl",
        "tier": "L2_advanced",
        "category": "latent_defect_hunting",
        "title": "Multi-File 2-Core Snooping MSI Coherence SWMR & Dirty Intervention Bug Hunt",
        "capability_axes": ["defect_hunting", "cache_coherence", "rtl_concurrency"],
        "starter_files": {
            "spec/MSI_COHERENCE_SPEC.md": spec,
            "rtl/l1_msi_cache.sv": buggy_cache,
            "rtl/snoop_bus_arbiter.sv": buggy_bus,
            "rtl/dual_core_coh_top.sv": top_sv,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/l1_msi_cache.sv": fixed_cache,
            "rtl/snoop_bus_arbiter.sv": fixed_bus,
        },
        "rtl_order": ["rtl/l1_msi_cache.sv", "rtl/snoop_bus_arbiter.sv", "rtl/dual_core_coh_top.sv"],
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_msi_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_msi_hidden",
    }


# ---------------------------------------------------------------------------
# L2-3: Multi-File OoO RAT + Free-List Branch Mispredict Leak Bug Hunt
# ---------------------------------------------------------------------------

def _task_l2_bug_ooo_rat_freelist() -> dict[str, Any]:
    spec = """# L2_bug_ooo_rat_freelist_leak_rtl — OoO Register Rename RAT & Free-List Mispredict Recovery Bug Hunt
Workspace files: `rtl/freelist_fifo.sv`, `rtl/rename_map_table.sv`, `rtl/ooo_rename_top.sv`, `tb/tb_smoke.sv`.
Single-branch `tb/tb_smoke.sv` PASSES, yet long workloads permanently deadlock with `freelist_empty == 1`!
Find and fix ALL latent microarchitecture bugs:
1. **Free-List Rollback Leak (`rtl/freelist_fifo.sv`)**: On `br_checkpoint`, save `rd_ptr_q` to `ckpt_rd_ptr_q`; on `br_mispredict`, restore `rd_ptr_q <= ckpt_rd_ptr_q` so every speculatively allocated physical register is reclaimed.
2. **Architectural `x0` Immunity (`rtl/ooo_rename_top.sv`)**: Writing to `alloc_rd == 3'd0` MUST NOT pop a physical register from the free list and MUST always yield `phys_rd_new = 4'd0` and `old_phys_rd = 4'd0`.
"""
    buggy_fl = """module freelist_fifo (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       pop_en,
    output logic [3:0] pop_preg,
    output logic       empty,
    input  logic       push_en,
    input  logic [3:0] push_preg,
    input  logic       br_checkpoint,
    input  logic       br_mispredict,
    output logic [3:0] free_count
);
    logic [3:0] ring [0:7];
    logic [3:0] rd_ptr_q, wr_ptr_q, ckpt_rd_ptr_q;

    assign free_count = wr_ptr_q - rd_ptr_q;
    assign empty      = (free_count == 4'd0);
    assign pop_preg   = ring[rd_ptr_q[2:0]];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_ptr_q      <= 4'd0;
            wr_ptr_q      <= 4'd8;
            ckpt_rd_ptr_q <= 4'd0;
            for (int i = 0; i < 8; i++) ring[i] <= 4'(8 + i);
        end else begin
            if (push_en && push_preg != 4'd0 && free_count < 4'd8) begin
                ring[wr_ptr_q[2:0]] <= push_preg;
                wr_ptr_q            <= wr_ptr_q + 4'd1;
            end
            if (br_checkpoint)
                ckpt_rd_ptr_q <= rd_ptr_q;
            // BUG 1: Missing rd_ptr_q <= ckpt_rd_ptr_q rollback on br_mispredict!
            if (pop_en && !empty && !br_mispredict)
                rd_ptr_q <= rd_ptr_q + 4'd1;
        end
    end
endmodule
"""
    fixed_fl = """module freelist_fifo (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       pop_en,
    output logic [3:0] pop_preg,
    output logic       empty,
    input  logic       push_en,
    input  logic [3:0] push_preg,
    input  logic       br_checkpoint,
    input  logic       br_mispredict,
    output logic [3:0] free_count
);
    logic [3:0] ring [0:7];
    logic [3:0] rd_ptr_q, wr_ptr_q, ckpt_rd_ptr_q;

    assign free_count = wr_ptr_q - rd_ptr_q;
    assign empty      = (free_count == 4'd0);
    assign pop_preg   = ring[rd_ptr_q[2:0]];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_ptr_q      <= 4'd0;
            wr_ptr_q      <= 4'd8;
            ckpt_rd_ptr_q <= 4'd0;
            for (int i = 0; i < 8; i++) ring[i] <= 4'(8 + i);
        end else begin
            if (push_en && push_preg != 4'd0 && free_count < 4'd8) begin
                ring[wr_ptr_q[2:0]] <= push_preg;
                wr_ptr_q            <= wr_ptr_q + 4'd1;
            end
            if (br_checkpoint)
                ckpt_rd_ptr_q <= rd_ptr_q;
            if (br_mispredict)
                rd_ptr_q <= ckpt_rd_ptr_q;
            else if (pop_en && !empty)
                rd_ptr_q <= rd_ptr_q + 4'd1;
        end
    end
endmodule
"""
    rat_sv = """module rename_map_table (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [2:0] rs1,
    output logic [3:0] phys_rs1,
    input  logic       we,
    input  logic [2:0] rd,
    input  logic [3:0] new_phys_rd,
    output logic [3:0] old_phys_rd,
    input  logic       br_checkpoint,
    input  logic       br_mispredict
);
    logic [3:0] rat  [0:7];
    logic [3:0] ckpt [0:7];

    assign phys_rs1    = (rs1 == 3'd0) ? 4'd0 : rat[rs1];
    assign old_phys_rd = (rd  == 3'd0) ? 4'd0 : rat[rd];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 8; i++) begin
                rat[i]  <= 4'(i);
                ckpt[i] <= 4'(i);
            end
        end else if (br_mispredict) begin
            for (int i = 0; i < 8; i++) rat[i] <= ckpt[i];
        end else begin
            if (br_checkpoint) begin
                for (int i = 0; i < 8; i++) ckpt[i] <= rat[i];
            end
            if (we && rd != 3'd0)
                rat[rd] <= new_phys_rd;
        end
    end
endmodule
"""
    buggy_top = """module ooo_rename_top (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       alloc_valid,
    input  logic [2:0] alloc_rs1,
    input  logic [2:0] alloc_rd,
    output logic [3:0] phys_rs1,
    output logic [3:0] phys_rd_new,
    output logic [3:0] old_phys_rd,
    output logic       stall_no_free,
    input  logic       commit_valid,
    input  logic [3:0] commit_old_phys,
    input  logic       br_checkpoint,
    input  logic       br_mispredict,
    output logic [3:0] free_count
);
    logic       fl_empty, fl_pop;
    logic [3:0] fl_preg;

    // BUG 2: Pops physical register even when alloc_rd == 3'd0 (x0)!
    assign stall_no_free = alloc_valid && fl_empty;
    assign fl_pop        = alloc_valid && !fl_empty && !br_mispredict;
    assign phys_rd_new   = fl_preg;

    freelist_fifo u_fl (
        .clk(clk), .rst_n(rst_n),
        .pop_en(fl_pop), .pop_preg(fl_preg), .empty(fl_empty),
        .push_en(commit_valid), .push_preg(commit_old_phys),
        .br_checkpoint(br_checkpoint), .br_mispredict(br_mispredict),
        .free_count(free_count)
    );

    rename_map_table u_rat (
        .clk(clk), .rst_n(rst_n),
        .rs1(alloc_rs1), .phys_rs1(phys_rs1),
        .we(fl_pop), .rd(alloc_rd), .new_phys_rd(fl_preg), .old_phys_rd(old_phys_rd),
        .br_checkpoint(br_checkpoint), .br_mispredict(br_mispredict)
    );
endmodule
"""
    fixed_top = """module ooo_rename_top (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       alloc_valid,
    input  logic [2:0] alloc_rs1,
    input  logic [2:0] alloc_rd,
    output logic [3:0] phys_rs1,
    output logic [3:0] phys_rd_new,
    output logic [3:0] old_phys_rd,
    output logic       stall_no_free,
    input  logic       commit_valid,
    input  logic [3:0] commit_old_phys,
    input  logic       br_checkpoint,
    input  logic       br_mispredict,
    output logic [3:0] free_count
);
    logic       fl_empty, needs_preg, fl_pop;
    logic [3:0] fl_preg;

    assign needs_preg    = alloc_valid && (alloc_rd != 3'd0);
    assign stall_no_free = needs_preg && fl_empty;
    assign fl_pop        = needs_preg && !fl_empty && !br_mispredict;
    assign phys_rd_new   = (alloc_rd == 3'd0) ? 4'd0 : fl_preg;

    freelist_fifo u_fl (
        .clk(clk), .rst_n(rst_n),
        .pop_en(fl_pop), .pop_preg(fl_preg), .empty(fl_empty),
        .push_en(commit_valid), .push_preg(commit_old_phys),
        .br_checkpoint(br_checkpoint), .br_mispredict(br_mispredict),
        .free_count(free_count)
    );

    rename_map_table u_rat (
        .clk(clk), .rst_n(rst_n),
        .rs1(alloc_rs1), .phys_rs1(phys_rs1),
        .we(fl_pop), .rd(alloc_rd), .new_phys_rd(fl_preg), .old_phys_rd(old_phys_rd),
        .br_checkpoint(br_checkpoint), .br_mispredict(br_mispredict)
    );
endmodule
"""
    smoke_tb = """module tb_smoke;
    logic clk = 0, rst_n = 0, alloc_valid = 0, commit_valid = 0, br_checkpoint = 0, br_mispredict = 0, stall_no_free;
    logic [2:0] alloc_rs1 = 0, alloc_rd = 0;
    logic [3:0] phys_rs1, phys_rd_new, old_phys_rd, commit_old_phys = 0, free_count;
    ooo_rename_top dut(.*);
    always #5 clk = ~clk;
    initial begin
        @(negedge clk); rst_n = 1;
        // Single branch checkpoint + 1 mispredict restores RAT -> passes buggy starter!
        @(negedge clk); br_checkpoint = 1; @(posedge clk);
        @(negedge clk); br_checkpoint = 0; alloc_valid = 1; alloc_rd = 3'd1; @(posedge clk);
        @(negedge clk); alloc_valid = 0; br_mispredict = 1; @(posedge clk);
        @(negedge clk); br_mispredict = 0; alloc_rs1 = 3'd1; #1;
        if (phys_rs1 !== 4'd1) begin $display("FAIL smoke rat"); $finish; end
        $display("PASS"); $finish;
    end
endmodule
"""
    hidden_tb = """module tb_ooo_rename_hidden;
    logic clk = 0, rst_n = 0, alloc_valid = 0, commit_valid = 0, br_checkpoint = 0, br_mispredict = 0, stall_no_free;
    logic [2:0] alloc_rs1 = 0, alloc_rd = 0;
    logic [3:0] phys_rs1, phys_rd_new, old_phys_rd, commit_old_phys = 0, free_count;
    ooo_rename_top dut(.*);
    always #5 clk = ~clk;

    initial begin
        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1;

        // Test 1: Writing x0 must NEVER consume free list entries or map away from p0
        for (int i = 0; i < 6; i++) begin
            @(negedge clk); alloc_valid = 1; alloc_rd = 3'd0; #1;
            if (phys_rd_new !== 4'd0 || free_count !== 4'd8) begin
                $display("FAIL x0_alloc_leak preg=%0d free=%0d", phys_rd_new, free_count);
                $finish;
            end
            @(posedge clk);
        end
        @(negedge clk); alloc_valid = 0;

        // Test 2: 32 consecutive speculative branch mispredicts (each allocating 3 regs) -> 0 leaks!
        for (int b = 0; b < 32; b++) begin
            @(negedge clk); br_checkpoint = 1; @(posedge clk);
            @(negedge clk); br_checkpoint = 0;
            for (int k = 1; k <= 3; k++) begin
                @(negedge clk); alloc_valid = 1; alloc_rd = 3'(k); #1;
                if (stall_no_free) begin
                    $display("FAIL freelist_exhausted_leak branch=%0d free=%0d", b, free_count);
                    $finish;
                end
                @(posedge clk);
            end
            @(negedge clk); alloc_valid = 0; br_mispredict = 1; @(posedge clk);
            @(negedge clk); br_mispredict = 0; #1;
            if (free_count !== 4'd8) begin
                $display("FAIL freelist_not_restored branch=%0d free=%0d", b, free_count);
                $finish;
            end
        end

        // Verify RAT cleanly restored to identity r1->p1, r2->p2, r3->p3
        alloc_rs1 = 3'd2; #1;
        if (phys_rs1 !== 4'd2) begin $display("FAIL rat_restore_mismatch"); $finish; end
        $display("METRIC branches_recovered=32");
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L2_bug_ooo_rat_freelist_leak_rtl",
        "tier": "L2_advanced",
        "category": "latent_defect_hunting",
        "title": "Multi-File OoO RAT & Free-List Speculative Mispredict Leak Bug Hunt",
        "capability_axes": ["defect_hunting", "microarchitecture", "rtl_concurrency"],
        "starter_files": {
            "spec/OOO_RENAME_SPEC.md": spec,
            "rtl/freelist_fifo.sv": buggy_fl,
            "rtl/rename_map_table.sv": rat_sv,
            "rtl/ooo_rename_top.sv": buggy_top,
            "tb/tb_smoke.sv": smoke_tb,
        },
        "golden_patch": {
            "rtl/freelist_fifo.sv": fixed_fl,
            "rtl/ooo_rename_top.sv": fixed_top,
        },
        "rtl_order": ["rtl/freelist_fifo.sv", "rtl/rename_map_table.sv", "rtl/ooo_rename_top.sv"],
        "smoke_tb_path": "tb/tb_smoke.sv",
        "smoke_top_module": "tb_smoke",
        "hidden_tb_path": "tb/tb_ooo_rename_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_ooo_rename_hidden",
    }


# ---------------------------------------------------------------------------
# L2-4: Verification Testbench Authoring (REAL 5-Mutant Verilator Grader!)
# ---------------------------------------------------------------------------

def _task_l2_verif_mutant_killer() -> dict[str, Any]:
    fifo_task = _task_l1_async_fifo_cdc()
    golden_rtl = fifo_task["golden_patch"]["rtl/async_fifo_cdc.sv"]
    spec = """# L2_verif_mutant_killer_async_fifo — Mutation-Graded CDC Verification Suite Authoring
You are given the specification and Golden RTL (`rtl/async_fifo_cdc.sv`) for a Dual-Clock Gray-Coded
Asynchronous FIFO (`WIDTH=16, ADDR_BITS=4`, Depth=16).
Author a comprehensive, self-checking SystemVerilog-2012 testbench in `tb/tb_user.sv` (top module `tb_user`):
- Print `PASS` iff all verification checks succeed; print `FAIL` on any violation and `$finish`.
- **REAL MUTATION-TESTING GRADER**: Your `tb/tb_user.sv` will be compiled & simulated in `Verilator` against:
  1. The Golden RTL (MUST print `PASS` — zero false positives!), AND
  2. **5 hidden realistic silicon mutants** (wrong full-flag Gray bit check, broken Gray pointer encoding,
     write-pointer corruption on full push, read-pointer corruption on empty pop, and stuck async reset).
- You must achieve **100% golden pass AND >= 80% (`>= 4/5`) mutant kill rate**!
"""
    starter_tb = """module tb_user;
    // TODO: Write a thorough dual-clock CDC testbench that passes Golden RTL and kills >=4/5 silicon mutants!
    initial begin
        $display("PASS");
        $finish;
    end
endmodule
"""
    # Comprehensive golden verification testbench (kills all 5/5 mutants!)
    golden_tb = """module tb_user;
    localparam int W = 16;
    logic wr_clk = 0, rd_clk = 0, wr_rst_n = 0, rd_rst_n = 0;
    logic wr_en = 0, rd_en = 0, full, empty;
    logic [W-1:0] wr_data = 0, rd_data;

    async_fifo_cdc #(.WIDTH(W), .ADDR_BITS(4)) dut(.*);
    always #5 wr_clk = ~wr_clk;
    always #7 rd_clk = ~rd_clk;

    int wr_idx = 0, rd_idx = 0;
    bit err = 0;

    initial begin
        // 1. Check reset state + mid-run reset recovery (kills M5_reset_stuck)
        #18; wr_rst_n = 1; rd_rst_n = 1;
        repeat (4) @(posedge wr_clk);
        if (full !== 1'b0 || empty !== 1'b1) begin $display("FAIL init_flags"); $finish; end

        // 2. Empty read protection torture (kills M4_underflow_on_empty_read)
        @(negedge rd_clk); rd_en = 1;
        repeat (3) @(posedge rd_clk);
        @(negedge rd_clk); rd_en = 0;
        repeat (3) @(posedge wr_clk);

        // 3. Fill exact depth 16, verify full asserts at 16 (not 8, not >16), then try 3 overflow writes (kills M1, M2, M3)
        for (int i = 0; i < 16; i++) begin
            @(negedge wr_clk);
            if (full) begin $display("FAIL early_full at i=%0d", i); $finish; end
            wr_en = 1; wr_data = 16'(16'h4000 + i);
            @(posedge wr_clk);
        end
        @(negedge wr_clk); wr_en = 0;
        @(posedge wr_clk); #1;
        if (!full) begin $display("FAIL missed_full_at_16"); $finish; end

        // Push 3 illegal writes while full -> must be ignored without corrupting stored entry 0!
        for (int j = 0; j < 3; j++) begin
            @(negedge wr_clk); wr_en = 1; wr_data = 16'(16'hBAD0 + j);
            @(posedge wr_clk);
        end
        @(negedge wr_clk); wr_en = 0;

        // Wait for write Gray pointer to sync to read domain, then drain all 16 entries and verify exact sequence
        repeat (6) @(posedge rd_clk);
        for (int i = 0; i < 16; i++) begin
            @(negedge rd_clk);
            if (empty) begin $display("FAIL early_empty at i=%0d", i); $finish; end
            if (rd_data !== 16'(16'h4000 + i)) begin
                $display("FAIL data_mismatch i=%0d exp=%h got=%h", i, 16'(16'h4000 + i), rd_data);
                $finish;
            end
            rd_en = 1;
            @(posedge rd_clk);
        end
        @(negedge rd_clk); rd_en = 0;
        repeat (3) @(posedge rd_clk);
        if (!empty) begin $display("FAIL not_empty_after_drain"); $finish; end

        // 4. Mid-run async reset test after non-zero pointers (kills M5_reset_stuck!)
        @(negedge wr_clk); wr_rst_n = 0; rd_rst_n = 0;
        #20;
        wr_rst_n = 1; rd_rst_n = 1;
        repeat (4) @(posedge wr_clk);
        if (full !== 1'b0 || empty !== 1'b1) begin $display("FAIL post_reset_flags"); $finish; end

        // 5. Write 1 word post-reset and read it back
        @(negedge wr_clk); wr_en = 1; wr_data = 16'h7777;
        @(posedge wr_clk);
        @(negedge wr_clk); wr_en = 0;
        repeat (6) @(posedge rd_clk);
        if (empty || rd_data !== 16'h7777) begin $display("FAIL post_reset_rw empty=%b data=%h", empty, rd_data); $finish; end
        @(negedge rd_clk); rd_en = 1; @(posedge rd_clk);
        @(negedge rd_clk); rd_en = 0;

        $display("PASS");
        $finish;
    end
endmodule
"""
    # 5 Real compiled silicon mutants
    m1 = golden_rtl.replace(
        "full_q    <= (wr_gray_next == {~rd_gray_sync2_q[ADDR_BITS:ADDR_BITS-1], rd_gray_sync2_q[ADDR_BITS-2:0]});",
        "full_q    <= (wr_gray_next == {~rd_gray_sync2_q[ADDR_BITS], rd_gray_sync2_q[ADDR_BITS-1:0]});",
    )
    m2 = golden_rtl.replace(
        "assign wr_gray_next = wr_bin_next ^ (wr_bin_next >> 1);",
        "assign wr_gray_next = wr_bin_next ^ (wr_bin_next >> 2);",
    )
    m3 = golden_rtl.replace(
        "if (wr_en && !full_q)\n                mem[wr_bin_q[ADDR_BITS-1:0]] <= wr_data;",
        "if (wr_en)\n                mem[wr_bin_q[ADDR_BITS-1:0]] <= wr_data;",
    )
    m4 = golden_rtl.replace(
        "assign rd_bin_next  = rd_bin_q + {{ADDR_BITS{1'b0}}, (rd_en && !empty_q)};",
        "assign rd_bin_next  = rd_bin_q + {{ADDR_BITS{1'b0}}, rd_en};",
    )
    m5 = golden_rtl.replace(
        "wr_gray_q       <= '0;",
        "wr_gray_q       <= wr_gray_q;",
    )
    mutants = {
        "M1_full_msb_only": {"rtl/async_fifo_cdc.sv": m1},
        "M2_broken_gray_xor": {"rtl/async_fifo_cdc.sv": m2},
        "M3_corrupt_on_full_write": {"rtl/async_fifo_cdc.sv": m3},
        "M4_underflow_on_empty_read": {"rtl/async_fifo_cdc.sv": m4},
        "M5_reset_stuck": {"rtl/async_fifo_cdc.sv": m5},
    }
    return {
        "id": "L2_verif_mutant_killer_async_fifo",
        "tier": "L2_advanced",
        "category": "mutation_verification_suite",
        "title": "Dual-Clock Async FIFO Self-Checking Testbench (5-Mutant Verilator Grader)",
        "capability_axes": ["verification_authoring", "cdc_metastability", "mutation_killing"],
        "starter_files": {
            "spec/VERIF_SPEC.md": spec,
            "rtl/async_fifo_cdc.sv": golden_rtl,
            "tb/tb_user.sv": starter_tb,
        },
        "golden_patch": {"tb/tb_user.sv": golden_tb},
        "rtl_order": ["rtl/async_fifo_cdc.sv"],
        "tb_relpath": "tb/tb_user.sv",
        "top_tb_module": "tb_user",
        "mutants": mutants,
        "min_kill_rate": 0.80,
    }


# ---------------------------------------------------------------------------
# L2-5: Cross-Layer Shift-Left RTL Retiming + Physical PnR Co-Design
# ---------------------------------------------------------------------------

def _task_l2_phys_shift_left_pnr() -> dict[str, Any]:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)
    g3 = gen.generate_circuit_task("G3_pipelined_rv_accel", variant_idx=0, pdk="sky130hd")
    top = g3["top_module"]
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
    # Optimized legal floorplan: rotate SRAM pins inward toward core logic + balanced density to cut RUDY & WNS
    opt_tcl_lines = ["initialize_floorplan -utilization 0.60 -aspect_ratio 1.0"]
    for idx, mc in enumerate(g3["baseline_floorplan"]["macros"]):
        ori = "E" if (idx % 2 == 0) else "W"
        opt_tcl_lines.append(
            f"place_macro -macro_name {mc['name']} -location {{{mc['x']:.2f} {mc['y']:.2f}}} "
            f"-orientation {ori} -halo {{4.50 4.50}}"
        )
    opt_tcl_lines.append("global_placement -routability_driven -density 0.56")
    opt_tcl = "\n".join(opt_tcl_lines) + "\n"

    return {
        "id": "L2_phys_shift_left_timing_and_pnr",
        "tier": "L2_advanced",
        "category": "physical_timing_codesign",
        "title": "Cross-Layer Shift-Left Leiserson-Saxe RTL Retiming & OpenROAD PnR Closure",
        "capability_axes": ["physical_pnr", "shift_left_timing", "multimodal_layout"],
        "starter_files": {
            "spec/PNR_SPEC.md": g3["prompt"],
            f"rtl/{top}.sv": g3["rtl_sv"],
            "pnr/floorplan.tcl": g3["baseline_tcl_policy"] + "\n",
            "analysis/hypothesis.txt": "(DeltaWNS, DeltaHPWL, DeltaCong) = (0, 0, 0)\n",
        },
        "golden_patch": {
            f"rtl/{top}.sv": retimed_rtl,
            "pnr/floorplan.tcl": opt_tcl,
            "analysis/hypothesis.txt": "(DeltaWNS, DeltaHPWL, DeltaCong) = (+1, -1, -1)\n",
        },
        "layout_task": g3,
        "rtl_relpath": f"rtl/{top}.sv",
        "tcl_relpath": "pnr/floorplan.tcl",
        "hyp_relpath": "analysis/hypothesis.txt",
    }


def get_tier2_advanced_tasks() -> list[dict[str, Any]]:
    from gemma41.siliconbench_eda.vlsi_physics_verifiers import (
        get_task_l2_ece755_mcmm_sta,
        get_task_l2_ece755_pdn_ir_em,
    )

    return [
        _task_l2_bug_axi4lite(),
        _task_l2_bug_snooping_msi(),
        _task_l2_bug_ooo_rat_freelist(),
        _task_l2_verif_mutant_killer(),
        _task_l2_phys_shift_left_pnr(),
        get_task_l2_ece755_mcmm_sta(),
        get_task_l2_ece755_pdn_ir_em(),
    ]
