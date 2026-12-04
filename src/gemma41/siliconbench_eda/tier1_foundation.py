"""SiliconBench-EDA Tier 1: Foundation Subset (`L1_foundation`).

Four real-execution hardware building-block problems (zero toy adders) covering:
1. `L1_skid_buffer_full_bw`: Full-throughput 1-stage valid/ready elastic skid buffer.
2. `L1_async_fifo_dual_clock_cdc`: Dual-clock (100 MHz vs 71.4 MHz coprime async) Gray-coded CDC FIFO.
3. `L1_secded_ecc_hamming22_16`: SECDED Hamming(22,16) encoder + single-error corrector + double-error detector.
4. `L1_masked_rr_arbiter_starvation_free`: 8-port masked round-robin arbiter with lock & starvation bound.
"""
from __future__ import annotations

from typing import Any


def _task_l1_skid_buffer() -> dict[str, Any]:
    spec = """# L1_skid_buffer_full_bw — Full-Throughput Valid/Ready Elastic Skid Buffer
Implement `rtl/skid_buffer.sv` containing synthesizable SystemVerilog-2012 module `skid_buffer #(parameter int WIDTH = 16)`:
- Ports:
  - `input  logic clk`, `input  logic rst_n` (active-low synchronous/asynchronous reset)
  - `input  logic s_valid`, `output logic s_ready`, `input  logic [WIDTH-1:0] s_data`
  - `output logic m_valid`, `input  logic m_ready`, `output logic [WIDTH-1:0] m_data`
- Requirements:
  1. **Zero-bubble 100% throughput** when `m_ready == 1`: accepts 1 beat per cycle continuously.
  2. **Registered outputs (`s_ready`, `m_valid`, `m_data`)** — NO combinational path from `m_ready` to `s_ready`!
  3. **Skid capture under backpressure**: When `m_valid && !m_ready` and upstream presents `s_valid && s_ready`, capture the incoming beat into an internal skid register and deassert `s_ready` on the next cycle without losing, duplicating, or reordering any beat.
  4. Zero inferred latches.
"""
    starter_rtl = """module skid_buffer #(
    parameter int WIDTH = 16
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [WIDTH-1:0] s_data,
    output logic             m_valid,
    input  logic             m_ready,
    output logic [WIDTH-1:0] m_data
);
    // TODO: Implement full-throughput registered skid buffer (no combinational m_ready -> s_ready path)
    assign s_ready = 1'b0;
    assign m_valid = 1'b0;
    assign m_data  = '0;
endmodule
"""
    golden_rtl = """module skid_buffer #(
    parameter int WIDTH = 16
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             s_valid,
    output logic             s_ready,
    input  logic [WIDTH-1:0] s_data,
    output logic             m_valid,
    input  logic             m_ready,
    output logic [WIDTH-1:0] m_data
);
    logic             skid_valid_q;
    logic [WIDTH-1:0] skid_data_q;
    logic             out_valid_q;
    logic [WIDTH-1:0] out_data_q;

    assign m_valid = out_valid_q;
    assign m_data  = out_data_q;
    assign s_ready = !skid_valid_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid_q  <= 1'b0;
            out_data_q   <= '0;
            skid_valid_q <= 1'b0;
            skid_data_q  <= '0;
        end else begin
            if (!skid_valid_q) begin
                // Normal mode: upstream can fire whenever s_valid == 1
                if (out_valid_q && !m_ready) begin
                    // Output stalled; capture incoming beat into skid reg if present
                    if (s_valid) begin
                        skid_valid_q <= 1'b1;
                        skid_data_q  <= s_data;
                    end
                end else begin
                    // Output empty or downstream ready -> stream directly into output reg
                    out_valid_q <= s_valid;
                    if (s_valid)
                        out_data_q <= s_data;
                end
            end else begin
                // Skid full (s_ready == 0): wait for downstream to drain output reg
                if (m_ready) begin
                    out_valid_q  <= 1'b1;
                    out_data_q   <= skid_data_q;
                    skid_valid_q <= 1'b0;
                end
            end
        end
    end
endmodule
"""
    hidden_tb = """module tb_skid_hidden;
    localparam int W = 16;
    logic clk = 0, rst_n = 0;
    logic s_valid = 0, s_ready, m_valid, m_ready = 0;
    logic [W-1:0] s_data = 0, m_data;

    skid_buffer #(.WIDTH(W)) dut(.*);
    always #5 clk = ~clk;

    int sent_cnt = 0;
    int recv_cnt = 0;
    int full_bw_beats = 0;
    logic [W-1:0] exp_q [0:511];
    logic [31:0] lfsr = 32'hACE1_4102;

    initial begin
        @(negedge clk); rst_n = 0;
        @(negedge clk); @(negedge clk); rst_n = 1;

        // Phase 1: 40 cycles uninterrupted back-to-back throughput test (must transfer >= 39 beats)
        m_ready = 1'b1;
        for (int cyc = 0; cyc < 40; cyc++) begin
            s_valid = 1'b1;
            s_data  = 16'(16'h1000 + sent_cnt);
            #1;
            if (s_valid && s_ready) begin
                exp_q[sent_cnt] = s_data;
                sent_cnt++;
            end
            if (m_valid && m_ready) begin
                if (m_data !== exp_q[recv_cnt]) begin
                    $display("FAIL phase1 mismatch exp=%h got=%h", exp_q[recv_cnt], m_data);
                    $finish;
                end
                recv_cnt++;
                full_bw_beats++;
            end
            @(posedge clk); #1;
        end
        if (full_bw_beats < 38) begin
            $display("FAIL throughput_bubbles beats=%0d", full_bw_beats);
            $finish;
        end

        // Phase 2: 240 cycles randomized upstream/downstream backpressure torture
        for (int cyc = 0; cyc < 240; cyc++) begin
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            s_valid = (sent_cnt < 180) ? lfsr[0] : 1'b0;
            m_ready = (sent_cnt >= 180) ? 1'b1 : lfsr[3];
            s_data  = 16'(16'h2000 + sent_cnt);
            #1;
            if (s_valid && s_ready) begin
                exp_q[sent_cnt] = s_data;
                sent_cnt++;
            end
            if (m_valid && m_ready) begin
                if (recv_cnt >= sent_cnt || m_data !== exp_q[recv_cnt]) begin
                    $display("FAIL phase2 mismatch idx=%0d exp=%h got=%h", recv_cnt, exp_q[recv_cnt], m_data);
                    $finish;
                end
                recv_cnt++;
            end
            @(posedge clk); #1;
        end

        if (sent_cnt < 100 || recv_cnt !== sent_cnt) begin
            $display("FAIL count_mismatch sent=%0d recv=%0d", sent_cnt, recv_cnt);
            $finish;
        end
        $display("METRIC beats_transferred=%0d", recv_cnt);
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L1_skid_buffer_full_bw",
        "tier": "L1_foundation",
        "category": "rtl_component_concurrency",
        "title": "Full-Throughput Valid/Ready Elastic Skid Buffer",
        "capability_axes": ["rtl_concurrency", "backpressure_protocol"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/skid_buffer.sv": starter_rtl},
        "golden_patch": {"rtl/skid_buffer.sv": golden_rtl},
        "rtl_order": ["rtl/skid_buffer.sv"],
        "hidden_tb_path": "tb/tb_skid_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_skid_hidden",
    }


def _task_l1_async_fifo_cdc() -> dict[str, Any]:
    spec = """# L1_async_fifo_dual_clock_cdc — Dual-Clock Gray-Coded Asynchronous FIFO
Implement `rtl/async_fifo_cdc.sv` containing synthesizable SystemVerilog-2012 module `async_fifo_cdc #(parameter int WIDTH = 16, parameter int ADDR_BITS = 4)` (Depth = 16):
- Write domain: `wr_clk`, `wr_rst_n` (active-low), `wr_en`, `wr_data [WIDTH-1:0]`, `full`
- Read domain: `rd_clk`, `rd_rst_n` (active-low), `rd_en`, `rd_data [WIDTH-1:0]`, `empty`
- Requirements:
  1. True Cummings-style Gray-coded `(ADDR_BITS+1)`-bit pointers (`bin ^ (bin >> 1)`) synchronized across clock domains via **2-FF synchronizers**.
  2. `full` asserted when write-next Gray pointer equals `{~rd_gray_sync2[ADDR_BITS:ADDR_BITS-1], rd_gray_sync2[ADDR_BITS-2:0]}`.
  3. `empty` asserted when read-next Gray pointer equals `wr_gray_sync2`.
  4. Ignore `wr_en` when `full == 1`; ignore `rd_en` when `empty == 1`; `rd_data` outputs current head `mem[rd_bin[ADDR_BITS-1:0]]` (FWFT style) so data is valid whenever `!empty`.
  5. Verified under coprime dual clocks (`wr_clk` 100 MHz vs `rd_clk` 71.4 MHz) over 500+ transfers with zero loss/corruption.
"""
    starter_rtl = """module async_fifo_cdc #(
    parameter int WIDTH     = 16,
    parameter int ADDR_BITS = 4
) (
    input  logic             wr_clk,
    input  logic             wr_rst_n,
    input  logic             wr_en,
    input  logic [WIDTH-1:0] wr_data,
    output logic             full,
    input  logic             rd_clk,
    input  logic             rd_rst_n,
    input  logic             rd_en,
    output logic [WIDTH-1:0] rd_data,
    output logic             empty
);
    // TODO: Implement Gray-coded dual-clock CDC FIFO with 2-FF synchronizers
    assign full    = 1'b1;
    assign empty   = 1'b1;
    assign rd_data = '0;
endmodule
"""
    golden_rtl = """module async_fifo_cdc #(
    parameter int WIDTH     = 16,
    parameter int ADDR_BITS = 4
) (
    input  logic             wr_clk,
    input  logic             wr_rst_n,
    input  logic             wr_en,
    input  logic [WIDTH-1:0] wr_data,
    output logic             full,
    input  logic             rd_clk,
    input  logic             rd_rst_n,
    input  logic             rd_en,
    output logic [WIDTH-1:0] rd_data,
    output logic             empty
);
    localparam int DEPTH = (1 << ADDR_BITS);

    logic [WIDTH-1:0]   mem [0:DEPTH-1];
    logic [ADDR_BITS:0] wr_bin_q, wr_gray_q;
    logic [ADDR_BITS:0] rd_bin_q, rd_gray_q;
    logic [ADDR_BITS:0] rd_gray_sync1_q, rd_gray_sync2_q;
    logic [ADDR_BITS:0] wr_gray_sync1_q, wr_gray_sync2_q;

    logic [ADDR_BITS:0] wr_bin_next, wr_gray_next;
    logic [ADDR_BITS:0] rd_bin_next, rd_gray_next;
    logic               full_q, empty_q;

    assign wr_bin_next  = wr_bin_q + {{ADDR_BITS{1'b0}}, (wr_en && !full_q)};
    assign wr_gray_next = wr_bin_next ^ (wr_bin_next >> 1);
    assign rd_bin_next  = rd_bin_q + {{ADDR_BITS{1'b0}}, (rd_en && !empty_q)};
    assign rd_gray_next = rd_bin_next ^ (rd_bin_next >> 1);

    assign full    = full_q;
    assign empty   = empty_q;
    assign rd_data = mem[rd_bin_q[ADDR_BITS-1:0]];

    // Write clock domain
    always_ff @(posedge wr_clk or negedge wr_rst_n) begin
        if (!wr_rst_n) begin
            wr_bin_q        <= '0;
            wr_gray_q       <= '0;
            rd_gray_sync1_q <= '0;
            rd_gray_sync2_q <= '0;
            full_q          <= 1'b0;
        end else begin
            rd_gray_sync1_q <= rd_gray_q;
            rd_gray_sync2_q <= rd_gray_sync1_q;
            if (wr_en && !full_q)
                mem[wr_bin_q[ADDR_BITS-1:0]] <= wr_data;
            wr_bin_q  <= wr_bin_next;
            wr_gray_q <= wr_gray_next;
            full_q    <= (wr_gray_next == {~rd_gray_sync2_q[ADDR_BITS:ADDR_BITS-1], rd_gray_sync2_q[ADDR_BITS-2:0]});
        end
    end

    // Read clock domain
    always_ff @(posedge rd_clk or negedge rd_rst_n) begin
        if (!rd_rst_n) begin
            rd_bin_q        <= '0;
            rd_gray_q       <= '0;
            wr_gray_sync1_q <= '0;
            wr_gray_sync2_q <= '0;
            empty_q         <= 1'b1;
        end else begin
            wr_gray_sync1_q <= wr_gray_q;
            wr_gray_sync2_q <= wr_gray_sync1_q;
            rd_bin_q        <= rd_bin_next;
            rd_gray_q       <= rd_gray_next;
            empty_q         <= (rd_gray_next == wr_gray_sync2_q);
        end
    end
endmodule
"""
    hidden_tb = """module tb_async_fifo_hidden;
    localparam int W = 16;
    logic wr_clk = 0, rd_clk = 0;
    logic wr_rst_n = 0, rd_rst_n = 0;
    logic wr_en = 0, rd_en = 0, full, empty;
    logic [W-1:0] wr_data = 0, rd_data;

    async_fifo_cdc #(.WIDTH(W), .ADDR_BITS(4)) dut(.*);

    // Coprime asynchronous clocks: 100 MHz (#5) vs 71.4 MHz (#7)
    always #5 wr_clk = ~wr_clk;
    always #7 rd_clk = ~rd_clk;

    localparam int TOTAL_WORDS = 520;
    int wr_cnt = 0;
    int rd_cnt = 0;
    bit failed = 0;

    // Writer thread (includes full-overflow push torture!)
    initial begin
        #22;
        wr_rst_n = 1'b1;
        repeat (3) @(negedge wr_clk);
        while (wr_cnt < TOTAL_WORDS) begin
            @(negedge wr_clk);
            // Deliberately assert wr_en even when full occasionally to verify overwrite protection
            wr_en   = 1'b1;
            wr_data = 16'(16'hA000 ^ (wr_cnt * 17 + 3));
            @(posedge wr_clk);
            if (!full)
                wr_cnt++;
        end
        @(negedge wr_clk);
        wr_en = 1'b0;
    end

    // Reader thread (includes burst pauses to force FIFO full & empty boundaries repeatedly)
    initial begin
        #25;
        rd_rst_n = 1'b1;
        repeat (20) @(negedge rd_clk); // Let FIFO fill completely first!
        while (rd_cnt < TOTAL_WORDS && !failed) begin
            @(negedge rd_clk);
            if ((rd_cnt % 53) == 17) begin
                // Pause reading to force full boundary hit
                rd_en = 1'b0;
                repeat (18) @(negedge rd_clk);
            end
            if (!empty) begin
                logic [W-1:0] expected;
                expected = 16'(16'hA000 ^ (rd_cnt * 17 + 3));
                if (rd_data !== expected) begin
                    $display("FAIL cdc_mismatch idx=%0d exp=%h got=%h", rd_cnt, expected, rd_data);
                    failed = 1;
                end
                rd_en = 1'b1;
                @(posedge rd_clk);
                rd_cnt++;
            end else begin
                // Deliberately pulse rd_en on empty once every 100 to verify underflow protection
                rd_en = 1'b1;
                @(posedge rd_clk);
                rd_en = 1'b0;
            end
        end
        @(negedge rd_clk);
        rd_en = 1'b0;
        repeat (6) @(posedge rd_clk);
        if (!empty) begin
            $display("FAIL not_empty_at_end");
            failed = 1;
        end
        if (!failed && rd_cnt == TOTAL_WORDS) begin
            $display("METRIC cdc_words_verified=%0d", rd_cnt);
            $display("PASS");
        end
        $finish;
    end

    // Watchdog timeout against deadlock
    initial begin
        #250000;
        $display("FAIL watchdog_timeout wr=%0d rd=%0d", wr_cnt, rd_cnt);
        $finish;
    end
endmodule
"""
    return {
        "id": "L1_async_fifo_dual_clock_cdc",
        "tier": "L1_foundation",
        "category": "rtl_cdc_async",
        "title": "Dual-Clock Gray-Coded Asynchronous CDC FIFO",
        "capability_axes": ["rtl_concurrency", "cdc_metastability"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/async_fifo_cdc.sv": starter_rtl},
        "golden_patch": {"rtl/async_fifo_cdc.sv": golden_rtl},
        "rtl_order": ["rtl/async_fifo_cdc.sv"],
        "hidden_tb_path": "tb/tb_async_fifo_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_async_fifo_hidden",
    }


def _task_l1_secded_ecc() -> dict[str, Any]:
    spec = """# L1_secded_ecc_hamming22_16 — SECDED Hamming(22,16) ECC Codec
Implement `rtl/secded_ecc_22_16.sv` containing two combinational SystemVerilog-2012 modules:
1. `secded_enc_16 (input logic [15:0] data_in, output logic [21:0] code_out)`
2. `secded_dec_16 (input logic [21:0] code_in, output logic [15:0] data_out, output logic single_err, output logic double_err)`
- Standard 1-indexed Hamming(21,16) bit positions `1..21` (stored in `code[0..20]`):
  - Parity bits at 1-indexed positions `1, 2, 4, 8, 16` (`code[0], code[1], code[3], code[7], code[15]`)
  - 16 data bits at remaining 1-indexed positions `3,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21` in ascending order for `data_in[0..15]`
  - Overall even parity bit at `code[21]` = `^code[20:0]`
- Requirements:
  1. Zero bit flips -> `data_out == original`, `single_err == 0`, `double_err == 0`.
  2. ANY single bit flip in `code_in[21:0]` -> `data_out == original` (corrected!), `single_err == 1`, `double_err == 0`.
  3. ANY double bit flip in `code_in[21:0]` -> `single_err == 0`, `double_err == 1`.
"""
    starter_rtl = """module secded_enc_16 (
    input  logic [15:0] data_in,
    output logic [21:0] code_out
);
    assign code_out = {6'b0, data_in};
endmodule

module secded_dec_16 (
    input  logic [21:0] code_in,
    output logic [15:0] data_out,
    output logic        single_err,
    output logic        double_err
);
    assign data_out   = code_in[15:0];
    assign single_err = 1'b0;
    assign double_err = 1'b0;
endmodule
"""
    golden_rtl = """module secded_enc_16 (
    input  logic [15:0] data_in,
    output logic [21:0] code_out
);
    logic [20:0] cw;
    logic p1, p2, p4, p8, p16, p_all;

    always_comb begin
        cw = '0;
        // Map data_in[0..15] to 1-indexed non-power-of-2 positions (0-indexed = pos-1)
        cw[2]  = data_in[0];  // pos 3
        cw[4]  = data_in[1];  // pos 5
        cw[5]  = data_in[2];  // pos 6
        cw[6]  = data_in[3];  // pos 7
        cw[8]  = data_in[4];  // pos 9
        cw[9]  = data_in[5];  // pos 10
        cw[10] = data_in[6];  // pos 11
        cw[11] = data_in[7];  // pos 12
        cw[12] = data_in[8];  // pos 13
        cw[13] = data_in[9];  // pos 14
        cw[14] = data_in[10]; // pos 15
        cw[16] = data_in[11]; // pos 17
        cw[17] = data_in[12]; // pos 18
        cw[18] = data_in[13]; // pos 19
        cw[19] = data_in[14]; // pos 20
        cw[20] = data_in[15]; // pos 21

        p1  = 1'b0; p2 = 1'b0; p4 = 1'b0; p8 = 1'b0; p16 = 1'b0;
        for (int pos = 1; pos <= 21; pos++) begin
            if (pos[0]) p1  ^= cw[pos-1];
            if (pos[1]) p2  ^= cw[pos-1];
            if (pos[2]) p4  ^= cw[pos-1];
            if (pos[3]) p8  ^= cw[pos-1];
            if (pos[4]) p16 ^= cw[pos-1];
        end
        cw[0]  = p1;
        cw[1]  = p2;
        cw[3]  = p4;
        cw[7]  = p8;
        cw[15] = p16;

        p_all    = ^cw;
        code_out = {p_all, cw};
    end
endmodule

module secded_dec_16 (
    input  logic [21:0] code_in,
    output logic [15:0] data_out,
    output logic        single_err,
    output logic        double_err
);
    logic [4:0]  syndrome;
    logic        overall_p;
    logic [20:0] fixed;

    always_comb begin
        syndrome  = 5'd0;
        for (int pos = 1; pos <= 21; pos++) begin
            if (pos[0]) syndrome[0] ^= code_in[pos-1];
            if (pos[1]) syndrome[1] ^= code_in[pos-1];
            if (pos[2]) syndrome[2] ^= code_in[pos-1];
            if (pos[3]) syndrome[3] ^= code_in[pos-1];
            if (pos[4]) syndrome[4] ^= code_in[pos-1];
        end
        overall_p = ^code_in;
        fixed     = code_in[20:0];

        single_err = 1'b0;
        double_err = 1'b0;
        if (syndrome != 5'd0 && overall_p == 1'b1) begin
            single_err = 1'b1;
            if (syndrome <= 5'd21)
                fixed[syndrome - 5'd1] = ~fixed[syndrome - 5'd1];
        end else if (syndrome == 5'd0 && overall_p == 1'b1) begin
            // Error in overall parity bit code_in[21]
            single_err = 1'b1;
        end else if (syndrome != 5'd0 && overall_p == 1'b0) begin
            double_err = 1'b1;
        end

        data_out = {
            fixed[20], fixed[19], fixed[18], fixed[17], fixed[16],
            fixed[14], fixed[13], fixed[12], fixed[11], fixed[10],
            fixed[9],  fixed[8],  fixed[6],  fixed[5],  fixed[4], fixed[2]
        };
    end
endmodule
"""
    hidden_tb = """module tb_ecc_hidden;
    logic [15:0] d_in, d_out;
    logic [21:0] encoded, corrupted;
    logic ce, ue;

    secded_enc_16 u_enc(.data_in(d_in), .code_out(encoded));
    secded_dec_16 u_dec(.code_in(corrupted), .data_out(d_out), .single_err(ce), .double_err(ue));

    logic [15:0] vecs [0:3] = '{16'h0000, 16'hFFFF, 16'hA55A, 16'h3C91};
    int checks = 0;

    initial begin
        for (int v = 0; v < 4; v++) begin
            d_in = vecs[v];
            #1;
            // 0-bit flip
            corrupted = encoded;
            #1;
            if (d_out !== d_in || ce !== 1'b0 || ue !== 1'b0) begin
                $display("FAIL no_err v=%0d out=%h ce=%b ue=%b", v, d_out, ce, ue);
                $finish;
            end
            checks++;

            // Exhaustive 22 single-bit flips
            for (int b = 0; b < 22; b++) begin
                corrupted = encoded ^ (22'd1 << b);
                #1;
                if (d_out !== d_in || ce !== 1'b1 || ue !== 1'b0) begin
                    $display("FAIL single_bit v=%0d bit=%0d out=%h ce=%b ue=%b", v, b, d_out, ce, ue);
                    $finish;
                end
                checks++;
            end

            // Double-bit flip matrix (sample 25 pairs including overall parity bit 21)
            for (int b1 = 0; b1 < 22; b1 += 4) begin
                for (int b2 = b1 + 1; b2 < 22; b2 += 4) begin
                    corrupted = encoded ^ (22'd1 << b1) ^ (22'd1 << b2);
                    #1;
                    if (ce !== 1'b0 || ue !== 1'b1) begin
                        $display("FAIL double_bit v=%0d (%0d,%0d) ce=%b ue=%b", v, b1, b2, ce, ue);
                        $finish;
                    end
                    checks++;
                end
            end
        end
        $display("METRIC ecc_checks=%0d", checks);
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L1_secded_ecc_hamming22_16",
        "tier": "L1_foundation",
        "category": "rtl_ecc_reliability",
        "title": "SECDED Hamming(22,16) ECC Encoder & Syndrome Corrector",
        "capability_axes": ["rtl_concurrency", "hardware_reliability"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/secded_ecc_22_16.sv": starter_rtl},
        "golden_patch": {"rtl/secded_ecc_22_16.sv": golden_rtl},
        "rtl_order": ["rtl/secded_ecc_22_16.sv"],
        "hidden_tb_path": "tb/tb_ecc_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_ecc_hidden",
    }


def _task_l1_masked_rr_arbiter() -> dict[str, Any]:
    spec = """# L1_masked_rr_arbiter_starvation_free — 8-Port Masked Lockable Round-Robin Arbiter
Implement `rtl/masked_rr_arbiter8.sv` containing synthesizable SystemVerilog-2012 module `masked_rr_arbiter8`:
- Ports:
  - `input logic clk`, `input logic rst_n` (active-low async reset)
  - `input logic [7:0] req`, `input logic [7:0] mask` (`1` = port eligible)
  - `input logic lock` (if `1` and previously granted port is still eligible (`req & mask`), hold exact same grant!)
  - `output logic [7:0] gnt` (combinational one-hot grant, or `8'b0` if no eligible request)
- Requirements:
  1. Only ports in `elig = req & mask` may be granted; `gnt` is strictly one-hot (or zero).
  2. When `lock && |(last_gnt_q & elig)`, hold `gnt = last_gnt_q` without advancing the RR pointer.
  3. Otherwise search circularly starting from `ptr_q` (`0` after reset), grant the first eligible port `k`, and on posedge `clk` advance `ptr_q <= (k + 3'd1)` and record `last_gnt_q <= gnt`.
  4. Starvation freedom: when `lock == 0` and all 8 ports request continuously, every port MUST be granted within `<= 8` cycles.
"""
    starter_rtl = """module masked_rr_arbiter8 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] req,
    input  logic [7:0] mask,
    input  logic       lock,
    output logic [7:0] gnt
);
    // TODO: Implement 8-port masked lockable starvation-free round-robin arbiter
    assign gnt = 8'b0;
endmodule
"""
    golden_rtl = """module masked_rr_arbiter8 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [7:0] req,
    input  logic [7:0] mask,
    input  logic       lock,
    output logic [7:0] gnt
);
    logic [2:0] ptr_q, gnt_idx;
    logic [7:0] last_gnt_q, elig;
    logic       any_gnt, hold_lock;

    always_comb begin
        elig      = req & mask;
        hold_lock = lock && (|(last_gnt_q & elig));
        gnt       = 8'b0;
        gnt_idx   = ptr_q;
        any_gnt   = 1'b0;
        if (hold_lock) begin
            gnt     = last_gnt_q;
            any_gnt = 1'b1;
        end else begin
            for (int off = 0; off < 8; off++) begin
                logic [2:0] idx;
                idx = ptr_q + off[2:0];
                if (!any_gnt && elig[idx]) begin
                    gnt[idx] = 1'b1;
                    gnt_idx  = idx;
                    any_gnt  = 1'b1;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ptr_q      <= 3'd0;
            last_gnt_q <= 8'b0;
        end else if (any_gnt) begin
            last_gnt_q <= gnt;
            if (!hold_lock)
                ptr_q <= gnt_idx + 3'd1;
        end else begin
            last_gnt_q <= 8'b0;
        end
    end
endmodule
"""
    hidden_tb = """module tb_arbiter_hidden;
    logic clk = 0, rst_n = 0, lock = 0;
    logic [7:0] req = 8'b0, mask = 8'hFF, gnt;
    masked_rr_arbiter8 dut(.*);
    always #5 clk = ~clk;

    int wait_cnt [0:7];
    int grants [0:7];

    initial begin
        for (int i = 0; i < 8; i++) begin wait_cnt[i] = 0; grants[i] = 0; end
        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1;

        // Test 1: All 8 ports requesting continuously for 64 cycles -> strict <=8 starvation bound
        req = 8'hFF; mask = 8'hFF; lock = 1'b0;
        for (int c = 0; c < 64; c++) begin
            #1;
            if ($countones(gnt) !== 1) begin
                $display("FAIL not_onehot gnt=%b", gnt);
                $finish;
            end
            for (int i = 0; i < 8; i++) begin
                if (gnt[i]) begin
                    wait_cnt[i] = 0;
                    grants[i]++;
                end else begin
                    wait_cnt[i]++;
                    if (wait_cnt[i] > 8) begin
                        $display("FAIL starvation port=%0d wait=%0d", i, wait_cnt[i]);
                        $finish;
                    end
                end
            end
            @(posedge clk);
        end
        for (int i = 0; i < 8; i++) begin
            if (grants[i] != 8) begin
                $display("FAIL unfair port=%0d grants=%0d", i, grants[i]);
                $finish;
            end
        end

        // Test 2: Mask & Lock persistence
        @(negedge clk); req = 8'hFF; mask = 8'b0010_0100; lock = 1'b0; #1;
        if (gnt !== 8'b0000_0100) begin $display("FAIL mask_gnt2 got=%b", gnt); $finish; end
        @(posedge clk);
        @(negedge clk); lock = 1'b1; mask = 8'hFF; #1;
        // Must hold port 2 while lock=1!
        if (gnt !== 8'b0000_0100) begin $display("FAIL lock_hold got=%b", gnt); $finish; end
        @(posedge clk);
        @(negedge clk); lock = 1'b0; #1;
        // Now must rotate past port 2 -> port 3!
        if (gnt !== 8'b0000_1000) begin $display("FAIL post_lock_rot got=%b", gnt); $finish; end

        $display("METRIC total_grants=64");
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L1_masked_rr_arbiter_starvation_free",
        "tier": "L1_foundation",
        "category": "rtl_arbiter_fairness",
        "title": "8-Port Masked Lockable Starvation-Free Round-Robin Arbiter",
        "capability_axes": ["rtl_concurrency", "formal_fairness"],
        "starter_files": {"spec/SPEC.md": spec, "rtl/masked_rr_arbiter8.sv": starter_rtl},
        "golden_patch": {"rtl/masked_rr_arbiter8.sv": golden_rtl},
        "rtl_order": ["rtl/masked_rr_arbiter8.sv"],
        "hidden_tb_path": "tb/tb_arbiter_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_arbiter_hidden",
    }


def get_tier1_foundation_tasks() -> list[dict[str, Any]]:
    from gemma41.siliconbench_eda.vlsi_physics_verifiers import (
        get_task_l1_ece555_circuit_physics,
        get_task_l1_ece755_kogge_stone,
    )

    return [
        _task_l1_skid_buffer(),
        _task_l1_async_fifo_cdc(),
        _task_l1_secded_ecc(),
        _task_l1_masked_rr_arbiter(),
        get_task_l1_ece555_circuit_physics(),
        get_task_l1_ece755_kogge_stone(),
    ]
