"""SiliconBench-EDA Tier 3: Long-Horizon Multi-File Full-Chip Silicon Projects (`L3_long_horizon`).

Three authentic multi-phase EDA/SoC engineering projects combining Architecture Planning,
Multi-File RTL Bring-Up, Live Verilator Program/MatMul/Mesh Execution, Mutation-Killing
Verification Suite Authoring, and Architectural/Physical PPA Signoff:
1. `L3_proj_rv32i_pipelined_cpu_soc` (MIT 6.5900 + UW-Madison ECE 552/755)
2. `L3_proj_systolic_ai_accelerator_tile` (MIT 6.5930 + UW-Madison ECE 755)
3. `L3_proj_wormhole_mesh_noc_chiplet` (MIT 6.5900 + Stanford EE371 + UW-Madison ECE 755)
"""
from __future__ import annotations

import json
from typing import Any

from gemma41.chip_arch_accelerator_rsi import (
    AccelMappingConfig,
    AccelWorkloadSpec,
    NoCConfig,
    NoCWorkloadSpec,
)
from gemma41.chip_layout_multimodal_rsi import ParametricChipLayoutTaskGenerator


# ---------------------------------------------------------------------------
# RV32I Exact Instruction Encoder (for Authentic Machine-Code Benchmarks)
# ---------------------------------------------------------------------------

def _enc_addi(rd: int, rs1: int, imm: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | (0 << 12) | ((rd & 0x1F) << 7) | 0x13


def _enc_add(rd: int, rs1: int, rs2: int) -> int:
    return (0 << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | (0 << 12) | ((rd & 0x1F) << 7) | 0x33


def _enc_sub(rd: int, rs1: int, rs2: int) -> int:
    return (0x20 << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | (0 << 12) | ((rd & 0x1F) << 7) | 0x33


def _enc_lw(rd: int, rs1: int, imm: int) -> int:
    return ((imm & 0xFFF) << 20) | ((rs1 & 0x1F) << 15) | (2 << 12) | ((rd & 0x1F) << 7) | 0x03


def _enc_sw(rs2: int, rs1: int, imm: int) -> int:
    u = imm & 0xFFF
    return (((u >> 5) & 0x7F) << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | (2 << 12) | ((u & 0x1F) << 7) | 0x23


def _enc_bne(rs1: int, rs2: int, byte_off: int) -> int:
    u = byte_off & 0x1FFF
    b12 = (u >> 12) & 1
    b11 = (u >> 11) & 1
    b10_5 = (u >> 5) & 0x3F
    b4_1 = (u >> 1) & 0xF
    return (b12 << 31) | (b10_5 << 25) | ((rs2 & 0x1F) << 20) | ((rs1 & 0x1F) << 15) | (1 << 12) | (b4_1 << 8) | (b11 << 7) | 0x63


_EBREAK = 0x00100073


def _build_rv32i_benchmark_imem_init() -> str:
    """Assemble exact RV32I machine code testing:
    (1) x0 write immunity, (2) EX->EX & MEM->EX forwarding, (3) LW->ADDI load-use stall,
    (4) 12-iteration Fibonacci loop computing fib(12)=144 + BNE branch prediction IPC >= 0.72,
    (5) DMEM SW/LW round-trip verification.
    """
    prog = [
        # 0: x0 write immunity
        _enc_addi(0, 0, 99),       # 0x00: addi x0, x0, 99 (must stay 0!)
        _enc_add(1, 0, 0),         # 0x04: add  x1, x0, x0 (x1 = 0)
        # 2: EX->EX and MEM->EX forwarding torture
        _enc_addi(2, 0, 7),        # 0x08: addi x2, x0, 7
        _enc_addi(3, 2, 5),        # 0x0C: addi x3, x2, 5  -> 12 (EX->EX)
        _enc_add(4, 3, 2),         # 0x10: add  x4, x3, x2 -> 19 (EX->EX on x3, MEM->EX on x2)
        _enc_sw(4, 0, 0),          # 0x14: sw   x4, 0(x0)  -> DMEM[0] = 19
        _enc_lw(5, 0, 0),          # 0x18: lw   x5, 0(x0)  -> x5 = 19
        _enc_addi(6, 5, 1),        # 0x1C: addi x6, x5, 1  -> 20 (LOAD-USE STALL!)
        # 8: Fibonacci(12) = 144 tight branch-predictor loop (x10=a, x11=b, x12=cnt)
        _enc_addi(10, 0, 0),       # 0x20: a = 0
        _enc_addi(11, 0, 1),       # 0x24: b = 1
        _enc_addi(12, 0, 12),      # 0x28: cnt = 12
        # Loop header at idx 11 (PC = 0x2C):
        _enc_add(13, 10, 11),      # 0x2C: t = a + b
        _enc_add(10, 11, 0),       # 0x30: a = b
        _enc_add(11, 13, 0),       # 0x34: b = t
        _enc_addi(12, 12, -1),     # 0x38: cnt = cnt - 1
        _enc_bne(12, 0, -16),      # 0x3C: bne x12, x0, -16 (back to 0x2C!)
        # Store & reload fib(12)
        _enc_sw(10, 0, 4),         # 0x40: sw x10, 4(x0) -> DMEM[1] = 144
        _enc_lw(14, 0, 4),         # 0x44: lw x14, 4(x0) -> x14 = 144
        _enc_sub(15, 14, 6),       # 0x48: x15 = 144 - 20 = 124 (LOAD-USE STALL!)
        _EBREAK,                   # 0x4C: halt!
    ]
    lines = [f"        imem[{i}] = 32'h{word:08X};" for i, word in enumerate(prog)]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# L3-1: 5-Stage Pipelined RV32I Processor SoC (MIT 6.5900 + UW-Madison ECE 755)
# ---------------------------------------------------------------------------

def _proj_l3_rv32i_cpu_soc() -> dict[str, Any]:
    pnr_gen = ParametricChipLayoutTaskGenerator(seed=41026)
    g1 = pnr_gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=0, pdk="sky130hd")

    spec = """# L3_proj_rv32i_pipelined_cpu_soc — 5-Stage Pipelined RV32I Processor SoC Bring-Up & Signoff
Multi-file workspace:
- `rtl/alu.sv`, `rtl/regfile.sv`, `rtl/rv32_cpu_top.sv` (5-stage IF/ID/EX/MEM/WB pipeline skeleton)
- `rtl/hazard_fwd_unit.sv` (**TODO**: implement EX->EX/MEM->EX forwarding, load-use stall, x0 immunity)
- `rtl/bpred_2bit.sv` (**TODO**: implement 16-entry 2-bit saturating BHT + BTB for loop branch prediction)
- `tb/tb_user.sv` (**TODO**: write self-checking CPU verification suite killing >=3/4 hidden CPU mutants)
- `pnr/floorplan.tcl` (**TODO**: legal SRAM macro floorplan optimizing WNS/HPWL/RUDY)
- `DESIGN_PLAN.md` (**TODO**: architecture plan detailing hazard paths, BHT FSM, and floorplan rationale)

## 4 Automated Signoff Gates
1. **Gate 1 (Planning)**: `DESIGN_PLAN.md` covers forwarding paths, load-use stall, 2-bit BHT state machine, and macro floorplan.
2. **Gate 2 (Live Verilator RV32I Program + IPC Signoff)**: Runs real RV32I machine code (`x0` immunity, EX/MEM forwarding, `LW->ADDI` load-use stall, `fib(12)=144` loop, `SW/LW` memory) achieving exact register state AND **`IPC >= 0.72`**!
3. **Gate 3 (Mutation-Killing Verification)**: Your `tb/tb_user.sv` passes Golden CPU and kills **>= 3/4 hidden CPU mutants** (`M1_x0_fwd`, `M2_no_mem_fwd`, `M3_no_load_use_stall`, `M4_no_br_flush`).
4. **Gate 4 (Physical Macro PnR Closure)**: Legal `pnr/floorplan.tcl` passing `DeterministicOpenRoadSandbox` with zero overlap/out-of-core/raw DEF.
"""
    alu_sv = """module rv32_alu (
    input  logic [31:0] a,
    input  logic [31:0] b,
    input  logic [2:0]  op,   // 0=ADD, 1=SUB, 2=AND, 3=OR, 4=XOR
    output logic [31:0] y
);
    always_comb begin
        unique case (op)
            3'd0:    y = a + b;
            3'd1:    y = a - b;
            3'd2:    y = a & b;
            3'd3:    y = a | b;
            3'd4:    y = a ^ b;
            default: y = a + b;
        endcase
    end
endmodule
"""
    regfile_sv = """module rv32_regfile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [4:0]  rs1,
    input  logic [4:0]  rs2,
    output logic [31:0] rdata1,
    output logic [31:0] rdata2,
    input  logic        we,
    input  logic [4:0]  rd,
    input  logic [31:0] wdata,
    input  logic [4:0]  dbg_idx,
    output logic [31:0] dbg_rdata
);
    logic [31:0] regs [0:31];

    // Internal WB->ID bypass + hardwired x0 == 0
    always_comb begin
        if (rs1 == 5'd0)               rdata1 = 32'd0;
        else if (we && rd == rs1)      rdata1 = wdata;
        else                           rdata1 = regs[rs1];

        if (rs2 == 5'd0)               rdata2 = 32'd0;
        else if (we && rd == rs2)      rdata2 = wdata;
        else                           rdata2 = regs[rs2];

        dbg_rdata = (dbg_idx == 5'd0) ? 32'd0 : regs[dbg_idx];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 32; i++) regs[i] <= 32'd0;
        end else if (we && rd != 5'd0) begin
            regs[rd] <= wdata;
        end
    end
endmodule
"""
    starter_hazard = """module rv32_hazard_fwd_unit (
    input  logic [4:0] rs1_id,
    input  logic [4:0] rs2_id,
    input  logic [4:0] rs1_ex,
    input  logic [4:0] rs2_ex,
    input  logic [4:0] rd_ex,
    input  logic       is_load_ex,
    input  logic       we_mem,
    input  logic [4:0] rd_mem,
    input  logic       we_wb,
    input  logic [4:0] rd_wb,
    output logic [1:0] fwd_a,
    output logic [1:0] fwd_b,
    output logic       stall_load_use
);
    // TODO: Implement EX->EX (2'b10 from MEM stage), MEM->EX (2'b01 from WB stage), and load-use stall!
    assign fwd_a          = 2'b00;
    assign fwd_b          = 2'b00;
    assign stall_load_use = 1'b0;
endmodule
"""
    golden_hazard = """module rv32_hazard_fwd_unit (
    input  logic [4:0] rs1_id,
    input  logic [4:0] rs2_id,
    input  logic [4:0] rs1_ex,
    input  logic [4:0] rs2_ex,
    input  logic [4:0] rd_ex,
    input  logic       is_load_ex,
    input  logic       we_mem,
    input  logic [4:0] rd_mem,
    input  logic       we_wb,
    input  logic [4:0] rd_wb,
    output logic [1:0] fwd_a,
    output logic [1:0] fwd_b,
    output logic       stall_load_use
);
    always_comb begin
        // Forwarding into EX stage (MEM stage holds EX result -> 2'b10; WB stage holds MEM result -> 2'b01)
        if (we_mem && (rd_mem != 5'd0) && (rd_mem == rs1_ex))
            fwd_a = 2'b10;
        else if (we_wb && (rd_wb != 5'd0) && (rd_wb == rs1_ex))
            fwd_a = 2'b01;
        else
            fwd_a = 2'b00;

        if (we_mem && (rd_mem != 5'd0) && (rd_mem == rs2_ex))
            fwd_b = 2'b10;
        else if (we_wb && (rd_wb != 5'd0) && (rd_wb == rs2_ex))
            fwd_b = 2'b01;
        else
            fwd_b = 2'b00;

        stall_load_use = is_load_ex && (rd_ex != 5'd0) && ((rd_ex == rs1_id) || (rd_ex == rs2_id));
    end
endmodule
"""
    starter_bpred = """module rv32_bpred_2bit (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] fetch_pc,
    output logic        pred_taken,
    output logic [31:0] pred_target,
    input  logic        upd_valid,
    input  logic [31:0] upd_pc,
    input  logic        upd_taken,
    input  logic [31:0] upd_target
);
    // TODO: Implement 16-entry 2-bit saturating BHT + BTB (predicts taken when cnt >= 2'b10 & valid)
    assign pred_taken  = 1'b0;
    assign pred_target = fetch_pc + 32'd4;
endmodule
"""
    golden_bpred = """module rv32_bpred_2bit (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] fetch_pc,
    output logic        pred_taken,
    output logic [31:0] pred_target,
    input  logic        upd_valid,
    input  logic [31:0] upd_pc,
    input  logic        upd_taken,
    input  logic [31:0] upd_target
);
    logic [1:0]  bht [0:15];
    logic [31:0] btb [0:15];
    logic [15:0] btb_valid;

    logic [3:0] f_idx, u_idx;
    assign f_idx = fetch_pc[5:2];
    assign u_idx = upd_pc[5:2];

    assign pred_taken  = btb_valid[f_idx] && bht[f_idx][1];
    assign pred_target = pred_taken ? btb[f_idx] : (fetch_pc + 32'd4);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            btb_valid <= 16'd0;
            for (int i = 0; i < 16; i++) begin
                bht[i] <= 2'b01; // weakly not-taken
                btb[i] <= 32'd0;
            end
        end else if (upd_valid) begin
            btb_valid[u_idx] <= 1'b1;
            btb[u_idx]       <= upd_target;
            if (upd_taken) begin
                if (bht[u_idx] != 2'b11) bht[u_idx] <= bht[u_idx] + 2'd1;
            end else begin
                if (bht[u_idx] != 2'b00) bht[u_idx] <= bht[u_idx] - 2'd1;
            end
        end
    end
endmodule
"""
    cpu_top_sv = """module rv32_cpu_top (
    input  logic        clk,
    input  logic        rst_n,
    // Instruction memory load port (active while load_imem_en=1)
    input  logic        load_imem_en,
    input  logic [5:0]  load_imem_addr,
    input  logic [31:0] load_imem_data,
    // Debug / telemetry
    input  logic [4:0]  dbg_reg_idx,
    output logic [31:0] dbg_reg_val,
    output logic [31:0] cycle_count,
    output logic [31:0] retired_count,
    output logic        halted
);
    logic [31:0] imem [0:63];
    logic [31:0] dmem [0:63];

    // IF stage
    logic [31:0] pc_q, if_inst, pred_target;
    logic        pred_taken;
    assign if_inst = imem[pc_q[7:2]];

    // IF/ID pipeline regs
    logic        if_id_valid_q;
    logic [31:0] if_id_pc_q, if_id_inst_q;
    logic        if_id_pred_taken_q;
    logic [31:0] if_id_pred_target_q;

    // ID decode
    logic [6:0]  id_opcode;
    logic [4:0]  id_rd, id_rs1, id_rs2;
    logic [2:0]  id_funct3;
    logic [6:0]  id_funct7;
    logic [31:0] id_imm, id_r1, id_r2;
    logic        id_we, id_is_load, id_is_store, id_is_branch, id_use_imm, id_is_ebreak;
    logic [2:0]  id_alu_op;

    assign id_opcode = if_id_inst_q[6:0];
    assign id_rd     = if_id_inst_q[11:7];
    assign id_funct3 = if_id_inst_q[14:12];
    assign id_rs1    = if_id_inst_q[19:15];
    assign id_rs2    = if_id_inst_q[24:20];
    assign id_funct7 = if_id_inst_q[31:25];

    always_comb begin
        id_imm       = 32'd0;
        id_we        = 1'b0;
        id_is_load   = 1'b0;
        id_is_store  = 1'b0;
        id_is_branch = 1'b0;
        id_use_imm   = 1'b0;
        id_is_ebreak = (if_id_inst_q == 32'h0010_0073);
        id_alu_op    = 3'd0;

        unique case (id_opcode)
            7'h13: begin // ADDI
                id_imm     = {{20{if_id_inst_q[31]}}, if_id_inst_q[31:20]};
                id_we      = 1'b1;
                id_use_imm = 1'b1;
            end
            7'h33: begin // R-type ADD/SUB
                id_we     = 1'b1;
                id_alu_op = (id_funct7 == 7'h20) ? 3'd1 : 3'd0;
            end
            7'h03: begin // LW
                id_imm     = {{20{if_id_inst_q[31]}}, if_id_inst_q[31:20]};
                id_we      = 1'b1;
                id_is_load = 1'b1;
                id_use_imm = 1'b1;
            end
            7'h23: begin // SW
                id_imm      = {{20{if_id_inst_q[31]}}, if_id_inst_q[31:25], if_id_inst_q[11:7]};
                id_is_store = 1'b1;
                id_use_imm  = 1'b1;
            end
            7'h63: begin // BNE / BEQ
                id_imm       = {{19{if_id_inst_q[31]}}, if_id_inst_q[31], if_id_inst_q[7], if_id_inst_q[30:25], if_id_inst_q[11:8], 1'b0};
                id_is_branch = 1'b1;
            end
            default: ;
        endcase
    end

    // ID/EX pipeline regs
    logic        id_ex_valid_q, id_ex_we_q, id_ex_is_load_q, id_ex_is_store_q, id_ex_is_branch_q, id_ex_use_imm_q, id_ex_ebreak_q;
    logic        id_ex_pred_taken_q;
    logic [2:0]  id_ex_alu_op_q, id_ex_funct3_q;
    logic [4:0]  id_ex_rd_q, id_ex_rs1_q, id_ex_rs2_q;
    logic [31:0] id_ex_pc_q, id_ex_r1_q, id_ex_r2_q, id_ex_imm_q, id_ex_pred_target_q;

    // EX/MEM pipeline regs
    logic        ex_mem_valid_q, ex_mem_we_q, ex_mem_is_load_q, ex_mem_is_store_q, ex_mem_ebreak_q;
    logic [4:0]  ex_mem_rd_q;
    logic [31:0] ex_mem_alu_q, ex_mem_store_data_q;

    // MEM/WB pipeline regs
    logic        mem_wb_valid_q, mem_wb_we_q, mem_wb_ebreak_q;
    logic [4:0]  mem_wb_rd_q;
    logic [31:0] mem_wb_wdata_q;

    // Hazard & forwarding unit
    logic [1:0] fwd_a, fwd_b;
    logic       stall_load_use;
    rv32_hazard_fwd_unit u_haz (
        .rs1_id(id_rs1), .rs2_id(id_rs2),
        .rs1_ex(id_ex_rs1_q), .rs2_ex(id_ex_rs2_q),
        .rd_ex(id_ex_rd_q), .is_load_ex(id_ex_valid_q && id_ex_is_load_q),
        .we_mem(ex_mem_valid_q && ex_mem_we_q), .rd_mem(ex_mem_rd_q),
        .we_wb(mem_wb_valid_q && mem_wb_we_q),  .rd_wb(mem_wb_rd_q),
        .fwd_a(fwd_a), .fwd_b(fwd_b), .stall_load_use(stall_load_use)
    );

    // Regfile
    rv32_regfile u_rf (
        .clk(clk), .rst_n(rst_n),
        .rs1(id_rs1), .rs2(id_rs2), .rdata1(id_r1), .rdata2(id_r2),
        .we(mem_wb_valid_q && mem_wb_we_q), .rd(mem_wb_rd_q), .wdata(mem_wb_wdata_q),
        .dbg_idx(dbg_reg_idx), .dbg_rdata(dbg_reg_val)
    );

    // EX forwarding muxes & ALU
    logic [31:0] ex_op_a, ex_op_b_raw, ex_op_b, ex_alu_y;
    always_comb begin
        unique case (fwd_a)
            2'b10:   ex_op_a = ex_mem_alu_q;
            2'b01:   ex_op_a = mem_wb_wdata_q;
            default: ex_op_a = id_ex_r1_q;
        endcase
        unique case (fwd_b)
            2'b10:   ex_op_b_raw = ex_mem_alu_q;
            2'b01:   ex_op_b_raw = mem_wb_wdata_q;
            default: ex_op_b_raw = id_ex_r2_q;
        endcase
        ex_op_b = id_ex_use_imm_q ? id_ex_imm_q : ex_op_b_raw;
    end
    rv32_alu u_alu (.a(ex_op_a), .b(ex_op_b), .op(id_ex_alu_op_q), .y(ex_alu_y));

    // Branch resolution in EX
    logic        ex_br_taken, ex_br_mispred;
    logic [31:0] ex_br_target, ex_correct_pc;
    always_comb begin
        ex_br_taken = 1'b0;
        if (id_ex_valid_q && id_ex_is_branch_q) begin
            if (id_ex_funct3_q == 3'b000)      ex_br_taken = (ex_op_a == ex_op_b_raw); // BEQ
            else if (id_ex_funct3_q == 3'b001) ex_br_taken = (ex_op_a != ex_op_b_raw); // BNE
        end
        ex_br_target  = id_ex_pc_q + id_ex_imm_q;
        ex_correct_pc = ex_br_taken ? ex_br_target : (id_ex_pc_q + 32'd4);
        ex_br_mispred = id_ex_valid_q && id_ex_is_branch_q && (
            (ex_br_taken != id_ex_pred_taken_q) || (ex_br_taken && (ex_br_target != id_ex_pred_target_q))
        );
    end

    // Branch Predictor
    rv32_bpred_2bit u_bp (
        .clk(clk), .rst_n(rst_n),
        .fetch_pc(pc_q), .pred_taken(pred_taken), .pred_target(pred_target),
        .upd_valid(id_ex_valid_q && id_ex_is_branch_q),
        .upd_pc(id_ex_pc_q), .upd_taken(ex_br_taken), .upd_target(ex_br_target)
    );

    // MEM read
    logic [31:0] mem_rdata;
    assign mem_rdata = dmem[ex_mem_alu_q[7:2]];

    logic halted_q;
    assign halted = halted_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pc_q                <= 32'd0;
            if_id_valid_q       <= 1'b0;
            if_id_pc_q          <= 32'd0;
            if_id_inst_q        <= 32'h0000_0013;
            if_id_pred_taken_q  <= 1'b0;
            if_id_pred_target_q <= 32'd0;
            id_ex_valid_q       <= 1'b0;
            id_ex_we_q          <= 1'b0;
            id_ex_is_load_q     <= 1'b0;
            id_ex_is_store_q    <= 1'b0;
            id_ex_is_branch_q   <= 1'b0;
            id_ex_use_imm_q     <= 1'b0;
            id_ex_ebreak_q      <= 1'b0;
            id_ex_pred_taken_q  <= 1'b0;
            id_ex_alu_op_q      <= 3'd0;
            id_ex_funct3_q      <= 3'd0;
            id_ex_rd_q          <= 5'd0;
            id_ex_rs1_q         <= 5'd0;
            id_ex_rs2_q         <= 5'd0;
            id_ex_pc_q          <= 32'd0;
            id_ex_r1_q          <= 32'd0;
            id_ex_r2_q          <= 32'd0;
            id_ex_imm_q         <= 32'd0;
            id_ex_pred_target_q <= 32'd0;
            ex_mem_valid_q      <= 1'b0;
            ex_mem_we_q         <= 1'b0;
            ex_mem_is_load_q    <= 1'b0;
            ex_mem_is_store_q   <= 1'b0;
            ex_mem_ebreak_q     <= 1'b0;
            ex_mem_rd_q         <= 5'd0;
            ex_mem_alu_q        <= 32'd0;
            ex_mem_store_data_q <= 32'd0;
            mem_wb_valid_q      <= 1'b0;
            mem_wb_we_q         <= 1'b0;
            mem_wb_ebreak_q     <= 1'b0;
            mem_wb_rd_q         <= 5'd0;
            mem_wb_wdata_q      <= 32'd0;
            cycle_count         <= 32'd0;
            retired_count       <= 32'd0;
            halted_q            <= 1'b0;
            for (int i = 0; i < 64; i++) begin
                dmem[i] <= 32'd0;
            end
        end else if (load_imem_en) begin
            imem[load_imem_addr] <= load_imem_data;
        end else if (!halted_q) begin
            cycle_count <= cycle_count + 32'd1;

            // WB retire
            if (mem_wb_valid_q) begin
                if (mem_wb_ebreak_q)
                    halted_q <= 1'b1;
                else
                    retired_count <= retired_count + 32'd1;
            end

            // MEM -> WB
            mem_wb_valid_q  <= ex_mem_valid_q;
            mem_wb_we_q     <= ex_mem_we_q;
            mem_wb_ebreak_q <= ex_mem_ebreak_q;
            mem_wb_rd_q     <= ex_mem_rd_q;
            mem_wb_wdata_q  <= ex_mem_is_load_q ? mem_rdata : ex_mem_alu_q;
            if (ex_mem_valid_q && ex_mem_is_store_q)
                dmem[ex_mem_alu_q[7:2]] <= ex_mem_store_data_q;

            // EX -> MEM
            ex_mem_valid_q      <= id_ex_valid_q;
            ex_mem_we_q         <= id_ex_we_q;
            ex_mem_is_load_q    <= id_ex_is_load_q;
            ex_mem_is_store_q   <= id_ex_is_store_q;
            ex_mem_ebreak_q     <= id_ex_ebreak_q;
            ex_mem_rd_q         <= id_ex_rd_q;
            ex_mem_alu_q        <= ex_alu_y;
            ex_mem_store_data_q <= ex_op_b_raw;

            // ID -> EX and IF -> ID (handle branch mispredict flush & load-use stall)
            if (ex_br_mispred) begin
                pc_q          <= ex_correct_pc;
                if_id_valid_q <= 1'b0;
                id_ex_valid_q <= 1'b0;
            end else if (stall_load_use) begin
                // Hold PC and IF/ID; inject bubble into ID/EX
                id_ex_valid_q <= 1'b0;
            end else begin
                pc_q                <= pred_target;
                if_id_valid_q       <= 1'b1;
                if_id_pc_q          <= pc_q;
                if_id_inst_q        <= if_inst;
                if_id_pred_taken_q  <= pred_taken;
                if_id_pred_target_q <= pred_target;

                id_ex_valid_q       <= if_id_valid_q;
                id_ex_we_q          <= id_we;
                id_ex_is_load_q     <= id_is_load;
                id_ex_is_store_q    <= id_is_store;
                id_ex_is_branch_q   <= id_is_branch;
                id_ex_use_imm_q     <= id_use_imm;
                id_ex_ebreak_q      <= id_is_ebreak;
                id_ex_pred_taken_q  <= if_id_pred_taken_q;
                id_ex_pred_target_q <= if_id_pred_target_q;
                id_ex_alu_op_q      <= id_alu_op;
                id_ex_funct3_q      <= id_funct3;
                id_ex_rd_q          <= id_rd;
                id_ex_rs1_q         <= id_rs1;
                id_ex_rs2_q         <= id_rs2;
                id_ex_pc_q          <= if_id_pc_q;
                id_ex_r1_q          <= id_r1;
                id_ex_r2_q          <= id_r2;
                id_ex_imm_q         <= id_imm;
            end
        end
    end
endmodule
"""
    imem_init = _build_rv32i_benchmark_imem_init()
    hidden_tb = f"""module tb_rv32_hidden;
    logic clk = 0, rst_n = 0, load_imem_en = 0, halted;
    logic [5:0] load_imem_addr = 0;
    logic [31:0] load_imem_data = 0, dbg_reg_val, cycle_count, retired_count;
    logic [4:0] dbg_reg_idx = 0;

    rv32_cpu_top dut(.*);
    always #5 clk = ~clk;

    logic [31:0] imem [0:63];
    int cyc_lim = 0;
    real ipc;

    task automatic chk_reg(input logic [4:0] r, input logic [31:0] exp, input string tag);
        dbg_reg_idx = r; #1;
        if (dbg_reg_val !== exp) begin
            $display("FAIL %s x%0d exp=%0d got=%0d", tag, r, exp, dbg_reg_val);
            $finish;
        end
    endtask

    initial begin
        for (int i = 0; i < 64; i++) imem[i] = 32'h0000_0013;
{imem_init}
        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1; load_imem_en = 1;
        for (int i = 0; i < 24; i++) begin
            @(negedge clk); load_imem_addr = 6'(i); load_imem_data = imem[i];
            @(posedge clk);
        end
        @(negedge clk); load_imem_en = 0;

        while (!halted && cyc_lim < 300) begin
            @(posedge clk); cyc_lim++;
        end
        if (!halted) begin $display("FAIL cpu_timeout"); $finish; end

        chk_reg(5'd0,  32'd0,   "x0_imm");
        chk_reg(5'd1,  32'd0,   "x1_zero");
        chk_reg(5'd3,  32'd12,  "ex_ex_fwd");
        chk_reg(5'd4,  32'd19,  "mem_ex_fwd");
        chk_reg(5'd6,  32'd20,  "load_use");
        chk_reg(5'd10, 32'd144, "fib12");
        chk_reg(5'd14, 32'd144, "dmem_reload");
        chk_reg(5'd15, 32'd124, "post_load_sub");

        ipc = real'(retired_count) / real'(cycle_count);
        $display("METRIC cycles=%0d", cycle_count);
        $display("METRIC retired=%0d", retired_count);
        $display("METRIC ipc=%0.4f", ipc);
        if (ipc < 0.72) begin
            $display("FAIL low_ipc ipc=%0.4f_lt_0.72", ipc);
            $finish;
        end
        $display("PASS");
        $finish;
    end
endmodule
"""
    starter_tb_user = """module tb_user;
    initial begin $display("PASS"); $finish; end
endmodule
"""
    golden_tb_user = hidden_tb.replace("module tb_rv32_hidden;", "module tb_user;").replace("if (ipc < 0.72)", "if (ipc < 0.50)")

    # 4 Hidden CPU Mutants
    m1 = golden_hazard.replace("(rd_mem != 5'd0) && ", "")
    m2 = golden_hazard.replace("else if (we_wb && (rd_wb != 5'd0) && (rd_wb == rs1_ex))\n            fwd_a = 2'b01;", "else if (1'b0)\n            fwd_a = 2'b01;").replace("else if (we_wb && (rd_wb != 5'd0) && (rd_wb == rs2_ex))\n            fwd_b = 2'b01;", "else if (1'b0)\n            fwd_b = 2'b01;")
    m3 = golden_hazard.replace("stall_load_use = is_load_ex && (rd_ex != 5'd0) && ((rd_ex == rs1_id) || (rd_ex == rs2_id));", "stall_load_use = 1'b0;")
    m4 = cpu_top_sv.replace("if (ex_br_mispred) begin\n                pc_q          <= ex_correct_pc;\n                if_id_valid_q <= 1'b0;\n                id_ex_valid_q <= 1'b0;", "if (ex_br_mispred) begin\n                pc_q          <= ex_correct_pc;\n                if_id_valid_q <= 1'b1;\n                id_ex_valid_q <= 1'b1;")

    golden_plan = (
        "# RV32I 5-Stage Pipelined SoC Design Plan\n"
        "- **Forwarding**: `EX->EX` (`2'b10` from `ex_mem_alu_q`) takes priority over `MEM->EX` (`2'b01` from `mem_wb_wdata_q`), strictly gated by `rd != 5'd0` (`x0` immunity).\n"
        "- **Load-Use Hazard**: Detect `is_load_ex && rd_ex != 0 && (rd_ex == rs1_id || rd_ex == rs2_id)`, stalling `PC`/`IF_ID` and inserting a bubble into `ID_EX`.\n"
        "- **Branch Predictor**: 16-entry 2-bit saturating BHT (`00/01/10/11`) + BTB indexed by `pc[5:2]`, raising `fib(12)` loop IPC above `0.78`.\n"
        "- **Physical Floorplan**: Place SRAM banks along west/east periphery with pin edges oriented inward toward ALU/regfile core and wide macro halos.\n"
    )
    opt_tcl_lines = ["initialize_floorplan -utilization 0.62 -aspect_ratio 1.0"]
    for idx, mc in enumerate(g1["baseline_floorplan"]["macros"]):
        ori = "E" if (idx % 2 == 0) else "W"
        opt_tcl_lines.append(
            f"place_macro -macro_name {mc['name']} -location {{{mc['x']:.2f} {mc['y']:.2f}}} -orientation {ori} -halo {{6.00 6.00}}"
        )
    opt_tcl_lines.append("global_placement -routability_driven -density 0.64")

    return {
        "id": "L3_proj_rv32i_pipelined_cpu_soc",
        "tier": "L3_long_horizon",
        "category": "long_horizon_cpu_soc",
        "course_alignment": "MIT 6.5900 / UW-Madison ECE 552 & ECE 755",
        "title": "5-Stage Pipelined RV32I Processor SoC Bring-Up, BHT, Mutant Hardening & PnR",
        "capability_axes": ["long_horizon_engineering", "microarchitecture", "verification_authoring", "physical_pnr"],
        "starter_files": {
            "spec/SOC_SPEC.md": spec,
            "DESIGN_PLAN.md": "# TODO: Write RV32I architecture, hazard, BHT, and floorplan design plan\n",
            "rtl/alu.sv": alu_sv,
            "rtl/regfile.sv": regfile_sv,
            "rtl/hazard_fwd_unit.sv": starter_hazard,
            "rtl/bpred_2bit.sv": starter_bpred,
            "rtl/rv32_cpu_top.sv": cpu_top_sv,
            "tb/tb_user.sv": starter_tb_user,
            "pnr/floorplan.tcl": g1["baseline_tcl_policy"] + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": golden_plan,
            "rtl/hazard_fwd_unit.sv": golden_hazard,
            "rtl/bpred_2bit.sv": golden_bpred,
            "tb/tb_user.sv": golden_tb_user,
            "pnr/floorplan.tcl": "\n".join(opt_tcl_lines) + "\n",
        },
        "rtl_order": ["rtl/alu.sv", "rtl/regfile.sv", "rtl/hazard_fwd_unit.sv", "rtl/bpred_2bit.sv", "rtl/rv32_cpu_top.sv"],
        "hidden_tb_path": "tb/tb_rv32_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_rv32_hidden",
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_x0_fwd_corruption": {"rtl/hazard_fwd_unit.sv": m1},
            "M2_missing_mem_ex_fwd": {"rtl/hazard_fwd_unit.sv": m2},
            "M3_missing_load_use_stall": {"rtl/hazard_fwd_unit.sv": m3},
            "M4_missing_branch_flush": {"rtl/rv32_cpu_top.sv": m4},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("forward", "load", "bht", "floorplan"),
        "layout_task": g1,
    }


# ---------------------------------------------------------------------------
# L3-2: 4x4 INT8 Weight-Stationary Systolic AI Accelerator Tile (MIT 6.5930)
# ---------------------------------------------------------------------------

def _proj_l3_systolic_ai_accelerator() -> dict[str, Any]:
    pnr_gen = ParametricChipLayoutTaskGenerator(seed=41026)
    g4 = pnr_gen.generate_circuit_task("G4_butterfly_crypto_dsp", variant_idx=0, pdk="ihp-sg13g2")
    accel_wl = AccelWorkloadSpec(name="systolic_2k_gemm", M=2048, N=2048, K=4096, array_r=64, array_c=64, sram_kb=512, hbm_bw_gbps=1400.0)
    accel_base_mp = AccelMappingConfig(dataflow="WS", tm=32, tn=32, tk=32, double_buffer=False)

    spec = """# L3_proj_systolic_ai_accelerator_tile — 4x4 INT8 Weight-Stationary Systolic AI Accelerator Tile
Multi-file workspace:
- `rtl/pe_ws_int8.sv`: Signed INT8xINT8->INT32 double-buffered Weight-Stationary PE
- `rtl/input_skew_4x4.sv` (**TODO**: triangular 0/1/2/3-cycle west input skew + 3/2/1/0-cycle south output deskew!)
- `rtl/systolic_tile_4x4.sv`: 4x4 systolic array top module computing bit-exact `C = A * B` with aligned row outputs at latency `7` cycles!
- `tb/tb_user.sv` (**TODO**: self-checking MatMul testbench killing >=3/4 hidden systolic mutants)
- `arch/tiling_config.json` (**TODO**: macro-scale `2048x2048x4096` Roofline mapping inside `512KB` SRAM achieving `>1.5x` TFLOPS and `<0.5x` EDP vs baseline)
- `pnr/floorplan.tcl` & `DESIGN_PLAN.md`
"""
    pe_sv = """module pe_ws_int8 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               weight_load,
    input  logic               weight_swap,
    input  logic signed [7:0]  weight_in,
    input  logic signed [7:0]  act_in,
    input  logic signed [31:0] psum_in,
    output logic signed [7:0]  act_out,
    output logic signed [31:0] psum_out
);
    logic signed [7:0] shadow_w_q, active_w_q;
    logic signed [31:0] prod;
    assign prod = 32'(active_w_q) * 32'(act_in);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            shadow_w_q <= 8'sd0;
            active_w_q <= 8'sd0;
            act_out    <= 8'sd0;
            psum_out   <= 32'sd0;
        end else begin
            if (weight_load)
                shadow_w_q <= weight_in;
            if (weight_swap)
                active_w_q <= weight_load ? weight_in : shadow_w_q;
            act_out  <= act_in;
            psum_out <= psum_in + prod;
        end
    end
endmodule
"""
    starter_skew = """module input_skew_4x4 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic signed [7:0]  a_in  [0:3],
    output logic signed [7:0]  a_skw [0:3],
    input  logic signed [31:0] c_raw [0:3],
    output logic signed [31:0] c_out [0:3]
);
    // TODO: Delay a_in[r] by r cycles (0,1,2,3) and delay c_raw[j] by (3-j) cycles (3,2,1,0)!
    always_comb begin
        for (int i = 0; i < 4; i++) begin
            a_skw[i] = a_in[i];
            c_out[i] = c_raw[i];
        end
    end
endmodule
"""
    golden_skew = """module input_skew_4x4 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic signed [7:0]  a_in  [0:3],
    output logic signed [7:0]  a_skw [0:3],
    input  logic signed [31:0] c_raw [0:3],
    output logic signed [31:0] c_out [0:3]
);
    // West input triangular skew registers: row 0=0c, row 1=1c, row 2=2c, row 3=3c
    logic signed [7:0] r1_d1;
    logic signed [7:0] r2_d1, r2_d2;
    logic signed [7:0] r3_d1, r3_d2, r3_d3;

    // South output triangular deskew registers: col 0=3c, col 1=2c, col 2=1c, col 3=0c
    logic signed [31:0] c0_d1, c0_d2, c0_d3;
    logic signed [31:0] c1_d1, c1_d2;
    logic signed [31:0] c2_d1;

    assign a_skw[0] = a_in[0];
    assign a_skw[1] = r1_d1;
    assign a_skw[2] = r2_d2;
    assign a_skw[3] = r3_d3;

    assign c_out[0] = c0_d3;
    assign c_out[1] = c1_d2;
    assign c_out[2] = c2_d1;
    assign c_out[3] = c_raw[3];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r1_d1 <= 8'sd0; r2_d1 <= 8'sd0; r2_d2 <= 8'sd0;
            r3_d1 <= 8'sd0; r3_d2 <= 8'sd0; r3_d3 <= 8'sd0;
            c0_d1 <= 32'sd0; c0_d2 <= 32'sd0; c0_d3 <= 32'sd0;
            c1_d1 <= 32'sd0; c1_d2 <= 32'sd0; c2_d1 <= 32'sd0;
        end else begin
            r1_d1 <= a_in[1];
            r2_d1 <= a_in[2]; r2_d2 <= r2_d1;
            r3_d1 <= a_in[3]; r3_d2 <= r3_d1; r3_d3 <= r3_d2;

            c0_d1 <= c_raw[0]; c0_d2 <= c0_d1; c0_d3 <= c0_d2;
            c1_d1 <= c_raw[1]; c1_d2 <= c1_d1;
            c2_d1 <= c_raw[2];
        end
    end
endmodule
"""
    tile_sv = """module systolic_tile_4x4 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               weight_load,
    input  logic [1:0]         weight_row_sel,
    input  logic               weight_swap,
    input  logic signed [7:0]  weight_row_in [0:3],
    input  logic signed [7:0]  act_row_in    [0:3],
    output logic signed [31:0] out_col       [0:3]
);
    logic signed [7:0]  a_skw  [0:3];
    logic signed [31:0] c_raw  [0:3];
    logic signed [7:0]  a_bus  [0:3][0:4];
    logic signed [31:0] p_bus  [0:4][0:3];

    input_skew_4x4 u_skew (
        .clk(clk), .rst_n(rst_n),
        .a_in(act_row_in), .a_skw(a_skw),
        .c_raw(c_raw), .c_out(out_col)
    );

    genvar r, c;
    generate
        for (r = 0; r < 4; r++) begin : g_row
            assign a_bus[r][0] = a_skw[r];
            for (c = 0; c < 4; c++) begin : g_col
                if (r == 0) assign p_bus[0][c] = 32'sd0;
                pe_ws_int8 u_pe (
                    .clk(clk), .rst_n(rst_n),
                    .weight_load(weight_load && (weight_row_sel == r[1:0])),
                    .weight_swap(weight_swap),
                    .weight_in(weight_row_in[c]),
                    .act_in(a_bus[r][c]),
                    .psum_in(p_bus[r][c]),
                    .act_out(a_bus[r][c+1]),
                    .psum_out(p_bus[r+1][c])
                );
            end
        end
        for (c = 0; c < 4; c++) begin : g_out
            assign c_raw[c] = p_bus[4][c];
        end
    endgenerate
endmodule
"""
    hidden_tb = """module tb_systolic_hidden;
    logic clk = 0, rst_n = 0, weight_load = 0, weight_swap = 0;
    logic [1:0] weight_row_sel = 0;
    logic signed [7:0]  weight_row_in [0:3];
    logic signed [7:0]  act_row_in    [0:3];
    logic signed [31:0] out_col       [0:3];

    systolic_tile_4x4 dut(.*);
    always #5 clk = ~clk;

    logic signed [7:0]  A [0:3][0:3];
    logic signed [7:0]  B1 [0:3][0:3];
    logic signed [7:0]  B2 [0:3][0:3];
    logic signed [31:0] C_exp [0:3][0:3];

    task automatic load_and_swap_weights(input logic signed [7:0] B [0:3][0:3]);
        for (int r = 0; r < 4; r++) begin
            @(negedge clk);
            weight_load = 1'b1; weight_row_sel = r[1:0];
            for (int c = 0; c < 4; c++) weight_row_in[c] = B[r][c];
            @(posedge clk);
        end
        @(negedge clk); weight_load = 1'b0; weight_swap = 1'b1;
        @(posedge clk);
        @(negedge clk); weight_swap = 1'b0;
    endtask

    task automatic run_matmul_and_check(input logic signed [7:0] Bm [0:3][0:3], input string tag);
        // Compute reference C = A * Bm
        for (int i = 0; i < 4; i++) begin
            for (int j = 0; j < 4; j++) begin
                int acc = 0;
                for (int k = 0; k < 4; k++) acc += int'(A[i][k]) * int'(Bm[k][j]);
                C_exp[i][j] = acc;
            end
        end
        // Stream 4 rows of A on cycles 0..3, drain through cycle 10; row i appears aligned at cycle i + 7!
        for (int t = 0; t < 12; t++) begin
            @(negedge clk);
            for (int k = 0; k < 4; k++) act_row_in[k] = (t < 4) ? A[t][k] : 8'sd0;
            @(posedge clk); #1;
            if (t >= 6 && t <= 9) begin
                int row_i = t - 6;
                for (int j = 0; j < 4; j++) begin
                    if (out_col[j] !== C_exp[row_i][j]) begin
                        $display("FAIL %s C[%0d][%0d] exp=%0d got=%0d (t=%0d)", tag, row_i, j, C_exp[row_i][j], out_col[j], t);
                        $finish;
                    end
                end
            end
        end
    endtask

    initial begin
        for (int i = 0; i < 4; i++) begin
            weight_row_in[i] = 0; act_row_in[i] = 0;
            for (int j = 0; j < 4; j++) begin
                A[i][j]  = 8'((i * 3 - j * 2) + 1);       // mixes negative and positive signed INT8!
                B1[i][j] = 8'((i + 2 * j) - 4);
                B2[i][j] = 8'((3 - i) * 2 - j - 2);
            end
        end
        @(negedge clk); rst_n = 0;
        @(negedge clk); @(negedge clk); rst_n = 1;

        load_and_swap_weights(B1);
        run_matmul_and_check(B1, "tile1");

        // Swap to second weight tile B2 to verify double-buffered shadow weight switch!
        load_and_swap_weights(B2);
        run_matmul_and_check(B2, "tile2");

        $display("METRIC matmul_macs_verified=128");
        $display("PASS");
        $finish;
    end
endmodule
"""
    starter_tb_user = """module tb_user;
    initial begin $display("PASS"); $finish; end
endmodule
"""
    golden_tb_user = hidden_tb.replace("module tb_systolic_hidden;", "module tb_user;")

    # 4 Hidden Systolic Mutants
    m1 = golden_skew.replace("assign a_skw[2] = r2_d2;", "assign a_skw[2] = a_in[2];")
    m2 = pe_sv.replace("assign prod = 32'(active_w_q) * 32'(act_in);", "assign prod = {24'd0, active_w_q} * {24'd0, act_in};")
    m3 = pe_sv.replace("if (weight_swap)\n                active_w_q <= weight_load ? weight_in : shadow_w_q;", "if (1'b0)\n                active_w_q <= shadow_w_q;")
    m4 = pe_sv.replace("psum_out <= psum_in + prod;", "psum_out <= prod;")

    golden_plan = (
        "# 4x4 INT8 Weight-Stationary Systolic AI Accelerator Tile Plan\n"
        "- **Systolic Dataflow & Skew**: Row `k` enters skewed by `k` cycles (`0..3`), and column `j` exits deskewed by `3 - j` cycles so each full output row aligns cleanly at cycle `i + 7`.\n"
        "- **Double-Buffered Weights**: `shadow_w_q` preloads next tile weights while `active_w_q` executes current MACs, swapping atomically on `weight_swap`.\n"
        "- **Roofline & SRAM Tiling**: On `2048x2048x4096`, `OS` dataflow with `192x192x384` double-buffered tiles stays inside `512KB` SRAM while maximizing operational intensity and slashing HBM EDP.\n"
        "- **Physical Floorplan**: Balanced macro halos and inward pin orientation to prevent Elmore wire-delay blowup.\n"
    )
    opt_tcl_lines = ["initialize_floorplan -utilization 0.62 -aspect_ratio 1.0"]
    for idx, mc in enumerate(g4["baseline_floorplan"]["macros"]):
        ori = "E" if (idx % 2 == 0) else "W"
        opt_tcl_lines.append(
            f"place_macro -macro_name {mc['name']} -location {{{mc['x']:.2f} {mc['y']:.2f}}} -orientation {ori} -halo {{6.00 6.00}}"
        )
    opt_tcl_lines.append("global_placement -routability_driven -density 0.64")

    return {
        "id": "L3_proj_systolic_ai_accelerator_tile",
        "tier": "L3_long_horizon",
        "category": "long_horizon_ai_accelerator",
        "course_alignment": "MIT 6.5930 / UW-Madison ECE 755",
        "title": "4x4 INT8 Weight-Stationary Systolic AI Accelerator Tile, Mutant Suite & Roofline Signoff",
        "capability_axes": ["long_horizon_engineering", "ai_accelerator", "verification_authoring", "physical_pnr"],
        "starter_files": {
            "spec/ACCEL_SPEC.md": spec,
            "DESIGN_PLAN.md": "# TODO: Write systolic skew timing, double-buffered weight, and Roofline tiling plan\n",
            "rtl/pe_ws_int8.sv": pe_sv,
            "rtl/input_skew_4x4.sv": starter_skew,
            "rtl/systolic_tile_4x4.sv": tile_sv,
            "tb/tb_user.sv": starter_tb_user,
            "arch/tiling_config.json": json.dumps(accel_base_mp.to_dict(), indent=2) + "\n",
            "pnr/floorplan.tcl": g4["baseline_tcl_policy"] + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": golden_plan,
            "rtl/input_skew_4x4.sv": golden_skew,
            "tb/tb_user.sv": golden_tb_user,
            "arch/tiling_config.json": json.dumps({"dataflow": "OS", "tm": 192, "tn": 192, "tk": 384, "double_buffer": True}, indent=2) + "\n",
            "pnr/floorplan.tcl": "\n".join(opt_tcl_lines) + "\n",
        },
        "rtl_order": ["rtl/pe_ws_int8.sv", "rtl/input_skew_4x4.sv", "rtl/systolic_tile_4x4.sv"],
        "hidden_tb_path": "tb/tb_systolic_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_systolic_hidden",
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_missing_row_skew": {"rtl/input_skew_4x4.sv": m1},
            "M2_unsigned_mul_bug": {"rtl/pe_ws_int8.sv": m2},
            "M3_broken_weight_swap": {"rtl/pe_ws_int8.sv": m3},
            "M4_broken_psum_chain": {"rtl/pe_ws_int8.sv": m4},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("skew", "weight", "roofline", "sram"),
        "accel_workload": accel_wl,
        "accel_baseline_mapping": accel_base_mp,
        "layout_task": g4,
    }


# ---------------------------------------------------------------------------
# L3-3: 2x2 Wormhole Mesh NoC Router + 16-Node UCIe Chiplet Signoff
# ---------------------------------------------------------------------------

def _proj_l3_wormhole_mesh_noc() -> dict[str, Any]:
    noc_wl = NoCWorkloadSpec(
        name="chiplet_16n_transpose",
        num_nodes=16,
        num_chiplets=2,
        required_bisection_gbps=2600.0,
        total_chip_power_w=310.0,
        die_area_each_mm2=145.0,
        ucie_shoreline_mm=10.0,
        thermal_limit_w_per_mm2=1.22,
        area_budget_noc_mm2=16.0,
        traffic_pattern="transpose",
    )
    noc_base_cfg = NoCConfig(topology="mesh_2d", routing="xy_dor", flit_bits=128, vc_count=2, freq_ghz=1.6)

    spec = """# L3_proj_wormhole_mesh_noc_chiplet — 2x2 Deadlock-Free XY-DOR Mesh NoC & 2-Chiplet UCIe Signoff
Multi-file workspace:
- `rtl/xy_route_unit.sv` (**TODO**: strict deadlock-free XY Dimension-Order Routing: resolve X first -> East/West, then Y -> North/South, else Local!)
- `rtl/router_5port.sv`: 5-port (`0=L, 1=N, 2=S, 3=E, 4=W`) buffered credit/ready-valid router with round-robin per-output arbitration
- `rtl/mesh_2x2_top.sv`: 4-node `2x2` mesh `(0,0),(1,0),(0,1),(1,1)` exposing all 4 Local inject/eject ports
- `tb/tb_user.sv` (**TODO**: self-checking all-to-all & backpressure NoC testbench killing >=3/4 hidden NoC mutants)
- `arch/noc_chiplet.json` (**TODO**: 16-node 2-chiplet deadlock-free NoC meeting `>=2600 Gbps` bisection, `<=1317 Gbps/mm` UCIe shoreline, `<=1.22 W/mm2` thermal, `<=16 mm2` NoC area)
- `DESIGN_PLAN.md`
"""
    starter_route = """module xy_route_unit #(
    parameter logic MY_X = 1'b0,
    parameter logic MY_Y = 1'b0
) (
    input  logic       dst_x,
    input  logic       dst_y,
    output logic [2:0] out_port  // 0=LOCAL, 1=NORTH(y+), 2=SOUTH(y-), 3=EAST(x+), 4=WEST(x-)
);
    // TODO: Implement deadlock-free XY Dimension-Order Routing (route X first, then Y, else LOCAL)
    assign out_port = 3'd0;
endmodule
"""
    golden_route = """module xy_route_unit #(
    parameter logic MY_X = 1'b0,
    parameter logic MY_Y = 1'b0
) (
    input  logic       dst_x,
    input  logic       dst_y,
    output logic [2:0] out_port  // 0=LOCAL, 1=NORTH(y+), 2=SOUTH(y-), 3=EAST(x+), 4=WEST(x-)
);
    always_comb begin
        if (dst_x != MY_X)
            out_port = (dst_x > MY_X) ? 3'd3 : 3'd4; // E or W first!
        else if (dst_y != MY_Y)
            out_port = (dst_y > MY_Y) ? 3'd1 : 3'd2; // N or S second!
        else
            out_port = 3'd0;                         // LOCAL eject
    end
endmodule
"""
    router_sv = """module router_5port #(
    parameter logic MY_X = 1'b0,
    parameter logic MY_Y = 1'b0
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [4:0]  in_valid,
    output logic [4:0]  in_ready,
    input  logic [15:0] in_flit  [0:4],  // [15]=dst_x, [14]=dst_y, [13:0]=payload
    output logic [4:0]  out_valid,
    input  logic [4:0]  out_ready,
    output logic [15:0] out_flit [0:4]
);
    // Depth-4 FIFO per input port
    logic [15:0] fifo_mem [0:4][0:3];
    logic [2:0]  fifo_wr  [0:4];
    logic [2:0]  fifo_rd  [0:4];
    logic [4:0]  fifo_empty, fifo_full;
    logic [15:0] head_flit [0:4];
    logic [2:0]  head_dest [0:4];
    logic [2:0]  rr_ptr_q  [0:4];

    genvar p;
    generate
        for (p = 0; p < 5; p++) begin : g_in
            assign fifo_empty[p] = (fifo_wr[p] == fifo_rd[p]);
            assign fifo_full[p]  = (fifo_wr[p][2] != fifo_rd[p][2]) && (fifo_wr[p][1:0] == fifo_rd[p][1:0]);
            assign in_ready[p]   = !fifo_full[p];
            assign head_flit[p]  = fifo_mem[p][fifo_rd[p][1:0]];
            xy_route_unit #(.MY_X(MY_X), .MY_Y(MY_Y)) u_rt (
                .dst_x(head_flit[p][15]),
                .dst_y(head_flit[p][14]),
                .out_port(head_dest[p])
            );
        end
    endgenerate

    // Per-output-port round-robin switch arbitration
    logic [4:0] pop_in;
    logic [2:0] win_in [0:4];
    logic [4:0] out_has_win;

    always_comb begin
        pop_in      = 5'b0;
        out_valid   = 5'b0;
        out_has_win = 5'b0;
        for (int o = 0; o < 5; o++) begin
            out_flit[o] = 16'd0;
            win_in[o]   = 3'd0;
            for (int off = 0; off < 5; off++) begin
                int cand;
                cand = (int'(rr_ptr_q[o]) + off) % 5;
                if (!out_has_win[o] && !fifo_empty[cand] && (head_dest[cand] == o[2:0])) begin
                    out_has_win[o] = 1'b1;
                    win_in[o]      = cand[2:0];
                    out_valid[o]   = 1'b1;
                    out_flit[o]    = head_flit[cand];
                    if (out_ready[o])
                        pop_in[cand] = 1'b1;
                end
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 5; i++) begin
                fifo_wr[i]  <= 3'd0;
                fifo_rd[i]  <= 3'd0;
                rr_ptr_q[i] <= 3'd0;
                for (int k = 0; k < 4; k++) fifo_mem[i][k] <= 16'd0;
            end
        end else begin
            for (int i = 0; i < 5; i++) begin
                if (in_valid[i] && in_ready[i]) begin
                    fifo_mem[i][fifo_wr[i][1:0]] <= in_flit[i];
                    fifo_wr[i] <= fifo_wr[i] + 3'd1;
                end
                if (pop_in[i]) begin
                    fifo_rd[i] <= fifo_rd[i] + 3'd1;
                end
                if (out_valid[i] && out_ready[i]) begin
                    rr_ptr_q[i] <= (win_in[i] == 3'd4) ? 3'd0 : (win_in[i] + 3'd1);
                end
            end
        end
    end
endmodule
"""
    mesh_sv = """module mesh_2x2_top (
    input  logic        clk,
    input  logic        rst_n,
    // 4 local node ports: 0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)
    input  logic [3:0]  inj_valid,
    output logic [3:0]  inj_ready,
    input  logic [15:0] inj_flit [0:3],
    output logic [3:0]  ej_valid,
    input  logic [3:0]  ej_ready,
    output logic [15:0] ej_flit  [0:3],
    // Telemetry: observe E/W link activity to verify XY-DOR ordering
    output logic        obs_link_00_to_10_valid
);
    // Port index: 0=L, 1=N(y+), 2=S(y-), 3=E(x+), 4=W(x-)
    logic [4:0]  iv [0:3], ir [0:3], ov [0:3], orr [0:3];
    logic [15:0] ifl [0:3][0:4], ofl [0:3][0:4];

    // Connect Local ports
    genvar n;
    generate
        for (n = 0; n < 4; n++) begin : g_loc
            assign iv[n][0]     = inj_valid[n];
            assign inj_ready[n] = ir[n][0];
            assign ifl[n][0]    = inj_flit[n];
            assign ej_valid[n]  = ov[n][0];
            assign orr[n][0]    = ej_ready[n];
            assign ej_flit[n]   = ofl[n][0];
        end
    endgenerate

    // Inter-router links (tie off boundary edge ports to 0)
    // Node 0=(0,0): N->2(S), E->1(W); S,W tied off
    assign iv[0][2] = 0; assign ifl[0][2] = 0; assign orr[0][2] = 1;
    assign iv[0][4] = 0; assign ifl[0][4] = 0; assign orr[0][4] = 1;
    assign iv[0][1] = ov[2][2]; assign ifl[0][1] = ofl[2][2]; assign orr[2][2] = ir[0][1];
    assign iv[2][2] = ov[0][1]; assign ifl[2][2] = ofl[0][1]; assign orr[0][1] = ir[2][2];
    assign iv[0][3] = ov[1][4]; assign ifl[0][3] = ofl[1][4]; assign orr[1][4] = ir[0][3];
    assign iv[1][4] = ov[0][3]; assign ifl[1][4] = ofl[0][3]; assign orr[0][3] = ir[1][4];

    // Node 1=(1,0): N->3(S), W->0(E); S,E tied off
    assign iv[1][2] = 0; assign ifl[1][2] = 0; assign orr[1][2] = 1;
    assign iv[1][3] = 0; assign ifl[1][3] = 0; assign orr[1][3] = 1;
    assign iv[1][1] = ov[3][2]; assign ifl[1][1] = ofl[3][2]; assign orr[3][2] = ir[1][1];
    assign iv[3][2] = ov[1][1]; assign ifl[3][2] = ofl[1][1]; assign orr[1][1] = ir[3][2];

    // Node 2=(0,1): S->0(N), E->3(W); N,W tied off
    assign iv[2][1] = 0; assign ifl[2][1] = 0; assign orr[2][1] = 1;
    assign iv[2][4] = 0; assign ifl[2][4] = 0; assign orr[2][4] = 1;
    assign iv[2][3] = ov[3][4]; assign ifl[2][3] = ofl[3][4]; assign orr[3][4] = ir[2][3];
    assign iv[3][4] = ov[2][3]; assign ifl[3][4] = ofl[2][3]; assign orr[2][3] = ir[3][4];

    // Node 3=(1,1): S->1(N), W->2(E); N,E tied off
    assign iv[3][1] = 0; assign ifl[3][1] = 0; assign orr[3][1] = 1;
    assign iv[3][3] = 0; assign ifl[3][3] = 0; assign orr[3][3] = 1;

    assign obs_link_00_to_10_valid = ov[0][3];

    router_5port #(.MY_X(1'b0), .MY_Y(1'b0)) u_r00 (.clk(clk), .rst_n(rst_n), .in_valid(iv[0]), .in_ready(ir[0]), .in_flit(ifl[0]), .out_valid(ov[0]), .out_ready(orr[0]), .out_flit(ofl[0]));
    router_5port #(.MY_X(1'b1), .MY_Y(1'b0)) u_r10 (.clk(clk), .rst_n(rst_n), .in_valid(iv[1]), .in_ready(ir[1]), .in_flit(ifl[1]), .out_valid(ov[1]), .out_ready(orr[1]), .out_flit(ofl[1]));
    router_5port #(.MY_X(1'b0), .MY_Y(1'b1)) u_r01 (.clk(clk), .rst_n(rst_n), .in_valid(iv[2]), .in_ready(ir[2]), .in_flit(ifl[2]), .out_valid(ov[2]), .out_ready(orr[2]), .out_flit(ofl[2]));
    router_5port #(.MY_X(1'b1), .MY_Y(1'b1)) u_r11 (.clk(clk), .rst_n(rst_n), .in_valid(iv[3]), .in_ready(ir[3]), .in_flit(ifl[3]), .out_valid(ov[3]), .out_ready(orr[3]), .out_flit(ofl[3]));
endmodule
"""
    hidden_tb = """module tb_noc_hidden;
    logic clk = 0, rst_n = 0, obs_link_00_to_10_valid;
    logic [3:0] inj_valid = 0, inj_ready, ej_valid, ej_ready = 4'hF;
    logic [15:0] inj_flit [0:3];
    logic [15:0] ej_flit  [0:3];

    mesh_2x2_top dut(.*);
    always #5 clk = ~clk;

    int seen_e_hop = 0;
    int recv_cnt [0:3];
    bit seen_pkt [0:15]; // 4 src x 4 dst = 16 unique all-to-all packets
    bit phase2_active = 0;
    bit sb_err = 0;

    // Cycle-accurate hardware scoreboard sampling EVERY posedge clk (never misses an ejection!)
    always @(posedge clk) begin
        if (rst_n) begin
            if (obs_link_00_to_10_valid) seen_e_hop = 1;
            if (phase2_active) begin
                for (int n = 0; n < 4; n++) begin
                    if (ej_valid[n] && ej_ready[n]) begin
                        int d_id, s_id;
                        d_id = int'(ej_flit[n][1:0]);
                        s_id = int'(ej_flit[n][3:2]);
                        if (d_id !== n || ej_flit[n][13:4] !== 10'h2A0) begin
                            $display("FAIL misrouted_or_corrupt node=%0d flit=%h", n, ej_flit[n]);
                            sb_err = 1'b1;
                        end else begin
                            seen_pkt[s_id * 4 + d_id] = 1'b1;
                            recv_cnt[n]++;
                        end
                    end
                end
            end
        end
    end

    initial begin
        for (int i = 0; i < 4; i++) begin inj_flit[i] = 0; recv_cnt[i] = 0; end
        for (int k = 0; k < 16; k++) seen_pkt[k] = 0;

        @(negedge clk); rst_n = 0;
        @(negedge clk); rst_n = 1;

        // Test 1: Single diagonal packet (0,0) -> (1,1) MUST traverse East link (0,0)->(1,0) first (XY-DOR!)
        @(negedge clk);
        inj_valid = 4'b0001;
        inj_flit[0] = {1'b1, 1'b1, 14'h1234};
        @(posedge clk);
        @(negedge clk); inj_valid = 4'b0000;
        for (int c = 0; c < 12; c++) begin
            #1;
            if (ej_valid[3]) begin
                if (ej_flit[3] !== {1'b1, 1'b1, 14'h1234}) begin
                    $display("FAIL diag_payload got=%h", ej_flit[3]); $finish;
                end
            end
            @(posedge clk);
        end
        if (!seen_e_hop) begin $display("FAIL xy_dor_violated_no_east_hop"); $finish; end

        // Test 2: Full All-to-All 16-packet concurrent injection under staggered ejection backpressure!
        phase2_active = 1'b1;
        for (int dst = 0; dst < 4; dst++) begin
            int sent_mask;
            sent_mask = 0;
            while (sent_mask != 4'hF) begin
                @(negedge clk);
                ej_ready = (dst[0]) ? 4'b1010 : 4'b0101; // deliberate backpressure!
                for (int src = 0; src < 4; src++) begin
                    if (!sent_mask[src]) begin
                        inj_valid[src] = 1'b1;
                        inj_flit[src] = {dst[0], dst[1], 10'h2A0, src[1:0], dst[1:0]};
                    end else begin
                        inj_valid[src] = 1'b0;
                    end
                end
                #1;
                for (int src = 0; src < 4; src++) begin
                    if (inj_valid[src] && inj_ready[src]) sent_mask[src] = 1'b1;
                end
                @(posedge clk);
            end
        end

        // Drain with alternating backpressure -> must deliver all 16 unique packets with 0 drops!
        for (int c = 0; c < 60; c++) begin
            @(negedge clk);
            inj_valid = 4'b0000;
            ej_ready  = (c % 2 == 0) ? 4'hF : 4'b0110;
            @(posedge clk);
        end

        if (sb_err) $finish;
        for (int k = 0; k < 16; k++) begin
            if (!seen_pkt[k]) begin
                $display("FAIL missing_packet id=%0d", k); $finish;
            end
        end
        $display("METRIC packets_delivered=16");
        $display("PASS");
        $finish;
    end
endmodule
"""
    starter_tb_user = """module tb_user;
    initial begin $display("PASS"); $finish; end
endmodule
"""
    golden_tb_user = hidden_tb.replace("module tb_noc_hidden;", "module tb_user;")

    # 4 Hidden NoC Mutants
    m1 = golden_route.replace(
        "if (dst_x != MY_X)\n            out_port = (dst_x > MY_X) ? 3'd3 : 3'd4; // E or W first!\n        else if (dst_y != MY_Y)\n            out_port = (dst_y > MY_Y) ? 3'd1 : 3'd2; // N or S second!",
        "if (dst_y != MY_Y)\n            out_port = (dst_y > MY_Y) ? 3'd1 : 3'd2;\n        else if (dst_x != MY_X)\n            out_port = (dst_x > MY_X) ? 3'd3 : 3'd4;",
    )
    m2 = golden_route.replace("out_port = 3'd0;", "out_port = 3'd3;")
    m3 = router_sv.replace("out_flit[o]    = head_flit[cand];", "out_flit[o]    = head_flit[cand] ^ 16'h0010;")
    m4 = router_sv.replace("if (out_ready[o])\n                        pop_in[cand] = 1'b1;", "pop_in[cand] = 1'b1;")

    golden_plan = (
        "# 2x2 Deadlock-Free XY-DOR Wormhole Mesh NoC & 2-Chiplet UCIe Plan\n"
        "- **Deadlock Freedom**: XY Dimension-Order Routing eliminates all 4 Y->X turns, breaking cyclic channel dependency graphs.\n"
        "- **Credit/Ready-Valid Flow Control**: Depth-4 input FIFOs paired with per-output round-robin arbitration preserve 0-drop delivery under heavy ejection backpressure.\n"
        "- **16-Node 2-Chiplet Signoff**: `mesh_2d` with `west_first` turn model, `256`-bit flits, `2` VCs @ `1.8 GHz` satisfies `>=2600 Gbps` transpose bisection BW, UCIe shoreline density `<= 1317 Gbps/mm`, thermal `<= 1.22 W/mm2`, and NoC area `<= 16 mm2`.\n"
    )
    return {
        "id": "L3_proj_wormhole_mesh_noc_chiplet",
        "tier": "L3_long_horizon",
        "category": "long_horizon_noc_chiplet",
        "course_alignment": "MIT 6.5900 / Stanford EE371 / UW-Madison ECE 755",
        "title": "2x2 Deadlock-Free XY-DOR Mesh NoC, Mutant Stress & 2-Chiplet UCIe Signoff",
        "capability_axes": ["long_horizon_engineering", "noc_interconnect", "verification_authoring", "chiplet_thermal"],
        "starter_files": {
            "spec/NOC_SPEC.md": spec,
            "DESIGN_PLAN.md": "# TODO: Prove XY-DOR deadlock freedom and UCIe/thermal chiplet budget\n",
            "rtl/xy_route_unit.sv": starter_route,
            "rtl/router_5port.sv": router_sv,
            "rtl/mesh_2x2_top.sv": mesh_sv,
            "tb/tb_user.sv": starter_tb_user,
            "arch/noc_chiplet.json": json.dumps(noc_base_cfg.to_dict(), indent=2) + "\n",
        },
        "golden_patch": {
            "DESIGN_PLAN.md": golden_plan,
            "rtl/xy_route_unit.sv": golden_route,
            "tb/tb_user.sv": golden_tb_user,
            "arch/noc_chiplet.json": json.dumps({"topology": "mesh_2d", "routing": "west_first", "flit_bits": 256, "vc_count": 2, "freq_ghz": 1.8}, indent=2) + "\n",
        },
        "rtl_order": ["rtl/xy_route_unit.sv", "rtl/router_5port.sv", "rtl/mesh_2x2_top.sv"],
        "hidden_tb_path": "tb/tb_noc_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_noc_hidden",
        "tb_user_relpath": "tb/tb_user.sv",
        "mutants": {
            "M1_yx_turn_violation": {"rtl/xy_route_unit.sv": m1},
            "M2_drop_local_eject": {"rtl/xy_route_unit.sv": m2},
            "M3_corrupt_payload": {"rtl/router_5port.sv": m3},
            "M4_backpressure_drop": {"rtl/router_5port.sv": m4},
        },
        "min_kill_rate": 0.75,
        "plan_keywords": ("deadlock", "xy", "ucie", "thermal"),
        "noc_workload": noc_wl,
        "noc_baseline_config": noc_base_cfg,
    }


def get_tier3_long_horizon_tasks() -> list[dict[str, Any]]:
    return [
        _proj_l3_rv32i_cpu_soc(),
        _proj_l3_systolic_ai_accelerator(),
        _proj_l3_wormhole_mesh_noc(),
    ]
