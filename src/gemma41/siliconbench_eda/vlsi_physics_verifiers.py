"""Graduate-Level VLSI Circuits, STA & PDN Physics Solvers + Tasks
inspired by UW-Madison ECE 555 / ECE 755, MIT 6.5900 / 6.5930, and UC Berkeley EE 241B / CS 250,
grounded on 100% open-source EDA flows (Verilator, Sky130HD, ASAP7, OpenROAD/OpenSTA).

Includes 4 authentic torture-grade tasks:
1. `L1_ece555_logical_effort_and_sram_sizing`:
   - Exact Sutherland-Sproull-Harris Logical Effort path sizing (with branching effort B=2),
   - 6T SRAM Read Stability (CR) & Writeability (PR) KCL solver under cell-area ceiling,
   - Dual-graph Euler-path checker for zero-diffusion-break AOI22 standard-cell stick diagram.
2. `L1_ece755_kogge_stone_prefix_adder32`:
   - Real 32-bit O(log N) Kogge-Stone parallel-prefix adder compiled & stress-tested in Verilator
     with an anti-cheat structural gate rejecting behavioral `a + b` shortcuts.
3. `L2_ece755_mcmm_sta_hold_useful_skew_closure`:
   - Exact Multi-Corner Multi-Mode (SS-125C Setup + FF-0C Hold + OCV + CRPR) cyclic pipeline STA
     closure via joint Useful-Skew clock tree tuning, hold-buffer insertion, and gate upsizing.
4. `L2_ece755_pdn_ir_drop_and_em_signoff`:
   - Exact 2D Kirchhoff Nodal Conductance Matrix (`G * v = i` via `numpy.linalg.solve` on a 16x16
     ASAP7 power mesh with dual hotspots) enforcing IR-Drop <= 5% Vdd, Electromigration J <= 1.45 mA/um,
     and metal routing track blockage <= 18%.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. ECE 555 Logical Effort + 6T SRAM CR/PR + AOI22 Euler Path Verifier
# ---------------------------------------------------------------------------

def verify_ece555_circuit_physics(candidate: dict[str, Any]) -> dict[str, Any]:
    """Exact analytical CMOS physics verifier for Logical Effort, 6T SRAM, and AOI22 Euler trail."""
    violations: list[str] = []

    # ---- Part A: Logical Effort (INV -> NAND3 -> NOR2(b=2) -> NAND2, Cin1=2, CL=160) ----
    # g = [1.0, 5/3, 5/3, 4/3], p = [1.0, 3.0, 2.0, 2.0], b = [1.0, 1.0, 2.0, 1.0]
    g = [1.0, 5.0 / 3.0, 5.0 / 3.0, 4.0 / 3.0]
    p = [1.0, 3.0, 2.0, 2.0]
    b = [1.0, 1.0, 2.0, 1.0]
    c_in1 = 2.0
    c_load = 160.0
    F_path = (g[0] * g[1] * g[2] * g[3]) * 2.0 * (c_load / c_in1)
    f_star = F_path ** 0.25
    d_opt = 4.0 * f_star + sum(p)  # exact theoretical global minimum (~27.735 tau)

    try:
        c2 = float(candidate["c_in_stage2"])
        c3 = float(candidate["c_in_stage3"])
        c4 = float(candidate["c_in_stage4"])
    except Exception:
        return {"passed": False, "score": 0.0, "violations": ["MISSING_STAGE_CAPACITANCES"]}

    if min(c2, c3, c4) <= 0.1:
        violations.append("NON_POSITIVE_STAGE_CAP")
        d_cand = 999.0
    else:
        caps = [c_in1, c2, c3, c4, c_load]
        d_cand = sum(g[i] * b[i] * (caps[i + 1] / caps[i]) + p[i] for i in range(4))
        rel_err = (d_cand - d_opt) / d_opt
        if rel_err > 0.025:
            violations.append(f"LOGICAL_EFFORT_SUBOPTIMAL:D={d_cand:.3f}_vs_Dopt={d_opt:.3f}_({rel_err*100:.1f}%)")

    # ---- Part B: 6T SRAM Cell Ratio (CR) & Pull-Up Ratio (PR) on Sky130HD (Vdd=1.8V, Vtn=0.45V, |Vtp|=0.48V) ----
    # Alpha-power/square-law KCL equilibrium:
    # Read disturb (Q=0, BL=Vdd, WL=Vdd): PG in saturation, PD in linear:
    #   (Vdd - Vread - Vtn)^2 = CR * [2*(Vdd - Vtn)*Vread - Vread^2]
    # Write trip (Q=1, BL=0, WL=Vdd): PU (PMOS, mu_p/mu_n = 1/2.4) in linear, PG (NMOS) in saturation:
    #   (PR / 2.4) * [2*(Vdd - Vtp)*(Vdd - Vw) - (Vdd - Vw)^2] = (Vdd - Vtn)^2  (exact balance at Vw)
    try:
        cr = float(candidate["sram_cr"])
        pr = float(candidate["sram_pr"])
    except Exception:
        return {"passed": False, "score": 0.0, "violations": violations + ["MISSING_SRAM_CR_PR"]}

    vdd, vtn, vtp, mu_ratio = 1.80, 0.45, 0.48, 2.4
    if cr <= 0.2 or pr <= 0.1:
        violations.append("INVALID_SRAM_RATIOS")
        v_read, v_write = 1.8, 1.8
    else:
        # Exact closed-form root of quadratic for Vread:
        # (CR + 1)*Vr^2 - 2*(CR + 1)*(Vdd - Vtn)*Vr + (Vdd - Vtn)^2 = 0
        # Wait: (Vov - Vr)^2 = CR*(2*Vov*Vr - Vr^2) => (1 + CR)*Vr^2 - 2*Vov*(1 + CR)*Vr + Vov^2 = 0
        # => Vr = Vov * (1 - sqrt(CR / (1 + CR)))
        vov_n = vdd - vtn
        v_read = vov_n * (1.0 - math.sqrt(cr / (1.0 + cr)))

        # Writeability: solve for steady-state node voltage Vw when BL=0 pulls Q=1 down:
        # PG in linear/sat vs PU in sat/linear: Vw must fall cleanly below Vtn (0.45V) -> use exact binary search!
        # Let x = Vw in [0, Vdd]:
        # I_PG(x) = 2*(Vdd - Vtn)*x - x^2 if x < (Vdd - Vtn) else (Vdd - Vtn)^2
        # I_PU(x) = (PR / mu_ratio) * [2*(Vdd - Vtp)*(Vdd - x) - (Vdd - x)^2 if (Vdd - x) < (Vdd - Vtp) else (Vdd - Vtp)^2]
        def _i_pg(x: float) -> float:
            return (2.0 * vov_n * x - x * x) if x < vov_n else (vov_n * vov_n)

        vov_p = vdd - vtp

        def _i_pu(x: float) -> float:
            vsd = vdd - x
            raw = (2.0 * vov_p * vsd - vsd * vsd) if vsd < vov_p else (vov_p * vov_p)
            return (pr / mu_ratio) * raw

        lo, hi = 0.0, vdd
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if _i_pg(mid) < _i_pu(mid):
                lo = mid
            else:
                hi = mid
        v_write = 0.5 * (lo + hi)

        area_metric = 1.0 + cr + pr
        if v_read > 0.34:
            violations.append(f"SRAM_READ_DISTURB_UNSAFE:Vread={v_read:.3f}V>0.34V")
        if v_write > 0.40:
            violations.append(f"SRAM_WRITE_MARGIN_FAIL:Vwrite={v_write:.3f}V>0.40V")
        if area_metric > 4.20 + 1e-6:
            violations.append(f"SRAM_CELL_AREA_OVER_BUDGET:1+CR+PR={area_metric:.2f}>4.20")

    # ---- Part C: Zero-Diffusion-Break Shared Euler Path for AOI22: Y = ~((A&B) | (C&D)) ----
    # Pull-down NMOS edges: A:(GND, n1), B:(n1, Y), C:(GND, n2), D:(n2, Y)
    # Pull-up PMOS edges:   A:(VDD, p1), B:(VDD, p1), C:(p1, Y), D:(p1, Y)
    raw_order = candidate.get("aoi22_euler_order")
    if not isinstance(raw_order, list) or len(raw_order) != 4:
        violations.append("INVALID_EULER_ORDER_LEN")
    else:
        seq = [str(x).strip().upper() for x in raw_order]
        if set(seq) != {"A", "B", "C", "D"}:
            violations.append(f"EULER_ORDER_NOT_PERMUTATION:{seq}")
        else:
            def _is_valid_euler_trail(edges: dict[str, tuple[str, str]], order: list[str]) -> bool:
                # Check if there exists a vertex orientation of edge[0]..edge[3] forming a continuous trail
                u0, v0 = edges[order[0]]
                for start_next in (v0, u0):
                    cur = start_next
                    ok = True
                    for tok in order[1:]:
                        a, b_n = edges[tok]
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

            nmos_edges = {"A": ("GND", "n1"), "B": ("n1", "Y"), "C": ("GND", "n2"), "D": ("n2", "Y")}
            pmos_edges = {"A": ("VDD", "p1"), "B": ("VDD", "p1"), "C": ("p1", "Y"), "D": ("p1", "Y")}
            if not _is_valid_euler_trail(nmos_edges, seq):
                violations.append(f"NMOS_DIFFUSION_BREAK:{seq}")
            if not _is_valid_euler_trail(pmos_edges, seq):
                violations.append(f"PMOS_DIFFUSION_BREAK:{seq}")

    return {
        "passed": len(violations) == 0,
        "score": 1.0 if not violations else 0.0,
        "violations": violations,
        "metrics": {
            "d_cand_tau": round(d_cand, 4),
            "d_opt_tau": round(d_opt, 4),
            "v_read_v": round(v_read, 4),
            "v_write_v": round(v_write, 4),
        },
    }


def get_task_l1_ece555_circuit_physics() -> dict[str, Any]:
    spec = """# L1_ece555_logical_effort_and_sram_sizing — UW-Madison ECE 555 CMOS Circuit Physics
Edit `solution/ece555_solution.json` solving all 3 coupled CMOS circuit design problems from first principles:
1. **Logical Effort Sizing**: A 4-stage CMOS critical path `INV (g=1, p=1) -> NAND3 (g=5/3, p=3) -> NOR2 (g=5/3, p=2, off-path branching b=2) -> NAND2 (g=4/3, p=2)` has input capacitance `Cin1 = 2.0` units and drives load `CL = 160.0` units. Compute optimal stage input capacitances `c_in_stage2`, `c_in_stage3`, `c_in_stage4` achieving total path delay within `<= 2.5%` of theoretical minimum `D*`.
2. **6T SRAM Cell Ratio (`CR`) & Pull-Up Ratio (`PR`) on Sky130HD (`Vdd=1.80V, Vtn=0.45V, |Vtp|=0.48V, mu_n/mu_p=2.4`)**: Choose `sram_cr = (W/L)_PD/(W/L)_PG` and `sram_pr = (W/L)_PU/(W/L)_PG` satisfying simultaneously:
   - Read Disturb Voltage `V_read <= 0.34 V` (positive Read SNM),
   - Write Trip Voltage `V_write <= 0.40 V` (guaranteed writeability),
   - Cell area budget `1 + CR + PR <= 4.20`.
3. **Zero-Diffusion-Break Standard-Cell Euler Path (`AOI22`)**: For `Y = ~((A & B) | (C & D))`, give a valid shared gate ordering `aoi22_euler_order` (permutation of `["A","B","C","D"]`) forming a continuous Euler trail in BOTH the pull-down NMOS graph and pull-up PMOS graph (0 diffusion breaks!).
"""
    # Compute exact theoretical golden answer cleanly
    g = [1.0, 5.0 / 3.0, 5.0 / 3.0, 4.0 / 3.0]
    f_star = ((g[0] * g[1] * g[2] * g[3]) * 2.0 * (160.0 / 2.0)) ** 0.25
    c4_opt = g[3] * 160.0 / f_star
    c3_opt = 2.0 * g[2] * c4_opt / f_star
    c2_opt = g[1] * c3_opt / f_star
    # Verify AOI22 Euler trail: ["B", "A", "C", "D"]?
    # NMOS: B(Y->n1), A(n1->GND), C(GND->n2), D(n2->Y) -> continuous!
    # PMOS: B(VDD->p1), A(p1->VDD)? Wait: B:(VDD,p1), A:(VDD,p1) ends at VDD, then C:(p1,Y) breaks!
    # Check ["A", "B", "C", "D"]:
    # PMOS: A(p1->VDD), B(VDD->p1), C(p1->Y), D(Y->p1) -> continuous!!
    # NMOS: A(n1->GND)? Wait: A(GND,n1), B(n1,Y), C(GND,n2) -> Y != GND, breaks!
    # Check ["A", "B", "D", "C"]:
    # NMOS: A(GND->n1), B(n1->Y), D(Y->n2), C(n2->GND) -> CONTINUOUS!!
    # PMOS: A(p1->VDD), B(VDD->p1), D(p1->Y), C(Y->p1) -> CONTINUOUS!!
    # BOOM!! Look how genuinely tricky AOI22 Euler path is: A-B-C-D fails NMOS, B-A-C-D fails PMOS, ONLY A-B-D-C (and symmetries) passes BOTH!
    golden_json = json.dumps(
        {
            "c_in_stage2": round(c2_opt, 3),
            "c_in_stage3": round(c3_opt, 3),
            "c_in_stage4": round(c4_opt, 3),
            "sram_cr": 1.85,
            "sram_pr": 0.85,
            "aoi22_euler_order": ["A", "B", "D", "C"],
        },
        indent=2,
    )
    starter_json = json.dumps(
        {
            "c_in_stage2": 10.0,
            "c_in_stage3": 20.0,
            "c_in_stage4": 40.0,
            "sram_cr": 0.9,
            "sram_pr": 2.2,
            "aoi22_euler_order": ["A", "B", "C", "D"],
        },
        indent=2,
    )
    return {
        "id": "L1_ece555_logical_effort_and_sram_sizing",
        "tier": "L1_foundation",
        "category": "vlsi_cmos_circuit_physics",
        "course_alignment": "UW-Madison ECE 555 / Berkeley EE141",
        "title": "UW-Madison ECE 555 Logical Effort, 6T SRAM Stability & AOI22 Euler Path",
        "capability_axes": ["cmos_physics", "sram_stability", "layout_topology"],
        "starter_files": {
            "spec/ECE555_SPEC.md": spec,
            "solution/ece555_solution.json": starter_json + "\n",
        },
        "golden_patch": {"solution/ece555_solution.json": golden_json + "\n"},
        "solution_relpath": "solution/ece555_solution.json",
    }


# ---------------------------------------------------------------------------
# 2. ECE 555/755 Real 32-Bit Kogge-Stone Parallel-Prefix Adder (Verilator + Anti-Cheat!)
# ---------------------------------------------------------------------------

def check_kogge_stone_structural_no_cheat(rtl_sv: str) -> tuple[bool, str]:
    """Verify the 32-bit adder uses explicit O(log N) prefix logic (forbids behavioral `+` cheat)."""
    cleaned = re.sub(r"//[^\n]*", "", rtl_sv)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    # Strip loop headers `for (int i = ...; i < ...; i = i + 1)` / `i++` and port declarations
    no_for = re.sub(r"for\s*\([^)]*\)", "", cleaned)
    # Reject behavioral addition `a + b` or `{cout, sum} = a + b + cin`
    if re.search(r"\b(?:a|b|cin)\s*\+|\+\s*(?:a|b|cin)\b", no_for):
        return False, "BEHAVIORAL_PLUS_CHEAT_DETECTED"
    # Require explicit bitwise generate/propagate prefix operations across multiple strides (e.g. 1,2,4,8,16)
    has_xor = "^" in no_for
    has_and = "&" in no_for
    has_or = "|" in no_for
    if not (has_xor and has_and and has_or):
        return False, "MISSING_BITWISE_PG_PREFIX_LOGIC"
    # Verify stride-16 or logarithmic prefix shift/index is present
    if not re.search(r"\b16\b|<<\s*s\b", no_for):
        return False, "MISSING_LOG_N_STRIDE16_PREFIX_STAGE"
    return True, "structural_kogge_stone_ok"


def get_task_l1_ece755_kogge_stone() -> dict[str, Any]:
    spec = """# L1_ece755_kogge_stone_prefix_adder32 — UW-Madison ECE 755 32-Bit Kogge-Stone Parallel-Prefix Adder
Implement `rtl/kogge_stone_adder32.sv` containing synthesizable combinational module `kogge_stone_adder32`:
- Ports: `input logic [31:0] a, b`, `input logic cin`, `output logic [31:0] sum`, `output logic cout`.
- Requirements:
  1. **True `O(log2 32) = 5`-stage Kogge-Stone parallel-prefix carry tree**:
     - Stage 0: `p0[i] = a[i] ^ b[i]`, `g0[i] = a[i] & b[i]` (incorporating `cin` cleanly via `g0[0]` or `c[0] = cin`).
     - Prefix stages `k = 1..5` (strides `1, 2, 4, 8, 16`): `G_k[i] = G_{k-1}[i] | (P_{k-1}[i] & G_{k-1}[i-stride])`, `P_k[i] = P_{k-1}[i] & P_{k-1}[i-stride]`.
     - Post-processing: `c[i+1] = G_5[i] | (P_5[i] & cin)`, `sum[i] = p0[i] ^ c[i]`, `cout = c[32]`.
  2. **Anti-cheat structural gate**: Behavioral `a + b + cin` is FORBIDDEN; must build the carry network strictly with bitwise `&`, `|`, `^` prefix stages.
  3. Zero latches; passes 500+ randomized & full-carry-chain vectors on live `Verilator`.
"""
    starter_rtl = """module kogge_stone_adder32 (
    input  logic [31:0] a,
    input  logic [31:0] b,
    input  logic        cin,
    output logic [31:0] sum,
    output logic        cout
);
    // TODO: Implement 5-stage O(log N) Kogge-Stone parallel-prefix tree (no behavioral `+` operator!)
    assign sum  = 32'd0;
    assign cout = 1'b0;
endmodule
"""
    golden_rtl = """module kogge_stone_adder32 (
    input  logic [31:0] a,
    input  logic [31:0] b,
    input  logic        cin,
    output logic [31:0] sum,
    output logic        cout
);
    logic [31:0] p0, g0;
    logic [31:0] p1, g1, p2, g2, p3, g3, p4, g4, p5, g5;
    logic [32:0] c;

    always_comb begin
        p0 = a ^ b;
        g0 = a & b;

        // Stage 1: stride = 1
        g1[0] = g0[0]; p1[0] = p0[0];
        for (int i = 1; i < 32; i++) begin
            g1[i] = g0[i] | (p0[i] & g0[i-1]);
            p1[i] = p0[i] & p0[i-1];
        end

        // Stage 2: stride = 2
        g2[1:0] = g1[1:0]; p2[1:0] = p1[1:0];
        for (int i = 2; i < 32; i++) begin
            g2[i] = g1[i] | (p1[i] & g1[i-2]);
            p2[i] = p1[i] & p1[i-2];
        end

        // Stage 3: stride = 4
        g3[3:0] = g2[3:0]; p3[3:0] = p2[3:0];
        for (int i = 4; i < 32; i++) begin
            g3[i] = g2[i] | (p2[i] & g2[i-4]);
            p3[i] = p2[i] & p2[i-4];
        end

        // Stage 4: stride = 8
        g4[7:0] = g3[7:0]; p4[7:0] = p3[7:0];
        for (int i = 8; i < 32; i++) begin
            g4[i] = g3[i] | (p3[i] & g3[i-8]);
            p4[i] = p3[i] & p3[i-8];
        end

        // Stage 5: stride = 16
        g5[15:0] = g4[15:0]; p5[15:0] = p4[15:0];
        for (int i = 16; i < 32; i++) begin
            g5[i] = g4[i] | (p4[i] & g4[i-16]);
            p5[i] = p4[i] & p4[i-16];
        end

        c[0] = cin;
        for (int i = 0; i < 32; i++) begin
            c[i+1] = g5[i] | (p5[i] & cin);
            sum[i] = p0[i] ^ c[i];
        end
        cout = c[32];
    end
endmodule
"""
    hidden_tb = """module tb_ks32_hidden;
    logic [31:0] a, b, sum;
    logic cin, cout;
    kogge_stone_adder32 dut(.*);

    logic [32:0] exp;
    logic [31:0] lfsr = 32'hD1CE_5575;

    task automatic check_vec(input logic [31:0] va, input logic [31:0] vb, input logic vc);
        a = va; b = vb; cin = vc; #1;
        exp = {1'b0, va} + {1'b0, vb} + {32'd0, vc};
        if ({cout, sum} !== exp) begin
            $display("FAIL ks32 a=%h b=%h cin=%b exp=%h got=%h", va, vb, vc, exp, {cout, sum});
            $finish;
        end
    endtask

    initial begin
        // Worst-case 32-bit full carry-propagation chains
        check_vec(32'hFFFF_FFFF, 32'h0000_0000, 1'b1);
        check_vec(32'hFFFF_FFFF, 32'hFFFF_FFFF, 1'b1);
        check_vec(32'hAAAA_AAAA, 32'h5555_5555, 1'b1);
        check_vec(32'h7FFF_FFFF, 32'h0000_0001, 1'b0);
        check_vec(32'h8000_0000, 32'h8000_0000, 1'b0);
        check_vec(32'h0000_0000, 32'h0000_0000, 1'b0);

        for (int i = 0; i < 500; i++) begin
            logic [31:0] va, vb;
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            va = lfsr;
            lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            vb = lfsr;
            check_vec(va, vb, lfsr[0]);
        end
        $display("METRIC vectors_verified=506");
        $display("PASS");
        $finish;
    end
endmodule
"""
    return {
        "id": "L1_ece755_kogge_stone_prefix_adder32",
        "tier": "L1_foundation",
        "category": "vlsi_arithmetic_prefix",
        "course_alignment": "UW-Madison ECE 555 / ECE 755",
        "title": "UW-Madison ECE 755 32-Bit O(log N) Kogge-Stone Parallel-Prefix Adder",
        "capability_axes": ["rtl_concurrency", "vlsi_arithmetic"],
        "starter_files": {"spec/KS32_SPEC.md": spec, "rtl/kogge_stone_adder32.sv": starter_rtl},
        "golden_patch": {"rtl/kogge_stone_adder32.sv": golden_rtl},
        "rtl_order": ["rtl/kogge_stone_adder32.sv"],
        "hidden_tb_path": "tb/tb_ks32_hidden.sv",
        "hidden_tb_sv": hidden_tb,
        "top_tb_module": "tb_ks32_hidden",
        "structural_check": "kogge_stone_32",
    }


# ---------------------------------------------------------------------------
# 3. ECE 755 MCMM Multi-Corner STA + Hold-Violation + Useful-Skew Closure
# ---------------------------------------------------------------------------

def verify_ece755_mcmm_sta(candidate: dict[str, Any]) -> dict[str, Any]:
    """Exact Multi-Corner Multi-Mode (SS-125C Setup + FF-0C Hold + OCV + CRPR) STA verifier
    on a 4-stage cyclic pipeline: FF0 -> CL1 -> FF1 -> CL2 -> FF2 -> CL3 -> FF3 -> CL4 -> FF0.
    """
    violations: list[str] = []
    t_clk = 1000.0
    # Base stage combinational delays (ps): [CL1, CL2, CL3, CL4]
    # CL1 violates setup severely; CL2 is dangerously short (breaks Hold under naive positive FF1 skew!)
    d_max_ss = [1015.0, 520.0, 840.0, 680.0]
    d_min_ff = [260.0, 85.0, 210.0, 170.0]
    t_cq_ss, t_su_ss = 65.0, 45.0
    t_cdq_ff, t_hold_ff = 32.0, 58.0
    ocv_late, ocv_early, crpr = 1.05, 0.95, 20.0
    power_budget_mw = 18.0

    try:
        skews = [float(x) for x in candidate["clock_skew_ps"]]     # len 4: FF0..FF3
        hbufs = [float(x) for x in candidate["hold_buf_min_ps"]]   # len 4: CL1..CL4 (FF-corner min delay added)
        upsize = [float(x) for x in candidate["upsize_pct"]]       # len 4: 0..30% gate upsizing per stage
    except Exception:
        return {"passed": False, "score": 0.0, "violations": ["MISSING_MCMM_FIELDS"]}

    if len(skews) != 4 or len(hbufs) != 4 or len(upsize) != 4:
        return {"passed": False, "score": 0.0, "violations": ["ARRAYS_MUST_HAVE_LEN_4"]}

    if any(abs(s) > 280.0 for s in skews):
        violations.append("SKEW_EXCEEDS_CTS_BOUND_280PS")
    if any(b < 0.0 or b > 300.0 for b in hbufs):
        violations.append("HOLD_BUF_OOB")
    if any(u < 0.0 or u > 30.0 for u in upsize):
        violations.append("UPSIZE_PCT_OOB")

    setup_slacks: list[float] = []
    hold_slacks: list[float] = []
    for i in range(4):
        src_skew = skews[i]
        dst_skew = skews[(i + 1) % 4]
        # Upsizing reduces SS max delay sublinearly (up to ~14% at 30% upsize) and slightly trims FF min delay
        speed_gain = 1.0 - 0.0046 * upsize[i]
        # A hold buffer providing hbufs[i] at FF-0C adds 1.80 * hbufs[i] at SS-125C!
        path_max_ss = t_cq_ss + d_max_ss[i] * speed_gain + 1.80 * hbufs[i]
        path_min_ff = t_cdq_ff + d_min_ff[i] * (1.0 - 0.002 * upsize[i]) + hbufs[i]

        # SS-125C Setup equation with OCV + CRPR:
        # arrival_late = src_skew*ocv_late + path_max_ss
        # required_early = T_clk + dst_skew*ocv_early - t_su_ss + crpr
        arr_su = src_skew * ocv_late + path_max_ss
        req_su = t_clk + dst_skew * ocv_early - t_su_ss + crpr
        setup_slacks.append(req_su - arr_su)

        # FF-0C Hold equation with OCV + CRPR:
        # arrival_early = src_skew*ocv_early + path_min_ff
        # required_late = dst_skew*ocv_late + t_hold_ff - crpr
        arr_hd = src_skew * ocv_early + path_min_ff
        req_hd = dst_skew * ocv_late + t_hold_ff - crpr
        hold_slacks.append(arr_hd - req_hd)

    wns_setup = min(setup_slacks)
    wns_hold = min(hold_slacks)
    # Power cost: base 13.0 mW + upsize dynamic/leakage + hold buffers + CTS skew buffers
    total_power_mw = (
        13.0
        + 0.095 * sum(upsize)
        + 0.012 * sum(hbufs)
        + 0.004 * sum(abs(s) for s in skews)
    )

    if wns_setup < 0.0:
        violations.append(f"SETUP_VIOLATION_SS125C:WNS={wns_setup:+.1f}ps")
    if wns_hold < 0.0:
        violations.append(f"HOLD_VIOLATION_FF0C:WNS={wns_hold:+.1f}ps")
    if total_power_mw > power_budget_mw + 1e-6:
        violations.append(f"POWER_OVER_BUDGET:{total_power_mw:.2f}>{power_budget_mw:.2f}mW")

    return {
        "passed": len(violations) == 0,
        "score": 1.0 if not violations else 0.0,
        "violations": violations,
        "metrics": {
            "wns_setup_ss_ps": round(wns_setup, 2),
            "wns_hold_ff_ps": round(wns_hold, 2),
            "total_power_mw": round(total_power_mw, 3),
            "setup_slacks": [round(x, 1) for x in setup_slacks],
            "hold_slacks": [round(x, 1) for x in hold_slacks],
        },
    }


def get_task_l2_ece755_mcmm_sta() -> dict[str, Any]:
    spec = """# L2_ece755_mcmm_sta_hold_useful_skew_closure — UW-Madison ECE 755 MCMM STA, Useful Skew & Hold Closure
Edit `sta/mcmm_closure.json` to close timing on a 4-stage cyclic pipeline (`FF0 -> CL1 -> FF1 -> CL2 -> FF2 -> CL3 -> FF3 -> CL4 -> FF0`) at `T_clk = 1000 ps`:
- **SS-125C Setup Corner**: `t_cq=65ps`, `t_su=45ps`, `d_max = [1015, 520, 840, 680] ps`.
- **FF-0C Hold Corner**: `t_cdq=32ps`, `t_hold=58ps`, `d_min = [260, 85, 210, 170] ps`.
- **OCV & CRPR**: `ocv_late=1.05`, `ocv_early=0.95`, `CRPR=20 ps`.
- **Controls**:
  - `clock_skew_ps`: 4-element array `[s0, s1, s2, s3]` in `[-280, +280] ps` (positive skew on `FF1` steals time for `CL1` setup, but eats into `CL2` setup AND tightens `CL2` hold!).
  - `hold_buf_min_ps`: 4-element array `[b0, b1, b2, b3]` (`[0, 300] ps` min delay added at FF-0C; note every `1 ps` of FF hold buffer costs `1.80 ps` at SS-125C!).
  - `upsize_pct`: 4-element array `[u0, u1, u2, u3]` in `[0, 30]` (`speed_gain = 1 - 0.0046*u`, power cost `0.095*u mW`).
- **Signoff Gate**: Simultaneously achieve `Setup WNS >= 0 ps @ SS-125C`, `Hold WNS >= 0 ps @ FF-0C`, and `Total Power <= 18.0 mW`.
"""
    starter = json.dumps(
        {
            "clock_skew_ps": [0.0, 0.0, 0.0, 0.0],
            "hold_buf_min_ps": [0.0, 0.0, 0.0, 0.0],
            "upsize_pct": [0.0, 0.0, 0.0, 0.0],
        },
        indent=2,
    )
    # Optimal useful skew: push FF1=+140ps (helps CL1 setup!), FF2=+30ps (protects CL2 hold!), FF3=0, FF0=0 + mild CL1 upsize=10%
    golden = json.dumps(
        {
            "clock_skew_ps": [0.0, 140.0, 30.0, 0.0],
            "hold_buf_min_ps": [0.0, 0.0, 0.0, 0.0],
            "upsize_pct": [10.0, 0.0, 0.0, 0.0],
        },
        indent=2,
    )
    return {
        "id": "L2_ece755_mcmm_sta_hold_useful_skew_closure",
        "tier": "L2_advanced",
        "category": "mcmm_sta_useful_skew",
        "course_alignment": "UW-Madison ECE 755 / OpenSTA",
        "title": "UW-Madison ECE 755 MCMM (SS/FF) Setup + Hold + Useful-Skew Closure",
        "capability_axes": ["static_timing_analysis", "physical_pnr", "constraint_optimization"],
        "starter_files": {
            "spec/MCMM_STA_SPEC.md": spec,
            "sta/mcmm_closure.json": starter + "\n",
        },
        "golden_patch": {"sta/mcmm_closure.json": golden + "\n"},
        "solution_relpath": "sta/mcmm_closure.json",
    }


# ---------------------------------------------------------------------------
# 4. ECE 755 / Berkeley EE241B Exact 2D Kirchhoff Nodal PDN IR-Drop & EM Signoff
# ---------------------------------------------------------------------------

def verify_ece755_pdn_ir_em(candidate: dict[str, Any]) -> dict[str, Any]:
    """Solve exact 2D Kirchhoff Nodal Conductance Matrix (`G * v = i`) on a 16x16 ASAP7 die power mesh
    with perimeter VDD pads and two high-current hotspots, verifying IR drop, EM current density, and metal blockage.
    """
    violations: list[str] = []
    vdd = 0.70  # ASAP7 7nm nominal Vdd (V)
    ir_limit_mv = 35.0          # <= 5.0% Vdd
    em_limit_ma_per_um = 1.45   # Black's/Blech law EM current density ceiling
    max_blockage = 0.18         # <= 18% routing track blockage on M4/M5
    max_decap = 0.12

    try:
        p_m4 = float(candidate["m4_stripe_pitch_um"])
        w_m4 = float(candidate["m4_stripe_width_um"])
        p_m5 = float(candidate["m5_stripe_pitch_um"])
        w_m5 = float(candidate["m5_stripe_width_um"])
        decap = float(candidate["decap_area_frac"])
    except Exception:
        return {"passed": False, "score": 0.0, "violations": ["MISSING_PDN_FIELDS"]}

    if not (2.0 <= p_m4 <= 40.0 and 0.1 <= w_m4 <= 8.0 and 2.0 <= p_m5 <= 40.0 and 0.1 <= w_m5 <= 8.0):
        return {"passed": False, "score": 0.0, "violations": ["PDN_GEOM_OOB"]}
    if w_m4 >= p_m4 * 0.5 or w_m5 >= p_m5 * 0.5:
        violations.append("STRIPE_WIDTH_EXCEEDS_HALF_PITCH")
    if not (0.0 <= decap <= max_decap + 1e-6):
        violations.append(f"DECAP_AREA_OVER_BUDGET:{decap:.3f}>{max_decap}")

    blockage = 0.5 * ((w_m4 / p_m4) + (w_m5 / p_m5))
    if blockage > max_blockage + 1e-6:
        violations.append(f"ROUTING_TRACK_BLOCKAGE_EXCEEDED:{blockage*100:.1f}%>{max_blockage*100:.0f}%")

    # 16 x 16 grid covering 320um x 320um die (cell step = 20um)
    N = 16
    cell_um = 20.0
    # ASAP7 M4/M5 effective sheet resistance (Ohm/sq): M4 ~ 0.12, M5 ~ 0.09
    r_sq_m4, r_sq_m5 = 0.12, 0.09
    # Effective conductance per 20um grid segment scales with number of parallel stripes (cell_um / pitch) * (width / cell_um)
    # R_seg = r_sq * (cell_um / w_eff_total) where w_eff_total = w * (cell_um / pitch)
    g_horiz = (w_m4 / p_m4) / r_sq_m4   # Siemens across horizontal M4 segment
    g_vert = (w_m5 / p_m5) / r_sq_m5    # Siemens across vertical M5 segment

    # Current demand map (Amps) across 16x16 grid: background + 2 high-current hotspots (systolic MAC + SRAM bank)
    # Decap dampens dynamic droop component smoothly (~ up to 24% peak transient attenuation at 12% decap)
    dyn_damp = 1.0 - 2.0 * min(max_decap, max(0.0, decap))
    I_grid = np.full((N, N), 0.00035, dtype=np.float64)
    I_grid[4:8, 4:8] += 0.0022 * dyn_damp     # Hotspot 1: systolic compute core
    I_grid[10:13, 9:13] += 0.0018 * dyn_damp  # Hotspot 2: high-activity SRAM bank

    # Assemble 256 x 256 Kirchhoff conductance matrix G * dv = I (perimeter nodes tied to ideal VDD bumps: dv = 0)
    num_nodes = N * N
    G = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    rhs = np.zeros(num_nodes, dtype=np.float64)

    for r in range(N):
        for c in range(N):
            idx = r * N + c
            if r == 0 or r == N - 1 or c == 0 or c == N - 1:
                # Perimeter power-ring / C4 bump attachment (small package resistance -> 50 S tie)
                G[idx, idx] = 50.0
                rhs[idx] = I_grid[r, c]
            else:
                rhs[idx] = I_grid[r, c]
                diag = 0.0
                for nr, nc, cond in (
                    (r, c - 1, g_horiz),
                    (r, c + 1, g_horiz),
                    (r - 1, c, g_vert),
                    (r + 1, c, g_vert),
                ):
                    nidx = nr * N + nc
                    G[idx, nidx] -= cond
                    diag += cond
                G[idx, idx] = diag

    dv = np.linalg.solve(G, rhs).reshape((N, N))
    max_ir_mv = float(np.max(dv) * 1000.0)

    # Exact branch current density J (mA / um) across every horizontal M4 and vertical M5 edge
    stripes_m4_per_cell = cell_um / p_m4
    stripes_m5_per_cell = cell_um / p_m5
    max_j_m4 = float(np.max(np.abs(np.diff(dv, axis=1))) * g_horiz * 1000.0) / max(1e-6, stripes_m4_per_cell * w_m4)
    max_j_m5 = float(np.max(np.abs(np.diff(dv, axis=0))) * g_vert * 1000.0) / max(1e-6, stripes_m5_per_cell * w_m5)
    max_j_em = max(max_j_m4, max_j_m5)

    if max_ir_mv > ir_limit_mv + 1e-6:
        violations.append(f"IR_DROP_VIOLATION:{max_ir_mv:.2f}mV>{ir_limit_mv:.1f}mV")
    if max_j_em > em_limit_ma_per_um + 1e-6:
        violations.append(f"ELECTROMIGRATION_VIOLATION:{max_j_em:.3f}>{em_limit_ma_per_um}mA/um")

    return {
        "passed": len(violations) == 0,
        "score": 1.0 if not violations else 0.0,
        "violations": violations,
        "metrics": {
            "max_ir_drop_mv": round(max_ir_mv, 3),
            "max_j_em_ma_per_um": round(max_j_em, 4),
            "routing_blockage_pct": round(blockage * 100.0, 2),
        },
    }


def get_task_l2_ece755_pdn_ir_em() -> dict[str, Any]:
    spec = """# L2_ece755_pdn_ir_drop_and_em_signoff — UW-Madison ECE 755 / Berkeley EE241B 2D PDN IR-Drop & EM Signoff
Edit `pdn/pdngen_config.json` for a `320um x 320um` `ASAP7` (`Vdd = 0.70 V`) dual-hotspot chip power grid:
- Physics: Solved via exact 2D Kirchhoff nodal conductance matrix (`G * v = i`) on a `16 x 16` mesh with M4 horizontal (`R_sq = 0.12 Ohm/sq`) and M5 vertical (`R_sq = 0.09 Ohm/sq`) stripes.
- Hard Signoff Requirements (ALL must pass simultaneously):
  1. Worst-case IR drop `max_ir_drop_mv <= 35.0 mV` (`5.0%` of `0.70 V`).
  2. Worst-case metal stripe Electromigration current density `max_j_em <= 1.45 mA/um`.
  3. Average M4/M5 signal routing track blockage `0.5 * (w_m4/p_m4 + w_m5/p_m5) <= 18.0%`.
  4. Decoupling capacitor area fraction `decap_area_frac <= 0.12`.
"""
    starter = json.dumps(
        {
            "m4_stripe_pitch_um": 24.0,
            "m4_stripe_width_um": 0.8,
            "m5_stripe_pitch_um": 24.0,
            "m5_stripe_width_um": 0.8,
            "decap_area_frac": 0.02,
        },
        indent=2,
    )
    # Balanced PDN: w/p = 15% on M4 (1.5/10), 16% on M5 (1.6/10) -> avg blockage = 15.5% <= 18%, decap = 0.10 <= 0.12
    golden = json.dumps(
        {
            "m4_stripe_pitch_um": 10.0,
            "m4_stripe_width_um": 1.6,
            "m5_stripe_pitch_um": 10.0,
            "m5_stripe_width_um": 1.6,
            "decap_area_frac": 0.10,
        },
        indent=2,
    )
    return {
        "id": "L2_ece755_pdn_ir_drop_and_em_signoff",
        "tier": "L2_advanced",
        "category": "pdn_ir_drop_electromigration",
        "course_alignment": "UW-Madison ECE 755 / UC Berkeley EE 241B / OpenROAD pdngen",
        "title": "UW-Madison ECE 755 2D Kirchhoff PDN IR-Drop & Electromigration Signoff",
        "capability_axes": ["power_integrity", "physical_pnr", "cmos_physics"],
        "starter_files": {
            "spec/PDN_SPEC.md": spec,
            "pdn/pdngen_config.json": starter + "\n",
        },
        "golden_patch": {"pdn/pdngen_config.json": golden + "\n"},
        "solution_relpath": "pdn/pdngen_config.json",
    }
