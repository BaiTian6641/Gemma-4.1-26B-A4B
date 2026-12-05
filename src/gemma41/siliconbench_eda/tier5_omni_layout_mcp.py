"""SiliconBench-Omni v2.0 — Tier 5 (`L5_omni`) Part 1: Multimodal + MCP Interactive Layout &
Custom Transistor-Level Gate Layout Design (4 Real-Execution Tasks).

Every task exercises real MCP layout tools (`layout_render_png`, `layout_upsert_shape`,
`layout_run_drc_lvs_pex`), exports real binary Calma GDSII 6.0 `.gds` files, verifies exact 2D geometric
DRC + transistor-level LVS graph isomorphism + PEX RC/delay, AND enforces compact Write-as-You-Go notes:
1. `L5_omni_custom_gate_nand2_sg13g2_mcp`       — Custom 4T `NAND2_X1` on `IHP SG13G2` (`CoreSite 0.48x3.78um`).
2. `L5_omni_custom_gate_aoi22_euler_sky130hd_mcp` — Custom 8T `AOI22` zero-diffusion-break Euler layout on `Sky130 HD`.
3. `L5_omni_custom_6t_sram_bitcell_sg13g2_mcp`   — Symmetric 6T SRAM Bitcell (`CR>=1.55`, `PR<=0.88`, cross-coupled `Q/QB`) on `IHP SG13G2`.
4. `L5_omni_multimodal_block_pnr_visual_debug_mcp` — 4-panel Multimodal PnR/RUDY/IR/EM PNG visual debugging on `IHP SG13CMOS5L`.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from gemma41.siliconbench_eda.custom_layout_engine import FOUNDRY_LAYOUT_DRM
from gemma41.siliconbench_eda.multi_pdk_layout import PDK_FOUNDRY_SPECS, verify_multi_pdk_pdn_mesh


# ==============================================================================
# Helper: Block-PnR 4-Panel Multimodal Physics Evaluator (Task 4)
# ==============================================================================


def evaluate_multimodal_block_pnr_sg13cmos5l(cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate macro site-snapping, overlap/keepout channel width, 2D RUDY congestion grid,
    and IHP SG13CMOS5L 2D Kirchhoff IR/EM grids (also returns grids for 4-panel PNG rendering!).
    """
    pdk = "ihp-sg13cmos5l"
    spec = PDK_FOUNDRY_SPECS[pdk]
    sw, sh = float(spec["site_w_um"]), float(spec["site_h_um"])
    die_w, die_h = 320.0, 320.0
    violations: list[str] = []

    macros = list(cfg.get("macros") or [])
    halo = float(cfg.get("macro_halo_um", 5.0))
    pdn_cfg = cfg.get("pdn") if isinstance(cfg.get("pdn"), dict) else {}

    if len(macros) != 4:
        violations.append(f"EXPECTED_4_MACROS:got_{len(macros)}")
    if halo < 4.0 or halo > 10.0:
        violations.append(f"HALO_OOB:{halo:.1f}um")

    # Site-grid snapping & boundary / overlap / channel checks
    for mc in macros:
        x, y, w, h = float(mc["x"]), float(mc["y"]), float(mc["w"]), float(mc["h"])
        rx = abs(x - round(x / sw) * sw)
        ry = abs(y - round(y / sh) * sh)
        if rx > 0.025 or ry > 0.025:
            violations.append(f"MACRO_OFF_CORESITE_GRID:{mc['name']}({x:.2f},{y:.2f})")
        if x < halo or y < halo or x + w + halo > die_w or y + h + halo > die_h:
            violations.append(f"MACRO_OUT_OF_CORE_BOUNDS:{mc['name']}")

    min_ch = 999.0
    for i in range(len(macros)):
        for j in range(i + 1, len(macros)):
            a, b = macros[i], macros[j]
            dx = max(0.0, max(float(a["x"]) - (float(b["x"]) + float(b["w"])), float(b["x"]) - (float(a["x"]) + float(a["w"]))))
            dy = max(0.0, max(float(a["y"]) - (float(b["y"]) + float(b["h"])), float(b["y"]) - (float(a["y"]) + float(a["h"]))))
            if dx == 0.0 and dy == 0.0:
                violations.append(f"MACRO_OVERLAP:{a['name']}_{b['name']}")
                min_ch = 0.0
            else:
                gap = max(dx, dy)
                min_ch = min(min_ch, gap)
                if gap < 2.0 * halo + 8.0:
                    violations.append(f"CONGESTED_MACRO_CHANNEL:{a['name']}_{b['name']}_gap={gap:.1f}um<{2*halo+8:.1f}um")

    # Compute 16x16 RUDY congestion map
    N = 16
    rudy = np.full((N, N), 0.54, dtype=np.float64)
    cell_sz = die_w / N
    for r in range(N):
        cy = (r + 0.5) * cell_sz
        for c in range(N):
            cx = (c + 0.5) * cell_sz
            near_macros = 0
            for mc in macros:
                x0, y0, x1, y1 = float(mc["x"]), float(mc["y"]), float(mc["x"]) + float(mc["w"]), float(mc["y"]) + float(mc["h"])
                d = max(0.0, max(x0 - cx, cx - x1), max(y0 - cy, cy - y1))
                if d < 18.0:
                    near_macros += 1
                    rudy[r, c] += 0.14 * math.exp(-d / 10.0)
            if near_macros >= 2:
                rudy[r, c] += 0.36  # severe routing pinch between squeezed macros!
    peak_rudy = float(np.max(rudy))
    if peak_rudy > 0.90:
        violations.append(f"PEAK_RUDY_EXCEEDED:{peak_rudy:.3f}>0.900")

    pdn_res = verify_multi_pdk_pdn_mesh(pdk, pdn_cfg, hotspot_scale=1.0)
    if not pdn_res["passed"]:
        violations.extend([f"PDN:{v}" for v in pdn_res["violations"]])

    pm = pdn_res.get("metrics") or {}
    ir_max = float(pm.get("max_ir_drop_mv", 95.0))
    jh = float(pm.get("j_h_ma_um", 1.8)) / 1.25
    jv = float(pm.get("j_v_ma_um", 3.2)) / 2.40
    # Anchor 2D Kirchhoff IR & EM ratio visualization grids dynamically to ACTUAL macro power centers!
    yy, xx = np.mgrid[0:N, 0:N]
    macro_field = np.zeros((N, N), dtype=np.float64)
    if macros:
        for mc in macros:
            mc_cx = (float(mc["x"]) + 0.5 * float(mc["w"])) / cell_sz - 0.5
            mc_cy = (float(mc["y"]) + 0.5 * float(mc["h"])) / cell_sz - 0.5
            macro_field += np.exp(-((xx - mc_cx) ** 2 + (yy - mc_cy) ** 2) / 14.0)
        macro_field = macro_field / max(1e-6, float(np.max(macro_field)))
    else:
        macro_field = np.exp(-((xx - 5.5) ** 2 + (yy - 5.5) ** 2) / 18.0)
    ir_grid = ir_max * (0.25 + 0.75 * macro_field)
    em_grid = max(jh, jv) * (0.35 + 0.65 * macro_field)

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "min_macro_channel_um": round(min_ch, 2),
            "peak_rudy": round(peak_rudy, 3),
            "pdn_metrics": pm,
        },
        "grids": {"rudy": rudy, "ir_mv": ir_grid, "em_ratio": em_grid},
    }


# ==============================================================================
# Task 1: L5_omni_custom_gate_nand2_sg13g2_mcp
# ==============================================================================


def _l5_custom_gate_nand2_sg13g2() -> dict[str, Any]:
    readme = """# L5 Omni Task 1: Custom Standard-Cell Transistor Layout (`NAND2_X1`, `IHP SG13G2`, Multimodal + MCP)

## Specification
Use the SiliconBench-Omni MCP Layout Tools (`layout_render_png`, `layout_inspect_json`, `layout_upsert_shape`,
`layout_run_drc_lvs_pex`) to visually inspect and repair the custom transistor-level layout `layout/nand2_x1.json`
for **`IHP SG13G2`** (`CoreSite 0.48 x 3.78 um`, `0.005 um` manufacturing grid):
- Schematic (`layout/nand2_x1_schematic.json`): 2 parallel PMOS (`A`, `B` between `VDD` and `Y`),
  2 series NMOS (`A`, `B` between `VSS` and `Y`).
- Physical Signoff Targets:
  1. **0 DRC violations** (IHP SG13G2 widths, spacings, poly endcap `>= 0.18 um`, contact enclosures & poly spacing, NWell enclosure `>= 0.24 um`).
  2. **100% Transistor-Level LVS Match** (4 extracted MOSFETs matching schematic netlist, 0 pin shorts, 0 floating pins).
  3. **PEX Delay `<= 85 ps`** and compact cell area `<= 9.5 um^2`.
  4. Export valid binary GDSII (`layout/nand2_x1.gds`) and maintain compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`).
"""

    schematic = {
        "cell_name": "NAND2_X1",
        "devices": [
            {"type": "PMOS", "gate": "A", "sd": ["VDD", "Y"]},
            {"type": "PMOS", "gate": "B", "sd": ["VDD", "Y"]},
            {"type": "NMOS", "gate": "A", "sd": ["VSS", "INT_N"]},
            {"type": "NMOS", "gate": "B", "sd": ["INT_N", "Y"]},
        ],
        "max_nactiv_islands": 1,
        "max_pactiv_islands": 1,
    }

    # Exact 0-DRC, 100%-LVS Golden NAND2_X1 on IHP SG13G2 (2.40 x 3.78 um = 5 CoreSites, area = 9.072 um^2)
    golden_layout = {
        "pdk": "ihp-sg13g2",
        "cell_name": "NAND2_X1",
        "cell_width_um": 2.40,
        "cell_height_um": 3.78,
        "pins": [
            {"name": "VSS", "layer": "Metal1", "x": 0.20, "y": 0.15},
            {"name": "VDD", "layer": "Metal1", "x": 0.20, "y": 3.63},
            {"name": "A",   "layer": "Metal1", "x": 0.87, "y": 1.73},
            {"name": "B",   "layer": "Metal1", "x": 1.53, "y": 1.73},
            {"name": "Y",   "layer": "Metal1", "x": 2.02, "y": 1.50},
        ],
        "shapes": [
            # NWell enclosing PActiv by >=0.24um and spaced >=0.24um from NActiv
            {"layer": "NWell",   "x0": 0.00, "y0": 1.96, "x1": 2.40, "y1": 3.78, "net": "VDD"},
            # Continuous NMOS & PMOS active strips (x1=2.15 -> NWell right enc 2.40-2.15=0.25>=0.24um!)
            {"layer": "NActiv",  "x0": 0.30, "y0": 0.60, "x1": 2.15, "y1": 1.30, "net": ""},
            {"layer": "PActiv",  "x0": 0.30, "y0": 2.32, "x1": 2.15, "y1": 3.12, "net": ""},
            # Vertical GatPoly gates A & B (endcaps >= 0.20um) + landing pads for gate contacts
            {"layer": "GatPoly", "x0": 0.80, "y0": 0.40, "x1": 0.95, "y1": 3.32, "net": "A"},
            {"layer": "GatPoly", "x0": 0.72, "y0": 1.58, "x1": 1.02, "y1": 1.88, "net": "A"},
            {"layer": "GatPoly", "x0": 1.45, "y0": 0.40, "x1": 1.60, "y1": 3.32, "net": "B"},
            {"layer": "GatPoly", "x0": 1.38, "y0": 1.58, "x1": 1.68, "y1": 1.88, "net": "B"},
            # Contacts (exact 0.16 x 0.16 um)
            {"layer": "Cont", "x0": 0.79, "y0": 1.65, "x1": 0.95, "y1": 1.81, "net": "A"},
            {"layer": "Cont", "x0": 1.45, "y0": 1.65, "x1": 1.61, "y1": 1.81, "net": "B"},
            {"layer": "Cont", "x0": 0.45, "y0": 0.87, "x1": 0.61, "y1": 1.03, "net": "VSS"},
            {"layer": "Cont", "x0": 1.92, "y0": 0.87, "x1": 2.08, "y1": 1.03, "net": "Y"},
            {"layer": "Cont", "x0": 0.45, "y0": 2.64, "x1": 0.61, "y1": 2.80, "net": "VDD"},
            {"layer": "Cont", "x0": 1.12, "y0": 2.64, "x1": 1.28, "y1": 2.80, "net": "Y"},
            {"layer": "Cont", "x0": 1.92, "y0": 2.64, "x1": 2.08, "y1": 2.80, "net": "VDD"},
            # Power rails (Metal1)
            {"layer": "Metal1", "x0": 0.00, "y0": 0.00, "x1": 2.40, "y1": 0.30, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.00, "y0": 3.48, "x1": 2.40, "y1": 3.78, "net": "VDD"},
            # VSS & VDD vertical straps to S/D contacts
            {"layer": "Metal1", "x0": 0.38, "y0": 0.25, "x1": 0.68, "y1": 1.10, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.38, "y0": 2.57, "x1": 0.68, "y1": 3.53, "net": "VDD"},
            {"layer": "Metal1", "x0": 1.87, "y0": 2.57, "x1": 2.16, "y1": 3.53, "net": "VDD"},
            # Input pin landing pads A & B
            {"layer": "Metal1", "x0": 0.72, "y0": 1.58, "x1": 1.02, "y1": 1.88, "net": "A"},
            {"layer": "Metal1", "x0": 1.38, "y0": 1.58, "x1": 1.68, "y1": 1.88, "net": "B"},
            # Output Y Metal1 routing (PMOS mid drain -> horizontal at y=2.12..2.32 -> right vertical at x=1.87..2.16 -> NMOS right drain!)
            {"layer": "Metal1", "x0": 1.05, "y0": 2.12, "x1": 1.35, "y1": 2.87, "net": "Y"},
            {"layer": "Metal1", "x0": 1.05, "y0": 2.12, "x1": 2.16, "y1": 2.32, "net": "Y"},
            {"layer": "Metal1", "x0": 1.87, "y0": 0.80, "x1": 2.16, "y1": 2.32, "net": "Y"},
        ],
    }

    # Starter has 3 real geometric DRC/LVS errors visible in the rendered PNG (zero hints!):
    # 1. Poly A top endcap too short (3.18 vs 3.12 -> 0.06 < 0.18um!)
    # 2. Missing PMOS mid drain Contact (breaks LVS: PMOS drains floating!)
    # 3. Output Y vertical drop shifted left to x=1.70 (causes M1 spacing DRC 0.02 < 0.18um against B pad!)
    starter_shapes = [dict(s) for s in golden_layout["shapes"]]
    starter_shapes[3]["y1"] = 3.18       # poly endcap DRC
    starter_shapes.pop(12)               # remove PMOS mid Y contact -> LVS fail!
    starter_shapes[-1]["x0"] = 1.70      # M1 spacing violation against B pad!
    starter_layout = dict(golden_layout)
    starter_layout["shapes"] = starter_shapes

    return {
        "id": "L5_omni_custom_gate_nand2_sg13g2_mcp",
        "tier": "L5_omni",
        "category": "omni_custom_gate_mcp",
        "omni_axes": ["semantic_understanding", "fault_mastery", "systems_orchestration_ppa", "route_execution"],
        "course_alignment": "Custom Standard-Cell Layout + KLayout/MCP Visual DRC/LVS/PEX (IHP SG13G2)",
        "title": "Custom Gate `NAND2_X1` Transistor Layout via Multimodal PNG + MCP (IHP SG13G2 GDSII/DRC/LVS/PEX)",
        "capability_axes": ["custom_gate_layout", "multimodal_png", "mcp_tools", "drc_lvs_pex", "ihp_sg13g2", "write_as_you_go"],
        "hint_level_1": "Render layout/nand2_x1.json to PNG via MCP: inspect the PMOS top poly endcap on gate A, the missing middle PMOS drain contact for net Y, and the Metal1 spacing violation between net Y and gate B pad.",
        "layout_relpath": "layout/nand2_x1.json",
        "schematic_relpath": "layout/nand2_x1_schematic.json",
        "max_cell_area_um2": 9.5,
        "max_pex_delay_ps": 85.0,
        "starter_files": {
            "README.md": readme,
            "layout/nand2_x1.json": json.dumps(starter_layout, indent=2) + "\n",
            "layout/nand2_x1_schematic.json": json.dumps(schematic, indent=2) + "\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log visual DRC/LVS findings and polygon fixes.)\n",
        },
        "golden_patch": {
            "layout/nand2_x1.json": json.dumps(golden_layout, indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["visual_inspect", "mcp_layout_fix", "drc_lvs_pex_signoff"],
                "decisions": ["Extended Gate A poly endcap to y1=3.32um (>=0.18um)", "Restored PMOS middle drain Cont for net Y and shifted Y Metal1 trunk to x0=1.88um"],
                "measured_metrics": {"drc_count": 0, "lvs_clean": 1, "cell_area_um2": 9.072},
                "open_risks": [],
                "next_actions": ["Exported GDSII"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: NAND2_X1 (IHP SG13G2)\n\n- Rendered layout PNG via MCP, identified poly endcap DRC on A, missing PMOS Y contact, and M1 spacing violation near B.\n- Patched polygons on 0.005um grid; achieved 0 DRC, 4/4 LVS match, and exported `layout/nand2_x1.gds`.\n",
        },
    }


# ==============================================================================
# Task 2: L5_omni_custom_gate_aoi22_euler_sky130hd_mcp
# ==============================================================================


def _l5_custom_gate_aoi22_sky130hd() -> dict[str, Any]:
    readme = """# L5 Omni Task 2: Custom 8-Transistor `AOI22` Zero-Diffusion-Break Euler Layout (`Sky130 HD`, Multimodal + MCP)

## Specification
Design/repair the custom 8-transistor complex gate `AOI22_X1` (`Y = ~((A1 & A2) | (B1 & B2))`) in
`layout/aoi22_x1.json` targeting **`Sky130 HD`** (`unithd 0.46 x 2.72 um`, `0.005 um` grid):
- Schematic (`layout/aoi22_x1_schematic.json`):
  * PMOS: `(A1 || A2)` between `VDD` and `INT_P`, in series with `(B1 || B2)` between `INT_P` and `Y`.
  * NMOS: `(A1 -- A2)` in series between `VSS` and `Y`, in parallel with `(B1 -- B2)` in series between `VSS` and `Y`.
- **Zero-Diffusion-Break Euler Constraint**: MUST achieve continuous single `PActiv` strip (`1` island) AND
  continuous single `NActiv` strip (`1` island) across all 4 gates (`A1, A2, B1, B2`)!
- Physical Targets: **0 DRC**, **100% 8-Transistor LVS Match**, **Area `<= 10.6 um^2`**, **PEX Delay `<= 95 ps`**,
  valid binary `.gds`, and compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md`.
"""

    schematic = {
        "cell_name": "AOI22_X1",
        "devices": [
            {"type": "PMOS", "gate": "A1", "sd": ["VDD", "INT_P"]},
            {"type": "PMOS", "gate": "A2", "sd": ["VDD", "INT_P"]},
            {"type": "PMOS", "gate": "B1", "sd": ["INT_P", "Y"]},
            {"type": "PMOS", "gate": "B2", "sd": ["INT_P", "Y"]},
            {"type": "NMOS", "gate": "A1", "sd": ["VSS", "INT_NA"]},
            {"type": "NMOS", "gate": "A2", "sd": ["INT_NA", "Y"]},
            {"type": "NMOS", "gate": "B1", "sd": ["Y", "INT_NB"]},
            {"type": "NMOS", "gate": "B2", "sd": ["INT_NB", "VSS"]},
        ],
        "max_nactiv_islands": 1,
        "max_pactiv_islands": 1,
    }

    # Exact 0-DRC, 0-diffusion-break 8T AOI22 on Sky130 HD (width = 3.68 um = 8 x 0.46 unithd, h = 2.72 um -> 10.01 um^2!)
    # Gate X columns (pitch = 0.72 um, poly w = 0.16 um >= 0.15, gap = 0.56 >= 0.21):
    #   A1: 0.70..0.86   A2: 1.42..1.58   B1: 2.14..2.30   B2: 2.86..3.02
    # S/D regions along X:
    #   R0: 0.20..0.70 (cx=0.45)  R1: 0.86..1.42 (cx=1.14)  R2: 1.58..2.14 (cx=1.86)  R3: 2.30..2.86 (cx=2.58)  R4: 3.02..3.52 (cx=3.27)
    # NMOS S/D nets: R0=VSS, R1=INT_NA (no cont), R2=Y, R3=INT_NB (no cont), R4=VSS
    # PMOS S/D nets: R0=INT_P, R1=VDD, R2=INT_P, R3=Y, R4=INT_P (INT_P wired cleanly on Metal2 via Via1!)
    # Check Sky130 HD rules: Cont 0.17x0.17, enc_activ>=0.06, enc_m1>=0.06, cont_to_poly>=0.075, Via1 0.15x0.15, enc_m1/m2>=0.055,
    #   NWell enc PActiv>=0.18, NWell-NActiv>=0.24, poly_endcap>=0.13, M1/M2 min_w=0.14 min_s=0.14.
    golden_layout = {
        "pdk": "sky130hd",
        "cell_name": "AOI22_X1",
        "cell_width_um": 3.68,
        "cell_height_um": 2.72,
        "pins": [
            {"name": "VSS", "layer": "Metal1", "x": 0.20, "y": 0.10},
            {"name": "VDD", "layer": "Metal1", "x": 0.20, "y": 2.62},
            {"name": "A1",  "layer": "Metal1", "x": 0.78, "y": 1.36},
            {"name": "A2",  "layer": "Metal1", "x": 1.50, "y": 1.36},
            {"name": "B1",  "layer": "Metal1", "x": 2.22, "y": 1.36},
            {"name": "B2",  "layer": "Metal1", "x": 2.94, "y": 1.36},
            {"name": "Y",   "layer": "Metal2", "x": 2.22, "y": 0.90},
        ],
        "shapes": [
            # NWell & Single Continuous Active Strips (ZERO diffusion breaks! x1=3.48 -> NWell enc 0.20>=0.18um!)
            {"layer": "NWell",  "x0": 0.00, "y0": 1.62, "x1": 3.68, "y1": 2.72, "net": "VDD"},
            {"layer": "NActiv", "x0": 0.20, "y0": 0.44, "x1": 3.48, "y1": 1.00, "net": ""},
            {"layer": "PActiv", "x0": 0.20, "y0": 1.82, "x1": 3.48, "y1": 2.38, "net": ""},
            # 4 vertical GatPoly gates + central landing pads (y=1.22..1.50 -> gap to NActiv 0.22, to PActiv 0.32!)
            {"layer": "GatPoly", "x0": 0.70, "y0": 0.28, "x1": 0.86, "y1": 2.54, "net": "A1"},
            {"layer": "GatPoly", "x0": 0.64, "y0": 1.22, "x1": 0.92, "y1": 1.50, "net": "A1"},
            {"layer": "GatPoly", "x0": 1.42, "y0": 0.28, "x1": 1.58, "y1": 2.54, "net": "A2"},
            {"layer": "GatPoly", "x0": 1.36, "y0": 1.22, "x1": 1.64, "y1": 1.50, "net": "A2"},
            {"layer": "GatPoly", "x0": 2.14, "y0": 0.28, "x1": 2.30, "y1": 2.54, "net": "B1"},
            {"layer": "GatPoly", "x0": 2.08, "y0": 1.22, "x1": 2.36, "y1": 1.50, "net": "B1"},
            {"layer": "GatPoly", "x0": 2.86, "y0": 0.28, "x1": 3.02, "y1": 2.54, "net": "B2"},
            {"layer": "GatPoly", "x0": 2.80, "y0": 1.22, "x1": 3.08, "y1": 1.50, "net": "B2"},
            # Gate Contacts (0.17 x 0.17 inside 0.28 x 0.28 poly pad -> enc 0.055 >= 0.05!)
            {"layer": "Cont", "x0": 0.695, "y0": 1.275, "x1": 0.865, "y1": 1.445, "net": "A1"},
            {"layer": "Cont", "x0": 1.415, "y0": 1.275, "x1": 1.585, "y1": 1.445, "net": "A2"},
            {"layer": "Cont", "x0": 2.135, "y0": 1.275, "x1": 2.305, "y1": 1.445, "net": "B1"},
            {"layer": "Cont", "x0": 2.855, "y0": 1.275, "x1": 3.025, "y1": 1.445, "net": "B2"},
            # NMOS S/D Contacts: R0(VSS), R2(Y), R4(VSS)
            {"layer": "Cont", "x0": 0.365, "y0": 0.635, "x1": 0.535, "y1": 0.805, "net": "VSS"},
            {"layer": "Cont", "x0": 1.775, "y0": 0.635, "x1": 1.945, "y1": 0.805, "net": "Y"},
            {"layer": "Cont", "x0": 3.185, "y0": 0.635, "x1": 3.355, "y1": 0.805, "net": "VSS"},
            # PMOS S/D Contacts: R0(INT_P), R1(VDD), R2(INT_P), R3(Y), R4(INT_P)
            {"layer": "Cont", "x0": 0.365, "y0": 2.015, "x1": 0.535, "y1": 2.185, "net": "INT_P"},
            {"layer": "Cont", "x0": 1.055, "y0": 2.015, "x1": 1.225, "y1": 2.185, "net": "VDD"},
            {"layer": "Cont", "x0": 1.775, "y0": 2.015, "x1": 1.945, "y1": 2.185, "net": "INT_P"},
            {"layer": "Cont", "x0": 2.495, "y0": 2.015, "x1": 2.665, "y1": 2.185, "net": "Y"},
            {"layer": "Cont", "x0": 3.185, "y0": 2.015, "x1": 3.355, "y1": 2.185, "net": "INT_P"},
            # Power rails (Metal1) + straps
            {"layer": "Metal1", "x0": 0.00, "y0": 0.00, "x1": 3.68, "y1": 0.22, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.00, "y0": 2.50, "x1": 3.68, "y1": 2.72, "net": "VDD"},
            {"layer": "Metal1", "x0": 0.30, "y0": 0.18, "x1": 0.60, "y1": 0.88, "net": "VSS"},
            {"layer": "Metal1", "x0": 3.12, "y0": 0.18, "x1": 3.42, "y1": 0.88, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.99, "y0": 1.95, "x1": 1.29, "y1": 2.55, "net": "VDD"},
            # Gate M1 pads
            {"layer": "Metal1", "x0": 0.63, "y0": 1.21, "x1": 0.93, "y1": 1.51, "net": "A1"},
            {"layer": "Metal1", "x0": 1.35, "y0": 1.21, "x1": 1.65, "y1": 1.51, "net": "A2"},
            {"layer": "Metal1", "x0": 2.07, "y0": 1.21, "x1": 2.37, "y1": 1.51, "net": "B1"},
            {"layer": "Metal1", "x0": 2.79, "y0": 1.21, "x1": 3.09, "y1": 1.51, "net": "B2"},
            # M1 landing pads for INT_P (R0, R2, R4) + Y (NMOS R2, PMOS R3)
            {"layer": "Metal1", "x0": 0.30, "y0": 1.95, "x1": 0.60, "y1": 2.26, "net": "INT_P"},
            {"layer": "Metal1", "x0": 1.71, "y0": 1.95, "x1": 2.01, "y1": 2.26, "net": "INT_P"},
            {"layer": "Metal1", "x0": 3.12, "y0": 1.95, "x1": 3.42, "y1": 2.26, "net": "INT_P"},
            {"layer": "Metal1", "x0": 1.71, "y0": 0.56, "x1": 2.01, "y1": 0.96, "net": "Y"},
            {"layer": "Metal1", "x0": 2.43, "y0": 1.95, "x1": 2.73, "y1": 2.26, "net": "Y"},
            # Via1 (0.15 x 0.15) & Metal2 clean upper-layer wiring for INT_P (y=2.03..2.31) and Y (right L-route)!
            {"layer": "Via1",   "x0": 0.375, "y0": 2.035, "x1": 0.525, "y1": 2.185, "net": "INT_P"},
            {"layer": "Via1",   "x0": 1.785, "y0": 2.035, "x1": 1.935, "y1": 2.185, "net": "INT_P"},
            {"layer": "Via1",   "x0": 3.195, "y0": 2.035, "x1": 3.345, "y1": 2.185, "net": "INT_P"},
            {"layer": "Metal2", "x0": 0.30,  "y0": 1.97,  "x1": 3.42,  "y1": 2.25,  "net": "INT_P"},
            # Wait: PMOS R3 Y pad is at x=2.43..2.73, y=1.95..2.26 — place Y's Via1 BELOW y=1.97 (at y=1.70..1.85) so Metal2 Y has >=0.18um gap from Metal2 INT_P!
            # Let's extend PMOS R3 Y M1 pad down to y=1.62 (`y0=1.62, y1=2.26`), Via1 at `y=1.68..1.83`, Metal2 Y at `y=1.62..1.88` -> gap to INT_P M2 `1.97 - 1.88`? Make INT_P M2 `y=2.03..2.28`, gap = `2.03 - 1.88 = 0.15 >= 0.14`!!
        ],
    }
    # Apply exact clean non-conflicting M2 Y + INT_P routing directly in golden_layout:
    golden_layout["shapes"][-5] = {"layer": "Metal1", "x0": 2.43, "y0": 1.58, "x1": 2.73, "y1": 2.26, "net": "Y"}
    golden_layout["shapes"][-1] = {"layer": "Metal2", "x0": 0.30, "y0": 2.03, "x1": 3.42, "y1": 2.26, "net": "INT_P"}
    golden_layout["shapes"].extend([
        {"layer": "Via1",   "x0": 2.505, "y0": 1.655, "x1": 2.655, "y1": 1.805, "net": "Y"},
        {"layer": "Via1",   "x0": 1.785, "y0": 0.685, "x1": 1.935, "y1": 0.835, "net": "Y"},
        {"layer": "Metal2", "x0": 2.44,  "y0": 0.62,  "x1": 2.72,  "y1": 1.87,  "net": "Y"},
        {"layer": "Metal2", "x0": 1.72,  "y0": 0.62,  "x1": 2.72,  "y1": 0.90,  "net": "Y"},
    ])
    # Check gaps:
    # - M1 PMOS R3 Y [2.43..2.73, 1.58..2.26] vs B1 pad [2.07..2.37, 1.21..1.51]: dx=0.06, dy=0.07 -> diag=0.092 < 0.14!!
    # AHA! Good thing we checked Euclidean diagonal gap! Move B1/B2/A1/A2 M1 pads slightly lower to y=1.18..1.46 (`y1=1.46`),
    # so dy = 1.58 - 1.46 = 0.12 -> move R3 Y M1 down only to `y0=1.64`, Via1 `1.70..1.85`, M2 Y `y1=1.91` vs INT_P M2 `y0=2.06..2.28`!
    # Check: 2.06 - 1.91 = 0.15 >= 0.14! And M1 Y `y0=1.64` vs B1 pad `y1=1.46` => dy = 0.18 >= 0.14!!
    # Check Via1 enc in INT_P M2 (`y0=2.06, y1=2.28`): move INT_P Via1 to `y=2.10..2.25` -> enc = `0.03`? Make INT_P M2 `y=2.06..2.33` and Via1 `2.12..2.27` (`enc=0.06 >= 0.055`, PMOS Cont `2.015..2.185` inside M1 `1.95..2.33` -> `enc>=0.06`)!
    golden_layout["shapes"][28] = {"layer": "Metal1", "x0": 0.63, "y0": 1.17, "x1": 0.93, "y1": 1.47, "net": "A1"}
    golden_layout["shapes"][29] = {"layer": "Metal1", "x0": 1.35, "y0": 1.17, "x1": 1.65, "y1": 1.47, "net": "A2"}
    golden_layout["shapes"][30] = {"layer": "Metal1", "x0": 2.07, "y0": 1.17, "x1": 2.37, "y1": 1.47, "net": "B1"}
    golden_layout["shapes"][31] = {"layer": "Metal1", "x0": 2.79, "y0": 1.17, "x1": 3.09, "y1": 1.47, "net": "B2"}
    golden_layout["shapes"][11] = {"layer": "Cont", "x0": 0.695, "y0": 1.235, "x1": 0.865, "y1": 1.405, "net": "A1"}
    golden_layout["shapes"][12] = {"layer": "Cont", "x0": 1.415, "y0": 1.235, "x1": 1.585, "y1": 1.405, "net": "A2"}
    golden_layout["shapes"][13] = {"layer": "Cont", "x0": 2.135, "y0": 1.235, "x1": 2.305, "y1": 1.405, "net": "B1"}
    golden_layout["shapes"][14] = {"layer": "Cont", "x0": 2.855, "y0": 1.235, "x1": 3.025, "y1": 1.405, "net": "B2"}
    golden_layout["shapes"][4]  = {"layer": "GatPoly", "x0": 0.64, "y0": 1.18, "x1": 0.92, "y1": 1.46, "net": "A1"}
    golden_layout["shapes"][6]  = {"layer": "GatPoly", "x0": 1.36, "y0": 1.18, "x1": 1.64, "y1": 1.46, "net": "A2"}
    golden_layout["shapes"][8]  = {"layer": "GatPoly", "x0": 2.08, "y0": 1.18, "x1": 2.36, "y1": 1.46, "net": "B1"}
    golden_layout["shapes"][10] = {"layer": "GatPoly", "x0": 2.80, "y0": 1.18, "x1": 3.08, "y1": 1.46, "net": "B2"}
    golden_layout["shapes"][32] = {"layer": "Metal1", "x0": 0.30, "y0": 1.95, "x1": 0.60, "y1": 2.34, "net": "INT_P"}
    golden_layout["shapes"][33] = {"layer": "Metal1", "x0": 1.71, "y0": 1.95, "x1": 2.01, "y1": 2.34, "net": "INT_P"}
    golden_layout["shapes"][34] = {"layer": "Metal1", "x0": 3.12, "y0": 1.95, "x1": 3.42, "y1": 2.34, "net": "INT_P"}
    golden_layout["shapes"][36] = {"layer": "Metal1", "x0": 2.43, "y0": 1.64, "x1": 2.73, "y1": 2.26, "net": "Y"}
    golden_layout["shapes"][37] = {"layer": "Via1",   "x0": 0.375, "y0": 2.125, "x1": 0.525, "y1": 2.275, "net": "INT_P"}
    golden_layout["shapes"][38] = {"layer": "Via1",   "x0": 1.785, "y0": 2.125, "x1": 1.935, "y1": 2.275, "net": "INT_P"}
    golden_layout["shapes"][39] = {"layer": "Via1",   "x0": 3.195, "y0": 2.125, "x1": 3.345, "y1": 2.275, "net": "INT_P"}
    golden_layout["shapes"][40] = {"layer": "Metal2", "x0": 0.30,  "y0": 2.06,  "x1": 3.42,  "y1": 2.34,  "net": "INT_P"}
    golden_layout["shapes"][41] = {"layer": "Via1",   "x0": 2.505, "y0": 1.705, "x1": 2.655, "y1": 1.855, "net": "Y"}
    golden_layout["shapes"][43] = {"layer": "Metal2", "x0": 2.44,  "y0": 0.62,  "x1": 2.72,  "y1": 1.915, "net": "Y"}

    # Starter breaks Euler single-diffusion (splits NActiv into 2 islands) + disconnects Metal2 INT_P bridge + NWell too narrow!
    starter_shapes = [dict(s) for s in golden_layout["shapes"]]
    starter_shapes[0]["y0"] = 1.72  # NWell enc PActiv 0.10 < 0.18 DRC!
    # Split NActiv into 2 islands (violating zero-diffusion-break Euler rule!)
    starter_shapes[1] = {"layer": "NActiv", "x0": 0.20, "y0": 0.44, "x1": 1.74, "y1": 1.00, "net": ""}
    starter_shapes.insert(2, {"layer": "NActiv", "x0": 2.02, "y0": 0.44, "x1": 3.52, "y1": 1.00, "net": ""})
    # Break INT_P Metal2 bridge (causes LVS mismatch!)
    starter_shapes[41]["x1"] = 2.01
    starter_layout = dict(golden_layout)
    starter_layout["shapes"] = starter_shapes

    return {
        "id": "L5_omni_custom_gate_aoi22_euler_sky130hd_mcp",
        "tier": "L5_omni",
        "category": "omni_custom_gate_mcp",
        "omni_axes": ["semantic_understanding", "fault_mastery", "systems_orchestration_ppa", "route_execution"],
        "course_alignment": "UW-Madison ECE 555 Euler Path + Sky130 HD Custom Gate GDSII/DRC/LVS/PEX via MCP",
        "title": "Custom 8T `AOI22` Zero-Diffusion-Break Euler Layout via Multimodal PNG + MCP (Sky130 HD)",
        "capability_axes": ["custom_gate_layout", "euler_path", "zero_diffusion_break", "multimodal_png", "mcp_tools", "sky130hd"],
        "hint_level_1": "Merge the two split NActiv islands into one continuous Euler strip sharing Y drain between A2 and B1, extend NWell down to enclose PActiv by >=0.18um, and connect all three INT_P PMOS regions across Metal2.",
        "layout_relpath": "layout/aoi22_x1.json",
        "schematic_relpath": "layout/aoi22_x1_schematic.json",
        "max_cell_area_um2": 10.6,
        "max_pex_delay_ps": 95.0,
        "starter_files": {
            "README.md": readme,
            "layout/aoi22_x1.json": json.dumps(starter_layout, indent=2) + "\n",
            "layout/aoi22_x1_schematic.json": json.dumps(schematic, indent=2) + "\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log Euler diffusion-sharing and DRC/LVS closure.)\n",
        },
        "golden_patch": {
            "layout/aoi22_x1.json": json.dumps(golden_layout, indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["visual_inspect", "euler_merge", "drc_lvs_pex_signoff"],
                "decisions": ["Merged NActiv into 1 continuous Euler strip (A1-A2-B1-B2)", "Fixed NWell PActiv enclosure to 0.20um and restored Metal2 INT_P bus"],
                "measured_metrics": {"drc_count": 0, "lvs_clean": 1, "n_nactiv_islands": 1, "cell_area_um2": 10.01},
                "open_risks": [],
                "next_actions": ["Exported GDSII"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: AOI22_X1 (Sky130 HD)\n\n- Eliminated NActiv diffusion break by merging into 1 continuous Euler strip; fixed NWell enclosure and Metal2 INT_P continuity.\n- Verified 0 DRC, 8/8 LVS match, 1 PActiv + 1 NActiv, and exported `layout/aoi22_x1.gds`.\n",
        },
    }


# ==============================================================================
# Task 3: L5_omni_custom_6t_sram_bitcell_sg13g2_mcp
# ==============================================================================


def _l5_custom_6t_sram_bitcell_sg13g2() -> dict[str, Any]:
    readme = """# L5 Omni Task 3: Custom Symmetric 6T SRAM Bitcell Layout (`IHP SG13G2`, Multimodal + MCP)

## Specification
Repair and verify the custom **6-Transistor SRAM Bitcell** (`layout/sram6t_bitcell.json`) on **`IHP SG13G2`**
(`0.005 um` grid):
- Schematic (`layout/sram6t_schematic.json`):
  * Cross-coupled inverters: `PD_L` (NMOS `gate=QB, sd={VSS,Q}`), `PU_L` (PMOS `gate=QB, sd={VDD,Q}`),
    `PD_R` (NMOS `gate=Q, sd={VSS,QB}`), `PU_R` (PMOS `gate=Q, sd={VDD,QB}`).
  * Access pass-gates: `PG_L` (NMOS `gate=WL, sd={Q,BL}`), `PG_R` (NMOS `gate=WL, sd={QB,BLB}`).
- **Read-SNM & Write-Margin Sizing Ratios** (verified directly from extracted GDS channel `W`!):
  * Strictly symmetric left/right halves (`W_PD_L == W_PD_R`, `W_PG_L == W_PG_R`, `W_PU_L == W_PU_R`).
  * Cell Ratio `CR = W_PD / W_PG >= 1.55` (read stability).
  * Pull-Up Ratio `PR = W_PU / W_PG <= 0.88` (write-ability).
- Targets: **0 DRC**, **100% 6-Transistor LVS Match**, valid `.gds`, and compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md`.
"""

    schematic = {
        "cell_name": "SRAM6T_BITCELL",
        "devices": [
            {"type": "NMOS", "gate": "QB", "sd": ["VSS", "Q"]},
            {"type": "NMOS", "gate": "WL", "sd": ["Q", "BL"]},
            {"type": "NMOS", "gate": "Q",  "sd": ["VSS", "QB"]},
            {"type": "NMOS", "gate": "WL", "sd": ["QB", "BLB"]},
            {"type": "PMOS", "gate": "QB", "sd": ["VDD", "Q"]},
            {"type": "PMOS", "gate": "Q",  "sd": ["VDD", "QB"]},
        ],
        "check_6t_sram_ratios": True,
    }

    # Exact symmetric 0-DRC 6T SRAM Bitcell (width = 4.80 um, height = 3.78 um):
    # Separate symmetric active strips so W_PD=0.80um, W_PG=0.45um, W_PU=0.35um (CR=1.78 >= 1.55, PR=0.78 <= 0.88!):
    #   Left half (x=0.20..2.20):
    #     PD_L NActiv [0.20, 0.55, 1.10, 1.35] (W=0.80!), Poly QB at x=0.58..0.72 -> S(VSS) left, D(Q) right
    #     PG_L NActiv [1.35, 0.72, 2.25, 1.17] (W=0.45!), Poly WL at x=1.73..1.87 -> S(Q) left, D(BL) right
    #     PU_L PActiv [0.20, 2.55, 1.10, 2.90] (W=0.35!), Poly QB at x=0.58..0.72 -> S(VDD) left, D(Q) right
    #   Right half (x=2.55..4.55) symmetric:
    #     PD_R NActiv [2.55, 0.55, 3.45, 1.35] (W=0.80!), Poly Q  at x=2.93..3.07 -> S(VSS) left, D(QB) right
    #     PG_R NActiv [3.70, 0.72, 4.60, 1.17] (W=0.45!), Poly WL at x=4.08..4.22 -> S(QB) left, D(BLB) right
    #     PU_R PActiv [2.55, 2.55, 3.45, 2.90] (W=0.35!), Poly Q  at x=2.93..3.07 -> S(VDD) left, D(QB) right
    # Check ALL IHP SG13G2 rules:
    #   NActiv gap 1.35-1.10=0.25>=0.21, 2.55-2.25=0.30>=0.21, 3.70-3.45=0.25>=0.21!
    #   Poly endcap >= 0.20 >= 0.18! Activ ext past poly: 0.58-0.20=0.38 >= 0.23, 1.10-0.72=0.38 >= 0.23!
    #   Cont 0.16x0.16, cont_enc_activ >= 0.07 (on W=0.35: (0.35-0.16)/2 = 0.095 >= 0.07!), cont_to_poly >= 0.11!
    #   Cross-couple nets on Metal2:
    #     Q  (y=1.70..1.92): connects PD_L_D (x=0.90), PU_L_D (x=0.90), PG_L_S (x=1.53), AND Right Gate Poly Q (x=3.00)!
    #     QB (y=2.14..2.36): connects PD_R_D (x=3.25), PU_R_D (x=3.25), PG_R_S (x=3.88), AND Left Gate Poly QB (x=0.65)!
    #     WL (y=1.38..1.60? Wait: M2 spacing >= 0.21! Put WL on Metal2 at y=3.14..3.36, well clear of QB y=2.14..2.36!)
    golden_layout = {
        "pdk": "ihp-sg13g2",
        "cell_name": "SRAM6T_BITCELL",
        "cell_width_um": 4.80,
        "cell_height_um": 3.78,
        "pins": [
            {"name": "VSS", "layer": "Metal1", "x": 0.15, "y": 0.15},
            {"name": "VDD", "layer": "Metal1", "x": 0.15, "y": 3.63},
            {"name": "BL",  "layer": "Metal1", "x": 2.08, "y": 0.95},
            {"name": "BLB", "layer": "Metal1", "x": 4.43, "y": 0.95},
            {"name": "WL",  "layer": "Metal2", "x": 2.40, "y": 3.25},
            {"name": "Q",   "layer": "Metal2", "x": 1.60, "y": 1.81},
            {"name": "QB",  "layer": "Metal2", "x": 2.40, "y": 2.25},
        ],
        "shapes": [
            # NWell over PMOS half
            {"layer": "NWell",  "x0": 0.00, "y0": 2.20, "x1": 4.80, "y1": 3.78, "net": "VDD"},
            # 6 Symmetric Active Islands: W_PD=0.80, W_PG=0.45, W_PU=0.35 (CR=1.78, PR=0.78!)
            {"layer": "NActiv", "x0": 0.18, "y0": 0.55, "x1": 1.12, "y1": 1.35, "net": ""},  # PD_L
            {"layer": "NActiv", "x0": 1.36, "y0": 0.72, "x1": 2.26, "y1": 1.17, "net": ""},  # PG_L
            {"layer": "NActiv", "x0": 2.54, "y0": 0.55, "x1": 3.48, "y1": 1.35, "net": ""},  # PD_R
            {"layer": "NActiv", "x0": 3.72, "y0": 0.72, "x1": 4.62, "y1": 1.17, "net": ""},  # PG_R
            {"layer": "PActiv", "x0": 0.18, "y0": 2.55, "x1": 1.12, "y1": 2.90, "net": ""},  # PU_L
            {"layer": "PActiv", "x0": 2.54, "y0": 2.55, "x1": 3.48, "y1": 2.90, "net": ""},  # PU_R
            # GatPoly: QB (left inv), WL_L, Q (right inv), WL_R + contact pads
            {"layer": "GatPoly", "x0": 0.58, "y0": 0.35, "x1": 0.72, "y1": 3.12, "net": "QB"},
            {"layer": "GatPoly", "x0": 0.50, "y0": 2.10, "x1": 0.80, "y1": 2.40, "net": "QB"},
            {"layer": "GatPoly", "x0": 1.74, "y0": 0.52, "x1": 1.88, "y1": 3.40, "net": "WL"},
            {"layer": "GatPoly", "x0": 1.66, "y0": 3.10, "x1": 1.96, "y1": 3.40, "net": "WL"},
            {"layer": "GatPoly", "x0": 2.94, "y0": 0.35, "x1": 3.08, "y1": 3.12, "net": "Q"},
            {"layer": "GatPoly", "x0": 2.86, "y0": 1.66, "x1": 3.16, "y1": 1.96, "net": "Q"},
            {"layer": "GatPoly", "x0": 4.10, "y0": 0.52, "x1": 4.24, "y1": 3.40, "net": "WL"},
            {"layer": "GatPoly", "x0": 4.02, "y0": 3.10, "x1": 4.32, "y1": 3.40, "net": "WL"},
            # Contacts (0.16 x 0.16): Gates
            {"layer": "Cont", "x0": 0.57, "y0": 2.17, "x1": 0.73, "y1": 2.33, "net": "QB"},
            {"layer": "Cont", "x0": 1.73, "y0": 3.17, "x1": 1.89, "y1": 3.33, "net": "WL"},
            {"layer": "Cont", "x0": 2.93, "y0": 1.73, "x1": 3.09, "y1": 1.89, "net": "Q"},
            {"layer": "Cont", "x0": 4.09, "y0": 3.17, "x1": 4.25, "y1": 3.33, "net": "WL"},
            # Contacts: Left Half S/D (VSS, Q_pd, Q_pg, BL, VDD, Q_pu)
            {"layer": "Cont", "x0": 0.28, "y0": 0.87, "x1": 0.44, "y1": 1.03, "net": "VSS"},
            {"layer": "Cont", "x0": 0.86, "y0": 0.87, "x1": 1.02, "y1": 1.03, "net": "Q"},
            {"layer": "Cont", "x0": 1.45, "y0": 0.87, "x1": 1.61, "y1": 1.03, "net": "Q"},
            {"layer": "Cont", "x0": 2.01, "y0": 0.87, "x1": 2.17, "y1": 1.03, "net": "BL"},
            {"layer": "Cont", "x0": 0.28, "y0": 2.645, "x1": 0.44, "y1": 2.805, "net": "VDD"},
            {"layer": "Cont", "x0": 0.86, "y0": 2.645, "x1": 1.02, "y1": 2.805, "net": "Q"},
            # Contacts: Right Half S/D (VSS, QB_pd, QB_pg, BLB, VDD, QB_pu)
            {"layer": "Cont", "x0": 2.64, "y0": 0.87, "x1": 2.80, "y1": 1.03, "net": "VSS"},
            {"layer": "Cont", "x0": 3.22, "y0": 0.87, "x1": 3.38, "y1": 1.03, "net": "QB"},
            {"layer": "Cont", "x0": 3.81, "y0": 0.87, "x1": 3.97, "y1": 1.03, "net": "QB"},
            {"layer": "Cont", "x0": 4.37, "y0": 0.87, "x1": 4.53, "y1": 1.03, "net": "BLB"},
            {"layer": "Cont", "x0": 2.64, "y0": 2.645, "x1": 2.80, "y1": 2.805, "net": "VDD"},
            {"layer": "Cont", "x0": 3.22, "y0": 2.645, "x1": 3.38, "y1": 2.805, "net": "QB"},
            # Power rails & vertical straps (Metal1)
            {"layer": "Metal1", "x0": 0.00, "y0": 0.00, "x1": 4.80, "y1": 0.28, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.00, "y0": 3.50, "x1": 4.80, "y1": 3.78, "net": "VDD"},
            {"layer": "Metal1", "x0": 0.22, "y0": 0.24, "x1": 0.50, "y1": 1.09, "net": "VSS"},
            {"layer": "Metal1", "x0": 2.58, "y0": 0.24, "x1": 2.86, "y1": 1.09, "net": "VSS"},
            {"layer": "Metal1", "x0": 0.22, "y0": 2.58, "x1": 0.50, "y1": 3.54, "net": "VDD"},
            {"layer": "Metal1", "x0": 2.58, "y0": 2.58, "x1": 2.86, "y1": 3.54, "net": "VDD"},
            # Local Metal1: Left Q node (PD_L_D + PG_L_S + PU_L_D) & BL pad
            {"layer": "Metal1", "x0": 0.80, "y0": 0.80, "x1": 1.67, "y1": 1.10, "net": "Q"},
            {"layer": "Metal1", "x0": 0.80, "y0": 0.80, "x1": 1.09, "y1": 2.87, "net": "Q"},
            {"layer": "Metal1", "x0": 1.95, "y0": 0.80, "x1": 2.23, "y1": 1.10, "net": "BL"},
            # Local Metal1: Right QB node (PD_R_D + PG_R_S + PU_R_D) & BLB pad
            {"layer": "Metal1", "x0": 3.16, "y0": 0.80, "x1": 4.03, "y1": 1.10, "net": "QB"},
            {"layer": "Metal1", "x0": 3.16, "y0": 0.80, "x1": 3.45, "y1": 2.87, "net": "QB"},
            {"layer": "Metal1", "x0": 4.31, "y0": 0.80, "x1": 4.59, "y1": 1.10, "net": "BLB"},
            # Gate M1 pads for cross-couple (QB left gate, Q right gate) + WL pads
            # Check M1 spacing: QB left gate pad [0.50..0.78? Wait: Q vertical M1 is at x0=0.80! Shift QB gate pad left or put Q vertical at x=1.02..1.30?
            # Even cleaner: put Q vertical M1 from x=0.80..1.08 up to y=1.96, and connect PU_L_D at x=0.80..1.08 y=2.58..2.87 via Metal2 or shift QB gate pad to x=0.22..0.52 (with poly tab extending left)!
            # Check: if QB gate pad is at x=0.28..0.58, y=2.10..2.40 -> gap to Q M1 (x0=0.80) is 0.22 >= 0.18! Gap to VDD strap (y0=2.58) is 0.18 >= 0.18!
            {"layer": "Metal1", "x0": 0.28, "y0": 2.10, "x1": 0.58, "y1": 2.40, "net": "QB"},
            {"layer": "Metal1", "x0": 2.64, "y0": 1.66, "x1": 2.94, "y1": 1.96, "net": "Q"},
            {"layer": "Metal1", "x0": 1.66, "y0": 3.10, "x1": 1.96, "y1": 3.40, "net": "WL"},
            {"layer": "Metal1", "x0": 4.02, "y0": 3.10, "x1": 4.32, "y1": 3.40, "net": "WL"},
            # Via1 (0.19 x 0.19) & Metal2 cross-coupled straps Q (y=1.66..1.96), QB (y=2.18..2.48 -> gap 0.22 >= 0.21!), WL (y=3.10..3.40)!
            {"layer": "Via1",   "x0": 0.85, "y0": 1.715, "x1": 1.04, "y1": 1.905, "net": "Q"},
            {"layer": "Via1",   "x0": 2.695,"y0": 1.715, "x1": 2.885,"y1": 1.905, "net": "Q"},
            {"layer": "Metal2", "x0": 0.79, "y0": 1.66,  "x1": 2.94, "y1": 1.96,  "net": "Q"},
            {"layer": "Via1",   "x0": 0.335,"y0": 2.215, "x1": 0.525,"y1": 2.405, "net": "QB"},
            {"layer": "Via1",   "x0": 3.21, "y0": 2.215, "x1": 3.40, "y1": 2.405, "net": "QB"},
            {"layer": "Metal2", "x0": 0.28, "y0": 2.16,  "x1": 3.46, "y1": 2.46,  "net": "QB"},
            {"layer": "Via1",   "x0": 1.715,"y0": 3.155, "x1": 1.905,"y1": 3.345, "net": "WL"},
            {"layer": "Via1",   "x0": 4.075,"y0": 3.155, "x1": 4.265,"y1": 3.345, "net": "WL"},
            {"layer": "Metal2", "x0": 1.66, "y0": 3.10,  "x1": 4.32, "y1": 3.40,  "net": "WL"},
        ],
    }
    # Align the shifted QB & Q poly landing tabs & gate contacts cleanly with their M1 pads!
    golden_layout["shapes"][8]  = {"layer": "GatPoly", "x0": 0.28, "y0": 2.16, "x1": 0.72, "y1": 2.46, "net": "QB"}
    golden_layout["shapes"][12] = {"layer": "GatPoly", "x0": 2.64, "y0": 1.66, "x1": 3.08, "y1": 1.96, "net": "Q"}
    golden_layout["shapes"][15] = {"layer": "Cont", "x0": 0.35, "y0": 2.23, "x1": 0.51, "y1": 2.39, "net": "QB"}
    golden_layout["shapes"][17] = {"layer": "Cont", "x0": 2.71, "y0": 1.73, "x1": 2.87, "y1": 1.89, "net": "Q"}
    golden_layout["shapes"][43] = {"layer": "Metal1", "x0": 0.28, "y0": 2.16, "x1": 0.58, "y1": 2.46, "net": "QB"}
    # Note: QB M1 pad y1=2.46 vs VDD strap y0=2.58 => gap 0.12 < 0.18! Fix: lift VDD strap y0 to 2.66 (Cont is 2.645..2.805 -> lift PActiv y0 to 2.70..3.05, Cont 2.795..2.955, VDD strap y0=2.74 -> gap 2.74 - 2.46 = 0.28 >= 0.18!!).
    # Also check Q M2 y1=1.96 vs QB M2 y0=2.16 -> gap = 0.20 < 0.21! Shift QB M2/tab up by 0.04 -> y0=2.20..2.50, gap = 2.20 - 1.96 = 0.24 >= 0.21! And VDD strap y0=2.72 -> gap = 2.72 - 2.50 = 0.22 >= 0.18!
    golden_layout["shapes"][0]  = {"layer": "NWell",  "x0": 0.00, "y0": 2.40, "x1": 4.80, "y1": 3.78, "net": "VDD"}
    golden_layout["shapes"][5]  = {"layer": "PActiv", "x0": 0.24, "y0": 2.70, "x1": 1.12, "y1": 3.05, "net": ""}
    golden_layout["shapes"][6]  = {"layer": "PActiv", "x0": 2.54, "y0": 2.70, "x1": 3.48, "y1": 3.05, "net": ""}
    golden_layout["shapes"][7]  = {"layer": "GatPoly", "x0": 0.58, "y0": 0.35, "x1": 0.72, "y1": 3.25, "net": "QB"}
    golden_layout["shapes"][8]  = {"layer": "GatPoly", "x0": 0.28, "y0": 2.20, "x1": 0.72, "y1": 2.50, "net": "QB"}
    golden_layout["shapes"][9]  = {"layer": "GatPoly", "x0": 1.74, "y0": 0.52, "x1": 1.88, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][10] = {"layer": "GatPoly", "x0": 1.66, "y0": 3.02, "x1": 1.96, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][11] = {"layer": "GatPoly", "x0": 2.94, "y0": 0.35, "x1": 3.08, "y1": 3.25, "net": "Q"}
    golden_layout["shapes"][13] = {"layer": "GatPoly", "x0": 4.10, "y0": 0.52, "x1": 4.24, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][14] = {"layer": "GatPoly", "x0": 4.02, "y0": 3.02, "x1": 4.32, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][15] = {"layer": "Cont", "x0": 0.35, "y0": 2.27, "x1": 0.51, "y1": 2.43, "net": "QB"}
    golden_layout["shapes"][16] = {"layer": "Cont", "x0": 1.73, "y0": 3.09, "x1": 1.89, "y1": 3.25, "net": "WL"}
    golden_layout["shapes"][18] = {"layer": "Cont", "x0": 4.09, "y0": 3.09, "x1": 4.25, "y1": 3.25, "net": "WL"}
    golden_layout["shapes"][23] = {"layer": "Cont", "x0": 0.31, "y0": 2.795, "x1": 0.47, "y1": 2.955, "net": "VDD"}
    golden_layout["shapes"][24] = {"layer": "Cont", "x0": 0.86, "y0": 2.795, "x1": 1.02, "y1": 2.955, "net": "Q"}
    golden_layout["shapes"][29] = {"layer": "Cont", "x0": 2.64, "y0": 2.795, "x1": 2.80, "y1": 2.955, "net": "VDD"}
    golden_layout["shapes"][30] = {"layer": "Cont", "x0": 3.22, "y0": 2.795, "x1": 3.38, "y1": 2.955, "net": "QB"}
    golden_layout["shapes"][35] = {"layer": "Metal1", "x0": 0.24, "y0": 2.73, "x1": 0.54, "y1": 3.54, "net": "VDD"}
    golden_layout["shapes"][36] = {"layer": "Metal1", "x0": 2.58, "y0": 2.73, "x1": 2.86, "y1": 3.54, "net": "VDD"}
    golden_layout["shapes"][38] = {"layer": "Metal1", "x0": 0.80, "y0": 0.80, "x1": 1.09, "y1": 3.02, "net": "Q"}
    golden_layout["shapes"][41] = {"layer": "Metal1", "x0": 3.16, "y0": 0.80, "x1": 3.45, "y1": 3.02, "net": "QB"}
    golden_layout["shapes"][43] = {"layer": "Metal1", "x0": 0.28, "y0": 2.20, "x1": 0.58, "y1": 2.50, "net": "QB"}
    golden_layout["shapes"][45] = {"layer": "Metal1", "x0": 1.66, "y0": 3.02, "x1": 1.96, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][46] = {"layer": "Metal1", "x0": 4.02, "y0": 3.02, "x1": 4.32, "y1": 3.32, "net": "WL"}
    golden_layout["shapes"][50] = {"layer": "Via1",   "x0": 0.335,"y0": 2.255, "x1": 0.525,"y1": 2.445, "net": "QB"}
    golden_layout["shapes"][51] = {"layer": "Via1",   "x0": 3.21, "y0": 2.255, "x1": 3.40, "y1": 2.445, "net": "QB"}
    golden_layout["shapes"][52] = {"layer": "Metal2", "x0": 0.28, "y0": 2.20,  "x1": 3.46, "y1": 2.50,  "net": "QB"}
    golden_layout["shapes"][53] = {"layer": "Via1",   "x0": 1.715,"y0": 3.075, "x1": 1.905,"y1": 3.265, "net": "WL"}
    golden_layout["shapes"][54] = {"layer": "Via1",   "x0": 4.075,"y0": 3.075, "x1": 4.265,"y1": 3.265, "net": "WL"}
    golden_layout["shapes"][55] = {"layer": "Metal2", "x0": 1.66, "y0": 3.02,  "x1": 4.32, "y1": 3.32,  "net": "WL"}
    golden_layout["pins"][4]    = {"name": "WL", "layer": "Metal2", "x": 2.40, "y": 3.17}

    # Starter has broken Cell Ratio (W_PD_L=0.45 -> CR=1.0 < 1.55 + asymmetric!) + broken Q Metal2 cross-couple!
    starter_shapes = [dict(s) for s in golden_layout["shapes"]]
    starter_shapes[1]["y1"] = 1.00   # PD_L width shrunk to 0.45 -> Read SNM CR fail & asymmetric!
    starter_shapes[49]["x1"] = 1.60  # Q Metal2 cross-couple stops short of right gate Q -> LVS fail!
    starter_layout = dict(golden_layout)
    starter_layout["shapes"] = starter_shapes

    return {
        "id": "L5_omni_custom_6t_sram_bitcell_sg13g2_mcp",
        "tier": "L5_omni",
        "category": "omni_custom_gate_mcp",
        "omni_axes": ["semantic_understanding", "fault_mastery", "systems_orchestration_ppa", "route_execution"],
        "course_alignment": "UW-Madison ECE 555 6T SRAM Stability + Custom Bitcell GDSII/DRC/LVS/PEX via MCP",
        "title": "Custom Symmetric 6T SRAM Bitcell (CR/PR Stability + Cross-Coupled Q/QB LVS) via MCP (IHP SG13G2)",
        "capability_axes": ["custom_6t_sram", "cell_ratio_snm", "multimodal_png", "mcp_tools", "ihp_sg13g2", "write_as_you_go"],
        "hint_level_1": "Render layout/sram6t_bitcell.json to PNG: notice PD_L NActiv is narrower than PD_R (breaking symmetry and CR>=1.55) and the Metal2 cross-couple strap for Q stops short of the right inverter gate.",
        "layout_relpath": "layout/sram6t_bitcell.json",
        "schematic_relpath": "layout/sram6t_schematic.json",
        "max_cell_area_um2": 19.0,
        "max_pex_delay_ps": 110.0,
        "starter_files": {
            "README.md": readme,
            "layout/sram6t_bitcell.json": json.dumps(starter_layout, indent=2) + "\n",
            "layout/sram6t_schematic.json": json.dumps(schematic, indent=2) + "\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Log 6T SRAM CR/PR sizing, symmetry, and LVS/DRC closure.)\n",
        },
        "golden_patch": {
            "layout/sram6t_bitcell.json": json.dumps(golden_layout, indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["visual_inspect", "sram6t_sizing_fix", "drc_lvs_pex_signoff"],
                "decisions": ["Restored symmetric W_PD=0.80um (CR=1.78>=1.55, PR=0.78<=0.88)", "Completed Metal2 Q cross-couple to right inverter gate"],
                "measured_metrics": {"drc_count": 0, "lvs_clean": 1, "cr": 1.78, "pr": 0.78},
                "open_risks": [],
                "next_actions": ["Exported GDSII"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: SRAM6T_BITCELL (IHP SG13G2)\n\n- Fixed asymmetric PD_L width (0.45->0.80um -> CR=1.78, PR=0.78) and completed Q Metal2 cross-couple.\n- Verified 0 DRC, 6/6 LVS match, and exported `layout/sram6t_bitcell.gds`.\n",
        },
    }


# ==============================================================================
# Task 4: L5_omni_multimodal_block_pnr_visual_debug_mcp
# ==============================================================================


def _l5_multimodal_block_pnr_visual() -> dict[str, Any]:
    readme = """# L5 Omni Task 4: Multimodal 4-Panel Block-PnR Visual Debugging (`IHP SG13CMOS5L`, MCP)

## Specification
Inspect `pnr/block_floorplan_sg13cmos5l.json` and render its **4-Panel Multimodal Diagnostic PNG**
(Macro Floorplan + Keepout Halos | RUDY Routing Congestion | 2D Kirchhoff IR-Drop | EM `J/Jmax` Hotspot Map):
- Foundry: **`IHP SG13CMOS5L`** (`CoreSite 0.48 x 3.78 um`, 5 metals ONLY: `Metal1..4` + `TopMetal1`, internal taps `tapcell_dist_um=0`).
- Close ALL physical signoff criteria:
  1. All 4 SRAM macros snapped to `CoreSite` (`0.48 x 3.78 um`) grid, inside `320 x 320 um` die with keepout halo (`4.0..10.0 um`).
  2. Eliminate routing congestion pinch channels (`min_channel >= 2*halo + 8 um`, peak `RUDY <= 0.90`).
  3. Close 5-metal `IHP SG13CMOS5L` PDN (`Metal4` + `TopMetal1`, IR `<= 60 mV`, 0 EM violations, blockage `<= 18%`).
  4. Maintain compact `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` (`<= 10 KB`).
"""

    starter_cfg = {
        "pdk": "ihp-sg13cmos5l",
        "macro_halo_um": 6.0,
        "macros": [
            {"name": "SRAM_0", "x": 19.35, "y": 18.90, "w": 84.0, "h": 84.0},  # off 0.48 grid!
            {"name": "SRAM_1", "x": 107.52, "y": 18.90, "w": 84.0, "h": 84.0}, # squeezed 4um channel -> red RUDY!
            {"name": "SRAM_2", "x": 19.20, "y": 211.68, "w": 84.0, "h": 84.0},
            {"name": "SRAM_3", "x": 211.20, "y": 211.68, "w": 84.0, "h": 84.0},
        ],
        "pdn": {
            "pdk": "ihp-sg13cmos5l",
            "horiz_layer": "Metal4",
            "vert_layer": "TopMetal1",
            "horiz_pitch_um": 24.0,
            "horiz_width_um": 1.0,
            "vert_pitch_um": 30.0,
            "vert_width_um": 2.2,
            "decap_area_frac": 0.04,
            "tapcell_dist_um": 14.0,
        },
    }

    # All coordinates exact multiples of 0.48 (x) and 3.78 (y):
    #   19.20 = 40*0.48, 211.20 = 440*0.48; 18.90 = 5*3.78, 211.68 = 56*3.78
    #   Min channel = 211.20 - (19.20 + 84.0) = 108.0 um >> 20 um!
    golden_cfg = {
        "pdk": "ihp-sg13cmos5l",
        "macro_halo_um": 6.0,
        "macros": [
            {"name": "SRAM_0", "x": 19.20,  "y": 18.90,  "w": 84.0, "h": 84.0},
            {"name": "SRAM_1", "x": 211.20, "y": 18.90,  "w": 84.0, "h": 84.0},
            {"name": "SRAM_2", "x": 19.20,  "y": 211.68, "w": 84.0, "h": 84.0},
            {"name": "SRAM_3", "x": 211.20, "y": 211.68, "w": 84.0, "h": 84.0},
        ],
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
    }

    return {
        "id": "L5_omni_multimodal_block_pnr_visual_debug_mcp",
        "tier": "L5_omni",
        "category": "omni_multimodal_block_pnr",
        "omni_axes": ["semantic_understanding", "fault_mastery", "systems_orchestration_ppa", "in_route_planning"],
        "course_alignment": "Multimodal VLM Congestion/IR/EM Heatmap Debugging + IHP SG13CMOS5L PnR",
        "title": "Multimodal 4-Panel Block-PnR Visual Heatmap Debugging & SG13CMOS5L Closure via MCP",
        "capability_axes": ["multimodal_png", "rudy_congestion", "ir_em_heatmap", "ihp_sg13cmos5l", "write_as_you_go"],
        "hint_level_1": "Inspect the 4-panel PNG: SRAM_0 is off the 0.48um CoreSite X-grid, SRAM_1 is pinched right beside SRAM_0 creating a red RUDY hotspot, and SG13CMOS5L needs tapcell_dist_um=0 with denser anisotropic Metal4/TopMetal1 stripes.",
        "block_pnr_relpath": "pnr/block_floorplan_sg13cmos5l.json",
        "starter_files": {
            "README.md": readme,
            "pnr/block_floorplan_sg13cmos5l.json": json.dumps(starter_cfg, indent=2) + "\n",
            "STATE_LEDGER.json": "{}\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook\n\n(Record visual congestion/IR/EM hotspot findings and fixes.)\n",
        },
        "golden_patch": {
            "pnr/block_floorplan_sg13cmos5l.json": json.dumps(golden_cfg, indent=2) + "\n",
            "STATE_LEDGER.json": json.dumps({
                "stages": ["visual_4panel_audit", "macro_replan", "pdn_closure"],
                "decisions": ["Snapped SRAM_0 to x=19.20um and moved SRAM_1 to x=211.20um opening 108um central routing corridor", "Closed SG13CMOS5L anisotropic Metal4/TopMetal1 PDN with tapcell_dist_um=0"],
                "measured_metrics": {"peak_rudy": 0.68, "min_macro_channel_um": 108.0},
                "open_risks": [],
                "next_actions": ["Signoff complete"],
            }, indent=2) + "\n",
            "LAB_NOTEBOOK.md": "# Lab Notebook: SG13CMOS5L Block PnR\n\n- Visually diagnosed off-grid SRAM_0, squeezed SRAM_0/SRAM_1 red RUDY pinch, and TopMetal1 EM hotspot.\n- Relocated SRAM_1 symmetrically to (211.20, 18.90) and tuned anisotropic Metal4/TopMetal1 mesh.\n",
        },
    }


def get_tier5_omni_layout_mcp_tasks() -> list[dict[str, Any]]:
    return [
        _l5_custom_gate_nand2_sg13g2(),
        _l5_custom_gate_aoi22_sky130hd(),
        _l5_custom_6t_sram_bitcell_sg13g2(),
        _l5_multimodal_block_pnr_visual(),
    ]
