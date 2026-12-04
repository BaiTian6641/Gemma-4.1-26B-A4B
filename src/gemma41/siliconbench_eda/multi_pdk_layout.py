"""Multi-PDK Full-Layout, DRC/Site-Grid, and 2D Kirchhoff PDN Signoff Engine & Tasks
covering 3 real manufacturable open-source PDKs (`sky130hd`, `ihp-sg13g2`, `ihp-sg13cmos5l`):
1. `sky130hd`       — SkyWater 130nm HD (1.80V, met1..met5, 0.46x2.72um unithd, tapcell=13um)
2. `ihp-sg13g2`     — IHP 130nm SiGe BiCMOS (1.20V, Metal1..5 + thick TopMetal1/TopMetal2 18/11 mOhm/sq, 0.48x3.78um CoreSite, internal taps)
3. `ihp-sg13cmos5l` — IHP 130nm Pure CMOS 5-Metal (1.20V, Metal1..4 + TopMetal1 ONLY, NO Metal5/TopMetal2/MIM, 0.48x3.78um CoreSite, internal taps)
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from gemma41.chip_layout_multimodal_rsi import (
    DeterministicOpenRoadSandbox,
    PDK_PHYSICS_PARAMS,
    ParametricChipLayoutTaskGenerator,
    compute_channel_width_lower_bound,
    parse_parametric_tcl_policy,
)

PDK_FOUNDRY_SPECS: dict[str, dict[str, Any]] = {
    "sky130hd": {
        "display_name": "SkyWater Sky130 HD (130nm CMOS)",
        "vdd_v": 1.80,
        "site_name": "unithd",
        "site_w_um": 0.46,
        "site_h_um": 2.72,
        "requires_external_tapcells": True,
        "tapcell_max_dist_um": 14.0,
        "metal_layers": ("met1", "met2", "met3", "met4", "met5"),
        "pdn_layers_allowed": ("met4", "met5"),
        "sheet_r_ohm_sq": {"met1": 0.125, "met2": 0.125, "met3": 0.047, "met4": 0.095, "met5": 0.0285},
        "em_limit_ma_per_um": {"met4": 1.35, "met5": 2.20},
        "ir_limit_pct_vdd": 5.0,
        "max_blockage_pct": 18.0,
        "has_mim_cap": True,
    },
    "ihp-sg13g2": {
        "display_name": "IHP SG13G2 (130nm SiGe BiCMOS, 7-Metal w/ TopMetal1+TopMetal2)",
        "vdd_v": 1.20,
        "site_name": "CoreSite",
        "site_w_um": 0.48,
        "site_h_um": 3.78,
        "requires_external_tapcells": False,
        "tapcell_max_dist_um": 0.0,
        "metal_layers": ("Metal1", "Metal2", "Metal3", "Metal4", "Metal5", "TopMetal1", "TopMetal2"),
        "pdn_layers_allowed": ("Metal4", "Metal5", "TopMetal1", "TopMetal2"),
        "sheet_r_ohm_sq": {
            "Metal1": 0.110, "Metal2": 0.088, "Metal3": 0.088,
            "Metal4": 0.095, "Metal5": 0.095, "TopMetal1": 0.018, "TopMetal2": 0.011,
        },
        "em_limit_ma_per_um": {"Metal4": 1.25, "Metal5": 1.25, "TopMetal1": 2.40, "TopMetal2": 3.20},
        "ir_limit_pct_vdd": 5.0,
        "max_blockage_pct": 18.0,
        "has_mim_cap": True,
    },
    "ihp-sg13cmos5l": {
        "display_name": "IHP SG13CMOS5L (130nm Pure CMOS, 5-Metal ONLY: Metal1..4 + TopMetal1)",
        "vdd_v": 1.20,
        "site_name": "CoreSite",
        "site_w_um": 0.48,
        "site_h_um": 3.78,
        "requires_external_tapcells": False,
        "tapcell_max_dist_um": 0.0,
        "metal_layers": ("Metal1", "Metal2", "Metal3", "Metal4", "TopMetal1"),
        "pdn_layers_allowed": ("Metal3", "Metal4", "TopMetal1"),
        "sheet_r_ohm_sq": {"Metal1": 0.110, "Metal2": 0.088, "Metal3": 0.088, "Metal4": 0.095, "TopMetal1": 0.018},
        "em_limit_ma_per_um": {"Metal3": 1.20, "Metal4": 1.25, "TopMetal1": 2.40},
        "ir_limit_pct_vdd": 5.0,
        "max_blockage_pct": 18.0,
        "has_mim_cap": False,
    },
}


def verify_multi_pdk_pdn_mesh(pdk: str, pdn_cfg: dict[str, Any], *, hotspot_scale: float = 1.0) -> dict[str, Any]:
    """Foundry-exact 2D Kirchhoff PDN IR-Drop, Electromigration, Metal-Layer Legality & Track Blockage Verifier
    for `sky130hd`, `ihp-sg13g2`, and `ihp-sg13cmos5l`.
    """
    spec = PDK_FOUNDRY_SPECS[pdk]
    violations: list[str] = []

    h_layer = str(pdn_cfg.get("horiz_layer", "")).strip()
    v_layer = str(pdn_cfg.get("vert_layer", "")).strip()
    if h_layer not in spec["metal_layers"]:
        violations.append(f"ILLEGAL_METAL_LAYER_FOR_{pdk.upper()}:{h_layer}")
    if v_layer not in spec["metal_layers"]:
        violations.append(f"ILLEGAL_METAL_LAYER_FOR_{pdk.upper()}:{v_layer}")
    if h_layer == v_layer and h_layer:
        violations.append(f"SAME_HORIZ_VERT_PDN_LAYER:{h_layer}")
    if h_layer not in spec["pdn_layers_allowed"]:
        violations.append(f"NON_PDN_HORIZ_LAYER:{h_layer}")
    if v_layer not in spec["pdn_layers_allowed"]:
        violations.append(f"NON_PDN_VERT_LAYER:{v_layer}")

    # Check tapcell policy accuracy for the target PDK
    tap_dist = float(pdn_cfg.get("tapcell_dist_um", -1.0))
    if spec["requires_external_tapcells"]:
        if not (2.0 <= tap_dist <= spec["tapcell_max_dist_um"]):
            violations.append(f"MISSING_OR_TOO_SPARSE_TAPCELL:{tap_dist}um")
    else:
        if tap_dist > 0.0:
            violations.append(f"UNNEEDED_EXTERNAL_TAPCELL_ON_IHP:{tap_dist}um")

    try:
        p_h = float(pdn_cfg["horiz_pitch_um"])
        w_h = float(pdn_cfg["horiz_width_um"])
        p_v = float(pdn_cfg["vert_pitch_um"])
        w_v = float(pdn_cfg["vert_width_um"])
        decap = float(pdn_cfg.get("decap_area_frac", 0.05))
    except Exception:
        return {"passed": False, "violations": violations + ["MISSING_PDN_GEOMETRY"], "metrics": {}}

    if min(p_h, p_v) < 4.0 or max(p_h, p_v) > 80.0 or min(w_h, w_v) < 0.4 or max(w_h, w_v) > 12.0:
        violations.append("PDN_PITCH_WIDTH_OOB")
    if w_h >= 0.45 * p_h or w_v >= 0.45 * p_v:
        violations.append("STRIPE_EXCEEDS_45PCT_PITCH")
    if not (0.0 <= decap <= 0.12 + 1e-6):
        violations.append(f"DECAP_OVER_12PCT:{decap:.3f}")

    blockage_pct = 50.0 * ((w_h / max(1e-6, p_h)) + (w_v / max(1e-6, p_v)))
    if blockage_pct > spec["max_blockage_pct"] + 1e-6:
        violations.append(f"ROUTING_BLOCKAGE:{blockage_pct:.1f}%>{spec['max_blockage_pct']}%")

    if violations:
        return {"passed": False, "violations": violations, "metrics": {"blockage_pct": round(blockage_pct, 2)}}

    # Exact 16 x 16 2D Kirchhoff nodal conductance matrix (320um x 320um die, 20um step)
    N = 16
    cell_um = 20.0
    r_sq_h = float(spec["sheet_r_ohm_sq"][h_layer])
    r_sq_v = float(spec["sheet_r_ohm_sq"][v_layer])
    g_h = (w_h / p_h) / r_sq_h
    g_v = (w_v / p_v) / r_sq_v

    dyn_damp = 1.0 - 1.8 * min(0.12, max(0.0, decap))
    # Current demand scales realistically with hotspot load (higher current at 1.2V IHP for same power!)
    v_scale = 1.80 / float(spec["vdd_v"])
    I_grid = np.full((N, N), 0.00042 * hotspot_scale * v_scale, dtype=np.float64)
    I_grid[4:8, 4:8] += 0.0028 * hotspot_scale * v_scale * dyn_damp
    I_grid[10:13, 9:13] += 0.0022 * hotspot_scale * v_scale * dyn_damp

    G = np.zeros((N * N, N * N), dtype=np.float64)
    rhs = np.zeros(N * N, dtype=np.float64)
    for r in range(N):
        for c in range(N):
            idx = r * N + c
            rhs[idx] = I_grid[r, c]
            if r == 0 or r == N - 1 or c == 0 or c == N - 1:
                G[idx, idx] = 55.0
            else:
                diag = 0.0
                for nr, nc, cond in ((r, c - 1, g_h), (r, c + 1, g_h), (r - 1, c, g_v), (r + 1, c, g_v)):
                    G[idx, nr * N + nc] -= cond
                    diag += cond
                G[idx, idx] = diag

    dv = np.linalg.solve(G, rhs).reshape((N, N))
    max_ir_mv = float(np.max(dv) * 1000.0)
    ir_lim_mv = float(spec["vdd_v"]) * (float(spec["ir_limit_pct_vdd"]) / 100.0) * 1000.0

    j_h = float(np.max(np.abs(np.diff(dv, axis=1))) * g_h * 1000.0) / max(1e-6, (cell_um / p_h) * w_h)
    j_v = float(np.max(np.abs(np.diff(dv, axis=0))) * g_v * 1000.0) / max(1e-6, (cell_um / p_v) * w_v)
    em_lim_h = float(spec["em_limit_ma_per_um"][h_layer])
    em_lim_v = float(spec["em_limit_ma_per_um"][v_layer])

    if max_ir_mv > ir_lim_mv + 1e-6:
        violations.append(f"IR_DROP_FAIL:{max_ir_mv:.2f}mV>{ir_lim_mv:.1f}mV")
    if j_h > em_lim_h + 1e-6:
        violations.append(f"EM_FAIL_{h_layer}:{j_h:.3f}>{em_lim_h}mA/um")
    if j_v > em_lim_v + 1e-6:
        violations.append(f"EM_FAIL_{v_layer}:{j_v:.3f}>{em_lim_v}mA/um")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": {
            "pdk": pdk,
            "max_ir_drop_mv": round(max_ir_mv, 2),
            "ir_limit_mv": round(ir_lim_mv, 1),
            "j_h_ma_um": round(j_h, 3),
            "j_v_ma_um": round(j_v, 3),
            "blockage_pct": round(blockage_pct, 2),
        },
    }


def _check_macro_site_snapping(pdk: str, fp: dict[str, Any]) -> list[str]:
    """Verify every macro coordinate (x, y) snaps cleanly to foundry site grid (tolerance 0.02 um)."""
    spec = PDK_FOUNDRY_SPECS[pdk]
    sw, sh = float(spec["site_w_um"]), float(spec["site_h_um"])
    errs: list[str] = []
    for mc in fp.get("macros") or []:
        rx = abs(float(mc["x"]) - round(float(mc["x"]) / sw) * sw)
        ry = abs(float(mc["y"]) - round(float(mc["y"]) / sh) * sh)
        if rx > 0.025 or ry > 0.025:
            errs.append(f"OFF_SITE_GRID:{mc['name']}({mc['x']},{mc['y']})_site=({sw},{sh})")
    return errs


def _snap_tcl_for_pdk(pdk: str, baseline_fp: dict[str, Any], *, util: float, density: float, halo: float) -> str:
    spec = PDK_FOUNDRY_SPECS[pdk]
    sw, sh = float(spec["site_w_um"]), float(spec["site_h_um"])
    lines = [f"initialize_floorplan -utilization {util:.2f} -aspect_ratio 1.0"]
    for idx, mc in enumerate(baseline_fp["macros"]):
        sx = round(float(mc["x"]) / sw) * sw
        sy = round(float(mc["y"]) / sh) * sh
        # Keep strictly inside core bounds
        sx = max(0.0, min(sx, math.floor((baseline_fp["core_w_um"] - mc["w"]) / sw) * sw))
        sy = max(0.0, min(sy, math.floor((baseline_fp["core_h_um"] - mc["h"]) / sh) * sh))
        ori = "E" if (idx % 2 == 0) else "W"
        lines.append(
            f"place_macro -macro_name {mc['name']} -location {{{sx:.2f} {sy:.2f}}} "
            f"-orientation {ori} -halo {{{halo:.2f} {halo:.2f}}}"
        )
    lines.append(f"global_placement -routability_driven -density {density:.2f}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 2 New L1 Foundation Multi-PDK & Full-Custom Standard-Cell Layout Tasks
# ---------------------------------------------------------------------------

def verify_l1_multi_pdk_rules(cand: dict[str, Any]) -> dict[str, Any]:
    viol: list[str] = []
    for pdk in ("sky130hd", "ihp-sg13g2", "ihp-sg13cmos5l"):
        entry = cand.get(pdk)
        if not isinstance(entry, dict):
            viol.append(f"MISSING_PDK:{pdk}")
            continue
        spec = PDK_FOUNDRY_SPECS[pdk]
        p = PDK_PHYSICS_PARAMS[pdk]
        # 1. Snapped macro coordinate near (25.0, 40.0)
        try:
            mx, my = float(entry["snapped_x_um"]), float(entry["snapped_y_um"])
            sw, sh = float(spec["site_w_um"]), float(spec["site_h_um"])
            if abs(mx - round(25.0 / sw) * sw) > 0.02 or abs(my - round(40.0 / sh) * sh) > 0.02:
                viol.append(f"{pdk}:BAD_SITE_SNAP({mx},{my})")
        except Exception:
            viol.append(f"{pdk}:MISSING_SNAP")
        # 2. Tapcell policy
        if bool(entry.get("needs_tapcells")) != bool(spec["requires_external_tapcells"]):
            viol.append(f"{pdk}:WRONG_TAPCELL_POLICY")
        # 3. Legal top two PDN metal layers
        hl = str(entry.get("pdn_horiz_layer", ""))
        vl = str(entry.get("pdn_vert_layer", ""))
        if hl not in spec["pdn_layers_allowed"] or vl not in spec["pdn_layers_allowed"] or hl == vl:
            viol.append(f"{pdk}:ILLEGAL_PDN_LAYERS({hl},{vl})")
        # 4. Macro corridor lower bound for N_nets=28, n_buf=12
        w_exp = compute_channel_width_lower_bound(
            28, float(p["tracks_per_um_h"]), n_buf=12, site_row_width_um=float(p["site_row_width_um"]), drc_keepout_um=float(p["drc_keepout_um"])
        )
        try:
            w_got = float(entry["min_channel_um"])
            if abs(w_got - w_exp) > 0.35:
                viol.append(f"{pdk}:BAD_CHANNEL_WIDTH({w_got:.2f}_vs_{w_exp:.2f})")
        except Exception:
            viol.append(f"{pdk}:MISSING_CHANNEL_WIDTH")
    return {"passed": len(viol) == 0, "score": 1.0 if not viol else 0.0, "violations": viol}


def verify_l1_stdcell_drc_sg13g2(cand: dict[str, Any]) -> dict[str, Any]:
    """Full-custom 9-track `ihp-sg13g2` `CoreSite` (`0.48um x 3.78um`) `NAND2` physical DRC layout check."""
    viol: list[str] = []
    try:
        cell_h = float(cand["cell_height_um"])
        cell_w = float(cand["cell_width_um"])
        poly_pitch = float(cand["poly_pitch_um"])
        m1_pitch = float(cand["m1_y_pitch_um"])
        m1_width = float(cand["m1_width_um"])
        m1_space = float(cand["m1_spacing_um"])
        nwell_enc = float(cand["nwell_enclosure_um"])
        cont_to_poly = float(cand["cont_to_poly_um"])
        rail_w = float(cand["power_rail_width_um"])
        # Foundry rules for IHP SG13G2 130nm CoreSite:
        if abs(cell_h - 3.78) > 0.01:
            viol.append(f"CELL_HEIGHT_NOT_CORESITE:{cell_h}!=3.78")
        if abs(cell_w - round(cell_w / 0.48) * 0.48) > 0.01 or cell_w < 1.44 or cell_w > 2.88:
            viol.append(f"CELL_WIDTH_OFF_SITE_OR_BLOATED:{cell_w}")
        if abs(poly_pitch - 0.48) > 0.01:
            viol.append(f"POLY_PITCH_MISMATCH:{poly_pitch}!=0.48")
        if abs(m1_pitch - 0.42) > 0.01:
            viol.append(f"M1_TRACK_PITCH_MISMATCH:{m1_pitch}!=0.42")
        if m1_width < 0.16 or m1_space < 0.18 or (m1_width + m1_space) > m1_pitch + 0.01:
            viol.append(f"M1_DRC_PITCH_VIOLATION:w={m1_width},s={m1_space}")
        if nwell_enc < 0.31:
            viol.append(f"NWELL_ENCLOSURE_DRC_FAIL:{nwell_enc}<0.31")
        if cont_to_poly < 0.11:
            viol.append(f"CONT_TO_POLY_DRC_FAIL:{cont_to_poly}<0.11")
        if not (0.36 <= rail_w <= 0.60):
            viol.append(f"RAIL_WIDTH_OUT_OF_RANGE:{rail_w}")
    except Exception as exc:
        viol.append(f"MISSING_DRC_FIELD:{exc}")
    return {"passed": len(viol) == 0, "score": 1.0 if not viol else 0.0, "violations": viol}


def get_multi_pdk_tier1_tasks() -> list[dict[str, Any]]:
    golden_rules: dict[str, Any] = {}
    for pdk in ("sky130hd", "ihp-sg13g2", "ihp-sg13cmos5l"):
        sp = PDK_FOUNDRY_SPECS[pdk]
        pp = PDK_PHYSICS_PARAMS[pdk]
        sw, sh = float(sp["site_w_um"]), float(sp["site_h_um"])
        hl, vl = ("met5", "met4") if pdk == "sky130hd" else (("TopMetal2", "TopMetal1") if pdk == "ihp-sg13g2" else ("Metal4", "TopMetal1"))
        w_ch = compute_channel_width_lower_bound(28, float(pp["tracks_per_um_h"]), n_buf=12, site_row_width_um=float(pp["site_row_width_um"]), drc_keepout_um=float(pp["drc_keepout_um"]))
        golden_rules[pdk] = {
            "snapped_x_um": round(round(25.0 / sw) * sw, 3),
            "snapped_y_um": round(round(40.0 / sh) * sh, 3),
            "needs_tapcells": bool(sp["requires_external_tapcells"]),
            "pdn_horiz_layer": hl,
            "pdn_vert_layer": vl,
            "min_channel_um": round(w_ch, 2),
        }

    t1 = {
        "id": "L1_pdk_3stack_site_grid_and_tapcell",
        "tier": "L1_foundation",
        "category": "multi_pdk_rules_signoff",
        "course_alignment": "UW-Madison ECE 755 / OpenROAD Sky130 + IHP SG13G2 + IHP SG13CMOS5L",
        "title": "3-PDK Physical Stackup, Site-Grid Snapping, Tapcell & Corridor Bounds (Sky130HD / SG13G2 / SG13CMOS5L)",
        "capability_axes": ["multi_pdk_layout", "physical_pnr", "drc_signoff"],
        "starter_files": {
            "spec/MULTI_PDK_SPEC.md": (
                "# L1_pdk_3stack_site_grid_and_tapcell\n"
                "Edit `layout/pdk_rules.json` for ALL THREE real open-source PDKs (`sky130hd`, `ihp-sg13g2`, `ihp-sg13cmos5l`):\n"
                "- `sky130hd`: `unithd` site `0.46 x 2.72 um`, `met1..met5`, external tapcells required, `tracks_h=1.45/um`, `keepout=2.0um`.\n"
                "- `ihp-sg13g2`: `CoreSite` `0.48 x 3.78 um`, `Metal1..5 + TopMetal1/TopMetal2`, internal bulk taps (`needs_tapcells=false`), `tracks_h=1.85/um`, `keepout=2.4um`.\n"
                "- `ihp-sg13cmos5l`: `CoreSite` `0.48 x 3.78 um`, `Metal1..4 + TopMetal1` ONLY (NO Metal5/TopMetal2!), internal taps, `tracks_h=1.28/um`, `keepout=2.4um`.\n"
                "For each PDK, snap nominal macro coord `(25.0, 40.0)` to exact site grid, specify legal top horizontal/vertical PDN layers, set `needs_tapcells`, and compute `min_channel_um` for `N_nets=28, n_buf=12`."
            ),
            "layout/pdk_rules.json": json.dumps({k: {"snapped_x_um": 25.0, "snapped_y_um": 40.0, "needs_tapcells": True, "pdn_horiz_layer": "TopMetal2", "pdn_vert_layer": "TopMetal1", "min_channel_um": 10.0} for k in ("sky130hd", "ihp-sg13g2", "ihp-sg13cmos5l")}, indent=2) + "\n",
        },
        "golden_patch": {"layout/pdk_rules.json": json.dumps(golden_rules, indent=2) + "\n"},
        "solution_relpath": "layout/pdk_rules.json",
    }

    t2 = {
        "id": "L1_layout_stdcell_drc_geometry_sg13g2",
        "tier": "L1_foundation",
        "category": "stdcell_layout_drc",
        "course_alignment": "UW-Madison ECE 555 & ECE 755 / IHP SG13G2 Full-Custom Layout",
        "title": "IHP SG13G2 9-Track CoreSite Full-Custom NAND2 Standard-Cell DRC Layout Geometry",
        "capability_axes": ["layout_topology", "drc_signoff", "multi_pdk_layout"],
        "starter_files": {
            "spec/STDCELL_DRC_SPEC.md": (
                "# L1_layout_stdcell_drc_geometry_sg13g2\n"
                "Edit `layout/nand2_drc.json` specifying exact DRC-clean geometry for a 9-track `IHP SG13G2` `CoreSite` (`0.48um x 3.78um`, M1 Y-pitch `0.42um`) `NAND2` standard cell:\n"
                "- `cell_height_um` (`3.78`), `cell_width_um` (exact multiple of `0.48um` in `[1.44, 2.88]`), `poly_pitch_um` (`0.48`), `m1_y_pitch_um` (`0.42`),\n"
                "- `m1_width_um >= 0.16`, `m1_spacing_um >= 0.18` with `m1_width + m1_spacing <= 0.42`,\n"
                "- `nwell_enclosure_um >= 0.31`, `cont_to_poly_um >= 0.11`, `power_rail_width_um` in `[0.36, 0.60]`."
            ),
            "layout/nand2_drc.json": json.dumps({"cell_height_um": 2.72, "cell_width_um": 1.38, "poly_pitch_um": 0.46, "m1_y_pitch_um": 0.46, "m1_width_um": 0.14, "m1_spacing_um": 0.14, "nwell_enclosure_um": 0.18, "cont_to_poly_um": 0.06, "power_rail_width_um": 0.25}, indent=2) + "\n",
        },
        "golden_patch": {
            "layout/nand2_drc.json": json.dumps({"cell_height_um": 3.78, "cell_width_um": 1.92, "poly_pitch_um": 0.48, "m1_y_pitch_um": 0.42, "m1_width_um": 0.20, "m1_spacing_um": 0.20, "nwell_enclosure_um": 0.35, "cont_to_poly_um": 0.14, "power_rail_width_um": 0.44}, indent=2) + "\n"
        },
        "solution_relpath": "layout/nand2_drc.json",
    }
    return [t1, t2]


# ---------------------------------------------------------------------------
# 4 New L2 Advanced Full-Layout & Cross-PDK Signoff Tasks (Sky130 / SG13G2 / SG13CMOS5L)
# ---------------------------------------------------------------------------

def verify_l2_pdk_full_layout_signoff(task: dict[str, Any], submitted_files: dict[str, str]) -> dict[str, Any]:
    """Jointly verify Macro Site-Grid DRC + Parametric OpenROAD PnR (WNS/RUDY/Zero Overlap) + 2D Kirchhoff PDN IR/EM."""
    pdks: list[str] = list(task["target_pdks"])
    sb = DeterministicOpenRoadSandbox()
    all_viol: list[str] = []
    details: dict[str, Any] = {}

    for pdk in pdks:
        lt = task["layout_tasks"][pdk]
        tcl_path = task["tcl_paths"][pdk]
        pdn_path = task["pdn_paths"][pdk]
        tcl_txt = submitted_files.get(tcl_path, "")
        if tcl_txt.strip() == task["starter_files"][tcl_path].strip():
            all_viol.append(f"{pdk}:TCL_UNCHANGED")
            continue
        cand_fp, tcl_errs = parse_parametric_tcl_policy(tcl_txt, lt["baseline_floorplan"])
        if tcl_errs:
            all_viol.extend(f"{pdk}:{e}" for e in tcl_errs)
            continue
        snap_errs = _check_macro_site_snapping(pdk, cand_fp)
        if snap_errs:
            all_viol.extend(f"{pdk}:{e}" for e in snap_errs)
        legal_p, snap_p, _, diag_p = sb.run_rtl_to_global_route(
            rtl_sv=lt["rtl_sv"],
            top_module=lt["top_module"],
            testbench_sv=lt["testbench_sv"],
            pdk=pdk,  # type: ignore[arg-type]
            parametric_tcl_policy=tcl_txt,
            netlist_hypergraph=lt["netlist_hypergraph"],
            baseline_floorplan=lt["baseline_floorplan"],
        )
        if not legal_p:
            all_viol.append(f"{pdk}:PNR_ILLEGAL:{diag_p}")
        try:
            pdn_obj = json.loads(submitted_files.get(pdn_path, "{}"))
            pdn_res = verify_multi_pdk_pdn_mesh(pdk, pdn_obj)
        except Exception as exc:
            pdn_res = {"passed": False, "violations": [f"PDN_JSON_ERR:{exc}"], "metrics": {}}
        if not pdn_res["passed"]:
            all_viol.extend(f"{pdk}:{v}" for v in pdn_res["violations"])
        details[pdk] = {"pnr_legal": legal_p, "wns_ps": snap_p.wns_ps, "rudy95": snap_p.rudy_p95, "pdn": pdn_res["metrics"]}

    return {"passed": len(all_viol) == 0, "score": 1.0 if not all_viol else 0.0, "violations": all_viol, "details": details}


def get_multi_pdk_tier2_tasks() -> list[dict[str, Any]]:
    gen = ParametricChipLayoutTaskGenerator(seed=41026)

    # 1. Sky130 HD Full Layout + met4/met5 PDN + Tapcell/Site-Grid Signoff
    lt_sky = gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=0, pdk="sky130hd")
    t_sky = {
        "id": "L2_layout_sky130hd_pnr_pdn_signoff",
        "tier": "L2_advanced",
        "category": "multi_pdk_full_layout",
        "course_alignment": "UW-Madison ECE 755 / OpenROAD Sky130HD Tapeout",
        "title": "Sky130 HD (1.8V 5-Metal) Full Macro Floorplan, Site-Snap, Tapcell & met4/met5 PDN Signoff",
        "capability_axes": ["multi_pdk_layout", "physical_pnr", "power_integrity", "drc_signoff"],
        "target_pdks": ["sky130hd"],
        "layout_tasks": {"sky130hd": lt_sky},
        "tcl_paths": {"sky130hd": "pnr/sky130hd_floorplan.tcl"},
        "pdn_paths": {"sky130hd": "pdn/sky130hd_pdn.json"},
        "starter_files": {
            "spec/SKY130_LAYOUT_SPEC.md": lt_sky["prompt"] + "\nAlso snap all macros to Sky130HD unithd site (0.46x2.72um) and close `pdn/sky130hd_pdn.json` (met4/met5, tapcell_dist<=14um, IR<=90mV, EM, blockage<=18%).",
            "pnr/sky130hd_floorplan.tcl": lt_sky["baseline_tcl_policy"] + "\n",
            "pdn/sky130hd_pdn.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 40.0, "horiz_width_um": 0.8, "vert_pitch_um": 40.0, "vert_width_um": 0.8, "decap_area_frac": 0.01, "tapcell_dist_um": 0.0}, indent=2) + "\n",
        },
        "golden_patch": {
            "pnr/sky130hd_floorplan.tcl": _snap_tcl_for_pdk("sky130hd", lt_sky["baseline_floorplan"], util=0.62, density=0.64, halo=6.0),
            "pdn/sky130hd_pdn.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 14.0, "horiz_width_um": 2.2, "vert_pitch_um": 14.0, "vert_width_um": 2.2, "decap_area_frac": 0.08, "tapcell_dist_um": 13.0}, indent=2) + "\n",
        },
    }

    # 2. IHP SG13G2 (7-Metal w/ Thick TopMetal1/TopMetal2) Full Layout + PDN Signoff
    lt_g2 = gen.generate_circuit_task("G2_noc_wormhole_router", variant_idx=0, pdk="ihp-sg13g2")
    t_g2 = {
        "id": "L2_layout_ihp_sg13g2_7metal_pnr_pdn",
        "tier": "L2_advanced",
        "category": "multi_pdk_full_layout",
        "course_alignment": "IHP OpenPDK SG13G2 / OpenROAD 7-Metal Tapeout",
        "title": "IHP SG13G2 (1.2V 7-Metal TopMetal1/2) Macro Floorplan, CoreSite Snap & Thick-Metal PDN Signoff",
        "capability_axes": ["multi_pdk_layout", "physical_pnr", "power_integrity", "drc_signoff"],
        "target_pdks": ["ihp-sg13g2"],
        "layout_tasks": {"ihp-sg13g2": lt_g2},
        "tcl_paths": {"ihp-sg13g2": "pnr/sg13g2_floorplan.tcl"},
        "pdn_paths": {"ihp-sg13g2": "pdn/sg13g2_pdn.json"},
        "starter_files": {
            "spec/SG13G2_LAYOUT_SPEC.md": lt_g2["prompt"] + "\nSnap all macros to IHP CoreSite (0.48x3.78um, internal taps tapcell_dist_um=0) and close `pdn/sg13g2_pdn.json` using thick TopMetal2/TopMetal1 (11/18 mOhm/sq, IR<=60mV, blockage<=18%).",
            "pnr/sg13g2_floorplan.tcl": lt_g2["baseline_tcl_policy"] + "\n",
            "pdn/sg13g2_pdn.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 40.0, "horiz_width_um": 1.0, "vert_pitch_um": 40.0, "vert_width_um": 1.0, "decap_area_frac": 0.02, "tapcell_dist_um": 13.0}, indent=2) + "\n",
        },
        "golden_patch": {
            "pnr/sg13g2_floorplan.tcl": _snap_tcl_for_pdk("ihp-sg13g2", lt_g2["baseline_floorplan"], util=0.58, density=0.58, halo=7.0),
            "pdn/sg13g2_pdn.json": json.dumps({"horiz_layer": "TopMetal2", "vert_layer": "TopMetal1", "horiz_pitch_um": 20.0, "horiz_width_um": 3.0, "vert_pitch_um": 20.0, "vert_width_um": 3.0, "decap_area_frac": 0.06, "tapcell_dist_um": 0.0}, indent=2) + "\n",
        },
    }

    # 3. IHP SG13CMOS5L (5-Metal ONLY — NO Metal5 / NO TopMetal2!) Starved-Metal Full Layout + PDN Signoff
    lt_5l = gen.generate_circuit_task("G4_butterfly_crypto_dsp", variant_idx=0, pdk="ihp-sg13cmos5l")
    t_5l = {
        "id": "L2_layout_ihp_sg13cmos5l_5metal_pnr_pdn",
        "tier": "L2_advanced",
        "category": "multi_pdk_full_layout",
        "course_alignment": "IHP OpenPDK SG13CMOS5L / 5-Metal Low-Cost Tapeout",
        "title": "IHP SG13CMOS5L (1.2V 5-Metal ONLY) Starved-Stack Floorplan & Metal4/TopMetal1 PDN Signoff",
        "capability_axes": ["multi_pdk_layout", "physical_pnr", "power_integrity", "drc_signoff"],
        "target_pdks": ["ihp-sg13cmos5l"],
        "layout_tasks": {"ihp-sg13cmos5l": lt_5l},
        "tcl_paths": {"ihp-sg13cmos5l": "pnr/sg13cmos5l_floorplan.tcl"},
        "pdn_paths": {"ihp-sg13cmos5l": "pdn/sg13cmos5l_pdn.json"},
        "starter_files": {
            "spec/SG13CMOS5L_LAYOUT_SPEC.md": lt_5l["prompt"] + "\nCRITICAL: `ihp-sg13cmos5l` has ONLY Metal1..Metal4 + TopMetal1 (NO Metal5, NO TopMetal2!). Snap macros to CoreSite (0.48x3.78um, tapcell_dist_um=0) and close `pdn/sg13cmos5l_pdn.json` (Metal4=95 mOhm/sq, TopMetal1=18 mOhm/sq, IR<=60mV, EM_M4<=1.25mA/um, blockage<=18%).",
            "pnr/sg13cmos5l_floorplan.tcl": lt_5l["baseline_tcl_policy"] + "\n",
            "pdn/sg13cmos5l_pdn.json": json.dumps({"horiz_layer": "TopMetal2", "vert_layer": "TopMetal1", "horiz_pitch_um": 24.0, "horiz_width_um": 2.0, "vert_pitch_um": 24.0, "vert_width_um": 2.0, "decap_area_frac": 0.02, "tapcell_dist_um": 0.0}, indent=2) + "\n",
        },
        "golden_patch": {
            "pnr/sg13cmos5l_floorplan.tcl": _snap_tcl_for_pdk("ihp-sg13cmos5l", lt_5l["baseline_floorplan"], util=0.56, density=0.55, halo=7.5),
            "pdn/sg13cmos5l_pdn.json": json.dumps({"horiz_layer": "Metal4", "vert_layer": "TopMetal1", "horiz_pitch_um": 10.0, "horiz_width_um": 1.1, "vert_pitch_um": 14.0, "vert_width_um": 3.4, "decap_area_frac": 0.12, "tapcell_dist_um": 0.0}, indent=2) + "\n",
        },
    }

    # 4. 3-Way Cross-PDK Full Tapeout Porting (`sky130hd` + `ihp-sg13g2` + `ihp-sg13cmos5l` simultaneously!)
    lt_p_sky = gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=1, pdk="sky130hd")
    lt_p_g2 = gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=1, pdk="ihp-sg13g2")
    lt_p_5l = gen.generate_circuit_task("G1_systolic_pe_mesh", variant_idx=1, pdk="ihp-sg13cmos5l")
    t_port = {
        "id": "L2_layout_cross_pdk_3way_porting_signoff",
        "tier": "L2_advanced",
        "category": "multi_pdk_full_layout",
        "course_alignment": "Multi-Foundry Open-Source Tapeout (Sky130HD + IHP SG13G2 + IHP SG13CMOS5L)",
        "title": "3-Way Cross-PDK Tapeout Porting & Layout Signoff (Sky130HD <-> IHP SG13G2 <-> IHP SG13CMOS5L)",
        "capability_axes": ["multi_pdk_layout", "physical_pnr", "power_integrity", "abstract_reasoning"],
        "target_pdks": ["sky130hd", "ihp-sg13g2", "ihp-sg13cmos5l"],
        "layout_tasks": {"sky130hd": lt_p_sky, "ihp-sg13g2": lt_p_g2, "ihp-sg13cmos5l": lt_p_5l},
        "tcl_paths": {"sky130hd": "pnr/sky130hd.tcl", "ihp-sg13g2": "pnr/ihp_sg13g2.tcl", "ihp-sg13cmos5l": "pnr/ihp_sg13cmos5l.tcl"},
        "pdn_paths": {"sky130hd": "pdn/sky130hd.json", "ihp-sg13g2": "pdn/ihp_sg13g2.json", "ihp-sg13cmos5l": "pdn/ihp_sg13cmos5l.json"},
        "starter_files": {
            "spec/CROSS_PDK_PORT_SPEC.md": "Port the systolic macro floorplan & PDN across ALL THREE foundry PDKs (`sky130hd`, `ihp-sg13g2`, `ihp-sg13cmos5l`), passing site snapping, legal metal stacks, zero macro overlap, and 2D Kirchhoff IR/EM signoff on every PDK!",
            "pnr/sky130hd.tcl": lt_p_sky["baseline_tcl_policy"] + "\n",
            "pnr/ihp_sg13g2.tcl": lt_p_g2["baseline_tcl_policy"] + "\n",
            "pnr/ihp_sg13cmos5l.tcl": lt_p_5l["baseline_tcl_policy"] + "\n",
            "pdn/sky130hd.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 40.0, "horiz_width_um": 0.8, "vert_pitch_um": 40.0, "vert_width_um": 0.8, "decap_area_frac": 0.01, "tapcell_dist_um": 0.0}, indent=2) + "\n",
            "pdn/ihp_sg13g2.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 40.0, "horiz_width_um": 0.8, "vert_pitch_um": 40.0, "vert_width_um": 0.8, "decap_area_frac": 0.01, "tapcell_dist_um": 13.0}, indent=2) + "\n",
            "pdn/ihp_sg13cmos5l.json": json.dumps({"horiz_layer": "TopMetal2", "vert_layer": "TopMetal1", "horiz_pitch_um": 40.0, "horiz_width_um": 0.8, "vert_pitch_um": 40.0, "vert_width_um": 0.8, "decap_area_frac": 0.01, "tapcell_dist_um": 13.0}, indent=2) + "\n",
        },
        "golden_patch": {
            "pnr/sky130hd.tcl": _snap_tcl_for_pdk("sky130hd", lt_p_sky["baseline_floorplan"], util=0.62, density=0.64, halo=6.0),
            "pnr/ihp_sg13g2.tcl": _snap_tcl_for_pdk("ihp-sg13g2", lt_p_g2["baseline_floorplan"], util=0.60, density=0.60, halo=7.0),
            "pnr/ihp_sg13cmos5l.tcl": _snap_tcl_for_pdk("ihp-sg13cmos5l", lt_p_5l["baseline_floorplan"], util=0.56, density=0.55, halo=7.5),
            "pdn/sky130hd.json": json.dumps({"horiz_layer": "met5", "vert_layer": "met4", "horiz_pitch_um": 14.0, "horiz_width_um": 2.2, "vert_pitch_um": 14.0, "vert_width_um": 2.2, "decap_area_frac": 0.08, "tapcell_dist_um": 13.0}, indent=2) + "\n",
            "pdn/ihp_sg13g2.json": json.dumps({"horiz_layer": "TopMetal2", "vert_layer": "TopMetal1", "horiz_pitch_um": 20.0, "horiz_width_um": 3.0, "vert_pitch_um": 20.0, "vert_width_um": 3.0, "decap_area_frac": 0.06, "tapcell_dist_um": 0.0}, indent=2) + "\n",
            "pdn/ihp_sg13cmos5l.json": json.dumps({"horiz_layer": "Metal4", "vert_layer": "TopMetal1", "horiz_pitch_um": 10.0, "horiz_width_um": 1.1, "vert_pitch_um": 14.0, "vert_width_um": 3.4, "decap_area_frac": 0.12, "tapcell_dist_um": 0.0}, indent=2) + "\n",
        },
    }
    return [t_sky, t_g2, t_5l, t_port]
