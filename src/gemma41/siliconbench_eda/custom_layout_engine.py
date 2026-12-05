"""Foundry-Exact Pure-Python Binary GDSII 6.0 Exporter, 2D Geometric DRC, Transistor-Level LVS,
Parasitic RC/Delay PEX, and KLayout-Style Multimodal PNG Renderer for `SiliconBench-Omni v2.0`.

Supports real foundry design rules & GDS layer maps across:
- `ihp-sg13g2`     (IHP 130nm SiGe BiCMOS, CoreSite 0.48 x 3.78 um, 0.005 um grid)
- `ihp-sg13cmos5l` (IHP 130nm Pure CMOS 5-Metal, CoreSite 0.48 x 3.78 um, 0.005 um grid)
- `sky130hd`       (SkyWater 130nm HD, unithd 0.46 x 2.72 um, 0.005 um grid)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw


# ==============================================================================
# Foundry Design Rule Manuals (DRM) & Exact GDSII (Layer, Datatype) Maps
# ==============================================================================

FOUNDRY_LAYOUT_DRM: dict[str, dict[str, Any]] = {
    "ihp-sg13g2": {
        "grid_um": 0.005,
        "site_w_um": 0.48,
        "site_h_um": 3.78,
        "gds_layers": {
            "NWell": (31, 0),
            "NActiv": (1, 0),
            "PActiv": (1, 1),
            "GatPoly": (5, 0),
            "Cont": (6, 0),
            "Metal1": (8, 0),
            "Via1": (19, 0),
            "Metal2": (10, 0),
            "Text": (63, 0),
        },
        "rules": {
            "min_width": {"NWell": 0.62, "NActiv": 0.15, "PActiv": 0.15, "GatPoly": 0.13, "Cont": 0.16, "Metal1": 0.16, "Via1": 0.19, "Metal2": 0.20},
            "max_width": {"Cont": 0.16, "Via1": 0.19},
            "min_space": {"NActiv": 0.21, "PActiv": 0.21, "GatPoly": 0.18, "Cont": 0.18, "Metal1": 0.18, "Via1": 0.22, "Metal2": 0.21},
            "nact_pact_space": 0.30,
            "poly_endcap_over_activ": 0.18,
            "activ_ext_past_poly": 0.23,
            "cont_to_poly_space": 0.11,
            "cont_enc_by_activ": 0.07,
            "cont_enc_by_poly": 0.07,
            "cont_enc_by_m1": 0.05,
            "via1_enc_by_m1": 0.05,
            "via1_enc_by_m2": 0.05,
            "nwell_enc_pactiv": 0.24,
            "nwell_space_nactiv": 0.24,
        },
        "pex": {"c_gate_ff_per_um2": 11.5, "c_diff_ff_per_um2": 1.4, "c_m1_ff_per_um2": 0.18, "r_m1_ohm_sq": 0.110, "r_cont_ohm": 12.0},
    },
    "ihp-sg13cmos5l": {
        "grid_um": 0.005,
        "site_w_um": 0.48,
        "site_h_um": 3.78,
        "gds_layers": {
            "NWell": (31, 0),
            "NActiv": (1, 0),
            "PActiv": (1, 1),
            "GatPoly": (5, 0),
            "Cont": (6, 0),
            "Metal1": (8, 0),
            "Via1": (19, 0),
            "Metal2": (10, 0),
            "Text": (63, 0),
        },
        "rules": {
            "min_width": {"NWell": 0.62, "NActiv": 0.15, "PActiv": 0.15, "GatPoly": 0.13, "Cont": 0.16, "Metal1": 0.16, "Via1": 0.19, "Metal2": 0.20},
            "max_width": {"Cont": 0.16, "Via1": 0.19},
            "min_space": {"NActiv": 0.21, "PActiv": 0.21, "GatPoly": 0.18, "Cont": 0.18, "Metal1": 0.18, "Via1": 0.22, "Metal2": 0.21},
            "nact_pact_space": 0.30,
            "poly_endcap_over_activ": 0.18,
            "activ_ext_past_poly": 0.23,
            "cont_to_poly_space": 0.11,
            "cont_enc_by_activ": 0.07,
            "cont_enc_by_poly": 0.07,
            "cont_enc_by_m1": 0.05,
            "via1_enc_by_m1": 0.05,
            "via1_enc_by_m2": 0.05,
            "nwell_enc_pactiv": 0.24,
            "nwell_space_nactiv": 0.24,
        },
        "pex": {"c_gate_ff_per_um2": 11.5, "c_diff_ff_per_um2": 1.4, "c_m1_ff_per_um2": 0.18, "r_m1_ohm_sq": 0.110, "r_cont_ohm": 12.0},
    },
    "sky130hd": {
        "grid_um": 0.005,
        "site_w_um": 0.46,
        "site_h_um": 2.72,
        "gds_layers": {
            "NWell": (64, 20),
            "NActiv": (65, 20),
            "PActiv": (65, 21),
            "GatPoly": (66, 20),
            "Cont": (66, 44),
            "Metal1": (68, 20),
            "Via1": (68, 44),
            "Metal2": (69, 20),
            "Text": (83, 44),
        },
        "rules": {
            "min_width": {"NWell": 0.84, "NActiv": 0.15, "PActiv": 0.15, "GatPoly": 0.15, "Cont": 0.17, "Metal1": 0.14, "Via1": 0.15, "Metal2": 0.14},
            "max_width": {"Cont": 0.17, "Via1": 0.15},
            "min_space": {"NActiv": 0.27, "PActiv": 0.27, "GatPoly": 0.21, "Cont": 0.17, "Metal1": 0.14, "Via1": 0.17, "Metal2": 0.14},
            "nact_pact_space": 0.27,
            "poly_endcap_over_activ": 0.13,
            "activ_ext_past_poly": 0.25,
            "cont_to_poly_space": 0.075,
            "cont_enc_by_activ": 0.06,
            "cont_enc_by_poly": 0.05,
            "cont_enc_by_m1": 0.06,
            "via1_enc_by_m1": 0.055,
            "via1_enc_by_m2": 0.055,
            "nwell_enc_pactiv": 0.18,
            "nwell_space_nactiv": 0.24,
        },
        "pex": {"c_gate_ff_per_um2": 10.8, "c_diff_ff_per_um2": 1.35, "c_m1_ff_per_um2": 0.19, "r_m1_ohm_sq": 0.125, "r_cont_ohm": 15.0},
    },
}


@dataclass(frozen=True)
class Rect:
    """Axis-aligned Manhattan rectangle in micrometers (`x0 < x1, y0 < y1`)."""

    layer: str
    x0: float
    y0: float
    x1: float
    y1: float
    net: str = ""

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


# ==============================================================================
# Pure-Python Standard Calma GDSII 6.0 Binary Stream Writer
# ==============================================================================


def _gds_record(rec_type: int, data_type: int, payload: bytes = b"") -> bytes:
    rec_len = 4 + len(payload)
    return struct.pack(">HBB", rec_len, rec_type, data_type) + payload


def _gds_real8(val: float) -> bytes:
    """Encode IEEE float into Calma GDSII 8-byte excess-64 base-16 floating point."""
    if val == 0.0:
        return b"\x00" * 8
    sign = 0x80 if val < 0 else 0x00
    v = abs(val)
    exp = 64
    while v >= 1.0:
        v /= 16.0
        exp += 1
    while v < 1.0 / 16.0:
        v *= 16.0
        exp -= 1
    mant = int(round(v * (1 << 56)))
    if mant >= (1 << 56):
        mant >>= 4
        exp += 1
    b0 = sign | (exp & 0x7F)
    return bytes([b0]) + mant.to_bytes(7, "big")


def _gds_str(s: str) -> bytes:
    raw = s.encode("ascii", errors="ignore")
    if len(raw) % 2 == 1:
        raw += b"\x00"
    return raw


def write_gdsii_file(layout: Mapping[str, Any], out_path: Path) -> dict[str, Any]:
    """Export a valid, KLayout/Magic-loadable Calma GDSII 6.0 `.gds` stream file."""
    pdk = str(layout.get("pdk", "ihp-sg13g2"))
    cell_name = str(layout.get("cell_name", "custom_cell"))
    drm = FOUNDRY_LAYOUT_DRM[pdk]
    lmap = drm["gds_layers"]

    buf = bytearray()
    # HEADER (0x0002), BGNLIB (0x0102), LIBNAME (0x0206), UNITS (0x0305: 1nm dbu = 1e-3 um, 1e-9 m)
    buf += _gds_record(0x00, 0x02, struct.pack(">H", 600))
    buf += _gds_record(0x01, 0x02, struct.pack(">12H", 2026, 12, 4, 0, 0, 0, 2026, 12, 4, 0, 0, 0))
    buf += _gds_record(0x02, 0x06, _gds_str("SILICONBENCH_OMNI"))
    buf += _gds_record(0x03, 0x05, _gds_real8(1e-3) + _gds_real8(1e-9))

    # BGNSTR (0x0502), STRNAME (0x0606)
    buf += _gds_record(0x05, 0x02, struct.pack(">12H", 2026, 12, 4, 0, 0, 0, 2026, 12, 4, 0, 0, 0))
    buf += _gds_record(0x06, 0x06, _gds_str(cell_name))

    poly_cnt = 0
    for sh in layout.get("shapes") or []:
        layer = str(sh["layer"])
        g_l, g_dt = lmap.get(layer, (99, 0))
        x0 = int(round(float(sh["x0"]) * 1000.0))
        y0 = int(round(float(sh["y0"]) * 1000.0))
        x1 = int(round(float(sh["x1"]) * 1000.0))
        y1 = int(round(float(sh["y1"]) * 1000.0))
        # BOUNDARY (0x0800), LAYER (0x0D02), DATATYPE (0x0E02), XY (0x1003), ENDEL (0x1100)
        buf += _gds_record(0x08, 0x00)
        buf += _gds_record(0x0D, 0x02, struct.pack(">H", g_l))
        buf += _gds_record(0x0E, 0x02, struct.pack(">H", g_dt))
        buf += _gds_record(0x10, 0x03, struct.pack(">10i", x0, y0, x1, y0, x1, y1, x0, y1, x0, y0))
        buf += _gds_record(0x11, 0x00)
        poly_cnt += 1

    for pin in layout.get("pins") or []:
        g_l, g_dt = lmap.get("Text", (63, 0))
        px = int(round(float(pin["x"]) * 1000.0))
        py = int(round(float(pin["y"]) * 1000.0))
        # TEXT (0x0C00), LAYER, TEXTTYPE (0x1602), XY, STRING (0x1906), ENDEL
        buf += _gds_record(0x0C, 0x00)
        buf += _gds_record(0x0D, 0x02, struct.pack(">H", g_l))
        buf += _gds_record(0x16, 0x02, struct.pack(">H", g_dt))
        buf += _gds_record(0x10, 0x03, struct.pack(">2i", px, py))
        buf += _gds_record(0x19, 0x06, _gds_str(str(pin["name"])))
        buf += _gds_record(0x11, 0x00)

    # ENDSTR (0x0700), ENDLIB (0x0400)
    buf += _gds_record(0x07, 0x00)
    buf += _gds_record(0x04, 0x00)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return {"gds_path": str(out_path), "bytes": len(buf), "polygons": poly_cnt}


# ==============================================================================
# Exact 2D Geometry Helpers
# ==============================================================================


def _rect_intersect(a: Rect, b: Rect, tol: float = 1e-6) -> Rect | None:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 - ix0 > tol and iy1 - iy0 > tol:
        return Rect("INTER", ix0, iy0, ix1, iy1)
    return None


def _rects_touch_or_overlap(a: Rect, b: Rect, tol: float = 1e-6) -> bool:
    return (a.x0 <= b.x1 + tol and b.x0 <= a.x1 + tol) and (a.y0 <= b.y1 + tol and b.y0 <= a.y1 + tol)


def _rect_manhattan_gap(a: Rect, b: Rect) -> float:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dy = max(0.0, max(a.y0 - b.y1, b.y0 - a.y1))
    if dx > 0.0 and dy > 0.0:
        return math.hypot(dx, dy)
    return max(dx, dy)


def _enclosure_margin(outer: Rect, inner: Rect) -> float:
    return min(inner.x0 - outer.x0, outer.x1 - inner.x1, inner.y0 - outer.y0, outer.y1 - inner.y1)


def _parse_rects(layout: Mapping[str, Any]) -> list[Rect]:
    out: list[Rect] = []
    for sh in layout.get("shapes") or []:
        x0, y0, x1, y1 = float(sh["x0"]), float(sh["y0"]), float(sh["x1"]), float(sh["y1"])
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        out.append(Rect(str(sh["layer"]), round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4), str(sh.get("net", ""))))
    return out


# ==============================================================================
# Exact Foundry 2D DRC + Transistor-Level LVS + PEX Engine
# ==============================================================================


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def run_custom_layout_drc_lvs_pex(
    layout: Mapping[str, Any],
    *,
    expected_schematic: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run REAL 2D geometric DRC, Transistor-Level LVS graph isomorphism, and PEX RC/delay extraction!

    Returns exact violations WITH 2D bounding boxes `drc_markers` for multimodal PNG overlay!
    """
    pdk = str(layout.get("pdk", "ihp-sg13g2"))
    if pdk not in FOUNDRY_LAYOUT_DRM:
        return {"drc_clean": False, "lvs_clean": False, "drc_violations": [{"rule": f"UNKNOWN_PDK:{pdk}", "bbox": [0, 0, 1, 1]}]}

    drm = FOUNDRY_LAYOUT_DRM[pdk]
    rules = drm["rules"]
    grid = float(drm["grid_um"])
    rects = _parse_rects(layout)
    pins = list(layout.get("pins") or [])

    drc_violations: list[dict[str, Any]] = []
    eps = 1e-4

    def add_drc(rule: str, msg: str, bbox: tuple[float, float, float, float]) -> None:
        drc_violations.append({"rule": rule, "msg": msg, "bbox": [round(v, 4) for v in bbox]})

    by_layer: dict[str, list[Rect]] = {}
    for r in rects:
        by_layer.setdefault(r.layer, []).append(r)

    # 1. Manufacturing Grid + Min/Max Width Checks
    for r in rects:
        for coord in (r.x0, r.y0, r.x1, r.y1):
            rem = abs(coord - round(coord / grid) * grid)
            if rem > 1e-3:
                add_drc("GRID_OFF", f"{r.layer} coord {coord:.4f} off {grid}um grid", (r.x0, r.y0, r.x1, r.y1))
                break
        if r.w < eps or r.h < eps:
            add_drc("ZERO_AREA", f"{r.layer} degenerate rect", (r.x0, r.y0, r.x1, r.y1))
            continue
        mw = rules["min_width"].get(r.layer)
        if mw is not None and min(r.w, r.h) < mw - eps:
            add_drc(f"MIN_WIDTH_{r.layer}", f"{r.layer} min dim {min(r.w, r.h):.3f} < {mw:.3f}um", (r.x0, r.y0, r.x1, r.y1))
        mxw = rules["max_width"].get(r.layer)
        if mxw is not None and max(r.w, r.h) > mxw + eps:
            add_drc(f"EXACT_SIZE_{r.layer}", f"{r.layer} max dim {max(r.w, r.h):.3f} > {mxw:.3f}um", (r.x0, r.y0, r.x1, r.y1))

    # 2. Same-Layer Min Spacing Checks (between non-touching polygons on the same layer!)
    for layer, lrects in by_layer.items():
        ms = rules["min_space"].get(layer)
        if ms is None:
            continue
        n = len(lrects)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = lrects[i], lrects[j]
                if _rects_touch_or_overlap(a, b, tol=eps):
                    continue  # touching/overlapping rects belong to the same merged shape
                gap = _rect_manhattan_gap(a, b)
                if gap < ms - eps:
                    add_drc(
                        f"MIN_SPACE_{layer}",
                        f"{layer} spacing {gap:.3f} < {ms:.3f}um",
                        (min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)),
                    )

    # 3. NActiv <-> PActiv Spacing & NWell Enclosure / Spacing
    nacts = by_layer.get("NActiv", [])
    pacts = by_layer.get("PActiv", [])
    nwells = by_layer.get("NWell", [])
    polys = by_layer.get("GatPoly", [])
    conts = by_layer.get("Cont", [])
    m1s = by_layer.get("Metal1", [])
    via1s = by_layer.get("Via1", [])
    m2s = by_layer.get("Metal2", [])

    for na in nacts:
        for pa in pacts:
            gap = _rect_manhattan_gap(na, pa)
            if gap < rules["nact_pact_space"] - eps:
                add_drc("NACT_PACT_SPACE", f"NActiv-PActiv gap {gap:.3f} < {rules['nact_pact_space']}um", (min(na.x0, pa.x0), min(na.y0, pa.y0), max(na.x1, pa.x1), max(na.y1, pa.y1)))

    for pa in pacts:
        best_enc = max((_enclosure_margin(nw, pa) for nw in nwells), default=-999.0)
        if best_enc < rules["nwell_enc_pactiv"] - eps:
            add_drc("NWELL_ENC_PACTIV", f"NWell enc of PActiv {best_enc:.3f} < {rules['nwell_enc_pactiv']}um", (pa.x0, pa.y0, pa.x1, pa.y1))

    for na in nacts:
        for nw in nwells:
            if _rects_touch_or_overlap(na, nw, tol=eps):
                add_drc("NWELL_OVERLAP_NACTIV", "NWell overlaps NActiv!", (na.x0, na.y0, na.x1, na.y1))
            else:
                gap = _rect_manhattan_gap(na, nw)
                if gap < rules["nwell_space_nactiv"] - eps:
                    add_drc("NWELL_SPACE_NACTIV", f"NWell-NActiv gap {gap:.3f} < {rules['nwell_space_nactiv']}um", (na.x0, na.y0, na.x1, na.y1))

    # 4. Transistor Channel Detection (`GatPoly ∩ Activ`) + Poly Endcap & S/D Active Extension DRC
    channels: list[dict[str, Any]] = []
    for dev_type, act_list in (("NMOS", nacts), ("PMOS", pacts)):
        for ai, act in enumerate(act_list):
            for pi, poly in enumerate(polys):
                ch = _rect_intersect(act, poly)
                if ch is None:
                    continue
                # Standard vertical poly gate crossing horizontal active strip:
                # Poly must extend past top & bottom of active by >= poly_endcap_over_activ
                # Active must extend past left & right of poly by >= activ_ext_past_poly
                endcap_bot = ch.y0 - poly.y0
                endcap_top = poly.y1 - ch.y1
                min_endcap = min(endcap_bot, endcap_top)
                if min_endcap < rules["poly_endcap_over_activ"] - eps:
                    add_drc(
                        "POLY_ENDCAP",
                        f"{dev_type} poly endcap {min_endcap:.3f} < {rules['poly_endcap_over_activ']}um",
                        (poly.x0, poly.y0, poly.x1, poly.y1),
                    )
                ext_l = ch.x0 - act.x0
                ext_r = act.x1 - ch.x1
                min_ext = min(ext_l, ext_r)
                if min_ext < rules["activ_ext_past_poly"] - eps:
                    add_drc(
                        "ACTIV_SD_EXT",
                        f"{dev_type} S/D active ext {min_ext:.3f} < {rules['activ_ext_past_poly']}um",
                        (act.x0, act.y0, act.x1, act.y1),
                    )
                channels.append({
                    "type": dev_type,
                    "act_idx": ai,
                    "poly_idx": pi,
                    "rect": ch,
                    "w_um": round(ch.h, 4),
                    "l_um": round(ch.w, 4),
                })

    # 5. Contact & Via1 Enclosure + Contact-to-Poly Spacing DRC
    all_acts = nacts + pacts
    for ct in conts:
        enc_m1 = max((_enclosure_margin(m, ct) for m in m1s), default=-999.0)
        if enc_m1 < rules["cont_enc_by_m1"] - eps:
            add_drc("CONT_ENC_M1", f"Cont M1 enclosure {enc_m1:.3f} < {rules['cont_enc_by_m1']}um", (ct.x0, ct.y0, ct.x1, ct.y1))

        enc_act = max((_enclosure_margin(a, ct) for a in all_acts), default=-999.0)
        enc_poly = max((_enclosure_margin(p, ct) for p in polys), default=-999.0)
        on_act = enc_act >= -eps
        on_poly = enc_poly >= -eps
        if on_act and on_poly:
            add_drc("CONT_ON_GATE_AND_ACT", "Contact sits on transistor channel!", (ct.x0, ct.y0, ct.x1, ct.y1))
        elif on_act:
            if enc_act < rules["cont_enc_by_activ"] - eps:
                add_drc("CONT_ENC_ACTIV", f"Cont Activ enclosure {enc_act:.3f} < {rules['cont_enc_by_activ']}um", (ct.x0, ct.y0, ct.x1, ct.y1))
            for poly in polys:
                gap = _rect_manhattan_gap(ct, poly)
                if gap < rules["cont_to_poly_space"] - eps:
                    add_drc("CONT_TO_POLY_SPACE", f"Cont-to-Poly space {gap:.3f} < {rules['cont_to_poly_space']}um", (min(ct.x0, poly.x0), min(ct.y0, poly.y0), max(ct.x1, poly.x1), max(ct.y1, poly.y1)))
        elif on_poly:
            if enc_poly < rules["cont_enc_by_poly"] - eps:
                add_drc("CONT_ENC_POLY", f"Cont Poly enclosure {enc_poly:.3f} < {rules['cont_enc_by_poly']}um", (ct.x0, ct.y0, ct.x1, ct.y1))
        else:
            add_drc("FLOATING_CONT", "Contact neither inside Activ nor GatPoly!", (ct.x0, ct.y0, ct.x1, ct.y1))

    for v1 in via1s:
        enc_m1 = max((_enclosure_margin(m, v1) for m in m1s), default=-999.0)
        enc_m2 = max((_enclosure_margin(m, v1) for m in m2s), default=-999.0)
        if enc_m1 < rules["via1_enc_by_m1"] - eps:
            add_drc("VIA1_ENC_M1", f"Via1 M1 enc {enc_m1:.3f} < {rules['via1_enc_by_m1']}um", (v1.x0, v1.y0, v1.x1, v1.y1))
        if enc_m2 < rules["via1_enc_by_m2"] - eps:
            add_drc("VIA1_ENC_M2", f"Via1 M2 enc {enc_m2:.3f} < {rules['via1_enc_by_m2']}um", (v1.x0, v1.y0, v1.x1, v1.y1))

    # ==============================================================================
    # 6. Exact Geometric LVS Extraction (Split S/D Diffusions + Union-Find Netlist!)
    # ==============================================================================
    # Build conducting regions:
    # - Every Active rectangle is split along X by its intersecting Poly channels into disjoint S/D diffusion segments!
    # - Each GatPoly, Cont, Metal1, Via1, Metal2 is a conducting node.
    nodes: list[tuple[str, Rect]] = []
    # Map (dev_type, act_idx) -> list of (sd_node_idx, Rect) sorted left-to-right
    sd_segments: dict[tuple[str, int], list[tuple[int, Rect]]] = {}
    for dev_type, act_list in (("NMOS", nacts), ("PMOS", pacts)):
        for ai, act in enumerate(act_list):
            cuts = sorted(
                [(c["rect"].x0, c["rect"].x1) for c in channels if c["type"] == dev_type and c["act_idx"] == ai],
                key=lambda t: t[0],
            )
            cur_x = act.x0
            segs: list[tuple[int, Rect]] = []
            for cx0, cx1 in cuts:
                if cx0 - cur_x > eps:
                    sr = Rect(f"SD_{dev_type}", cur_x, act.y0, cx0, act.y1)
                    nid = len(nodes)
                    nodes.append((sr.layer, sr))
                    segs.append((nid, sr))
                cur_x = max(cur_x, cx1)
            if act.x1 - cur_x > eps:
                sr = Rect(f"SD_{dev_type}", cur_x, act.y0, act.x1, act.y1)
                nid = len(nodes)
                nodes.append((sr.layer, sr))
                segs.append((nid, sr))
            sd_segments[(dev_type, ai)] = segs

    poly_node_ids: list[int] = []
    for p in polys:
        poly_node_ids.append(len(nodes))
        nodes.append(("GatPoly", p))

    cont_node_ids: list[int] = []
    for c in conts:
        cont_node_ids.append(len(nodes))
        nodes.append(("Cont", c))

    m1_node_ids: list[int] = []
    for m in m1s:
        m1_node_ids.append(len(nodes))
        nodes.append(("Metal1", m))

    via1_node_ids: list[int] = []
    for v in via1s:
        via1_node_ids.append(len(nodes))
        nodes.append(("Via1", v))

    m2_node_ids: list[int] = []
    for m in m2s:
        m2_node_ids.append(len(nodes))
        nodes.append(("Metal2", m))

    uf = _UnionFind(len(nodes))

    # Connect touching same-layer conductors (GatPoly-GatPoly, Metal1-Metal1, Metal2-Metal2)
    for id_list in (poly_node_ids, m1_node_ids, m2_node_ids):
        for i in range(len(id_list)):
            for j in range(i + 1, len(id_list)):
                if _rects_touch_or_overlap(nodes[id_list[i]][1], nodes[id_list[j]][1], tol=eps):
                    uf.union(id_list[i], id_list[j])

    # Connect Cont -> SD_segment / GatPoly / Metal1
    all_sd_ids = [nid for segs in sd_segments.values() for nid, _ in segs]
    for cid in cont_node_ids:
        cr = nodes[cid][1]
        for sid in all_sd_ids:
            if _rects_touch_or_overlap(cr, nodes[sid][1], tol=eps):
                uf.union(cid, sid)
        for pid in poly_node_ids:
            if _rects_touch_or_overlap(cr, nodes[pid][1], tol=eps):
                uf.union(cid, pid)
        for mid in m1_node_ids:
            if _rects_touch_or_overlap(cr, nodes[mid][1], tol=eps):
                uf.union(cid, mid)

    # Connect Via1 -> Metal1 / Metal2
    for vid in via1_node_ids:
        vr = nodes[vid][1]
        for mid in m1_node_ids:
            if _rects_touch_or_overlap(vr, nodes[mid][1], tol=eps):
                uf.union(vid, mid)
        for mid2 in m2_node_ids:
            if _rects_touch_or_overlap(vr, nodes[mid2][1], tol=eps):
                uf.union(vid, mid2)

    # Assign Pin Labels to Union-Find roots & detect PIN SHORTS!
    root_to_pins: dict[int, set[str]] = {}
    pin_layer_map = {"Metal1": m1_node_ids, "Metal2": m2_node_ids, "GatPoly": poly_node_ids}
    lvs_violations: list[str] = []
    for pin in pins:
        pname = str(pin["name"])
        px, py = float(pin["x"]), float(pin["y"])
        player = str(pin.get("layer", "Metal1"))
        pr = Rect(player, px - 0.002, py - 0.002, px + 0.002, py + 0.002)
        cand_ids = pin_layer_map.get(player, m1_node_ids)
        matched = [nid for nid in cand_ids if _rects_touch_or_overlap(pr, nodes[nid][1], tol=0.01)]
        if not matched:
            lvs_violations.append(f"FLOATING_PIN:{pname}@{player}({px},{py})")
        else:
            root = uf.find(matched[0])
            root_to_pins.setdefault(root, set()).add(pname)

    # Check if two distinct pins are shorted onto the same electrical net!
    for root, pset in root_to_pins.items():
        if len(pset) > 1:
            sorted_p = sorted(pset)
            lvs_violations.append(f"PIN_SHORT:{'+'.join(sorted_p)}")
            # Highlight shorted net in DRC markers too for visual VLM feedback!
            m_rects = [nodes[i][1] for i in range(len(nodes)) if uf.find(i) == root and nodes[i][0] in ("Metal1", "Metal2")]
            if m_rects:
                add_drc(
                    "NET_SHORT",
                    f"Shorted pins: {'+'.join(sorted_p)}",
                    (min(r.x0 for r in m_rects), min(r.y0 for r in m_rects), max(r.x1 for r in m_rects), max(r.y1 for r in m_rects)),
                )

    # Name all nets deterministically
    anon_map: dict[int, str] = {}
    anon_counter = 0

    def net_name(node_id: int) -> str:
        nonlocal anon_counter
        rt = uf.find(node_id)
        if rt in root_to_pins and len(root_to_pins[rt]) == 1:
            return next(iter(root_to_pins[rt]))
        if rt in root_to_pins and len(root_to_pins[rt]) > 1:
            return "SHORT_" + "_".join(sorted(root_to_pins[rt]))
        if rt not in anon_map:
            anon_counter += 1
            anon_map[rt] = f"N{anon_counter}"
        return anon_map[rt]

    # Extract every transistor's (type, gate_net, sd_left_net, sd_right_net, w_um, l_um)
    extracted_devices: list[dict[str, Any]] = []
    for ch in channels:
        dev_type = ch["type"]
        ai = ch["act_idx"]
        pi = ch["poly_idx"]
        cr: Rect = ch["rect"]
        g_net = net_name(poly_node_ids[pi])
        segs = sd_segments[(dev_type, ai)]
        left_id = None
        right_id = None
        for sid, sr in segs:
            if abs(sr.x1 - cr.x0) < 0.02:
                left_id = sid
            if abs(sr.x0 - cr.x1) < 0.02:
                right_id = sid
        s_net = net_name(left_id) if left_id is not None else "OPEN_L"
        d_net = net_name(right_id) if right_id is not None else "OPEN_R"
        extracted_devices.append({
            "type": dev_type,
            "gate": g_net,
            "sd": sorted([s_net, d_net]),
            "w_um": ch["w_um"],
            "l_um": ch["l_um"],
        })

    # Verify extracted transistor graph against expected schematic (supports internal anonymous net renaming!)
    if expected_schematic is not None:
        exp_devs = list(expected_schematic.get("devices") or [])
        # Enforce that EVERY required external pin from the immutable schematic is actually declared & grounded!
        req_ext_pins: set[str] = set()
        for ed in exp_devs:
            for nm in [str(ed.get("gate", ""))] + [str(s) for s in (ed.get("sd") or [])]:
                if nm and not nm.startswith("INT_"):
                    req_ext_pins.add(nm)
        declared_pins = {str(p["name"]) for p in pins}
        missing_req_pins = sorted(req_ext_pins - declared_pins)
        for mp in missing_req_pins:
            lvs_violations.append(f"MISSING_REQUIRED_SCHEMATIC_PIN:{mp}")

        if len(extracted_devices) != len(exp_devs):
            lvs_violations.append(f"DEVICE_COUNT_MISMATCH:extracted={len(extracted_devices)}!=expected={len(exp_devs)}")
        else:
            # Backtracking bijection over internal anonymous nets `INT_*` vs `N*`!
            known_pins = {str(p["name"]) for p in pins}

            def _is_internal(name: str) -> bool:
                return name not in known_pins

            # Normalize expected & extracted devices into tuples `(type, gate, sd0, sd1)`
            ext_tuples = [(d["type"], d["gate"], d["sd"][0], d["sd"][1]) for d in extracted_devices]
            exp_tuples = [(d["type"], d["gate"], min(d["sd"]), max(d["sd"])) for d in exp_devs]

            used_ext = [False] * len(ext_tuples)

            def _match_idx(idx: int, mapping: dict[str, str], rev: dict[str, str]) -> bool:
                if idx == len(exp_tuples):
                    return True
                et, eg, es0, es1 = exp_tuples[idx]
                for j, (xt, xg, xs0, xs1) in enumerate(ext_tuples):
                    if used_ext[j] or xt != et:
                        continue
                    for perm_s in ((xs0, xs1), (xs1, xs0)):
                        pairs = ((eg, xg), (es0, perm_s[0]), (es1, perm_s[1]))
                        m2, r2 = dict(mapping), dict(rev)
                        ok = True
                        for en, xn in pairs:
                            if not _is_internal(en):
                                if en != xn:
                                    ok = False
                                    break
                            else:
                                if not _is_internal(xn):
                                    ok = False
                                    break
                                if en in m2 and m2[en] != xn:
                                    ok = False
                                    break
                                if xn in r2 and r2[xn] != en:
                                    ok = False
                                    break
                                m2[en] = xn
                                r2[xn] = en
                        if ok:
                            used_ext[j] = True
                            if _match_idx(idx + 1, m2, r2):
                                return True
                            used_ext[j] = False
                return False

            if not _match_idx(0, {}, {}):
                lvs_violations.append(f"LVS_TOPOLOGY_MISMATCH:extracted={ext_tuples}")

        # Optional Diffusion-Break & Sizing Ratio checks (e.g., Euler path / 6T SRAM CR & PR!)
        max_nact = int(expected_schematic.get("max_nactiv_islands", 99))
        max_pact = int(expected_schematic.get("max_pactiv_islands", 99))
        if len(nacts) > max_nact:
            lvs_violations.append(f"DIFFUSION_BREAK_NACTIV:{len(nacts)}>{max_nact}")
        if len(pacts) > max_pact:
            lvs_violations.append(f"DIFFUSION_BREAK_PACTIV:{len(pacts)}>{max_pact}")

        if expected_schematic.get("check_6t_sram_ratios"):
            # Identify PD (NMOS gate in {Q, QB}, sd has VSS), PG (NMOS gate == WL), PU (PMOS gate in {Q, QB}, sd has VDD)
            w_pd = [d["w_um"] for d in extracted_devices if d["type"] == "NMOS" and "VSS" in d["sd"]]
            w_pg = [d["w_um"] for d in extracted_devices if d["type"] == "NMOS" and d["gate"] == "WL"]
            w_pu = [d["w_um"] for d in extracted_devices if d["type"] == "PMOS" and "VDD" in d["sd"]]
            if len(w_pd) == 2 and len(w_pg) == 2 and len(w_pu) == 2:
                cr = min(w_pd) / max(1e-6, max(w_pg))
                pr = max(w_pu) / max(1e-6, min(w_pg))
                if abs(w_pd[0] - w_pd[1]) > 0.01 or abs(w_pg[0] - w_pg[1]) > 0.01 or abs(w_pu[0] - w_pu[1]) > 0.01:
                    lvs_violations.append("SRAM_6T_ASYMMETRIC_TRANSISTOR_SIZING")
                if cr < 1.55:
                    lvs_violations.append(f"SRAM_6T_READ_SNM_FAIL_CR:{cr:.2f}<1.55")
                if pr > 0.88:
                    lvs_violations.append(f"SRAM_6T_WRITE_MARGIN_FAIL_PR:{pr:.2f}>0.88")

    # 7. Exact Geometric PEX Extraction & Cell Bounding-Box Area
    pex = drm["pex"]
    c_gate_ff = sum(c["w_um"] * c["l_um"] for c in channels) * pex["c_gate_ff_per_um2"]
    c_diff_ff = sum(r.area for r in all_acts) * pex["c_diff_ff_per_um2"]
    c_m1_ff = sum(r.area for r in m1s + m2s) * pex["c_m1_ff_per_um2"]
    total_cap_ff = c_gate_ff + c_diff_ff + c_m1_ff
    total_r_ohm = len(conts) * pex["r_cont_ohm"] + sum((max(r.w, r.h) / max(0.05, min(r.w, r.h))) for r in m1s + m2s) * pex["r_m1_ohm_sq"]
    # First-order Elmore + gate drive delay (ps)
    avg_w = (sum(c["w_um"] for c in channels) / max(1, len(channels))) if channels else 0.5
    r_drive_kohm = 2.4 / max(0.25, avg_w)
    pex_delay_ps = 18.0 + r_drive_kohm * (total_cap_ff * 0.45) + (total_r_ohm * 1e-3) * (c_m1_ff * 0.5)

    # Anti-cheat real geometry envelope: NEVER let fake `cell_width_um`/`cell_height_um` under-report real polygon area!
    actual_x0 = min((r.x0 for r in rects), default=0.0)
    actual_y0 = min((r.y0 for r in rects), default=0.0)
    actual_x1 = max((r.x1 for r in rects), default=0.0)
    actual_y1 = max((r.y1 for r in rects), default=0.0)
    actual_w = max(0.0, actual_x1 - actual_x0)
    actual_h = max(0.0, actual_y1 - actual_y0)
    claimed_w = float(layout.get("cell_width_um") or actual_w)
    claimed_h = float(layout.get("cell_height_um") or max(drm["site_h_um"], actual_h))
    if rects and (actual_x0 < -eps or actual_y0 < -eps or actual_x1 > claimed_w + eps or actual_y1 > claimed_h + eps):
        add_drc(
            "OUT_OF_CELL_BOUNDARY",
            f"Polygons [{actual_x0:.3f},{actual_y0:.3f}]..[{actual_x1:.3f},{actual_y1:.3f}] exceed cell [0,0]..[{claimed_w:.3f},{claimed_h:.3f}]",
            (actual_x0, actual_y0, actual_x1, actual_y1),
        )
    cell_w = max(claimed_w, actual_w)
    cell_h = max(claimed_h, actual_h)
    cell_area_um2 = cell_w * cell_h

    return {
        "pdk": pdk,
        "drc_clean": len(drc_violations) == 0,
        "lvs_clean": len(lvs_violations) == 0,
        "drc_count": len(drc_violations),
        "drc_violations": drc_violations,
        "lvs_violations": lvs_violations,
        "extracted_devices": extracted_devices,
        "metrics": {
            "cell_width_um": round(cell_w, 3),
            "cell_height_um": round(cell_h, 3),
            "cell_area_um2": round(cell_area_um2, 3),
            "n_devices": len(extracted_devices),
            "n_nactiv_islands": len(nacts),
            "n_pactiv_islands": len(pacts),
            "total_cap_ff": round(total_cap_ff, 3),
            "wire_r_ohm": round(total_r_ohm, 2),
            "pex_delay_ps": round(pex_delay_ps, 2),
        },
    }


# ==============================================================================
# High-DPI Multimodal KLayout-Style PNG Renderer (Transistor + Block PnR)
# ==============================================================================

_LAYER_RGBA: dict[str, tuple[int, int, int, int]] = {
    "NWell": (70, 195, 110, 60),
    "NActiv": (235, 165, 40, 175),
    "PActiv": (240, 115, 90, 175),
    "GatPoly": (220, 45, 55, 200),
    "Cont": (30, 30, 35, 240),
    "Metal1": (55, 135, 245, 150),
    "Via1": (0, 215, 230, 235),
    "Metal2": (185, 70, 235, 150),
}
_LAYER_DRAW_ORDER = ("NWell", "NActiv", "PActiv", "GatPoly", "Cont", "Metal1", "Via1", "Metal2")


def render_custom_layout_png(
    layout: Mapping[str, Any],
    drc_lvs_report: Mapping[str, Any] | None,
    out_png: Path,
    *,
    px_per_um: int = 160,
) -> str:
    """Render a crisp, KLayout-style high-DPI translucent layer PNG WITH glowing DRC violation callouts for VLMs."""
    rects = _parse_rects(layout)
    cell_w = float(layout.get("cell_width_um") or max((r.x1 for r in rects), default=3.0))
    cell_h = float(layout.get("cell_height_um") or 3.78)
    pad_l, pad_r, pad_t, pad_b = 70, 210, 55, 55
    img_w = int(round(cell_w * px_per_um)) + pad_l + pad_r
    img_h = int(round(cell_h * px_per_um)) + pad_t + pad_b

    base = Image.new("RGBA", (img_w, img_h), (18, 21, 28, 255))
    overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    draw_bg = ImageDraw.Draw(base)
    draw_ov = ImageDraw.Draw(overlay)

    def to_px(x_um: float, y_um: float) -> tuple[int, int]:
        return (pad_l + int(round(x_um * px_per_um)), img_h - pad_b - int(round(y_um * px_per_um)))

    # Draw 0.5um coordinate grid + cell outline
    gx = 0.0
    while gx <= cell_w + 1e-4:
        x_p, y_b = to_px(gx, 0.0)
        _, y_t = to_px(gx, cell_h)
        draw_bg.line([(x_p, y_t), (x_p, y_b)], fill=(42, 48, 60, 255), width=1)
        draw_bg.text((x_p - 12, y_b + 8), f"{gx:.1f}", fill=(170, 180, 198, 255))
        gx += 0.5
    gy = 0.0
    while gy <= cell_h + 1e-4:
        x_l, y_p = to_px(0.0, gy)
        x_r, _ = to_px(cell_w, gy)
        draw_bg.line([(x_l, y_p), (x_r, y_p)], fill=(42, 48, 60, 255), width=1)
        draw_bg.text((12, y_p - 6), f"{gy:.1f}", fill=(170, 180, 198, 255))
        gy += 0.5

    p0 = to_px(0.0, cell_h)
    p1 = to_px(cell_w, 0.0)
    draw_bg.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(110, 125, 148, 255), width=2)

    # Render GDS layers in exact foundry stacking order
    for lname in _LAYER_DRAW_ORDER:
        rgba = _LAYER_RGBA.get(lname, (200, 200, 200, 140))
        outline = (rgba[0], rgba[1], rgba[2], 255)
        for r in rects:
            if r.layer != lname:
                continue
            tl = to_px(r.x0, r.y1)
            br = to_px(r.x1, r.y0)
            draw_ov.rectangle([tl[0], tl[1], br[0], br[1]], fill=rgba, outline=outline, width=2)

    comp = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(comp)

    # Draw Pin labels
    for pin in layout.get("pins") or []:
        px, py = to_px(float(pin["x"]), float(pin["y"]))
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 250, 120, 255), outline=(20, 20, 20, 255))
        draw.text((px + 8, py - 7), str(pin["name"]), fill=(255, 252, 160, 255))

    # Draw bright magenta/yellow DRC violation boxes!
    viols = list((drc_lvs_report or {}).get("drc_violations") or [])
    for idx, v in enumerate(viols[:12]):
        bx0, by0, bx1, by1 = v["bbox"]
        tl = to_px(bx0, by1)
        br = to_px(bx1, by0)
        draw.rectangle([tl[0] - 4, tl[1] - 4, br[0] + 4, br[1] + 4], outline=(255, 30, 140, 255), width=3)
        draw.text((tl[0], max(4, tl[1] - 16)), f"DRC#{idx+1}:{v['rule']}", fill=(255, 95, 175, 255))

    # Header & Right-Side Legend
    drc_cnt = int((drc_lvs_report or {}).get("drc_count", 0))
    lvs_ok = bool((drc_lvs_report or {}).get("lvs_clean", True))
    title = f"{layout.get('cell_name', 'cell')} [{layout.get('pdk', '')}]  DRC={drc_cnt}  LVS={'PASS' if lvs_ok else 'FAIL'}"
    draw.text((pad_l, 16), title, fill=(240, 245, 255, 255))

    lx = img_w - pad_r + 20
    ly = pad_t + 6
    draw.text((lx, ly), "GDS LAYERS (um)", fill=(220, 228, 242, 255))
    ly += 24
    for lname in _LAYER_DRAW_ORDER:
        rgba = _LAYER_RGBA[lname]
        draw.rectangle([lx, ly, lx + 18, ly + 14], fill=(rgba[0], rgba[1], rgba[2], 255), outline=(230, 230, 230, 255))
        draw.text((lx + 26, ly), lname, fill=(210, 218, 232, 255))
        ly += 24

    out_png.parent.mkdir(parents=True, exist_ok=True)
    comp.convert("RGB").save(str(out_png), format="PNG")
    return str(out_png)


def render_block_pnr_4panel_png(
    *,
    die_w_um: float,
    die_h_um: float,
    macros: Sequence[Mapping[str, Any]],
    halo_um: float,
    rudy_grid: np.ndarray,
    ir_grid_mv: np.ndarray,
    em_ratio_grid: np.ndarray,
    pdk: str,
    out_png: Path,
) -> str:
    """Render a 4-panel Multimodal Block-PnR Diagnostic PNG (Floorplan+Halo | RUDY | 2D IR-Drop | EM J/Jmax)."""
    pw, ph = 320, 320
    gap = 28
    top_h = 46
    img_w = pw * 2 + gap * 3
    img_h = ph * 2 + gap * 3 + top_h
    im = Image.new("RGB", (img_w, img_h), (16, 19, 26))
    dr = ImageDraw.Draw(im)
    dr.text((gap, 14), f"Multimodal Block-PnR Diagnostic [{pdk}]  Die={die_w_um:.0f}x{die_h_um:.0f}um  Halo={halo_um:.1f}um", fill=(238, 244, 255))

    def _heat_color(t: float) -> tuple[int, int, int]:
        u = max(0.0, min(1.0, float(t)))
        if u < 0.5:
            f = u * 2.0
            return (int(28 + 200 * f), int(75 + 165 * f), int(185 - 110 * f))
        f = (u - 0.5) * 2.0
        return (int(228 + 27 * f), int(240 - 205 * f), int(75 - 55 * f))

    # Panel 1 (Top-Left): Macro & Keepout Halo Floorplan
    ox, oy = gap, top_h + gap
    dr.rectangle([ox, oy, ox + pw, oy + ph], fill=(24, 30, 42), outline=(120, 136, 160), width=2)
    dr.text((ox + 6, oy - 16), "1. Macro Floorplan & Keepout Halos", fill=(210, 224, 245))
    sx = pw / max(1.0, die_w_um)
    sy = ph / max(1.0, die_h_um)
    for mc in macros:
        x0, y0 = float(mc["x"]), float(mc["y"])
        w, h = float(mc["w"]), float(mc["h"])
        # Halo box
        hx0, hy0 = ox + int((x0 - halo_um) * sx), oy + ph - int((y0 + h + halo_um) * sy)
        hx1, hy1 = ox + int((x0 + w + halo_um) * sx), oy + ph - int((y0 - halo_um) * sy)
        dr.rectangle([hx0, hy0, hx1, hy1], outline=(235, 195, 60), width=1)
        # Macro body
        mx0, my0 = ox + int(x0 * sx), oy + ph - int((y0 + h) * sy)
        mx1, my1 = ox + int((x0 + w) * sx), oy + ph - int(y0 * sy)
        dr.rectangle([mx0, my0, mx1, my1], fill=(65, 125, 210), outline=(220, 238, 255), width=2)
        dr.text((mx0 + 4, my0 + 4), f"{mc['name']}\n({x0:.0f},{y0:.0f})", fill=(255, 255, 255))

    def _draw_grid(panel_x: int, panel_y: int, title: str, grid: np.ndarray, vmax: float) -> None:
        dr.text((panel_x + 6, panel_y - 16), title, fill=(210, 224, 245))
        nr, nc = grid.shape
        cw = pw / float(nc)
        ch = ph / float(nr)
        for r in range(nr):
            for c in range(nc):
                val = float(grid[r, c])
                col = _heat_color(val / max(1e-6, vmax))
                x0 = panel_x + int(round(c * cw))
                y0 = panel_y + int(round((nr - 1 - r) * ch))
                x1 = panel_x + int(round((c + 1) * cw))
                y1 = panel_y + int(round((nr - r) * ch))
                dr.rectangle([x0, y0, x1, y1], fill=col)
                if val > vmax * 0.85:
                    dr.rectangle([x0, y0, x1, y1], outline=(255, 20, 120), width=2)
        dr.rectangle([panel_x, panel_y, panel_x + pw, panel_y + ph], outline=(120, 136, 160), width=2)

    _draw_grid(gap * 2 + pw, top_h + gap, f"2. RUDY Congestion (peak={float(np.max(rudy_grid)):.2f})", rudy_grid, 1.10)
    _draw_grid(gap, top_h + gap * 2 + ph, f"3. 2D Kirchhoff IR Drop (max={float(np.max(ir_grid_mv)):.1f}mV)", ir_grid_mv, 65.0)
    _draw_grid(gap * 2 + pw, top_h + gap * 2 + ph, f"4. EM J/Jmax Ratio (peak={float(np.max(em_ratio_grid)):.2f}x)", em_ratio_grid, 1.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(str(out_png), format="PNG")
    return str(out_png)
