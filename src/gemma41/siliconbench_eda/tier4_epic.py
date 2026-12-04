"""SiliconBench-EDA Tier 4 (`L4_epic`) Aggregator — All 14 Tapeout-Nightmare Tasks & Analytical Verifiers."""
from __future__ import annotations

from typing import Any

from gemma41.siliconbench_eda.tier4_epic_cpu import (
    get_tier4_epic_cpu_tasks,
    verify_dark_silicon_resistor_wire_sg13cmos5l,
    verify_rvv10_tradeoff_design,
)
from gemma41.siliconbench_eda.tier4_epic_io import get_tier4_epic_io_tasks
from gemma41.siliconbench_eda.tier4_epic_ooo_sram import (
    get_tier4_epic_ooo_sram_tasks,
    verify_ooo_sram_pnr_equilibrium,
)
from gemma41.siliconbench_eda.tier4_epic_pnr_nightmares import (
    get_tier4_epic_pnr_nightmare_tasks,
    verify_asym_halo_antenna_sdc_sg13cmos5l,
    verify_cts_hold_avalanche_sky130hd,
    verify_icg_didt_droop_sky130hd,
)


def get_tier4_epic_tasks() -> list[dict[str, Any]]:
    return (
        get_tier4_epic_cpu_tasks()
        + get_tier4_epic_io_tasks()
        + get_tier4_epic_ooo_sram_tasks()
        + get_tier4_epic_pnr_nightmare_tasks()
    )


def verify_epic_analytical_artifact(kind: str, cfg: dict[str, Any]) -> dict[str, Any]:
    if kind == "rvv10_tradeoff":
        return verify_rvv10_tradeoff_design(cfg)
    if kind == "dark_silicon_sg13cmos5l":
        return verify_dark_silicon_resistor_wire_sg13cmos5l(cfg)
    if kind == "ooo_sram_pnr_equilibrium":
        return verify_ooo_sram_pnr_equilibrium(cfg)
    if kind == "cts_hold_avalanche_sky130hd":
        return verify_cts_hold_avalanche_sky130hd(cfg)
    if kind == "icg_didt_droop_sky130hd":
        return verify_icg_didt_droop_sky130hd(cfg)
    if kind == "asym_halo_antenna_sdc_sg13cmos5l":
        return verify_asym_halo_antenna_sdc_sg13cmos5l(cfg)
    return {"passed": False, "violations": [f"UNKNOWN_EPIC_VERIFIER:{kind}"], "metrics": {}}
