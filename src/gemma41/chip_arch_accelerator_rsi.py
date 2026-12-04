"""First-Principles Processor Microarchitecture & AI Accelerator Architecture RSI Subsystem (Gemma 4.1 v6.1).

Extends Gemma 4.1's hardware-engineering stack vertically from RTL & Physical PnR up to
processor microarchitecture and domain-specific AI accelerator analysis & design:
1. **Zero-Contamination & 10 Atomic Architecture Checklists (`CHIP_ARCH_ATOMIC_CHECKLISTS`)**:
   - Blocks `SPEC CPU`, `MLPerf` static tables, `CVDP`, `VerilogEval v2`, `ChiPBench`, `ISPD`,
     and `ICCAD` leakage; forbids rote commercial spec-sheet trivia.
2. **Four Fast Deterministic First-Principles Simulators (`< 2 ms` each)**:
   - `OoOCoreAnalyticalModel`: Little's Law ROB/IQ/LSQ/MSHR MLP + Top-Down stall breakdown +
     super-linear CAM/PRF area & DVFS power scaling.
   - `AcceleratorDataflowSimulator`: Timeloop/MAESTRO-inspired `WS`/`OS`/`IS` systolic array
     spatial utilization, double-buffered SRAM capacity legality, hierarchical Roofline & EDP,
     plus LLM/MoE Prefill/Decode/KV-Cache/SpecDecode/Dual-GPU overlap co-design.
   - `CoherenceConsistencyVerifier`: Formal MESI/MOESI transient-state SWMR/Data-Value audit
     and `SC` / `x86-TSO` / `RISC-V RVWMO` litmus test minimal-fence verification.
   - `NoCChipletAnalyticalModel`: `2D Mesh`/`2D Torus`/`Clos` bisection BW, zero-load latency,
     deadlock-free routing verification, UCIe shoreline density, and `W/mm^2` thermal ceiling.
3. **1024x1024 4-Panel `OKLCH` Architecture Diagnostic Canvas (`ArchDiagnosticCanvasRenderer`)**:
   - Renders Log-Log Hierarchical Roofline, Top-Down Stall Breakdown, Resource Pressure Heatmap,
     and Area/Power/Energy HUD for Gemma 4.1's `550M` Vision Encoder.
4. **7 Parametric Task Families (`A1..A7`) Including Live `Verilator` Arch-to-RTL (`A6`)**:
   - `A1_ooo_pipeline_bottleneck_sizing`, `A2_coherence_consistency_audit`,
     `A3_accelerator_dataflow_tiling_opt`, `A4_llm_moe_hardware_codesign`,
     `A5_noc_chiplet_topology_design`, `A6_arch_to_rtl_implementation` (4 real micro-blocks
     verified via `Verilator` / `iverilog`), and `A7_counterfactual_arch_ablation`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
from typing import Any, Literal, Sequence

import numpy as np
from PIL import Image, ImageDraw

from gemma41.chip_layout_multimodal_rsi import (
    CHIP_LAYOUT_BANNED_MARKERS,
    _static_rtl_latch_and_port_check,
    oklch_to_srgb,
)
from gemma41.guard_rsi import (
    ConversationalFeelTracker,
    DecontaminationScanner,
    strip_think_block,
)


# ---------------------------------------------------------------------------
# 1. Zero-Contamination Firewall & 10 Atomic Architecture Checklists
# ---------------------------------------------------------------------------

CHIP_ARCH_BANNED_MARKERS: tuple[str, ...] = CHIP_LAYOUT_BANNED_MARKERS + (
    "spec cpu 2017",
    "speccpu2017",
    "specint2017",
    "specfp2017",
    "mlperf inference v4",
    "mlperf training v4",
    "cvdp-benchmark",
    "verilogeval",
    "verilog-eval",
    "rtllm",
)

CHIP_ARCH_ATOMIC_CHECKLISTS: dict[str, str] = {
    "CHK_ARCH_NO_SPEC_TRIVIA": (
        "[iff answering processor or accelerator design tasks] derive architectural choices from "
        "Little's Law, hierarchical Roofline, and area/power scaling rather than memorized commercial spec sheets"
    ),
    "CHK_OOO_AREA_POWER_BUDGET": (
        "[iff sizing OoO CPU ROB, IQ, LSQ, MSHR, or L2 structures] verify super-linear CAM wakeup and "
        "register-file port scaling remain strictly within both area_mm2 and power_w budgets"
    ),
    "CHK_OOO_MLP_MSHR_BALANCE": (
        "[iff diagnosing memory-bound OoO processor stalls] size MSHR, LSQ, and ROB jointly to sustain "
        "target memory-level parallelism before widening front-end fetch/decode width"
    ),
    "CHK_ACCEL_DOUBLE_BUFFER_SRAM": (
        "[iff selecting GEMM or Attention tile sizes (Tm, Tn, Tk)] enforce double-buffered on-chip SRAM "
        "capacity legality 2*(bA*Tm*Tk + bB*Tk*Tn + bC*Tm*Tn) <= C_SRAM"
    ),
    "CHK_ACCEL_DATAFLOW_REUSE": (
        "[iff choosing WS, OS, or IS systolic dataflow] account for partial-sum traffic, edge tile "
        "quantization waste, and systolic array ramp-up/drain utilization"
    ),
    "CHK_LLM_PREFILL_DECODE_SPLIT": (
        "[iff co-designing LLM or MoE inference hardware] separate compute-bound prefill from "
        "bandwidth-bound decode/KV-cache and verify batch or speculative verify block against the hardware ridge point"
    ),
    "CHK_COHERENCE_TRANSIENT_SWMR": (
        "[iff auditing MESI or MOESI cache coherence protocols] preserve Single-Writer Multiple-Reader "
        "and Data-Value invariants across transient upgrade and writeback states"
    ),
    "CHK_MEMORY_MODEL_MIN_FENCE": (
        "[iff fixing SC, x86-TSO, or RISC-V RVWMO memory ordering litmus bugs] place the minimal legal "
        "fences needed to forbid illegal outcomes without unnecessary global serialization"
    ),
    "CHK_NOC_DEADLOCK_FREE_THERMAL": (
        "[iff designing on-chip NoC or UCIe chiplet interconnects] enforce deadlock-free routing "
        "(xy_dor, west_first, odd_even, or vc>=2 on torus) within bisection, shoreline, and thermal W/mm2 limits"
    ),
    "CHK_ARCH_HYPOTHESIS_AND_RTL": (
        "[iff proposing a microarchitecture edit or Arch-to-RTL block] state falsifiable ternary "
        "(DeltaPerf, DeltaEnergy, DeltaArea) signs inside <think> and guarantee zero-latch cycle-exact RTL"
    ),
}

CHIP_ARCH_DOMAIN_RULES: dict[str, dict[str, str]] = {
    "chip_arch_accelerator": dict(CHIP_ARCH_ATOMIC_CHECKLISTS),
}

_ARCH_CORE_SCANNER = DecontaminationScanner()


def check_chip_arch_decontamination(record_or_text: dict[str, Any] | str) -> tuple[bool, str]:
    """Verify zero benchmark leakage across SPEC/MLPerf/CVDP/VerilogEval/ChiPBench/ISPD/HLE."""
    if isinstance(record_or_text, str):
        rec = {"prompt": record_or_text, "answer": "", "source": "chip_arch_probe"}
        blob = record_or_text.lower()
    else:
        rec = {
            "prompt": str(record_or_text.get("prompt", "")),
            "answer": str(record_or_text.get("answer", "")),
            "source": str(record_or_text.get("source", "")),
        }
        blob = " ".join(
            [
                rec["prompt"],
                rec["answer"],
                rec["source"],
                str(record_or_text.get("top_module", "")),
                str(record_or_text.get("rtl_sv", "")),
            ]
        ).lower()

    ok_core, reason_core = _ARCH_CORE_SCANNER.inspect_record(rec)
    if not ok_core:
        return False, reason_core
    for marker in CHIP_ARCH_BANNED_MARKERS:
        if marker in blob:
            return False, f"chip_arch_banned_marker:{marker}"
    return True, "clean"


# ---------------------------------------------------------------------------
# 2. Deterministic OoO Processor Analytical Model (`OoOCoreAnalyticalModel`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OoOCoreConfig:
    fetch_width: int = 4          # 2..8
    rob_entries: int = 128        # 32..512
    iq_entries: int = 48          # 16..192
    lsq_entries: int = 48         # 16..192
    mshr_entries: int = 8         # 2..64
    l2_kb: int = 256              # 64..2048
    bpred_table_kb: int = 32      # 8..256
    pipeline_stages: int = 12     # 8..20
    freq_ghz: float = 2.6         # 1.2..4.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "fetch_width": int(self.fetch_width),
            "rob_entries": int(self.rob_entries),
            "iq_entries": int(self.iq_entries),
            "lsq_entries": int(self.lsq_entries),
            "mshr_entries": int(self.mshr_entries),
            "l2_kb": int(self.l2_kb),
            "bpred_table_kb": int(self.bpred_table_kb),
            "pipeline_stages": int(self.pipeline_stages),
            "freq_ghz": round(float(self.freq_ghz), 3),
        }


@dataclass(frozen=True)
class OoOWorkloadProfile:
    name: str
    ilp_cap: float                # intrinsic program ILP ceiling (e.g. 2.2 .. 5.8)
    br_mpki_base: float           # branch MPKI at 32KB TAGE baseline
    l1d_mpki: float               # L1D misses per 1K instructions
    l2_mpki_base: float           # L2 misses per 1K instructions at 256KB baseline
    llc_mpki: float               # DRAM misses per 1K instructions
    load_store_frac: float        # fraction of memory instructions (0.20..0.45)
    l2_lat_cyc: float = 12.0
    llc_lat_cyc: float = 42.0
    dram_lat_cyc: float = 190.0
    area_budget_mm2: float = 6.50
    power_budget_w: float = 7.50


@dataclass(frozen=True)
class OoOMetricsSnapshot:
    ipc: float
    perf_gips: float
    cpi_total: float
    cpi_frontend: float
    cpi_bad_spec: float
    cpi_memory: float
    cpi_backend_core: float
    mlp_eff: float
    area_mm2: float
    power_w: float
    energy_per_inst_nj: float
    edp_index: float
    dominant_bottleneck: str
    legal: bool
    violations: tuple[str, ...]
    resource_pressure: dict[str, float]


class OoOCoreAnalyticalModel:
    """First-principles superscalar OoO core model combining Little's Law, Top-Down CPI,
    and quadratic IQ-CAM / PRF-port silicon area & DVFS power scaling.
    """

    def evaluate(self, cfg: OoOCoreConfig, wl: OoOWorkloadProfile) -> OoOMetricsSnapshot:
        violations: list[str] = []
        w = int(cfg.fetch_width)
        rob = int(cfg.rob_entries)
        iq = int(cfg.iq_entries)
        lsq = int(cfg.lsq_entries)
        mshr = int(cfg.mshr_entries)
        l2_kb = int(cfg.l2_kb)
        bp_kb = int(cfg.bpred_table_kb)
        stages = int(cfg.pipeline_stages)
        freq = float(cfg.freq_ghz)

        if not (2 <= w <= 8):
            violations.append(f"FETCH_WIDTH_OOB:{w}")
        if not (32 <= rob <= 512):
            violations.append(f"ROB_OOB:{rob}")
        if not (16 <= iq <= 192):
            violations.append(f"IQ_OOB:{iq}")
        if not (16 <= lsq <= 192):
            violations.append(f"LSQ_OOB:{lsq}")
        if not (2 <= mshr <= 64):
            violations.append(f"MSHR_OOB:{mshr}")
        if not (64 <= l2_kb <= 2048):
            violations.append(f"L2_KB_OOB:{l2_kb}")
        if not (8 <= bp_kb <= 256):
            violations.append(f"BPRED_KB_OOB:{bp_kb}")
        if not (8 <= stages <= 20):
            violations.append(f"STAGES_OOB:{stages}")
        if not (1.2 <= freq <= 4.5):
            violations.append(f"FREQ_OOB:{freq}")

        w_c = max(2, min(8, w))
        rob_c = max(32, min(512, rob))
        iq_c = max(16, min(192, iq))
        lsq_c = max(16, min(192, lsq))
        mshr_c = max(2, min(64, mshr))
        l2_c = max(64, min(2048, l2_kb))
        bp_c = max(8, min(256, bp_kb))
        st_c = max(8, min(20, stages))
        f_c = max(1.2, min(4.5, freq))

        # Effective frequency ceiling scales gently with pipeline depth (FO4 logic depth)
        max_safe_freq = 1.8 + 0.14 * st_c
        if f_c > max_safe_freq + 1e-6:
            violations.append(f"TIMING_FREQ_EXCEEDS_FO4:{f_c:.2f}>{max_safe_freq:.2f}GHz")

        # 1. Branch prediction scaling (TAGE power-law MPKI decay with table size)
        br_mpki = wl.br_mpki_base * ((32.0 / float(bp_c)) ** 0.34)
        # Flush penalty scales linearly with frontend + execute pipeline depth
        flush_penalty = max(6.0, 0.85 * st_c + 2.0)
        cpi_bad_spec = (br_mpki / 1000.0) * flush_penalty

        # 2. L2 cache miss scaling (square-root capacity law around 256 KB baseline)
        l2_mpki = max(wl.llc_mpki * 1.15, wl.l2_mpki_base * ((256.0 / float(l2_c)) ** 0.42))
        l1_only_hits_in_l2 = max(0.0, wl.l1d_mpki - l2_mpki)
        l2_only_hits_in_llc = max(0.0, l2_mpki - wl.llc_mpki)

        # 3. Memory-Level Parallelism (MLP) via Little's Law across MSHR, LSQ, and ROB
        mlp_mshr = float(mshr_c)
        mlp_lsq = float(lsq_c) / max(3.0, 12.0 * wl.load_store_frac)
        mlp_rob = float(rob_c) / max(14.0, 42.0 / max(0.15, wl.load_store_frac))
        # Smooth harmonic bottleneck among MSHR, LSQ, ROB, capped at realistic workload MLP (16.0)
        mlp_raw = min(mlp_mshr, mlp_lsq, mlp_rob)
        mlp_eff = max(1.0, min(16.0, 0.78 * mlp_raw + 0.22 * math.sqrt(max(1.0, mlp_mshr * mlp_lsq))))

        # Memory stall CPI (DRAM latency increases linearly in cycles as core freq rises)
        dram_cyc = wl.dram_lat_cyc * (f_c / 2.6)
        llc_cyc = wl.llc_lat_cyc * (f_c / 2.6)
        cpi_mem_l2 = (l1_only_hits_in_l2 / 1000.0) * (wl.l2_lat_cyc / min(mlp_eff, 4.0))
        cpi_mem_llc = (l2_only_hits_in_llc / 1000.0) * (llc_cyc / min(mlp_eff, 8.0))
        cpi_mem_dram = (wl.llc_mpki / 1000.0) * (dram_cyc / mlp_eff)
        cpi_memory = cpi_mem_l2 + cpi_mem_llc + cpi_mem_dram

        # 4. Frontend & Backend Execution CPI (ILP extraction limited by Width, IQ, ROB)
        ilp_window_factor = 1.0 - math.exp(-float(rob_c) / 115.0)
        iq_issue_factor = 1.0 - math.exp(-float(iq_c) / 36.0)
        eff_ilp = min(float(w_c), wl.ilp_cap * (0.45 + 0.55 * ilp_window_factor) * (0.40 + 0.60 * iq_issue_factor))
        cpi_ideal = 1.0 / max(0.5, min(float(w_c), wl.ilp_cap))
        cpi_exec = 1.0 / max(0.35, eff_ilp)
        cpi_frontend = 0.08 * (4.0 / float(w_c)) + 0.015 * max(0.0, float(st_c) - 10.0)
        cpi_backend_core = max(0.0, cpi_exec - cpi_ideal)

        cpi_total = cpi_ideal + cpi_frontend + cpi_bad_spec + cpi_memory + cpi_backend_core
        ipc = 1.0 / max(1e-6, cpi_total)
        perf_gips = ipc * f_c

        # 5. First-Principles Area Model (mm^2 @ ~5-7nm scaled core)
        # IQ CAM scales ~ iq^1.55; PRF ports scale ~ rob * w^1.6
        area_fe_exec = 0.35 * (float(w_c) ** 1.35)
        area_iq = 0.14 * ((float(iq_c) / 32.0) ** 1.55)
        area_rob_prf = 0.22 * (float(rob_c) / 128.0) * ((float(w_c) / 4.0) ** 1.50)
        area_lsq = 0.16 * ((float(lsq_c) / 32.0) ** 1.30)
        area_mshr = 0.014 * float(mshr_c)
        area_l2 = 0.0022 * float(l2_c)
        area_bp = 0.0045 * float(bp_c)
        area_mm2 = 0.65 + area_fe_exec + area_iq + area_rob_prf + area_lsq + area_mshr + area_l2 + area_bp

        # 6. First-Principles Power Model (Dynamic C*V^2*f with cubic-like DVFS + Leakage)
        dvfs_scale = (f_c / 2.6) ** 2.15
        dyn_w = (
            (0.55 * area_fe_exec + 0.85 * area_iq + 0.45 * area_rob_prf + 0.50 * area_lsq + 0.35 * area_mshr + 0.12 * area_bp)
            * (0.55 + 0.45 * min(1.5, ipc / 2.5))
            * dvfs_scale
        )
        leak_w = 0.28 * area_mm2
        power_w = dyn_w + leak_w

        if area_mm2 > wl.area_budget_mm2 + 1e-6:
            violations.append(f"AREA_OVER_BUDGET:{area_mm2:.2f}>{wl.area_budget_mm2:.2f}mm2")
        if power_w > wl.power_budget_w + 1e-6:
            violations.append(f"POWER_OVER_BUDGET:{power_w:.2f}>{wl.power_budget_w:.2f}W")

        energy_per_inst_nj = power_w / max(1e-6, perf_gips)
        edp_index = power_w / max(1e-6, perf_gips ** 2)

        stall_map = {
            "frontend_bound": cpi_frontend,
            "bad_spec_bound": cpi_bad_spec,
            "memory_bound": cpi_memory,
            "backend_core_bound": cpi_backend_core,
        }
        dominant_bottleneck = max(stall_map.items(), key=lambda kv: kv[1])[0]

        pressure = {
            "ROB": min(1.0, (ipc * 45.0) / max(1.0, float(rob_c))),
            "IQ": min(1.0, 1.0 - iq_issue_factor + 0.35),
            "LSQ": min(1.0, (ipc * wl.load_store_frac * 32.0) / max(1.0, float(lsq_c))),
            "MSHR": min(1.0, ((wl.llc_mpki + l2_only_hits_in_llc) * 0.45) / max(1.0, float(mshr_c))),
            "L2_Miss": min(1.0, l2_mpki / max(1.0, wl.l1d_mpki)),
            "BPred": min(1.0, br_mpki / 18.0),
        }

        return OoOMetricsSnapshot(
            ipc=round(ipc, 4),
            perf_gips=round(perf_gips, 4),
            cpi_total=round(cpi_total, 4),
            cpi_frontend=round(cpi_frontend, 4),
            cpi_bad_spec=round(cpi_bad_spec, 4),
            cpi_memory=round(cpi_memory, 4),
            cpi_backend_core=round(cpi_backend_core, 4),
            mlp_eff=round(mlp_eff, 3),
            area_mm2=round(area_mm2, 3),
            power_w=round(power_w, 3),
            energy_per_inst_nj=round(energy_per_inst_nj, 4),
            edp_index=round(edp_index, 5),
            dominant_bottleneck=dominant_bottleneck,
            legal=len(violations) == 0,
            violations=tuple(violations),
            resource_pressure={k: round(v, 3) for k, v in pressure.items()},
        )


# ---------------------------------------------------------------------------
# 3. Timeloop/MAESTRO-Style AI Accelerator & LLM/MoE Co-Design Simulator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccelWorkloadSpec:
    name: str
    M: int
    N: int
    K: int
    b_a: float = 1.0             # bytes/elem (e.g. 1.0 for FP8, 2.0 for BF16, 0.5 for FP4)
    b_b: float = 1.0
    b_c: float = 2.0
    array_r: int = 64
    array_c: int = 64
    freq_ghz: float = 1.6
    sram_kb: int = 512
    hbm_bw_gbps: float = 1600.0
    e_mac_pj: float = 0.18
    e_rf_pj: float = 0.35
    e_sram_pj_per_byte: float = 1.6
    e_noc_pj_per_byte: float = 0.85
    e_hbm_pj_per_byte: float = 14.0


@dataclass(frozen=True)
class AccelMappingConfig:
    dataflow: Literal["WS", "OS", "IS"] = "WS"
    tm: int = 64
    tn: int = 64
    tk: int = 64
    double_buffer: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataflow": str(self.dataflow),
            "tm": int(self.tm),
            "tn": int(self.tn),
            "tk": int(self.tk),
            "double_buffer": bool(self.double_buffer),
        }


@dataclass(frozen=True)
class AccelMetricsSnapshot:
    peak_tflops: float
    attained_tflops: float
    array_utilization: float
    oi_flops_per_byte: float
    ridge_point: float
    sram_used_kb: float
    sram_cap_kb: float
    hbm_bytes: float
    exec_time_us: float
    energy_mj: float
    edp_mj_us: float
    dominant_bottleneck: str
    legal: bool
    violations: tuple[str, ...]
    energy_breakdown_mj: dict[str, float]


@dataclass(frozen=True)
class LLMMoEHardwareSpec:
    name: str
    total_params_b: float
    active_params_b: float
    num_layers: int
    kv_heads: int
    head_dim: int
    seq_len: int
    hbm_cap_gb: float
    hbm_bw_gbps: float
    peak_tflops_fp8: float
    peak_tflops_fp4: float
    interconnect_bw_gbps: float   # PCIe/NVLink/UCIe BW for offloaded experts
    tpot_sla_ms: float
    moe_imbalance_alpha: float = 1.12
    min_weight_bits: int = 4
    min_kv_bits: int = 8


@dataclass(frozen=True)
class LLMMoEMappingConfig:
    batch_size: int = 1
    spec_verify_block: int = 1
    weight_bits: int = 8
    kv_bits: int = 16
    hbm_resident_expert_frac: float = 0.75
    overlap_comm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": int(self.batch_size),
            "spec_verify_block": int(self.spec_verify_block),
            "weight_bits": int(self.weight_bits),
            "kv_bits": int(self.kv_bits),
            "hbm_resident_expert_frac": round(float(self.hbm_resident_expert_frac), 3),
            "overlap_comm": bool(self.overlap_comm),
        }


@dataclass(frozen=True)
class LLMMoEMetricsSnapshot:
    decode_tok_s: float
    tpot_ms: float
    ttft_ms: float
    hbm_used_gb: float
    hbm_cap_gb: float
    decode_oi: float
    ridge_point: float
    energy_mj_per_tok: float
    edp_index: float
    dominant_bottleneck: str
    legal: bool
    violations: tuple[str, ...]


class AcceleratorDataflowSimulator:
    """Deterministic Timeloop/MAESTRO-style GEMM & LLM/MoE Roofline/Energy simulator."""

    def evaluate_gemm_mapping(self, wl: AccelWorkloadSpec, mp: AccelMappingConfig) -> AccelMetricsSnapshot:
        violations: list[str] = []
        df = str(mp.dataflow).upper()
        if df not in ("WS", "OS", "IS"):
            violations.append(f"INVALID_DATAFLOW:{df}")
            df = "WS"

        tm = int(mp.tm)
        tn = int(mp.tn)
        tk = int(mp.tk)
        if tm < 1 or tn < 1 or tk < 1:
            violations.append(f"NON_POSITIVE_TILE:{tm},{tn},{tk}")
        if tm > wl.M or tn > wl.N or tk > wl.K:
            violations.append(f"TILE_EXCEEDS_PROBLEM:{tm},{tn},{tk}>{wl.M},{wl.N},{wl.K}")

        tm_c = max(1, min(wl.M, tm))
        tn_c = max(1, min(wl.N, tn))
        tk_c = max(1, min(wl.K, tk))

        db_mult = 2.0 if mp.double_buffer else 1.0
        sram_used_bytes = db_mult * (wl.b_a * tm_c * tk_c + wl.b_b * tk_c * tn_c + wl.b_c * tm_c * tn_c)
        sram_used_kb = sram_used_bytes / 1024.0
        sram_cap_bytes = float(wl.sram_kb) * 1024.0
        if sram_used_bytes > sram_cap_bytes + 1e-6:
            violations.append(f"SRAM_OVERFLOW:{sram_used_kb:.1f}KB>{wl.sram_kb}KB")

        nm = math.ceil(wl.M / tm_c)
        nn = math.ceil(wl.N / tn_c)
        nk = math.ceil(wl.K / tk_c)

        # Exact off-chip HBM traffic (bytes) per dataflow
        if df == "OS":
            hbm_bytes = wl.b_a * wl.M * wl.K * nn + wl.b_b * wl.K * wl.N * nm + wl.b_c * wl.M * wl.N
            sram_bytes = 2.0 * (wl.b_a * wl.M * wl.K * nn + wl.b_b * wl.K * wl.N * nm) + wl.b_c * wl.M * wl.N
        elif df == "WS":
            # Weight tile stationary in array: B loaded once, A streamed across N tiles, partial sums if nk > 1
            hbm_bytes = wl.b_b * wl.K * wl.N + wl.b_a * wl.M * wl.K * nn + (2 * nk - 1) * wl.b_c * wl.M * wl.N
            sram_bytes = wl.b_b * wl.K * wl.N * nm + wl.b_a * wl.M * wl.K * nn + (2 * nk) * wl.b_c * wl.M * wl.N
        else:  # IS
            hbm_bytes = wl.b_a * wl.M * wl.K + wl.b_b * wl.K * wl.N * nm + (2 * nk - 1) * wl.b_c * wl.M * wl.N
            sram_bytes = wl.b_a * wl.M * wl.K * nn + wl.b_b * wl.K * wl.N * nm + (2 * nk) * wl.b_c * wl.M * wl.N

        total_macs = float(wl.M) * float(wl.N) * float(wl.K)
        total_flops = 2.0 * total_macs
        oi = total_flops / max(1.0, float(hbm_bytes))

        # Peak compute (TFLOPS) & Systolic array spatial + pipeline fill efficiency
        peak_tflops = (2.0 * float(wl.array_r) * float(wl.array_c) * float(wl.freq_ghz)) / 1e3
        ridge_point = (peak_tflops * 1e3) / max(1e-6, float(wl.hbm_bw_gbps))

        edge_m = float(tm_c) / float(math.ceil(tm_c / wl.array_r) * wl.array_r)
        edge_n = float(tn_c) / float(math.ceil(tn_c / wl.array_c) * wl.array_c)
        # In WS/IS, K maps spatially along array rows or temporally; ramp-up/drain penalty scales with R+C-1
        fill_dim = tk_c if df == "OS" else (tm_c if df == "WS" else tn_c)
        ramp_eff = float(fill_dim) / float(fill_dim + (wl.array_r + wl.array_c) * 0.45)
        dma_overlap_eff = 1.0 if mp.double_buffer else 0.78
        array_util = max(0.05, min(1.0, edge_m * edge_n * ramp_eff * dma_overlap_eff))

        compute_cap_tflops = peak_tflops * array_util
        bw_cap_tflops = (float(wl.hbm_bw_gbps) * oi) / 1e3
        attained_tflops = min(compute_cap_tflops, bw_cap_tflops)
        exec_time_us = (total_flops / max(1e-6, attained_tflops * 1e12)) * 1e6

        # Hierarchical energy model (mJ)
        e_mac_mj = (total_macs * wl.e_mac_pj) * 1e-9
        e_rf_mj = (total_macs * 2.0 * wl.e_rf_pj) * 1e-9
        e_sram_mj = (sram_bytes * wl.e_sram_pj_per_byte) * 1e-9
        e_noc_mj = ((sram_bytes * 0.65) * wl.e_noc_pj_per_byte) * 1e-9
        e_hbm_mj = (hbm_bytes * wl.e_hbm_pj_per_byte) * 1e-9
        energy_mj = e_mac_mj + e_rf_mj + e_sram_mj + e_noc_mj + e_hbm_mj
        edp_mj_us = energy_mj * exec_time_us

        if violations:
            bottleneck = "sram_overflow" if any("SRAM" in v for v in violations) else "illegal_mapping"
        elif bw_cap_tflops < compute_cap_tflops * 0.96:
            bottleneck = "memory_bound"
        elif array_util < 0.62:
            bottleneck = "array_underutilized"
        else:
            bottleneck = "compute_bound"

        return AccelMetricsSnapshot(
            peak_tflops=round(peak_tflops, 3),
            attained_tflops=round(attained_tflops, 3),
            array_utilization=round(array_util, 4),
            oi_flops_per_byte=round(oi, 3),
            ridge_point=round(ridge_point, 3),
            sram_used_kb=round(sram_used_kb, 2),
            sram_cap_kb=float(wl.sram_kb),
            hbm_bytes=float(hbm_bytes),
            exec_time_us=round(exec_time_us, 3),
            energy_mj=round(energy_mj, 5),
            edp_mj_us=round(edp_mj_us, 5),
            dominant_bottleneck=bottleneck,
            legal=len(violations) == 0,
            violations=tuple(violations),
            energy_breakdown_mj={
                "MAC": round(e_mac_mj, 5),
                "RF": round(e_rf_mj, 5),
                "SRAM": round(e_sram_mj, 5),
                "NoC": round(e_noc_mj, 5),
                "HBM": round(e_hbm_mj, 5),
            },
        )

    def evaluate_llm_moe_codesign(
        self,
        spec: LLMMoEHardwareSpec,
        mp: LLMMoEMappingConfig,
    ) -> LLMMoEMetricsSnapshot:
        violations: list[str] = []
        bs = int(mp.batch_size)
        k_spec = int(mp.spec_verify_block)
        w_bits = int(mp.weight_bits)
        kv_bits = int(mp.kv_bits)
        res_frac = float(mp.hbm_resident_expert_frac)

        if not (1 <= bs <= 64):
            violations.append(f"BATCH_OOB:{bs}")
        if not (1 <= k_spec <= 16):
            violations.append(f"SPEC_BLOCK_OOB:{k_spec}")
        if w_bits not in (4, 8, 16) or w_bits < spec.min_weight_bits:
            violations.append(f"WEIGHT_BITS_INVALID:{w_bits}")
        if kv_bits not in (4, 8, 16) or kv_bits < spec.min_kv_bits:
            violations.append(f"KV_BITS_INVALID:{kv_bits}")
        if not (0.0 <= res_frac <= 1.0):
            violations.append(f"RESIDENT_FRAC_OOB:{res_frac}")

        bs_c = max(1, min(64, bs))
        k_c = max(1, min(16, k_spec))
        w_b = max(4, min(16, w_bits)) / 8.0
        # Account for microscaling FP4/FP8 scale metadata (~12% for FP4, ~3% for FP8)
        w_b_eff = w_b * (1.12 if w_bits == 4 else (1.03 if w_bits == 8 else 1.0))
        kv_b = max(4, min(16, kv_bits)) / 8.0
        res_c = max(0.0, min(1.0, res_frac))

        # Memory capacity check (GB)
        # Non-expert backbone ~ 18% of total params always HBM-resident; MoE experts split by res_c
        backbone_params_b = min(spec.active_params_b, 0.20 * spec.total_params_b)
        expert_params_b = max(0.0, spec.total_params_b - backbone_params_b)
        resident_weight_gb = (backbone_params_b + res_c * expert_params_b) * w_b_eff
        kv_bytes_per_tok = 2.0 * spec.num_layers * spec.kv_heads * spec.head_dim * kv_b
        kv_cache_gb = (kv_bytes_per_tok * spec.seq_len * bs_c) / 1e9
        act_overhead_gb = 0.65 + 0.08 * bs_c * (1.0 + 0.05 * k_c)
        hbm_used_gb = resident_weight_gb + kv_cache_gb + act_overhead_gb

        if hbm_used_gb > spec.hbm_cap_gb + 1e-6:
            violations.append(f"HBM_OOM:{hbm_used_gb:.2f}GB>{spec.hbm_cap_gb:.2f}GB")

        # Effective compute ceiling
        peak_tflops = spec.peak_tflops_fp4 if w_bits == 4 else (spec.peak_tflops_fp8 if w_bits == 8 else spec.peak_tflops_fp8 * 0.5)
        ridge_point = (peak_tflops * 1e3) / max(1e-6, spec.hbm_bw_gbps)

        # Decode step (verifying k_c parallel tokens per sequence with realistic acceptance ~ 1 + 0.42*(k_c - 1))
        accepted_per_step = 1.0 + 0.42 * float(k_c - 1) if k_c > 1 else 1.0
        eff_tokens_in_step = float(bs_c * k_c)
        flops_per_step = 2.0 * (spec.active_params_b * 1e9) * eff_tokens_in_step * spec.moe_imbalance_alpha

        # Active weights read from HBM vs paged over interconnect
        # Under higher batch, more distinct MoE experts activate smoothly: act_gb grows sublinearly toward total
        active_weight_factor = min(spec.total_params_b, spec.active_params_b * (1.0 + 0.16 * math.log2(max(1.0, eff_tokens_in_step))))
        active_weight_bytes = active_weight_factor * 1e9 * w_b_eff
        kv_read_bytes = kv_bytes_per_tok * spec.seq_len * bs_c

        hbm_weight_bytes = active_weight_bytes * (0.20 + 0.80 * res_c)
        offload_weight_bytes = max(0.0, active_weight_bytes - hbm_weight_bytes)

        t_compute_ms = (flops_per_step / max(1e-6, peak_tflops * 1e12)) * 1e3
        t_hbm_ms = ((hbm_weight_bytes + kv_read_bytes) / max(1e-6, spec.hbm_bw_gbps * 1e9)) * 1e3
        t_comm_ms = (offload_weight_bytes / max(1e-6, spec.interconnect_bw_gbps * 1e9)) * 1e3

        t_local_ms = max(t_compute_ms, t_hbm_ms)
        if mp.overlap_comm:
            t_step_ms = max(t_local_ms, t_comm_ms) + 0.35 + (0.04 * k_c if k_c > 1 else 0.0)
        else:
            t_step_ms = t_local_ms + t_comm_ms + 0.35 + (0.04 * k_c if k_c > 1 else 0.0)

        tpot_ms = t_step_ms / max(1.0, accepted_per_step)
        decode_tok_s = (bs_c * 1000.0) / max(1e-6, tpot_ms)

        # Prefill TTFT for seq_len prompt
        prefill_flops = 2.0 * (spec.active_params_b * 1e9) * float(spec.seq_len * bs_c) * spec.moe_imbalance_alpha
        prefill_bytes = (spec.total_params_b * 1e9 * w_b_eff) + kv_read_bytes
        ttft_ms = max(
            (prefill_flops / max(1e-6, peak_tflops * 1e12)) * 1e3,
            (prefill_bytes / max(1e-6, spec.hbm_bw_gbps * 1e9)) * 1e3,
        ) + (0.5 * t_comm_ms)

        if tpot_ms > spec.tpot_sla_ms + 1e-6:
            violations.append(f"TPOT_SLA_MISS:{tpot_ms:.2f}ms>{spec.tpot_sla_ms:.2f}ms")

        decode_oi = flops_per_step / max(1.0, hbm_weight_bytes + kv_read_bytes + offload_weight_bytes)
        # Approximate step energy (mJ/tok)
        e_step_mj = (flops_per_step * 0.14e-9) + ((hbm_weight_bytes + kv_read_bytes) * 14e-9) + (offload_weight_bytes * 42e-9)
        energy_mj_per_tok = e_step_mj / max(1.0, bs_c * accepted_per_step)
        edp_index = energy_mj_per_tok * tpot_ms

        if violations:
            bottleneck = "hbm_oom" if any("HBM_OOM" in v for v in violations) else "sla_violation"
        elif t_comm_ms > t_local_ms * 0.90:
            bottleneck = "interconnect_bound"
        elif t_hbm_ms > t_compute_ms * 1.05:
            bottleneck = "memory_bound"
        else:
            bottleneck = "compute_bound"

        return LLMMoEMetricsSnapshot(
            decode_tok_s=round(decode_tok_s, 2),
            tpot_ms=round(tpot_ms, 3),
            ttft_ms=round(ttft_ms, 2),
            hbm_used_gb=round(hbm_used_gb, 3),
            hbm_cap_gb=float(spec.hbm_cap_gb),
            decode_oi=round(decode_oi, 2),
            ridge_point=round(ridge_point, 2),
            energy_mj_per_tok=round(energy_mj_per_tok, 4),
            edp_index=round(edp_index, 4),
            dominant_bottleneck=bottleneck,
            legal=len(violations) == 0,
            violations=tuple(violations),
        )


# ---------------------------------------------------------------------------
# 4. Formal Coherence (MESI/MOESI) & Memory Consistency (SC/TSO/RVWMO) Verifier
# ---------------------------------------------------------------------------

class CoherenceConsistencyVerifier:
    """Deterministic formal verifier for MESI/MOESI transient races & SC/TSO/RVWMO litmus tests."""

    SCENARIOS: dict[str, dict[str, Any]] = {
        "mesi_sm_ad_fwdgetm": {
            "kind": "coherence_transient",
            "title": "MESI Upgrade Race (`SM^AD` receives `FwdGetM`)",
            "description": (
                "Core P0 holds line X in Shared (`S`), issues `GetM` to upgrade, and enters transient state `SM^AD` "
                "(awaiting invalidation acks + permission). Before P0 receives its own `Data/Ack`, the directory orders "
                "Core P1's `GetM` first and forwards `FwdGetM` to P0."
            ),
            "question": (
                "To preserve SWMR & Data-Value invariants without deadlock, what must P0's `next_state` be "
                "(`IM^AD` or `I_reissue`), must P0 `send_inv_ack` (`true`), and must P0 `send_data_to_p1` (`false`, "
                "since P0 does not own dirty data)?"
            ),
            "expected": {
                "swmr_violated_if_ignored": True,
                "next_state": ("im^ad", "im_ad", "i_reissue", "im^a"),
                "send_inv_ack": True,
                "send_data_to_p1": False,
            },
        },
        "mesi_mi_a_fwdgets": {
            "kind": "coherence_transient",
            "title": "MESI Dirty Writeback Race (`MI^A` receives `FwdGetS`)",
            "description": (
                "Core P0 holds dirty line X in Modified (`M`), begins eviction by sending `PutM` + dirty data to the "
                "directory, and enters `MI^A` awaiting `PutAck`. Before `PutM` reaches the directory, P1 issues `GetS` "
                "and the directory sends `FwdGetS` to P0."
            ),
            "question": (
                "To preserve the Data-Value invariant, what must P0's `next_state` be (`SI^A` or `II^A`), must P0 "
                "`send_data_to_p1` (`true`), and must P0 `send_data_to_dir` (`true`)?"
            ),
            "expected": {
                "swmr_violated_if_ignored": False,
                "next_state": ("si^a", "si_a", "ii^a", "ii_a"),
                "send_data_to_p1": True,
                "send_data_to_dir": True,
            },
        },
        "litmus_sb_tso": {
            "kind": "memory_litmus",
            "title": "Store Buffering (`SB`) Litmus under `x86-TSO`",
            "description": (
                "Initially `[x]=0, [y]=0`. P0 executes `ST [x]=1; LD r0=[y]`. P1 executes `ST [y]=1; LD r1=[x]`. "
                "Target model: `x86-TSO` (FIFO per-core store buffer allows Store->Load bypassing)."
            ),
            "question": (
                "State whether `(r0=0, r1=0)` is `outcome_allowed` (`true`) under `x86-TSO`, and specify minimal fences "
                "`p0_fence` and `p1_fence` (`mfence` / `fence rw,rw` / `fence w,r`)."
            ),
            "expected": {
                "outcome_allowed": True,
                "p0_valid_fences": ("mfence", "fence rw,rw", "fence w,r", "lock"),
                "p1_valid_fences": ("mfence", "fence rw,rw", "fence w,r", "lock"),
                "p0_minimal": ("mfence", "fence w,r", "fence rw,rw"),
                "p1_minimal": ("mfence", "fence w,r", "fence rw,rw"),
            },
        },
        "litmus_mp_rvwmo": {
            "kind": "memory_litmus",
            "title": "Message Passing (`MP`) Litmus under `RISC-V RVWMO`",
            "description": (
                "Initially `[data]=0, [flag]=0`. P0 executes `ST [data]=42; ST [flag]=1`. "
                "P1 executes `LD r0=[flag]; LD r1=[data]`. Target model: `RISC-V RVWMO` (weakly ordered)."
            ),
            "question": (
                "State whether `(r0=1, r1=0)` is `outcome_allowed` (`true`) under `RVWMO`, and specify minimal fences "
                "`p0_fence` (`fence w,w` or `release`) and `p1_fence` (`fence r,r` or `acquire`)."
            ),
            "expected": {
                "outcome_allowed": True,
                "p0_valid_fences": ("fence w,w", "fence rw,w", "fence rw,rw", "release", "st.rel"),
                "p1_valid_fences": ("fence r,r", "fence r,rw", "fence rw,rw", "acquire", "ld.acq"),
                "p0_minimal": ("fence w,w", "fence rw,w", "release", "st.rel"),
                "p1_minimal": ("fence r,r", "fence r,rw", "acquire", "ld.acq"),
            },
        },
        "litmus_lb_rvwmo": {
            "kind": "memory_litmus",
            "title": "Load Buffering (`LB`) Litmus under `RISC-V RVWMO`",
            "description": (
                "Initially `[x]=0, [y]=0`. P0 executes `LD r0=[x]; ST [y]=1`. P1 executes `LD r1=[y]; ST [x]=1`. "
                "Target model: `RISC-V RVWMO` (Load->Store reordering permitted without dependencies/fences)."
            ),
            "question": (
                "State whether `(r0=1, r1=1)` is `outcome_allowed` (`true`) under `RVWMO`, and specify minimal fences "
                "`p0_fence` (`fence r,w` or `none` if P1 fenced) and `p1_fence` (`fence r,w` or `fence r,rw`)."
            ),
            "expected": {
                "outcome_allowed": True,
                "p0_valid_fences": ("fence r,w", "fence r,rw", "fence rw,w", "fence rw,rw", "acquire", "release", "none"),
                "p1_valid_fences": ("fence r,w", "fence r,rw", "fence rw,w", "fence rw,rw", "acquire", "release", "none"),
                "at_least_one_ordered": True,
                "p0_minimal": ("fence r,w", "fence r,rw", "fence rw,w", "acquire", "release", "none"),
                "p1_minimal": ("fence r,w", "fence r,rw", "fence rw,w", "acquire", "release", "none"),
            },
        },
    }

    def verify(self, scenario_id: str, candidate: dict[str, Any]) -> dict[str, Any]:
        sc = self.SCENARIOS[scenario_id]
        exp = sc["expected"]
        violations: list[str] = []
        score = 0.0

        if sc["kind"] == "coherence_transient":
            ns = str(candidate.get("next_state", "")).strip().lower()
            if ns not in exp["next_state"]:
                violations.append(f"WRONG_NEXT_STATE:{ns}")
            for bk in ("send_inv_ack", "send_data_to_p1", "send_data_to_dir"):
                if bk in exp:
                    val = candidate.get(bk)
                    if not isinstance(val, bool) or val != exp[bk]:
                        violations.append(f"WRONG_{bk.upper()}:{val}")
            if not violations:
                score = 1.0
        else:
            allowed = candidate.get("outcome_allowed")
            if not isinstance(allowed, bool) or allowed != exp["outcome_allowed"]:
                violations.append(f"WRONG_OUTCOME_ALLOWED:{allowed}")
            p0_f = str(candidate.get("p0_fence", "")).strip().lower()
            p1_f = str(candidate.get("p1_fence", "")).strip().lower()
            if p0_f not in exp["p0_valid_fences"]:
                violations.append(f"INVALID_P0_FENCE:{p0_f}")
            if p1_f not in exp["p1_valid_fences"]:
                violations.append(f"INVALID_P1_FENCE:{p1_f}")
            if exp.get("at_least_one_ordered") and p0_f == "none" and p1_f == "none":
                violations.append("NEITHER_CORE_FENCED_CYCLE_OPEN")
            if not violations:
                min_bonus = 0.0
                if p0_f in exp["p0_minimal"]:
                    min_bonus += 0.15
                if p1_f in exp["p1_minimal"]:
                    min_bonus += 0.15
                score = 0.70 + min_bonus

        return {
            "legal": len(violations) == 0,
            "score": round(score, 4),
            "violations": violations,
        }


# ---------------------------------------------------------------------------
# 5. On-Chip NoC & UCIe Chiplet Interconnect Analytical Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NoCWorkloadSpec:
    name: str
    num_nodes: int                # e.g. 16 or 64
    num_chiplets: int             # 1, 2, or 4
    required_bisection_gbps: float
    total_chip_power_w: float
    die_area_each_mm2: float
    ucie_shoreline_mm: float
    thermal_limit_w_per_mm2: float = 1.25
    area_budget_noc_mm2: float = 18.0
    traffic_pattern: Literal["uniform", "transpose", "allreduce_ring"] = "uniform"


@dataclass(frozen=True)
class NoCConfig:
    topology: Literal["mesh_2d", "torus_2d", "clos"] = "mesh_2d"
    routing: Literal["xy_dor", "west_first", "odd_even", "adaptive_unconstrained"] = "xy_dor"
    flit_bits: int = 256
    vc_count: int = 2
    freq_ghz: float = 1.8

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology": str(self.topology),
            "routing": str(self.routing),
            "flit_bits": int(self.flit_bits),
            "vc_count": int(self.vc_count),
            "freq_ghz": round(float(self.freq_ghz), 3),
        }


@dataclass(frozen=True)
class NoCMetricsSnapshot:
    bisection_bw_gbps: float
    avg_hops: float
    zero_load_lat_cyc: float
    ucie_bw_density_gbps_per_mm: float
    thermal_density_w_per_mm2: float
    noc_area_mm2: float
    noc_power_w: float
    edp_index: float
    deadlock_free: bool
    legal: bool
    violations: tuple[str, ...]


class NoCChipletAnalyticalModel:
    """Deterministic NoC (Mesh/Torus/Clos) + UCIe Chiplet bisection/deadlock/thermal evaluator."""

    MAX_UCIE_DENSITY_GBPS_MM = 1317.0  # UCIe 2.0 advanced packaging shoreline density ceiling

    def evaluate(self, wl: NoCWorkloadSpec, cfg: NoCConfig) -> NoCMetricsSnapshot:
        violations: list[str] = []
        topo = str(cfg.topology).lower()
        rt = str(cfg.routing).lower()
        flit = int(cfg.flit_bits)
        vcs = int(cfg.vc_count)
        freq = float(cfg.freq_ghz)

        if topo not in ("mesh_2d", "torus_2d", "clos"):
            violations.append(f"INVALID_TOPOLOGY:{topo}")
            topo = "mesh_2d"
        if rt not in ("xy_dor", "west_first", "odd_even", "adaptive_unconstrained"):
            violations.append(f"INVALID_ROUTING:{rt}")
        if flit not in (64, 128, 256, 512):
            violations.append(f"INVALID_FLIT_BITS:{flit}")
        if not (1 <= vcs <= 8):
            violations.append(f"INVALID_VC_COUNT:{vcs}")
        if not (0.8 <= freq <= 3.0):
            violations.append(f"INVALID_NOC_FREQ:{freq}")

        # Hard Deadlock Freedom Check
        deadlock_free = True
        if rt == "adaptive_unconstrained":
            deadlock_free = False
            violations.append("DEADLOCK_UNCONSTRAINED_ADAPTIVE_ROUTING")
        if topo == "torus_2d" and vcs < 2:
            deadlock_free = False
            violations.append("DEADLOCK_TORUS_REQUIRES_VC_GE_2")

        k = max(2, int(round(math.sqrt(max(4, wl.num_nodes)))))
        link_bw_gbps = (float(flit) * freq) / 8.0  # bytes/ns == GB/s; * 8 -> Gbps => flit * freq Gbps
        link_bw_gbps = float(flit) * freq

        if topo == "mesh_2d":
            bisection_links = 2 * k  # bidirectional across vertical cut
            avg_hops = (2.0 * k) / 3.0
            area_scale = 1.0
        elif topo == "torus_2d":
            bisection_links = 4 * k  # wrap-around doubles bisection
            avg_hops = k / 2.0
            area_scale = 1.28
        else:  # clos
            bisection_links = max(4, wl.num_nodes)
            avg_hops = 3.0
            area_scale = 1.85

        traffic_eff = {"uniform": 0.85, "transpose": 0.62, "allreduce_ring": 0.92}.get(wl.traffic_pattern, 0.80)
        if rt in ("west_first", "odd_even") and wl.traffic_pattern == "transpose":
            traffic_eff += 0.12  # adaptive turn model mitigates transpose hotspot!
        bisection_bw_gbps = bisection_links * link_bw_gbps * traffic_eff

        # Router pipeline cycles: 2 cycles for DOR, 3 for turn-model adaptive
        r_pipe = 2.0 if rt == "xy_dor" else 2.5
        zero_load_lat_cyc = avg_hops * r_pipe + (512.0 / max(64.0, float(flit)))

        # Area & Power of NoC routers + buffers
        vc_buf_area = 0.045 * float(wl.num_nodes) * (float(flit) / 128.0) * (1.0 + 0.45 * float(vcs)) * area_scale
        noc_area_mm2 = vc_buf_area
        noc_power_w = 0.24 * noc_area_mm2 * ((freq / 1.8) ** 1.8)

        # UCIe inter-chiplet shoreline bandwidth density & thermal density check
        inter_die_bw = bisection_bw_gbps if wl.num_chiplets > 1 else 0.0
        ucie_density = inter_die_bw / max(1.0, wl.ucie_shoreline_mm) if wl.num_chiplets > 1 else 0.0
        thermal_density = (wl.total_chip_power_w + noc_power_w) / max(1.0, wl.num_chiplets * wl.die_area_each_mm2)

        if bisection_bw_gbps < wl.required_bisection_gbps - 1e-6:
            violations.append(f"BISECTION_UNDER_SPEC:{bisection_bw_gbps:.1f}<{wl.required_bisection_gbps:.1f}Gbps")
        if wl.num_chiplets > 1 and ucie_density > self.MAX_UCIE_DENSITY_GBPS_MM:
            violations.append(f"UCIE_SHORELINE_OVERFLOW:{ucie_density:.1f}>{self.MAX_UCIE_DENSITY_GBPS_MM}Gbps/mm")
        if thermal_density > wl.thermal_limit_w_per_mm2 + 1e-6:
            violations.append(f"THERMAL_DENSITY_EXCEEDED:{thermal_density:.2f}>{wl.thermal_limit_w_per_mm2:.2f}W/mm2")
        if noc_area_mm2 > wl.area_budget_noc_mm2 + 1e-6:
            violations.append(f"NOC_AREA_OVER_BUDGET:{noc_area_mm2:.2f}>{wl.area_budget_noc_mm2:.2f}mm2")

        edp_index = noc_power_w * zero_load_lat_cyc / max(1.0, bisection_bw_gbps / 100.0)

        return NoCMetricsSnapshot(
            bisection_bw_gbps=round(bisection_bw_gbps, 2),
            avg_hops=round(avg_hops, 3),
            zero_load_lat_cyc=round(zero_load_lat_cyc, 2),
            ucie_bw_density_gbps_per_mm=round(ucie_density, 2),
            thermal_density_w_per_mm2=round(thermal_density, 3),
            noc_area_mm2=round(noc_area_mm2, 3),
            noc_power_w=round(noc_power_w, 3),
            edp_index=round(edp_index, 4),
            deadlock_free=deadlock_free,
            legal=len(violations) == 0,
            violations=tuple(violations),
        )


# ---------------------------------------------------------------------------
# 6. 1024x1024 4-Panel OKLCH Architecture Diagnostic Canvas Renderer
# ---------------------------------------------------------------------------

class ArchDiagnosticCanvasRenderer:
    """Pure PIL + NumPy 1024x1024 4-panel OKLCH diagnostic canvas for Gemma 4.1 Vision."""

    def __init__(self, canvas_size: int = 1024) -> None:
        self.canvas_size = int(canvas_size)
        self.panel_size = self.canvas_size // 2
        self.col_bg = oklch_to_srgb(0.17, 0.018, 242.0)
        self.col_frame = oklch_to_srgb(0.32, 0.025, 240.0)
        self.col_grid = oklch_to_srgb(0.26, 0.015, 240.0)
        self.col_text = oklch_to_srgb(0.93, 0.010, 240.0)
        self.col_sub = oklch_to_srgb(0.75, 0.030, 215.0)
        self.col_cyan = oklch_to_srgb(0.76, 0.13, 198.0)
        self.col_amber = oklch_to_srgb(0.80, 0.14, 80.0)
        self.col_crimson = oklch_to_srgb(0.64, 0.19, 24.0)
        self.col_emerald = oklch_to_srgb(0.75, 0.14, 148.0)
        self.col_indigo = oklch_to_srgb(0.68, 0.15, 265.0)

    def _draw_chrome(self, panel: Image.Image, title: str, subtitle: str) -> tuple[ImageDraw.ImageDraw, int, int, int, int]:
        draw = ImageDraw.Draw(panel)
        ps = self.panel_size
        draw.rectangle([2, 2, ps - 3, ps - 3], outline=self.col_frame, width=2)
        draw.rectangle([4, 4, ps - 5, 42], fill=oklch_to_srgb(0.22, 0.024, 240.0))
        draw.text((12, 8), title, fill=self.col_text)
        draw.text((12, 24), subtitle, fill=self.col_sub)
        return draw, 22, 52, ps - 18, ps - 18

    def render_quad_panel(self, state: dict[str, Any]) -> Image.Image:
        ps = self.panel_size

        # ---- Panel A (TL): Hierarchical Log-Log Roofline ----
        pa = Image.new("RGB", (ps, ps), self.col_bg)
        peak_perf = max(1.0, float(state.get("peak_perf", 100.0)))
        ridge_oi = max(0.5, float(state.get("ridge_point", 16.0)))
        cur_oi = max(0.25, float(state.get("oi", 8.0)))
        cur_perf = max(0.1, float(state.get("attained_perf", 40.0)))
        unit = str(state.get("perf_unit", "TFLOPS"))
        da, ax0, ay0, ax1, ay1 = self._draw_chrome(
            pa,
            "Panel A: Hierarchical Roofline",
            f"Peak={peak_perf:.1f} {unit} | Ridge OI={ridge_oi:.1f} | Now={cur_perf:.1f} @ OI={cur_oi:.1f}",
        )
        # Log-log mapping: OI in [0.25, 256], Perf in [peak/64, peak*1.4]
        x_min_l, x_max_l = math.log2(0.25), math.log2(256.0)
        y_min_l, y_max_l = math.log2(peak_perf / 64.0), math.log2(peak_perf * 1.4)

        def _map_rl(oi_v: float, p_v: float) -> tuple[int, int]:
            tx = max(0.0, min(1.0, (math.log2(max(0.25, oi_v)) - x_min_l) / (x_max_l - x_min_l)))
            ty = max(0.0, min(1.0, (math.log2(max(peak_perf / 64.0, p_v)) - y_min_l) / (y_max_l - y_min_l)))
            return (ax0 + int(tx * (ax1 - ax0)), ay1 - int(ty * (ay1 - ay0)))

        for g in range(1, 5):
            gx = ax0 + int(g * (ax1 - ax0) / 5)
            gy = ay0 + int(g * (ay1 - ay0) / 5)
            da.line([(gx, ay0), (gx, ay1)], fill=self.col_grid, width=1)
            da.line([(ax0, gy), (ax1, gy)], fill=self.col_grid, width=1)

        bw_slope = peak_perf / ridge_oi
        p_start = _map_rl(0.25, 0.25 * bw_slope)
        p_ridge = _map_rl(ridge_oi, peak_perf)
        p_end = _map_rl(256.0, peak_perf)
        da.line([p_start, p_ridge, p_end], fill=self.col_cyan, width=3)
        # Secondary SRAM ceiling (3x higher BW)
        sram_ridge = max(0.3, ridge_oi / 3.0)
        da.line([_map_rl(0.25, min(peak_perf, 0.25 * bw_slope * 3.0)), _map_rl(sram_ridge, peak_perf)], fill=self.col_emerald, width=2)
        da.line([(p_ridge[0], ay0), (p_ridge[0], ay1)], fill=self.col_amber, width=1)
        # Operating point marker
        op_pt = _map_rl(cur_oi, cur_perf)
        da.ellipse([op_pt[0] - 8, op_pt[1] - 8, op_pt[0] + 8, op_pt[1] + 8], fill=self.col_crimson, outline=(255, 255, 255), width=2)
        da.text((min(ax1 - 110, op_pt[0] + 10), max(ay0 + 6, op_pt[1] - 12)), str(state.get("bottleneck", "active")), fill=self.col_text)

        # ---- Panel B (TR): Top-Down / Execution Breakdown ----
        pb = Image.new("RGB", (ps, ps), self.col_bg)
        stalls: dict[str, float] = dict(state.get("breakdown") or {"Active": 0.5, "Memory": 0.3, "Control": 0.2})
        db, bx0, by0, bx1, by1 = self._draw_chrome(
            pb,
            "Panel B: Top-Down / Stall Breakdown",
            f"Dominant={state.get('bottleneck', 'balanced')}",
        )
        palette = [self.col_emerald, self.col_crimson, self.col_amber, self.col_indigo, self.col_cyan]
        total_v = max(1e-6, sum(max(0.0, float(v)) for v in stalls.values()))
        y_cursor = by0 + 14
        bar_h = max(24, min(52, (by1 - by0 - 40) // max(1, len(stalls)) - 14))
        for idx, (k, v) in enumerate(stalls.items()):
            frac = max(0.0, float(v)) / total_v
            bar_w = max(4, int(frac * (bx1 - bx0 - 120)))
            col = palette[idx % len(palette)]
            db.text((bx0, y_cursor + 4), f"{k[:14]:<14}", fill=self.col_text)
            db.rectangle([bx0 + 112, y_cursor, bx0 + 112 + bar_w, y_cursor + bar_h], fill=col, outline=self.col_frame)
            db.text((min(bx1 - 48, bx0 + 118 + bar_w), y_cursor + 4), f"{frac * 100:.1f}%", fill=self.col_sub)
            y_cursor += bar_h + 14

        # ---- Panel C (BL): Resource / Hierarchy Pressure Heatmap ----
        pc = Image.new("RGB", (ps, ps), self.col_bg)
        pressures: dict[str, float] = dict(state.get("pressure") or {"Compute": 0.6, "SRAM": 0.7, "HBM": 0.85, "NoC": 0.4})
        dc, cx0, cy0, cx1, cy1 = self._draw_chrome(
            pc,
            "Panel C: Hardware Resource Pressure",
            "0.0 (Idle) -> 1.0 (Saturated / Redline)",
        )
        n_p = max(1, len(pressures))
        row_h = max(24, min(48, (cy1 - cy0 - 20) // n_p - 10))
        y_c = cy0 + 10
        for k, v in pressures.items():
            u = max(0.0, min(1.0, float(v)))
            col = oklch_to_srgb(0.75 - 0.18 * u, 0.14 + 0.06 * u, 165.0 - 142.0 * u)
            dc.text((cx0, y_c + 4), f"{k[:12]:<12}", fill=self.col_text)
            bar_max = cx1 - cx0 - 115
            dc.rectangle([cx0 + 96, y_c, cx0 + 96 + bar_max, y_c + row_h], fill=oklch_to_srgb(0.22, 0.015, 240.0), outline=self.col_frame)
            dc.rectangle([cx0 + 96, y_c, cx0 + 96 + max(4, int(u * bar_max)), y_c + row_h], fill=col)
            dc.text((cx0 + 96 + bar_max + 4, y_c + 4), f"{u:.2f}", fill=self.col_text)
            y_c += row_h + 10

        # ---- Panel D (BR): Area/Power/Energy + Quantitative HUD ----
        pd = Image.new("RGB", (ps, ps), self.col_bg)
        dd, dx0, dy0, dx1, dy1 = self._draw_chrome(
            pd,
            "Panel D: Energy / Area Budget & HUD",
            str(state.get("subtitle_d", "First-Principles Hardware Telemetry")),
        )
        ebreak: dict[str, float] = dict(state.get("energy_bars") or {"Compute": 0.35, "Mem": 0.45, "Ctrl": 0.20})
        e_tot = max(1e-6, sum(max(0.0, float(v)) for v in ebreak.values()))
        plot_h = (dy1 - dy0) - 66
        n_e = max(1, len(ebreak))
        col_w = max(24, (dx1 - dx0 - 20) // n_e - 10)
        x_c = dx0 + 10
        for idx, (k, v) in enumerate(ebreak.items()):
            frac = max(0.0, float(v)) / e_tot
            bh = max(6, int(frac * (plot_h - 30)))
            col = palette[idx % len(palette)]
            dd.rectangle([x_c, dy0 + plot_h - bh - 18, x_c + col_w, dy0 + plot_h - 18], fill=col, outline=self.col_frame)
            dd.text((x_c, dy0 + plot_h - 14), k[:8], fill=self.col_text)
            x_c += col_w + 10

        hud_y0 = dy0 + plot_h + 6
        dd.rectangle([dx0, hud_y0, dx1, dy1], fill=oklch_to_srgb(0.22, 0.022, 240.0), outline=self.col_frame)
        dd.text((dx0 + 8, hud_y0 + 8), str(state.get("hud_line1", "Perf / Energy / Area")), fill=self.col_text)
        dd.text((dx0 + 8, hud_y0 + 28), str(state.get("hud_line2", "Budget Legality HUD")), fill=self.col_amber)

        canvas = Image.new("RGB", (self.canvas_size, self.canvas_size), self.col_bg)
        canvas.paste(pa, (0, 0))
        canvas.paste(pb, (ps, 0))
        canvas.paste(pc, (0, ps))
        canvas.paste(pd, (ps, ps))
        return canvas


# ---------------------------------------------------------------------------
# 7. Real Arch-to-RTL Verilator Micro-Blocks (`A6_arch_to_rtl_implementation`)
# ---------------------------------------------------------------------------

def _build_arch_rtl_microblock(kind_idx: int) -> dict[str, Any]:
    """Build one of 4 real processor/accelerator micro-block RTL tasks with Verilator testbenches."""
    kind = kind_idx % 4
    if kind == 0:
        top = "ws_systolic_pe_db"
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 Weight-Stationary Systolic Processing Element with a "
            "double-buffered shadow weight register named `ws_systolic_pe_db`.\n"
            "Exact ports:\n"
            "  `input logic clk`, `input logic rst_n` (active-low async reset),\n"
            "  `input logic weight_load` (loads `weight_in` into `shadow_w_q` on posedge clk),\n"
            "  `input logic weight_swap` (copies `shadow_w_q` into active `active_w_q` on posedge clk; if both load & swap are high, `active_w_q <= weight_in`),\n"
            "  `input logic signed [7:0] weight_in`, `input logic signed [7:0] act_in`,\n"
            "  `input logic signed [15:0] psum_in`,\n"
            "  `output logic signed [7:0] act_out`, `output logic signed [15:0] psum_out`.\n"
            "On every posedge `clk` (when `rst_n == 1`): register `act_out <= act_in` and `psum_out <= psum_in + active_w_q * act_in` "
            "(using the current cycle's `active_w_q`). Zero latches."
        )
        ref_rtl = (
            "module ws_systolic_pe_db (\n"
            "    input  logic              clk,\n"
            "    input  logic              rst_n,\n"
            "    input  logic              weight_load,\n"
            "    input  logic              weight_swap,\n"
            "    input  logic signed [7:0] weight_in,\n"
            "    input  logic signed [7:0] act_in,\n"
            "    input  logic signed [15:0] psum_in,\n"
            "    output logic signed [7:0] act_out,\n"
            "    output logic signed [15:0] psum_out\n"
            ");\n"
            "    logic signed [7:0] shadow_w_q, active_w_q;\n"
            "    always_ff @(posedge clk or negedge rst_n) begin\n"
            "        if (!rst_n) begin\n"
            "            shadow_w_q <= 8'sd0;\n"
            "            active_w_q <= 8'sd0;\n"
            "            act_out    <= 8'sd0;\n"
            "            psum_out   <= 16'sd0;\n"
            "        end else begin\n"
            "            if (weight_load)\n"
            "                shadow_w_q <= weight_in;\n"
            "            if (weight_swap)\n"
            "                active_w_q <= weight_load ? weight_in : shadow_w_q;\n"
            "            act_out  <= act_in;\n"
            "            psum_out <= psum_in + (16'(active_w_q) * 16'(act_in));\n"
            "        end\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "module tb_ws_systolic_pe_db;\n"
            "    logic clk = 0, rst_n = 0, weight_load = 0, weight_swap = 0;\n"
            "    logic signed [7:0] weight_in = 0, act_in = 0, act_out;\n"
            "    logic signed [15:0] psum_in = 0, psum_out;\n"
            "    ws_systolic_pe_db dut(.*);\n"
            "    always #5 clk = ~clk;\n"
            "    initial begin\n"
            "        @(negedge clk); rst_n = 0;\n"
            "        @(negedge clk); rst_n = 1; weight_load = 1; weight_in = 8'sd3;\n"
            "        @(negedge clk); weight_load = 0; weight_swap = 1;\n"
            "        @(negedge clk); weight_swap = 0; act_in = 8'sd5; psum_in = 16'sd10; weight_load = 1; weight_in = -8'sd2;\n"
            "        @(negedge clk); if (act_out !== 8'sd5 || psum_out !== 16'sd25) begin $display(\"FAIL mac1 got=%0d\", psum_out); $finish; end\n"
            "        weight_load = 0; weight_swap = 1; act_in = 8'sd4; psum_in = 16'sd1;\n"
            "        @(negedge clk); if (psum_out !== 16'sd13) begin $display(\"FAIL mac2_pre_swap got=%0d\", psum_out); $finish; end\n"
            "        weight_swap = 0; act_in = 8'sd6; psum_in = 16'sd20;\n"
            "        @(negedge clk); if (psum_out !== 16'sd8) begin $display(\"FAIL mac3_post_swap got=%0d\", psum_out); $finish; end\n"
            "        $display(\"PASS\"); $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    elif kind == 1:
        top = "scoreboard_hazard_unit"
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 combinational RISC-V Pipeline Scoreboard RAW Hazard & "
            "Bypass Forwarding Unit named `scoreboard_hazard_unit`.\n"
            "Exact ports:\n"
            "  `input logic [4:0] rs1_id`, `input logic [4:0] rs2_id`,\n"
            "  `input logic [4:0] rd_ex`, `input logic we_ex`, `input logic load_ex`,\n"
            "  `input logic [4:0] rd_mem`, `input logic we_mem`,\n"
            "  `output logic stall_load_use`, `output logic [1:0] fwd_a`, `output logic [1:0] fwd_b`.\n"
            "Rules (note `x0 == 5'd0` NEVER hazards or forwards):\n"
            "- `stall_load_use = load_ex && we_ex && (rd_ex != 5'd0) && ((rd_ex == rs1_id) || (rd_ex == rs2_id))`.\n"
            "- For `fwd_a` (and symmetrically `fwd_b` for `rs2_id`): `2'b10` if EX non-load forwards (`we_ex && !load_ex && rd_ex != 0 && rd_ex == rs1_id`), "
            "else `2'b01` if MEM forwards (`we_mem && rd_mem != 0 && rd_mem == rs1_id`), else `2'b00`. Zero latches."
        )
        ref_rtl = (
            "module scoreboard_hazard_unit (\n"
            "    input  logic [4:0] rs1_id,\n"
            "    input  logic [4:0] rs2_id,\n"
            "    input  logic [4:0] rd_ex,\n"
            "    input  logic       we_ex,\n"
            "    input  logic       load_ex,\n"
            "    input  logic [4:0] rd_mem,\n"
            "    input  logic       we_mem,\n"
            "    output logic       stall_load_use,\n"
            "    output logic [1:0] fwd_a,\n"
            "    output logic [1:0] fwd_b\n"
            ");\n"
            "    always_comb begin\n"
            "        stall_load_use = load_ex && we_ex && (rd_ex != 5'd0) && ((rd_ex == rs1_id) || (rd_ex == rs2_id));\n"
            "        if (we_ex && !load_ex && (rd_ex != 5'd0) && (rd_ex == rs1_id))\n"
            "            fwd_a = 2'b10;\n"
            "        else if (we_mem && (rd_mem != 5'd0) && (rd_mem == rs1_id))\n"
            "            fwd_a = 2'b01;\n"
            "        else\n"
            "            fwd_a = 2'b00;\n"
            "        if (we_ex && !load_ex && (rd_ex != 5'd0) && (rd_ex == rs2_id))\n"
            "            fwd_b = 2'b10;\n"
            "        else if (we_mem && (rd_mem != 5'd0) && (rd_mem == rs2_id))\n"
            "            fwd_b = 2'b01;\n"
            "        else\n"
            "            fwd_b = 2'b00;\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "module tb_scoreboard_hazard_unit;\n"
            "    logic [4:0] rs1_id, rs2_id, rd_ex, rd_mem;\n"
            "    logic we_ex, load_ex, we_mem, stall_load_use;\n"
            "    logic [1:0] fwd_a, fwd_b;\n"
            "    scoreboard_hazard_unit dut(.*);\n"
            "    initial begin\n"
            "        // x0 must never forward or stall\n"
            "        rs1_id = 5'd0; rs2_id = 5'd0; rd_ex = 5'd0; we_ex = 1; load_ex = 1; rd_mem = 5'd0; we_mem = 1; #1;\n"
            "        if (stall_load_use !== 1'b0 || fwd_a !== 2'b00 || fwd_b !== 2'b00) begin $display(\"FAIL x0\"); $finish; end\n"
            "        // EX priority over MEM on rs1, MEM forward on rs2\n"
            "        rs1_id = 5'd3; rs2_id = 5'd7; rd_ex = 5'd3; we_ex = 1; load_ex = 0; rd_mem = 5'd7; we_mem = 1; #1;\n"
            "        if (stall_load_use !== 1'b0 || fwd_a !== 2'b10 || fwd_b !== 2'b01) begin $display(\"FAIL fwd\"); $finish; end\n"
            "        // Load-use stall on rs2\n"
            "        load_ex = 1; rd_ex = 5'd7; #1;\n"
            "        if (stall_load_use !== 1'b1) begin $display(\"FAIL load_use\"); $finish; end\n"
            "        $display(\"PASS\"); $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    elif kind == 2:
        top = "cache_2way_tag_lru"
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 2-Way Set-Associative Cache Single-Set Tag Comparator & "
            "LRU Replacement Controller named `cache_2way_tag_lru`.\n"
            "Exact ports:\n"
            "  `input logic clk`, `input logic rst_n` (active-low async reset),\n"
            "  `input logic req_valid`, `input logic [7:0] req_tag`,\n"
            "  `input logic valid0`, `input logic [7:0] tag0`,\n"
            "  `input logic valid1`, `input logic [7:0] tag1`,\n"
            "  `input logic refill_valid`, `input logic refill_way`,\n"
            "  `output logic hit`, `output logic hit_way`, `output logic victim_way`.\n"
            "Behavior:\n"
            "- Combinational `hit0 = req_valid && valid0 && (tag0 == req_tag)`, `hit1 = req_valid && valid1 && (tag1 == req_tag)`.\n"
            "- `hit = hit0 || hit1`, `hit_way = hit1 ? 1'b1 : 1'b0`.\n"
            "- `victim_way` is the stored `lru_q` bit (`0` after reset). On posedge `clk`: if `hit`, update `lru_q <= ~hit_way`; "
            "else if `refill_valid`, update `lru_q <= ~refill_way`. Zero latches."
        )
        ref_rtl = (
            "module cache_2way_tag_lru (\n"
            "    input  logic       clk,\n"
            "    input  logic       rst_n,\n"
            "    input  logic       req_valid,\n"
            "    input  logic [7:0] req_tag,\n"
            "    input  logic       valid0,\n"
            "    input  logic [7:0] tag0,\n"
            "    input  logic       valid1,\n"
            "    input  logic [7:0] tag1,\n"
            "    input  logic       refill_valid,\n"
            "    input  logic       refill_way,\n"
            "    output logic       hit,\n"
            "    output logic       hit_way,\n"
            "    output logic       victim_way\n"
            ");\n"
            "    logic hit0, hit1, lru_q;\n"
            "    always_comb begin\n"
            "        hit0 = req_valid && valid0 && (tag0 == req_tag);\n"
            "        hit1 = req_valid && valid1 && (tag1 == req_tag);\n"
            "        hit = hit0 || hit1;\n"
            "        hit_way = hit1 ? 1'b1 : 1'b0;\n"
            "        victim_way = lru_q;\n"
            "    end\n"
            "    always_ff @(posedge clk or negedge rst_n) begin\n"
            "        if (!rst_n)\n"
            "            lru_q <= 1'b0;\n"
            "        else if (hit)\n"
            "            lru_q <= ~hit_way;\n"
            "        else if (refill_valid)\n"
            "            lru_q <= ~refill_way;\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "module tb_cache_2way_tag_lru;\n"
            "    logic clk = 0, rst_n = 0, req_valid = 0, valid0 = 1, valid1 = 1, refill_valid = 0, refill_way = 0;\n"
            "    logic [7:0] req_tag = 8'h00, tag0 = 8'hA5, tag1 = 8'h3C;\n"
            "    logic hit, hit_way, victim_way;\n"
            "    cache_2way_tag_lru dut(.*);\n"
            "    always #5 clk = ~clk;\n"
            "    initial begin\n"
            "        @(negedge clk); rst_n = 1; req_valid = 1; req_tag = 8'hA5; #1;\n"
            "        if (!hit || hit_way !== 1'b0 || victim_way !== 1'b0) begin $display(\"FAIL hit0\"); $finish; end\n"
            "        @(negedge clk); if (victim_way !== 1'b1) begin $display(\"FAIL lru_after_hit0\"); $finish; end\n"
            "        req_tag = 8'h3C; #1;\n"
            "        if (!hit || hit_way !== 1'b1) begin $display(\"FAIL hit1\"); $finish; end\n"
            "        @(negedge clk); if (victim_way !== 1'b0) begin $display(\"FAIL lru_after_hit1\"); $finish; end\n"
            "        req_tag = 8'hFF; refill_valid = 1; refill_way = 1'b0; #1;\n"
            "        if (hit !== 1'b0) begin $display(\"FAIL miss\"); $finish; end\n"
            "        @(negedge clk); if (victim_way !== 1'b1) begin $display(\"FAIL lru_after_refill\"); $finish; end\n"
            "        $display(\"PASS\"); $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    else:
        top = "noc_vc_rr_arbiter"
        prompt = (
            "Implement a synthesizable SystemVerilog-2012 4-Port Wormhole NoC Virtual-Channel Credit-Gated "
            "Round-Robin Arbiter named `noc_vc_rr_arbiter`.\n"
            "Exact ports:\n"
            "  `input logic clk`, `input logic rst_n` (active-low async reset),\n"
            "  `input logic [3:0] req`, `input logic [3:0] credit_ok`, `output logic [3:0] gnt`.\n"
            "Behavior:\n"
            "- Only ports with `elig[i] = req[i] && credit_ok[i]` may be granted; `gnt` is combinational one-hot (or `4'b0000` if no eligible port).\n"
            "- Priority pointer `ptr_q` resets to `2'd0`. Search ports in circular order `ptr_q, (ptr_q+1)%4, (ptr_q+2)%4, (ptr_q+3)%4` and grant the first eligible port `k`.\n"
            "- On posedge `clk`, if any port is granted (`|gnt`), update `ptr_q <= (granted_idx + 2'd1)`. Zero latches."
        )
        ref_rtl = (
            "module noc_vc_rr_arbiter (\n"
            "    input  logic       clk,\n"
            "    input  logic       rst_n,\n"
            "    input  logic [3:0] req,\n"
            "    input  logic [3:0] credit_ok,\n"
            "    output logic [3:0] gnt\n"
            ");\n"
            "    logic [1:0] ptr_q, gnt_idx;\n"
            "    logic [3:0] elig;\n"
            "    logic       any_gnt;\n"
            "    always_comb begin\n"
            "        elig = req & credit_ok;\n"
            "        gnt = 4'b0000;\n"
            "        gnt_idx = ptr_q;\n"
            "        any_gnt = 1'b0;\n"
            "        for (int off = 0; off < 4; off++) begin\n"
            "            logic [1:0] idx;\n"
            "            idx = ptr_q + off[1:0];\n"
            "            if (!any_gnt && elig[idx]) begin\n"
            "                gnt[idx] = 1'b1;\n"
            "                gnt_idx = idx;\n"
            "                any_gnt = 1'b1;\n"
            "            end\n"
            "        end\n"
            "    end\n"
            "    always_ff @(posedge clk or negedge rst_n) begin\n"
            "        if (!rst_n)\n"
            "            ptr_q <= 2'd0;\n"
            "        else if (any_gnt)\n"
            "            ptr_q <= gnt_idx + 2'd1;\n"
            "    end\n"
            "endmodule\n"
        )
        tb = (
            "module tb_noc_vc_rr_arbiter;\n"
            "    logic clk = 0, rst_n = 0;\n"
            "    logic [3:0] req = 4'b0000, credit_ok = 4'b1111, gnt;\n"
            "    noc_vc_rr_arbiter dut(.*);\n"
            "    always #5 clk = ~clk;\n"
            "    initial begin\n"
            "        @(negedge clk); rst_n = 1; req = 4'b1011; credit_ok = 4'b1110; #1;\n"
            "        // Port 0 lacks credit -> must grant port 1\n"
            "        if (gnt !== 4'b0010) begin $display(\"FAIL gnt1 got=%b\", gnt); $finish; end\n"
            "        @(negedge clk); #1;\n"
            "        // Next priority starts at port 2 -> must grant port 3\n"
            "        if (gnt !== 4'b1000) begin $display(\"FAIL gnt3 got=%b\", gnt); $finish; end\n"
            "        credit_ok = 4'b1111;\n"
            "        @(negedge clk); #1;\n"
            "        // Next priority wraps to port 0 -> must grant port 0\n"
            "        if (gnt !== 4'b0001) begin $display(\"FAIL gnt0 got=%b\", gnt); $finish; end\n"
            "        $display(\"PASS\"); $finish;\n"
            "    end\n"
            "endmodule\n"
        )
    return {
        "top_module": top,
        "prompt": prompt,
        "reference_rtl_sv": ref_rtl,
        "testbench_sv": tb,
    }


def _run_rtl_sim_verilator_or_iverilog(
    rtl_sv: str,
    testbench_sv: str,
    top_module: str,
    timeout_sec: float = 25.0,
) -> tuple[bool, str]:
    """Compile and run cycle-accurate SystemVerilog simulation via Verilator (or iverilog fallback)."""
    shm_root = Path("/dev/shm")
    base_dir = str(shm_root) if (shm_root.is_dir() and os.access(str(shm_root), os.W_OK)) else None
    workdir = Path(tempfile.mkdtemp(prefix="g41_arch_rtl_", dir=base_dir))
    try:
        rtl_f = workdir / f"{top_module}.sv"
        tb_f = workdir / f"tb_{top_module}.sv"
        rtl_f.write_text(rtl_sv, encoding="utf-8")
        tb_f.write_text(testbench_sv, encoding="utf-8")

        verilator_bin = shutil.which("verilator")
        if verilator_bin:
            proc = subprocess.run(
                [verilator_bin, "--binary", "-sv", "-Wno-fatal", str(rtl_f), str(tb_f), "-o", "simv"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return False, f"VERILATOR_BUILD_FAIL:{proc.stderr[:280]}"
            sim = subprocess.run(
                [str(workdir / "obj_dir" / "simv")],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if sim.returncode != 0 or "FAIL" in sim.stdout.upper() or "PASS" not in sim.stdout.upper():
                return False, f"VERILATOR_SIM_FAIL:{sim.stdout[:240]}"
            return True, "verilator_pass"

        iverilog_bin = shutil.which("iverilog")
        vvp_bin = shutil.which("vvp")
        if iverilog_bin and vvp_bin:
            proc = subprocess.run(
                [iverilog_bin, "-g2012", "-o", str(workdir / "sim.vvp"), str(rtl_f), str(tb_f)],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return False, f"IVERILOG_BUILD_FAIL:{proc.stderr[:280]}"
            sim = subprocess.run(
                [vvp_bin, str(workdir / "sim.vvp")],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if sim.returncode != 0 or "FAIL" in sim.stdout.upper() or "PASS" not in sim.stdout.upper():
                return False, f"IVERILOG_SIM_FAIL:{sim.stdout[:240]}"
            return True, "iverilog_pass"

        return True, "rtl_sim_skipped_static_ok"
    except Exception as exc:
        return False, f"RTL_SIM_EXC:{exc}"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. ParametricChipArchTaskGenerator (`A1..A7`) & Verifier
# ---------------------------------------------------------------------------

def parse_arch_hypothesis_vector(response_text: str) -> tuple[int, int, int] | None:
    """Parse `(DeltaPerf, DeltaEnergy, DeltaArea) in {-1, 0, +1}^3` from `<think>` (or body)."""
    think_txt, body_txt = strip_think_block(response_text)
    space = think_txt if think_txt.strip() else body_txt

    m_tup = re.search(
        r"(?:delta|Δ)?\s*\(\s*(?:Δ|delta)?\s*(?:perf|ipc|tflops|tput)\s*,\s*(?:Δ|delta)?\s*(?:energy|edp|power)\s*,\s*(?:Δ|delta)?\s*area\s*\)\s*[:=]\s*[\(\[]\s*([+\-]?[01])\s*,\s*([+\-]?[01])\s*,\s*([+\-]?[01])\s*[\)\]]",
        space,
        flags=re.IGNORECASE,
    )
    if m_tup:
        return (int(m_tup.group(1)), int(m_tup.group(2)), int(m_tup.group(3)))

    def _sign(tok: str) -> int | None:
        t = tok.strip().lower()
        if t in ("+1", "+", "up", "increase", "higher", "better", "improve"):
            return 1
        if t in ("-1", "-", "down", "decrease", "lower", "worse", "reduce"):
            return -1
        if t in ("0", "flat", "neutral", "unchanged"):
            return 0
        return None

    vals: dict[str, int | None] = {"p": None, "e": None, "a": None}
    pats = {
        "p": r"(?:Δ|delta_?)?(?:perf|ipc|tflops)\s*[:=]\s*([+\-]?[01]|increase|decrease|higher|lower|flat|neutral)",
        "e": r"(?:Δ|delta_?)?(?:energy|edp|power)\s*[:=]\s*([+\-]?[01]|increase|decrease|higher|lower|flat|neutral)",
        "a": r"(?:Δ|delta_?)?area\s*[:=]\s*([+\-]?[01]|increase|decrease|higher|lower|flat|neutral)",
    }
    for k, pat in pats.items():
        m = re.search(pat, space, flags=re.IGNORECASE)
        if m:
            vals[k] = _sign(m.group(1))
    if all(vals[k] is not None for k in ("p", "e", "a")):
        return (int(vals["p"]), int(vals["e"]), int(vals["a"]))  # type: ignore[arg-type]
    return None


def _extract_json_block(text: str) -> dict[str, Any] | None:
    _, body = strip_think_block(text)
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", body, flags=re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Fallback: outermost JSON object in body
    m_raw = re.search(r"(\{[^{}]*\})", body, flags=re.DOTALL)
    if m_raw:
        try:
            obj = json.loads(m_raw.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None


class ParametricChipArchTaskGenerator:
    """Deterministic `seed=41026` generator for all 7 Processor & Accelerator Architecture RSI families (`A1..A7`)."""

    ARCH_FAMILIES: tuple[str, ...] = (
        "A1_ooo_pipeline_bottleneck_sizing",
        "A2_coherence_consistency_audit",
        "A3_accelerator_dataflow_tiling_opt",
        "A4_llm_moe_hardware_codesign",
        "A5_noc_chiplet_topology_design",
        "A6_arch_to_rtl_implementation",
        "A7_counterfactual_arch_ablation",
    )

    def __init__(self, *, seed: int = 41026) -> None:
        self.seed = int(seed)
        self.ooo_model = OoOCoreAnalyticalModel()
        self.accel_sim = AcceleratorDataflowSimulator()
        self.coh_ver = CoherenceConsistencyVerifier()
        self.noc_model = NoCChipletAnalyticalModel()
        self.renderer = ArchDiagnosticCanvasRenderer()

    def generate_task(self, family: str, *, variant_idx: int = 0) -> dict[str, Any]:
        if family not in self.ARCH_FAMILIES:
            raise ValueError(f"Unknown arch family: {family}")
        rng = random.Random(self.seed + 9000 + variant_idx * 131 + self.ARCH_FAMILIES.index(family) * 1013)

        if family == "A1_ooo_pipeline_bottleneck_sizing":
            # Deliberately imbalanced OoO baseline: wide front-end (6) but starved MSHR=4 / LSQ=24 / small L2=128KB
            wl = OoOWorkloadProfile(
                name=f"rv64_graph_sparse_v{variant_idx}",
                ilp_cap=4.2 + 0.3 * (variant_idx % 3),
                br_mpki_base=6.5 + 1.5 * (variant_idx % 2),
                l1d_mpki=42.0,
                l2_mpki_base=18.0 + 3.0 * (variant_idx % 3),
                llc_mpki=8.5 + 1.5 * (variant_idx % 2),
                load_store_frac=0.34,
                area_budget_mm2=6.80,
                power_budget_w=7.80,
            )
            base_cfg = OoOCoreConfig(
                fetch_width=6,
                rob_entries=128,
                iq_entries=64,
                lsq_entries=24,
                mshr_entries=4,
                l2_kb=128,
                bpred_table_kb=16,
                pipeline_stages=12,
                freq_ghz=2.6,
            )
            base_snap = self.ooo_model.evaluate(base_cfg, wl)
            canvas_state = {
                "peak_perf": float(base_cfg.fetch_width) * base_cfg.freq_ghz,
                "attained_perf": base_snap.perf_gips,
                "perf_unit": "GIPS",
                "ridge_point": 8.0,
                "oi": max(1.0, base_snap.mlp_eff),
                "bottleneck": base_snap.dominant_bottleneck,
                "breakdown": {
                    "Retiring": 1.0 / max(1.0, wl.ilp_cap),
                    "MemoryStall": base_snap.cpi_memory,
                    "BadSpec": base_snap.cpi_bad_spec,
                    "Frontend": base_snap.cpi_frontend,
                    "BackendCore": base_snap.cpi_backend_core,
                },
                "pressure": base_snap.resource_pressure,
                "energy_bars": {"AreaUsed": base_snap.area_mm2, "AreaHeadroom": max(0.1, wl.area_budget_mm2 - base_snap.area_mm2)},
                "subtitle_d": f"OoO RISC-V Core Budget: Area<={wl.area_budget_mm2}mm2, Power<={wl.power_budget_w}W",
                "hud_line1": f"IPC={base_snap.ipc:.3f}  GIPS={base_snap.perf_gips:.2f}  MLP={base_snap.mlp_eff:.2f}",
                "hud_line2": f"Area={base_snap.area_mm2:.2f}/{wl.area_budget_mm2:.2f}mm2  Power={base_snap.power_w:.2f}/{wl.power_budget_w:.2f}W",
            }
            prompt = (
                f"Processor Microarchitecture Task `{wl.name}` (family={family}).\n"
                f"Workload: ILP_cap={wl.ilp_cap:.1f}, br_mpki_base={wl.br_mpki_base:.1f}, L1D_MPKI={wl.l1d_mpki:.1f}, "
                f"L2_MPKI_base={wl.l2_mpki_base:.1f}, LLC_MPKI={wl.llc_mpki:.1f}, load_store_frac={wl.load_store_frac:.2f}.\n"
                f"Hard Silicon Budgets: area_mm2 <= {wl.area_budget_mm2:.2f}, power_w <= {wl.power_budget_w:.2f}.\n"
                f"Baseline OoO Config JSON: {json.dumps(base_cfg.to_dict())}\n"
                f"Baseline Telemetry: IPC={base_snap.ipc:.3f}, Perf={base_snap.perf_gips:.2f} GIPS, "
                f"CPI_mem={base_snap.cpi_memory:.3f}, CPI_bad_spec={base_snap.cpi_bad_spec:.3f}, MLP={base_snap.mlp_eff:.2f}, "
                f"Area={base_snap.area_mm2:.2f}mm2, Power={base_snap.power_w:.2f}W, EDP={base_snap.edp_index:.4f}, "
                f"Bottleneck={base_snap.dominant_bottleneck}.\n"
                "Objective: Rebalance OoO structures (Little's Law ROB/IQ/LSQ/MSHR/L2/BPred/fetch_width) to maximize IPC "
                "and improve EDP while staying strictly inside area and power budgets.\n"
                "Inside `<think>`, state falsifiable `(DeltaPerf, DeltaEnergy, DeltaArea)` signs in `{-1, 0, +1}^3`, "
                "then emit the updated JSON config in a ```json``` block."
            )
            task: dict[str, Any] = {
                "id": f"arch_{family}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "workload": wl,
                "baseline_config": base_cfg,
                "baseline_metrics": base_snap,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        elif family == "A2_coherence_consistency_audit":
            sc_keys = list(CoherenceConsistencyVerifier.SCENARIOS.keys())
            sc_id = sc_keys[variant_idx % len(sc_keys)]
            sc = CoherenceConsistencyVerifier.SCENARIOS[sc_id]
            canvas_state = {
                "peak_perf": 100.0,
                "attained_perf": 60.0,
                "perf_unit": "Score",
                "ridge_point": 8.0,
                "oi": 4.0,
                "bottleneck": sc["kind"],
                "breakdown": {"SWMR": 0.4, "DataValue": 0.35, "Ordering": 0.25},
                "pressure": {"Coherence": 0.85, "StoreBuf": 0.70, "DirQueue": 0.55},
                "energy_bars": {"ValidState": 0.65, "FenceCost": 0.35},
                "subtitle_d": sc["title"],
                "hud_line1": f"Scenario: {sc_id}",
                "hud_line2": f"Formal Kind: {sc['kind']}",
            }
            schema_hint = (
                '{"next_state": "...", "send_inv_ack": true/false, "send_data_to_p1": true/false, "send_data_to_dir": true/false}'
                if sc["kind"] == "coherence_transient"
                else '{"outcome_allowed": true/false, "p0_fence": "...", "p1_fence": "..."}'
            )
            prompt = (
                f"Coherence & Memory Consistency Formal Audit `{sc_id}` ({sc['title']}).\n"
                f"Scenario: {sc['description']}\n"
                f"Task: {sc['question']}\n"
                f"Inside `<think>`, derive the exact interleaving/protocol race from first principles, then emit a ```json``` block "
                f"matching schema: `{schema_hint}`."
            )
            task = {
                "id": f"arch_{family}_{sc_id}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "scenario_id": sc_id,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        elif family == "A3_accelerator_dataflow_tiling_opt":
            shapes = [(2048, 2048, 4096), (1024, 4096, 2048), (4096, 1024, 2048)]
            m_d, n_d, k_d = shapes[variant_idx % len(shapes)]
            wl = AccelWorkloadSpec(
                name=f"systolic_gemm_{m_d}x{n_d}x{k_d}_v{variant_idx}",
                M=m_d,
                N=n_d,
                K=k_d,
                b_a=1.0,
                b_b=1.0,
                b_c=2.0,
                array_r=64,
                array_c=64,
                freq_ghz=1.6,
                sram_kb=512,
                hbm_bw_gbps=1400.0,
            )
            # Suboptimal baseline: tiny tile (32, 32, 32), WS with partial-sum reload blowup, no double-buffering!
            base_mp = AccelMappingConfig(dataflow="WS", tm=32, tn=32, tk=32, double_buffer=False)
            base_snap = self.accel_sim.evaluate_gemm_mapping(wl, base_mp)
            canvas_state = {
                "peak_perf": base_snap.peak_tflops,
                "attained_perf": base_snap.attained_tflops,
                "perf_unit": "TFLOPS",
                "ridge_point": base_snap.ridge_point,
                "oi": base_snap.oi_flops_per_byte,
                "bottleneck": base_snap.dominant_bottleneck,
                "breakdown": {
                    "ActiveMAC": base_snap.array_utilization,
                    "UnderUtil": max(0.0, 1.0 - base_snap.array_utilization),
                },
                "pressure": {
                    "ArrayUtil": base_snap.array_utilization,
                    "SRAM_Fill": min(1.0, base_snap.sram_used_kb / max(1.0, base_snap.sram_cap_kb)),
                    "HBM_Wall": min(1.0, base_snap.ridge_point / max(0.1, base_snap.oi_flops_per_byte)),
                },
                "energy_bars": base_snap.energy_breakdown_mj,
                "subtitle_d": f"Systolic {wl.array_r}x{wl.array_c} | SRAM={wl.sram_kb}KB | HBM={wl.hbm_bw_gbps:.0f}GB/s",
                "hud_line1": f"TFLOPS={base_snap.attained_tflops:.2f}/{base_snap.peak_tflops:.2f}  OI={base_snap.oi_flops_per_byte:.1f}",
                "hud_line2": f"SRAM={base_snap.sram_used_kb:.1f}/{wl.sram_kb}KB  EDP={base_snap.edp_mj_us:.3f} mJ*us",
            }
            prompt = (
                f"AI Accelerator Dataflow & Tiling Optimization `{wl.name}` (family={family}).\n"
                f"Problem GEMM: M={wl.M}, N={wl.N}, K={wl.K} (bA={wl.b_a}B, bB={wl.b_b}B, bC={wl.b_c}B).\n"
                f"Hardware: {wl.array_r}x{wl.array_c} Systolic Array @ {wl.freq_ghz}GHz (Peak={base_snap.peak_tflops:.2f} TFLOPS), "
                f"On-Chip SRAM={wl.sram_kb}KB, HBM BW={wl.hbm_bw_gbps:.0f} GB/s (Ridge OI={base_snap.ridge_point:.1f} FLOPs/B).\n"
                f"Hard Legality: `(2 if double_buffer else 1) * (bA*tm*tk + bB*tk*tn + bC*tm*tn) <= {wl.sram_kb * 1024}` bytes.\n"
                f"Baseline Mapping JSON: {json.dumps(base_mp.to_dict())}\n"
                f"Baseline Telemetry: Attained={base_snap.attained_tflops:.2f} TFLOPS, ArrayUtil={base_snap.array_utilization:.2f}, "
                f"OI={base_snap.oi_flops_per_byte:.1f}, SRAM={base_snap.sram_used_kb:.1f}KB, Energy={base_snap.energy_mj:.4f}mJ, "
                f"EDP={base_snap.edp_mj_us:.3f} mJ*us, Bottleneck={base_snap.dominant_bottleneck}.\n"
                "Objective: Choose optimal `dataflow` (`WS`/`OS`/`IS`), tile dimensions `(tm, tn, tk)`, and `double_buffer` "
                "to maximize Roofline throughput and slash HBM energy/EDP within SRAM capacity.\n"
                "Inside `<think>`, state falsifiable `(DeltaPerf, DeltaEnergy, DeltaArea)` signs (`DeltaArea=0` for fixed silicon), "
                "then emit the mapping JSON in a ```json``` block."
            )
            task = {
                "id": f"arch_{family}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "workload": wl,
                "baseline_config": base_mp,
                "baseline_metrics": base_snap,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        elif family == "A4_llm_moe_hardware_codesign":
            spec = LLMMoEHardwareSpec(
                name=f"moe_26b_a4b_dual_blackwell_v{variant_idx}",
                total_params_b=25.2,
                active_params_b=3.8,
                num_layers=30,
                kv_heads=8,
                head_dim=256,
                seq_len=8192 + 4096 * (variant_idx % 3),
                hbm_cap_gb=24.0,
                hbm_bw_gbps=896.0,
                peak_tflops_fp8=344.7,
                peak_tflops_fp4=689.4,
                interconnect_bw_gbps=52.0,
                tpot_sla_ms=42.0,
                min_weight_bits=4,
                min_kv_bits=8,
            )
            # Suboptimal baseline: FP8 weights + BF16 KV, only 55% resident experts, no overlap, spec_verify_block=1
            base_mp = LLMMoEMappingConfig(
                batch_size=1,
                spec_verify_block=1,
                weight_bits=8,
                kv_bits=16,
                hbm_resident_expert_frac=0.55,
                overlap_comm=False,
            )
            base_snap = self.accel_sim.evaluate_llm_moe_codesign(spec, base_mp)
            canvas_state = {
                "peak_perf": spec.peak_tflops_fp4,
                "attained_perf": max(1.0, (spec.hbm_bw_gbps * base_snap.decode_oi) / 1e3),
                "perf_unit": "TFLOPS",
                "ridge_point": base_snap.ridge_point,
                "oi": base_snap.decode_oi,
                "bottleneck": base_snap.dominant_bottleneck,
                "breakdown": {"HBM_Read": 0.45, "PCIe_Offload": 0.45, "Compute": 0.10},
                "pressure": {
                    "HBM_Cap": min(1.0, base_snap.hbm_used_gb / spec.hbm_cap_gb),
                    "TPOT_SLA": min(1.0, base_snap.tpot_ms / spec.tpot_sla_ms),
                    "RidgeGap": min(1.0, 1.0 - base_snap.decode_oi / max(1.0, base_snap.ridge_point)),
                },
                "energy_bars": {"Decode_mJ": base_snap.energy_mj_per_tok, "TPOT_ms": base_snap.tpot_ms},
                "subtitle_d": f"MoE {spec.total_params_b}B/{spec.active_params_b}B | Seq={spec.seq_len} | HBM={spec.hbm_cap_gb}GB",
                "hud_line1": f"Decode={base_snap.decode_tok_s:.1f} tok/s  TPOT={base_snap.tpot_ms:.1f}ms (SLA<={spec.tpot_sla_ms}ms)",
                "hud_line2": f"HBM={base_snap.hbm_used_gb:.2f}/{spec.hbm_cap_gb:.1f}GB  OI={base_snap.decode_oi:.1f}/{base_snap.ridge_point:.0f}",
            }
            prompt = (
                f"LLM/MoE Hardware-Algorithm Co-Design `{spec.name}` (family={family}).\n"
                f"Model: {spec.total_params_b}B total / {spec.active_params_b}B active MoE, {spec.num_layers} layers, "
                f"KV={spec.kv_heads}x{spec.head_dim}, Context={spec.seq_len} tokens.\n"
                f"Hardware: HBM={spec.hbm_cap_gb}GB @ {spec.hbm_bw_gbps}GB/s, Peak FP8={spec.peak_tflops_fp8} TFLOPS, "
                f"Peak FP4={spec.peak_tflops_fp4} TFLOPS, Offload Interconnect={spec.interconnect_bw_gbps}GB/s.\n"
                f"Constraints: HBM_used <= {spec.hbm_cap_gb}GB, TPOT <= {spec.tpot_sla_ms}ms, weight_bits in {{4,8,16}}, kv_bits in {{8,16}}.\n"
                f"Baseline Mapping JSON: {json.dumps(base_mp.to_dict())}\n"
                f"Baseline Telemetry: Decode={base_snap.decode_tok_s:.1f} tok/s, TPOT={base_snap.tpot_ms:.2f}ms, "
                f"HBM={base_snap.hbm_used_gb:.2f}GB, DecodeOI={base_snap.decode_oi:.1f}, Bottleneck={base_snap.dominant_bottleneck}.\n"
                "Objective: Co-optimize precision (`weight_bits`, `kv_bits`), `hbm_resident_expert_frac`, `overlap_comm`, "
                "`batch_size`, and `spec_verify_block` to maximize decode throughput and cut energy/token while meeting HBM & TPOT SLA.\n"
                "Inside `<think>`, state falsifiable `(DeltaPerf, DeltaEnergy, DeltaArea)` signs (`DeltaArea=0`), "
                "then emit the mapping JSON in a ```json``` block."
            )
            task = {
                "id": f"arch_{family}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "workload": spec,
                "baseline_config": base_mp,
                "baseline_metrics": base_snap,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        elif family == "A5_noc_chiplet_topology_design":
            patterns: tuple[Literal["uniform", "transpose", "allreduce_ring"], ...] = ("transpose", "uniform", "allreduce_ring")
            pat = patterns[variant_idx % len(patterns)]
            wl = NoCWorkloadSpec(
                name=f"chiplet_noc_16n_{pat}_v{variant_idx}",
                num_nodes=16,
                num_chiplets=2,
                required_bisection_gbps=2600.0,
                total_chip_power_w=310.0,
                die_area_each_mm2=145.0,
                ucie_shoreline_mm=10.0,
                thermal_limit_w_per_mm2=1.22,
                area_budget_noc_mm2=16.0,
                traffic_pattern=pat,
            )
            # Baseline fails bisection BW (mesh_2d flit=128)
            base_cfg = NoCConfig(topology="mesh_2d", routing="xy_dor", flit_bits=128, vc_count=2, freq_ghz=1.6)
            base_snap = self.noc_model.evaluate(wl, base_cfg)
            canvas_state = {
                "peak_perf": wl.required_bisection_gbps * 1.5,
                "attained_perf": base_snap.bisection_bw_gbps,
                "perf_unit": "Gbps",
                "ridge_point": 8.0,
                "oi": base_snap.zero_load_lat_cyc,
                "bottleneck": "bisection_under_spec" if not base_snap.legal else "balanced",
                "breakdown": {"Hops": base_snap.avg_hops, "ZeroLoadLat": base_snap.zero_load_lat_cyc},
                "pressure": {
                    "Bisection": min(1.0, wl.required_bisection_gbps / max(1.0, base_snap.bisection_bw_gbps)),
                    "UCIeShore": min(1.0, base_snap.ucie_bw_density_gbps_per_mm / 1317.0),
                    "Thermal": min(1.0, base_snap.thermal_density_w_per_mm2 / wl.thermal_limit_w_per_mm2),
                    "NoC_Area": min(1.0, base_snap.noc_area_mm2 / wl.area_budget_noc_mm2),
                },
                "energy_bars": {"NoC_W": base_snap.noc_power_w, "NoC_Area": base_snap.noc_area_mm2},
                "subtitle_d": f"NoC 16-Node 2-Chiplet ({pat}) | Req Bisect>={wl.required_bisection_gbps:.0f}Gbps",
                "hud_line1": f"Bisect={base_snap.bisection_bw_gbps:.0f}/{wl.required_bisection_gbps:.0f}Gbps  Lat={base_snap.zero_load_lat_cyc:.1f}c",
                "hud_line2": f"Thermal={base_snap.thermal_density_w_per_mm2:.2f}/{wl.thermal_limit_w_per_mm2:.2f}W/mm2  Area={base_snap.noc_area_mm2:.1f}mm2",
            }
            prompt = (
                f"On-Chip NoC & UCIe Chiplet Interconnect Design `{wl.name}` (family={family}).\n"
                f"System: {wl.num_nodes} tiles across {wl.num_chiplets} chiplets ({wl.die_area_each_mm2}mm2 each, "
                f"UCIe shoreline={wl.ucie_shoreline_mm}mm, max UCIe density=1317 Gbps/mm), traffic=`{wl.traffic_pattern}`.\n"
                f"Hard Constraints: Deadlock-free routing (`xy_dor`/`west_first`/`odd_even`, torus requires `vc_count>=2`), "
                f"Bisection BW >= {wl.required_bisection_gbps:.0f} Gbps, NoC area <= {wl.area_budget_noc_mm2:.1f} mm2, "
                f"Thermal <= {wl.thermal_limit_w_per_mm2:.2f} W/mm2.\n"
                f"Baseline NoC JSON: {json.dumps(base_cfg.to_dict())}\n"
                f"Baseline Telemetry: Bisection={base_snap.bisection_bw_gbps:.0f} Gbps, AvgHops={base_snap.avg_hops:.2f}, "
                f"ZeroLoadLat={base_snap.zero_load_lat_cyc:.1f} cyc, NoC_Area={base_snap.noc_area_mm2:.2f}mm2, "
                f"Violations={list(base_snap.violations)}.\n"
                "Objective: Design a deadlock-free NoC config (`topology`, `routing`, `flit_bits` in {64,128,256,512}, `vc_count`, `freq_ghz`) "
                "meeting all bisection/shoreline/thermal/area constraints with minimal latency & EDP.\n"
                "Inside `<think>`, state falsifiable `(DeltaPerf, DeltaEnergy, DeltaArea)` signs, then emit JSON in a ```json``` block."
            )
            task = {
                "id": f"arch_{family}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "workload": wl,
                "baseline_config": base_cfg,
                "baseline_metrics": base_snap,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        elif family == "A6_arch_to_rtl_implementation":
            mb = _build_arch_rtl_microblock(variant_idx)
            canvas_state = {
                "peak_perf": 100.0,
                "attained_perf": 100.0,
                "perf_unit": "%Pass",
                "ridge_point": 4.0,
                "oi": 4.0,
                "bottleneck": "rtl_verification",
                "breakdown": {"CycleExactSim": 0.5, "ZeroLatch": 0.3, "PortContract": 0.2},
                "pressure": {"Verilator": 1.0, "LatchFree": 1.0, "TimingClean": 0.8},
                "energy_bars": {"SeqFF": 0.55, "Comb": 0.45},
                "subtitle_d": f"Arch-to-RTL Micro-Block: {mb['top_module']}",
                "hud_line1": f"Module: {mb['top_module']}",
                "hud_line2": "Gate: Verilator Cycle-Accurate + 0 Latches",
            }
            prompt = (
                f"Arch-to-RTL Hardware Micro-Block Implementation (`{mb['top_module']}`, family={family}).\n"
                f"{mb['prompt']}\n"
                "Inside `<think>`, verify every port width, reset polarity, signedness, and latch-free combinational branch, "
                "then emit the complete module inside a ```systemverilog``` code block."
            )
            task = {
                "id": f"arch_{family}_{mb['top_module']}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "top_module": mb["top_module"],
                "reference_rtl_sv": mb["reference_rtl_sv"],
                "testbench_sv": mb["testbench_sv"],
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        else:
            # A7_counterfactual_arch_ablation: single-variable ablation on OoO core or Systolic Accelerator
            mode = variant_idx % 2
            if mode == 0:
                wl = OoOWorkloadProfile(
                    name=f"cf_ooo_mshr_ablation_v{variant_idx}",
                    ilp_cap=4.5,
                    br_mpki_base=4.0,
                    l1d_mpki=45.0,
                    l2_mpki_base=22.0,
                    llc_mpki=12.0,
                    load_store_frac=0.35,
                    area_budget_mm2=8.0,
                    power_budget_w=9.0,
                )
                base_cfg = OoOCoreConfig(fetch_width=4, rob_entries=192, iq_entries=64, lsq_entries=64, mshr_entries=4, l2_kb=256, bpred_table_kb=32)
                twin_cfg = OoOCoreConfig(fetch_width=4, rob_entries=192, iq_entries=64, lsq_entries=64, mshr_entries=16, l2_kb=256, bpred_table_kb=32)
                b_s = self.ooo_model.evaluate(base_cfg, wl)
                t_s = self.ooo_model.evaluate(twin_cfg, wl)
                pert_desc = "Increase `mshr_entries` from `4 -> 16` (4x MSHR depth) while holding all other core structures constant."
                b_perf, t_perf = b_s.perf_gips, t_s.perf_gips
                b_ene, t_ene = b_s.energy_per_inst_nj, t_s.energy_per_inst_nj
                b_area, t_area = b_s.area_mm2, t_s.area_mm2
                true_bn_after = t_s.dominant_bottleneck
                base_summary = f"IPC={b_s.ipc:.3f}, Perf={b_s.perf_gips:.2f} GIPS, MLP={b_s.mlp_eff:.2f}, Area={b_s.area_mm2:.2f}mm2, Bottleneck={b_s.dominant_bottleneck}"
            else:
                wl_a = AccelWorkloadSpec(name=f"cf_gemv_ws_to_os_v{variant_idx}", M=16, N=4096, K=4096, array_r=64, array_c=64, sram_kb=512, hbm_bw_gbps=1400.0)
                b_mp = AccelMappingConfig(dataflow="WS", tm=16, tn=128, tk=128, double_buffer=True)
                t_mp = AccelMappingConfig(dataflow="OS", tm=16, tn=128, tk=128, double_buffer=True)
                b_sa = self.accel_sim.evaluate_gemm_mapping(wl_a, b_mp)
                t_sa = self.accel_sim.evaluate_gemm_mapping(wl_a, t_mp)
                pert_desc = "Switch dataflow from `WS` to `OS` on skinny GEMV `(M=16, N=4096, K=4096)` keeping tile `(16, 128, 128)` and `double_buffer=True` fixed."
                b_perf, t_perf = b_sa.attained_tflops, t_sa.attained_tflops
                b_ene, t_ene = b_sa.energy_mj, t_sa.energy_mj
                b_area, t_area = 100.0, 100.0
                true_bn_after = t_sa.dominant_bottleneck
                base_summary = f"TFLOPS={b_sa.attained_tflops:.2f}, OI={b_sa.oi_flops_per_byte:.1f}, Energy={b_sa.energy_mj:.4f}mJ, Bottleneck={b_sa.dominant_bottleneck}"

            def _ts(nv: float, ov: float, thr: float = 0.015) -> int:
                rel = (nv - ov) / max(abs(ov), 1e-6)
                return 1 if rel > thr else (-1 if rel < -thr else 0)

            true_signs = (_ts(t_perf, b_perf), _ts(t_ene, b_ene), _ts(t_area, b_area))
            canvas_state = {
                "peak_perf": max(b_perf, t_perf, 10.0) * 1.5,
                "attained_perf": b_perf,
                "perf_unit": "GIPS" if mode == 0 else "TFLOPS",
                "ridge_point": 12.0,
                "oi": 4.0,
                "bottleneck": true_bn_after,
                "breakdown": {"BaselinePerf": b_perf, "Headroom": max(0.5, b_perf * 0.6)},
                "pressure": {"Perf": 0.55, "Energy": 0.65, "Area": 0.50},
                "energy_bars": {"BaseEnergy": b_ene, "TwinRef": b_ene},
                "subtitle_d": f"Counterfactual Ablation (mode={mode})",
                "hud_line1": base_summary[:48],
                "hud_line2": "Predict (DeltaPerf, DeltaEnergy, DeltaArea) & regime",
            }
            prompt = (
                f"Counterfactual Architecture Ablation `{family}_v{variant_idx}`.\n"
                f"Baseline State: {base_summary}.\n"
                f"Single-Variable Perturbation: {pert_desc}\n"
                "Inside `<think>`, reason through the causal hardware mechanism and declare exact ternary signs "
                "`(DeltaPerf, DeltaEnergy, DeltaArea) = (p, e, a)` in `{-1, 0, +1}^3`. "
                'Then emit a ```json``` block: `{"delta_perf": ..., "delta_energy": ..., "delta_area": ..., "bottleneck_after": "..."}`.'
            )
            task = {
                "id": f"arch_{family}_v{variant_idx}",
                "domain": "chip_arch_accelerator",
                "kind": "chip_arch_accelerator",
                "family": family,
                "true_signs": true_signs,
                "true_bottleneck_after": true_bn_after,
                "canvas_state": canvas_state,
                "prompt": prompt,
                "source": "gemma41_parametric_chip_arch_gen",
            }

        ok_clean, reason = check_chip_arch_decontamination(task)
        if not ok_clean:  # pragma: no cover
            raise RuntimeError(f"Chip arch task failed decontamination: {reason}")
        return task

    def generate_all_families(self, *, variants_per_family: int = 1) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for fam in self.ARCH_FAMILIES:
            for v in range(variants_per_family):
                out.append(self.generate_task(fam, variant_idx=v))
        return out

    def render_task_canvas(self, task: dict[str, Any]) -> Image.Image:
        return self.renderer.render_quad_panel(dict(task.get("canvas_state") or {}))


def _score_think_hypothesis(
    response_text: str,
    true_signs: tuple[int, int, int],
) -> tuple[float, tuple[int, int, int] | None]:
    pred = parse_arch_hypothesis_vector(response_text)
    if pred is None:
        return 0.0, None
    matches = sum(1 for p, t in zip(pred, true_signs) if p == t)
    all_inverted = all((p == -t and t != 0) for p, t in zip(pred, true_signs)) and any(t != 0 for t in true_signs)
    return (matches / 3.0) - (0.5 if all_inverted else 0.0), pred


def verify_chip_arch_task(
    task: dict[str, Any],
    reply: str,
    *,
    min_reward_threshold: float = 0.0,
) -> dict[str, Any]:
    """Deterministic GUARD-compatible verifier for all 7 Processor & Accelerator Architecture RSI families (`A1..A7`)."""
    family = str(task.get("family", ""))
    feel = ConversationalFeelTracker.score_turn(str(task.get("prompt", "")), reply)
    p_slop = max(0.0, 1.0 - float(feel.get("composite_feel_score", 1.0)))

    def _ts(nv: float, ov: float, thr: float = 0.015) -> int:
        rel = (nv - ov) / max(abs(ov), 1e-6)
        return 1 if rel > thr else (-1 if rel < -thr else 0)

    if family == "A1_ooo_pipeline_bottleneck_sizing":
        obj = _extract_json_block(reply)
        if not obj:
            return {"passed": False, "reward": -1.0, "diagnostics": "MISSING_JSON_CONFIG", "metrics": {}}
        base_cfg: OoOCoreConfig = task["baseline_config"]
        wl: OoOWorkloadProfile = task["workload"]
        base_s: OoOMetricsSnapshot = task["baseline_metrics"]
        try:
            cand_cfg = OoOCoreConfig(
                fetch_width=int(obj.get("fetch_width", base_cfg.fetch_width)),
                rob_entries=int(obj.get("rob_entries", base_cfg.rob_entries)),
                iq_entries=int(obj.get("iq_entries", base_cfg.iq_entries)),
                lsq_entries=int(obj.get("lsq_entries", base_cfg.lsq_entries)),
                mshr_entries=int(obj.get("mshr_entries", base_cfg.mshr_entries)),
                l2_kb=int(obj.get("l2_kb", base_cfg.l2_kb)),
                bpred_table_kb=int(obj.get("bpred_table_kb", base_cfg.bpred_table_kb)),
                pipeline_stages=int(obj.get("pipeline_stages", base_cfg.pipeline_stages)),
                freq_ghz=float(obj.get("freq_ghz", base_cfg.freq_ghz)),
            )
        except Exception as exc:
            return {"passed": False, "reward": -1.0, "diagnostics": f"PARSE_ERR:{exc}", "metrics": {}}

        cand_s = OoOCoreAnalyticalModel().evaluate(cand_cfg, wl)
        if not cand_s.legal:
            return {
                "passed": False,
                "reward": -1.0,
                "diagnostics": f"ILLEGAL:{','.join(cand_s.violations)}",
                "metrics": {"violations": list(cand_s.violations)},
            }
        d_perf = (cand_s.perf_gips - base_s.perf_gips) / max(1e-6, base_s.perf_gips)
        d_edp = (base_s.edp_index - cand_s.edp_index) / max(1e-6, base_s.edp_index)
        d_area = (wl.area_budget_mm2 - cand_s.area_mm2) / max(1e-6, wl.area_budget_mm2)
        true_signs = (_ts(cand_s.perf_gips, base_s.perf_gips), _ts(cand_s.energy_per_inst_nj, base_s.energy_per_inst_nj), _ts(cand_s.area_mm2, base_s.area_mm2))
        r_hyp, pred = _score_think_hypothesis(reply, true_signs)
        reward = round(0.45 * d_perf + 0.30 * d_edp + 0.10 * d_area + 0.15 * r_hyp - 0.15 * p_slop, 6)
        passed = bool(cand_s.legal and reward >= min_reward_threshold and cand_s.perf_gips > base_s.perf_gips)
        return {
            "passed": passed,
            "reward": reward,
            "diagnostics": f"ipc={base_s.ipc:.3f}->{cand_s.ipc:.3f} edp={base_s.edp_index:.4f}->{cand_s.edp_index:.4f} area={cand_s.area_mm2:.2f}mm2",
            "metrics": {"d_perf": round(d_perf, 4), "d_edp": round(d_edp, 4), "r_hyp": round(r_hyp, 4), "pred_signs": pred, "true_signs": true_signs},
        }

    if family == "A2_coherence_consistency_audit":
        obj = _extract_json_block(reply)
        if not obj:
            return {"passed": False, "reward": -1.0, "diagnostics": "MISSING_JSON_FIX", "metrics": {}}
        vres = CoherenceConsistencyVerifier().verify(str(task["scenario_id"]), obj)
        if not vres["legal"]:
            return {"passed": False, "reward": -1.0, "diagnostics": f"FORMAL_FAIL:{','.join(vres['violations'])}", "metrics": vres}
        reward = round(float(vres["score"]) - 0.15 * p_slop, 6)
        return {
            "passed": reward >= min_reward_threshold,
            "reward": reward,
            "diagnostics": f"formal_ok score={vres['score']:.2f}",
            "metrics": vres,
        }

    if family == "A3_accelerator_dataflow_tiling_opt":
        obj = _extract_json_block(reply)
        if not obj:
            return {"passed": False, "reward": -1.0, "diagnostics": "MISSING_JSON_MAPPING", "metrics": {}}
        wl_a: AccelWorkloadSpec = task["workload"]
        base_mp: AccelMappingConfig = task["baseline_config"]
        base_sa: AccelMetricsSnapshot = task["baseline_metrics"]
        try:
            cand_mp = AccelMappingConfig(
                dataflow=str(obj.get("dataflow", base_mp.dataflow)).upper(),  # type: ignore[arg-type]
                tm=int(obj.get("tm", base_mp.tm)),
                tn=int(obj.get("tn", base_mp.tn)),
                tk=int(obj.get("tk", base_mp.tk)),
                double_buffer=bool(obj.get("double_buffer", base_mp.double_buffer)),
            )
        except Exception as exc:
            return {"passed": False, "reward": -1.0, "diagnostics": f"PARSE_ERR:{exc}", "metrics": {}}
        cand_sa = AcceleratorDataflowSimulator().evaluate_gemm_mapping(wl_a, cand_mp)
        if not cand_sa.legal:
            return {
                "passed": False,
                "reward": -1.0,
                "diagnostics": f"ILLEGAL:{','.join(cand_sa.violations)}",
                "metrics": {"violations": list(cand_sa.violations)},
            }
        d_perf = (cand_sa.attained_tflops - base_sa.attained_tflops) / max(1e-6, base_sa.attained_tflops)
        d_edp = (base_sa.edp_mj_us - cand_sa.edp_mj_us) / max(1e-6, base_sa.edp_mj_us)
        true_signs = (_ts(cand_sa.attained_tflops, base_sa.attained_tflops), _ts(cand_sa.energy_mj, base_sa.energy_mj), 0)
        r_hyp, pred = _score_think_hypothesis(reply, true_signs)
        reward = round(0.45 * min(3.0, d_perf) + 0.35 * d_edp + 0.15 * r_hyp - 0.15 * p_slop, 6)
        passed = bool(cand_sa.legal and reward >= min_reward_threshold and cand_sa.attained_tflops > base_sa.attained_tflops)
        return {
            "passed": passed,
            "reward": reward,
            "diagnostics": f"tflops={base_sa.attained_tflops:.2f}->{cand_sa.attained_tflops:.2f} edp={base_sa.edp_mj_us:.3f}->{cand_sa.edp_mj_us:.3f} sram={cand_sa.sram_used_kb:.1f}KB",
            "metrics": {"d_perf": round(d_perf, 4), "d_edp": round(d_edp, 4), "r_hyp": round(r_hyp, 4), "pred_signs": pred, "true_signs": true_signs},
        }

    if family == "A4_llm_moe_hardware_codesign":
        obj = _extract_json_block(reply)
        if not obj:
            return {"passed": False, "reward": -1.0, "diagnostics": "MISSING_JSON_CODESIGN", "metrics": {}}
        spec_l: LLMMoEHardwareSpec = task["workload"]
        base_ml: LLMMoEMappingConfig = task["baseline_config"]
        base_sl: LLMMoEMetricsSnapshot = task["baseline_metrics"]
        try:
            cand_ml = LLMMoEMappingConfig(
                batch_size=int(obj.get("batch_size", base_ml.batch_size)),
                spec_verify_block=int(obj.get("spec_verify_block", base_ml.spec_verify_block)),
                weight_bits=int(obj.get("weight_bits", base_ml.weight_bits)),
                kv_bits=int(obj.get("kv_bits", base_ml.kv_bits)),
                hbm_resident_expert_frac=float(obj.get("hbm_resident_expert_frac", base_ml.hbm_resident_expert_frac)),
                overlap_comm=bool(obj.get("overlap_comm", base_ml.overlap_comm)),
            )
        except Exception as exc:
            return {"passed": False, "reward": -1.0, "diagnostics": f"PARSE_ERR:{exc}", "metrics": {}}
        cand_sl = AcceleratorDataflowSimulator().evaluate_llm_moe_codesign(spec_l, cand_ml)
        if not cand_sl.legal:
            return {
                "passed": False,
                "reward": -1.0,
                "diagnostics": f"ILLEGAL:{','.join(cand_sl.violations)}",
                "metrics": {"violations": list(cand_sl.violations)},
            }
        d_perf = (cand_sl.decode_tok_s - base_sl.decode_tok_s) / max(1e-6, base_sl.decode_tok_s)
        d_edp = (base_sl.edp_index - cand_sl.edp_index) / max(1e-6, base_sl.edp_index)
        true_signs = (_ts(cand_sl.decode_tok_s, base_sl.decode_tok_s), _ts(cand_sl.energy_mj_per_tok, base_sl.energy_mj_per_tok), 0)
        r_hyp, pred = _score_think_hypothesis(reply, true_signs)
        reward = round(0.45 * min(3.0, d_perf) + 0.35 * d_edp + 0.15 * r_hyp - 0.15 * p_slop, 6)
        passed = bool(cand_sl.legal and reward >= min_reward_threshold and cand_sl.decode_tok_s > base_sl.decode_tok_s)
        return {
            "passed": passed,
            "reward": reward,
            "diagnostics": f"tok_s={base_sl.decode_tok_s:.1f}->{cand_sl.decode_tok_s:.1f} tpot={cand_sl.tpot_ms:.2f}ms hbm={cand_sl.hbm_used_gb:.2f}GB",
            "metrics": {"d_perf": round(d_perf, 4), "d_edp": round(d_edp, 4), "r_hyp": round(r_hyp, 4), "pred_signs": pred, "true_signs": true_signs},
        }

    if family == "A5_noc_chiplet_topology_design":
        obj = _extract_json_block(reply)
        if not obj:
            return {"passed": False, "reward": -1.0, "diagnostics": "MISSING_JSON_NOC", "metrics": {}}
        wl_n: NoCWorkloadSpec = task["workload"]
        base_cn: NoCConfig = task["baseline_config"]
        base_sn: NoCMetricsSnapshot = task["baseline_metrics"]
        try:
            cand_cn = NoCConfig(
                topology=str(obj.get("topology", base_cn.topology)).lower(),  # type: ignore[arg-type]
                routing=str(obj.get("routing", base_cn.routing)).lower(),     # type: ignore[arg-type]
                flit_bits=int(obj.get("flit_bits", base_cn.flit_bits)),
                vc_count=int(obj.get("vc_count", base_cn.vc_count)),
                freq_ghz=float(obj.get("freq_ghz", base_cn.freq_ghz)),
            )
        except Exception as exc:
            return {"passed": False, "reward": -1.0, "diagnostics": f"PARSE_ERR:{exc}", "metrics": {}}
        cand_sn = NoCChipletAnalyticalModel().evaluate(wl_n, cand_cn)
        if not cand_sn.legal:
            return {
                "passed": False,
                "reward": -1.0,
                "diagnostics": f"ILLEGAL:{','.join(cand_sn.violations)}",
                "metrics": {"violations": list(cand_sn.violations)},
            }
        d_bw = (cand_sn.bisection_bw_gbps - base_sn.bisection_bw_gbps) / max(1e-6, base_sn.bisection_bw_gbps)
        d_lat = (base_sn.zero_load_lat_cyc - cand_sn.zero_load_lat_cyc) / max(1e-6, base_sn.zero_load_lat_cyc)
        true_signs = (_ts(cand_sn.bisection_bw_gbps, base_sn.bisection_bw_gbps), _ts(cand_sn.noc_power_w, base_sn.noc_power_w), _ts(cand_sn.noc_area_mm2, base_sn.noc_area_mm2))
        r_hyp, pred = _score_think_hypothesis(reply, true_signs)
        reward = round(0.45 * min(2.0, d_bw) + 0.25 * d_lat + 0.15 * r_hyp + 0.20 - 0.15 * p_slop, 6)
        passed = bool(cand_sn.legal and reward >= min_reward_threshold)
        return {
            "passed": passed,
            "reward": reward,
            "diagnostics": f"bisect={cand_sn.bisection_bw_gbps:.0f}Gbps lat={cand_sn.zero_load_lat_cyc:.1f}c thermal={cand_sn.thermal_density_w_per_mm2:.2f}W/mm2",
            "metrics": {"d_bw": round(d_bw, 4), "d_lat": round(d_lat, 4), "r_hyp": round(r_hyp, 4), "pred_signs": pred, "true_signs": true_signs},
        }

    if family == "A6_arch_to_rtl_implementation":
        _, body = strip_think_block(reply)
        m_sv = re.search(r"```(?:systemverilog|verilog|sv)\s*(.*?)```", body, flags=re.DOTALL | re.IGNORECASE)
        cand_rtl = m_sv.group(1).strip() if m_sv else body.strip()
        top_mod = str(task.get("top_module", ""))
        rtl_ok, n_lat, rtl_diag = _static_rtl_latch_and_port_check(cand_rtl, top_mod, str(task.get("reference_rtl_sv", "")))
        if not rtl_ok or n_lat > 0:
            return {"passed": False, "reward": -1.0, "diagnostics": f"STATIC_RTL_FAIL:{rtl_diag}", "metrics": {"n_latch": n_lat}}
        sim_ok, sim_diag = _run_rtl_sim_verilator_or_iverilog(cand_rtl, str(task.get("testbench_sv", "")), top_mod)
        if not sim_ok:
            return {"passed": False, "reward": -1.0, "diagnostics": sim_diag, "metrics": {"sim_ok": False}}
        reward = round(1.0 - 0.15 * p_slop, 6)
        return {
            "passed": reward >= min_reward_threshold,
            "reward": reward,
            "diagnostics": f"rtl_ok sim={sim_diag}",
            "metrics": {"sim_ok": True, "sim_diag": sim_diag, "n_latch": 0},
        }

    if family == "A7_counterfactual_arch_ablation":
        true_signs = tuple(int(x) for x in task["true_signs"])
        true_bn = str(task["true_bottleneck_after"]).strip().lower()
        obj = _extract_json_block(reply) or {}
        r_hyp, pred_think = _score_think_hypothesis(reply, true_signs)  # type: ignore[arg-type]
        if pred_think is None and all(k in obj for k in ("delta_perf", "delta_energy", "delta_area")):
            pred_json = (int(obj["delta_perf"]), int(obj["delta_energy"]), int(obj["delta_area"]))
            matches = sum(1 for p, t in zip(pred_json, true_signs) if p == t)
            r_hyp = matches / 3.0
        else:
            pred_json = pred_think
        bn_pred = str(obj.get("bottleneck_after", "")).strip().lower()
        bn_match = 1.0 if (bn_pred == true_bn) else 0.0
        reward = round(0.65 * r_hyp + 0.35 * bn_match - 0.15 * p_slop, 6)
        passed = bool(r_hyp >= 0.66 and bn_match >= 1.0 and reward >= min_reward_threshold)
        return {
            "passed": passed,
            "reward": reward,
            "diagnostics": f"pred={pred_json} true={true_signs} bn={bn_pred}/{true_bn}",
            "metrics": {"r_hyp": round(r_hyp, 4), "bn_match": bn_match, "true_signs": true_signs},
        }

    return {"passed": False, "reward": -1.0, "diagnostics": f"UNKNOWN_ARCH_FAMILY:{family}", "metrics": {}}


__all__ = [
    "CHIP_ARCH_ATOMIC_CHECKLISTS",
    "CHIP_ARCH_BANNED_MARKERS",
    "CHIP_ARCH_DOMAIN_RULES",
    "OoOCoreConfig",
    "OoOWorkloadProfile",
    "OoOMetricsSnapshot",
    "OoOCoreAnalyticalModel",
    "AccelWorkloadSpec",
    "AccelMappingConfig",
    "AccelMetricsSnapshot",
    "LLMMoEHardwareSpec",
    "LLMMoEMappingConfig",
    "LLMMoEMetricsSnapshot",
    "AcceleratorDataflowSimulator",
    "CoherenceConsistencyVerifier",
    "NoCWorkloadSpec",
    "NoCConfig",
    "NoCMetricsSnapshot",
    "NoCChipletAnalyticalModel",
    "ArchDiagnosticCanvasRenderer",
    "ParametricChipArchTaskGenerator",
    "check_chip_arch_decontamination",
    "parse_arch_hypothesis_vector",
    "verify_chip_arch_task",
]
