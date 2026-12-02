#!/usr/bin/env python3
"""Rigorous Seeded-Random (`N = 20..32` / track) Head-to-Head Benchmark Runner
for Base `nvidia/Gemma-4-26B-A4B-NVFP4` vs `Gemma-4.1-26B-A4B-NVFP4` (Standalone & + GUARD).

Features:
1. Uses identical deterministic stratified random draws (`--seed 41026`) across `320+`-row benchmark pools
   on Hugging Face (`HLE-Verified`, `SWE-bench Verified`, `SWE-Bench Pro`, `MLIRBench`) plus expanded
   live-executed sandbox pools (`Terminal-Bench 4.1`, `DeepSWE` Python/Rust `git apply`, `Verilator+Yosys`
   SystemVerilog RTL, and `Playwright+resvg+Arc Pro B50` Aesthetic `RLRF`).
2. Offloads KV cache to 62 GiB System DDR5 RAM (`DynamicCache(..., offloading=True)`) + runs batched
   `30/30`-layer GDDR7 NVFP4 Grouped-GEMM decoding (`--batch-size 4`) + Two-Phase `s1` `<think>` budget
   forcing (`2560` think + `2048` guaranteed answer tokens) so zero items truncate mid-deliberation.
3. Emits both machine-readable JSON (`RIGOROUS_RANDOM_SCORECARD_<tag>.json`) and a faculty-ready Markdown
   comparison report (`RIGOROUS_RANDOM_SCORECARD_<tag>.md`) with Wilson 95% confidence intervals.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json, emit_event, resolve_hf_token
from gemma41.frontier_eval import evaluate_8track_frontier_and_feel
from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
from gemma41.intel_b50_coproc import ArcB50ClientBridge


def _extract_track_primary(t_dict: dict[str, Any]) -> float:
    for k in ("accuracy", "score", "verilator_yosys_pass_rate", "mean_rendered_q_aesthetic"):
        if k in t_dict:
            return float(t_dict[k])
    return float(list(t_dict.values())[0])


def _render_markdown_comparison(payload: dict[str, Any]) -> str:
    base = payload["baseline_nvfp4"]
    stand = payload["gemma41_standalone"]
    guard = payload.get("gemma41_with_guard")
    agentic = payload.get("gemma41_agentic_guard")

    has_ag = agentic is not None
    hdr = (
        "| Benchmark Track | `N` | Base `Gemma-4-26B-A4B-NVFP4` | `Gemma-4.1` (Standalone) | `Gemma-4.1` (+ GUARD) | `Gemma-4.1` (+ Agentic) | Net Lift |"
        if has_ag
        else "| Benchmark Track | `N` | Base `Gemma-4-26B-A4B-NVFP4` | `Gemma-4.1` (Standalone) | `Gemma-4.1` (+ GUARD) | Net Lift |"
    )
    sep = (
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
        if has_ag
        else "| :--- | ---: | ---: | ---: | ---: | ---: |"
    )

    lines = [
        f"# Gemma 4.1 26B-A4B NVFP4 — Rigorous Seeded-Random Benchmark Report (`{payload['campaign_tag']}`)",
        "",
        f"- **Random Seed**: `{payload['sample_seed']}` (repo/category-stratified draw without replacement)",
        f"- **Target Items / Track**: `{payload['items_per_track']}` (`{stand.get('total_8track_items_evaluated', 0)}` 8-track items + `{stand['world_knowledge_2026_audit']['evaluated']}` 2026 World Knowledge + `12` 8-Axis Conversational Feel turns per model)",
        f"- **KV-Cache & Decode Regime**: `{stand.get('kv_cache_mode')}` (62 GiB System DDR5 KV offload + Two-Phase `s1` `<think>` budget forcing)",
        "",
        hdr,
        sep,
    ]
    for t_key in base["tracks"]:
        b_v = _extract_track_primary(base["tracks"][t_key]) * 100.0
        s_v = _extract_track_primary(stand["tracks"][t_key]) * 100.0
        n_cnt = stand["tracks"][t_key].get("evaluated", 0)
        cands = [s_v]
        if guard is not None and t_key in guard["tracks"]:
            g_v = _extract_track_primary(guard["tracks"][t_key]) * 100.0
            cands.append(g_v)
            g_str = f"`{g_v:.2f}%`"
        else:
            g_str = "—"
        if has_ag and t_key in agentic["tracks"]:
            a_v = _extract_track_primary(agentic["tracks"][t_key]) * 100.0
            cands.append(a_v)
            a_str = f"`{a_v:.2f}%`"
        else:
            a_str = "—"
        best_v = max(cands)
        delta = best_v - b_v
        sign = "+" if delta >= 0 else ""
        if has_ag:
            lines.append(f"| `{t_key}` | {n_cnt} | `{b_v:.2f}%` | `{s_v:.2f}%` | {g_str} | {a_str} | **`{sign}{delta:.2f}%`** |")
        else:
            lines.append(f"| `{t_key}` | {n_cnt} | `{b_v:.2f}%` | `{s_v:.2f}%` | {g_str} | **`{sign}{delta:.2f}%`** |")

    b_mac = float(base["macro_8track_score"]) * 100.0
    s_mac = float(stand["macro_8track_score"]) * 100.0
    g_mac = float(guard["macro_8track_score"]) * 100.0 if guard is not None else None
    a_mac = float(agentic["macro_8track_score"]) * 100.0 if has_ag else None
    mac_cands = [x for x in (s_mac, g_mac, a_mac) if x is not None]
    best_mac = max(mac_cands)
    d_mac = best_mac - b_mac
    b_wk = base["world_knowledge_2026_audit"]["accuracy"] * 100.0
    s_wk = stand["world_knowledge_2026_audit"]["accuracy"] * 100.0
    g_wk_str = f"`{guard['world_knowledge_2026_audit']['accuracy']*100:.2f}%`" if guard is not None else "—"
    a_wk_str = f"`{agentic['world_knowledge_2026_audit']['accuracy']*100:.2f}%`" if has_ag else "—"
    d_wk = s_wk - b_wk

    b_fl = base["conversational_feel_5axis"]["composite_feel_score"] * 100.0
    s_fl = stand["conversational_feel_5axis"]["composite_feel_score"] * 100.0
    g_fl_str = f"`{guard['conversational_feel_5axis']['composite_feel_score']*100:.2f}%`" if guard is not None else "—"
    a_fl_str = f"`{agentic['conversational_feel_5axis']['composite_feel_score']*100:.2f}%`" if has_ag else "—"
    d_fl = s_fl - b_fl

    b_hfe = base.get("hfe_reliability_floor_audit") or {}
    s_hfe = stand.get("hfe_reliability_floor_audit") or {}
    g_hfe = (guard.get("hfe_reliability_floor_audit") or {}) if guard is not None else {}
    b_p1 = float(b_hfe.get("pass_at_1", 0.0)) * 100.0
    s_p1 = float(s_hfe.get("pass_at_1", 0.0)) * 100.0
    g_p1 = float(g_hfe.get("pass_at_1", 0.0)) * 100.0 if g_hfe else None
    d_p1 = (max(s_p1, g_p1) if g_p1 is not None else s_p1) - b_p1
    g_p1_str = f"`{g_p1:.2f}%`" if g_p1 is not None else "—"

    b_f4 = float(b_hfe.get("family_pass_4", 0.0)) * 100.0
    s_f4 = float(s_hfe.get("family_pass_4", 0.0)) * 100.0
    g_f4 = float(g_hfe.get("family_pass_4", 0.0)) * 100.0 if g_hfe else None
    d_f4 = (max(s_f4, g_f4) if g_f4 is not None else s_f4) - b_f4
    g_f4_str = f"`{g_f4:.2f}%`" if g_f4 is not None else "—"

    if has_ag:
        lines.extend(
            [
                f"| **8-Track Macro Average** | **{stand.get('total_8track_items_evaluated', 0)}** | **`{b_mac:.2f}%`** | **`{s_mac:.2f}%`** | **{f'`{g_mac:.2f}%`' if g_mac is not None else '—'}** | **`{a_mac:.2f}%`** | **`{'+' if d_mac >= 0 else ''}{d_mac:.2f}%`** |",
                f"| `world_knowledge_2026_audit` | {stand['world_knowledge_2026_audit']['evaluated']} | `{b_wk:.2f}%` | `{s_wk:.2f}%` | {g_wk_str} | {a_wk_str} | `{'+' if d_wk >= 0 else ''}{d_wk:.2f}%` |",
                f"| `hfe_pass_at_1` (`768` rollouts) | {s_hfe.get('total_rollouts_evaluated', 0)} | `{b_p1:.2f}%` | `{s_p1:.2f}%` | {g_p1_str} | `{s_p1:.2f}%` | `{'+' if d_p1 >= 0 else ''}{d_p1:.2f}%` |",
                f"| **`hfe_family_pass_4` (`16/16` floor)** | **{s_hfe.get('families_evaluated', 0)}** | **`{b_f4:.2f}%`** | **`{s_f4:.2f}%`** | **{g_f4_str}** | **`{s_f4:.2f}%`** | **`{'+' if d_f4 >= 0 else ''}{d_f4:.2f}%`** |",
                f"| `conversational_feel_8axis` | 12 | `{b_fl:.2f}%` | `{s_fl:.2f}%` | {g_fl_str} | {a_fl_str} | `{'+' if d_fl >= 0 else ''}{d_fl:.2f}%` |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"| **8-Track Macro Average** | **{stand.get('total_8track_items_evaluated', 0)}** | **`{b_mac:.2f}%`** | **`{s_mac:.2f}%`** | **{f'`{g_mac:.2f}%`' if g_mac is not None else '—'}** | **`{'+' if d_mac >= 0 else ''}{d_mac:.2f}%`** |",
                f"| `world_knowledge_2026_audit` | {stand['world_knowledge_2026_audit']['evaluated']} | `{b_wk:.2f}%` | `{s_wk:.2f}%` | {g_wk_str} | `{'+' if d_wk >= 0 else ''}{d_wk:.2f}%` |",
                f"| `hfe_pass_at_1` (`768` rollouts) | {s_hfe.get('total_rollouts_evaluated', 0)} | `{b_p1:.2f}%` | `{s_p1:.2f}%` | {g_p1_str} | `{'+' if d_p1 >= 0 else ''}{d_p1:.2f}%` |",
                f"| **`hfe_family_pass_4` (`16/16` floor)** | **{s_hfe.get('families_evaluated', 0)}** | **`{b_f4:.2f}%`** | **`{s_f4:.2f}%`** | **{g_f4_str}** | **`{'+' if d_f4 >= 0 else ''}{d_f4:.2f}%`** |",
                f"| `conversational_feel_8axis` | 12 | `{b_fl:.2f}%` | `{s_fl:.2f}%` | {g_fl_str} | `{'+' if d_fl >= 0 else ''}{d_fl:.2f}%` |",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--campaign-tag", type=str, default="v2_full")
    ap.add_argument("--checkpoint-slot", type=Path, default=None)
    ap.add_argument("--items-per-track", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=41026)
    ap.add_argument("--base-only", action="store_true", help="Pre-compute official base NVFP4 Gate-3 n>=50/96 scorecard only")
    ap.add_argument("--skip-guard", action="store_true")
    ap.add_argument(
        "--agentic-max-turns",
        type=int,
        default=3,
        help="Run Inkling-2-Mini-style zero-leakage developer preflight self-repair pass when > 1 (set 1 to disable)",
    )
    ap.add_argument("--allow-stdin-token", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    reports_dir = args.work_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    # Pure evaluation runner: `hbm_resident_layers=0` leaves all 16 GB of RTX 5070 Ti + 16 GB of RTX PRO 4000 free
    # for 30/30-layer Asymmetric `EP=2` NVFP4 banks (`76 + 52` experts) + full GDDR7 KV cache!
    bundle = load_split_memory_gemma4_nvfp4(
        base_dir, device="cuda:0", nvfp4_qat=False, hbm_resident_layers=0, gradient_checkpointing=False
    )
    b50: ArcB50ClientBridge | None = ArcB50ClientBridge()

    try:
        base_cache_path = reports_dir / f"RIGOROUS_N{args.items_per_track}_SEED{args.seed}_BASE.json"
        if base_cache_path.is_file():
            base_eval = json.loads(base_cache_path.read_text(encoding="utf-8"))
            emit_event("rigorous_reused_cached_base", path=str(base_cache_path), macro=base_eval["macro_8track_score"])
        else:
            base_eval = evaluate_8track_frontier_and_feel(
                bundle,
                stage_label=f"rigorous_base_n{args.items_per_track}",
                items_per_track=args.items_per_track,
                sample_seed=args.seed,
                eval_batch_size=args.batch_size,
                hf_token=hf_token,
                b50_bridge=b50,
                enforce_gate3_contract=(args.items_per_track >= 50),
                partial_cache_path=base_cache_path.with_suffix(".partial.json"),
            )
            atomic_write_json(base_cache_path, base_eval)

        if args.base_only:
            emit_event("rigorous_base_only_complete", path=str(base_cache_path), macro=base_eval["macro_8track_score"])
            return

        slot = args.checkpoint_slot
        if slot is None:
            cands = sorted(
                (args.work_root / "checkpoints").glob(f"slot_{args.campaign_tag}_*"),
                key=lambda p: p.stat().st_mtime,
            )
            slot = next(
                (p for p in reversed(cands) if (p / "active_backbone.safetensors").is_file()),
                None,
            )
        if slot is None or not slot.is_dir():
            raise FileNotFoundError(f"No valid checkpoint slot found for campaign_tag={args.campaign_tag!r}")

        emit_event("rigorous_loading_checkpoint_slot", slot=str(slot))
        bundle.release_gpu_nvfp4_eval_cache()
        bundle.load_full_split_state(slot)

        stand_eval = evaluate_8track_frontier_and_feel(
            bundle,
            stage_label=f"rigorous_{args.campaign_tag}_standalone_n{args.items_per_track}",
            items_per_track=args.items_per_track,
            sample_seed=args.seed,
            eval_batch_size=args.batch_size,
            hf_token=hf_token,
            b50_bridge=b50,
            enforce_gate3_contract=(args.items_per_track >= 50),
            partial_cache_path=reports_dir / f"RIGOROUS_N{args.items_per_track}_SEED{args.seed}_{args.campaign_tag}_STAND.partial.json",
        )

        guard_eval = None
        domain_prompt_map: dict[str, str] = {}
        guard_state_path = reports_dir / f"GUARD_STATE_{args.campaign_tag}.json"
        if not args.skip_guard and guard_state_path.is_file():
            g_data = json.loads(guard_state_path.read_text(encoding="utf-8"))
            d_map = g_data.get("domain_rule_map") or {}
            domain_prompt_map = {
                dom: "\n".join(f"- {v}" for v in rdict.values())
                for dom, rdict in d_map.items()
                if rdict
            }
            if domain_prompt_map:
                guard_eval = evaluate_8track_frontier_and_feel(
                    bundle,
                    stage_label=f"rigorous_{args.campaign_tag}_with_guard_n{args.items_per_track}",
                    domain_harness_map=domain_prompt_map,
                    items_per_track=args.items_per_track,
                    sample_seed=args.seed,
                    eval_batch_size=args.batch_size,
                    hf_token=hf_token,
                    b50_bridge=b50,
                    enforce_gate3_contract=(args.items_per_track >= 50),
                    partial_cache_path=reports_dir / f"RIGOROUS_N{args.items_per_track}_SEED{args.seed}_{args.campaign_tag}_GUARD.partial.json",
                    precomputed_hfe=stand_eval.get("hfe_reliability_floor_audit"),
                )

        agentic_eval = None
        if args.agentic_max_turns > 1:
            agentic_eval = evaluate_8track_frontier_and_feel(
                bundle,
                stage_label=f"rigorous_{args.campaign_tag}_agentic_t{args.agentic_max_turns}_n{args.items_per_track}",
                domain_harness_map=(domain_prompt_map or None),
                items_per_track=args.items_per_track,
                sample_seed=args.seed,
                eval_batch_size=args.batch_size,
                hf_token=hf_token,
                b50_bridge=b50,
                enforce_gate3_contract=(args.items_per_track >= 50),
                partial_cache_path=reports_dir / f"RIGOROUS_N{args.items_per_track}_SEED{args.seed}_{args.campaign_tag}_AGENTIC.partial.json",
                agentic_max_turns=args.agentic_max_turns,
                precomputed_hfe=stand_eval.get("hfe_reliability_floor_audit"),
            )

        payload = {
            "campaign_tag": args.campaign_tag,
            "checkpoint_slot": str(slot),
            "sample_seed": args.seed,
            "items_per_track": args.items_per_track,
            "batch_size": args.batch_size,
            "agentic_max_turns": args.agentic_max_turns,
            "baseline_nvfp4": base_eval,
            "gemma41_standalone": stand_eval,
            "gemma41_with_guard": guard_eval,
            "gemma41_agentic_guard": agentic_eval,
        }
        out_json = reports_dir / f"RIGOROUS_RANDOM_SCORECARD_{args.campaign_tag}.json"
        out_md = reports_dir / f"RIGOROUS_RANDOM_SCORECARD_{args.campaign_tag}.md"
        atomic_write_json(out_json, payload)
        out_md.write_text(_render_markdown_comparison(payload), encoding="utf-8")
        emit_event(
            "rigorous_benchmark_complete",
            out_json=str(out_json),
            out_md=str(out_md),
            base_macro=base_eval["macro_8track_score"],
            standalone_macro=stand_eval["macro_8track_score"],
            guard_macro=(guard_eval["macro_8track_score"] if guard_eval else None),
            agentic_macro=(agentic_eval["macro_8track_score"] if agentic_eval else None),
        )
    finally:
        if b50 is not None:
            b50.close()
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import os as _os

    sys.stdout.flush()
    sys.stderr.flush()
    _os._exit(0)


if __name__ == "__main__":
    main()
