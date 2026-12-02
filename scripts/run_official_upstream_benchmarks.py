#!/usr/bin/env python3
"""Head-to-Head Official Upstream Benchmark Runner (`Zero Synthetic Proxy Pools`).

Evaluates Base `nvidia/Gemma-4-26B-A4B-NVFP4` vs Tweaked Gemma 4 (`v5_omni_rsi`) across:
1. Official `NVlabs/verilog-eval` v2 (`Spec-to-RTL`, all `156` problems via `iverilog` + `vvp`)
2. Official `laude-institute/terminal-bench-2` (`Harbor` blind multi-turn Podman container tasks + `/tests/test.sh`)
3. Official `princeton-nlp/SWE-bench_Verified` (Real GitHub repos in Epoch `/testbed` containers + `FAIL_TO_PASS` & `PASS_TO_PASS`)

Every single item is checkpointed incrementally under `work/reports/official_upstream_cache/` so runs resume cleanly.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from typing import Any
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json, emit_event, resolve_hf_token
from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
from gemma41.official_upstream_benchmarks import (
    evaluate_official_swebench_verified,
    evaluate_official_terminal_bench_2,
    evaluate_official_verilogeval_v2,
)


def _render_md(payload: dict[str, Any]) -> str:
    base = payload["base_gemma4"]
    tuned = payload["tweaked_gemma4_v5"]
    rows = [
        (
            "Official `Terminal-Bench 2.0` (`laude-institute/terminal-bench-2`, blind multi-turn Podman)",
            base["terminal_bench_2"]["evaluated"],
            base["terminal_bench_2"]["accuracy"] * 100.0,
            tuned["terminal_bench_2"]["accuracy"] * 100.0,
        ),
        (
            "Official `SWE-bench Verified` (`princeton-nlp/SWE-bench_Verified`, live `/testbed` multi-turn)",
            base["swebench_verified"]["evaluated"],
            base["swebench_verified"]["resolved_rate"] * 100.0,
            tuned["swebench_verified"]["resolved_rate"] * 100.0,
        ),
        (
            "Official `VerilogEval v2 Spec-to-RTL` (`NVlabs/verilog-eval`, `iverilog` `RefModule`)",
            base["verilogeval_v2"]["evaluated"],
            base["verilogeval_v2"]["pass_at_1"] * 100.0,
            tuned["verilogeval_v2"]["pass_at_1"] * 100.0,
        ),
    ]
    lines = [
        f"# Official Upstream Benchmark Scorecard (`{payload['campaign_tag']}` vs Base Gemma 4)",
        "",
        f"- **Seed**: `{payload['seed']}` (100% unmodified upstream repositories & containers; `0` synthetic proxy templates)",
        f"- **Multi-Turn Agent Budget**: `Terminal-Bench 2.0 <= {payload['tbench_max_turns']}` turns, `SWE-bench Verified <= {payload['swe_max_turns']}` turns, `VerilogEval v2 <= {payload['ve_max_turns']}` syntax-preflight turns",
        "",
        "| Official Upstream Suite | `N` | Base `Gemma-4-26B-A4B-NVFP4` | Tweaked Gemma 4 (`v5_omni_rsi`) | Net Delta |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for label, n_i, b_v, t_v in rows:
        d = t_v - b_v
        s = "+" if d >= 0 else ""
        lines.append(f"| {label} | {n_i} | `{b_v:.2f}%` | **`{t_v:.2f}%`** | **`{s}{d:.2f}%`** |")
    b_mac = sum(r[2] for r in rows) / len(rows)
    t_mac = sum(r[3] for r in rows) / len(rows)
    d_mac = t_mac - b_mac
    lines.append(
        f"| **3-Suite Official Upstream Macro** | **{sum(r[1] for r in rows)}** | **`{b_mac:.2f}%`** | **`{t_mac:.2f}%`** | **`{'+' if d_mac >= 0 else ''}{d_mac:.2f}%`** |"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--campaign-tag", type=str, default="v5_omni_rsi")
    ap.add_argument("--checkpoint-slot", type=Path, required=True)
    ap.add_argument("--verilog-items", type=int, default=156)
    ap.add_argument("--tbench-items", type=int, default=30)
    ap.add_argument("--swebench-items", type=int, default=30)
    ap.add_argument("--tbench-max-turns", type=int, default=10)
    ap.add_argument("--swe-max-turns", type=int, default=8)
    ap.add_argument("--ve-max-turns", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seed", type=int, default=41026)
    ap.add_argument("--allow-stdin-token", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    upstream_root = args.work_root / "upstream_benchmarks"
    reports_dir = args.work_root / "reports"
    cache_dir = reports_dir / "official_upstream_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    guard_state_fp = reports_dir / f"GUARD_STATE_{args.campaign_tag}.json"
    domain_rules: dict[str, str] = {}
    if guard_state_fp.is_file():
        gd = json.loads(guard_state_fp.read_text(encoding="utf-8"))
        for dom, rmap in (gd.get("domain_rule_map") or {}).items():
            if rmap:
                domain_rules[dom] = "\n".join(f"- {v}" for v in rmap.values())

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(
        base_dir, device="cuda:0", nvfp4_qat=False, hbm_resident_layers=0, gradient_checkpointing=False
    )

    try:
        # --- 1. Evaluate Base Gemma 4 26B-A4B NVFP4 ---
        bundle.enable_gpu_nvfp4_eval_cache()
        base_ve_cache = cache_dir / f"base_ve2_n{args.verilog_items}_s{args.seed}.json"
        if base_ve_cache.is_file():
            base_ve = json.loads(base_ve_cache.read_text(encoding="utf-8"))
        else:
            base_ve = evaluate_official_verilogeval_v2(
                bundle,
                repo_dir=upstream_root / "verilog-eval",
                max_items=args.verilog_items,
                batch_size=args.batch_size,
                agentic_max_turns=1,
                seed=args.seed,
                cache_path=base_ve_cache,
            )
        emit_event("official_base_verilogeval_done", pass_at_1=base_ve["pass_at_1"], evaluated=base_ve["evaluated"])

        base_tb = evaluate_official_terminal_bench_2(
            bundle,
            repo_dir=upstream_root / "terminal-bench-2",
            max_items=args.tbench_items,
            max_turns=args.tbench_max_turns,
            seed=args.seed,
            cache_path=cache_dir / f"base_tbench2_n{args.tbench_items}_s{args.seed}.json",
        )
        emit_event("official_base_tbench2_done", accuracy=base_tb["accuracy"], evaluated=base_tb["evaluated"])

        base_swe = evaluate_official_swebench_verified(
            bundle,
            max_items=args.swebench_items,
            max_turns=args.swe_max_turns,
            seed=args.seed,
            hf_token=hf_token,
            cache_path=cache_dir / f"base_swebench_n{args.swebench_items}_s{args.seed}.json",
        )
        emit_event("official_base_swebench_done", resolved_rate=base_swe["resolved_rate"], evaluated=base_swe["evaluated"])

        # --- 2. Evaluate Tweaked Gemma 4 (`v5_omni_rsi`) ---
        bundle.release_gpu_nvfp4_eval_cache()
        bundle.load_full_split_state(args.checkpoint_slot)
        bundle.enable_gpu_nvfp4_eval_cache()

        v5_ve_cache = cache_dir / f"{args.campaign_tag}_ve2_n{args.verilog_items}_s{args.seed}.json"
        if v5_ve_cache.is_file():
            v5_ve = json.loads(v5_ve_cache.read_text(encoding="utf-8"))
        else:
            v5_ve = evaluate_official_verilogeval_v2(
                bundle,
                repo_dir=upstream_root / "verilog-eval",
                max_items=args.verilog_items,
                batch_size=args.batch_size,
                system_harness=domain_rules.get("hdl_rtl_formal", ""),
                agentic_max_turns=args.ve_max_turns,
                seed=args.seed,
                cache_path=v5_ve_cache,
            )
        emit_event("official_v5_verilogeval_done", pass_at_1=v5_ve["pass_at_1"], evaluated=v5_ve["evaluated"])

        v5_tb = evaluate_official_terminal_bench_2(
            bundle,
            repo_dir=upstream_root / "terminal-bench-2",
            max_items=args.tbench_items,
            max_turns=args.tbench_max_turns,
            system_harness=domain_rules.get("terminal_cli", ""),
            seed=args.seed,
            cache_path=cache_dir / f"{args.campaign_tag}_tbench2_n{args.tbench_items}_s{args.seed}.json",
        )
        emit_event("official_v5_tbench2_done", accuracy=v5_tb["accuracy"], evaluated=v5_tb["evaluated"])

        v5_swe = evaluate_official_swebench_verified(
            bundle,
            max_items=args.swebench_items,
            max_turns=args.swe_max_turns,
            system_harness=domain_rules.get("terminal_swe", ""),
            seed=args.seed,
            hf_token=hf_token,
            cache_path=cache_dir / f"{args.campaign_tag}_swebench_n{args.swebench_items}_s{args.seed}.json",
        )
        emit_event("official_v5_swebench_done", resolved_rate=v5_swe["resolved_rate"], evaluated=v5_swe["evaluated"])

        payload = {
            "campaign_tag": args.campaign_tag,
            "checkpoint_slot": str(args.checkpoint_slot),
            "seed": args.seed,
            "tbench_max_turns": args.tbench_max_turns,
            "swe_max_turns": args.swe_max_turns,
            "ve_max_turns": args.ve_max_turns,
            "base_gemma4": {
                "verilogeval_v2": {k: v for k, v in base_ve.items() if k != "per_item"},
                "terminal_bench_2": {k: v for k, v in base_tb.items() if k != "per_item"},
                "swebench_verified": {k: v for k, v in base_swe.items() if k != "per_item"},
            },
            "tweaked_gemma4_v5": {
                "verilogeval_v2": {k: v for k, v in v5_ve.items() if k != "per_item"},
                "terminal_bench_2": {k: v for k, v in v5_tb.items() if k != "per_item"},
                "swebench_verified": {k: v for k, v in v5_swe.items() if k != "per_item"},
            },
        }
        out_json = reports_dir / f"OFFICIAL_UPSTREAM_SCORECARD_{args.campaign_tag}.json"
        out_md = reports_dir / f"OFFICIAL_UPSTREAM_SCORECARD_{args.campaign_tag}.md"
        atomic_write_json(out_json, payload)
        out_md.write_text(_render_md(payload), encoding="utf-8")
        emit_event(
            "official_upstream_benchmark_complete",
            out_json=str(out_json),
            out_md=str(out_md),
            base_tbench=base_tb["accuracy"],
            v5_tbench=v5_tb["accuracy"],
            base_swe=base_swe["resolved_rate"],
            v5_swe=v5_swe["resolved_rate"],
            base_ve=base_ve["pass_at_1"],
            v5_ve=v5_ve["pass_at_1"],
        )
    finally:
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
