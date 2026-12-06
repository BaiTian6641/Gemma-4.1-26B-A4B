#!/usr/bin/env python3
"""Colab RTX PRO 6000 Blackwell (96 GB) Runner for the Full 6-Experiment Affective Mechanistic Suite.

Loads public open-weights `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` (3B active params, 46.2 GB NVFP4)
100% resident on a single 96 GB RTX PRO 6000 (~25 GB VRAM used, ~70 GB free!) and executes:
  Exp 1: 40-layer 6-class Affective Geometry + LOOCV Linear Probes + 6x6 Cosine Circumplex + 4-Stream Split
  Exp 2: Live 16-turn `KFC x15 -> 找豆包问了` Turn-by-Turn Emotion Projection Curve & Turn-16 Spike
  Exp 3: Full Causal Superblock (`SB0..SB9`) + Late Single-Layer (`L24..L39`) Knockout
  Exp 4: Live KV-Cached Causal Activation Steering (`+exasperation`, `+empathy`, `+robotic`, `-robotic`,
         Basal `[s0,s1]` ONLY vs Apical `[s2,s3]` ONLY disentanglement!)
  Exp 5: HFE Logic/Math Reliability Audit under Causal Emotion Steering ("小模型靠谱程度")
  Exp 6: Full 6-Family Live Multi-Turn `Social-HFE v1` Transcripts + Top-25 Affective MoE Experts (out of 10,240)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine import load_surgical_qwen4_nvfp4
from gemma41.qwen4_engine.qwen4_social_hfe_probe import (
    preload_all_40_experts_to_single_gpu,
    run_full_6exp_affective_mechinterp,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX PRO 6000 96GB 6-Experiment Affective Mechanistic Interpretability Suite")
    ap.add_argument("--hf-repo", type=str, default="TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4")
    ap.add_argument("--model-dir", type=Path, default=Path("/content/models/Qwen4-35B-A3B-Omni-RSI-NVFP4"))
    ap.add_argument("--out-json", type=Path, default=Path("/content/QWEN4_RTXPRO6000_AFFECTIVE_MECHINTERP.json"))
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[RTX-PRO-6000] GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    if not args.skip_download and not (args.model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download

        print(f"[RTX-PRO-6000] Downloading public open weights `{args.hf_repo}` -> {args.model_dir}...", flush=True)
        dl0 = time.perf_counter()
        snapshot_download(
            repo_id=args.hf_repo,
            local_dir=str(args.model_dir),
            ignore_patterns=["*.pt"],  # Main 45.6 GB safetensors + tokenizer + config
        )
        print(f"[RTX-PRO-6000] Download complete in {time.perf_counter() - dl0:.1f}s", flush=True)

    print("[RTX-PRO-6000] Loading Qwen4-35B-A3B-Omni-RSI-NVFP4 onto single 96 GB GPU...", flush=True)
    ld0 = time.perf_counter()
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device="cuda:0",
        secondary_device=None,
        preload_core_experts_to_secondary=False,
        compile_cpu_packed_3d=True,
    )
    vram_gb = preload_all_40_experts_to_single_gpu(bundle)
    print(f"[RTX-PRO-6000] ALL 40 layers (10,240 NVFP4 experts!) resident on cuda:0: {vram_gb:.2f} GB VRAM in {time.perf_counter() - ld0:.1f}s!", flush=True)

    res = run_full_6exp_affective_mechinterp(
        bundle,
        run_live_steering=True,
        run_live_social_hfe=True,
        run_causal_knockout=True,
    )
    res["gpu_name"] = torch.cuda.get_device_name(0)
    res["hf_repo"] = args.hf_repo
    res["resident_vram_gb"] = vram_gb
    res["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    atomic_write_json(args.out_json, res)
    print(f"\n[RTX-PRO-6000] === ALL 6 EXPERIMENTS COMPLETE in {res['total_elapsed_s']}s -> {args.out_json} ===", flush=True)

    # Print crisp executive summary to stdout
    hd = res["headline_discoveries"]
    print("\n--- TOP 5 AFFECTIVE GEOMETRY LAYERS (6-way LOOCV, chance=16.7%) ---")
    for r in hd["top_6way_loocv_layers"][:5]:
        print(f"  L{r['layer']:02d} ({r['kind']}): 6way={r['loocv_6way_acc']*100:.1f}% aff_vs_cold={r['loocv_affect_vs_cold_acc']*100:.1f}% exasp_vs_emp={r['loocv_exasp_vs_empathy_acc']*100:.1f}% basal_share={r['basal_s01_affect_share']*100:.1f}%")
    print("\n--- TOP 5 CAUSAL AFFECTIVE SINGLE LAYERS (L24..L39) ---")
    for r in hd["top_causal_affective_single_layers_L24_L39"][:5]:
        print(f"  L{r['layer']:02d} ({r['kind']}): spec={r['affective_causal_specificity']:+.4f} witty_ko={r['delta_witty_dramatic_nll']:+.4f} emp_ko={r['delta_warm_empathy_nll']:+.4f} robot_ko={r['delta_robotic_slop_nll']:+.4f} fact_ko={r['delta_factual_nll']:+.4f}")
    print("\n--- EXP 4: LIVE CAUSAL STEERING ON TURN-16 ('找豆包问了') ---")
    for d in res["exp4_live_causal_steering_demos"]:
        print(f"  [{d['condition']}]: {d['turn16_reply'][:220]}")
    print("\n--- EXP 5: HFE LOGIC RELIABILITY UNDER STEERING ---")
    for k, v in res["exp5_hfe_reliability_under_steering"].items():
        print(f"  {k}: {v['passed']} ({v['accuracy']*100:.1f}%)")
    print("\n--- EXP 6: SOCIAL-HFE v1 LIVE 6-FAMILY SCORE ---")
    s6 = res["exp6_social_hfe_live_6families"]
    print(f"  PASSED={s6.get('passed')}/{s6.get('total')} mean_score={s6.get('mean_score')}")


if __name__ == "__main__":
    main()
