#!/usr/bin/env python3
"""Colab RTX PRO 6000 Blackwell (102 GB) Runner for Q29 8-Domain Cognitive Atlas, Neural Dynamics & 10,240-Expert Routing Table."""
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
from gemma41.qwen4_engine.qwen4_cognitive_atlas_probe import run_full_cognitive_atlas_and_expert_routing
from gemma41.qwen4_engine.qwen4_social_hfe_probe import preload_all_40_experts_to_single_gpu


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX PRO 6000 8-Domain Cognitive Atlas + 10,240-Expert Directed-RSI Routing Table")
    ap.add_argument("--hf-repo", type=str, default="TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4")
    ap.add_argument("--model-dir", type=Path, default=Path("/content/models/Qwen4-35B-A3B-Omni-RSI-NVFP4"))
    ap.add_argument("--out-atlas", type=Path, default=Path("/content/QWEN4_RTXPRO6000_COGNITIVE_EXPERT_ATLAS.json"))
    ap.add_argument("--out-table", type=Path, default=Path("/content/QWEN4_35B_DIRECTED_RSI_EXPERT_TABLE.json"))
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print(f"[Q29-Atlas] GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    if not args.skip_download and not (args.model_dir / "config.json").exists():
        from huggingface_hub import snapshot_download

        print(f"[Q29-Atlas] Downloading `{args.hf_repo}` -> {args.model_dir}...", flush=True)
        dl0 = time.perf_counter()
        snapshot_download(repo_id=args.hf_repo, local_dir=str(args.model_dir), ignore_patterns=["*.pt"])
        print(f"[Q29-Atlas] Download complete in {time.perf_counter() - dl0:.1f}s", flush=True)

    ld0 = time.perf_counter()
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device="cuda:0",
        secondary_device=None,
        preload_core_experts_to_secondary=False,
        compile_cpu_packed_3d=True,
    )
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if total_vram_gb >= 38.0:
        vram_gb = preload_all_40_experts_to_single_gpu(bundle)
        print(f"[Q29-Atlas] All 40 layers (10,240 NVFP4 experts) resident on cuda:0: {vram_gb:.2f} GB in {time.perf_counter() - ld0:.1f}s!", flush=True)
    else:
        vram_gb = round(torch.cuda.memory_allocated(0) / 1e9, 2)
        print(f"[Q29-Atlas] Split-memory mode ({total_vram_gb:.1f} GB GPU): backbone {vram_gb:.2f} GB VRAM + CPU 3D packed NVFP4 experts in {time.perf_counter() - ld0:.1f}s!", flush=True)

    atlas, table = run_full_cognitive_atlas_and_expert_routing(bundle)
    atlas["gpu_name"] = torch.cuda.get_device_name(0)
    atlas["hf_repo"] = args.hf_repo
    atlas["resident_vram_gb"] = vram_gb
    atlas["total_elapsed_s"] = round(time.perf_counter() - t0, 1)
    table["hf_repo"] = args.hf_repo

    atomic_write_json(args.out_atlas, atlas)
    atomic_write_json(args.out_table, table)
    print(f"\n[Q29-Atlas] === COMPLETE in {atlas['total_elapsed_s']}s ===", flush=True)
    print("Capacity breakdown (10,240 experts):", json.dumps(atlas["global_10240_expert_capacity_breakdown"], indent=2))
    print("\n--- LOGIT LENS CRYSTALLIZATION DEPTH ---")
    for dom, info in atlas["logit_lens_crystallization_6domains"].items():
        print(f"  {dom:12s}: final_nll={info['final_L39_nll']:.3f} | cryst_layer=L{info['crystallization_layer_within_1nat']:02d} | top3_eureka={info['top5_eureka_drop_layers'][:3]}")
    print("\n--- 10-SUPERBLOCK x 6-DOMAIN CAUSAL KNOCKOUT ---")
    for sb in atlas["causal_superblock_knockout_6domains"]:
        dn = sb["delta_nll"]
        print(f"  {sb['superblock']:11s} (dom={sb['dominant_domain']:11s}): math={dn['math']:+.3f} phys={dn['physics']:+.3f} chem={dn['chemistry']:+.3f} code={dn['coding']:+.3f} rtl={dn['silicon_rtl']:+.3f} aff={dn['affect_voice']:+.3f}")


if __name__ == "__main__":
    main()
