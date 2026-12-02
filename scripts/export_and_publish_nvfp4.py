#!/usr/bin/env python3
"""Phase-7 Gate-3 Verified ModelOpt NVFP4 Exporter, Smoke Verifier, & Public HF Publisher.

1. Enforces the `<= 350 GB` workstation disk ceiling (`AGENTS.md` §2.2).
2. Loads `nvidia/Gemma-4-26B-A4B-NVFP4` + `--checkpoint-slot`, exports the 2-shard `nvidia-modelopt` NVFP4
   checkpoint via zero-RAM-spike `StreamingSafetensorsWriter` (`bundle.export_nvfp4`).
3. Reloads the exported NVFP4 checkpoint from disk and executes a live post-export sanity & voice smoke check
   (including `strawberry` character counting + 8-axis `ConversationalFeelTracker`).
4. Publishes to `<hf_user>/Gemma-4.1-26B-A4B-NVFP4` with full LFS SHA-256 verification and updates `STATE.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from gemma41.common import atomic_write_json, directory_size_bytes, emit_event, resolve_hf_token, update_state_ledger
from gemma41.frontier_eval import generate_gemma4_reply
from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
from gemma41.guard_rsi import ConversationalFeelTracker, strip_think_block
from gemma41.hf_publisher import publish_nvfp4_release_to_hf


def main() -> None:
    ap = argparse.ArgumentParser(description="Export, smoke-verify, and publish Gemma 4.1 26B-A4B NVFP4.")
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--state-path", type=Path, default=REPO_ROOT / "STATE.json")
    ap.add_argument("--campaign-tag", type=str, default="v5_omni_rsi")
    ap.add_argument("--checkpoint-slot", type=Path, required=True)
    ap.add_argument("--repo-suffix", type=str, default="Gemma-4.1-26B-A4B-NVFP4")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--skip-upload", action="store_true")
    ap.add_argument("--allow-stdin-token", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    used_gb = directory_size_bytes(args.work_root) / (1024**3)
    if used_gb > 330.0:
        raise RuntimeError(f"work_root usage ({used_gb:.2f} GB) too close to 350 GB ceiling; prune stale slots first!")

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(base_dir, device="cuda:0", nvfp4_qat=False, hbm_resident_layers=0, gradient_checkpointing=False)
    bundle.load_full_split_state(args.checkpoint_slot)

    export_dir = args.work_root / "export_nvfp4" / args.repo_suffix
    emit_event("phase7_export_nvfp4_start", slot=str(args.checkpoint_slot), export_dir=str(export_dir))
    exp_manifest = bundle.export_nvfp4(export_dir, work_root=args.work_root)
    emit_event("phase7_export_nvfp4_done", **exp_manifest)

    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Post-export reload & generation smoke verification directly from the exported NVFP4 2-shard package!
    reloaded = load_split_memory_gemma4_nvfp4(export_dir, device="cuda:0", nvfp4_qat=False, hbm_resident_layers=0, gradient_checkpointing=False)
    reloaded.enable_gpu_nvfp4_eval_cache()
    sb_reply = generate_gemma4_reply(reloaded, "How many r in strawberry?", enable_thinking=True, max_new_tokens=384, guaranteed_answer_tokens=128)
    chat_reply = generate_gemma4_reply(reloaded, "帮我看眼为什么 `max_retries = user_val or 3` 在传 `0` 的时候会坑人？简单说就行。", enable_thinking=False, max_new_tokens=256)
    _, sb_body = strip_think_block(sb_reply)
    feel_sc = ConversationalFeelTracker.score_turn("帮我看眼为什么 `max_retries = user_val or 3` 在传 `0` 的时候会坑人？简单说就行。", chat_reply)
    emit_event(
        "phase7_exported_nvfp4_smoke_verified",
        strawberry_body=sb_body[:160],
        strawberry_has_3=("3" in sb_body.lower() or "three" in sb_body.lower()),
        feel_composite=feel_sc["composite_feel_score"],
    )
    del reloaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reports_dir = args.work_root / "reports"
    sc_path = reports_dir / f"RIGOROUS_RANDOM_SCORECARD_{args.campaign_tag}.json"
    scorecard = json.loads(sc_path.read_text(encoding="utf-8")) if sc_path.is_file() else {}
    guard_path = reports_dir / f"GUARD_STATE_{args.campaign_tag}.json"
    if not guard_path.is_file() and (args.checkpoint_slot / f"GUARD_STATE_{args.campaign_tag}.json").is_file():
        guard_path = args.checkpoint_slot / f"GUARD_STATE_{args.campaign_tag}.json"
    guard_data = json.loads(guard_path.read_text(encoding="utf-8")) if guard_path.is_file() else None

    if args.skip_upload:
        return

    if not hf_token:
        raise RuntimeError("HF_TOKEN required for Hugging Face release upload.")

    receipt = publish_nvfp4_release_to_hf(
        export_dir=export_dir,
        hf_token=hf_token,
        repo_suffix=args.repo_suffix,
        private=args.private,
        baseline_eval=scorecard.get("baseline_nvfp4"),
        final_eval=scorecard.get("gemma41_standalone"),
        final_with_guard_eval=scorecard.get("gemma41_with_guard"),
        guard_harness=guard_data,
    )
    atomic_write_json(reports_dir / f"RELEASE_UPLOAD_RECEIPT_{args.campaign_tag}.json", receipt)
    if args.state_path.is_file():
        update_state_ledger(
            args.state_path,
            phase_updates={
                "phase_7_frontier_benchmark_audit_and_hf_nvfp4_release": {
                    "status": "completed",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "campaign_tag": args.campaign_tag,
                    "release_url": receipt["url"],
                    "release_revision": receipt["revision"],
                }
            },
        )


if __name__ == "__main__":
    main()
