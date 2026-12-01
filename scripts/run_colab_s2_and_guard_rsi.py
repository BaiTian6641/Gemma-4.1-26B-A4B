#!/usr/bin/env python3
"""All-HBM `96 GB RTX PRO 6000 Blackwell` (`G4` / `80 GB H100`) Stage-2 On-Policy `T=0.8` FTPO/ORPO
+ 4-Round Dynamic Google `GUARD RSI` Self-Distillation Runner (`v4_final`).

Key Guarantees:
1. Warm-starts directly from the verified `step 2,400` Stage-1 full 26B checkpoint (`slot_colab_v4_clean_s1` on local
   `/content/work/checkpoints/` SSD in ~8s, or pulled from `TassP0lar/Gemma-4.1-26B-A4B-NVFP4-ckpt-{a,b}`).
2. Uses a **dedicated Ping-Pong checkpoint pair** (`Gemma-4.1-26B-A4B-NVFP4-s2-{a,b}`) so `ckpt-b` (`step 2,400`
   Stage-1 Golden Checkpoint) remains 100% immutable forever!
3. Executes:
   - **Stage 2 (`cursor = 1`)**: On-policy `T=0.8` multi-rollouts (`160 prompts x 3 = 480 rollouts`) + `15%` unfrozen
     `~550M` Vision Tower multimodal alignment + `auto-antislop` FTPO/ORPO (`96` steps).
   - **Stages 3-6 (`cursor = 2..5`)**: 4 outer rounds of Dynamic Google `GUARD RSI` (`64` unseen verifiable tasks/round
     = `256` unique tasks, `M=6` `[iff <trigger>]` self-proposals, strict `regret.promoted`, `>= 150` SHA-256 verified
     trajectories + `25%` 2026 World Knowledge replay, `32` distillation steps/round at `10,240` context + final 16-step
     post-RSI FTPO/Neon-voice polish).
4. Bundles `STAGE2_REPORT_v4_final.json`, `GUARD_STATE_v4_final.json`, and `GUARD_VERIFIED_DISTILL_POOL.jsonl` directly
   into the verified Ping-Pong slot for immediate local Dual-Blackwell Gate-3 evaluation & public NVFP4 release!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
from huggingface_hub import HfApi, snapshot_download

from gemma41.common import atomic_write_json, emit_event, resolve_hf_token
from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
from gemma41.guard_rsi import GuardRSIEngine, HarnessState
from gemma41.intel_b50_coproc import ArcB50ClientBridge
from gemma41.rolling_shuffle import PingPongHFCheckpointManager
from run_campaign_stages import run_guard_rsi_outer_round, run_stage2_ftpo_aesthetic_and_neon_voice


def _sync_s2_pingpong(
    bundle: Any,
    *,
    slot_dir: Path,
    pingpong: PingPongHFCheckpointManager,
    subfolder: str,
    cursor_step: int,
    stage_name: str,
    metrics: dict[str, Any],
    extra_files: list[Path],
    upload_full: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    slot_dir.mkdir(parents=True, exist_ok=True)
    sizes = bundle.save_full_split_state(slot_dir, include_experts=True)
    for ef in extra_files:
        if ef.is_file():
            shutil.copy2(ef, slot_dir / ef.name)
    receipt = pingpong.upload_and_rotate(
        slot_dir,
        subfolder=subfolder,
        step=cursor_step,
        stage=stage_name,
        sampler_state={"cursor_step": cursor_step, "stage_name": stage_name},
        metrics=metrics,
        sizes=sizes,
        upload_full=upload_full,
        prune_old_live=True,
    )
    emit_event(
        "colab_s2_guard_checkpoint_synced",
        cursor_step=cursor_step,
        stage=stage_name,
        active_repo=receipt["active_repo"],
        uploaded_full_26b=receipt["uploaded_full_26b"],
        verified_files=receipt["verified_files"],
        sync_s=round(time.monotonic() - t0, 1),
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab G4 All-HBM Stage-2 FTPO/ORPO + 4-Round GUARD RSI Runner")
    ap.add_argument("--work-root", type=Path, default=Path("/content/work"))
    ap.add_argument("--warmstart-mode", type=str, default="stage1-full", choices=["stage1-full", "wise-ft-v4"])
    ap.add_argument("--source-s1-subfolder", type=str, default="colab_v4_clean_s1")
    ap.add_argument("--source-v4-subfolder", type=str, default="colab_v4_s2_guard_final")
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v4_s2_guard_final")
    ap.add_argument("--pingpong-prefix", type=str, default="Gemma-4.1-26B-A4B-NVFP4-s2")
    ap.add_argument("--s2-steps", type=int, default=96)
    ap.add_argument("--s2-rollout-prompts", type=int, default=160)
    ap.add_argument("--rsi-rounds", type=int, default=4)
    ap.add_argument("--rsi-tasks-per-round", type=int, default=64)
    ap.add_argument("--rsi-distill-steps", type=int, default=32)
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=False)
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required in environment.")
    api = HfApi(token=hf_token)
    hf_user = str(api.whoami()["name"])

    s1_pp = PingPongHFCheckpointManager(hf_user=hf_user, api=api)
    v4_pp = PingPongHFCheckpointManager(
        hf_user=hf_user,
        api=api,
        repo_a_suffix="Gemma-4.1-26B-A4B-NVFP4-s2-a",
        repo_b_suffix="Gemma-4.1-26B-A4B-NVFP4-s2-b",
        legacy_repo_suffix="Gemma-4.1-26B-A4B-NVFP4-s2-a",
    )
    pp_pfx = args.pingpong_prefix.strip("-")
    s2_pp = PingPongHFCheckpointManager(
        hf_user=hf_user,
        api=api,
        repo_a_suffix=f"{pp_pfx}-a",
        repo_b_suffix=f"{pp_pfx}-b",
        legacy_repo_suffix=f"{pp_pfx}-a",
    )

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    hbm_layers = 30 if vram_gib >= 65.0 else (18 if vram_gib >= 35.0 else 0)

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(
        base_dir,
        device="cuda:0",
        expert_lr=2.5e-6,
        nvfp4_qat=True,
        gradient_checkpointing=True,
        hbm_resident_layers=hbm_layers,
    )

    subf_s2 = args.ckpt_subfolder.strip("/")
    subf_s1 = args.source_s1_subfolder.strip("/")
    subf_v4 = args.source_v4_subfolder.strip("/")
    campaign_label = "v5_omni_rsi" if "v5" in subf_s2 else "v4_final"
    slot_s2 = args.work_root / "checkpoints" / f"slot_{subf_s2}"
    slot_s1 = args.work_root / "checkpoints" / f"slot_{subf_s1}"
    slot_v4 = args.work_root / "checkpoints" / f"slot_{subf_v4}"
    reports_dir = args.work_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    s2_report_path = reports_dir / f"STAGE2_REPORT_{campaign_label}.json"
    guard_state_path = reports_dir / f"GUARD_STATE_{campaign_label}.json"
    distill_pool_path = reports_dir / "GUARD_VERIFIED_DISTILL_POOL.jsonl"

    cursor_step = 0
    if not (slot_s2 / "COMMITTED.json").is_file():
        remote_s2 = s2_pp.find_latest_valid_remote(subf_s2, include_legacy_fallback=False)
        if remote_s2 is not None:
            emit_event("colab_s2_downloading_resumed_slot", repo=remote_s2["repo_id"], step=remote_s2["step"])
            dl_dir = Path(
                snapshot_download(
                    repo_id=remote_s2["repo_id"],
                    repo_type="model",
                    allow_patterns=[f"{subf_s2}/*"],
                    token=hf_token,
                )
            ) / subf_s2
            slot_s2.mkdir(parents=True, exist_ok=True)
            for fp in dl_dir.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, slot_s2 / fp.name)

    if (slot_s2 / "COMMITTED.json").is_file() and (slot_s2 / "active_backbone.safetensors").is_file():
        meta_s2 = json.loads((slot_s2 / "COMMITTED.json").read_text(encoding="utf-8"))
        cursor_step = int(meta_s2.get("step", 0))
        bundle.load_full_split_state(slot_s2)
        for fn, dst_p in (
            (s2_report_path.name, s2_report_path),
            (guard_state_path.name, guard_state_path),
            ("GUARD_VERIFIED_DISTILL_POOL.jsonl", distill_pool_path),
        ):
            if (slot_s2 / fn).is_file() and not dst_p.is_file():
                shutil.copy2(slot_s2 / fn, dst_p)
        emit_event("colab_s2_resumed_from_slot", cursor_step=cursor_step, slot=str(slot_s2))
    elif args.warmstart_mode == "wise-ft-v4":
        if not ((slot_v4 / "active_backbone.safetensors").is_file() and (slot_v4 / "routed_experts_master.safetensors").is_file()):
            remote_v4 = v4_pp.find_latest_valid_remote(subf_v4, include_legacy_fallback=False, require_full_26b=True)
            if remote_v4 is None:
                raise RuntimeError(f"Could not find v4_final full 26B checkpoint for subfolder={subf_v4!r}")
            emit_event("colab_v5_pulling_v4_anchor_from_hf", repo=remote_v4["repo_id"], step=remote_v4["step"])
            dl_v4 = Path(
                snapshot_download(
                    repo_id=remote_v4["repo_id"],
                    repo_type="model",
                    allow_patterns=[f"{subf_v4}/*"],
                    token=hf_token,
                )
            ) / subf_v4
            slot_v4.mkdir(parents=True, exist_ok=True)
            for fp in dl_v4.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, slot_v4 / fp.name)
        blended = bundle.blend_layerwise_wise_ft_from_slot(
            slot_v4,
            freeze_layers_below=6,
            mid_layer_cutoff=14,
            mid_alpha=0.25,
            deep_alpha=0.45,
            non_layer_alpha=0.35,
            embed_alpha=0.0,
        )
        emit_event("colab_v5_wise_ft_anchor_ready", slot=str(slot_v4), **blended)
        if shutil.disk_usage(args.work_root).free < int(90 * (1024**3)) and slot_v4.is_dir():
            shutil.rmtree(slot_v4, ignore_errors=True)
    else:
        if not ((slot_s1 / "active_backbone.safetensors").is_file() and (slot_s1 / "routed_experts_master.safetensors").is_file()):
            remote_s1 = s1_pp.find_latest_valid_remote(subf_s1, include_legacy_fallback=False, require_full_26b=True)
            if remote_s1 is None:
                raise RuntimeError(f"Could not find Stage-1 full 26B checkpoint for subfolder={subf_s1!r}")
            emit_event("colab_s2_pulling_stage1_from_hf", repo=remote_s1["repo_id"], step=remote_s1["step"])
            dl_s1 = Path(
                snapshot_download(
                    repo_id=remote_s1["repo_id"],
                    repo_type="model",
                    allow_patterns=[f"{subf_s1}/*"],
                    token=hf_token,
                )
            ) / subf_s1
            slot_s1.mkdir(parents=True, exist_ok=True)
            for fp in dl_s1.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, slot_s1 / fp.name)
        restored = bundle.load_full_split_state(slot_s1)
        emit_event("colab_s2_loaded_stage1_2400", slot=str(slot_s1), **restored)

    coproc = ArcB50ClientBridge()
    try:
        # --- STAGE 2: On-Policy `T=0.8` FTPO/ORPO + `15%` Unfrozen Vision Tower + Aesthetic RLRF ---
        if cursor_step < 1:
            emit_event("colab_stage2_start", steps=args.s2_steps, rollout_prompts=args.s2_rollout_prompts)
            s2_summary = run_stage2_ftpo_aesthetic_and_neon_voice(
                bundle,
                work_root=args.work_root,
                b50_bridge=coproc,
                steps=args.s2_steps,
                lr=2.5e-6,
                onpolicy_rollout_prompts=args.s2_rollout_prompts,
                rollouts_per_prompt=3,
                rollout_temperature=0.8,
                multimodal_ratio=0.15,
            )
            atomic_write_json(s2_report_path, s2_summary)
            _sync_s2_pingpong(
                bundle,
                slot_dir=slot_s2,
                pingpong=s2_pp,
                subfolder=subf_s2,
                cursor_step=1,
                stage_name="stage2_ftpo_done",
                metrics={k: v for k, v in s2_summary.items() if isinstance(v, (int, float, bool, str))},
                extra_files=[s2_report_path],
                upload_full=True,
            )
            cursor_step = 1
            # Once `slot_s2` has a full 26B copy on local SSD & HF `s2-{a,b}`, free local `slot_s1` (`34.5 GB`) if disk < 80 GiB!
            if shutil.disk_usage(args.work_root).free < int(80 * (1024**3)) and slot_s1.is_dir():
                shutil.rmtree(slot_s1, ignore_errors=True)

        # --- STAGES 3-6: 4 Outer Rounds of Dynamic Google `GUARD RSI` + Trajectory Distillation ---
        guard_engine = GuardRSIEngine(lambda_hurt=2.5, pin_windows_required=2)
        harness = HarnessState(version=0, active_rules={})
        domain_rule_map: dict[str, dict[str, str]] = {}
        rsi_round_summaries: list[dict[str, Any]] = []
        seen_rsi_task_ids: set[str] = set()
        verified_distill_ledger: list[dict[str, Any]] = []

        if guard_state_path.is_file():
            saved_g = json.loads(guard_state_path.read_text(encoding="utf-8"))
            harness = HarnessState(
                version=int(saved_g.get("version", 0)),
                active_rules=dict(saved_g.get("active_rules") or {}),
                pinned_rules=set(saved_g.get("pinned_rules") or []),
                consecutive_high_pass_windows=dict(saved_g.get("consecutive_high_pass_windows") or {}),
            )
            domain_rule_map = {k: dict(v) for k, v in (saved_g.get("domain_rule_map") or {}).items()}
            rsi_round_summaries = list(saved_g.get("rounds") or [])
            for prev_r in rsi_round_summaries:
                seen_rsi_task_ids.update(prev_r.get("evaluated_task_ids") or [])

        start_round = max(1, cursor_step)  # cursor_step=1 -> round 1; cursor_step=2 -> round 2 ...
        for r_idx in range(start_round, args.rsi_rounds + 1):
            round_cursor = 1 + r_idx
            if cursor_step >= round_cursor:
                continue
            round_lr = max(2.0e-6, 3.6e-6 - 3.0e-7 * (r_idx - 1))
            emit_event("colab_guard_rsi_round_start", round=r_idx, total_rounds=args.rsi_rounds, lr=round_lr)
            harness, domain_rule_map, r_summary = run_guard_rsi_outer_round(
                bundle,
                work_root=args.work_root,
                round_idx=r_idx,
                incumbent_harness=harness,
                domain_rule_map=domain_rule_map,
                guard_engine=guard_engine,
                b50_bridge=coproc,
                seen_task_ids=seen_rsi_task_ids,
                verified_distill_ledger=verified_distill_ledger,
                tasks_per_round=args.rsi_tasks_per_round,
                distill_steps=args.rsi_distill_steps,
                lr=round_lr,
            )
            rsi_round_summaries.append(r_summary)
            atomic_write_json(
                guard_state_path,
                {
                    "version": harness.version,
                    "active_rules": harness.active_rules,
                    "pinned_rules": sorted(harness.pinned_rules),
                    "consecutive_high_pass_windows": harness.consecutive_high_pass_windows,
                    "domain_rule_map": domain_rule_map,
                    "rounds": rsi_round_summaries,
                },
            )

            is_last = r_idx == args.rsi_rounds
            if is_last:
                emit_event("colab_post_rsi_ftpo_polish_start", steps=24)
                polish_res = run_stage2_ftpo_aesthetic_and_neon_voice(
                    bundle,
                    work_root=args.work_root,
                    b50_bridge=coproc,
                    steps=24,
                    lr=1.2e-6,
                    onpolicy_rollout_prompts=48,
                    multimodal_ratio=0.20,
                    partial_expert_freeze=True,
                )
                r_summary["post_rsi_polish"] = polish_res

            _sync_s2_pingpong(
                bundle,
                slot_dir=slot_s2,
                pingpong=s2_pp,
                subfolder=subf_s2,
                cursor_step=round_cursor,
                stage_name=f"{campaign_label}_complete" if is_last else f"guard_rsi_r{r_idx}",
                metrics={
                    "round": r_idx,
                    "distilled_trajectories": r_summary.get("distilled_trajectories", 0),
                    "live_omp_episodes_passed": r_summary.get("live_omp_episodes_passed", 0),
                    "distill_final_loss": r_summary.get("distill_final_loss"),
                    "active_rules_count": len(harness.active_rules),
                    "pinned_rules_count": len(harness.pinned_rules),
                },
                extra_files=[s2_report_path, guard_state_path, distill_pool_path],
                upload_full=(is_last or (r_idx % 2 == 0)),
            )
            cursor_step = round_cursor

        emit_event(
            "colab_s2_and_guard_rsi_complete",
            final_cursor=cursor_step,
            active_rules=len(harness.active_rules),
            pinned_rules=len(harness.pinned_rules),
            verified_distill_trajectories=len(verified_distill_ledger),
        )
    finally:
        coproc.close()


if __name__ == "__main__":
    main()
