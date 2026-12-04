#!/usr/bin/env python3
"""All-HBM `96 GB RTX PRO 6000 Blackwell` (`G4` / `80 GB H100`) Runner for `v6_inkling_loop_rsi`:
Tweaked Gemma 4 Zero-Shock Middle-Layer Loop (`L12..L23`, `42` effective layers, `~5.3B` active compute)
+ Blind Multi-File Git Repo & Container Multi-Turn Action-Commit SFT + 3-Round Looped On-Policy `GUARD RSI`.

Key Guarantees:
1. Warm-starts cleanly from immutable `v5_omni_rsi_complete` (`TassP0lar/Gemma-4.1-26B-A4B-NVFP4-v5-a`,
   subfolder `colab_v5_omni_rsi`, `step = 7`) while syncing exclusively to dedicated `v6` Ping-Pong repos
   (`TassP0lar/Gemma-4.1-26B-A4B-NVFP4-v6-{a,b}`, subfolder `colab_v6_inkling_loop`) so `ckpt-b`, `s2-a`,
   and `v5-a` remain 100% untouched forever!
2. Installs `TweakedGemma4MiddleLoopController` (`L12..L23`, `alpha_gate = 0.0` in exact FP32 -> `0.0` loss shock
   at Step 0, `loop_adapter_lr = 1.8e-3` AdamW) while keeping `embed_tokens` + `L0..L5` frozen and updating
   `Top-32/128` active specialist experts on `L6..L29`.
3. Stage 1 (`cursor_step = 1`): `140` packed `12,288`-context steps (`grad_accum = 2`) over live-verified blind
   multi-file git repo episodes (with `pytest` self-repair), blind stateful container troubleshooting episodes,
   `iverilog`-verified `TopModule` SystemVerilog-2012 designs, disjoint BPE spelling, `30%` 2026 omni-domain
   shard replay, and `15%` unfrozen `~550M` Vision Tower wireframe `PIL.Image` -> `OKLCH` UI-to-Code ORPO.
4. Stage 2 (`cursor_step = 2..4`): `3` outer rounds of Live On-Policy Looped Multi-File Repo + Container Rollouts
   (`16` unseen live sandboxes/round) + Dynamic `GUARD RSI` (`48` unseen 7-domain tasks/round, `36` specialist
   context-distillation steps/round) + `20`-step Neighbor-Friend & Multimodal Wireframe FTPO/ORPO polish.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import torch
from torch.nn import functional as F
from huggingface_hub import HfApi, snapshot_download

from gemma41.apollo_optimizer import ApolloMergedOptimizer, build_gemma4_apollo_param_groups
from gemma41.common import atomic_write_json, emit_event, resolve_hf_token
from gemma41.corpus_builder import encode_multiturn_record
from gemma41.frontier_eval import generate_gemma4_reply
from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4
from gemma41.guard_rsi import GuardRSIEngine, HarnessState
from gemma41.inkling_loop_rsi import (
    build_blind_multifile_repo_task,
    build_multimodal_wireframe_ui_pair,
    build_v6_verified_action_commit_corpus,
    run_live_container_troubleshoot_episode,
    run_live_multifile_repo_episode,
)
from gemma41.intel_b50_coproc import ArcB50ClientBridge
from gemma41.rolling_shuffle import (
    PingPongHFCheckpointManager,
    WindowedSampleMixer,
    interleave_macrobatch_anti_burst,
    pack_tokenized_samples_mask_isolated,
)
from gemma41.turbo_engine import (
    build_turbo_packed_attention_mapping,
    enable_selective_gemma4_checkpointing,
)
from run_campaign_stages import (
    _chunked_softcapped_seq_logprob,
    _load_shard_rows,
    compute_chunked_gemma4_lm_loss,
    run_guard_rsi_outer_round,
    run_stage2_ftpo_aesthetic_and_neon_voice,
)


def _sync_v6_pingpong(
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
    loop_telem = (
        bundle.middle_loop_ctrl.adapter.gate_telemetry()
        if getattr(bundle, "middle_loop_ctrl", None) is not None
        else {}
    )
    merged_metrics = {**metrics, **{f"loop_{k}": v for k, v in loop_telem.items()}}
    receipt = pingpong.upload_and_rotate(
        slot_dir,
        subfolder=subfolder,
        step=cursor_step,
        stage=stage_name,
        sampler_state={"cursor_step": cursor_step, "stage_name": stage_name},
        metrics=merged_metrics,
        sizes=sizes,
        upload_full=upload_full,
        prune_old_live=True,
    )
    emit_event(
        "colab_v6_inkling_loop_checkpoint_synced",
        cursor_step=cursor_step,
        stage=stage_name,
        active_repo=receipt["active_repo"],
        uploaded_full_26b=receipt["uploaded_full_26b"],
        verified_files=receipt["verified_files"],
        sync_s=round(time.monotonic() - t0, 1),
        **loop_telem,
    )
    return receipt


def run_v6_stage1_loop_and_action_commit(
    bundle: Any,
    *,
    work_root: Path,
    steps: int = 140,
    max_seq_len: int = 12288,
    grad_accum: int = 2,
    lr: float = 3.2e-6,
    loop_adapter_lr: float = 1.8e-3,
    multimodal_every: int = 6,
) -> dict[str, Any]:
    """Train `L12..L23` middle-layer recurrence + `L6..L29` `Top-32/128` specialists on packed multi-turn
    repo/container action-commit trajectories, `30%` omni-domain shard replay, and `~16%` Vision wireframe UI-to-Code ORPO.
    """
    dev = bundle.primary_device
    bundle.release_gpu_nvfp4_eval_cache()

    emit_event("v6_stage1_building_verified_corpus_start")
    action_pool = build_v6_verified_action_commit_corpus(
        repo_count=48,
        container_count=36,
        rtl_count=24,
        voice_bpe_count=24,
        seed=41026,
    )
    emit_event("v6_stage1_building_verified_corpus_done", verified_records=len(action_pool))

    replay_pool: list[dict[str, Any]] = []
    shards_dir = work_root / "rolling_shards"
    cat_path = shards_dir / "CATALOG.json"
    if cat_path.is_file():
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        mixer = WindowedSampleMixer(catalog, seed=46001, epoch=1, window_shards=6)
        meta_rows = mixer.issue("v6_s1_replay", count=min(220, mixer.remaining()))
        shard_lookup = _load_shard_rows(shards_dir, mixer.current_window_shards())
        for m in meta_rows:
            r = shard_lookup.get((m["shard_id"], int(m["row_index"])))
            if r is not None:
                replay_pool.append(r)

    proc = getattr(bundle, "processor", None)
    dev_vram_gib = (
        torch.cuda.get_device_properties(dev).total_memory / (1024**3)
        if (dev.type == "cuda" and torch.cuda.is_available())
        else 0.0
    )
    moved_vision = bundle.set_vision_tower_mode(device=dev, trainable=(proc is not None))
    bundle.model.train()
    if dev_vram_gib >= 65.0:
        enable_selective_gemma4_checkpointing(bundle.model, uncheckpointed_sliding_layers=8)
    bundle.set_expert_lr(lr)
    unfreeze_info = bundle.configure_partial_expert_unfreeze(
        freeze_layers_below=6,
        mid_layer_cutoff=14,
        mid_lr_mult=0.75,
        deep_lr_mult=1.20,
        top_m_experts_per_layer=32,
    )

    groups = build_gemma4_apollo_param_groups(
        bundle.model.named_parameters(),
        backbone_lr=lr * 0.75,
        router_lr=lr * 0.25,
        vision_lr=lr * 1.4,
        loop_adapter_lr=loop_adapter_lr,
        rank=64,
        freeze_text_layers_below=6,
        freeze_embeddings=True,
        mid_layer_cutoff=14,
        mid_lr_mult=0.75,
        deep_lr_mult=1.20,
    )
    opt = ApolloMergedOptimizer(groups, seed=46026)

    rng = random.Random(46026)
    a_cursor = 0
    r_cursor = 0
    losses: list[float] = []
    mm_orpo_losses: list[float] = []
    mm_steps_run = 0
    sw_cfg = int(getattr(bundle.model.config.text_config, "sliding_window", 1024) or 1024)
    pad_id = bundle.tokenizer.pad_token_id or 0
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        t_s = time.monotonic()
        opt.zero_grad(set_to_none=True)
        bundle.zero_routed_expert_grads()

        do_mm = (proc is not None) and (moved_vision > 0) and (multimodal_every > 0) and (step % multimodal_every == 0)
        if do_mm:
            mm_ex = build_multimodal_wireframe_ui_pair(step, seed=46026)
            u_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mm_ex["prompt"]}]}]
            p_msgs = u_msgs + [{"role": "assistant", "content": [{"type": "text", "text": mm_ex["chosen"]}]}]
            n_msgs = u_msgs + [{"role": "assistant", "content": [{"type": "text", "text": mm_ex["rejected"]}]}]
            u_txt = proc.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=True)
            p_txt = proc.apply_chat_template(p_msgs, tokenize=False, add_generation_prompt=False)
            n_txt = proc.apply_chat_template(n_msgs, tokenize=False, add_generation_prompt=False)

            u_enc = proc(text=u_txt, images=[mm_ex["image"]], return_tensors="pt")
            p_enc = proc(text=p_txt, images=[mm_ex["image"]], return_tensors="pt")
            n_enc = proc(text=n_txt, images=[mm_ex["image"]], return_tensors="pt")
            u_len = int(u_enc["input_ids"].shape[1])

            p_ids = p_enc["input_ids"].to(dev)
            n_ids = n_enc["input_ids"].to(dev)
            p_lbl = p_ids.clone()
            p_lbl[:, : min(u_len, p_lbl.shape[1])] = -100
            n_lbl = n_ids.clone()
            n_lbl[:, : min(u_len, n_lbl.shape[1])] = -100

            extra_p = {
                k: (v.to(device=dev, dtype=torch.bfloat16) if (v.is_floating_point() and dev.type == "cuda") else v.to(dev))
                for k, v in p_enc.items()
                if k not in ("input_ids", "attention_mask") and hasattr(v, "to")
            }
            extra_n = {
                k: (v.to(device=dev, dtype=torch.bfloat16) if (v.is_floating_point() and dev.type == "cuda") else v.to(dev))
                for k, v in n_enc.items()
                if k not in ("input_ids", "attention_mask") and hasattr(v, "to")
            }
            with torch.no_grad():
                lp_neg_det, _, _ = _chunked_softcapped_seq_logprob(
                    bundle.model, n_ids, n_enc["attention_mask"].to(dev), n_lbl, extra_forward_kwargs=extra_n, chunk_size=128
                )
            lp_pos, sft_nll, _ = _chunked_softcapped_seq_logprob(
                bundle.model, p_ids, p_enc["attention_mask"].to(dev), p_lbl, extra_forward_kwargs=extra_p, chunk_size=128
            )
            u_leaf = lp_pos.detach().clone().requires_grad_(True)
            v_leaf = lp_neg_det.detach().clone().requires_grad_(True)
            u_c = u_leaf.clamp(max=-1e-6)
            v_c = v_leaf.clamp(max=-1e-6)
            lo_leaf = (u_c - torch.log1p(-torch.exp(u_c))) - (v_c - torch.log1p(-torch.exp(v_c)))
            pref_term = 0.25 * (-F.logsigmoid(lo_leaf).mean())
            pref_term.backward()
            w_pos = u_leaf.grad.detach()
            w_neg = v_leaf.grad.detach()
            step_loss = float((sft_nll.detach() + pref_term.detach()).item())

            (sft_nll + (lp_pos * w_pos).sum()).backward()
            del lp_pos, sft_nll

            lp_neg, _, _ = _chunked_softcapped_seq_logprob(
                bundle.model, n_ids, n_enc["attention_mask"].to(dev), n_lbl, extra_forward_kwargs=extra_n, chunk_size=128
            )
            ((lp_neg * w_neg).sum()).backward()
            mm_orpo_losses.append(round(step_loss, 5))
            mm_steps_run += 1
            del lp_neg, lp_neg_det, u_leaf, v_leaf, pref_term, p_ids, n_ids, p_lbl, n_lbl, extra_p, extra_n
        else:
            if a_cursor > 0 and a_cursor % len(action_pool) == 0:
                rng.shuffle(action_pool)
            tok_pool: list[dict[str, Any]] = []
            for pull_i in range(grad_accum * 6):
                use_rep = bool(replay_pool) and (pull_i % 4 == 3)
                if use_rep:
                    rec = replay_pool[r_cursor % len(replay_pool)]
                    r_cursor += 1
                else:
                    rec = action_pool[a_cursor % len(action_pool)]
                    a_cursor += 1
                enc = encode_multiturn_record(bundle.tokenizer, rec, max_len=max_seq_len)
                if sum(1 for x in enc["labels"] if x != -100) >= 8:
                    tok_pool.append(
                        {
                            "sample_id": rec.get("sample_id", f"s_{step}_{pull_i}"),
                            "domain": rec.get("domain", "terminal_swe"),
                            "input_ids": enc["input_ids"],
                            "labels": enc["labels"],
                        }
                    )
            packed = pack_tokenized_samples_mask_isolated(
                tok_pool,
                max_seq_len=max_seq_len,
                pad_token_id=pad_id,
                seed=46026,
                pool_idx=step,
            )
            interleaved = interleave_macrobatch_anti_burst(packed, grad_accum=grad_accum)[:grad_accum]
            step_loss = 0.0
            for b in interleaved:
                cur_ids = b["input_ids"]
                cur_lbl = b["labels"]
                cur_pos = b["position_ids"]
                cur_seg = b["segment_ids"]
                rungs = [len(cur_ids)] + [r for r in (10240, 8192, 6144, 4096, 2048) if r < len(cur_ids)]
                for r_i, try_len in enumerate(rungs):
                    inp = lbl = pos = attn = raw_l = None
                    try:
                        inp = torch.tensor([cur_ids[:try_len]], dtype=torch.long, device=dev)
                        lbl = torch.tensor([cur_lbl[:try_len]], dtype=torch.long, device=dev)
                        pos = torch.tensor([cur_pos[:try_len]], dtype=torch.long, device=dev)
                        if not (lbl != -100).any():
                            del inp, lbl, pos
                            break
                        attn = build_turbo_packed_attention_mapping(cur_seg[:try_len], sliding_window=sw_cfg, device=dev)
                        raw_l = compute_chunked_gemma4_lm_loss(
                            bundle.model, input_ids=inp, attention_mask=attn, labels=lbl, position_ids=pos
                        )
                        scaled_l = raw_l / max(1, len(interleaved))
                        scaled_l.backward()
                        step_loss += float(raw_l.detach().item()) / max(1, len(interleaved))
                        del raw_l, scaled_l, inp, lbl, pos, attn
                        break
                    except torch.cuda.OutOfMemoryError:
                        raw_l = inp = lbl = pos = attn = None
                        if bundle.prefetcher is not None:
                            bundle.prefetcher.synchronize_and_invalidate()
                        gc.collect()
                        torch.cuda.empty_cache()
                        emit_event("v6_stage1_context_stepdown", step=step, failed_len=try_len)
                        if r_i + 1 >= len(rungs):
                            raise

        exp_sq = bundle.pending_expert_grad_sq_norm()
        diag = opt.step(max_grad_norm=0.8, extra_grad_sq_norm=exp_sq)
        updated_exp = bundle.step_all_routed_experts(grad_scale=diag.clip_coef, compute_device=dev)
        losses.append(round(step_loss, 5))

        if step in (1, 2, 5) or step % 10 == 0 or step == steps:
            telem = bundle.middle_loop_ctrl.adapter.gate_telemetry() if bundle.middle_loop_ctrl is not None else {}
            vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2) if dev.type == "cuda" else 0.0
            emit_event(
                "v6_stage1_loop_step",
                step=step,
                target=steps,
                is_multimodal=do_mm,
                loss=round(step_loss, 4),
                grad_norm=round(diag.grad_norm, 4),
                updated_experts=updated_exp,
                peak_vram_gb=vram_gb,
                step_s=round(time.monotonic() - t_s, 2),
                elapsed_s=round(time.monotonic() - t0, 1),
                **telem,
            )

    opt.zero_grad(set_to_none=True)
    bundle.model.zero_grad(set_to_none=True)
    bundle.set_vision_tower_mode(device="cpu", trainable=False)
    bundle.reset_full_expert_unfreeze()
    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    telem_end = bundle.middle_loop_ctrl.adapter.gate_telemetry() if bundle.middle_loop_ctrl is not None else {}
    return {
        "steps": steps,
        "max_seq_len": max_seq_len,
        "grad_accum": grad_accum,
        "verified_action_records": len(action_pool),
        "multimodal_wireframe_steps": mm_steps_run,
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "mm_orpo_loss_end": mm_orpo_losses[-1] if mm_orpo_losses else None,
        "partial_expert_unfreeze": unfreeze_info,
        "loop_gate_telemetry": telem_end,
    }


def _collect_live_looped_repo_and_container_episodes(
    bundle: Any,
    *,
    round_idx: int,
    repo_episodes: int = 8,
    container_episodes: int = 8,
    candidates_per_task: int = 2,
    seen_shas: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run live on-policy looped (`42`-layer) multi-turn rollouts on unseen blind multi-file git repos
    and blind container troubleshooting workspaces, keeping strictly sandbox-passing trajectories.
    """
    bundle.set_vision_tower_mode(device="cpu", trainable=False)
    bundle.enable_gpu_nvfp4_eval_cache()
    bundle.model.eval()

    won_records: list[dict[str, Any]] = []
    repo_passed = 0
    cont_passed = 0
    base_idx = 200 + round_idx * 64

    is_large_gpu = bool(
        torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) >= 65.0
    )

    def _make_gen(temp: float):
        def _gen(prompt: str) -> str:
            return generate_gemma4_reply(
                bundle,
                prompt,
                enable_thinking=True,
                max_new_tokens=768,
                guaranteed_answer_tokens=384,
                temperature=temp,
                offload_kv_to_ddr5=(not is_large_gpu),
            )

        return _gen

    for i in range(repo_episodes):
        task = build_blind_multifile_repo_task(base_idx + i, seed=46026 + round_idx * 97)
        for k_i in range(candidates_per_task):
            temp = 0.25 if k_i == 0 else 0.70
            ep = run_live_multifile_repo_episode(task, _make_gen(temp), max_turns=6)
            if ep["passed"] and ep["sha256"] not in seen_shas:
                seen_shas.add(ep["sha256"])
                repo_passed += 1
                won_records.append(
                    {
                        "sample_id": f"v6_live_repo_r{round_idx}_{task['id']}_k{k_i}",
                        "domain": "terminal_swe",
                        "messages": ep["messages"],
                        "sha256": ep["sha256"],
                    }
                )
                break

    for j in range(container_episodes):
        t_id_idx = base_idx + j
        for k_i in range(candidates_per_task):
            temp = 0.25 if k_i == 0 else 0.70
            ep = run_live_container_troubleshoot_episode(
                t_id_idx, _make_gen(temp), seed=46026 + round_idx * 131, max_turns=5
            )
            if ep["passed"] and ep["sha256"] not in seen_shas:
                seen_shas.add(ep["sha256"])
                cont_passed += 1
                won_records.append(
                    {
                        "sample_id": f"v6_live_cont_r{round_idx}_{ep['id']}_k{k_i}",
                        "domain": "terminal_cli",
                        "messages": ep["messages"],
                        "sha256": ep["sha256"],
                    }
                )
                break

    stats = {
        "live_multifile_repo_passed": repo_passed,
        "live_multifile_repo_total": repo_episodes,
        "live_container_passed": cont_passed,
        "live_container_total": container_episodes,
    }
    emit_event("v6_live_looped_episodes_done", round=round_idx, **stats)
    return won_records, stats


def _collect_v61_interdisciplinary_live_episodes(
    bundle: Any,
    *,
    round_idx: int,
    seen_shas: set[str],
    allow_live_web: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect verified `v6.1` interdisciplinary on-policy trajectories on G4:
    1. Web Research & Disinformation-Verification RSI (live + adversarial `BenchmarkContaminationFirewall`),
    2. UW-Madison `ESL 118` + `InterEGR 397` Two-Turn Instructor Redline RSI + `InterEGRSupervisoryGovernor`,
    3. First-Principles Multimodal Chip Layout RSI (`TorchPlaceSurrogate` + `DeterministicOpenRoadSandbox`).
    """
    import hashlib

    from gemma41.chip_arch_accelerator_rsi import (
        ParametricChipArchTaskGenerator,
        verify_chip_arch_task,
    )
    from gemma41.chip_layout_multimodal_rsi import (
        LayoutDiagnosticCanvasRenderer,
        ParametricChipLayoutTaskGenerator,
        TorchPlaceSurrogate,
        verify_chip_layout_task,
    )
    from gemma41.uw_comm_ethics_rsi import (
        InterEGRRedlineJudge,
        InterEGRSupervisoryGovernor,
        UWCommEthicsTaskSynthesizer,
        run_two_turn_redline_revision_loop,
    )
    from gemma41.web_research_rsi import (
        LiveWebSearchTool,
        WebDisinformationTaskSynthesizer,
        WebResearchAgentLoop,
        compute_web_research_reward,
        verify_web_research_trajectory,
    )

    is_large_gpu = bool(
        torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) >= 65.0
    )
    bundle.set_vision_tower_mode(device=bundle.primary_device if is_large_gpu else "cpu", trainable=False)
    bundle.enable_gpu_nvfp4_eval_cache()
    bundle.model.eval()

    won_records: list[dict[str, Any]] = []
    governor = InterEGRSupervisoryGovernor()
    surr = TorchPlaceSurrogate(device=bundle.primary_device, grid_size=64)
    renderer = LayoutDiagnosticCanvasRenderer()

    def _gen_chat(
        messages: list[dict[str, str]],
        temp: float = 0.25,
        max_tok: int = 512,
        image: Any = None,
    ) -> str:
        sys_parts = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "system"]
        convo_parts: list[str] = []
        non_sys = [m for m in messages if m.get("role") != "system"]
        if len(non_sys) == 1:
            prompt_str = str(non_sys[0].get("content", ""))
        else:
            for m in non_sys:
                role = str(m.get("role", "user")).upper()
                convo_parts.append(f"[{role}]\n{str(m.get('content', ''))}")
            prompt_str = "\n\n".join(convo_parts)
        return generate_gemma4_reply(
            bundle,
            prompt_str,
            image=image,
            system_harness="\n\n".join(p for p in sys_parts if p),
            enable_thinking=True,
            max_new_tokens=max_tok,
            guaranteed_answer_tokens=256,
            temperature=temp,
            offload_kv_to_ddr5=(not is_large_gpu),
        )

    # 1. Web Research & Disinformation-Verification RSI (3 adversarial modes + 1 live web research check)
    web_gen = WebDisinformationTaskSynthesizer(seed=46026 + round_idx * 17)
    web_tasks = web_gen.synthesize_suite(count=5)[:3]
    web_passed = 0
    for wt in web_tasks:
        wtool = LiveWebSearchTool(corpus=wt.corpus, allow_live_network=False)
        wloop = WebResearchAgentLoop(wtool, max_turns=4)
        traj = wloop.run(wt.prompt, lambda msgs: _gen_chat(msgs, temp=0.2, max_tok=448), task_id=wt.task_id)
        rep = verify_web_research_trajectory(wt, traj)
        rew = compute_web_research_reward(rep)
        if rep.passed and rew >= 0.70:
            gov_reply, gov_rec = governor.govern_record(
                record_id=wt.task_id,
                user_prompt=wt.prompt,
                raw_response=traj.final_response,
                source_origin="gemma41_native",
            )
            if gov_rec.admitted_to_distill_ledger:
                sha = hashlib.sha256(f"{wt.prompt}\n{gov_reply}".encode("utf-8")).hexdigest()
                if sha not in seen_shas:
                    seen_shas.add(sha)
                    web_passed += 1
                    won_records.append(
                        {
                            "sample_id": f"v61_web_r{round_idx}_{wt.task_id}",
                            "domain": "web_research_verification",
                            "messages": [
                                {"role": "user", "content": wt.prompt},
                                {"role": "assistant", "content": gov_reply},
                            ],
                            "sha256": sha,
                        }
                    )

    # Optional live-web probe (verifying real network retrieval through BenchmarkContaminationFirewall)
    live_web_ok = False
    if allow_live_web:
        try:
            live_tool = LiveWebSearchTool(allow_live_network=True, read_timeout_sec=8.0)
            live_prompt = (
                "Use `web_search` and `web_fetch` to verify current OpenROAD `global_placement` density and "
                "routability flags from official OpenROAD documentation. Cite only fetched URLs."
            )
            live_loop = WebResearchAgentLoop(live_tool, max_turns=3)
            live_traj = live_loop.run(
                live_prompt, lambda msgs: _gen_chat(msgs, temp=0.2, max_tok=448), task_id=f"live_web_r{round_idx}"
            )
            fetched_urls = live_tool.ledger.fetched_url_set()
            if fetched_urls and any(u in live_traj.final_response for u in fetched_urls):
                gov_live, gov_rec = governor.govern_record(
                    record_id=f"live_web_r{round_idx}",
                    user_prompt=live_prompt,
                    raw_response=live_traj.final_response,
                    source_origin="gemma41_native",
                )
                if gov_rec.admitted_to_distill_ledger:
                    sha = hashlib.sha256(f"{live_prompt}\n{gov_live}".encode("utf-8")).hexdigest()
                    if sha not in seen_shas:
                        seen_shas.add(sha)
                        live_web_ok = True
                        won_records.append(
                            {
                                "sample_id": f"v61_live_web_r{round_idx}",
                                "domain": "web_research_verification",
                                "messages": [
                                    {"role": "user", "content": live_prompt},
                                    {"role": "assistant", "content": gov_live},
                                ],
                                "sha256": sha,
                            }
                        )
        except Exception as exc:
            emit_event("v61_live_web_probe_skipped", round=round_idx, error=f"{type(exc).__name__}: {exc}")

    # 2. UW-Madison ESL 118 + InterEGR 397 Two-Turn Instructor Redline RSI (3 tasks/round)
    uw_gen = UWCommEthicsTaskSynthesizer(seed=46026 + round_idx * 31)
    uw_tasks = uw_gen.generate_suite(n_per_kind=1)[:3]
    uw_passed = 0
    for ut in uw_tasks:
        try:
            res_loop = run_two_turn_redline_revision_loop(
                task=ut,
                draft_fn=lambda p: _gen_chat([{"role": "user", "content": p}], temp=0.25, max_tok=576),
                revise_fn=lambda p: _gen_chat([{"role": "user", "content": p}], temp=0.20, max_tok=576),
            )
            final_reply = str(res_loop.get("turn2_revision") or res_loop.get("turn1_draft") or "")
            if res_loop.get("final_passed") and final_reply:
                sha = hashlib.sha256(f"{ut.get('prompt', '')}\n{final_reply}".encode("utf-8")).hexdigest()
                if sha not in seen_shas:
                    seen_shas.add(sha)
                    uw_passed += 1
                    won_records.append(
                        {
                            "sample_id": f"v61_uw_r{round_idx}_{ut.get('id', 'uw')}",
                            "domain": "uw_comm_ethics",
                            "messages": [
                                {"role": "user", "content": str(ut.get("prompt", ""))},
                                {"role": "assistant", "content": final_reply},
                            ],
                            "sha256": sha,
                        }
                    )
        except Exception as exc:
            emit_event("v61_uw_task_error", round=round_idx, task_id=str(ut.get("id", "uw")), error=f"{type(exc).__name__}: {exc}")

    # 3. First-Principles Chip Layout + Cross-Domain Isomorphism RSI (2 tasks/round)
    chip_gen = ParametricChipLayoutTaskGenerator(seed=46026 + round_idx * 53)
    chip_tasks = chip_gen.generate_all_circuit_families(variants_per_family=1)[:2]
    chip_passed = 0
    for ct in chip_tasks:
        try:
            snap, fields = surr.evaluate_single_detailed(ct["netlist_hypergraph"], ct["baseline_floorplan"])
            canvas_state = {**ct["baseline_floorplan"], **fields, "pdk": ct.get("pdk", "sky130hd")}
            quad_img = renderer.render_quad_panel(canvas_state, snap)
            reply = _gen_chat(
                [{"role": "user", "content": str(ct["prompt"])}],
                temp=0.25,
                max_tok=576,
                image=quad_img if is_large_gpu else None,
            )
            vres = verify_chip_layout_task(ct, reply)
            if vres.get("passed"):
                gov_chip, gov_rec = governor.govern_record(
                    record_id=str(ct.get("id", "chip")),
                    user_prompt=str(ct["prompt"]),
                    raw_response=reply,
                    source_origin="gemma41_native",
                )
                if gov_rec.admitted_to_distill_ledger:
                    sha = hashlib.sha256(f"{ct['prompt']}\n{gov_chip}".encode("utf-8")).hexdigest()
                    if sha not in seen_shas:
                        seen_shas.add(sha)
                        chip_passed += 1
                        won_records.append(
                            {
                                "sample_id": f"v61_chip_r{round_idx}_{ct.get('id', 'chip')}",
                                "domain": "chip_layout_physical",
                                "messages": [
                                    {"role": "user", "content": str(ct["prompt"])},
                                    {"role": "assistant", "content": gov_chip},
                                ],
                                "sha256": sha,
                            }
                        )
        except Exception as exc:
            emit_event("v61_chip_task_error", round=round_idx, task_id=str(ct.get("id", "chip")), error=f"{type(exc).__name__}: {exc}")

    # 4. First-Principles Processor & AI Accelerator Architecture RSI (2 rotating tasks/round across A1..A7)
    arch_gen = ParametricChipArchTaskGenerator(seed=46026 + round_idx * 71)
    all_arch_tasks = arch_gen.generate_all_families(variants_per_family=1)
    arch_offset = ((round_idx - 1) * 2) % len(all_arch_tasks)
    arch_tasks = [all_arch_tasks[(arch_offset + i) % len(all_arch_tasks)] for i in range(2)]
    arch_passed = 0
    for at in arch_tasks:
        try:
            arch_img = arch_gen.render_task_canvas(at)
            reply_a = _gen_chat(
                [{"role": "user", "content": str(at["prompt"])}],
                temp=0.25,
                max_tok=640,
                image=arch_img if is_large_gpu else None,
            )
            vres_a = verify_chip_arch_task(at, reply_a)
            if vres_a.get("passed"):
                gov_arch, gov_rec_a = governor.govern_record(
                    record_id=str(at.get("id", "arch")),
                    user_prompt=str(at["prompt"]),
                    raw_response=reply_a,
                    source_origin="gemma41_native",
                )
                if gov_rec_a.admitted_to_distill_ledger:
                    sha = hashlib.sha256(f"{at['prompt']}\n{gov_arch}".encode("utf-8")).hexdigest()
                    if sha not in seen_shas:
                        seen_shas.add(sha)
                        arch_passed += 1
                        won_records.append(
                            {
                                "sample_id": f"v61_arch_r{round_idx}_{at.get('id', 'arch')}",
                                "domain": "chip_arch_accelerator",
                                "messages": [
                                    {"role": "user", "content": str(at["prompt"])},
                                    {"role": "assistant", "content": gov_arch},
                                ],
                                "sha256": sha,
                            }
                        )
        except Exception as exc:
            emit_event("v61_arch_task_error", round=round_idx, task_id=str(at.get("id", "arch")), error=f"{type(exc).__name__}: {exc}")

    stats = {
        "v61_web_disinfo_passed": web_passed,
        "v61_web_disinfo_total": len(web_tasks),
        "v61_live_web_grounded": int(live_web_ok),
        "v61_uw_redline_passed": uw_passed,
        "v61_uw_redline_total": len(uw_tasks),
        "v61_chip_layout_passed": chip_passed,
        "v61_chip_layout_total": len(chip_tasks),
        "v61_chip_arch_passed": arch_passed,
        "v61_chip_arch_total": len(arch_tasks),
    }
    emit_event("v61_interdisciplinary_live_episodes_done", round=round_idx, **stats)
    return won_records, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab G4 v6 Inkling-Loop (L12..L23) + Blind Repo/Container Multi-Turn RSI Runner")
    ap.add_argument("--work-root", type=Path, default=Path("/content/work"))
    ap.add_argument("--source-v5-subfolder", type=str, default="colab_v5_omni_rsi")
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v6_inkling_loop")
    ap.add_argument("--pingpong-prefix", type=str, default="Gemma-4.1-26B-A4B-NVFP4-v6")
    ap.add_argument("--loop-start", type=int, default=12)
    ap.add_argument("--loop-end", type=int, default=23)
    ap.add_argument("--s1-loop-steps", type=int, default=140)
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--rsi-rounds", type=int, default=3)
    ap.add_argument("--rsi-tasks-per-round", type=int, default=48)
    ap.add_argument("--rsi-distill-steps", type=int, default=36)
    ap.add_argument("--polish-steps", type=int, default=20)
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=False)
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required in environment.")
    api = HfApi(token=hf_token)
    hf_user = str(api.whoami()["name"])

    v5_pp = PingPongHFCheckpointManager(
        hf_user=hf_user,
        api=api,
        repo_a_suffix="Gemma-4.1-26B-A4B-NVFP4-v5-a",
        repo_b_suffix="Gemma-4.1-26B-A4B-NVFP4-v5-b",
        legacy_repo_suffix="Gemma-4.1-26B-A4B-NVFP4-v5-a",
    )
    pp_pfx = args.pingpong_prefix.strip("-")
    v6_pp = PingPongHFCheckpointManager(
        hf_user=hf_user,
        api=api,
        repo_a_suffix=f"{pp_pfx}-a",
        repo_b_suffix=f"{pp_pfx}-b",
        legacy_repo_suffix=f"{pp_pfx}-a",
    )

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if vram_gib >= 65.0:
        hbm_layers = 30
    elif vram_gib >= 35.0:
        hbm_layers = 18
    elif num_gpus >= 2:
        # Dual-Blackwell (`24 GB RTX PRO 4000` + `16 GB RTX 5070 Ti`): pin 9 expert banks onto `cuda:1`
        # while keeping `0` expert banks on `cuda:0` so `cuda:0` has >8.5 GiB headroom for 42-layer loop + Vision!
        hbm_layers = 9
    else:
        hbm_layers = 0

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(
        base_dir,
        device="cuda:0",
        expert_lr=3.0e-6,
        nvfp4_qat=True,
        gradient_checkpointing=True,
        hbm_resident_layers=hbm_layers,
    )

    subf_v6 = args.ckpt_subfolder.strip("/")
    subf_v5 = args.source_v5_subfolder.strip("/")
    slot_v6 = args.work_root / "checkpoints" / f"slot_{subf_v6}"
    slot_v5 = args.work_root / "checkpoints" / f"slot_{subf_v5}"
    reports_dir = args.work_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    s1_loop_report_path = reports_dir / "STAGE1_LOOP_REPORT_v6_inkling_loop.json"
    guard_state_path = reports_dir / "GUARD_STATE_v6_inkling_loop.json"
    distill_pool_path = reports_dir / "GUARD_VERIFIED_DISTILL_POOL.jsonl"

    cursor_step = 0
    if not (slot_v6 / "COMMITTED.json").is_file():
        remote_v6 = v6_pp.find_latest_valid_remote(subf_v6, include_legacy_fallback=False, require_full_26b=True)
        if remote_v6 is not None:
            emit_event("colab_v6_downloading_resumed_slot", repo=remote_v6["repo_id"], step=remote_v6["step"])
            dl_dir = Path(
                snapshot_download(
                    repo_id=remote_v6["repo_id"],
                    repo_type="model",
                    allow_patterns=[f"{subf_v6}/*"],
                    token=hf_token,
                )
            ) / subf_v6
            slot_v6.mkdir(parents=True, exist_ok=True)
            for fp in dl_dir.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, slot_v6 / fp.name)

    if (slot_v6 / "COMMITTED.json").is_file() and (slot_v6 / "active_backbone.safetensors").is_file():
        meta_v6 = json.loads((slot_v6 / "COMMITTED.json").read_text(encoding="utf-8"))
        cursor_step = int(meta_v6.get("step", 0))
        bundle.load_full_split_state(slot_v6)
        bundle.enable_middle_layer_loop(loop_start=args.loop_start, loop_end=args.loop_end)
        for fn, dst_p in (
            (s1_loop_report_path.name, s1_loop_report_path),
            (guard_state_path.name, guard_state_path),
            ("GUARD_VERIFIED_DISTILL_POOL.jsonl", distill_pool_path),
        ):
            if (slot_v6 / fn).is_file() and not dst_p.is_file():
                shutil.copy2(slot_v6 / fn, dst_p)
        emit_event("colab_v6_resumed_from_slot", cursor_step=cursor_step, slot=str(slot_v6))
    else:
        if not ((slot_v5 / "active_backbone.safetensors").is_file() and (slot_v5 / "routed_experts_master.safetensors").is_file()):
            remote_v5 = v5_pp.find_latest_valid_remote(subf_v5, include_legacy_fallback=False, require_full_26b=True)
            if remote_v5 is None:
                raise RuntimeError(f"Could not find immutable v5_omni_rsi full 26B checkpoint for subfolder={subf_v5!r}")
            emit_event("colab_v6_pulling_v5_warmstart_from_hf", repo=remote_v5["repo_id"], step=remote_v5["step"])
            dl_v5 = Path(
                snapshot_download(
                    repo_id=remote_v5["repo_id"],
                    repo_type="model",
                    allow_patterns=[f"{subf_v5}/*"],
                    token=hf_token,
                )
            ) / subf_v5
            slot_v5.mkdir(parents=True, exist_ok=True)
            for fp in dl_v5.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, slot_v5 / fp.name)
        restored = bundle.load_full_split_state(slot_v5)
        # Seed initial GUARD harness state from v5's verified pinned/active rules if present!
        v5_guard_p = slot_v5 / "GUARD_STATE_v5_omni_rsi.json"
        if v5_guard_p.is_file() and not guard_state_path.is_file():
            v5_g = json.loads(v5_guard_p.read_text(encoding="utf-8"))
            atomic_write_json(
                guard_state_path,
                {
                    "version": int(v5_g.get("version", 0)),
                    "active_rules": dict(v5_g.get("active_rules") or {}),
                    "pinned_rules": list(v5_g.get("pinned_rules") or []),
                    "consecutive_high_pass_windows": dict(v5_g.get("consecutive_high_pass_windows") or {}),
                    "domain_rule_map": dict(v5_g.get("domain_rule_map") or {}),
                    "rounds": [],
                },
            )
        ctrl = bundle.enable_middle_layer_loop(loop_start=args.loop_start, loop_end=args.loop_end, beta_init=0.5)
        emit_event(
            "colab_v6_warmstarted_from_v5_with_zero_shock_loop",
            slot=str(slot_v5),
            effective_layers=ctrl.effective_num_layers,
            **restored,
            **ctrl.adapter.gate_telemetry(),
        )
        if str(args.work_root).startswith("/content") and shutil.disk_usage(args.work_root).free < int(95 * (1024**3)) and slot_v5.is_dir():
            shutil.rmtree(slot_v5, ignore_errors=True)

    coproc = ArcB50ClientBridge()
    try:
        # --- STAGE 1 (`cursor = 1`): Looped Multi-Turn Repo/Container Action-Commit SFT + 15% Vision Wireframe ORPO ---
        if cursor_step < 1:
            s1_summary = run_v6_stage1_loop_and_action_commit(
                bundle,
                work_root=args.work_root,
                steps=args.s1_loop_steps,
                max_seq_len=args.max_seq_len,
                grad_accum=2,
                lr=3.2e-6,
                loop_adapter_lr=1.8e-3,
                multimodal_every=6,
            )
            atomic_write_json(s1_loop_report_path, s1_summary)
            _sync_v6_pingpong(
                bundle,
                slot_dir=slot_v6,
                pingpong=v6_pp,
                subfolder=subf_v6,
                cursor_step=1,
                stage_name="v6_stage1_loop_action_commit_done",
                metrics={
                    "steps": s1_summary["steps"],
                    "loss_start": s1_summary["loss_start"],
                    "loss_end": s1_summary["loss_end"],
                    "multimodal_wireframe_steps": s1_summary["multimodal_wireframe_steps"],
                },
                extra_files=[s1_loop_report_path, guard_state_path],
                upload_full=True,
            )
            cursor_step = 1

        # --- STAGE 2 (`cursor = 2..4`): 3 Outer Rounds of Live Looped Multi-Turn Repo/Container RSI + GUARD ---
        guard_engine = GuardRSIEngine(lambda_hurt=2.5, pin_windows_required=2)
        harness = HarnessState(version=0, active_rules={})
        domain_rule_map: dict[str, dict[str, str]] = {}
        rsi_round_summaries: list[dict[str, Any]] = []
        seen_rsi_task_ids: set[str] = set()
        verified_distill_ledger: list[dict[str, Any]] = []
        seen_distill_shas: set[str] = set()

        # Pre-seed ledger with 64 verified blind multi-file repo & container episodes so every distillation step stays dense
        seed_action_recs = build_v6_verified_action_commit_corpus(
            repo_count=32, container_count=20, rtl_count=8, voice_bpe_count=8, seed=47000
        )
        for s_rec in seed_action_recs:
            if s_rec["sha256"] not in seen_distill_shas:
                seen_distill_shas.add(s_rec["sha256"])
                verified_distill_ledger.append(s_rec)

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

        start_round = max(1, cursor_step)
        for r_idx in range(start_round, args.rsi_rounds + 1):
            round_cursor = 1 + r_idx
            if cursor_step >= round_cursor:
                continue
            round_lr = max(2.0e-6, 3.2e-6 - 4.0e-7 * (r_idx - 1))
            emit_event("colab_v6_inkling_rsi_round_start", round=r_idx, total_rounds=args.rsi_rounds, lr=round_lr)

            live_won, live_ep_stats = _collect_live_looped_repo_and_container_episodes(
                bundle,
                round_idx=r_idx,
                repo_episodes=4,
                container_episodes=4,
                candidates_per_task=2,
                seen_shas=seen_distill_shas,
            )
            verified_distill_ledger.extend(live_won)

            v61_won, v61_ep_stats = _collect_v61_interdisciplinary_live_episodes(
                bundle,
                round_idx=r_idx,
                seen_shas=seen_distill_shas,
                allow_live_web=True,
            )
            verified_distill_ledger.extend(v61_won)
            live_ep_stats.update(v61_ep_stats)

            harness, domain_rule_map, r_summary = run_guard_rsi_outer_round(
                bundle,
                work_root=args.work_root,
                round_idx=6 + r_idx,  # disjoint task window beyond v5 rounds 1..6!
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
            r_summary.update(live_ep_stats)
            r_summary["v6_round"] = r_idx
            r_summary["loop_gate_telemetry"] = (
                bundle.middle_loop_ctrl.adapter.gate_telemetry() if bundle.middle_loop_ctrl is not None else {}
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
            if is_last and args.polish_steps > 0:
                emit_event("colab_v6_post_rsi_polish_start", steps=args.polish_steps)
                polish_res = run_stage2_ftpo_aesthetic_and_neon_voice(
                    bundle,
                    work_root=args.work_root,
                    b50_bridge=coproc,
                    steps=args.polish_steps,
                    lr=1.2e-6,
                    onpolicy_rollout_prompts=40,
                    multimodal_ratio=0.25,
                    partial_expert_freeze=True,
                )
                r_summary["post_rsi_polish"] = polish_res

            _sync_v6_pingpong(
                bundle,
                slot_dir=slot_v6,
                pingpong=v6_pp,
                subfolder=subf_v6,
                cursor_step=round_cursor,
                stage_name="v6_inkling_loop_complete" if is_last else f"v6_inkling_loop_r{r_idx}",
                metrics={
                    "round": r_idx,
                    "live_multifile_repo_passed": live_ep_stats["live_multifile_repo_passed"],
                    "live_container_passed": live_ep_stats["live_container_passed"],
                    "live_omp_episodes_passed": r_summary.get("live_omp_episodes_passed", 0),
                    "distilled_trajectories": r_summary.get("distilled_trajectories", 0),
                    "distill_final_loss": r_summary.get("distill_final_loss"),
                    "active_rules_count": len(harness.active_rules),
                    "pinned_rules_count": len(harness.pinned_rules),
                },
                extra_files=[s1_loop_report_path, guard_state_path, distill_pool_path],
                upload_full=True,
            )
            cursor_step = round_cursor

        emit_event(
            "colab_v6_inkling_loop_complete",
            final_cursor=cursor_step,
            active_rules=len(harness.active_rules),
            pinned_rules=len(harness.pinned_rules),
            verified_distill_trajectories=len(verified_distill_ledger),
            **(bundle.middle_loop_ctrl.adapter.gate_telemetry() if bundle.middle_loop_ctrl is not None else {}),
        )
    finally:
        coproc.close()


if __name__ == "__main__":
    main()
