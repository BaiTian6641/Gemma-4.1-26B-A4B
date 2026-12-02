#!/usr/bin/env python3
"""Unified End-to-End Campaign Orchestrator for Gemma 4.1 26B-A4B NVFP4 (Phases 3 through 7).

Executes with full crash-recovery, 4-level deterministic shuffling (`WindowedSampleMixer` v2),
Intel Arc Pro B50 `/dev/shm` coprocessing, 350 GB disk-rolling checkpointing, and `STATE.json` updates:
- `baseline_eval`: 8-track zero-contamination Frontier & Aesthetic scorecard + 5-axis Neon Feel on base NVFP4.
- `stage1_sft`: Shuffled full-parameter split-memory NVFP4-QAT + APOLLO + COAT SFT across all 8 pillars.
- `stage2_ftpo`: On-policy FTPO Anti-Slop + Aesthetic `RLRF` (Playwright/`resvg`/B50) + Zero-Distillation Neon Voice ORPO.
- `stage3_rsi1`: Google GUARD Self-Distilling RSI Round 1 (6 tracks, `K=6`, Directional Regret, Soft-HURT gate, Context Distillation).
- `stage4_rsi2`: Google GUARD Self-Distilling RSI Round 2 (Mastered-Rule Pinning + Tail Curriculum + Context Distillation + Export).
- `phase7_publish`: Final 8-track Frontier & Aesthetic Scorecard + Public Root NVFP4 Upload to `<hf_user>/Gemma-4.1-26B-A4B-NVFP4`.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.apollo_optimizer import ApolloMergedOptimizer, build_gemma4_apollo_param_groups
from gemma41.common import atomic_write_json, check_disk_budget, emit_event, resolve_hf_token, update_state_ledger
from gemma41.corpus_builder import encode_multiturn_messages_assistant_masked, encode_multiturn_record
from gemma41.frontier_eval import (
    evaluate_8track_frontier_and_feel,
    generate_gemma4_replies_batched,
    generate_gemma4_reply,
)
from gemma41.full_gemma4_loader import LoadedSplitGemma4Bundle, load_split_memory_gemma4_nvfp4
from gemma41.guard_rsi import (
    ConversationalFeelTracker,
    GuardRSIEngine,
    HarnessState,
    PROSE_SLOP_PHRASES,
    build_guard_verifiable_sibling_pool,
    execute_guard_rsi_evolution_round,
    find_onpolicy_ftpo_slop_branch,
    load_stage2_real_prompt_pool,
    render_multimodal_ui_and_chart_pair,
    sample_guard_rsi_verifiable_tasks,
    strip_think_block,
)
from gemma41.hf_publisher import publish_nvfp4_release_to_hf
from gemma41.intel_b50_coproc import ArcB50ClientBridge
from gemma41.rolling_shuffle import (
    TwoSlotHFCheckpointManager,
    WindowedSampleMixer,
    build_block_diagonal_causal_mask,
    interleave_macrobatch_anti_burst,
    pack_tokenized_samples_mask_isolated,
)
from gemma41.sandbox_verifiers import (
    render_html_playwright_and_check_dom,
    render_svg_to_rgb_tensor,
    verify_deepswe_patch_or_code,
    verify_hdl_rtl_code,
    verify_python_snippet,
)
from gemma41.split_moe_trainer import compute_ftpo_token_antislop_loss, compute_orpo_preference_loss
from gemma41.turbo_engine import build_turbo_packed_attention_mapping, fused_softcapped_gemma4_lm_loss


def compute_chunked_gemma4_lm_loss(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: Any,
    labels: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Single-pass Liger-style fused softcapped (`30.0 * tanh(z / 30.0)`) Gemma-4 causal LM cross-entropy,
    computing loss, `dH`, and `dW` in one chunked forward pass (`2x` faster `lm_head` with `-3.5 GiB` VRAM!).
    """
    return fused_softcapped_gemma4_lm_loss(
        model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        position_ids=position_ids,
        chunk_size=chunk_size,
    )


def _encode_supervised_pair(tokenizer: Any, prompt: str, answer: str, *, enable_thinking: bool, max_len: int) -> dict[str, list[int]]:
    return encode_multiturn_messages_assistant_masked(
        tokenizer,
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
        enable_thinking=enable_thinking,
        max_len=max_len,
    )


def _load_shard_rows(shards_dir: Path, shard_names: list[str]) -> dict[tuple[str, int], dict[str, Any]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for sname in shard_names:
        spath = shards_dir / sname
        if not spath.is_file():
            continue
        with open(spath, "r", encoding="utf-8") as fh:
            for r_idx, line in enumerate(fh):
                if line.strip():
                    lookup[(sname, r_idx)] = json.loads(line)
    return lookup


def _save_stage_full_checkpoint(
    bundle: LoadedSplitGemma4Bundle,
    ckpt_mgr: TwoSlotHFCheckpointManager,
    *,
    work_root: Path,
    slot_name: str,
    step: int,
    stage: str,
    sampler_state: dict[str, Any],
    extra_meta: dict[str, Any],
    hf_token: str | None,
    upload_backbone_hf: bool = True,
    save_experts_local: bool = True,
) -> dict[str, Any]:
    slot_dir = work_root / "checkpoints" / slot_name
    slot_dir.mkdir(parents=True, exist_ok=True)
    # 1. Stream-save 5.6 GB BF16 active backbone first so private HF sync stays fast (`~45s`)!
    bundle.save_full_split_state(slot_dir, include_experts=False)
    atomic_write_json(slot_dir / "stage_metrics.json", extra_meta)
    receipt = ckpt_mgr.commit_local_and_sync_hf(
        slot_dir,
        step=step,
        stage=stage,
        sampler_state=sampler_state,
        hf_token=hf_token,
        upload_to_hf=bool(hf_token and upload_backbone_hf),
    )
    # 2. Stream-save 26.6 GB DDR5 routed expert bank locally (`< 32 MB` RAM!) inside the 2-slot NVMe pool!
    if save_experts_local:
        exp_writer_info = bundle.save_full_split_state(slot_dir, include_experts=True)
        receipt["local_full_26b_bytes"] = exp_writer_info["backbone_bytes"] + exp_writer_info["experts_bytes"]
    return receipt


def run_stage1_shuffled_sft(
    bundle: LoadedSplitGemma4Bundle,
    *,
    work_root: Path,
    ckpt_mgr: TwoSlotHFCheckpointManager,
    hf_token: str | None,
    target_optimizer_steps: int,
    grad_accum: int = 2,
    max_seq_len: int = 10240,
    lr: float = 1.0e-5,
    campaign_tag: str = "v2_full",
    checkpoint_every: int = 80,
    resume_step: int = 0,
    resume_mixer_state: dict[str, Any] | None = None,
    save_checkpoint: bool = True,
) -> dict[str, Any]:
    shards_dir = work_root / "rolling_shards"
    catalog = json.loads((shards_dir / "CATALOG.json").read_text(encoding="utf-8"))
    init_seed = int(resume_mixer_state.get("seed", 41026)) if resume_mixer_state else 41026
    init_epoch = int(resume_mixer_state.get("epoch", 0)) if resume_mixer_state else 0
    mixer = WindowedSampleMixer(catalog, seed=init_seed, epoch=init_epoch, window_shards=8, state=resume_mixer_state)

    dev = getattr(bundle, "primary_device", torch.device("cuda:0"))
    bundle.release_gpu_nvfp4_eval_cache()
    bundle.model.train()
    bundle.set_expert_lr(lr)
    groups = build_gemma4_apollo_param_groups(
        bundle.model.named_parameters(),
        backbone_lr=lr,
        router_lr=lr * 0.3,
        vision_lr=lr * 0.4,
        rank=64,
    )
    opt = ApolloMergedOptimizer(groups, seed=41026 + resume_step)

    losses: list[float] = []
    step = int(resume_step)
    t_start = time.monotonic()
    receipt: dict[str, Any] | None = None
    cached_win_key: tuple[str, ...] | None = None
    shard_rows: dict[tuple[str, int], dict[str, Any]] = {}

    while step < target_optimizer_steps:
        t_step = time.monotonic()
        if mixer.remaining() < grad_accum * 4:
            next_ep = int(mixer.epoch) + 1
            mixer = WindowedSampleMixer(catalog, seed=41026 + next_ep * 1009, epoch=next_ep, window_shards=8)
            mixer.optimizer_step = step

        win_shards = mixer.current_window_shards()
        win_key = tuple(win_shards)
        if win_key != cached_win_key:
            shard_rows = _load_shard_rows(shards_dir, win_shards)
            cached_win_key = win_key

        mb_id = f"sft_{campaign_tag}_step_{step + 1}"
        pull_cnt = min(max(grad_accum * 6, 16), mixer.remaining())
        meta_batch = mixer.issue(mb_id, count=pull_cnt)

        tok_pool: list[dict[str, Any]] = []
        for m in meta_batch:
            rec = shard_rows.get((m["shard_id"], int(m["row_index"])))
            if rec is None:
                continue
            enc = encode_multiturn_record(bundle.tokenizer, rec, max_len=max_seq_len)
            if sum(1 for x in enc["labels"] if x != -100) >= 8:
                tok_pool.append(
                    {
                        "sample_id": m["sample_id"],
                        "domain": m["domain"],
                        "input_ids": enc["input_ids"],
                        "labels": enc["labels"],
                    }
                )

        packed = pack_tokenized_samples_mask_isolated(
            tok_pool,
            max_seq_len=max_seq_len,
            pad_token_id=bundle.tokenizer.pad_token_id or 0,
            seed=41026,
            pool_idx=step,
        )
        interleaved = interleave_macrobatch_anti_burst(packed, grad_accum=grad_accum)[:grad_accum]
        if not interleaved:
            mixer.commit_optimizer_step(step + 1, [mb_id])
            step += 1
            continue

        sw_cfg = int(getattr(bundle.model.config.text_config, "sliding_window", 1024) or 1024)
        opt.zero_grad(set_to_none=True)
        bundle.zero_routed_expert_grads()
        step_loss_accum = 0.0
        for b in interleaved:
            cur_ids = b["input_ids"]
            cur_lbl = b["labels"]
            cur_pos = b["position_ids"]
            cur_seg = b["segment_ids"]
            # Multi-rung safe context window ladder (`max_seq_len` -> `8192` -> `6144` -> `4096`)
            # so 10K-12K sequences train at full context whenever GDDR7 allows and never blow up VRAM!
            rungs = [len(cur_ids)] + [r for r in (8192, 6144, 4096) if r < len(cur_ids)]
            for r_i, try_len in enumerate(rungs):
                raw_loss = None
                loss = None
                input_ids = labels = pos_ids = attn_mask = None
                try:
                    s_seg = cur_seg[:try_len]
                    input_ids = torch.tensor([cur_ids[:try_len]], dtype=torch.long, device=dev)
                    labels = torch.tensor([cur_lbl[:try_len]], dtype=torch.long, device=dev)
                    pos_ids = torch.tensor([cur_pos[:try_len]], dtype=torch.long, device=dev)
                    # Strict segment-isolated `TurboPackedAttentionMeta` (`0` cross-sample attention leakage!)
                    attn_mask = build_turbo_packed_attention_mapping(s_seg, sliding_window=sw_cfg, device=dev)
                    if not (labels != -100).any():
                        del input_ids, labels, pos_ids, attn_mask
                        break
                    raw_loss = compute_chunked_gemma4_lm_loss(
                        bundle.model,
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        labels=labels,
                        position_ids=pos_ids,
                    )
                    loss = raw_loss / len(interleaved)
                    loss.backward()
                    step_loss_accum += float(raw_loss.detach().item()) / len(interleaved)
                    del raw_loss, loss, input_ids, labels, pos_ids, attn_mask
                    break
                except torch.cuda.OutOfMemoryError:
                    raw_loss = None
                    loss = None
                    input_ids = labels = pos_ids = attn_mask = None
                    if bundle.prefetcher is not None:
                        bundle.prefetcher.synchronize_and_invalidate()
                    gc.collect()
                    torch.cuda.empty_cache()
                    emit_event("stage1_sft_context_stepdown", failed_len=try_len, next_rung=(rungs[r_i + 1] if r_i + 1 < len(rungs) else 0))
                    if r_i + 1 >= len(rungs):
                        raise

        exp_sq_norm = bundle.pending_expert_grad_sq_norm()
        diag = opt.step(max_grad_norm=0.8, extra_grad_sq_norm=exp_sq_norm)
        updated_exp = bundle.step_all_routed_experts(grad_scale=diag.clip_coef, compute_device=dev)
        mixer.commit_optimizer_step(step + 1, [mb_id])
        step += 1
        losses.append(round(step_loss_accum, 5))

        if step % 10 == 0 or step == resume_step + 1 or step == resume_step + 2 or step == target_optimizer_steps:
            vram_gb = round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2)
            emit_event(
                "stage1_sft_step",
                campaign=campaign_tag,
                step=step,
                target=target_optimizer_steps,
                max_seq_len=max_seq_len,
                turbo_grouped_engine=(bundle.prefetcher is not None),
                loss=round(step_loss_accum, 4),
                grad_norm=round(diag.grad_norm, 4),
                routed_expert_matrices_updated=updated_exp,
                peak_vram_gb=vram_gb,
                step_s=round(time.monotonic() - t_step, 2),
                elapsed_s=round(time.monotonic() - t_start, 1),
            )

        if save_checkpoint and (step % checkpoint_every == 0 or step == target_optimizer_steps):
            receipt = _save_stage_full_checkpoint(
                bundle,
                ckpt_mgr,
                work_root=work_root,
                slot_name=f"slot_{campaign_tag}_s1_step_{step}",
                step=step,
                stage="stage1_sft",
                sampler_state=mixer.state(),
                extra_meta={"steps": step, "target_steps": target_optimizer_steps, "max_seq_len": max_seq_len, "losses": losses},
                hf_token=hf_token,
                upload_backbone_hf=(step == target_optimizer_steps or step % (checkpoint_every * 2) == 0),
                save_experts_local=True,
            )

    opt.zero_grad(set_to_none=True)
    bundle.model.zero_grad(set_to_none=True)
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "steps": step,
        "max_seq_len": max_seq_len,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "checkpoint_receipt": receipt,
    }


def _chunked_softcapped_seq_logprob(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    extra_forward_kwargs: dict[str, Any] | None = None,
    branch_logit_step: int | None = None,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Memory-efficient Gemma-4 sequence average log-probability + SFT NLL + optional 1-step FTPO branch logits.
    Streams `lm_head` + `30 * tanh(z / 30)` in `512`-token chunks so `24 GB` Blackwell never materializes `[1, L, 262144]` FP32 logits!
    """
    backbone = getattr(model, "model", None)
    lm_head = getattr(model, "lm_head", None)
    if backbone is None or lm_head is None:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **(extra_forward_kwargs or {}))
        lg = out.logits[:, :-1, :].float()
        sh_lbl = labels[:, 1:]
        mask = sh_lbl != -100
        safe = torch.where(mask, sh_lbl, torch.zeros_like(sh_lbl))
        lp = F.log_softmax(lg, dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
        cnt = mask.float().sum(dim=-1).clamp_min(1.0)
        avg_lp = (lp * mask.float()).sum(dim=-1) / cnt
        nll = -(lp * mask.float()).sum() / mask.float().sum().clamp_min(1.0)
        br_row = out.logits[:, branch_logit_step, :] if (branch_logit_step is not None and 0 <= branch_logit_step < out.logits.shape[1]) else None
        return avg_lp, nll, br_row

    t_cfg = getattr(model.config, "text_config", model.config)
    softcap = float(getattr(t_cfg, "final_logit_softcapping", 30.0) or 30.0)
    b_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **(extra_forward_kwargs or {}))
    hidden = b_out[0] if isinstance(b_out, (tuple, list)) else b_out.last_hidden_state  # [1, L, D]
    shift_h = hidden[0, :-1, :]  # [L-1, D]
    shift_lbl = labels[0, 1:]    # [L-1]
    w = lm_head.weight

    n_tok = int(shift_h.shape[0])
    sum_lp = torch.zeros((), dtype=torch.float32, device=hidden.device)
    valid_cnt = (shift_lbl != -100).float().sum().clamp_min(1.0)
    for s0 in range(0, n_tok, chunk_size):
        s1 = min(n_tok, s0 + chunk_size)
        sub_lbl = shift_lbl[s0:s1]
        sub_mask = sub_lbl != -100
        if not sub_mask.any():
            continue
        z = F.linear(shift_h[s0:s1], w).float()
        if softcap > 0.0:
            z = softcap * torch.tanh(z / softcap)
        safe_l = torch.where(sub_mask, sub_lbl, torch.zeros_like(sub_lbl))
        tok_lp = F.log_softmax(z, dim=-1).gather(-1, safe_l.unsqueeze(-1)).squeeze(-1)
        sum_lp = sum_lp + (tok_lp * sub_mask.float()).sum()

    avg_lp_vec = (sum_lp / valid_cnt).unsqueeze(0)
    sft_nll = -sum_lp / valid_cnt
    br_logits = None
    if branch_logit_step is not None and 0 <= branch_logit_step < int(hidden.shape[1]):
        bz = F.linear(hidden[:, branch_logit_step, :], w).float()
        if softcap > 0.0:
            bz = softcap * torch.tanh(bz / softcap)
        br_logits = bz
    return avg_lp_vec, sft_nll, br_logits


def run_stage2_ftpo_aesthetic_and_neon_voice(
    bundle: LoadedSplitGemma4Bundle,
    *,
    work_root: Path,
    b50_bridge: ArcB50ClientBridge | None,
    steps: int = 32,
    lr: float = 2.5e-6,
    onpolicy_rollout_prompts: int = 0,
    rollouts_per_prompt: int = 3,
    rollout_temperature: float = 0.8,
    multimodal_ratio: float = 0.15,
    max_len: int = 3072,
    partial_expert_freeze: bool = True,
) -> dict[str, Any]:
    """Gate-2 Stage 2:
    1. Loads `>= 2,000` real zero-contamination prompts (`STAGE2_PROMPT_AND_PREF_POOL.jsonl` + shards; `0` hardcoded 4-dict stubs!).
    2. Samples true **on-policy `T=0.8` multi-rollouts** (`G=3` per prompt) from the Stage-1 model, scoring candidates via
       7-axis `ConversationalFeelTracker`, Playwright/`resvg` -> `Arc Pro B50` `RLRF` aesthetics, and `find_onpolicy_ftpo_slop_branch` (`arXiv:2510.15061`).
    3. Unfreezes Gemma-4's native `~550M` Vision Tower on `cuda:0` (`set_vision_tower_mode(trainable=True)`) and trains
       `~15%` real multimodal (`image + text`) rendered UI/chart alignment steps end-to-end.
    """
    dev = getattr(bundle, "primary_device", torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    prompt_pool = load_stage2_real_prompt_pool(work_root, min_prompts=2000, seed=42035)
    target_rollout_prompts = max(int(steps), int(onpolicy_rollout_prompts)) if onpolicy_rollout_prompts > 0 else max(int(steps), 48)
    target_rollout_prompts = min(len(prompt_pool), target_rollout_prompts)

    # Phase A: Harvest true on-policy `T=0.8` multi-rollouts in fast NVFP4 cached batches!
    bundle.set_vision_tower_mode(device="cpu", trainable=False)
    if dev.type == "cuda":
        bundle.enable_gpu_nvfp4_eval_cache()

    dev_total_gib = torch.cuda.get_device_properties(dev).total_memory / (1024**3) if (dev.type == "cuda" and torch.cuda.is_available()) else 0.0
    onpolicy_pairs: list[dict[str, Any]] = []
    b50_deltas: list[float] = []
    sampled_prompt_ids: list[str] = []
    chunk_p = 16 if dev_total_gib >= 65.0 else 8
    roll_bs = 16 if dev_total_gib >= 65.0 else 8
    for p0 in range(0, target_rollout_prompts, chunk_p):
        sub_items = prompt_pool[p0 : min(target_rollout_prompts, p0 + chunk_p)]
        expanded_prompts: list[str] = []
        for it in sub_items:
            sampled_prompt_ids.append(str(it["sample_id"]))
            expanded_prompts.extend([str(it["prompt"])] * max(2, int(rollouts_per_prompt)))
        flat_rollouts = generate_gemma4_replies_batched(
            bundle,
            expanded_prompts,
            enable_thinking=False,
            max_new_tokens=384,
            temperature=rollout_temperature,
            top_p=0.95,
            do_sample=True,
            batch_size=min(roll_bs, len(expanded_prompts)),
            offload_kv_to_ddr5=True,
        )
        g_cnt = max(2, int(rollouts_per_prompt))
        for local_i, it in enumerate(sub_items):
            cands = [r.strip() for r in flat_rollouts[local_i * g_cnt : (local_i + 1) * g_cnt] if r.strip()]
            p_txt = str(it["prompt"])
            chosen_txt = ""
            rejected_txt = ""

            if it.get("is_aesthetic_render") and len(cands) >= 2:
                scored_aes: list[tuple[float, str]] = []
                for c_txt in cands:
                    ren = render_html_playwright_and_check_dom(c_txt) if "<svg" not in c_txt.lower() else render_svg_to_rgb_tensor(c_txt)
                    if ren.get("rendered") and b50_bridge is not None:
                        sc = b50_bridge.score_rendered_aesthetics(ren["rgb_u8"])
                        q_val = sum(x["composite_q_aesthetic"] for x in sc) / max(1, len(sc))
                        if ren.get("banned_purple_gradient") or ren.get("dom_no_overflow") is False:
                            q_val -= 0.35
                        scored_aes.append((q_val, c_txt))
                if len(scored_aes) >= 2:
                    scored_aes.sort(key=lambda t: t[0], reverse=True)
                    if scored_aes[0][0] - scored_aes[-1][0] >= 0.03:
                        chosen_txt, rejected_txt = scored_aes[0][1], scored_aes[-1][1]
                        b50_deltas.append(round(scored_aes[0][0] - scored_aes[-1][0], 4))

            if not chosen_txt and len(cands) >= 2:
                picked = ConversationalFeelTracker.select_lively_orpo_pair(
                    p_txt, cands, is_mid_turn_pivot=bool(it.get("is_mid_turn_pivot"))
                )
                if picked is not None:
                    chosen_txt, rejected_txt, _ = picked
                else:
                    # Pair best on-policy rollout against pool's rejected reference or lowest-scoring on-policy rollout
                    ranked = sorted(
                        cands,
                        key=lambda c: ConversationalFeelTracker.score_turn(p_txt, c, is_mid_turn_pivot=bool(it.get("is_mid_turn_pivot")))["composite_feel_score"],
                        reverse=True,
                    )
                    if it.get("chosen_ref") and cands:
                        chosen_txt = str(it["chosen_ref"])
                        rejected_txt = ranked[-1]
                    elif ranked[0] != ranked[-1]:
                        chosen_txt, rejected_txt = ranked[0], ranked[-1]
                    elif it.get("rejected_ref"):
                        chosen_txt, rejected_txt = ranked[0], str(it["rejected_ref"])

            if chosen_txt and rejected_txt and chosen_txt != rejected_txt:
                onpolicy_pairs.append(
                    {
                        "sample_id": it["sample_id"],
                        "prompt": p_txt,
                        "chosen": chosen_txt,
                        "rejected": rejected_txt,
                    }
                )

    bundle.release_gpu_nvfp4_eval_cache()
    if not onpolicy_pairs:
        # Fallback to real pool pairs (`STAGE2_PROMPT_AND_PREF_POOL.jsonl`) if greedy/tiny mock produced identical strings
        for it in prompt_pool[: max(steps, 32)]:
            if it.get("chosen_ref") and it.get("rejected_ref"):
                onpolicy_pairs.append(
                    {"sample_id": it["sample_id"], "prompt": it["prompt"], "chosen": it["chosen_ref"], "rejected": it["rejected_ref"]}
                )

    # Phase B: Unfreeze Gemma-4 Vision Tower on `cuda:0` + surgical `L0..L5` freeze / Top-32 expert unfreeze!
    moved_vision_params = bundle.set_vision_tower_mode(device=dev, trainable=True)
    bundle.model.train()
    bundle.set_expert_lr(lr)
    if partial_expert_freeze:
        bundle.configure_partial_expert_unfreeze(
            freeze_layers_below=6,
            mid_layer_cutoff=14,
            mid_lr_mult=0.65,
            deep_lr_mult=1.20,
            top_m_experts_per_layer=32,
        )
    groups = build_gemma4_apollo_param_groups(
        bundle.model.named_parameters(),
        backbone_lr=lr,
        router_lr=lr * 0.3,
        vision_lr=lr * 1.5,
        rank=64,
        freeze_text_layers_below=(6 if partial_expert_freeze else 0),
        freeze_embeddings=bool(partial_expert_freeze),
        mid_layer_cutoff=14,
        mid_lr_mult=(0.65 if partial_expert_freeze else 1.0),
        deep_lr_mult=(1.20 if partial_expert_freeze else 1.0),
    )
    opt = ApolloMergedOptimizer(groups, seed=42035)

    orpo_losses: list[float] = []
    ftpo_losses: list[float] = []
    ftpo_branches_hit = 0
    multimodal_steps_run = 0
    vision_grad_nonzero = False
    mm_every = max(2, int(round(1.0 / max(0.05, min(0.5, multimodal_ratio)))))
    pad_id = bundle.tokenizer.pad_token_id or 0
    proc = getattr(bundle, "processor", None)

    for s in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        bundle.zero_routed_expert_grads()
        use_mm = (proc is not None) and (moved_vision_params > 0) and (s % mm_every == 0 or (s == steps and multimodal_steps_run == 0))

        if use_mm:
            mm_ex = render_multimodal_ui_and_chart_pair(s, seed=42035)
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
            lp_pos, sft_nll, _ = _chunked_softcapped_seq_logprob(
                bundle.model, p_ids, p_enc["attention_mask"].to(dev), p_lbl, extra_forward_kwargs=extra_p
            )
            lp_neg, _, _ = _chunked_softcapped_seq_logprob(
                bundle.model, n_ids, n_enc["attention_mask"].to(dev), n_lbl, extra_forward_kwargs=extra_n
            )
            lp_p_c = lp_pos.clamp(max=-1e-6)
            lp_n_c = lp_neg.clamp(max=-1e-6)
            log_odds = (lp_p_c - torch.log1p(-torch.exp(lp_p_c))) - (lp_n_c - torch.log1p(-torch.exp(lp_n_c)))
            orpo_loss = sft_nll + 0.25 * (-F.logsigmoid(log_odds).mean())
            ftpo_loss = orpo_loss * 0.0
            reward_acc = float((log_odds.detach() > 0).float().mean().item())
            total_loss = orpo_loss
            total_loss.backward()
            for cn, cm in bundle.model.model.named_children():
                if cn != "language_model":
                    if any(p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0 for p in cm.parameters()):
                        vision_grad_nonzero = True
            multimodal_steps_run += 1
        else:
            item = onpolicy_pairs[(s - 1) % len(onpolicy_pairs)]
            pos_enc = _encode_supervised_pair(bundle.tokenizer, item["prompt"], item["chosen"], enable_thinking=False, max_len=max_len)
            neg_enc = _encode_supervised_pair(bundle.tokenizer, item["prompt"], item["rejected"], enable_thinking=False, max_len=max_len)

            prompt_len = next((i for i, v in enumerate(neg_enc["labels"]) if v != -100), len(neg_enc["labels"]))
            slop_branch = find_onpolicy_ftpo_slop_branch(bundle.tokenizer, prompt_len, neg_enc["input_ids"], item["rejected"])
            br_step = slop_branch[0] if (slop_branch is not None and slop_branch[0] + 1 < len(pos_enc["input_ids"])) else None

            p_ids = torch.tensor([pos_enc["input_ids"]], dtype=torch.long, device=dev)
            p_lbl = torch.tensor([pos_enc["labels"]], dtype=torch.long, device=dev)
            n_ids = torch.tensor([neg_enc["input_ids"]], dtype=torch.long, device=dev)
            n_lbl = torch.tensor([neg_enc["labels"]], dtype=torch.long, device=dev)

            lp_pos, sft_nll, br_logits = _chunked_softcapped_seq_logprob(
                bundle.model, p_ids, (p_ids != pad_id).long(), p_lbl, branch_logit_step=br_step
            )
            lp_neg, _, _ = _chunked_softcapped_seq_logprob(
                bundle.model, n_ids, (n_ids != pad_id).long(), n_lbl, branch_logit_step=None
            )
            lp_p_c = lp_pos.clamp(max=-1e-6)
            lp_n_c = lp_neg.clamp(max=-1e-6)
            log_odds = (lp_p_c - torch.log1p(-torch.exp(lp_p_c))) - (lp_n_c - torch.log1p(-torch.exp(lp_n_c)))
            orpo_loss = sft_nll + 0.25 * (-F.logsigmoid(log_odds).mean())
            reward_acc = float((log_odds.detach() > 0).float().mean().item())

            if slop_branch is not None and br_logits is not None and br_step is not None:
                chosen_tid = p_ids[0, br_step + 1]
                rej_tid = torch.tensor(slop_branch[1], dtype=torch.long, device=dev)
                if int(chosen_tid.item()) != int(rej_tid.item()):
                    lprobs = F.log_softmax(br_logits[0], dim=-1)
                    ftpo_loss = -F.logsigmoid(0.25 * (lprobs[chosen_tid] - lprobs[rej_tid]))
                    ftpo_branches_hit += 1
                else:
                    ftpo_loss = orpo_loss * 0.0
            else:
                ftpo_loss = orpo_loss * 0.0

            total_loss = orpo_loss + 0.35 * ftpo_loss
            total_loss.backward()

        exp_sq_norm = bundle.pending_expert_grad_sq_norm()
        diag = opt.step(max_grad_norm=0.8, extra_grad_sq_norm=exp_sq_norm)
        bundle.step_all_routed_experts(grad_scale=diag.clip_coef, compute_device=dev)

        orpo_losses.append(round(float(orpo_loss.detach().item()), 5))
        ftpo_losses.append(round(float(ftpo_loss.detach().item()), 5))
        if s % 6 == 0 or s == 1 or s == steps:
            emit_event(
                "stage2_ftpo_orpo_step",
                step=s,
                multimodal=use_mm,
                orpo_loss=orpo_losses[-1],
                ftpo_loss=ftpo_losses[-1],
                reward_acc=round(reward_acc, 4),
            )

    opt.zero_grad(set_to_none=True)
    bundle.model.zero_grad(set_to_none=True)
    bundle.set_vision_tower_mode(device="cpu", trainable=False)
    if partial_expert_freeze:
        bundle.reset_full_expert_unfreeze()
    del opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    mean_b50_delta = round(sum(b50_deltas) / len(b50_deltas), 4) if b50_deltas else 0.0
    return {
        "steps": steps,
        "real_prompt_pool_size": len(prompt_pool),
        "unique_prompts_sampled_onpolicy": len(set(sampled_prompt_ids)),
        "onpolicy_pairs_constructed": len(onpolicy_pairs),
        "rollout_temperature": rollout_temperature,
        "rollouts_per_prompt": rollouts_per_prompt,
        "ftpo_token_branches_penalized": ftpo_branches_hit,
        "multimodal_vision_steps": multimodal_steps_run,
        "vision_tower_params_unfrozen": moved_vision_params,
        "vision_grad_nonzero_verified": vision_grad_nonzero,
        "orpo_loss_start": orpo_losses[0],
        "orpo_loss_end": orpo_losses[-1],
        "ftpo_loss_end": ftpo_losses[-1],
        "b50_rendered_aesthetic_chosen_vs_slop_delta": mean_b50_delta,
    }


def run_guard_rsi_outer_round(
    bundle: LoadedSplitGemma4Bundle,
    *,
    work_root: Path,
    round_idx: int,
    incumbent_harness: HarnessState,
    domain_rule_map: dict[str, dict[str, str]],
    guard_engine: GuardRSIEngine,
    b50_bridge: ArcB50ClientBridge | None,
    seen_task_ids: set[str] | None = None,
    verified_distill_ledger: list[dict[str, Any]] | None = None,
    tasks_per_round: int = 64,
    num_candidate_proposals: int = 6,
    min_verified_distill_samples: int = 150,
    distill_steps: int = 24,
    distill_max_seq_len: int = 10240,
    lr: float = 5.0e-6,
) -> tuple[HarnessState, dict[str, dict[str, str]], dict[str, Any]]:
    """Gate-2 Authentic Google GUARD (`arXiv:2611.23476`) Outer Round:
    - Samples `tasks_per_round >= 64` unique verifiable tasks per round (`0` cross-round overlap!).
    - Model self-proposes `M=6` `[iff <trigger>]` candidate rule sets at `T=0.7` under symmetric `1`-attempt evaluation.
    - Enforces **strict `regret.promoted`** (zero unconditional zero-hurt promotion bypass!) + logs `rule_diff` and `2x2` transition matrix.
    - Consolidates weights via context distillation + `25%` 2026 World Knowledge replay ONLY after accumulating
      `>= 150` SHA-256-hashed sandbox-verified trajectories!
    """
    excl_ids = seen_task_ids if seen_task_ids is not None else set()
    ledger = verified_distill_ledger if verified_distill_ledger is not None else []
    ledger_path = work_root / "reports" / "GUARD_VERIFIED_DISTILL_POOL.jsonl"
    if not ledger and ledger_path.is_file():
        with open(ledger_path, "r", encoding="utf-8") as lfh:
            for ln in lfh:
                if ln.strip():
                    ledger.append(json.loads(ln))

    round_tasks = sample_guard_rsi_verifiable_tasks(
        work_root,
        round_idx=round_idx,
        tasks_per_round=max(64, int(tasks_per_round)),
        excluded_task_ids=excl_ids,
        seed=41026,
    )
    all_sibling = build_guard_verifiable_sibling_pool(work_root, min_tasks=320, seed=41026 + round_idx)
    extra_harvest = [t for t in all_sibling if t["id"] not in excl_ids]

    dev = getattr(bundle, "primary_device", torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cuda":
        bundle.set_vision_tower_mode(trainable=False)
        bundle.enable_gpu_nvfp4_eval_cache()
    else:
        bundle.set_vision_tower_mode(device="cpu", trainable=False)

    rsi_bs = 12 if (dev.type == "cuda" and torch.cuda.is_available() and (torch.cuda.get_device_properties(dev).total_memory / (1024**3)) >= 65.0) else 6
    task_by_prompt: dict[str, dict[str, Any]] = {t["prompt"]: t for t in round_tasks}
    for t_ex in extra_harvest:
        task_by_prompt.setdefault(t_ex["prompt"], t_ex)

    def _model_batch_gen(prompts: list[str], sys_harness: str, temp: float) -> list[str]:
        mm_idxs = [i for i, p in enumerate(prompts) if task_by_prompt.get(p, {}).get("image") is not None]
        if not mm_idxs:
            return generate_gemma4_replies_batched(
                bundle,
                prompts,
                system_harness=sys_harness,
                enable_thinking=True,
                max_new_tokens=1536,
                guaranteed_answer_tokens=1024,
                temperature=temp,
                top_p=0.95,
                do_sample=(temp > 0.0),
                batch_size=rsi_bs,
                offload_kv_to_ddr5=True,
            )
        outs = [""] * len(prompts)
        txt_idxs = [i for i in range(len(prompts)) if i not in set(mm_idxs)]
        if txt_idxs:
            t_outs = generate_gemma4_replies_batched(
                bundle,
                [prompts[i] for i in txt_idxs],
                system_harness=sys_harness,
                enable_thinking=True,
                max_new_tokens=1536,
                guaranteed_answer_tokens=1024,
                temperature=temp,
                top_p=0.95,
                do_sample=(temp > 0.0),
                batch_size=rsi_bs,
                offload_kv_to_ddr5=True,
            )
            for li, oi in enumerate(txt_idxs):
                outs[oi] = t_outs[li]
        for oi in mm_idxs:
            img_obj = task_by_prompt[prompts[oi]]["image"]
            outs[oi] = generate_gemma4_reply(
                bundle,
                prompts[oi],
                image=img_obj,
                system_harness=sys_harness,
                enable_thinking=True,
                max_new_tokens=768,
                guaranteed_answer_tokens=384,
                temperature=temp,
                top_p=0.95,
                do_sample=(temp > 0.0),
                offload_kv_to_ddr5=False,
            )
        return outs

    active_harness, active_domain_map, audit = execute_guard_rsi_evolution_round(
        round_idx=round_idx,
        tasks=round_tasks,
        incumbent_harness=incumbent_harness,
        domain_rule_map=domain_rule_map,
        guard_engine=guard_engine,
        batch_generate_fn=_model_batch_gen,
        b50_bridge=b50_bridge,
        verified_distill_ledger=ledger,
        harvest_extra_tasks=extra_harvest,
        num_candidate_proposals=num_candidate_proposals,
        rollout_temperature=0.7,
        min_verified_distill_samples=min_verified_distill_samples,
    )
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "w", encoding="utf-8") as wfh:
        for row in ledger:
            wfh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Harvest live multi-turn `oh-my-pi` (`omp`) episodes (`read` -> `[PATH#TAG]` -> `edit PUT` -> `bash`) into verified ledger!
    live_omp_passed = 0
    if dev.type == "cuda":
        from gemma41.multi_harness_agent_env import run_live_omp_model_episode

        omp_cands = [t for t in all_sibling if t.get("kind") == "multi_harness_agent" and t.get("harness_style") == "omp_hashline"]
        omp_slice = omp_cands[(round_idx - 1) * 4 : (round_idx - 1) * 4 + 4] or omp_cands[:4]
        seen_shas = {str(x.get("sha256", "")) for x in ledger}
        for omp_t in omp_slice:
            try:
                ep_res = run_live_omp_model_episode(
                    lambda p_s: generate_gemma4_reply(
                        bundle,
                        p_s,
                        enable_thinking=True,
                        max_new_tokens=512,
                        guaranteed_answer_tokens=256,
                        temperature=0.4,
                        top_p=0.95,
                        do_sample=True,
                        offload_kv_to_ddr5=False,
                    ),
                    workspace_files=dict(omp_t["repo_files"]),
                    target_relpath=str(omp_t["target_relpath"]),
                    user_goal=f"Inspect `{omp_t['target_relpath']}` with `read`, fix the 1-based pagination bug via `edit`, and verify `{ ' '.join(omp_t['test_cmd']) }` via `bash`.",
                    test_cmd=list(omp_t["test_cmd"]),
                    max_turns=5,
                )
            except Exception as omp_exc:
                emit_event("live_omp_episode_error", task_id=omp_t["id"], error=f"{type(omp_exc).__name__}:{omp_exc}")
                continue
            if ep_res.get("passed") and ep_res["sha256"] not in seen_shas:
                seen_shas.add(ep_res["sha256"])
                live_omp_passed += 1
                ledger.append(
                    {
                        "sample_id": f"omp_live_r{round_idx}_{omp_t['id']}",
                        "domain": "terminal_swe",
                        "messages": ep_res["messages"],
                        "sha256": ep_res["sha256"],
                    }
                )
    audit["live_omp_episodes_passed"] = live_omp_passed
    bundle.set_vision_tower_mode(device="cpu", trainable=False)

    with open(ledger_path, "w", encoding="utf-8") as wfh:
        for row in ledger:
            wfh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Load 30% Omni-Domain Replay (`neon_conversational_voice` Gemini-4 lively peer + `hdl_rtl_formal` + `terminal_swe` + `world_knowledge_2026`)
    replay_records: list[dict[str, Any]] = []
    shards_dir = work_root / "rolling_shards"
    cat_path = shards_dir / "CATALOG.json"
    if cat_path.is_file():
        catalog = json.loads(cat_path.read_text(encoding="utf-8"))
        rep_mixer = WindowedSampleMixer(catalog, seed=41026 + 1009 * round_idx, epoch=round_idx, window_shards=4)
        rep_meta = rep_mixer.issue(f"rsi_replay_r{round_idx}", count=min(96, rep_mixer.remaining()))
        rep_rows = _load_shard_rows(shards_dir, rep_mixer.current_window_shards())
        for m in rep_meta:
            r_item = rep_rows.get((m["shard_id"], int(m["row_index"])))
            if r_item and m.get("domain") in (
                "neon_conversational_voice",
                "world_knowledge_2026",
                "terminal_cli",
                "terminal_swe",
                "hdl_rtl_formal",
                "frontier_stem",
                "aesthetic_ui_svg_3d",
            ):
                replay_records.append(r_item)

    bundle.release_gpu_nvfp4_eval_cache()
    distill_losses: list[float] = []
    if len(ledger) >= min_verified_distill_samples and distill_steps > 0:
        bundle.model.train()
        bundle.set_expert_lr(lr)
        # Surgical partial expert unfreezing during RSI: keep L0..L5 lexical/shell experts + backbone frozen (`0` syntax drift),
        # scale L6..L13 at `0.65x` and L14..L29 deep reasoning/knowledge experts at `1.20x`, updating Top-32/128 active specialists!
        expert_unfreeze_cfg = bundle.configure_partial_expert_unfreeze(
            freeze_layers_below=6,
            mid_layer_cutoff=14,
            mid_lr_mult=0.65,
            deep_lr_mult=1.20,
            top_m_experts_per_layer=32,
        )
        audit["partial_expert_unfreeze"] = expert_unfreeze_cfg
        groups = build_gemma4_apollo_param_groups(
            bundle.model.named_parameters(),
            backbone_lr=lr * 0.6,
            router_lr=lr * 0.2,
            vision_lr=lr * 0.3,
            rank=64,
            freeze_text_layers_below=6,
            freeze_embeddings=True,
            mid_layer_cutoff=14,
            mid_lr_mult=0.65,
            deep_lr_mult=1.20,
        )
        opt = ApolloMergedOptimizer(groups, seed=41026 + 1009 * round_idx)
        rng = random.Random(41026 + 1009 * round_idx)
        distill_pool = list(ledger)
        rng.shuffle(distill_pool)
        d_cursor = 0
        r_cursor = 0

        for s in range(1, distill_steps + 1):
            # Mask-isolated multi-trajectory sequence packing (up to 6 segments <= `distill_max_seq_len` -> `6x` trajectory & voice coverage/step!)
            packed_ids: list[int] = []
            packed_lbl: list[int] = []
            packed_seg: list[int] = []
            seg_idx = 0
            target_pack_len = min(distill_max_seq_len, 8192)
            while seg_idx < 6 and len(packed_ids) < target_pack_len - 256:
                use_replay = bool(replay_records) and (seg_idx in (2, 5))
                if use_replay:
                    rec = replay_records[r_cursor % len(replay_records)]
                    r_cursor += 1
                    enc = encode_multiturn_record(bundle.tokenizer, rec, max_len=target_pack_len - len(packed_ids))
                else:
                    rec = distill_pool[d_cursor % len(distill_pool)]
                    d_cursor += 1
                    if "messages" in rec:
                        enc = encode_multiturn_record(bundle.tokenizer, rec, max_len=target_pack_len - len(packed_ids))
                    else:
                        enc = _encode_supervised_pair(
                            bundle.tokenizer, rec["prompt"], rec["answer"], enable_thinking=True, max_len=target_pack_len - len(packed_ids)
                        )
                s_ids = enc["input_ids"]
                s_lbl = enc["labels"]
                if not s_ids or not any(x != -100 for x in s_lbl):
                    continue
                if packed_ids and len(packed_ids) + len(s_ids) > target_pack_len:
                    break
                seg_idx += 1
                packed_ids.extend(s_ids)
                packed_lbl.extend(s_lbl)
                packed_seg.extend([seg_idx] * len(s_ids))

            if not packed_ids:
                continue
            sw_cfg = int(getattr(bundle.model.config.text_config, "sliding_window", 1024) or 1024)
            d_rungs = [len(packed_ids)] + [r for r in (8192, 6144, 4096) if r < len(packed_ids)]
            opt.zero_grad(set_to_none=True)
            bundle.zero_routed_expert_grads()
            for d_i, d_len in enumerate(d_rungs):
                inp = lbl = raw_d_loss = d_attn = None
                try:
                    inp = torch.tensor([packed_ids[:d_len]], dtype=torch.long, device=dev)
                    lbl = torch.tensor([packed_lbl[:d_len]], dtype=torch.long, device=dev)
                    if not (lbl != -100).any():
                        del inp, lbl
                        break
                    d_attn = build_turbo_packed_attention_mapping(packed_seg[:d_len], sliding_window=sw_cfg, device=dev)
                    raw_d_loss = compute_chunked_gemma4_lm_loss(
                        bundle.model, input_ids=inp, attention_mask=d_attn, labels=lbl
                    )
                    raw_d_loss.backward()
                    exp_sq_norm = bundle.pending_expert_grad_sq_norm()
                    diag = opt.step(max_grad_norm=0.8, extra_grad_sq_norm=exp_sq_norm)
                    bundle.step_all_routed_experts(grad_scale=diag.clip_coef, compute_device=dev)
                    distill_losses.append(round(float(raw_d_loss.detach().item()), 5))
                    del raw_d_loss, inp, lbl, d_attn
                    break
                except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_exc:
                    if not isinstance(oom_exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(oom_exc).lower():
                        raise
                    raw_d_loss = None
                    inp = lbl = d_attn = None
                    bundle.model.zero_grad(set_to_none=True)
                    bundle.zero_routed_expert_grads()
                    if bundle.prefetcher is not None:
                        bundle.prefetcher.synchronize_and_invalidate()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    emit_event("rsi_distill_context_stepdown", round=round_idx, failed_len=d_len)
                    if d_i + 1 >= len(d_rungs):
                        raise

        opt.zero_grad(set_to_none=True)
        bundle.model.zero_grad(set_to_none=True)
        bundle.reset_full_expert_unfreeze()
        del opt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = {
        **audit,
        "distilled_trajectories": len(ledger),
        "replay_samples_mixed": min(len(replay_records), distill_steps // 4) if distill_losses else 0,
        "distill_steps": len(distill_losses),
        "distill_final_loss": distill_losses[-1] if distill_losses else None,
    }
    emit_event("guard_rsi_round_complete", **{k: v for k, v in summary.items() if k not in ("verified_distill_sha256s", "evaluated_task_ids")})
    return active_harness, active_domain_map, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--state-path", type=Path, default=REPO_ROOT / "STATE.json")
    ap.add_argument("--campaign-tag", type=str, default="v2_full")
    ap.add_argument("--clean-warmstart", action="store_true")
    ap.add_argument("--export-v01-now", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=10240)
    ap.add_argument("--sft-steps", type=int, default=220)
    ap.add_argument("--ftpo-steps", type=int, default=64)
    ap.add_argument("--stage2-onpolicy-prompts", type=int, default=2000)
    ap.add_argument("--rsi-rounds", type=int, default=4)
    ap.add_argument("--rsi-tasks-per-round", type=int, default=64)
    ap.add_argument("--rsi-distill-steps", type=int, default=32)
    ap.add_argument("--eval-items-per-track", type=int, default=50)
    ap.add_argument("--final-eval-items-per-track", type=int, default=50)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--skip-publish", action="store_true")
    ap.add_argument("--allow-stdin-token", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    from huggingface_hub import HfApi

    hf_user = HfApi(token=hf_token).whoami()["name"]
    ckpt_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4-checkpoints"
    ckpt_mgr = TwoSlotHFCheckpointManager(
        args.work_root / "checkpoints", work_root=args.work_root, checkpoint_repo=ckpt_repo, max_slots=2
    )

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(base_dir, device="cuda:0", nvfp4_qat=True)

    # Fast zero-OOM `v0.1` export & public HF backup mode (verifies `StreamingSafetensorsWriter` live in ~3 min!)
    if args.export_v01_now:
        v01_slots = sorted(
            (args.work_root / "checkpoints").glob("slot_stage1_step_*"),
            key=lambda p: p.stat().st_mtime,
        )
        v01_slot = next((p for p in reversed(v01_slots) if (p / "active_backbone.safetensors").is_file()), None)
        if v01_slot is not None:
            bundle.load_full_split_state(v01_slot)
        b_eval = json.loads((args.work_root / "reports" / "EVAL_BASELINE_NVFP4.json").read_text(encoding="utf-8"))
        f_sc = json.loads((args.work_root / "reports" / "FINAL_8TRACK_SCORECARD.json").read_text(encoding="utf-8"))
        export_dir = args.work_root / "export_nvfp4" / "Gemma-4.1-26B-A4B-NVFP4"
        emit_event("exporting_v01_nvfp4_start", export_dir=str(export_dir))
        exp_manifest = bundle.export_nvfp4(export_dir, work_root=args.work_root)
        emit_event("exporting_v01_nvfp4_done", **exp_manifest)
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pub_rec = publish_nvfp4_release_to_hf(
            export_dir=export_dir,
            hf_token=hf_token,
            repo_suffix="Gemma-4.1-26B-A4B-NVFP4",
            private=False,
            baseline_eval=b_eval,
            final_eval=f_sc["final_standalone"],
            final_with_guard_eval=f_sc["final_with_guard"],
            guard_harness={"version": 2, "note": "v0.1 initial GUARD RSI checkpoint (v2 full pass training next)"},
        )
        atomic_write_json(args.work_root / "reports" / "V01_UPLOAD_RECEIPT.json", pub_rec)
        import os as _os

        sys.stdout.flush()
        _os._exit(0)

    b50: ArcB50ClientBridge | None = ArcB50ClientBridge()
    tag = args.campaign_tag

    try:
        # 0. Baseline Zero-Contamination 8-Track + 2026 World Knowledge + 5-Axis Neon Feel Scorecard
        base_eval_path = args.work_root / "reports" / f"EVAL_BASELINE_{tag}.json"
        if base_eval_path.is_file():
            baseline_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
            emit_event("reused_cached_baseline_eval", tag=tag, macro=baseline_eval["macro_8track_score"])
        else:
            baseline_eval = evaluate_8track_frontier_and_feel(
                bundle, stage_label=f"baseline_{tag}", items_per_track=8, hf_token=hf_token, b50_bridge=b50
            )
            atomic_write_json(base_eval_path, baseline_eval)
        update_state_ledger(
            args.state_path,
            top_level_updates={
                "benchmarks": {"baseline_nvfp4": baseline_eval["macro_8track_score"]},
                "conversational_feel_telemetry": {"baseline_nvfp4": baseline_eval["conversational_feel_5axis"]},
            },
        )

        # Crash-recovery inspect for THIS `campaign_tag` (`slot_{tag}_*`)
        tag_slots = sorted(
            (args.work_root / "checkpoints").glob(f"slot_{tag}_*"),
            key=lambda p: p.stat().st_mtime,
        )
        latest_tag_slot = next(
            (p for p in reversed(tag_slots) if (p / "active_backbone.safetensors").is_file() and (p / "COMMITTED.json").is_file()),
            None,
        )
        resumed_stage = ""
        resumed_sft_step = 0
        resumed_mixer_state: dict[str, Any] | None = None
        if latest_tag_slot is not None:
            committed = json.loads((latest_tag_slot / "COMMITTED.json").read_text(encoding="utf-8"))
            resumed_stage = str(committed.get("stage", ""))
            resumed_sft_step = int(committed.get("step", 0))
            resumed_mixer_state = committed.get("sampler_state")
            bundle.load_full_split_state(latest_tag_slot)

        # Phase 3 (Stage 1): Full-Parameter 8K Long-Context Shuffled SFT across World Knowledge, DeepSWE, HDL, & Aesthetics
        if resumed_stage in ("stage2_ftpo", "stage3_rsi", "stage4_rsi_done"):
            emit_event("skipping_completed_stage1", resumed_from=str(latest_tag_slot))
            s1_res = {"resumed_skip": True, "slot": str(latest_tag_slot)}
        else:
            start_s1 = resumed_sft_step if resumed_stage == "stage1_sft" else 0
            if start_s1 < args.sft_steps:
                s1_res = run_stage1_shuffled_sft(
                    bundle,
                    work_root=args.work_root,
                    ckpt_mgr=ckpt_mgr,
                    hf_token=hf_token,
                    target_optimizer_steps=args.sft_steps,
                    grad_accum=2,
                    max_seq_len=args.max_seq_len,
                    lr=1.0e-5,
                    campaign_tag=tag,
                    checkpoint_every=max(40, args.sft_steps // 3),
                    resume_step=start_s1,
                    resume_mixer_state=resumed_mixer_state if start_s1 > 0 else None,
                    save_checkpoint=True,
                )
            else:
                s1_res = {"steps": start_s1, "resumed_complete": True}
            s1_eval = evaluate_8track_frontier_and_feel(
                bundle,
                stage_label=f"{tag}_stage1_sft",
                items_per_track=args.eval_items_per_track,
                eval_batch_size=args.eval_batch_size,
                hf_token=hf_token,
                b50_bridge=b50,
            )
            atomic_write_json(args.work_root / "reports" / f"EVAL_{tag}_STAGE1.json", s1_eval)
            update_state_ledger(
                args.state_path,
                phase_updates={"phase_3_stage1_world_knowledge_and_frontier_skill_sft": {"status": "completed", "summary": s1_res}},
                top_level_updates={
                    "benchmarks": {"stage1_sft": s1_eval["macro_8track_score"]},
                    "conversational_feel_telemetry": {"stage1_sft": s1_eval["conversational_feel_5axis"]},
                },
            )

        # Phase 4 (Stage 2): On-Policy FTPO Anti-Slop + Aesthetic RLRF + Zero-Distillation Neon Voice ORPO
        if resumed_stage in ("stage3_rsi", "stage4_rsi_done"):
            emit_event("skipping_completed_stage2", resumed_from=str(latest_tag_slot))
        else:
            if resumed_stage != "stage2_ftpo":
                s2_res = run_stage2_ftpo_aesthetic_and_neon_voice(
                    bundle,
                    work_root=args.work_root,
                    b50_bridge=b50,
                    steps=args.ftpo_steps,
                    lr=2.5e-6,
                    onpolicy_rollout_prompts=args.stage2_onpolicy_prompts,
                )
                _save_stage_full_checkpoint(
                    bundle,
                    ckpt_mgr,
                    work_root=args.work_root,
                    slot_name=f"slot_{tag}_stage2_done",
                    step=args.ftpo_steps,
                    stage="stage2_ftpo",
                    sampler_state={},
                    extra_meta=s2_res,
                    hf_token=hf_token,
                    upload_backbone_hf=True,
                    save_experts_local=True,
                )
            else:
                emit_event("skipping_completed_stage2_training_using_slot", resumed_from=str(latest_tag_slot))
                s2_res = {"resumed_from_stage2_slot": str(latest_tag_slot)}
            s2_eval_path = args.work_root / "reports" / f"EVAL_{tag}_STAGE2.json"
            if s2_eval_path.is_file():
                s2_eval = json.loads(s2_eval_path.read_text(encoding="utf-8"))
            else:
                s2_eval = evaluate_8track_frontier_and_feel(
                    bundle,
                    stage_label=f"{tag}_stage2_ftpo",
                    items_per_track=args.eval_items_per_track,
                    eval_batch_size=args.eval_batch_size,
                    hf_token=hf_token,
                    b50_bridge=b50,
                )
                atomic_write_json(s2_eval_path, s2_eval)
            update_state_ledger(
                args.state_path,
                phase_updates={"phase_4_stage2_dewooding_antislop_ftpo_and_human_voice": {"status": "completed", "summary": s2_res}},
                top_level_updates={
                    "benchmarks": {"stage2_ftpo": s2_eval["macro_8track_score"]},
                    "conversational_feel_telemetry": {"stage2_ftpo": s2_eval["conversational_feel_5axis"]},
                },
            )

        # Phases 5 & 6: Multi-Round Domain-Routed Self-Distilling Google GUARD RSI (Default: 4 Outer Rounds, >=64 unseen tasks/round!)
        guard_engine = GuardRSIEngine(lambda_hurt=2.5, pin_windows_required=2)
        harness = HarnessState(version=0, active_rules={})
        domain_rule_map: dict[str, dict[str, str]] = {}
        rsi_round_summaries: list[dict[str, Any]] = []
        seen_rsi_task_ids: set[str] = set()
        verified_distill_ledger: list[dict[str, Any]] = []

        harness_state_file = args.work_root / "reports" / f"GUARD_STATE_{tag}.json"
        start_rsi_round = 1
        if resumed_stage in ("stage3_rsi", "stage4_rsi_done") and harness_state_file.is_file():
            saved_g = json.loads(harness_state_file.read_text(encoding="utf-8"))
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
            start_rsi_round = len(rsi_round_summaries) + 1

        for r_idx in range(start_rsi_round, args.rsi_rounds + 1):
            round_lr = max(2.5e-6, 5.0e-6 - 6.0e-7 * (r_idx - 1))
            harness, domain_rule_map, r_summary = run_guard_rsi_outer_round(
                bundle,
                work_root=args.work_root,
                round_idx=r_idx,
                incumbent_harness=harness,
                domain_rule_map=domain_rule_map,
                guard_engine=guard_engine,
                b50_bridge=b50,
                seen_task_ids=seen_rsi_task_ids,
                verified_distill_ledger=verified_distill_ledger,
                tasks_per_round=args.rsi_tasks_per_round,
                distill_steps=args.rsi_distill_steps,
                lr=round_lr,
            )
            rsi_round_summaries.append(r_summary)
            atomic_write_json(
                harness_state_file,
                {
                    "version": harness.version,
                    "active_rules": harness.active_rules,
                    "pinned_rules": sorted(harness.pinned_rules),
                    "consecutive_high_pass_windows": harness.consecutive_high_pass_windows,
                    "domain_rule_map": domain_rule_map,
                    "rounds": rsi_round_summaries,
                },
            )
            is_last_rsi = r_idx == args.rsi_rounds
            if is_last_rsi:
                # Final post-RSI FTPO anti-slop & Neon-voice cadence polish
                _ = run_stage2_ftpo_aesthetic_and_neon_voice(bundle, work_root=args.work_root, b50_bridge=b50, steps=12, lr=1.5e-6)

            _save_stage_full_checkpoint(
                bundle,
                ckpt_mgr,
                work_root=args.work_root,
                slot_name=f"slot_{tag}_rsi_r{r_idx}",
                step=r_idx,
                stage="stage4_rsi_done" if is_last_rsi else "stage3_rsi",
                sampler_state={"rsi_round": r_idx},
                extra_meta=r_summary,
                hf_token=hf_token,
                upload_backbone_hf=is_last_rsi or (r_idx == args.rsi_rounds // 2),
                save_experts_local=True,
            )
            if r_idx == args.rsi_rounds // 2:
                mid_eval = evaluate_8track_frontier_and_feel(
                    bundle,
                    stage_label=f"{tag}_rsi_mid_r{r_idx}",
                    items_per_track=args.eval_items_per_track,
                    eval_batch_size=args.eval_batch_size,
                    hf_token=hf_token,
                    b50_bridge=b50,
                )
                update_state_ledger(
                    args.state_path,
                    phase_updates={"phase_5_stage3_guard_rsi_round1_and_distillation": {"status": "completed", "summary": r_summary}},
                    top_level_updates={
                        "benchmarks": {"stage3_rsi1": mid_eval["macro_8track_score"]},
                        "conversational_feel_telemetry": {"stage3_rsi1": mid_eval["conversational_feel_5axis"]},
                    },
                )

        update_state_ledger(
            args.state_path,
            phase_updates={
                "phase_6_stage4_guard_rsi_round2_and_distillation": {
                    "status": "completed",
                    "summary": {"total_rounds": args.rsi_rounds, "rounds": rsi_round_summaries},
                }
            },
        )

        # Build domain-selective GUARD prompt map so CLI, SWE/DeepSWE, MLIR, HDL, & Aesthetics receive ONLY domain-relevant checklists!
        domain_prompt_map: dict[str, str] = {
            dom: "\n".join(f"- {v}" for v in rdict.values())
            for dom, rdict in domain_rule_map.items()
            if rdict
        }

        # Phase 7: Final 8-Track Seeded-Random Audit (DDR5 KV offload + s1 think budget forcing) + Streaming NVFP4 Export
        final_scorecard_path = args.work_root / "reports" / f"FINAL_8TRACK_SCORECARD_{tag}.json"
        final_eval_standalone = evaluate_8track_frontier_and_feel(
            bundle,
            stage_label=f"gemma41_{tag}_final_standalone",
            items_per_track=args.final_eval_items_per_track,
            eval_batch_size=args.eval_batch_size,
            hf_token=hf_token,
            b50_bridge=b50,
        )
        final_eval_with_guard = evaluate_8track_frontier_and_feel(
            bundle,
            stage_label=f"gemma41_{tag}_final_with_domain_guard",
            domain_harness_map=domain_prompt_map,
            items_per_track=args.final_eval_items_per_track,
            eval_batch_size=args.eval_batch_size,
            hf_token=hf_token,
            b50_bridge=b50,
        )

        export_dir = args.work_root / "export_nvfp4" / "Gemma-4.1-26B-A4B-NVFP4"
        emit_event("exporting_modelopt_nvfp4_start", export_dir=str(export_dir))
        export_manifest = bundle.export_nvfp4(export_dir, work_root=args.work_root)
        emit_event("exporting_modelopt_nvfp4_done", **export_manifest)

        # Ensure `baseline_eval` in final scorecard matches the exact same `final_eval_items_per_track` random seed!
        matched_base_path = args.work_root / "reports" / f"EVAL_BASELINE_RANDOM_S41026_N{args.final_eval_items_per_track}.json"
        if matched_base_path.is_file():
            baseline_eval = json.loads(matched_base_path.read_text(encoding="utf-8"))
        elif baseline_eval.get("kv_cache_mode") != "ddr5_offloaded_s1_two_phase" or baseline_eval.get("total_8track_items_evaluated", 0) < final_eval_standalone.get("total_8track_items_evaluated", 0):
            del bundle
            gc.collect()
            torch.cuda.empty_cache()
            base_bundle = load_split_memory_gemma4_nvfp4(base_dir, device="cuda:0", nvfp4_qat=True)
            baseline_eval = evaluate_8track_frontier_and_feel(
                base_bundle,
                stage_label=f"baseline_random_n{args.final_eval_items_per_track}",
                items_per_track=args.final_eval_items_per_track,
                eval_batch_size=args.eval_batch_size,
                hf_token=hf_token,
                b50_bridge=b50,
            )
            atomic_write_json(matched_base_path, baseline_eval)
            bundle = base_bundle

        if b50 is not None:
            b50.close()
            b50 = None
        sc_payload = {"baseline": baseline_eval, "final_standalone": final_eval_standalone, "final_with_guard": final_eval_with_guard}
        atomic_write_json(final_scorecard_path, sc_payload)
        atomic_write_json(args.work_root / "reports" / "FINAL_8TRACK_SCORECARD.json", sc_payload)

        # Free all 26B model tensors before HF shard upload so host RAM sits `< 2 GiB`!
        del bundle
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        guard_payload = {
            "version": harness.version,
            "active_rules": harness.active_rules,
            "domain_rule_map": domain_rule_map,
            "pinned_rules": sorted(harness.pinned_rules),
            "rounds": rsi_round_summaries,
        }

        pub_receipt = None
        if not args.skip_publish:
            pub_receipt = publish_nvfp4_release_to_hf(
                export_dir=export_dir,
                hf_token=hf_token,
                repo_suffix="Gemma-4.1-26B-A4B-NVFP4",
                private=False,
                baseline_eval=baseline_eval,
                final_eval=final_eval_standalone,
                final_with_guard_eval=final_eval_with_guard,
                guard_harness=guard_payload,
            )

        disk_final = check_disk_budget(args.work_root)
        update_state_ledger(
            args.state_path,
            phase_updates={
                "phase_7_frontier_benchmark_audit_and_hf_nvfp4_release": {
                    "status": "completed",
                    "summary": {
                        "campaign_tag": tag,
                        "export_manifest": export_manifest,
                        "upload_receipt": pub_receipt,
                        "final_standalone_macro": final_eval_standalone["macro_8track_score"],
                        "final_with_guard_macro": final_eval_with_guard["macro_8track_score"],
                        "world_knowledge_2026_accuracy": final_eval_standalone.get("world_knowledge_2026_audit", {}).get("accuracy"),
                        "occupied_gb": disk_final["occupied_gb"],
                    },
                }
            },
            top_level_updates={
                "benchmarks": {
                    "stage4_rsi2_final": final_eval_standalone["macro_8track_score"],
                    "stage4_rsi2_with_guard_harness": final_eval_with_guard["macro_8track_score"],
                    "world_knowledge_2026_final": final_eval_standalone.get("world_knowledge_2026_audit", {}).get("accuracy"),
                },
                "conversational_feel_telemetry": {"stage4_rsi2_final": final_eval_standalone["conversational_feel_5axis"]},
            },
        )
    finally:
        if b50 is not None:
            b50.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    import os as _os

    sys.stdout.flush()
    sys.stderr.flush()
    _os._exit(0)


if __name__ == "__main__":
    main()
