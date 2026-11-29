#!/usr/bin/env python3
"""Pure-Compute Zero-Waste Google Colab (`300 CU` A100 / H100) Long-Horizon Relay Trainer.

Engineered so **100% of Colab Compute Units go strictly into Tensor Core training**:
- Auto-tiers 3D expert residency (`30/30` layers in HBM on `80GB` A100/H100 -> `0` PCIe traffic;
  `18/30` layers in HBM on `40GB` A100; automatic `SM80` Ampere compatibility).
- Auto-selects long-horizon sequence length (`24,576` on H100 80GB, `16,384` on A100 80GB, `12,288` on A100 40GB)
  so multi-file `DeepSWE` patches and all `36,385` Entigraph 2025-2026 World Knowledge records train across
  full epochs!
- Skips all CPU-bound Verilator/Playwright/Benchmark sandboxes on Colab (`0` CU wasted on CPU waits).
- Periodically stream-uploads resumable full-26B split checkpoints (`active_backbone.safetensors` +
  `routed_experts_master.safetensors` + `WindowedSampleMixer` `COMMITTED.json` cursor) to private
  `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-checkpoints/colab_v3_long` every `--save-every-minutes` and cleanly
  exits before Colab's 24h timeout (`--max-wall-hours`) or `SIGINT`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datetime import datetime, timezone
from gemma41.apollo_optimizer import ApolloMergedOptimizer, build_gemma4_apollo_param_groups
from gemma41.common import atomic_write_json, emit_event, resolve_hf_token


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
from gemma41.full_gemma4_loader import LoadedSplitGemma4Bundle, load_split_memory_gemma4_nvfp4
from gemma41.rolling_shuffle import (
    WindowedSampleMixer,
    interleave_macrobatch_anti_burst,
    pack_tokenized_samples_mask_isolated,
)
from gemma41.turbo_engine import (
    build_turbo_packed_attention_mapping,
    enable_selective_gemma4_checkpointing,
    fused_softcapped_gemma4_lm_loss,
)


def _encode_pair(tokenizer: Any, prompt: str, answer: str, *, enable_thinking: bool, max_len: int) -> dict[str, list[int]]:
    msgs_p = [{"role": "user", "content": prompt}]
    msgs_f = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    try:
        p_txt = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
        f_txt = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False, enable_thinking=enable_thinking)
    except TypeError:
        p_txt = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
        f_txt = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    f_ids = tokenizer.encode(f_txt, add_special_tokens=False)[:max_len]
    plen = min(len(p_ids), len(f_ids))
    return {"input_ids": f_ids, "labels": [-100] * plen + f_ids[plen:]}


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


def _detect_colab_gpu_profile(allow_small_gpu: bool) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected! Switch Colab Runtime to G4 (RTX PRO 6000), H100, or A100.")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    vram_gib = props.total_memory / (1024**3)
    sm_count = int(props.multi_processor_count)
    name = props.name
    cc = (props.major, props.minor)

    if vram_gib < 35.0 and not allow_small_gpu:
        raise RuntimeError(
            f"Detected `{name}` ({vram_gib:.1f} GiB). Do NOT spend your 300 CU on T4/L4! "
            "Provision `--gpu G4` (RTX PRO 6000 Blackwell 96GB), `H100`, or `A100`."
        )

    # First-class Colab `G4` tier: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, 188 SMs, SM120 GB202)
    if vram_gib >= 85.0 and cc >= (10, 0):
        return {
            "tier": "g4_rtx_pro_6000_blackwell_96gb",
            "gpu": name,
            "vram_gib": round(vram_gib, 1),
            "sm_count": sm_count,
            "cc": cc,
            "hbm_layers": 30,
            "max_seq_len": 24576,
            "grad_accum": 2,
            "zero_recompute_below_seq": 8192,
        }
    if vram_gib >= 65.0 and cc >= (9, 0):
        return {"tier": "h100_80gb", "gpu": name, "vram_gib": round(vram_gib, 1), "sm_count": sm_count, "cc": cc, "hbm_layers": 30, "max_seq_len": 20480, "grad_accum": 2, "zero_recompute_below_seq": 6144}
    if vram_gib >= 65.0:
        return {"tier": "a100_80gb", "gpu": name, "vram_gib": round(vram_gib, 1), "sm_count": sm_count, "cc": cc, "hbm_layers": 30, "max_seq_len": 16384, "grad_accum": 2, "zero_recompute_below_seq": 0}
    if vram_gib >= 35.0:
        return {"tier": "a100_40gb", "gpu": name, "vram_gib": round(vram_gib, 1), "sm_count": sm_count, "cc": cc, "hbm_layers": 18, "max_seq_len": 12288, "grad_accum": 2, "zero_recompute_below_seq": 0}
    return {"tier": "small_gpu", "gpu": name, "vram_gib": round(vram_gib, 1), "sm_count": sm_count, "cc": cc, "hbm_layers": 0, "max_seq_len": 8192, "grad_accum": 2, "zero_recompute_below_seq": 0}


def _save_and_push_colab_checkpoint(
    bundle: LoadedSplitGemma4Bundle,
    *,
    slot_dir: Path,
    ckpt_repo: str,
    subfolder: str,
    hf_token: str,
    step: int,
    sampler_state: dict[str, Any],
    metrics: dict[str, Any],
    include_experts_hf: bool,
    is_final: bool = False,
) -> None:
    from huggingface_hub import HfApi

    t0 = time.monotonic()
    slot_dir.mkdir(parents=True, exist_ok=True)
    sizes = bundle.save_full_split_state(slot_dir, include_experts=True)
    committed = {
        "committed_at": utc_now_iso(),
        "stage": "colab_v3_long_sft",
        "step": step,
        "sampler_state": sampler_state,
        "metrics": metrics,
        "sizes": sizes,
    }
    atomic_write_json(slot_dir / "COMMITTED.json", committed)

    api = HfApi(token=hf_token)

    def _do_upload(reset_repo_first: bool, upload_full: bool) -> None:
        if reset_repo_first:
            try:
                api.delete_repo(repo_id=ckpt_repo, repo_type="model", missing_ok=True)
                time.sleep(2.0)
            except Exception:
                pass
        api.create_repo(repo_id=ckpt_repo, repo_type="model", private=True, exist_ok=True)
        ignore = [] if upload_full else ["routed_experts_master.safetensors"]
        api.upload_folder(
            repo_id=ckpt_repo,
            repo_type="model",
            folder_path=str(slot_dir),
            path_in_repo=subfolder.strip("/"),
            ignore_patterns=ignore,
            commit_message=f"Colab v3_long step {step} ({'full 26B' if upload_full else 'backbone+cursor'})",
        )

    # Proactive HF Xet private-quota guard (`100 GB` free tier): since `super_squash_history` does not
    # immediately GC Xet `used_storage`, rotate `ckpt_repo` cleanly whenever `include_experts_hf` is True
    # or `used_storage >= 52 GB`, uploading full 26B (`32.5 GB` total -> `>35 GB` quota headroom!).
    need_repo_reset = bool(include_experts_hf)
    if not need_repo_reset:
        try:
            mi = api.model_info(ckpt_repo, files_metadata=True)
            used_gb = float(getattr(mi, "used_storage", 0) or 0) / 1e9
            if used_gb >= 52.0:
                need_repo_reset = True
                include_experts_hf = True
        except Exception:
            pass

    try:
        _do_upload(reset_repo_first=need_repo_reset, upload_full=include_experts_hf)
        emit_event(
            "colab_checkpoint_synced",
            step=step,
            repo=ckpt_repo,
            subfolder=subfolder,
            uploaded_full_26b=include_experts_hf,
            repo_reset=need_repo_reset,
            sync_s=round(time.monotonic() - t0, 1),
        )
    except Exception as first_exc:
        emit_event("colab_checkpoint_upload_retrying_with_reset", step=step, error=str(first_exc)[:200])
        try:
            _do_upload(reset_repo_first=True, upload_full=True)
            emit_event(
                "colab_checkpoint_synced",
                step=step,
                repo=ckpt_repo,
                subfolder=subfolder,
                uploaded_full_26b=True,
                repo_reset=True,
                sync_s=round(time.monotonic() - t0, 1),
            )
        except Exception as retry_exc:
            if is_final:
                # Final fallback: try backbone+cursor alone after reset so final step is never lost!
                _do_upload(reset_repo_first=True, upload_full=False)
                emit_event(
                    "colab_checkpoint_synced",
                    step=step,
                    repo=ckpt_repo,
                    subfolder=subfolder,
                    uploaded_full_26b=False,
                    repo_reset=True,
                    sync_s=round(time.monotonic() - t0, 1),
                )
            else:
                emit_event("colab_checkpoint_sync_warning_continuing", step=step, error=str(retry_exc)[:240])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--allow-stdin-token", action="store_true")
    ap.add_argument("--allow-small-gpu", action="store_true")
    ap.add_argument("--target-steps", type=int, default=2200)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = auto-select by GPU tier (24K on G4/H100, 16K on A100 80GB)")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto-select by GPU tier")
    ap.add_argument("--lr", type=float, default=8.0e-6)
    ap.add_argument("--save-every-minutes", type=float, default=30.0)
    ap.add_argument("--full-26b-upload-every-steps", type=int, default=250)
    ap.add_argument("--max-wall-hours", type=float, default=23.0)
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v3_long")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    if not hf_token:
        raise RuntimeError("HF_TOKEN required for private checkpoint sync.")

    from huggingface_hub import HfApi

    hf_user = HfApi(token=hf_token).whoami()["name"]
    ckpt_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4-checkpoints"

    # Unlock full Tensor Core TF32 + Flash/MemEfficient SDPA paths on Blackwell GB202 / Hopper
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)

    prof = _detect_colab_gpu_profile(args.allow_small_gpu)
    max_seq_len = int(args.max_seq_len) if args.max_seq_len > 0 else int(prof["max_seq_len"])
    grad_accum = int(args.grad_accum) if args.grad_accum > 0 else int(prof["grad_accum"])
    use_grad_ckpt = max_seq_len > int(prof.get("zero_recompute_below_seq", 0))
    emit_event(
        "colab_gpu_profile_locked",
        **{**prof, "effective_max_seq_len": max_seq_len, "effective_grad_accum": grad_accum, "gradient_checkpointing": use_grad_ckpt},
    )

    stop_requested = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        emit_event("graceful_stop_signal_received", signal=signum)
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    base_dir = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    bundle = load_split_memory_gemma4_nvfp4(
        base_dir,
        device="cuda:0",
        expert_lr=args.lr,
        nvfp4_qat=True,
        gradient_checkpointing=use_grad_ckpt,
        hbm_resident_layers=int(prof["hbm_layers"]),
    )
    unckpt_sliding_layers = 0
    if use_grad_ckpt and prof["tier"] == "g4_rtx_pro_6000_blackwell_96gb":
        unckpt_sliding_layers = enable_selective_gemma4_checkpointing(bundle.model, uncheckpointed_sliding_layers=20)
        emit_event("colab_selective_checkpointing_configured", uncheckpointed_sliding_layers=unckpt_sliding_layers, checkpointed_layers=30 - unckpt_sliding_layers)
    sw_cfg = int(getattr(bundle.model.config.text_config, "sliding_window", 1024) or 1024)

    slot_dir = args.work_root / "checkpoints" / f"slot_{args.ckpt_subfolder.strip('/')}"
    resume_step = 0
    resume_mixer_state: dict[str, Any] | None = None
    if (slot_dir / "COMMITTED.json").is_file() and (slot_dir / "active_backbone.safetensors").is_file():
        committed = json.loads((slot_dir / "COMMITTED.json").read_text(encoding="utf-8"))
        resume_step = int(committed.get("step", 0))
        resume_mixer_state = committed.get("sampler_state")
        bundle.load_full_split_state(slot_dir)

    shards_dir = args.work_root / "rolling_shards"
    catalog = json.loads((shards_dir / "CATALOG.json").read_text(encoding="utf-8"))
    mixer = WindowedSampleMixer(catalog, seed=41026, epoch=0, window_shards=8, state=resume_mixer_state)

    dev = torch.device("cuda:0")
    bundle.model.train()
    bundle.set_expert_lr(args.lr)
    groups = build_gemma4_apollo_param_groups(
        bundle.model.named_parameters(),
        backbone_lr=args.lr,
        router_lr=args.lr * 0.3,
        vision_lr=args.lr * 0.3,
        rank=64,
    )
    opt = ApolloMergedOptimizer(groups, seed=41026 + resume_step)

    step = resume_step
    t_run_start = time.monotonic()
    t_last_save = t_run_start
    cached_win_key: tuple[str, ...] | None = None
    shard_rows: dict[tuple[str, int], dict[str, Any]] = {}
    total_trained_tokens = 0
    recent_losses: list[float] = []

    while step < args.target_steps and not stop_requested:
        t_step = time.monotonic()
        if (t_step - t_run_start) >= args.max_wall_hours * 3600.0:
            emit_event("colab_wall_clock_guard_triggered", hours=args.max_wall_hours, step=step)
            break

        if mixer.remaining() < grad_accum * 6:
            next_epoch = (step // max(1, 1800)) + 1
            mixer = WindowedSampleMixer(catalog, seed=41026 + next_epoch * 1009, epoch=next_epoch, window_shards=8)

        win_shards = mixer.current_window_shards()
        win_key = tuple(win_shards)
        if win_key != cached_win_key:
            shard_rows = _load_shard_rows(shards_dir, win_shards)
            cached_win_key = win_key

        mb_id = f"colab_v3_step_{step + 1}"
        meta_batch = mixer.issue(mb_id, count=min(max(grad_accum * 8, 24), mixer.remaining()))
        tok_pool: list[dict[str, Any]] = []
        for m in meta_batch:
            rec = shard_rows.get((m["shard_id"], int(m["row_index"])))
            if rec is None:
                continue
            enc = _encode_pair(
                bundle.tokenizer,
                rec["prompt"],
                rec["answer"],
                enable_thinking=bool(rec.get("enable_thinking", True)),
                max_len=max_seq_len,
            )
            if sum(1 for x in enc["labels"] if x != -100) >= 8:
                tok_pool.append({"sample_id": m["sample_id"], "domain": m["domain"], "input_ids": enc["input_ids"], "labels": enc["labels"]})

        packed = pack_tokenized_samples_mask_isolated(
            tok_pool, max_seq_len=max_seq_len, pad_token_id=bundle.tokenizer.pad_token_id or 0, seed=41026, pool_idx=step
        )
        interleaved = interleave_macrobatch_anti_burst(packed, grad_accum=grad_accum)[:grad_accum]
        if not interleaved:
            mixer.commit_optimizer_step(step + 1, [mb_id])
            step += 1
            continue

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_toks = 0
        for b in interleaved:
            cur_ids, cur_lbl, cur_pos, cur_seg = b["input_ids"], b["labels"], b["position_ids"], b["segment_ids"]
            used_nonpad = max((idx + 1 for idx, sv in enumerate(cur_seg) if sv > 0), default=0)
            if used_nonpad == 0:
                continue
            aligned_full = min(len(cur_ids), max(128, ((used_nonpad + 127) // 128) * 128))
            base_rungs = [aligned_full] + [r for r in (16384, 12288, 8192) if r < aligned_full]
            # Step down selective uncheckpointed layers (20 -> 10 -> 0) at full 24576 BEFORE ever shrinking seq_len!
            extra_ckpt_retries = 2 if unckpt_sliding_layers > 10 else (1 if unckpt_sliding_layers > 0 else 0)
            rungs = ([aligned_full] * extra_ckpt_retries) + base_rungs
            for r_idx, try_len in enumerate(rungs):
                hit_oom = False
                raw_loss = None
                input_ids = labels = pos_ids = attn_mask = None
                try:
                    s_ids = cur_ids[:try_len]
                    s_lbl = cur_lbl[:try_len]
                    s_pos = cur_pos[:try_len]
                    s_seg = cur_seg[:try_len]
                    if not any(x != -100 for x in s_lbl):
                        break
                    input_ids = torch.tensor([s_ids], dtype=torch.long, device=dev)
                    labels = torch.tensor([s_lbl], dtype=torch.long, device=dev)
                    pos_ids = torch.tensor([s_pos], dtype=torch.long, device=dev)
                    attn_mask = build_turbo_packed_attention_mapping(s_seg, sliding_window=sw_cfg, device=dev)
                    raw_loss = fused_softcapped_gemma4_lm_loss(
                        bundle.model, input_ids=input_ids, attention_mask=attn_mask, labels=labels, position_ids=pos_ids
                    )
                    (raw_loss / len(interleaved)).backward()
                    step_loss += float(raw_loss.detach().item()) / len(interleaved)
                    step_toks += len(s_ids)
                    del raw_loss, input_ids, labels, pos_ids, attn_mask
                    break
                except torch.cuda.OutOfMemoryError:
                    hit_oom = True
                    raw_loss = None
                    input_ids = labels = pos_ids = attn_mask = None
                    if r_idx + 1 >= len(rungs):
                        raise
                # Outside `except:` block so Python drops `sys.exc_info()[2]` traceback frame refs before freeing VRAM!
                if hit_oom:
                    if unckpt_sliding_layers > 10:
                        unckpt_sliding_layers = enable_selective_gemma4_checkpointing(bundle.model, uncheckpointed_sliding_layers=10)
                    elif unckpt_sliding_layers > 0:
                        unckpt_sliding_layers = enable_selective_gemma4_checkpointing(bundle.model, uncheckpointed_sliding_layers=0)
                    elif not use_grad_ckpt and hasattr(bundle.model, "gradient_checkpointing_enable"):
                        bundle.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                        use_grad_ckpt = True
                    if bundle.prefetcher is not None:
                        bundle.prefetcher.synchronize_and_invalidate()
                    gc.collect()
                    torch.cuda.empty_cache()
                    emit_event("colab_oom_stepdown", failed_seq_len=try_len, next_seq_len=rungs[r_idx + 1], grad_ckpt=use_grad_ckpt, unckpt_sliding_layers=unckpt_sliding_layers)

        diag = opt.step(max_grad_norm=0.8)
        bundle.step_all_routed_experts(grad_scale=diag.clip_coef, compute_device=dev)
        mixer.commit_optimizer_step(step + 1, [mb_id])
        step += 1
        total_trained_tokens += step_toks
        recent_losses.append(round(step_loss, 5))
        if len(recent_losses) > 50:
            recent_losses.pop(0)

        now = time.monotonic()
        if step % 10 == 0 or step <= resume_step + 2 or step == args.target_steps:
            dt_s = max(0.01, now - t_step)
            emit_event(
                "colab_v3_long_step",
                step=step,
                target=args.target_steps,
                max_seq_len=max_seq_len,
                loss=round(step_loss, 4),
                grad_norm=round(diag.grad_norm, 4),
                step_s=round(dt_s, 2),
                tok_per_s=round(step_toks / dt_s, 1),
                cum_tokens_m=round(total_trained_tokens / 1e6, 2),
                peak_vram_gb=round(torch.cuda.max_memory_allocated(dev) / (1024**3), 2),
            )

        due_time = (now - t_last_save) >= args.save_every_minutes * 60.0
        due_full = (step % args.full_26b_upload_every_steps == 0)
        if due_time or due_full:
            _save_and_push_colab_checkpoint(
                bundle,
                slot_dir=slot_dir,
                ckpt_repo=ckpt_repo,
                subfolder=args.ckpt_subfolder,
                hf_token=hf_token,
                step=step,
                sampler_state=mixer.state(),
                metrics={"mean_recent_loss": round(sum(recent_losses) / max(1, len(recent_losses)), 4), "cum_tokens": total_trained_tokens},
                include_experts_hf=due_full,
            )
            t_last_save = time.monotonic()

    # Final full 26B checkpoint push (`active_backbone.safetensors` + `routed_experts_master.safetensors`!)
    _save_and_push_colab_checkpoint(
        bundle,
        slot_dir=slot_dir,
        ckpt_repo=ckpt_repo,
        subfolder=args.ckpt_subfolder,
        hf_token=hf_token,
        step=step,
        sampler_state=mixer.state(),
        metrics={"mean_recent_loss": round(sum(recent_losses) / max(1, len(recent_losses)), 4), "cum_tokens": total_trained_tokens, "final": True},
        include_experts_hf=True,
        is_final=True,
    )
    emit_event("colab_v3_long_complete", final_step=step, total_trained_tokens_m=round(total_trained_tokens / 1e6, 2))


if __name__ == "__main__":
    main()
