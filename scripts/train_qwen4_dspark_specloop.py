#!/usr/bin/env python3
"""Train Token-Axis `Qwen4DSparkDrafter` (`5L parallel block + <35us rank-256 Markov + survival B_eff + FR-Spec 32K`)
on `RTX 5070 Ti` (`cuda:1`) directly against our converged `Qwen4-35B-A3B-AsymLoop64` target (ZERO target byte drift!).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine import Qwen4DSparkDrafter, Qwen4Loop64Config, load_surgical_qwen4_nvfp4
from scripts.train_qwen4_omni_rsi import _load_surgical_delta_into_bundle, _tokenize_chat_record


def _calibrate_fr_spec_hot_vocab(tok: Any, shards_dir: Path, hot_size: int = 32768, max_docs: int = 2500) -> torch.Tensor:
    """Count exact token frequencies across `shards_dir` to select Top-32K `FR-Spec` hot vocabulary IDs."""
    counts: collections.Counter[int] = collections.Counter()
    seen = 0
    for sp in sorted(shards_dir.glob("shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                pair = _tokenize_chat_record(tok, rec, 1024)
                if pair is not None:
                    counts.update(pair[0].tolist())
                    seen += 1
                    if seen >= max_docs:
                        break
        if seen >= max_docs:
            break
    vocab_size = int(getattr(tok, "vocab_size", 248320))
    top_ids = [tid for tid, _ in counts.most_common(hot_size) if 0 <= tid < vocab_size]
    used = set(top_ids)
    for tid in range(vocab_size):
        if len(top_ids) >= hot_size:
            break
        if tid not in used:
            top_ids.append(tid)
    return torch.tensor(top_ids[:hot_size], dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill Qwen4 DSpark + FR-Spec 32K Drafter on RTX 5070 Ti")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--surgical-ckpt", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_v2_super_shards")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_dspark_sidecar")
    ap.add_argument("--target-device", type=str, default="cuda:0")
    ap.add_argument("--draft-device", type=str, default="cuda:1")
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--anchors-per-doc", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=41026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    draft_dev = torch.device(args.draft_device if torch.cuda.device_count() > 1 else args.target_device)

    bundle = load_surgical_qwen4_nvfp4(args.model_dir, device=args.target_device, compile_cpu_packed_3d=True)
    ctrl = bundle.attach_loop64_controller(Qwen4Loop64Config(), enable=True)
    if args.surgical_ckpt is not None and args.surgical_ckpt.exists():
        _load_surgical_delta_into_bundle(bundle, args.surgical_ckpt)
    bundle.lm.eval()
    ctrl.eval()
    for p in list(bundle.lm.parameters()) + list(ctrl.parameters()):
        p.requires_grad_(False)

    tok = bundle.tokenizer
    hot_ids = _calibrate_fr_spec_hot_vocab(tok, args.shards_dir, hot_size=32768)
    drafter = Qwen4DSparkDrafter(target_hidden=2048, num_taps=5, d_draft=1536, n_layers=5, markov_rank=256, max_block_size=16, hot_vocab_size=32768).to(draft_dev)
    drafter.hot_vocab_ids.copy_(hot_ids.to(draft_dev))

    # Build fast inverse lookup: full vocab_id -> hot_idx (-1 if cold)
    vocab_size = int(bundle.lm_head.weight.shape[0])
    inv_hot = torch.full((vocab_size,), -1, dtype=torch.long, device=draft_dev)
    inv_hot[drafter.hot_vocab_ids] = torch.arange(32768, dtype=torch.long, device=draft_dev)
    hot_lm_w = bundle.lm_head.weight.detach()[hot_ids.to(args.target_device)].to(device=draft_dev, dtype=torch.float32)

    import math

    opt = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)

    def _lr_lambda(step_i: int) -> float:
        if step_i < max(1, args.warmup_steps):
            return float(step_i + 1) / float(max(1, args.warmup_steps))
        prog = float(step_i - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    recs: list[dict[str, Any]] = []
    for sp in sorted(args.shards_dir.glob("shard_*.jsonl"))[:-1] or sorted(args.shards_dir.glob("shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    recs.append(json.loads(ln))
    rng = random.Random(args.seed)
    rng.shuffle(recs)

    logs: list[dict[str, Any]] = []
    rec_cursor = 0
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        slot0_acc_sum = 0.0
        slot1_acc_sum = 0.0
        docs_used = 0
        # Smooth scheduled sampling: 100% teacher-forced prev_h during first 45% steps -> 50% rollout afterwards
        rollout_prob = 0.0 if step <= int(args.steps * 0.45) else min(0.55, (step - int(args.steps * 0.45)) / max(1, int(args.steps * 0.55)) * 0.55)
        for _ in range(max(1, args.grad_accum)):
            rec = recs[rec_cursor % len(recs)]
            rec_cursor += 1
            pair = _tokenize_chat_record(tok, rec, 640)
            if pair is None or pair[0].numel() < args.block_size + 16:
                continue
            ids = pair[0].unsqueeze(0).to(args.target_device)
            with torch.no_grad():
                h_target_all, tel = bundle.forward_hidden(ids, use_loop64=True)
                taps = tel["taps"]
                tap_list = [taps[k].float().view(1, -1, 4, 2048).mean(dim=2) for k in ("L11", "L23_p1", "L35_p1", "L35_p2_delta")]
                tap_list.append(h_target_all.float())
                fused_all = torch.cat(tap_list, dim=-1).to(draft_dev)
                emb_all = bundle.lm.embed_tokens(ids).float().to(draft_dev)
                h_tgt_dev = h_target_all.float().to(draft_dev)

            seq_len = ids.shape[1]
            n_anc = min(args.anchors_per_doc, seq_len - args.block_size - 10)
            if n_anc < 4:
                continue
            anchors = torch.linspace(8, seq_len - args.block_size - 2, steps=max(4, n_anc)).long()
            fused_anc = fused_all[0, anchors]
            emb_anc = emb_all[0, anchors + 1]

            u_slots = drafter.draft_parallel_features(fused_anc, emb_anc, block_size=args.block_size)
            loss_ce = torch.zeros((), device=draft_dev)
            loss_kl = torch.zeros((), device=draft_dev)
            loss_feat = torch.zeros((), device=draft_dev)
            loss_surv = torch.zeros((), device=draft_dev)
            doc_s0 = 0.0
            doc_s1 = 0.0
            valid_slots = 0
            prev_emb = emb_anc
            prev_h = h_tgt_dev[0, anchors]
            for k in range(args.block_size - 1):
                tgt_full = ids[0, anchors + k + 2].to(draft_dev)
                tgt_hot = inv_hot[tgt_full]
                hot_mask = tgt_hot >= 0
                tgt_h_k = h_tgt_dev[0, anchors + k + 1]
                with torch.no_grad():
                    tgt_logits_32k = F.linear(tgt_h_k, hot_lm_w)
                    tgt_probs_32k = F.softmax(tgt_logits_32k / 1.5, dim=-1)

                logits_32k, surv_p, h_pred = drafter.dspark_markov_step(
                    u_slots[:, k, :], prev_emb, hot_lm_w, prev_hidden=prev_h, return_hidden=True
                )
                decay = 0.80 ** k
                loss_feat = loss_feat + decay * F.smooth_l1_loss(h_pred, tgt_h_k)
                loss_kl = loss_kl + decay * F.kl_div(F.log_softmax(logits_32k / 1.5, dim=-1), tgt_probs_32k, reduction="batchmean") * (1.5 ** 2)
                if bool(hot_mask.any()):
                    loss_ce = loss_ce + decay * F.cross_entropy(logits_32k[hot_mask], tgt_hot[hot_mask])
                    pred_hot = logits_32k.argmax(dim=-1)
                    hit = (pred_hot == tgt_hot).float() * hot_mask.float()
                    loss_surv = loss_surv + decay * F.binary_cross_entropy(surv_p.clamp(1e-5, 1.0 - 1e-5), hit)
                    if k == 0:
                        doc_s0 = float(hit[hot_mask].mean().item())
                    elif k == 1:
                        doc_s1 = float(hit[hot_mask].mean().item())
                    valid_slots += 1
                prev_emb = emb_all[0, anchors + k + 2]
                prev_h = h_pred.detach() if (rollout_prob > 0.0 and rng.random() < rollout_prob) else tgt_h_k

            doc_loss = (0.6 * loss_ce + 0.6 * loss_kl + 1.0 * loss_feat + 0.3 * loss_surv) / max(1, valid_slots)
            (doc_loss / max(1, args.grad_accum)).backward()
            step_loss_sum += float(doc_loss.item())
            slot0_acc_sum += doc_s0
            slot1_acc_sum += doc_s1
            docs_used += 1

        if docs_used == 0:
            continue
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        opt.step()
        sched.step()

        row = {
            "step": step,
            "loss": round(step_loss_sum / docs_used, 4),
            "slot0_top1_acc": round(slot0_acc_sum / docs_used, 4),
            "slot1_top1_acc": round(slot1_acc_sum / docs_used, 4),
            "res_scale": round(float(drafter.res_scale.item()), 4),
            "lr": round(float(sched.get_last_lr()[0]), 6),
        }
        logs.append(row)
        if step == 1 or step % 20 == 0 or step == args.steps:
            print(
                f"[DSpark-FRSpec32K] step={step}/{args.steps} loss={row['loss']:.4f} "
                f"s0={row['slot0_top1_acc']:.4f} s1={row['slot1_top1_acc']:.4f} "
                f"res={row['res_scale']:.3f} lr={row['lr']:.5f}",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(drafter.state_dict(), args.out_dir / "dspark_drafter_frspec32k.pt")
    summary = {
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "steps": len(logs),
        "final_loss": logs[-1]["loss"] if logs else None,
        "peak_slot0_top1_acc": max((r["slot0_top1_acc"] for r in logs), default=0.0),
        "hot_vocab_size": 32768,
        "artifact_path": str(args.out_dir / "dspark_drafter_frspec32k.pt"),
    }
    atomic_write_json(args.out_dir / "dspark_summary.json", summary)
    print(f"[DSpark-FRSpec32K] Done in {summary['elapsed_s']}s | peak_slot0_acc={summary['peak_slot0_top1_acc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
