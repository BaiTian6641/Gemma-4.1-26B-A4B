#!/usr/bin/env python3
"""Held-out evaluation of `AsymLoop-64 (59L)` + Dual-Anchor `SpecLoop-MP (SB3+SB8)` + `DSpark FR-Spec 32K`
against Native 40L on Math/Physics/Silicon reasoning vs Casual Gemini-4 Chat!

Verifies:
  1. `AsymLoop-64 (59L)` & `AsymLoop-64 + SpecLoop-MP` NLL delta vs Native 40L on held-out Math/Physics & Silicon
     prompts vs Casual Chat prompts (zero chat degradation!).
  2. `SpecLoop` MoRD skip ratio and selective `SpecLoop-MP` trigger ratio (`Math/Physics` vs `General Chat`).
  3. `Qwen4DSparkDrafter` (`FR-Spec 32K`) held-out Top-1 acceptance across slots `k=0..6`, mean `B_eff`, and
     exact FR-Spec 32K vocabulary coverage on unseen evaluation records.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine import Qwen4DSparkDrafter, Qwen4Loop64Config, load_surgical_qwen4_nvfp4
from scripts.train_qwen4_omni_rsi import _load_surgical_delta_into_bundle, _tokenize_chat_record

HELD_OUT_MP_SILICON: list[tuple[str, str]] = [
    (
        "Compute the stationary phase asymptotics of I(k) = integral_{-1}^{1} exp(i k x^3 / 3) dx as k -> +infinity.",
        "Near the degenerate saddle x=0, substitute u = k^(1/3) x / 3^(1/3). The leading contribution is 2 * Gamma(1/3) * cos(pi/6) / (3^(2/3) * k^(1/3)) = Gamma(1/3) * sqrt(3) / (3^(2/3) * k^(1/3)).",
    ),
    (
        "A 64-entry OoO ROB in 5nm runs at 3.2 GHz; if branch mispredict rate is 1.5% with 14-cycle refill and base CPI=0.45, what is the effective IPC?",
        "Effective CPI = 0.45 + 0.015 * 14 = 0.66, giving effective IPC = 1 / 0.66 = 1.515 instructions per cycle.",
    ),
    (
        "Derive the hold-time constraint across two positive-edge flops with launch clock latency t_c1, capture latency t_c2, flop t_cd, comb t_comb_min, and flop t_hold.",
        "Hold requires t_c1 + t_cd + t_comb_min >= t_c2 + t_hold, equivalently t_cd + t_comb_min >= t_hold + (t_c2 - t_c1), independent of clock period T.",
    ),
    (
        "Find all real x satisfying x^4 - 4x^3 + 6x^2 - 4x + 1 = 16.",
        "Notice the left side is (x - 1)^4 = 16, so x - 1 = +/- 2, yielding x = 3 or x = -1.",
    ),
    (
        "In a 4-way set-associative 32 KiB L1D cache with 64 B lines and 48-bit physical addresses, compute the number of sets, index bits, offset bits, and tag bits.",
        "Lines = 32768 / 64 = 512; Sets = 512 / 4 = 128 -> 7 index bits, 6 offset bits, and 48 - 7 - 6 = 35 tag bits.",
    ),
    (
        "For a uniform rigid sphere rolling without slipping down an incline of angle theta, find its linear acceleration a.",
        "With I = (2/5) m R^2, energy/torque balance gives m g sin(theta) = (m + I / R^2) a = (7/5) m a, so a = (5/7) g sin(theta).",
    ),
]

HELD_OUT_CASUAL_CHAT: list[tuple[str, str]] = [
    (
        "刚淋雨球鞋湿透了怎么晾干不开胶？",
        "把鞋垫鞋带抽出来，塞满揉松的旧报纸放阴凉通风处吹一晚就行，千万别拿热风筒硬吹，胶水一受热就容易开。",
    ),
    (
        "What's a quick dinner I can make in 15 minutes with eggs and leftover rice?",
        "Scramble the eggs first and pull them out, blast cold rice in hot oil with garlic and scallions, toss the eggs back in with a splash of soy sauce and sesame oil.",
    ),
    (
        "手冲咖啡喝着发涩发苦该往哪边调？",
        "大概率过萃了，先调粗一两格研磨度，或者把水温降两度试试，别一口气全改。",
    ),
    (
        "Should I use FP8 KV cache on a 16GB GPU for a 35B MoE?",
        "Yes, flip FP8 KV on right away. You double context headroom with virtually zero quality hit on Qwen4.",
    ),
]


def _eval_nll_suite(
    bundle: Any,
    pairs: list[tuple[str, str]],
    *,
    use_loop64: bool,
    use_mord_spec: bool = False,
    enable_mp_subloop: bool = True,
    enable_plan_peak: bool = False,
    mp_micro_iters: int = 1,
) -> dict[str, Any]:
    nlls: list[float] = []
    mp_trigs: list[float] = []
    mp_form_trigs: list[float] = []
    plan_trigs: list[float] = []
    mp_iters_ran: list[int] = []
    mord_skips: list[float] = []
    tok = bundle.tokenizer
    with torch.no_grad():
        for u, a in pairs:
            enc = _tokenize_chat_record(tok, {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]}, 1024)
            if enc is None:
                continue
            ids, lbl = enc
            ids_b = ids.unsqueeze(0).to(bundle.device)
            lbl_b = lbl.unsqueeze(0).to(bundle.device)
            h_mix, tel = bundle.forward_hidden(
                ids_b,
                use_loop64=use_loop64,
                use_checkpoint=False,
                use_coat=False,
                use_mord_spec=use_mord_spec,
                enable_mp_subloop=enable_mp_subloop,
                enable_mp_formulation=enable_mp_subloop,
                enable_plan_peak=enable_plan_peak,
                mp_micro_iters=mp_micro_iters,
            )
            loss = bundle.chunked_lm_head_ce_loss(h_mix, lbl_b, chunk_tokens=128)
            nlls.append(float(loss.item()))
            mp_trigs.append(float(tel.get("mp_trigger_ratio", 0.0)))
            mp_form_trigs.append(float(tel.get("mp_form_trigger_ratio", 0.0)))
            plan_trigs.append(float(tel.get("plan_trigger_ratio", 0.0)))
            mp_iters_ran.append(int(tel.get("mp_micro_iters_run", 0)))
            mord_skips.append(float(tel.get("mord_skip_ratio", 0.0)))
    return {
        "count": len(nlls),
        "mean_nll": round(sum(nlls) / max(1, len(nlls)), 5),
        "mean_mp_verify_trigger_ratio": round(sum(mp_trigs) / max(1, len(mp_trigs)), 4),
        "mean_mp_form_trigger_ratio": round(sum(mp_form_trigs) / max(1, len(mp_form_trigs)), 4),
        "mean_plan_trigger_ratio": round(sum(plan_trigs) / max(1, len(plan_trigs)), 4),
        "mean_mp_micro_iters": round(sum(mp_iters_ran) / max(1, len(mp_iters_ran)), 2),
        "mean_mord_skip_ratio": round(sum(mord_skips) / max(1, len(mord_skips)), 4),
    }


def _eval_dspark_heldout(
    bundle: Any,
    dspark_ckpt: Path,
    shards_dir: Path,
    draft_dev: torch.device,
    *,
    block_size: int = 8,
    num_docs: int = 24,
) -> dict[str, Any]:
    drafter = Qwen4DSparkDrafter(
        target_hidden=2048,
        num_taps=5,
        d_draft=1536,
        n_layers=5,
        markov_rank=256,
        max_block_size=16,
        hot_vocab_size=32768,
    ).to(draft_dev)
    drafter.load_state_dict(torch.load(dspark_ckpt, map_location=draft_dev, weights_only=True), strict=False)
    drafter.eval()

    vocab_size = int(bundle.lm_head.weight.shape[0])
    inv_hot = torch.full((vocab_size,), -1, dtype=torch.long, device=draft_dev)
    inv_hot[drafter.hot_vocab_ids] = torch.arange(32768, dtype=torch.long, device=draft_dev)
    hot_lm_w = bundle.lm_head.weight.detach()[drafter.hot_vocab_ids.to(bundle.device)].to(device=draft_dev, dtype=torch.float32)

    # Pull held-out docs from the LAST shard (shard_15, unseen by DSpark training which used shards 0..3!)
    shard_list = sorted(shards_dir.glob("shard_*.jsonl"))
    eval_shard = shard_list[-1]
    recs = [json.loads(ln) for ln in eval_shard.read_text(encoding="utf-8").splitlines()[: num_docs * 3] if ln.strip()]

    tok = bundle.tokenizer
    slot_hits = [0] * (block_size - 1)
    slot_total = [0] * (block_size - 1)
    hot_total = 0
    all_total = 0
    b_effs: list[int] = []
    used_docs = 0

    with torch.no_grad():
        for rec in recs:
            if used_docs >= num_docs:
                break
            pair = _tokenize_chat_record(tok, rec, 512)
            if pair is None or pair[0].numel() < block_size + 20:
                continue
            used_docs += 1
            ids = pair[0].unsqueeze(0).to(bundle.device)
            h_target_all, tel = bundle.forward_hidden(ids, use_loop64=True)
            taps = tel["taps"]
            tap_list = [taps[k].float().view(1, -1, 4, 2048).mean(dim=2) for k in ("L11", "L23_p1", "L35_p1", "L35_p2_delta")]
            tap_list.append(h_target_all.float())
            fused_all = torch.cat(tap_list, dim=-1).to(draft_dev)
            emb_all = bundle.lm.embed_tokens(ids).float().to(draft_dev)
            h_tgt_dev = h_target_all.float().to(draft_dev)
            seq_len = ids.shape[1]
            if seq_len < block_size + 12:
                continue
            anchors = torch.linspace(8, seq_len - block_size - 2, steps=min(10, seq_len - block_size - 10)).long()
            fused_anc = fused_all[0, anchors]
            emb_anc = emb_all[0, anchors + 1]
            u_slots = drafter.draft_parallel_features(fused_anc, emb_anc, block_size=block_size)

            prev_emb = emb_anc
            prev_h = h_tgt_dev[0, anchors]
            surv_cols: list[torch.Tensor] = []
            for k in range(block_size - 1):
                tgt_full = ids[0, anchors + k + 2].to(draft_dev)
                tgt_hot = inv_hot[tgt_full]
                hot_mask = tgt_hot >= 0
                hot_total += int(hot_mask.sum().item())
                all_total += int(tgt_full.numel())
                logits_32k, surv_p, h_pred = drafter.dspark_markov_step(
                    u_slots[:, k, :], prev_emb, hot_lm_w, prev_hidden=prev_h, return_hidden=True
                )
                surv_cols.append(surv_p)
                pred_hot = logits_32k.argmax(dim=-1)
                if bool(hot_mask.any()):
                    slot_hits[k] += int(((pred_hot == tgt_hot) & hot_mask).sum().item())
                    slot_total[k] += int(hot_mask.sum().item())
                prev_emb = emb_all[0, anchors + k + 2]
                prev_h = h_pred

            surv_mat = torch.stack(surv_cols, dim=1)  # [M, B-1]
            for m_i in range(surv_mat.shape[0]):
                b_effs.append(drafter.dynamic_truncate_block_len(surv_mat[m_i], threshold=0.38))

    per_slot_acc = [round(slot_hits[k] / max(1, slot_total[k]), 4) for k in range(block_size - 1)]
    # Expected accepted draft tokens under Markov chain acceptance probability p_0 * p_1 * ...
    exp_accept = 1.0
    cum_p = 1.0
    for acc in per_slot_acc:
        cum_p *= acc
        exp_accept += cum_p
    return {
        "eval_shard": eval_shard.name,
        "docs_evaluated": used_docs,
        "fr_spec_32k_vocab_coverage": round(hot_total / max(1, all_total), 4),
        "per_slot_top1_acc_on_hot_vocab": per_slot_acc,
        "mean_b_eff_survival_len": round(sum(b_effs) / max(1, len(b_effs)), 2),
        "expected_tokens_per_verify_step": round(exp_accept, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark AsymLoop-64 + Dual-Anchor SpecLoop-MP + DSpark FR-Spec 32K")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--surgical-ckpt", type=Path, default=REPO_ROOT / "work" / "checkpoints" / "qwen4_q3_stage2_voice_v3")
    ap.add_argument("--dspark-ckpt", type=Path, default=REPO_ROOT / "work" / "qwen4_dspark_sidecar" / "dspark_drafter_frspec32k.pt")
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_v2_super_shards")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_ASYMLOOP64_SPECLOOP_DSPARK_EVAL.json")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--draft-device", type=str, default="cuda:1")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bundle = load_surgical_qwen4_nvfp4(args.model_dir, device=args.device, compile_cpu_packed_3d=True)
    ctrl = bundle.attach_loop64_controller(Qwen4Loop64Config(), enable=True)
    ckpt_meta = _load_surgical_delta_into_bundle(bundle, args.surgical_ckpt) if args.surgical_ckpt.exists() else {}
    bundle.lm.eval()
    ctrl.eval()

    mp_40l = _eval_nll_suite(bundle, HELD_OUT_MP_SILICON, use_loop64=False)
    mp_asym64 = _eval_nll_suite(bundle, HELD_OUT_MP_SILICON, use_loop64=True, use_mord_spec=False, enable_mp_subloop=False)
    mp_asym64_mp = _eval_nll_suite(bundle, HELD_OUT_MP_SILICON, use_loop64=True, use_mord_spec=False, enable_mp_subloop=True)
    mp_tripeak_4iter = _eval_nll_suite(
        bundle, HELD_OUT_MP_SILICON, use_loop64=True, use_mord_spec=False, enable_mp_subloop=True, enable_plan_peak=True, mp_micro_iters=4
    )
    mp_asym64_mord = _eval_nll_suite(bundle, HELD_OUT_MP_SILICON, use_loop64=True, use_mord_spec=True, enable_mp_subloop=True)

    chat_40l = _eval_nll_suite(bundle, HELD_OUT_CASUAL_CHAT, use_loop64=False)
    chat_asym64_mord = _eval_nll_suite(bundle, HELD_OUT_CASUAL_CHAT, use_loop64=True, use_mord_spec=True, enable_mp_subloop=True, enable_plan_peak=True)

    dspark_res: dict[str, Any] = {}
    if args.dspark_ckpt.exists():
        draft_dev = torch.device(args.draft_device if torch.cuda.device_count() > 1 else args.device)
        dspark_res = _eval_dspark_heldout(bundle, args.dspark_ckpt, args.shards_dir, draft_dev)

    inhibit_vals = [float(ad.inhibit_strength().item()) for ad in ctrl.pass2_routers.values() if hasattr(ad, "inhibit_strength")]
    report = {
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "surgical_ckpt": str(args.surgical_ckpt),
        "ckpt_step": ckpt_meta.get("step"),
        "controller_stats": {
            "effective_main_layers": ctrl.cfg.effective_main_layers,
            "alpha_p2_abs_mean": round(float(ctrl.bridge_pass2.alpha_gate.detach().abs().mean().item()), 6),
            "alpha_mp_sb8_abs_mean": round(float(ctrl.bridge_mp.alpha_gate.detach().abs().mean().item()), 6),
            "alpha_mp_sb3_abs_mean": round(float(ctrl.bridge_mp_form.alpha_gate.detach().abs().mean().item()), 6),
            "alpha_plan_sb56_abs_mean": round(float(ctrl.bridge_plan.alpha_gate.detach().abs().mean().item()), 6) if ctrl.bridge_plan is not None else 0.0,
            "cortical_vert_alpha_abs_mean": round(float(ctrl.cortical_vertical_mhc.vert_alpha_gate.detach().abs().mean().item()), 6) if ctrl.cortical_vertical_mhc is not None else 0.0,
            "asym_inhibit_beta_mean": round(sum(inhibit_vals) / max(1, len(inhibit_vals)), 4),
            "asym_stream_beta": [round(float(x), 4) for x in ctrl.bridge_pass2.beta_inject.detach().tolist()],
        },
        "delta_nll_vs_40l": round(mp_tripeak_4iter["mean_nll"] - mp_40l["mean_nll"], 5),
        "heldout_math_physics_silicon": {
            "native_40l": mp_40l,
            "asym_loop64_no_mp": mp_asym64,
            "asym_loop64_with_dual_anchor_mp": mp_asym64_mp,
            "tripeak_4iter_with_cortical_vertical": mp_tripeak_4iter,
            "asym_loop64_mord_spec_with_mp": mp_asym64_mord,
            "delta_nll_asym64_mp_vs_40l": round(mp_asym64_mp["mean_nll"] - mp_40l["mean_nll"], 5),
            "delta_nll_tripeak_4iter_vs_40l": round(mp_tripeak_4iter["mean_nll"] - mp_40l["mean_nll"], 5),
        },
        "heldout_casual_gemini4_chat": {
            "native_40l": chat_40l,
            "asym_loop64_mord_spec": chat_asym64_mord,
            "delta_nll_chat_vs_40l": round(chat_asym64_mord["mean_nll"] - chat_40l["mean_nll"], 5),
        },
        "dspark_frspec32k_heldout": dspark_res,
    }
    atomic_write_json(args.out_json, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
