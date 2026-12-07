#!/usr/bin/env python3
"""Phase Q3 Surgical Split-Memory Trainer for `Qwen4-35B-A3B-NVFP4` (`Q27.2`).

Supports 3 unified stages on Workstation Dual-Blackwell (`RTX PRO 4000 24GB` + `RTX 5070 Ti 16GB`, 62 GiB DDR5)
or Colab G4 (`RTX PRO 6000 96GB`):
  - `stage1`: 64L Middle-Loop + Dual-Anchor `SpecLoop-MP` (`SB3[12,15]` + `SB8[32,35]`) + Top-64/256 Specialist
    Consolidation across all 9 unified RSI tracks (`WindowedSampleMixer` v2 + COAT + APOLLO + `L31` Orthogonal
    Voice-Subspace Gradient Projection so engineering/math RSI NEVER erodes Gemini-4 conversational style!).
  - `stage2_voice_v3`: Full Gemini-4 Conversational Voice v3 (`ORPO` + token-level `FTPO` + `SLAP` `<think>`
    loop-onset penalty + 30/70 Adaptive Dual-Mode Thinking; zero external teacher prose!).
  - `export_vllm`: Zero-copy streaming `modelopt_mixed` vLLM checkpoint export (0 byte drift on frozen weights).
"""
from __future__ import annotations

import argparse
import json
import math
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
from gemma41.nvfp4_qat import Block16FP8MasterMatrix
from gemma41.qwen4_engine import (
    OrthogonalVoiceSubspaceProjector,
    Qwen4Loop64Config,
    compute_qwen4_voice_v3_chunked_loss,
    load_surgical_qwen4_nvfp4,
)
from gemma41.qwen4_engine.qwen4_voice_v3 import find_post_think_first_visible_pos
from gemma41.rolling_shuffle import WindowedSampleMixer


def _split_think_into_reasoning_content(msg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Extract `<think>...</think>` or `reasoning` into Qwen4's native `reasoning_content` field.

    CRITICAL Qwen4 Template Invariant:
    Qwen4's Jinja template prepends `<think></think>` to any assistant turn lacking `reasoning_content`!
    Splitting `<think>...</think>` cleanly into `reasoning_content` + passing exact `enable_thinking=True/False`
    prevents accidental empty-think (`<think></think>`) collapse under `Reasoning effort is set to high.`!
    """
    m = dict(msg)
    if m.get("role") != "assistant":
        return m, False
    rc = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
    body = str(m.get("content") or "")
    if not rc and "<think>" in body and "</think>" in body:
        i0 = body.find("<think>")
        i1 = body.find("</think>", i0 + len("<think>"))
        if i0 != -1 and i1 != -1:
            rc = body[i0 + len("<think>") : i1].strip()
            body = (body[:i0] + body[i1 + len("</think>") :]).strip()
    if rc:
        m["reasoning_content"] = rc
        m["content"] = body
        return m, True
    m.pop("reasoning_content", None)
    m["content"] = body
    return m, False


def _tokenize_chat_record(
    tok: Any,
    rec: dict[str, Any],
    max_seq_len: int,
    *,
    force_enable_thinking: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Encode a Qwen4 chat record with exact native `reasoning_content`, `tools=`, `enable_thinking`,
    and strict multi-turn assistant-only loss masking (user/system/tool responses ALWAYS masked to -100!)."""
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        prompt = rec.get("prompt") or rec.get("instruction") or ""
        resp = rec.get("response") or rec.get("output") or rec.get("chosen") or ""
        if not prompt or not resp:
            return None
        msgs = [{"role": "user", "content": str(prompt)}, {"role": "assistant", "content": str(resp)}]

    last_asst = -1
    for idx in range(len(msgs) - 1, -1, -1):
        if msgs[idx].get("role") == "assistant":
            last_asst = idx
            break
    if last_asst <= 0:
        return None

    norm_msgs: list[dict[str, Any]] = []
    last_has_think = False
    asst_indices: list[int] = []
    for idx, m in enumerate(msgs[: last_asst + 1]):
        nm, has_t = _split_think_into_reasoning_content(m)
        norm_msgs.append(nm)
        if nm.get("role") == "assistant":
            asst_indices.append(idx)
            if idx == last_asst:
                last_has_think = has_t

    use_thinking = last_has_think if force_enable_thinking is None else bool(force_enable_thinking)
    tools_spec = rec.get("tools") if isinstance(rec.get("tools"), list) and rec.get("tools") else None

    def _render(msg_slice: list[dict[str, Any]], *, add_gen: bool) -> str:
        kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen, "enable_thinking": use_thinking}
        if tools_spec is not None:
            kw["tools"] = tools_spec
        return tok.apply_chat_template(msg_slice, **kw)

    try:
        full_text = _render(norm_msgs, add_gen=False)
        if use_thinking and "<think></think><think>" in full_text:
            raise ValueError("Malformed double <think> detected in Qwen4 chat template rendering!")
        full_ids = tok(full_text, add_special_tokens=False).input_ids
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]
        ids = torch.tensor(full_ids, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        if len(asst_indices) == 1:
            pref_text = _render(norm_msgs[:last_asst], add_gen=True)
            pref_len = len(tok(pref_text, add_special_tokens=False).input_ids)
            if len(full_ids) <= pref_len + 2:
                return None
            labels[pref_len:] = ids[pref_len:]
        else:
            unmasked = 0
            for a_idx in asst_indices:
                if a_idx <= 0:
                    continue
                p_len = len(tok(_render(norm_msgs[:a_idx], add_gen=True), add_special_tokens=False).input_ids)
                e_len = len(tok(_render(norm_msgs[: a_idx + 1], add_gen=False), add_special_tokens=False).input_ids)
                p_c = min(p_len, len(full_ids))
                e_c = min(e_len, len(full_ids))
                if e_c > p_c + 1:
                    labels[p_c:e_c] = ids[p_c:e_c]
                    unmasked += e_c - p_c
            if unmasked < 3:
                return None
        return ids, labels
    except Exception:
        prefix_msgs = norm_msgs[:last_asst]
        prefix_text = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in prefix_msgs) + "\nassistant: "
        full_text = prefix_text + str(norm_msgs[last_asst].get("content", ""))
        pref_ids = tok(prefix_text, add_special_tokens=False).input_ids
        full_ids = tok(full_text, add_special_tokens=False).input_ids[:max_seq_len]
        if len(full_ids) <= len(pref_ids) + 2:
            return None
        ids = torch.tensor(full_ids, dtype=torch.long)
        labels = ids.clone()
        labels[: len(pref_ids)] = -100
        return ids, labels


def _load_surgical_delta_into_bundle(bundle: Any, ckpt_dir: Path) -> dict[str, Any]:
    """Restore compact surgical checkpoint (`trainable_backbone.pt`, `loop64_controller.pt`, `specialist_fp8_masters.pt`)."""
    bb_path = ckpt_dir / "trainable_backbone.pt"
    if bb_path.exists():
        sd = torch.load(bb_path, map_location="cpu", weights_only=True)
        bundle.lm.load_state_dict(sd, strict=False)
        if hasattr(bundle, "modified_backbone_keys"):
            bundle.modified_backbone_keys.update(sd.keys())
    loop_path = ckpt_dir / "loop64_controller.pt"
    if loop_path.exists() and bundle.loop_controller is not None:
        obj = torch.load(loop_path, map_location=bundle.device, weights_only=False)
        raw_sd = obj.get("state_dict") or {}
        cur_sd = bundle.loop_controller.state_dict()
        # Shape-safe filter: prevents RuntimeError when warm-loading older Q27/Q28 checkpoints into Q28.1 BiCortical!
        compat_sd: dict[str, torch.Tensor] = {}
        skipped_shape: list[str] = []
        for k, v in raw_sd.items():
            if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape):
                compat_sd[k] = v
            elif k in cur_sd:
                skipped_shape.append(f"{k}:{tuple(v.shape)}->{tuple(cur_sd[k].shape)}")
        if skipped_shape:
            print(f"[Train] Shape-filtered {len(skipped_shape)} upgraded loop64 keys: {skipped_shape[:6]}", flush=True)
        bundle.loop_controller.load_state_dict(compat_sd, strict=False)
    spec_path = ckpt_dir / "specialist_fp8_masters.pt"
    if spec_path.exists():
        payload = torch.load(spec_path, map_location="cpu", weights_only=False)
        for li_key, layer_spec in payload.items():
            li = int(li_key.lstrip("L"))
            bank = bundle.moe_banks[li]
            for eid, mats in layer_spec.items():
                eid_i = int(eid)
                mg = Block16FP8MasterMatrix(q_fp8=mats["gate"][0], scale_f32=mats["gate"][1], input_scale_f32=mats["gate"][2])
                mu = Block16FP8MasterMatrix(q_fp8=mats["up"][0], scale_f32=mats["up"][1], input_scale_f32=mats["up"][2])
                md = Block16FP8MasterMatrix(q_fp8=mats["down"][0], scale_f32=mats["down"][1], input_scale_f32=mats["down"][2])
                # Preserve ALL previously trained specialist masters in `active_masters` (for zero forgetting & full export!)
                # WITHOUT forcing them into `trainable_specialist_ids` when `--subspace-round > 0` rotates fresh subspaces!
                bank.active_masters[eid_i] = (mg, mu, md)
            sync_dev = bundle.secondary_device if (bundle.secondary_device is not None and bundle.secondary_device.type == "cuda") else bundle.device
            bank.sync_active_masters_to_packed_3d(compute_device=sync_dev)
    manifest_path = ckpt_dir / "surgical_manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}


def _calibrate_l31_voice_projector(bundle: Any, rank: int = 32) -> OrthogonalVoiceSubspaceProjector:
    """Calibrate rank-r Orthogonal Voice-Subspace Projector on empirically discovered Qwen4 chat hub `L31(QSA)`."""
    tok = bundle.tokenizer
    voice_probes = [
        ("刚淋雨球鞋湿透了怎么晾干不开胶？", "把鞋垫鞋带先抽出来，塞满揉松的旧报纸放通风处吹一晚就行，别用热风猛吹免得开胶。"),
        ("What are quick light late-night snacks?", "Plain Greek yogurt with honey, a small banana with peanut butter, or a mug of warm miso soup."),
        ("手冲咖啡喝着太酸该调细还是降温？", "大概率萃取不足，磨细一两格或拉高两度水温就行，降温反而更酸。"),
    ]
    l31_targets = [
        ("layers.31.self_attn.o_proj.weight", bundle.lm.layers[31].self_attn.o_proj.weight),
        ("layers.31.self_attn.v_proj.weight", bundle.lm.layers[31].self_attn.v_proj.weight),
    ]
    collected: dict[str, list[torch.Tensor]] = {name: [] for name, _ in l31_targets}
    for u_txt, a_txt in voice_probes:
        pair = _tokenize_chat_record(tok, {"messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]}, 512)
        if pair is None:
            continue
        ids, labels = pair
        ids_b = ids.unsqueeze(0).to(bundle.device)
        lbl_b = labels.unsqueeze(0).to(bundle.device)
        for _, p in l31_targets:
            p.grad = None
        h_p, _ = bundle.forward_hidden(ids_b, use_loop64=False, use_checkpoint=True, use_coat=True)
        loss = bundle.chunked_lm_head_ce_loss(h_p, lbl_b, chunk_tokens=128)
        loss.backward()
        del h_p, loss
        for name, p in l31_targets:
            if p.grad is not None:
                collected[name].append(p.grad.detach().cpu().clone())
                p.grad = None
    bundle.zero_all_expert_grads()
    for p in bundle.lm.parameters():
        p.grad = None
    proj = OrthogonalVoiceSubspaceProjector(rank=rank)
    fitted = proj.fit_from_voice_gradients(collected)
    print(f"[VoiceGuard] Calibrated L31(QSA) Orthogonal Voice-Subspace Projector: {fitted}", flush=True)
    return proj


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase Q3 Qwen4-35B-A3B-NVFP4 Surgical Split-Memory Trainer")
    ap.add_argument("--stage", choices=["stage1", "stage2_voice_v3", "export_vllm"], required=True)
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--probe-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_MATH_PHYSICS_LAYER_PROBE.json")
    ap.add_argument("--routing-table-json", type=Path, default=None, help="Optional Q29 10,240-expert Directed-RSI routing table JSON")
    ap.add_argument(
        "--directed-rsi-profile",
        type=str,
        default="omni_balanced",
        choices=["omni_balanced", "stem_deep", "coding_rtl", "planning_comm", "voice_affect", "anti_sycophancy", "dark_matter_only"],
    )
    ap.add_argument(
        "--active-specialists-per-layer",
        type=int,
        default=None,
        help="Optional per-layer trainable expert cap (e.g. 32 for 2x speedup & single-GPU 16-24 GB QAT; default 64)",
    )
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_shards")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--save-ckpt", type=Path, default=REPO_ROOT / "work" / "checkpoints" / "qwen4_q3_stage1")
    ap.add_argument("--export-dir", type=Path, default=REPO_ROOT / "work" / "export_qwen4_nvfp4")
    ap.add_argument("--report-out", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_PHASE_Q3_RUN.json")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--secondary-device", type=str, default="cuda:1")
    ap.add_argument("--preload-core-to-cuda1", action="store_true")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--expert-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=6)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--extra-distill-jsonl", type=Path, default=None, help="Optional Phase Q4 GUARD RSI verified distill trajectories")
    ap.add_argument("--extra-distill-ratio", type=float, default=0.60, help="Fraction of microbatches from GUARD RSI distill vs replay")
    ap.add_argument("--orpo-extra-jsonl", type=Path, default=None, help="Optional on-policy harvested Voice v3 ORPO pairs JSONL")
    ap.add_argument("--orpo-extra-mult", type=int, default=1, help="Repeat factor for --orpo-extra-jsonl (default 1 to prevent length-bias drift)")
    ap.add_argument("--loop64-prob", type=float, default=0.60, help="Matryoshka dual-path co-training prob (60% AsymLoop-64 + 40% native 40L)")
    ap.add_argument("--loop-lr-mult", type=float, default=20.0, help="Dedicated LR multiplier for zero-init AsymLoop-64 bridges & SpecLoop-MP gates")
    ap.add_argument("--subspace-round", type=int, default=0, help="Q28 Orthogonal Specialist Subspace Rotation (0=base 64, 1=96/256, 2=128/256!)")
    ap.add_argument("--mp-micro-iters", type=int, default=1, help="Q28 Math/Physics micro-loop passes per peak (1 or 2 for hard STEM/HLE)")
    ap.add_argument("--enable-plan-peak", action="store_true", help="Enable Q28 Peak-2 SB5-6 [20..27] Language/Planning/Architecture peak")
    ap.add_argument("--pack-sequences", action="store_true", help="Q31: Enable block-diagonal `doc_ids` sequence packing in Stage-1 (4x-6x data throughput!)")
    ap.add_argument("--freeze-backbone-experts-only", action="store_true", help="Q31: Freeze 100% of shared lm backbone (0.00% drift across isolated expert cartridges!)")
    ap.add_argument("--train-controller-only", action="store_true", help="Q33.2: Freeze 100% of backbone AND 100% of 10,240 experts; train ONLY BiCortical v2.1 + MoE-SB8 sidecar!")
    ap.add_argument("--save-controller-out", type=Path, default=None, help="Q33.2: Direct output path for qwen4_loop64_controller.pt when --train-controller-only is set")
    ap.add_argument("--extra-shards-dirs", type=str, default="", help="Optional comma-separated extra shard dirs mixed uniformly into Stage-1 pool")
    ap.add_argument("--freeze-layers-above", type=int, default=40, help="Q33: Freeze all layers >= N (e.g. 39 locks L39 syntax/long-tail readout 100% Base!)")
    ap.add_argument("--vllm-aligned-bicortical", action="store_true", help="Q33.1: Train BiCorticalVerticalMHC v2.1 (Apical-Only, No-L05, Skip-L39) + oHC SO(4) + MoE-only SB8 100% aligned to vLLM!")
    ap.add_argument("--unfreeze-basal-layers", type=str, default="", help="Q31: Comma-separated layers (e.g. 24,25,26,27,28,29,30,31) whose o_proj/shared_expert remain trainable when backbone frozen")
    ap.add_argument("--anneal-dark-matter-bias", type=float, default=0.0, help="Q31: Initial cosine-annealed logit boost (e.g. 0.5) on dormant dark-matter experts during first 40% of Stage-1")
    ap.add_argument("--think-close-boost", type=float, default=2.0, help="Q31: Extra CE weight on `</think>` closure token during Stage-2 (prevents unclosed <think>!)")
    ap.add_argument("--seed", type=int, default=41026)
    args = ap.parse_args()

    def _cosine_lr(base_lr: float, step_i: int, total_s: int, warmup_s: int) -> float:
        if step_i <= warmup_s:
            return base_lr * float(step_i) / float(max(1, warmup_s))
        prog = float(step_i - warmup_s) / float(max(1, total_s - warmup_s))
        return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    # Optimize CPU SIMD thread count for 14-core Core Ultra background grad reduction + Engram PLE without GPU contention
    try:
        torch.set_num_threads(min(8, max(2, torch.get_num_threads())))
    except Exception:
        pass
    from gemma41.qwen4_engine.qwen4_loader import Qwen4SurgicalFreezeConfig
    sec_dev = args.secondary_device if (torch.cuda.device_count() > 1 and args.secondary_device) else None
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device=args.device,
        secondary_device=sec_dev,
        freeze_cfg=Qwen4SurgicalFreezeConfig(freeze_layers_above=int(args.freeze_layers_above)),
        preload_core_experts_to_secondary=args.preload_core_to_cuda1,
    )
    bundle.configure_domain_specialists(
        probe_report_path=args.probe_json,
        routing_table_path=args.routing_table_json,
        directed_rsi_profile=args.directed_rsi_profile,
        subspace_round=args.subspace_round,
        active_specialists_override=args.active_specialists_per_layer,
    )
    loop_cfg = (
        Qwen4Loop64Config(
            math_physics_subloop=(32, 35),
            mp_formulation_subloop=(12, 15),
            vertical_v2_compartment_split=True,
            vertical_use_ohc_so4=True,
            vertical_bpc_aux_weight=0.05,
            always_on_bottom_up_vertical=True,
            enable_latent_verifier=False,
            vllm_aligned_mode=True,
            exclude_shallow_l05=True,
            apical_only_direct_pull=True,
            skip_l39_vertical_hub=True,
        )
        if args.vllm_aligned_bicortical
        else Qwen4Loop64Config(math_physics_subloop=(32, 35), mp_formulation_subloop=(12, 15))
    )
    ctrl = bundle.attach_loop64_controller(
        loop_cfg,
        enable=True,
    )
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        meta = _load_surgical_delta_into_bundle(bundle, args.resume_ckpt)
        # Ensure current round's rotated specialists are promoted cleanly while preserving all prior active_masters!
        bundle.configure_domain_specialists(
            probe_report_path=args.probe_json,
            routing_table_path=args.routing_table_json,
            directed_rsi_profile=args.directed_rsi_profile,
            subspace_round=args.subspace_round,
            active_specialists_override=args.active_specialists_per_layer,
        )
        prev_subspace_round = int((meta.get("metadata") or {}).get("subspace_round", 0))
        if args.stage == "stage1" and int(args.subspace_round) != prev_subspace_round:
            # Reset CLSRouterBalance biases ONLY on true Stage-1 round rotation (never wipe on Stage-2 or crash resume!)
            bundle.reset_cls_router_biases()
            print(f"[Train] Reset CLSRouterBalance biases for subspace rotation {prev_subspace_round} -> {args.subspace_round}", flush=True)
        for bank in bundle.moe_banks:
            if bank.active_masters:
                sync_dev = bundle.secondary_device if (bundle.secondary_device is not None and bundle.secondary_device.type == "cuda") else bundle.device
                bank.sync_active_masters_to_packed_3d(compute_device=sync_dev)
        total_cum = len(bundle.moe_banks[20].active_masters) if len(bundle.moe_banks) > 20 else 0
        cur_tr = len(bundle.moe_banks[20].trainable_specialist_ids) if len(bundle.moe_banks) > 20 else 0
        print(f"[Train] Resumed surgical checkpoint from {args.resume_ckpt} (step={meta.get('step', 0)}, subspace_round={args.subspace_round}, cumulative_specialists={total_cum}/256, active_trainable={cur_tr}/256)", flush=True)

    if args.train_controller_only:
        for p in bundle.lm.parameters():
            p.requires_grad_(False)
        for b in bundle.moe_banks:
            b.freeze_all_experts()
        print("[Train-Q33.2] Controller-Only Sidecar Mode: 100% backbone + 100% 10,240 experts FROZEN (0.00% model weight drift!)", flush=True)
    elif args.freeze_backbone_experts_only:
        unfreeze_set = {int(x.strip()) for x in str(args.unfreeze_basal_layers or "").split(",") if x.strip().isdigit()}
        kept_bb = 0
        frozen_bb = 0
        for name, p in bundle.lm.named_parameters():
            keep = False
            if unfreeze_set:
                for li in unfreeze_set:
                    if f"layers.{li}." in name and any(k in name for k in ("o_proj", "out_proj", "shared_expert.down_proj", "hyper_connection")):
                        keep = True
                        break
            if keep:
                p.requires_grad_(True)
                kept_bb += 1
            else:
                p.requires_grad_(False)
                frozen_bb += 1
        print(f"[Train-Q31] Backbone-Frozen Cartridge Mode: frozen={frozen_bb}, selective_unfrozen={kept_bb} (layers={sorted(unfreeze_set)})", flush=True)
        if args.stage == "stage2_voice_v3":
            for p in ctrl.parameters():
                p.requires_grad_(False)
            print("[Train-Q33] Froze BiCortical/SB8 controller during fast-path Stage-2 ORPO!", flush=True)

    if args.stage == "export_vllm":
        res = bundle.export_modelopt_mixed_vllm_checkpoint(args.export_dir)
        atomic_write_json(args.report_out, {"stage": "export_vllm", **res})
        print(f"[Export] vLLM modelopt_mixed export complete: {res}", flush=True)
        return

    tok = bundle.tokenizer
    bundle.lm.train()
    ctrl.train()
    for b in bundle.moe_banks:
        b.train()

    trainable_params = [p for p in list(bundle.lm.parameters()) + list(ctrl.parameters()) if p.requires_grad]
    opt = bundle.build_apollo_optimizer(lr=args.lr, apollo_rank=64, loop_lr_mult=args.loop_lr_mult) if trainable_params else None
    base_group_lrs = [float(pg["lr"]) for pg in opt.param_groups] if opt is not None else []

    dark_ids_by_layer: dict[int, list[int]] = {}
    if args.anneal_dark_matter_bias > 0.0 and args.routing_table_json is not None and args.routing_table_json.exists():
        rt_pl = json.loads(args.routing_table_json.read_text(encoding="utf-8")).get("per_layer", {})
        for li in range(12, min(int(args.freeze_layers_above), len(bundle.moe_banks))):
            rl = rt_pl.get(f"L{li}", {})
            tr_set = bundle.moe_banks[li].trainable_specialist_ids
            pool_src = rl.get("recruitable_shadow_twins_pool") if "recruitable_shadow_twins_pool" in rl else rl.get("dormant_dark_matter_pool", [])
            d_ids = [int(e) for e in pool_src if int(e) in tr_set]
            if d_ids:
                dark_ids_by_layer[li] = d_ids
        print(f"[Train-Q33] Armed annealed shadow-twin awakening (+{args.anneal_dark_matter_bias:.2f} -> 0.0 over 40% steps) across {len(dark_ids_by_layer)} layers", flush=True)

    if args.stage == "stage1":
        # Calibrate L31(QSA) Orthogonal Voice-Subspace Protector BEFORE Stage-1 updates (skip if L31 is frozen)!
        l31_named = [
            ("layers.31.self_attn.o_proj.weight", bundle.lm.layers[31].self_attn.o_proj.weight),
            ("layers.31.self_attn.v_proj.weight", bundle.lm.layers[31].self_attn.v_proj.weight),
        ]
        voice_proj = _calibrate_l31_voice_projector(bundle, rank=16) if any(p.requires_grad for _, p in l31_named) else None
        shard_dirs = [args.shards_dir]
        if str(args.extra_shards_dirs or "").strip():
            for d_str in str(args.extra_shards_dirs).split(","):
                dp = Path(d_str.strip())
                if dp.exists():
                    shard_dirs.append(dp)
        shard_files: list[Path] = []
        for sd in shard_dirs:
            shard_files.extend(sorted(sd.glob("shard_*.jsonl")))
        assert shard_files, f"No shards found in {shard_dirs}"
        records_pool: list[dict[str, Any]] = []
        for sp in shard_files:
            with sp.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        records_pool.append(json.loads(line))
        rng = random.Random(args.seed)
        rng.shuffle(records_pool)

        extra_pool: list[dict[str, Any]] = []
        if args.extra_distill_jsonl is not None and args.extra_distill_jsonl.exists():
            with args.extra_distill_jsonl.open("r", encoding="utf-8") as ef:
                for ln in ef:
                    if ln.strip():
                        extra_pool.append(json.loads(ln))
            print(f"[Stage1] Loaded {len(extra_pool)} verified GUARD RSI distill trajectories (ratio={args.extra_distill_ratio:.2f})", flush=True)

        step_logs: list[dict[str, Any]] = []
        cursor = 0
        extra_cursor = 0
        total_tokens = 0
        for step in range(1, args.steps + 1):
            st0 = time.perf_counter()
            cur_lr = _cosine_lr(args.lr, step, args.steps, args.warmup_steps)
            cur_exp_lr = _cosine_lr(args.expert_lr, step, args.steps, args.warmup_steps)
            if opt is not None:
                for pg, base_glr in zip(opt.param_groups, base_group_lrs):
                    pg["lr"] = _cosine_lr(base_glr, step, args.steps, args.warmup_steps)
                opt.zero_grad(set_to_none=True)
            bundle.zero_all_expert_grads()
            step_loss_sum = 0.0
            spec_aux_sum = 0.0
            valid_mbs = 0
            step_packed_docs = 0

            # Q31 Annealed Dark-Matter Router Awakening Bias during first 40% of Stage-1 steps!
            if dark_ids_by_layer and ctrl is not None:
                anneal_end = max(1, int(0.40 * args.steps))
                dm_b = args.anneal_dark_matter_bias * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - 1) / anneal_end))) if step <= anneal_end else 0.0
                for li_dm, d_ids in dark_ids_by_layer.items():
                    key_dm = str(li_dm)
                    for rmap in (ctrl.pass2_routers, ctrl.mp_routers, ctrl.mp_form_routers, ctrl.plan_routers):
                        ad = rmap[key_dm] if key_dm in rmap else None
                        if ad is not None and hasattr(ad, "cls_expert_bias"):
                            idx_t = torch.tensor(d_ids, dtype=torch.long, device=ad.cls_expert_bias.device)
                            ad.cls_expert_bias.index_fill_(0, idx_t, float(dm_b))

            def _next_rec() -> dict[str, Any]:
                nonlocal cursor, extra_cursor
                if bool(extra_pool) and (rng.random() < args.extra_distill_ratio):
                    r = extra_pool[extra_cursor % len(extra_pool)]
                    extra_cursor += 1
                    return r
                r = records_pool[cursor % len(records_pool)]
                cursor += 1
                return r

            while valid_mbs < args.grad_accum:
                if args.pack_sequences:
                    p_ids: list[torch.Tensor] = []
                    p_lbls: list[torch.Tensor] = []
                    p_docs: list[torch.Tensor] = []
                    p_mp: list[torch.Tensor] = []
                    p_pl: list[torch.Tensor] = []
                    cur_len = 0
                    doc_idx = 0
                    any_loop_eligible = False
                    any_hard_stem = False
                    tries = 0
                    while cur_len < args.max_seq_len - 96 and tries < 24 and doc_idx < 8:
                        tries += 1
                        rec = _next_rec()
                        pair = _tokenize_chat_record(tok, rec, args.max_seq_len)
                        if pair is None:
                            continue
                        s_ids, s_lbl = pair
                        s_len = int(s_ids.numel())
                        if cur_len > 0 and cur_len + s_len > args.max_seq_len:
                            # Never slice mid-document (protects `</think>` & EOS closure 100%!)
                            if cur_len >= int(args.max_seq_len * 0.72):
                                break
                            continue
                        dom = str(rec.get("domain", "")).lower()
                        rec_tier = int(rec.get("tier", 1)) if "tier" in rec else 1
                        is_mp_d = any(k in dom for k in ("silicon", "math", "physics", "stem", "hdl", "mlir", "long_context", "chip", "pcb", "code", "sirsi", "science", "esp32", "mcu", "embedded", "chem"))
                        is_pl_d = any(k in dom for k in ("interegr", "uw_esl", "planning", "agentic", "swe", "web_research", "silicon_arch", "esp32", "mcu", "long_context", "tool"))
                        is_fp_d = ("voice" in dom) or ("feel" in dom) or ("everyday" in dom) or ("hfe_anti_overthink" in dom and rec_tier == 0)
                        if not is_fp_d:
                            any_loop_eligible = True
                        if any(k in dom for k in ("math", "physics", "chem", "stem", "sirsi", "chip_pcb", "esp32", "mcu")):
                            any_hard_stem = True
                        p_ids.append(s_ids)
                        p_lbls.append(s_lbl)
                        p_docs.append(torch.full((s_len,), doc_idx, dtype=torch.long))
                        p_mp.append(torch.full((s_len,), bool(is_mp_d and not is_fp_d), dtype=torch.bool))
                        p_pl.append(torch.full((s_len,), bool(is_pl_d and not is_fp_d), dtype=torch.bool))
                        cur_len += s_len
                        doc_idx += 1
                    if not p_ids:
                        continue
                    ids = torch.cat(p_ids, dim=0)
                    labels = torch.cat(p_lbls, dim=0)
                    ids_b = ids.unsqueeze(0).to(bundle.device)
                    lbl_b = labels.unsqueeze(0).to(bundle.device)
                    doc_ids_b = torch.cat(p_docs, dim=0).unsqueeze(0).to(bundle.device)
                    mp_mask = torch.cat(p_mp, dim=0).unsqueeze(0).to(bundle.device)
                    plan_mask = torch.cat(p_pl, dim=0).unsqueeze(0).to(bundle.device)
                    is_mp = bool(mp_mask.any().item())
                    is_plan = bool(plan_mask.any().item())
                    is_fast_path = not any_loop_eligible
                    is_hard_stem = any_hard_stem
                    run_asym_loop = True if args.train_controller_only else (any_loop_eligible and (rng.random() < args.loop64_prob))
                    step_packed_docs += doc_idx
                else:
                    rec = _next_rec()
                    pair = _tokenize_chat_record(tok, rec, args.max_seq_len)
                    if pair is None:
                        continue
                    ids, labels = pair
                    ids_b = ids.unsqueeze(0).to(bundle.device)
                    lbl_b = labels.unsqueeze(0).to(bundle.device)
                    doc_ids_b = None
                    dom = str(rec.get("domain", "")).lower()
                    rec_tier = int(rec.get("tier", 1)) if "tier" in rec else 1
                    is_mp = any(k in dom for k in ("silicon", "math", "physics", "stem", "hdl", "mlir", "long_context", "chip", "pcb", "code", "sirsi", "science", "esp32", "mcu", "embedded", "chem"))
                    is_plan = any(k in dom for k in ("interegr", "uw_esl", "planning", "agentic", "swe", "web_research", "silicon_arch", "esp32", "mcu", "long_context", "tool"))
                    is_fast_path = ("voice" in dom) or ("feel" in dom) or ("everyday" in dom) or ("hfe_anti_overthink" in dom and rec_tier == 0)
                    run_asym_loop = (not is_fast_path) and (rng.random() < args.loop64_prob)
                    mp_mask = torch.full_like(ids_b, fill_value=(is_mp and not is_fast_path), dtype=torch.bool)
                    plan_mask = torch.full_like(ids_b, fill_value=(is_plan and not is_fast_path), dtype=torch.bool)
                    is_hard_stem = any(k in dom for k in ("math", "physics", "chem", "stem", "sirsi", "chip_pcb", "esp32", "mcu"))
                    step_packed_docs += 1

                if is_hard_stem and not is_fast_path and args.mp_micro_iters > 1:
                    step_mp_iters = rng.randint(2, min(4, int(args.mp_micro_iters)))
                elif is_mp and not is_fast_path and args.mp_micro_iters > 1 and rng.random() < 0.20:
                    step_mp_iters = 2
                else:
                    step_mp_iters = 1
                h_mixed, tel = bundle.forward_hidden(
                    ids_b,
                    doc_ids=doc_ids_b,
                    use_loop64=run_asym_loop,
                    use_checkpoint=True,
                    use_coat=True,
                    enable_plan_peak=args.enable_plan_peak,
                    mp_micro_iters=step_mp_iters,
                    force_mp_mask=mp_mask,
                    force_plan_mask=plan_mask,
                )
                ce_loss = bundle.chunked_lm_head_ce_loss(h_mixed, lbl_b, chunk_tokens=256)
                # Free SpecLoop depth-axis auxiliary self-supervision (delta predictor + MoRD + SpecLoop-MP gates!)
                aux_loss = ce_loss.new_zeros(())
                taps = tel.get("taps", {})
                if "L11" in taps and "L35_p1" in taps and "L35_p2_delta" in taps:
                    h_e = taps["L11"].detach()
                    h_p1 = taps["L35_p1"].detach()
                    true_delta = taps["L35_p2_delta"].detach()
                    d_pred, s_mord, s_mp = ctrl.speculator(h_e, h_p1)
                    mse_delta = F.mse_loss(d_pred.float(), true_delta.float())
                    # High-curvature tokens trigger Pass-2; math/physics/silicon tokens trigger SpecLoop-MP (0 on casual voice!)
                    curv_target = (true_delta.float().norm(dim=-1) > true_delta.float().norm(dim=-1).median()).float()
                    mp_target = torch.full_like(s_mp, fill_value=(1.0 if (is_mp and not is_fast_path) else 0.0))
                    bce_gates = F.binary_cross_entropy(s_mord.clamp(1e-5, 1.0 - 1e-5), curv_target) + F.binary_cross_entropy(
                        s_mp.clamp(1e-5, 1.0 - 1e-5), mp_target
                    )
                    # Supervise Q28 TriPeak `plan_gate`, `mp_form_gate`, and adaptive `mp_halt_head` for 1-4 round stopping!
                    if ctrl.plan_gate is not None and "L27_plan_delta" in taps:
                        s_pl = torch.sigmoid(ctrl.plan_gate(taps["L27_plan_delta"].to(ctrl.plan_gate[0].weight.dtype)).float()).squeeze(-1)
                        pl_tgt = torch.full_like(s_pl, fill_value=(1.0 if (is_plan and not is_fast_path) else 0.0))
                        bce_gates = bce_gates + 0.5 * F.binary_cross_entropy(s_pl.clamp(1e-5, 1.0 - 1e-5), pl_tgt)
                    if ctrl.mp_form_gate is not None and "L15_form_delta" in taps:
                        s_fm = torch.sigmoid(ctrl.mp_form_gate(taps["L15_form_delta"].to(ctrl.mp_form_gate[0].weight.dtype)).float()).squeeze(-1)
                        bce_gates = bce_gates + 0.5 * F.binary_cross_entropy(s_fm.clamp(1e-5, 1.0 - 1e-5), mp_target)
                    aux_loss = 0.05 * mse_delta + 0.05 * bce_gates
                    # True Ouro CE-Guided Q-Exit on ~8% subsampled tokens (zero-VRAM-overhead; prevents t=1 quitting on hard STEM!)
                    ouro_subs = tel.get("ouro_subsamples") or []
                    if ouro_subs:
                        ouro_ce_terms: list[torch.Tensor] = []
                        seq_len_b = int(lbl_b.shape[1])
                        for sub_p in ouro_subs:
                            s_idx = sub_p["sub_idx"]
                            # Predict next token `lbl_b[:, s_idx + 1]` strictly for valid non-ignored positions
                            valid_pos = s_idx < (seq_len_b - 1)
                            if not bool(valid_pos.any()):
                                continue
                            s_idx_v = s_idx[valid_pos]
                            y_sub = lbl_b[:, s_idx_v + 1].reshape(-1)
                            non_ign = y_sub != -100
                            if not bool(non_ign.any()):
                                continue
                            q_sub = sub_p["q_sub"][:, valid_pos, :].reshape(-1, len(sub_p["h_snaps"]))[non_ign]  # [N_v, K] LIVE!
                            ce_cols: list[torch.Tensor] = []
                            with torch.no_grad():
                                for k_i, h_snap in enumerate(sub_p["h_snaps"]):
                                    h_v = h_snap[:, valid_pos, :]
                                    h_mx = bundle.lm.hyper_connection_mixer(h_v.to(bundle.device))
                                    lg_v = bundle.lm_head(h_mx).float().reshape(-1, bundle.lm_head.weight.shape[0])[non_ign]
                                    ce_k = F.cross_entropy(lg_v, y_sub[non_ign], reduction="none").clamp_max(12.0)
                                    ce_cols.append(ce_k + 0.015 * float(k_i))
                            ce_mat = torch.stack(ce_cols, dim=-1).detach()  # [N_v, K]
                            ent_sub = -(q_sub * torch.log(q_sub.clamp_min(1e-6))).sum(dim=-1).mean()
                            ouro_ce_terms.append((q_sub * ce_mat).sum(dim=-1).mean() - 0.05 * ent_sub)
                        if ouro_ce_terms:
                            aux_loss = aux_loss + 0.02 * (sum(ouro_ce_terms) / len(ouro_ce_terms))
                            if (tel.get("aux_losses") or {}).get("ouro_halt_loss") is not None:
                                aux_loss = aux_loss + 0.005 * tel["aux_losses"]["ouro_halt_loss"].to(
                                    device=ce_loss.device, dtype=torch.float32
                                )
                        elif (tel.get("aux_losses") or {}).get("ouro_halt_loss") is not None:
                            aux_loss = aux_loss + 0.02 * tel["aux_losses"]["ouro_halt_loss"].to(device=ce_loss.device, dtype=torch.float32)
                    elif (tel.get("aux_losses") or {}).get("ouro_halt_loss") is not None:
                        aux_loss = aux_loss + 0.02 * tel["aux_losses"]["ouro_halt_loss"].to(device=ce_loss.device, dtype=torch.float32)
                    if (tel.get("aux_losses") or {}).get("bpc_pred_loss") is not None:
                        aux_loss = aux_loss + tel["aux_losses"]["bpc_pred_loss"].to(device=ce_loss.device, dtype=torch.float32)
                    spec_aux_sum += float(aux_loss.item())

                loss_step_t = (ce_loss + aux_loss) / args.grad_accum
                if loss_step_t.requires_grad:
                    loss_step_t.backward()
                step_loss_sum += float(ce_loss.item())
                total_tokens += int(ids.numel())
                valid_mbs += 1
                del h_mixed, tel, ce_loss, aux_loss

            # Project L31(QSA) voice-hub gradients orthogonally away from Gemini-4 conversational subspace!
            proj_stat = voice_proj.project_domain_gradients_(l31_named) if voice_proj is not None else {"mean_removed_voice_conflict_ratio": 0.0}
            bb_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in trainable_params if p.grad is not None)
            exp_stat = bundle.step_all_experts(lr=cur_exp_lr, max_grad_norm=1.0, backbone_grad_sq_norm=bb_sq, grad_scale=1.0)
            if opt is not None and trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                opt.step()
            bundle.update_cls_router_biases(eta=0.002, max_abs=1.5)
            if step % 32 == 0:
                torch.cuda.empty_cache()

            mean_loss = step_loss_sum / max(1, valid_mbs)
            inhibit_vals = [float(ad.inhibit_strength().item()) for ad in ctrl.pass2_routers.values() if hasattr(ad, "inhibit_strength")]
            row = {
                "step": step,
                "lr": round(cur_lr, 8),
                "loss": round(mean_loss, 5),
                "spec_aux_loss": round(spec_aux_sum / max(1, valid_mbs), 5),
                "packed_docs": step_packed_docs,
                "step_s": round(time.perf_counter() - st0, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(bundle.device) / 1e9, 2),
                "live_vram_gb": round(torch.cuda.memory_allocated(bundle.device) / 1e9, 2),
                "updated_experts": exp_stat["updated_expert_matrices"],
                "voice_conflict_removed": proj_stat["mean_removed_voice_conflict_ratio"],
                "alpha_p2_abs_mean": round(float(ctrl.bridge_pass2.alpha_gate.detach().abs().mean().item()), 6),
                "alpha_mp_sb8_abs_mean": round(float(ctrl.bridge_mp.alpha_gate.detach().abs().mean().item()), 6),
                "alpha_mp_sb3_abs_mean": round(float(ctrl.bridge_mp_form.alpha_gate.detach().abs().mean().item()), 6),
                "alpha_plan_abs_mean": round(float(ctrl.bridge_plan.alpha_gate.detach().abs().mean().item()), 6) if ctrl.bridge_plan is not None else 0.0,
                "alpha_vert_abs_mean": round(float(ctrl.cortical_vertical_mhc.hub_alpha_gates.detach().abs().mean().item()), 6) if ctrl.cortical_vertical_mhc is not None else 0.0,
                "asym_inhibit_beta_mean": round(sum(inhibit_vals) / max(1, len(inhibit_vals)), 4),
                "asym_stream_beta": [round(float(x), 3) for x in ctrl.bridge_pass2.beta_inject.detach().tolist()],
            }
            step_logs.append(row)
            if step == 1 or step % 5 == 0 or step == args.steps:
                print(
                    f"[Stage1-Asym64] step={step}/{args.steps} loss={row['loss']:.4f} aux={row['spec_aux_loss']:.4f} docs={step_packed_docs} "
                    f"vram={row['peak_vram_gb']:.2f}GB live={row['live_vram_gb']:.2f}GB exp={row['updated_experts']} "
                    f"alpha=(p2:{row['alpha_p2_abs_mean']:.5f}, sb8:{row['alpha_mp_sb8_abs_mean']:.5f}, sb3:{row['alpha_mp_sb3_abs_mean']:.5f}, "
                    f"plan:{row['alpha_plan_abs_mean']:.5f}, vert:{row['alpha_vert_abs_mean']:.5f}) "
                    f"inh={row['asym_inhibit_beta_mean']:.3f} ({row['step_s']}s)",
                    flush=True,
                )
            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                bundle.save_surgical_checkpoint(
                    args.save_ckpt,
                    step=step,
                    metadata={"stage": "stage1_mid", "loss": row["loss"], "subspace_round": int(args.subspace_round)},
                )

        if args.train_controller_only and args.save_controller_out is not None:
            args.save_controller_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"cfg": ctrl.cfg.__dict__, "state_dict": ctrl.state_dict()},
                args.save_controller_out,
            )
            ckpt_meta = {"step": args.steps, "controller_out": str(args.save_controller_out), "total_bytes": args.save_controller_out.stat().st_size}
        else:
            ckpt_meta = bundle.save_surgical_checkpoint(
                args.save_ckpt,
                step=args.steps,
                metadata={"stage": "stage1", "subspace_round": int(args.subspace_round)},
            )
        report = {
            "stage": "stage1",
            "status": "COMPLETED",
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "steps": args.steps,
            "total_tokens": total_tokens,
            "first_loss": step_logs[0]["loss"] if step_logs else None,
            "final_loss": step_logs[-1]["loss"] if step_logs else None,
            "min_loss": min(r["loss"] for r in step_logs) if step_logs else None,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(bundle.device) / 1e9, 2),
            "checkpoint": ckpt_meta,
            "step_logs": step_logs,
        }
        atomic_write_json(args.report_out, report)
        print(f"[Stage1] Done! Saved surgical checkpoint ({ckpt_meta['total_bytes']/1e9:.2f} GB) -> {args.save_ckpt}", flush=True)
        return

    # Stage-2: Full Gemini-4 Conversational Voice v3 (ORPO + FTPO + SLAP, zero external teacher prose!)
    orpo_file = args.shards_dir / "voice_v3_orpo_pairs.jsonl"
    pairs = [json.loads(ln) for ln in orpo_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.orpo_extra_jsonl is not None and args.orpo_extra_jsonl.exists():
        extra_pairs = [json.loads(ln) for ln in args.orpo_extra_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        mult = max(1, int(args.orpo_extra_mult))
        pairs.extend(extra_pairs * mult)
        print(f"[Stage2-VoiceV3] Merged {len(extra_pairs)} x{mult} on-policy pairs (total pool={len(pairs)})", flush=True)
    assert pairs, f"No ORPO pairs in {orpo_file}"
    rng = random.Random(args.seed + 7)
    rng.shuffle(pairs)
    think_start_id = tok.convert_tokens_to_ids("<think>") if "<think>" in tok.get_vocab() else None
    think_end_id = tok.convert_tokens_to_ids("</think>") if "</think>" in tok.get_vocab() else None

    step_logs_v3: list[dict[str, Any]] = []
    for step in range(1, args.steps + 1):
        st0 = time.perf_counter()
        cur_exp_lr_s2 = _cosine_lr(args.expert_lr, step, args.steps, args.warmup_steps)
        if opt is not None:
            for pg, base_glr in zip(opt.param_groups, base_group_lrs):
                pg["lr"] = _cosine_lr(base_glr, step, args.steps, args.warmup_steps)
            opt.zero_grad(set_to_none=True)
        bundle.zero_all_expert_grads()
        loss_sum = 0.0
        orpo_acc_sum = 0.0
        ftpo_sum = 0.0
        valid_pairs = 0
        for mb in range(args.grad_accum):
            item = pairs[(step * args.grad_accum + mb) % len(pairs)]
            # Keep IDENTICAL prompt conditioning (`enable_thinking=True` if BOTH have `<think>`, else `False` for fast-path Voice!)
            ch_txt = str(item["chosen"])
            rj_txt = str(item["rejected"])
            pair_has_think = ("<think>" in ch_txt and "</think>" in ch_txt) and ("<think>" in rj_txt and "</think>" in rj_txt)
            base_msgs = (
                list(item["history"])
                if isinstance(item.get("history"), list) and item["history"]
                else [{"role": "user", "content": item["prompt"]}]
            )
            ch_pair = _tokenize_chat_record(
                tok,
                {"messages": base_msgs + [{"role": "assistant", "content": ch_txt}]},
                args.max_seq_len,
                force_enable_thinking=pair_has_think,
            )
            rj_pair = _tokenize_chat_record(
                tok,
                {"messages": base_msgs + [{"role": "assistant", "content": rj_txt}]},
                args.max_seq_len,
                force_enable_thinking=pair_has_think,
            )
            if ch_pair is None or rj_pair is None:
                continue
            ch_ids, ch_lbl = ch_pair
            rj_ids, rj_lbl = rj_pair
            ch_ids_b, ch_lbl_b = ch_ids.unsqueeze(0).to(bundle.device), ch_lbl.unsqueeze(0).to(bundle.device)
            rj_ids_b, rj_lbl_b = rj_ids.unsqueeze(0).to(bundle.device), rj_lbl.unsqueeze(0).to(bundle.device)

            # Casual voice prompts MUST take the native 40L fast path (0 loop overhead on everyday dialogue!)
            # Use exact chunked lm_head ORPO+FTPO+SLAP (-9 GiB VRAM vs materializing dual 248K-vocab float32 logits!)
            ch_h, _ = bundle.forward_hidden(ch_ids_b, use_loop64=False, use_checkpoint=True, use_coat=True)
            rj_h, _ = bundle.forward_hidden(rj_ids_b, use_loop64=False, use_checkpoint=True, use_coat=True)

            # Q31 FIX: Target FTPO strictly at the FIRST visible response token AFTER `</think>` (NEVER inside `<think>`!)
            vis_ch = find_post_think_first_visible_pos(
                ch_ids.tolist(), ch_lbl.tolist(), think_start_id=think_start_id, think_end_id=think_end_id
            )
            vis_rj = find_post_think_first_visible_pos(
                rj_ids.tolist(), rj_lbl.tolist(), think_start_id=think_start_id, think_end_id=think_end_id
            )
            slop_branches: list[tuple[int, int, int]] = []
            if vis_ch is not None and vis_rj is not None and vis_ch > 0 and vis_rj < len(rj_ids):
                bad_tok = int(rj_ids[vis_rj].item())
                if bad_tok != int(ch_ids[vis_ch].item()):
                    slop_branches.append((0, vis_ch - 1, bad_tok))

            total_loss, m = compute_qwen4_voice_v3_chunked_loss(
                lm_head=bundle.lm_head,
                chunked_ce_fn=bundle.chunked_lm_head_ce_loss,
                chosen_hidden=ch_h,
                chosen_ids=ch_ids_b,
                chosen_labels=ch_lbl_b,
                rejected_hidden=rj_h,
                rejected_labels=rj_lbl_b,
                slop_branch_positions=slop_branches,
                think_start_id=think_start_id,
                think_end_id=think_end_id,
                think_close_boost=float(args.think_close_boost) if pair_has_think else 0.0,
                chunk_tokens=128,
            )
            (total_loss / args.grad_accum).backward()
            loss_sum += float(total_loss.item())
            orpo_acc_sum += float(m.get("orpo_reward_acc", 0.0))
            ftpo_sum += float(m.get("ftpo_loss", 0.0))
            valid_pairs += 1
            del ch_h, rj_h, total_loss

        bb_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in trainable_params if p.grad is not None)
        exp_stat = bundle.step_all_experts(lr=cur_exp_lr_s2, max_grad_norm=1.0, backbone_grad_sq_norm=bb_sq, grad_scale=1.0)
        if opt is not None and trainable_params:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            opt.step()
        if step % 32 == 0:
            torch.cuda.empty_cache()
        denom = max(1, valid_pairs)
        row = {
            "step": step,
            "loss": round(loss_sum / denom, 5),
            "orpo_reward_acc": round(orpo_acc_sum / denom, 4),
            "ftpo_loss": round(ftpo_sum / denom, 5),
            "step_s": round(time.perf_counter() - st0, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(bundle.device) / 1e9, 2),
            "updated_experts": exp_stat["updated_expert_matrices"],
        }
        step_logs_v3.append(row)
        print(
            f"[Stage2-VoiceV3] step={step}/{args.steps} loss={row['loss']:.4f} "
            f"orpo_acc={row['orpo_reward_acc']:.2f} ftpo={row['ftpo_loss']:.4f} "
            f"vram={row['peak_vram_gb']:.2f}GB ({row['step_s']}s)",
            flush=True,
        )

    ckpt_meta = bundle.save_surgical_checkpoint(
        args.save_ckpt,
        step=args.steps,
        metadata={"stage": "stage2_voice_v3", "subspace_round": int(args.subspace_round)},
    )
    report = {
        "stage": "stage2_voice_v3",
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "steps": args.steps,
        "first_loss": step_logs_v3[0]["loss"] if step_logs_v3 else None,
        "final_loss": step_logs_v3[-1]["loss"] if step_logs_v3 else None,
        "checkpoint": ckpt_meta,
        "step_logs": step_logs_v3,
    }
    atomic_write_json(args.report_out, report)
    print(f"[Stage2-VoiceV3] Done! Saved surgical checkpoint -> {args.save_ckpt}", flush=True)


if __name__ == "__main__":
    main()
