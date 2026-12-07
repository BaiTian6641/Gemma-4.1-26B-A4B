"""Surgical Split-Memory Loader, Packed Multi-Doc Isolator, APOLLO Builder, and vLLM Exporter for Qwen4-35B-A3B-NVFP4.

Implements the complete `Q27` / `Q27.2` runtime stack on Dual-Blackwell (`RTX PRO 4000 24GB` + `RTX 5070 Ti 16GB` + `62 GiB DDR5`):
1. Exact `modelopt_mixed` loading (`5.65 GB` GPU backbone + zero-copy mmap 128-shard FP8 Engram PLE + exact OCP MXFP8 E8M0 + NVFP4 experts).
2. Surgical freeze & domain-isolated specialist selection:
   - Frozen (0.0 byte drift): `embed_tokens`, `Engram PLE (20.52 GB)`, `L0..L11`, `192/256` generalist experts/layer, `vision_blocks[0..22]`, `lm_head` (optional).
   - Trainable (`~3.8–6.2 GB` state): `L12..L39` `Top-64/256` specialist experts (`Block16FP8MasterMatrix` + APOLLO), `L12..L39` MXFP8-STE attention, routers, shared experts, 4-stream HC (`lr_mult=0.25`), QSA indexers, `Qwen4MiddleLoop64Controller`, `Vision Top-4` (`lr_mult=0.20`).
3. Bit-exact `0.000000` cross-document packed-sequence isolation across BOTH 10 QSA full-attention layers (block-diagonal 4D mask) AND 30 GDN `linear_attention` layers (per-document $O(T)$ segment state reset + EOS boundary PLE reset).
4. Zero-copy streaming `modelopt_mixed` vLLM checkpoint exporter + compact `~6 GB` surgical delta checkpoint save/load with SHA-256 receipts.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import torch
import torch.nn as nn

from gemma41.apollo_optimizer import ApolloMergedOptimizer
from gemma41.common import atomic_write_json
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer, StreamingSafetensorsWriter
from gemma41.qwen4_engine.qwen4_loop64 import Qwen4Loop64Config, Qwen4MiddleLoop64Controller
from gemma41.qwen4_engine.qwen4_quant import (
    CoatQwen4Controller,
    ENGRAM_EMBED_DIM,
    ENGRAM_SHARD_SIZE,
    MmapShardedFP8NGramEmbedding,
    Qwen4MXFP8Linear,
    dequant_mxfp8_weight,
    pack_mxfp8_weight,
    run_checkpointed_layer,
)
from gemma41.qwen4_engine.qwen4_split_moe import (
    PackedNVFP4Expert,
    Qwen4SurgicalMoEBank,
    wrap_qwen4_router_with_pass_adapter,
)

PROTECT_EXACT_ADAMW_PATTERNS: tuple[str, ...] = (
    "norm",
    "layernorm",
    "rmsnorm",
    "mlp.gate",
    "shared_expert",
    "hyper_connection",
    "indexer",
    "a_log",
    "dt_bias",
    "conv1d",
    "scale",
    "bridge_pass2",
    "bridge_mp",
    "asym_skip_bridges",
    "pass2_routers",
    "mp_routers",
    "mp_form_routers",
    "bridge_plan",
    "plan_routers",
    "plan_gate",
    "mp_halt_head",
    "mp_iter_phase_emb",
    "cortical_vertical_mhc",
    "hub_pseudo_q",
    "hub_alpha_gates",
    "td_down",
    "td_up",
    "td_hub_emb",
    "precision_logits",
    "bac_trunk",
    "gamma_bac",
    "alpha_dyn",
    "thalamic_bus",
    "ouro_qexit",
    "dend_act",
    "dend_in",
    "dend_out",
    "vert_alpha_gate",
    "stream_gain",
    "speculator",
)


def compute_packed_segment_spans(doc_ids_1d: torch.Tensor) -> list[tuple[int, int]]:
    """Return contiguous `(start, end)` half-open spans for a 1D tensor of document IDs `[T]`."""
    vals = doc_ids_1d.detach().cpu().tolist()
    if not vals:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    cur = vals[0]
    for i in range(1, len(vals)):
        if vals[i] != cur:
            spans.append((start, i))
            start = i
            cur = vals[i]
    spans.append((start, len(vals)))
    return spans


def build_packed_qwen4_masks(
    doc_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[int, int]]]]:
    """Build exact block-diagonal 4D additive causal mask for QSA, reset 1D per-doc position IDs,
    and per-batch segment spans for exact `0.0` cross-doc GDN state reset!
    """
    bsz, seq = doc_ids.shape
    dev = doc_ids.device
    idx = torch.arange(seq, device=dev)
    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [T, T] where row=q, col=k -> k <= q
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, T, T]
    allow = same_doc & causal.unsqueeze(0)
    min_val = torch.finfo(dtype).min
    mask_4d = torch.where(allow, torch.zeros((), dtype=dtype, device=dev), torch.full((), min_val, dtype=dtype, device=dev))
    mask_4d = mask_4d.unsqueeze(1)  # [B, 1, T, T]

    # Reset position IDs to 0 at each packed document boundary so RoPE is identical to standalone doc!
    pos_1d = torch.zeros((bsz, seq), dtype=torch.long, device=dev)
    batch_spans: list[list[tuple[int, int]]] = []
    for b in range(bsz):
        spans = compute_packed_segment_spans(doc_ids[b])
        batch_spans.append(spans)
        for s, e in spans:
            pos_1d[b, s:e] = torch.arange(e - s, dtype=torch.long, device=dev)
    return mask_4d, pos_1d, batch_spans


def _run_decoder_layer_with_segment_isolation(
    decoder_layer: nn.Module,
    hidden_states: torch.Tensor,
    *,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    ple_input_ids: torch.Tensor | None,
    batch_spans: list[list[tuple[int, int]]] | None,
) -> torch.Tensor:
    """Execute one `Qwen4ExpTextDecoderLayer` with exact `0.0` cross-doc isolation across PLE, GDN, and QSA!"""
    # 1. Engram PLE (layers[1] only): run segment-by-segment if packed so conv1d & n-gram history reset cleanly
    if getattr(decoder_layer, "ple", None) is not None and ple_input_ids is not None:
        if batch_spans is not None and any(len(sp) > 1 for sp in batch_spans):
            ple_out = torch.empty_like(hidden_states)
            for b, spans in enumerate(batch_spans):
                for s, e in spans:
                    ple_out[b : b + 1, s:e] = decoder_layer.ple(
                        hidden_states[b : b + 1, s:e],
                        ple_input_ids[b : b + 1, s:e],
                        cache=None,
                        conv_mask=None,
                    )
            hidden_states = hidden_states + ple_out
        else:
            hidden_states = hidden_states + decoder_layer.ple(
                hidden_states, ple_input_ids, cache=None, conv_mask=None
            )

    # 2. Attention / GDN block with 4-stream Hyper-Connection
    h_in, hyper_input, injection_weights = decoder_layer.attn_hyper_connection(hidden_states)
    if getattr(decoder_layer, "layer_type", "linear_attention") == "linear_attention":
        if batch_spans is not None and any(len(sp) > 1 for sp in batch_spans):
            # O(T) segment-isolated GDN: identical FLOPs, bit-exact 0.0 cross-document state leakage!
            gdn_out = torch.empty_like(h_in)
            for b, spans in enumerate(batch_spans):
                for s, e in spans:
                    gdn_out[b : b + 1, s:e] = decoder_layer.linear_attn(
                        h_in[b : b + 1, s:e], cache=None, attention_mask=None
                    )
            attn_out = gdn_out
        else:
            attn_out = decoder_layer.linear_attn(h_in, cache=None, attention_mask=None)
    else:
        if batch_spans is not None and any(len(sp) > 1 for sp in batch_spans):
            # O(sum T_k^2) < O(T^2) segment-isolated QSA + Indexer: faster, less VRAM, and
            # eliminates `indexer_compress_ratio=4` cross-document boundary pooling (0.0 leakage!).
            cos_all, sin_all = position_embeddings
            qsa_out = torch.empty_like(h_in)
            for b, spans in enumerate(batch_spans):
                for s, e in spans:
                    seg_len = e - s
                    seg_pos = (cos_all[b : b + 1, s:e], sin_all[b : b + 1, s:e])
                    if attention_mask is not None and attention_mask.dtype == torch.bool:
                        seg_mask = attention_mask[b : b + 1, :, s:e, s:e]
                    else:
                        idx_seg = torch.arange(seg_len, device=h_in.device)
                        seg_mask = (idx_seg.unsqueeze(0) <= idx_seg.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
                    seg_o, _ = decoder_layer.self_attn(
                        h_in[b : b + 1, s:e],
                        seg_pos,
                        attention_mask=seg_mask,
                        cache=None,
                    )
                    qsa_out[b : b + 1, s:e] = seg_o
            attn_out = qsa_out
        else:
            attn_out, _ = decoder_layer.self_attn(
                h_in,
                position_embeddings,
                attention_mask=attention_mask,
                cache=None,
            )

    injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)

    # 3. 256-Expert MoE + Shared Expert block with 4-stream Hyper-Connection (100% fused across all tokens!)
    h_in, hyper_input, injection_weights = decoder_layer.mlp_hyper_connection(hidden_states)
    mlp_out = decoder_layer.mlp(h_in)
    injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    hidden_states = hyper_input + injection.flatten(-2)
    return hidden_states


@dataclass
class Qwen4SurgicalFreezeConfig:
    freeze_layers_below: int = 12
    freeze_layers_above: int = 40  # Q33: set 39 to lock L39 100% bit-exact Base (26/32 long-tail + 15 syntax experts!)
    freeze_embed_tokens: bool = True
    freeze_lm_head: bool = True
    freeze_engram_ple: bool = True
    active_specialists_per_layer: int = 64
    hyper_connection_lr_mult: float = 0.25
    vision_top4_lr_mult: float = 0.20
    mxfp8_ste_enabled: bool = True
    nvfp4_ste_enabled: bool = True


class LoadedQwen4SurgicalBundle:
    """Unified runtime bundle for Qwen4-35B-A3B-NVFP4 Surgical Split-Memory QAT + 64L Loop + SpecLoop-MP."""

    def __init__(
        self,
        *,
        model_dir: Path,
        config: Any,
        tokenizer: Any,
        lm: nn.Module,
        lm_head: nn.Module,
        moe_banks: list[Qwen4SurgicalMoEBank],
        mxfp8_modules: dict[str, Qwen4MXFP8Linear],
        weight_map: dict[str, str],
        shard_handles: dict[str, Any],
        device: torch.device,
        secondary_device: torch.device | None,
        freeze_cfg: Qwen4SurgicalFreezeConfig,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.config = config
        self.tokenizer = tokenizer
        self.lm = lm
        self.lm_head = lm_head
        self.moe_banks = moe_banks
        self.mxfp8_modules = mxfp8_modules
        self.weight_map = weight_map
        self.shard_handles = shard_handles
        self.device = device
        self.secondary_device = secondary_device
        self.freeze_cfg = freeze_cfg
        self.coat = CoatQwen4Controller()
        self.loop_controller: Qwen4MiddleLoop64Controller | None = None
        self.loop_enabled: bool = False
        self.expert_optimizer = DDR5ExpertBankOptimizer(lr=1e-5, rank=64)
        # Q31 FIX: Track every backbone key modified in prior stages (or loaded from checkpoint) so
        # `--freeze-backbone-experts-only` cartridges NEVER wipe `trainable_backbone.pt` on save or skip on export!
        self.modified_backbone_keys: set[str] = set()

    def attach_loop64_controller(
        self,
        cfg: Qwen4Loop64Config | None = None,
        *,
        enable: bool = True,
    ) -> Qwen4MiddleLoop64Controller:
        self.loop_controller = Qwen4MiddleLoop64Controller(cfg or Qwen4Loop64Config()).to(self.device)
        self.loop_enabled = bool(enable)
        return self.loop_controller

    def configure_domain_specialists(
        self,
        per_layer_specialists: dict[int, list[int]] | None = None,
        *,
        probe_report_path: Path | None = None,
        routing_table_path: Path | None = None,
        directed_rsi_profile: str = "omni_balanced",
        subspace_round: int = 0,
        active_specialists_override: int | None = None,
    ) -> dict[int, list[int]]:
        """Promote `Top-K/256` specialist experts in `L12..L39`; freeze `L0..L11` & untouched generalists.

        Supports BOTH:
          1. `Q29` Directed-RSI Expert Routing Table (`routing_table_path` -> `configs/qwen4_35b_directed_rsi_expert_table.json`):
             Hard-protects ALL `universal_backbone_hubs_freeze` and (for STEM/Code/RTL/Planning profiles) ALL
             `affect_voice_protected` experts with zero slice truncation, while surgically selecting exact domain
             specialists + dormant "Dark Matter" spare experts (`k=32` unlocks ~2x speedup & single-GPU 16-24 GB QAT)!
          2. `Q28` Orthogonal Specialist Subspace Rotation (`subspace_round >= 1` when `routing_table_path is None`):
             `round=0` -> 64/256, `round=1` -> 96/256, `round=2` -> 128/256 (50% cap) with 0 extra GPU VRAM!
        """
        selected: dict[int, list[int]] = {}
        probe_mp: dict[str, list[int]] = {}
        if probe_report_path is not None and probe_report_path.exists():
            rep = json.loads(probe_report_path.read_text(encoding="utf-8"))
            probe_mp = rep.get("top16_math_physics_specialist_experts_L12_L39", {})

        routing_per_layer: dict[str, Any] = {}
        if routing_table_path is not None and routing_table_path.exists():
            rt_obj = json.loads(routing_table_path.read_text(encoding="utf-8"))
            routing_per_layer = rt_obj.get("per_layer", {})

        k_active = int(active_specialists_override or self.freeze_cfg.active_specialists_per_layer)
        r_idx = max(0, int(subspace_round))
        for li, bank in enumerate(self.moe_banks):
            if li >= self.freeze_cfg.freeze_layers_above:
                bank.freeze_all_experts()
                selected[li] = []
                continue
            if li < self.freeze_cfg.freeze_layers_below:
                # Special Phase-B "Escape Native RLHF" surgical unlock:
                # Under `anti_sycophancy`, ONLY unfreeze the 4-8 `pure_servility_retrain` switches in L05..L11
                # (e.g. L06.E212 15.2x knee-jerk apology trigger) while keeping 97% of L05..L11
                # (all universal hubs, confident twin L06.E018, long-tail engrams, syntax & STEM/Coding/RTL experts) 100% bit-exact frozen!
                if directed_rsi_profile == "anti_sycophancy" and li >= 5 and f"L{li}" in routing_per_layer:
                    rl_early = routing_per_layer[f"L{li}"]
                    u_early = set(int(e) for e in rl_early.get("universal_backbone_hubs_freeze", []))
                    c_early = set(int(e) for e in rl_early.get("confident_empathy_wit_protected", []))
                    lt_early = set(int(e) for e in rl_early.get("protected_long_tail_engrams", []))
                    op_early = set(int(e) for e in rl_early.get("operational_syntax_protected", []))
                    ban_early = u_early | c_early | lt_early | op_early
                    s_early = [
                        int(e) % bank.num_experts
                        for e in rl_early.get("pure_servility_retrain", [])
                        if int(e) not in ban_early
                    ]
                    if s_early:
                        eids_early = sorted(set(s_early))
                        bank.configure_trainable_specialists(eids_early, optimizer=self.expert_optimizer)
                        selected[li] = eids_early
                        continue
                bank.freeze_all_experts()
                selected[li] = []
                continue
            if per_layer_specialists is not None and li in per_layer_specialists:
                eids = sorted({int(e) for e in per_layer_specialists[li]})[:k_active]
            elif f"L{li}" in routing_per_layer:
                # Q29 + Q33 Triaged Directed-RSI Routing Table mode:
                # Hard-protect universal hubs, Q33 502 long-tail engrams, Q33 41 Operational-Syntax experts, & affective experts!
                rl = routing_per_layer[f"L{li}"]
                univ_freeze = set(int(e) for e in rl.get("universal_backbone_hubs_freeze", []))
                long_tail_prot = set(int(e) for e in rl.get("protected_long_tail_engrams", []))
                op_syntax_prot = set(int(e) for e in rl.get("operational_syntax_protected", []))
                verilog_anchors = set(int(e) for e in rl.get("causal_verilog_rtl_anchors", []))
                q33_global_lock = univ_freeze | long_tail_prot | op_syntax_prot

                aff_prot = set(int(e) for e in rl.get("affect_voice_protected", []))
                conf_wit_prot = set(int(e) for e in rl.get("confident_empathy_wit_protected", []))
                servility_p = [int(e) for e in rl.get("pure_servility_retrain", [])]
                stem_p = [int(e) for e in rl.get("stem_math_phys_chem_top16", [])]
                code_p = [int(e) for e in rl.get("coding_swe_top16", [])]
                rtl_p = [int(e) for e in rl.get("silicon_rtl_eda_top16", [])]
                plan_p = [int(e) for e in rl.get("planning_comm_top16", [])]
                aff_p = [int(e) for e in rl.get("affect_voice_protected", [])]
                # Prefer Q33 triaged `recruitable_shadow_twins_pool` (777 safe slots) over legacy untriaged dark pool!
                dark_p = [
                    int(e)
                    for e in (
                        rl.get("recruitable_shadow_twins_pool")
                        if "recruitable_shadow_twins_pool" in rl
                        else rl.get("dormant_dark_matter_pool", [])
                    )
                ]
                ranked_twins = rl.get("shadow_twins_ranked_by_domain") or {}
                twin_stem = [int(e) for e in ranked_twins.get("stem", [])] + dark_p
                twin_code = [int(e) for e in ranked_twins.get("coding_rtl", [])] + dark_p
                twin_plan = [int(e) for e in ranked_twins.get("planning_comm", [])] + dark_p
                twin_voice = [int(e) for e in ranked_twins.get("voice_affect", [])] + dark_p

                # Disjoint dark-matter slices per domain when domain-ranked shadow twins are absent
                dark_a = twin_stem if ranked_twins.get("stem") else (dark_p[0::3] + dark_p[1::3] + dark_p[2::3])
                dark_b = twin_code if ranked_twins.get("coding_rtl") else (dark_p[1::3] + dark_p[2::3] + dark_p[0::3])
                dark_c = twin_plan if ranked_twins.get("planning_comm") else (dark_p[2::3] + dark_p[0::3] + dark_p[1::3])
                dark_v = twin_voice if ranked_twins.get("voice_affect") else dark_c

                eng_core_lock = set(stem_p) | set(code_p) | set(rtl_p) | verilog_anchors

                if directed_rsi_profile == "voice_affect":
                    protect = q33_global_lock | verilog_anchors
                    pools = [(aff_p, 12), (plan_p, 12), (dark_v, max(8, k_active - 24))]
                elif directed_rsi_profile == "anti_sycophancy":
                    # Surgically retrain pure RLHF servility reflexes + boundary stance while shielding warm empathy/wit & ALL STEM/Code/RTL!
                    protect = q33_global_lock | conf_wit_prot | eng_core_lock
                    pools = [(servility_p, 12), (aff_p, 10), (plan_p, 10), (dark_v, max(0, k_active - 32))]
                elif directed_rsi_profile == "stem_deep":
                    protect = q33_global_lock | aff_prot | verilog_anchors
                    pools = [(stem_p, min(20, k_active // 2)), (dark_a, k_active)]
                elif directed_rsi_profile == "coding_rtl":
                    protect = q33_global_lock | aff_prot
                    q_rtl = max(8, k_active // 3)
                    q_code = max(8, k_active // 3)
                    pools = [(rtl_p, q_rtl), (code_p, q_code), (dark_b, k_active)]
                elif directed_rsi_profile == "planning_comm":
                    protect = q33_global_lock | aff_prot | verilog_anchors
                    pools = [(plan_p, min(20, k_active // 2)), (dark_c, k_active)]
                elif directed_rsi_profile == "dark_matter_only":
                    protect = q33_global_lock | aff_prot | verilog_anchors
                    pools = [(dark_p, k_active)]
                else:
                    # Default `omni_balanced`: exact Q29 + Q33 triaged recommendation rotated cleanly by `r_idx`
                    protect = q33_global_lock | aff_prot
                    dark_rot = dark_p[r_idx * 8 :] + dark_p[: r_idx * 8] if dark_p else []
                    pools = [(stem_p, 18), (code_p, 12), (rtl_p, 12), (plan_p, 8), (dark_rot, k_active)]

                picked_d: list[int] = []
                seen_d: set[int] = set()
                for pool, quota in pools:
                    added = 0
                    for e in pool:
                        ei = e % bank.num_experts
                        if ei not in seen_d and ei not in protect:
                            picked_d.append(ei)
                            seen_d.add(ei)
                            added += 1
                            if added >= quota or len(picked_d) >= k_active:
                                break
                    if len(picked_d) >= k_active:
                        break
                # Deterministic fallback fill if pools had fewer than k_active non-protected experts
                cand = (li * 37 + r_idx * 31) % bank.num_experts
                while len(picked_d) < k_active:
                    if cand not in seen_d and cand not in protect:
                        picked_d.append(cand)
                        seen_d.add(cand)
                    cand = (cand + 7) % bank.num_experts
                eids = sorted(picked_d[:k_active])
            else:
                # Full deterministic 256-expert ordering seeded by empirical Math/Physics probe + coprime stride 7!
                all_order: list[int] = []
                seen_e: set[int] = set()
                for e in probe_mp.get(f"L{li}", [])[:16]:
                    ei = int(e) % bank.num_experts
                    if ei not in seen_e:
                        all_order.append(ei)
                        seen_e.add(ei)
                cand = (li * 37) % bank.num_experts
                while len(all_order) < bank.num_experts:
                    if cand not in seen_e:
                        all_order.append(cand)
                        seen_e.add(cand)
                    cand = (cand + 7) % bank.num_experts
                if r_idx == 0:
                    picked = all_order[:k_active]
                else:
                    anchor_k = k_active // 2
                    fresh_k = k_active - anchor_k
                    max_start = max(anchor_k, bank.num_experts - fresh_k)
                    # Cap cumulative specialized capacity at <= 50% (128/256) so 50% stay byte-exact frozen generalists!
                    fresh_start = min(k_active + (r_idx - 1) * fresh_k, max_start)
                    picked = all_order[:anchor_k] + all_order[fresh_start : fresh_start + fresh_k]
                eids = sorted(picked)
            bank.configure_trainable_specialists(eids, optimizer=self.expert_optimizer)
            selected[li] = eids
        return selected

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        use_loop64: bool | None = None,
        use_checkpoint: bool = False,
        use_coat: bool = False,
        use_mord_spec: bool = False,
        enable_mp_subloop: bool = True,
        enable_mp_formulation: bool = True,
        enable_plan_peak: bool = False,
        mp_micro_iters: int = 1,
        force_mp_mask: torch.Tensor | None = None,
        force_plan_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run full Qwen4-35B-A3B forward returning `[B, T, 2048]` `h_mixed` BEFORE `lm_head` (for chunked CE!)."""
        from transformers.masking_utils import create_causal_mask

        ids = input_ids.to(self.device)
        bsz, seq = ids.shape
        emb = self.lm.embed_tokens(ids)

        if doc_ids is not None:
            cmask, pos_1d, batch_spans = build_packed_qwen4_masks(doc_ids.to(self.device), dtype=emb.dtype)
        else:
            pos_1d = torch.arange(seq, device=self.device).unsqueeze(0).expand(bsz, -1)
            cmask = create_causal_mask(
                config=self.lm.config,
                inputs_embeds=emb,
                attention_mask=None,
                cache=None,
                position_ids=pos_1d,
                allow_is_causal_skip=False,
            )
            batch_spans = None

        pos_3d = pos_1d.unsqueeze(0).expand(3, bsz, -1)
        pos_emb = self.lm.rotary_emb(emb, pos_3d)
        h = emb.repeat(1, 1, self.lm.config.hc_count)

        run_loop = (self.loop_enabled if use_loop64 is None else use_loop64) and (self.loop_controller is not None)
        ctrl = self.loop_controller
        for bank in self.moe_banks:
            bank.pass_fired_experts.clear()
            bank.last_pass1_selected_experts = None

        def _call_layer(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
            bank = self.moe_banks[li]
            adapter = ctrl.get_router_adapter(li, pass_idx) if (ctrl is not None and run_loop) else None
            thal_state = ctrl.current_thalamic_state if (ctrl is not None and run_loop and pass_idx >= 2) else None
            thal_bus = ctrl.thalamic_bus if (ctrl is not None and run_loop and pass_idx >= 2) else None
            # Capture immutable SFA history snapshot BEFORE checkpointing so backward recomputation matches forward bit-for-bit!
            fired_snap = tuple(bank.pass_fired_experts)
            bank._last_routed_indices = None

            def _run_layer_body(h_arg: torch.Tensor) -> torch.Tensor:
                # Q33.1 vLLM-Aligned Zero-KV-Mutation SB8: micro-loop re-entry runs ONLY stateless MoE (0 GDN/QSA drift!)
                if ctrl is not None and ctrl.cfg.vllm_aligned_mode and pass_idx >= 2:
                    h_in_m, hyper_in, inj_w = lyr.mlp_hyper_connection(h_arg)
                    mlp_o = lyr.mlp(h_in_m)
                    inj = mlp_o.unsqueeze(-2) * inj_w.unsqueeze(-1)
                    return hyper_in + inj.flatten(-2)
                return _run_decoder_layer_with_segment_isolation(
                    lyr,
                    h_arg,
                    position_embeddings=pos_emb,
                    attention_mask=cmask,
                    ple_input_ids=ids,
                    batch_spans=batch_spans,
                )

            def _inner_with_thal(h_arg: torch.Tensor, z_arg: torch.Tensor) -> torch.Tensor:
                bank.active_pass_router_adapter = adapter
                bank.active_thalamic_state = z_arg
                bank.active_thalamic_bus = thal_bus
                bank.active_fired_snapshot = fired_snap
                try:
                    return _run_layer_body(h_arg)
                finally:
                    bank.active_pass_router_adapter = None
                    bank.active_thalamic_state = None
                    bank.active_thalamic_bus = None
                    bank.active_fired_snapshot = None

            def _inner_plain(h_arg: torch.Tensor) -> torch.Tensor:
                bank.active_pass_router_adapter = adapter
                bank.active_thalamic_state = None
                bank.active_thalamic_bus = None
                bank.active_fired_snapshot = fired_snap
                try:
                    return _run_layer_body(h_arg)
                finally:
                    bank.active_pass_router_adapter = None
                    bank.active_fired_snapshot = None

            has_trainable_here = bool(bank.trainable_specialist_ids) or any(p.requires_grad for p in lyr.parameters())
            if torch.is_grad_enabled() and (self.lm.training or bank.training) and has_trainable_here and not h_in.requires_grad:
                # Guarantee `checkpoint(..., use_reentrant=False)` and custom MoE autograd preserve full backward
                # through `L05..L11` (`L06.E212` anti-sycophancy) and `L12..L39` under `--freeze-backbone-experts-only`!
                h_in = h_in.detach().requires_grad_(True)
            do_ckpt = bool(use_checkpoint and (li >= self.freeze_cfg.freeze_layers_below or bool(bank.trainable_specialist_ids)))
            if thal_state is not None:
                out_h = run_checkpointed_layer(_inner_with_thal, h_in, thal_state, use_checkpoint=do_ckpt)
            else:
                out_h = run_checkpointed_layer(_inner_plain, h_in, use_checkpoint=do_ckpt)

            # Commit SFA history & CLSRouterBalance load count ONCE in forward (NEVER during backward recomputation!)
            routed_idx = bank._last_routed_indices
            bank._last_routed_indices = None
            if routed_idx is not None:
                if pass_idx == 1:
                    bank.last_pass1_selected_experts = routed_idx
                bank.pass_fired_experts.append(routed_idx)
                if adapter is not None and bank.training and hasattr(adapter, "record_routed_experts"):
                    adapter.record_routed_experts(routed_idx)
            return out_h

        try:
            with self.coat.activation_context(enabled=use_coat):
                if run_loop and ctrl is not None:
                    h_out, telemetry = ctrl.forward_layers(
                        self.lm.layers,
                        h,
                        _call_layer,
                        use_mord_spec=use_mord_spec,
                        enable_mp_subloop=enable_mp_subloop,
                        enable_mp_formulation=enable_mp_formulation,
                        enable_plan_peak=enable_plan_peak,
                        mp_micro_iters=mp_micro_iters,
                        force_mp_mask=force_mp_mask,
                        force_plan_mask=force_plan_mask,
                    )
                else:
                    h_cur = h
                    for li in range(len(self.lm.layers)):
                        h_cur = _call_layer(li, self.lm.layers[li], h_cur, 1)
                    h_out = h_cur
                    telemetry = {"effective_main_layers": len(self.lm.layers), "mord_skip_ratio": 0.0, "mp_trigger_ratio": 0.0}

                h_mixed = self.lm.hyper_connection_mixer(h_out)
            return h_mixed, telemetry
        finally:
            for bank in self.moe_banks:
                bank.pass_fired_experts.clear()
                bank.last_pass1_selected_experts = None
                bank._last_routed_indices = None

    def chunked_lm_head_ce_loss(
        self,
        h_mixed: torch.Tensor,
        labels: torch.Tensor,
        *,
        chunk_tokens: int = 256,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Exact mathematically bit-equivalent chunked `lm_head` cross-entropy saving `~6.2 GiB` VRAM on 248K vocab!"""
        shift_h = h_mixed[:, :-1, :].reshape(-1, h_mixed.shape[-1])
        shift_y = labels[:, 1:].reshape(-1)
        valid_total = (shift_y != ignore_index).sum().clamp_min(1).float()
        loss_sum = h_mixed.new_zeros((), dtype=torch.float32)
        n_tok = shift_h.shape[0]

        def _chunk_ce(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
            lg = self.lm_head(hc).float()
            return nn.functional.cross_entropy(lg, yc, ignore_index=ignore_index, reduction="sum")

        for s in range(0, n_tok, chunk_tokens):
            e = min(n_tok, s + chunk_tokens)
            yc = shift_y[s:e]
            if not bool((yc != ignore_index).any()):
                continue
            hc = shift_h[s:e]
            if torch.is_grad_enabled():
                c_loss = run_checkpointed_layer(_chunk_ce, hc, yc, use_checkpoint=True)
            else:
                c_loss = _chunk_ce(hc, yc)
            loss_sum = loss_sum + c_loss
        return loss_sum / valid_total

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
        use_loop64: bool | None = None,
        use_checkpoint: bool = False,
        use_coat: bool = False,
        use_mord_spec: bool = False,
        enable_mp_subloop: bool = True,
        enable_mp_formulation: bool = True,
        enable_plan_peak: bool = False,
        mp_micro_iters: int = 1,
        force_mp_mask: torch.Tensor | None = None,
        force_plan_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run full Qwen4-35B-A3B forward (40L native or 64L+TriPeak-Loop+CorticalVerticalMHC) with exact packed-doc isolation."""
        h_mixed, telemetry = self.forward_hidden(
            input_ids,
            doc_ids=doc_ids,
            use_loop64=use_loop64,
            use_checkpoint=use_checkpoint,
            use_coat=use_coat,
            use_mord_spec=use_mord_spec,
            enable_mp_subloop=enable_mp_subloop,
            enable_mp_formulation=enable_mp_formulation,
            enable_plan_peak=enable_plan_peak,
            mp_micro_iters=mp_micro_iters,
            force_mp_mask=force_mp_mask,
            force_plan_mask=force_plan_mask,
        )
        return self.lm_head(h_mixed), telemetry

    def build_apollo_optimizer(
        self,
        *,
        lr: float = 2e-5,
        weight_decay: float = 0.01,
        apollo_rank: int = 64,
        loop_lr_mult: float = 1.0,
        loop_gate_lr_boost: float = 8.0,
        loop_proj_lr_boost: float = 2.0,
    ) -> ApolloMergedOptimizer:
        """Build `ApolloMergedOptimizer` enforcing exact AdamW on routers/HC/GDN-state/loop64 and APOLLO on large 2D matrices.

        Zero-initialized Q28.1 loop gates (`alpha_gate`, `hub_alpha_gates`, `gamma_bac`, `alpha_dyn`, `precision_logits`,
        `act_logits`, `mp_iter_phase_emb`, `inhibit_raw`, `beta_inject`, `stream_gain`, `mix_logits`) receive a dedicated
        zero-decay high-LR group (`loop_lr * loop_gate_lr_boost` when `loop_lr_mult > 1.0`) so bounded `tanh` gates can
        open cleanly to `0.04-0.12` within 200-step RSI rounds instead of stalling at `0.002-0.005`.
        """
        adamw_std: list[nn.Parameter] = []
        adamw_hc: list[nn.Parameter] = []
        adamw_loop_gates: list[nn.Parameter] = []
        adamw_loop64: list[nn.Parameter] = []
        apollo_2d: list[nn.Parameter] = []
        loop_gate_tokens = (
            "alpha_gate",
            "hub_alpha_gates",
            "gamma_bac",
            "alpha_dyn",
            "precision_logits",
            "act_logits",
            "mp_iter_phase_emb",
            "inhibit_raw",
            "beta_inject",
            "stream_gain",
            "mix_logits",
        )

        modules_to_scan: list[tuple[str, nn.Module]] = [("lm", self.lm), ("lm_head", self.lm_head)]
        if self.loop_controller is not None:
            modules_to_scan.append(("loop64", self.loop_controller))

        seen: set[int] = set()
        for prefix, mod in modules_to_scan:
            for name, p in mod.named_parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                full_name = f"{prefix}.{name}".lower()
                is_hc = "hyper_connection" in full_name
                is_loop = prefix == "loop64"
                is_protected = (p.ndim < 2) or (min(p.shape) <= apollo_rank) or any(
                    pat in full_name for pat in PROTECT_EXACT_ADAMW_PATTERNS
                )
                if is_loop:
                    if any(tok in full_name for tok in loop_gate_tokens):
                        adamw_loop_gates.append(p)
                    else:
                        adamw_loop64.append(p)
                elif is_hc:
                    adamw_hc.append(p)
                elif is_protected:
                    adamw_std.append(p)
                else:
                    apollo_2d.append(p)

        groups: list[dict[str, Any]] = []
        if adamw_std:
            groups.append({"params": adamw_std, "kind": "adamw", "lr": lr, "weight_decay": weight_decay})
        if adamw_hc:
            groups.append({
                "params": adamw_hc,
                "kind": "adamw",
                "lr": lr * self.freeze_cfg.hyper_connection_lr_mult,
                "weight_decay": weight_decay,
            })
        eff_gate_boost = float(loop_gate_lr_boost) if float(loop_lr_mult) > 1.0 else 1.0
        eff_proj_boost = float(loop_proj_lr_boost) if float(loop_lr_mult) > 1.0 else 1.0
        if adamw_loop_gates:
            groups.append({
                "params": adamw_loop_gates,
                "kind": "adamw",
                "lr": lr * float(loop_lr_mult) * eff_gate_boost,
                "weight_decay": 0.0,
            })
        if adamw_loop64:
            groups.append({
                "params": adamw_loop64,
                "kind": "adamw",
                "lr": lr * float(loop_lr_mult) * eff_proj_boost,
                "weight_decay": weight_decay,
            })
        if apollo_2d:
            groups.append({"params": apollo_2d, "kind": "apollo", "lr": lr, "weight_decay": weight_decay, "rank": apollo_rank})
        return ApolloMergedOptimizer(groups, lr=lr, weight_decay=weight_decay)

    def zero_all_expert_grads(self) -> None:
        from .qwen4_split_moe import flush_all_async_specialist_grads
        flush_all_async_specialist_grads()
        for bank in self.moe_banks:
            bank._pending_grads.clear()
            if bank._slot_touched:
                bank._slot_touched = [False] * len(bank._slot_touched)
            bank._all_slots_touched = False
            bank._any_slot_touched = False
            bank._has_non_slab_grads = False

    def total_pending_expert_grad_sq_norm(self) -> float:
        from .qwen4_split_moe import flush_all_async_specialist_grads
        flush_all_async_specialist_grads()
        return sum(bank.pending_grad_sq_norm(_already_flushed=True) for bank in self.moe_banks)

    def step_all_experts(
        self,
        *,
        lr: float | None = None,
        max_grad_norm: float = 1.0,
        backbone_grad_sq_norm: float = 0.0,
        grad_scale: float = 1.0,
    ) -> dict[str, Any]:
        exp_sq = self.total_pending_expert_grad_sq_norm() * (grad_scale**2)
        total_norm = math.sqrt(max(0.0, backbone_grad_sq_norm + exp_sq))
        clip_scale = min(1.0, max_grad_norm / (total_norm + 1e-6)) if max_grad_norm > 0 else 1.0
        step_dev = self.secondary_device if (self.secondary_device is not None and self.secondary_device.type == "cuda") else self.device
        updated = 0
        for bank in self.moe_banks:
            updated += bank.apply_accumulated_step(
                lr=lr,
                global_clip_scale=clip_scale,
                grad_scale=grad_scale,
                refresh_packed_cache=True,
                compute_device=step_dev,
                _already_flushed=True,
            )
        return {"updated_expert_matrices": updated, "global_grad_norm": round(total_norm, 5), "clip_scale": round(clip_scale, 5)}

    @torch.no_grad()
    def reset_cls_router_biases(self) -> None:
        """Reset `CLSRouterBalance` dynamic biases & load counters cleanly on subspace rotation (`Subspace B -> C`)."""
        if self.loop_controller is None:
            return
        for li in range(len(self.moe_banks)):
            for adapter in self.loop_controller.all_router_adapters_for_layer(li):
                if hasattr(adapter, "cls_expert_bias"):
                    adapter.cls_expert_bias.zero_()
                if hasattr(adapter, "cls_expert_load"):
                    adapter.cls_expert_load.zero_()
                    adapter._load_steps = 0

    @torch.no_grad()
    def update_cls_router_biases(self, *, eta: float = 0.002, max_abs: float = 1.5) -> None:
        """Q28.1 CLSRouterBalance: update lossless dynamic router bias strictly on active rotated specialists."""
        if self.loop_controller is None:
            return
        for li, bank in enumerate(self.moe_banks):
            if not bank.trainable_specialist_ids:
                continue
            for adapter in self.loop_controller.all_router_adapters_for_layer(li):
                adapter.step_cls_balance_bias(bank.trainable_specialist_ids, eta=eta, max_abs=max_abs)

    def save_surgical_checkpoint(self, slot_dir: Path, *, step: int = 0, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Save compact `~5–7 GB` surgical delta checkpoint (trainable backbone + 64 specialists + loop64 + SHA-256)."""
        slot_dir = Path(slot_dir)
        slot_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        trainable_backbone = {
            k: v.detach().cpu()
            for k, v in self.lm.named_parameters()
            if v.requires_grad or k in self.modified_backbone_keys
        }
        self.modified_backbone_keys.update(trainable_backbone.keys())
        torch.save(trainable_backbone, slot_dir / "trainable_backbone.pt")

        if self.loop_controller is not None:
            torch.save(
                {"cfg": self.loop_controller.cfg.__dict__, "state_dict": self.loop_controller.state_dict()},
                slot_dir / "loop64_controller.pt",
            )

        specialist_payload: dict[str, Any] = {}
        for li, bank in enumerate(self.moe_banks):
            if not bank.active_masters:
                continue
            layer_spec: dict[int, dict[str, Any]] = {}
            for eid, (mg, mu, md) in bank.active_masters.items():
                layer_spec[eid] = {
                    "gate": (mg.q_fp8.cpu(), mg.scale_f32.cpu(), mg.input_scale_f32.cpu()),
                    "up": (mu.q_fp8.cpu(), mu.scale_f32.cpu(), mu.input_scale_f32.cpu()),
                    "down": (md.q_fp8.cpu(), md.scale_f32.cpu(), md.input_scale_f32.cpu()),
                }
            specialist_payload[f"L{li}"] = layer_spec
        torch.save(specialist_payload, slot_dir / "specialist_fp8_masters.pt")

        hashes: dict[str, str] = {}
        total_bytes = 0
        for p in sorted(slot_dir.glob("*.pt")):
            h = hashlib.sha256()
            with p.open("rb") as f:
                while chunk := f.read(1 << 20):
                    h.update(chunk)
            hashes[p.name] = h.hexdigest()
            total_bytes += p.stat().st_size

        manifest = {
            "step": int(step),
            "base_model_dir": str(self.model_dir),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "total_bytes": total_bytes,
            "sha256": hashes,
            "metadata": metadata or {},
        }
        atomic_write_json(slot_dir / "surgical_manifest.json", manifest)
        return manifest

    def export_modelopt_mixed_vllm_checkpoint(
        self,
        out_dir: Path,
        *,
        max_shard_bytes: int = 4_500_000_000,
    ) -> dict[str, Any]:
        """Stream a 100% vLLM-ready `modelopt_mixed` checkpoint with ZERO byte drift on frozen weights!

        - Updated `L12..L39` `Qwen4MXFP8Linear` layers -> repacked to exact OCP `MXFP8 E8M0` `(weight, weight_scale)`.
        - Updated `L12..L39` trainable specialist experts -> repacked from `Block16FP8MasterMatrix` to ModelOpt `NVFP4`.
        - Updated `L12..L39` BF16/FP32 params (routers, norms, shared experts, HC, QSA indexers) -> written directly.
        - ALL frozen keys (`L0..L11`, `192/256` generalist experts, `128` Engram PLE shards, `embed_tokens`, `lm_head`,
          `visual.*`, `mtp.*`) -> byte-exact pass-through straight from source safetensors!
        """
        from safetensors import safe_open

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        # Copy ALL non-safetensors metadata/tokenizer/config/tiktoken files & subdirectories (including model.safetensors.index.json, tiktoken.model, tokenizer-compat/)
        for fn in self.model_dir.iterdir():
            if fn.name in (".cache", ".git") or fn.suffix == ".safetensors":
                continue
            if fn.is_dir():
                shutil.copytree(fn, out_dir / fn.name, dirs_exist_ok=True)
            elif fn.is_file():
                shutil.copy2(fn, out_dir / fn.name)

        # Build override table for updated parameters only
        overrides: dict[str, torch.Tensor] = {}
        # 1. Repack trainable OR previously-modified MXFP8 attention weights
        for full_k, mod in self.mxfp8_modules.items():
            lm_weight_k = full_k.removeprefix("model.language_model.") + ".weight"
            if mod.weight.requires_grad or lm_weight_k in self.modified_backbone_keys:
                q_fp8, e8m0 = mod.export_mxfp8()
                overrides[f"{full_k}.weight"] = q_fp8.cpu()
                overrides[f"{full_k}.weight_scale"] = e8m0.cpu()

        # 2. Export updated non-MXFP8 trainable OR previously-modified backbone parameters
        lm_params = dict(self.lm.named_parameters())
        for name, p in lm_params.items():
            if not p.requires_grad and name not in self.modified_backbone_keys:
                continue
            full_k = f"model.language_model.{name}".replace(".mlp.gate.base_gate.", ".mlp.gate.")
            # Skip MXFP8 weights already repacked above
            mod_prefix = full_k.rsplit(".", 1)[0]
            if mod_prefix in self.mxfp8_modules:
                continue
            if full_k in self.weight_map:
                overrides[full_k] = p.detach().cpu()

        # 3. Repack ONLY modified specialist experts (frozen 192/256 & L0..L11 stay byte-exact original!)
        for li, bank in enumerate(self.moe_banks):
            for eid in sorted(bank.active_masters.keys()):
                packed = bank.export_expert_nvfp4(eid)
                ep = f"model.language_model.layers.{li}.mlp.experts.{eid}"
                overrides[f"{ep}.gate_proj.weight"] = packed.gate_u8
                overrides[f"{ep}.gate_proj.weight_scale"] = packed.gate_s
                overrides[f"{ep}.gate_proj.weight_scale_2"] = packed.gate_s2
                overrides[f"{ep}.up_proj.weight"] = packed.up_u8
                overrides[f"{ep}.up_proj.weight_scale"] = packed.up_s
                overrides[f"{ep}.up_proj.weight_scale_2"] = packed.up_s2
                overrides[f"{ep}.down_proj.weight"] = packed.down_u8
                overrides[f"{ep}.down_proj.weight_scale"] = packed.down_s
                overrides[f"{ep}.down_proj.weight_scale_2"] = packed.down_s2

        import gc

        by_src: dict[str, list[str]] = {}
        for k, fn in self.weight_map.items():
            by_src.setdefault(fn, []).append(k)

        overridden_count = 0
        passthrough_count = 0
        total_bytes = 0
        shard_names = sorted(by_src.keys())
        for src_fn in shard_names:
            src_path = self.model_dir / src_fn
            dst_path = out_dir / src_fn
            has_override = any(k in overrides for k in by_src[src_fn])
            if not has_override:
                shutil.copy2(src_path, dst_path)
                passthrough_count += len(by_src[src_fn])
                total_bytes += dst_path.stat().st_size
                continue

            writer = StreamingSafetensorsWriter(dst_path)
            with safe_open(str(src_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    orig_t = f.get_tensor(k)
                    if k in overrides:
                        ov_t = overrides.pop(k)
                        if ov_t.shape != orig_t.shape:
                            ov_t = ov_t.reshape(orig_t.shape)
                        if ov_t.dtype != orig_t.dtype:
                            ov_t = ov_t.to(orig_t.dtype)
                        writer.add_tensor(k, ov_t.contiguous())
                        overridden_count += 1
                    else:
                        writer.add_tensor(k, orig_t)
                        passthrough_count += 1
            total_bytes += writer.finalize()
            gc.collect()

        # Save sidecar 64L loop controller if attached
        if self.loop_controller is not None:
            torch.save(
                {"cfg": self.loop_controller.cfg.__dict__, "state_dict": self.loop_controller.state_dict()},
                out_dir / "qwen4_loop64_controller.pt",
            )

        return {
            "out_dir": str(out_dir),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "overridden_tensors": overridden_count,
            "passthrough_frozen_tensors": passthrough_count,
            "shards": len(shard_names),
            "total_safetensors_bytes": total_bytes,
        }


def load_surgical_qwen4_nvfp4(
    model_dir: str | Path,
    *,
    device: str = "cuda:0",
    secondary_device: str | None = None,
    freeze_cfg: Qwen4SurgicalFreezeConfig | None = None,
    preload_core_experts_to_secondary: bool = False,
    compile_cpu_packed_3d: bool = False,
) -> LoadedQwen4SurgicalBundle:
    """Load `local-inference-lab/Qwen4-35B-A3B-NVFP4` for exact surgical Split-Memory NVFP4-QAT training."""
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpTextRotaryEmbedding,
    )

    mdir = Path(model_dir)
    fcfg = freeze_cfg or Qwen4SurgicalFreezeConfig()
    dev = torch.device(device)
    sec_dev = torch.device(secondary_device) if secondary_device is not None else None

    cfg_raw = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    c_copy = dict(cfg_raw)
    c_copy.pop("quantization_config", None)
    c_copy["model_type"] = "qwen4_exp"
    c_copy["text_config"] = dict(c_copy["text_config"], model_type="qwen4_exp_text")
    c_copy["vision_config"] = dict(c_copy["vision_config"], model_type="qwen4_exp_vision")
    qcfg = Qwen4ExpConfig(**c_copy)
    tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
    wm: dict[str, str] = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

    shard_handles: dict[str, Any] = {}
    def _get_tensor(k: str, target_dev: str | torch.device = "cpu") -> torch.Tensor:
        fn = wm[k]
        if fn not in shard_handles:
            shard_handles[fn] = safe_open(str(mdir / fn), framework="pt", device="cpu")
        return shard_handles[fn].get_tensor(k).to(target_dev)

    with torch.device("meta"):
        full_m = Qwen4ExpForConditionalGeneration(qcfg)
    lm = full_m.model.language_model
    lm_head = full_m.lm_head

    # Strip giant 20.5 GB Engram table & 64 GB dense expert shells BEFORE `to_empty(cuda:0)`
    ple_mmap_holders: list[tuple[Any, MmapShardedFP8NGramEmbedding]] = []
    for li, lyr in enumerate(lm.layers):
        if getattr(lyr, "ple", None) is not None:
            ple_prefix = f"model.language_model.layers.{li}.ple.ple_embedding.ngram_embedding"
            ws_val = float(_get_tensor(f"{ple_prefix}.weight_scale", "cpu").float().item())
            mmap_emb = MmapShardedFP8NGramEmbedding(
                model_dir=mdir,
                weight_map=wm,
                shard_handles=shard_handles,
                prefix=ple_prefix,
                weight_scale=ws_val,
                num_shards=int(getattr(qcfg.text_config, "split_ngram_parts", 128)),
                shard_size=ENGRAM_SHARD_SIZE,
                embed_dim=ENGRAM_EMBED_DIM,
            )
            lyr.ple.ple_embedding.ngram_embedding = nn.Identity()
            ple_mmap_holders.append((lyr.ple.ple_embedding, mmap_emb))
        if hasattr(lyr, "mlp") and hasattr(lyr.mlp, "experts"):
            lyr.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(0), requires_grad=False)
            lyr.mlp.experts.down_proj = nn.Parameter(torch.empty(0), requires_grad=False)

    # Load backbone tensors with exact OCP MXFP8 E8M0 dequantization
    base_params: dict[str, torch.Tensor] = {}
    mxfp8_weight_keys: set[str] = set()
    for name, _ in list(lm.named_parameters()) + list(lm.named_buffers()):
        full_k = f"model.language_model.{name}"
        if ".mlp.experts." in full_k or "ngram_embedding" in full_k:
            continue
        if full_k in wm:
            t = _get_tensor(full_k, dev)
            if f"{full_k}_scale" in wm and f"{full_k}_scale_2" not in wm:
                t = dequant_mxfp8_weight(t, _get_tensor(f"{full_k}_scale", dev), out_dtype=torch.bfloat16)
                mxfp8_weight_keys.add(name)
            elif t.dtype not in (torch.bfloat16, torch.float32, torch.int64):
                t = t.to(torch.bfloat16)
            base_params[name] = t

    lm.to_empty(device=dev)
    lm.load_state_dict(base_params, strict=False, assign=True)
    for ple_emb_mod, mmap_emb in ple_mmap_holders:
        ple_emb_mod.ngram_embedding = mmap_emb
    lm.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=qcfg.text_config).to(dev)
    lm_head.to_empty(device=dev)
    lm_head.weight = nn.Parameter(_get_tensor("lm_head.weight", dev).to(torch.bfloat16), requires_grad=not fcfg.freeze_lm_head)

    # Wrap trainable L12..L39 MXFP8 Linear layers with `Qwen4MXFP8Linear` (MXFP8-STE QAT!)
    mxfp8_modules: dict[str, Qwen4MXFP8Linear] = {}
    for w_name in sorted(mxfp8_weight_keys):
        mod_path = w_name.rsplit(".", 1)[0]  # e.g. layers.12.linear_attn.in_proj_qkv
        parts = mod_path.split(".")
        parent: Any = lm
        for p_part in parts[:-1]:
            parent = parent[int(p_part)] if p_part.isdigit() else getattr(parent, p_part)
        leaf_name = parts[-1]
        orig_lin = getattr(parent, leaf_name)
        layer_idx = int(parts[1]) if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit() else -1
        is_trainable = fcfg.freeze_layers_below <= layer_idx < fcfg.freeze_layers_above
        wrapped = Qwen4MXFP8Linear(
            orig_lin.weight.detach(),
            bias=orig_lin.bias.detach() if getattr(orig_lin, "bias", None) is not None else None,
            ste_enabled=fcfg.mxfp8_ste_enabled and is_trainable,
        ).to(dev)
        wrapped.weight.requires_grad_(is_trainable)
        setattr(parent, leaf_name, wrapped)
        mxfp8_modules[f"model.language_model.{mod_path}"] = wrapped

    # Apply exact surgical freeze policy to all remaining backbone params
    for name, p in lm.named_parameters():
        if name.startswith("embed_tokens"):
            p.requires_grad_(not fcfg.freeze_embed_tokens)
        elif name.startswith("layers."):
            li = int(name.split(".")[1])
            if li < fcfg.freeze_layers_below or li >= fcfg.freeze_layers_above:
                p.requires_grad_(False)
            elif ".ple." in name and fcfg.freeze_engram_ple:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
        else:
            # Final hyper_connection_mixer is frozen when L39 readout is locked (`freeze_layers_above <= 39`)
            p.requires_grad_(fcfg.freeze_layers_above > 39)

    # Install `Qwen4SurgicalMoEBank` across all 40 layers with on-demand or RTX 5070 Ti pinned NVFP4 banks
    def _load_one_packed_expert(layer_idx: int, eid: int) -> PackedNVFP4Expert:
        ep = f"model.language_model.layers.{layer_idx}.mlp.experts.{eid}"
        return PackedNVFP4Expert(
            gate_u8=_get_tensor(f"{ep}.gate_proj.weight", "cpu"),
            gate_s=_get_tensor(f"{ep}.gate_proj.weight_scale", "cpu"),
            gate_s2=_get_tensor(f"{ep}.gate_proj.weight_scale_2", "cpu"),
            up_u8=_get_tensor(f"{ep}.up_proj.weight", "cpu"),
            up_s=_get_tensor(f"{ep}.up_proj.weight_scale", "cpu"),
            up_s2=_get_tensor(f"{ep}.up_proj.weight_scale_2", "cpu"),
            down_u8=_get_tensor(f"{ep}.down_proj.weight", "cpu"),
            down_s=_get_tensor(f"{ep}.down_proj.weight_scale", "cpu"),
            down_s2=_get_tensor(f"{ep}.down_proj.weight_scale_2", "cpu"),
        )

    # Install SM120 Triton 3.9+ fused `causal_conv1d_silu` (`K=4`) + 9500x bit-exact `QSAIndexer` fast path!
    from .qwen4_triton_kernels import install_fast_qsa_indexer_hook, install_triton_causal_conv1d_hook
    install_triton_causal_conv1d_hook()
    install_fast_qsa_indexer_hook()

    # Dedicated cuda:0 side-stream so `SharedExpert(cuda:0)` runs simultaneously with `RoutedExperts(cuda:1)`!
    shared_moe_stream: torch.cuda.Stream | None = (
        torch.cuda.Stream(device=dev) if (dev.type == "cuda" and sec_dev is not None and sec_dev.type == "cuda") else None
    )

    def _install_dual_gpu_moe_overlap(mlp_mod: nn.Module) -> None:
        if shared_moe_stream is None:
            return
        import torch.nn.functional as _F

        def _overlap_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            bsz_m, seq_m, h_dim = hidden_states.shape
            h_flat = hidden_states.view(-1, h_dim)
            if not h_flat.is_cuda:
                sh_out = _F.sigmoid(mlp_mod.shared_expert_gate(h_flat)) * mlp_mod.shared_expert(h_flat)
                _, rw, se = mlp_mod.gate(h_flat)
                return (mlp_mod.experts(h_flat, se, rw) + sh_out).reshape(bsz_m, seq_m, h_dim)

            main_s = torch.cuda.current_stream(h_flat.device)
            ev_in = torch.cuda.Event()
            ev_in.record(main_s)
            with torch.cuda.stream(shared_moe_stream):
                shared_moe_stream.wait_event(ev_in)
                sh_out = _F.sigmoid(mlp_mod.shared_expert_gate(h_flat)) * mlp_mod.shared_expert(h_flat)
                ev_sh = torch.cuda.Event()
                ev_sh.record(shared_moe_stream)
            h_flat.record_stream(shared_moe_stream)
            _, rw, se = mlp_mod.gate(h_flat)
            exp_out = mlp_mod.experts(h_flat, se, rw)
            main_s.wait_event(ev_sh)
            sh_out.record_stream(main_s)
            return (exp_out + sh_out).reshape(bsz_m, seq_m, h_dim)

        mlp_mod.forward = _overlap_forward  # type: ignore[method-assign]

    moe_banks: list[Qwen4SurgicalMoEBank] = []
    for li, lyr in enumerate(lm.layers):
        # ALL 28 trainable layers L12..L39 (`28 x 432 MiB = 11.81 GiB`) fit natively inside RTX 5070 Ti 16GB HBM
        # leaving ~4.1 GiB free scratch for In-Place `F.grouped_mm`; frozen L0..L11 stay in DDR5 3D packed cache!
        on_secondary = bool(sec_dev is not None and preload_core_experts_to_secondary and li >= fcfg.freeze_layers_below)
        res_dev: torch.device | str = sec_dev if on_secondary else "cpu"
        exec_override: torch.device | None = sec_dev if (sec_dev is not None and preload_core_experts_to_secondary) else None
        bank = Qwen4SurgicalMoEBank(
            layer_idx=li,
            num_experts=int(qcfg.text_config.num_experts),
            hidden_size=int(qcfg.text_config.hidden_size),
            moe_intermediate_size=int(qcfg.text_config.moe_intermediate_size),
            expert_loader_fn=_load_one_packed_expert,
            nvfp4_ste_enabled=fcfg.nvfp4_ste_enabled,
            residency_device=res_dev,
            compute_device_override=exec_override,
        )
        if preload_core_experts_to_secondary or compile_cpu_packed_3d:
            bank.compile_packed_3d_cache(release_dict=True)
        lyr.mlp.experts = bank
        wrap_qwen4_router_with_pass_adapter(lyr.mlp, bank)
        if on_secondary:
            _install_dual_gpu_moe_overlap(lyr.mlp)
        moe_banks.append(bank)

    return LoadedQwen4SurgicalBundle(
        model_dir=mdir,
        config=qcfg,
        tokenizer=tok,
        lm=lm,
        lm_head=lm_head,
        moe_banks=moe_banks,
        mxfp8_modules=mxfp8_modules,
        weight_map=wm,
        shard_handles=shard_handles,
        device=dev,
        secondary_device=sec_dev,
        freeze_cfg=fcfg,
    )


__all__ = [
    "LoadedQwen4SurgicalBundle",
    "PROTECT_EXACT_ADAMW_PATTERNS",
    "Qwen4SurgicalFreezeConfig",
    "build_packed_qwen4_masks",
    "compute_packed_segment_spans",
    "load_surgical_qwen4_nvfp4",
]
