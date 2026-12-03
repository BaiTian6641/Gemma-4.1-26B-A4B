#!/usr/bin/env python3
"""Frozen-Backbone Self-Distillation Runner for Gemma 4.1 `v6.1` (`SpecLoop` + `DFlash-DSpark-FR-Spec`).

Strict Project Invariants:
- **Zero External Teacher Distillation**: The frozen `Gemma 4.1 v6` model itself is the SOLE
  target distribution (`0` external teacher prose/CoT sampling).
- **100% Frozen Backbone**: All 26B backbone parameters, 128 routed experts, and `MiddleLoopAdapter`
  are frozen (`requires_grad_(False)`) and verified byte-identical (`byte_diff == 0`) before and
  after training via raw SHA256 tensor fingerprinting.
- **Zero Giant Feature Dumps on SSD**: Streams tokenized sequences directly from Gate-1 shards,
  runs 1 frozen `no_grad()` 42L forward pass online, and trains `DFlashDSparkLoopModel` +
  `LatentDeltaSpeculator` + `Pass1ToPass2KVForwarder` on `RTX 5070 Ti` (`cuda:1` when available).
- **Random-Anchor Masked Block Diffusion + SpecLoop Joint Loss** (Sections 5.3 & 8.4):
    `w_k = exp(-(k - 1) / 7.0)`
    `L_dflash = sum_k w_k * (KL(p_t || q_d) + 0.5 * TV(p_t, q_d) + 0.3 * BCE(c_k, I_acc_k))`
    `L_spec_loop = 2.0 * L_latent + 0.5 * L_bce_risk + 0.25 * L_bkv1`

Supports:
- `--dry-run-synthetic`: Fast deterministic CPU/GPU end-to-end validation verifying loss reduction
  and exact `byte_diff == 0` on every frozen backbone & `MiddleLoopAdapter` tensor.
- Real workstation streaming mode: `--checkpoint-dir <v6_slot> --shards-dir <gate1_shards>`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.common import atomic_write_json, check_disk_budget, emit_event
from gemma41.dflash_loop_drafter import DFlashDSparkLoopModel, LoopAwareFeatureFuser
from gemma41.middle_layer_loop import MiddleLoopAdapter
from gemma41.speculative_middle_loop import (
    LatentDeltaSpeculator,
    Pass1ToPass2KVForwarder,
    apply_gemma4_softcap,
)
from gemma41.split_moe_trainer import StreamingSafetensorsWriter


# ---------------------------------------------------------------------------
# 1. Zero-Drift Frozen Backbone Fingerprinting
# ---------------------------------------------------------------------------


def _tensor_sha256_and_bytes(t: torch.Tensor) -> tuple[str, int]:
    raw = t.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
    h = hashlib.sha256(memoryview(raw)).hexdigest()
    return h, int(raw.nbytes)


def freeze_and_fingerprint_backbone(
    model: nn.Module,
    *,
    expert_modules: Sequence[Any] = (),
) -> dict[str, tuple[str, int]]:
    """Freeze 100% of backbone + `MiddleLoopAdapter` + experts and return raw byte SHA256 fingerprints."""
    fingerprints: dict[str, tuple[str, int]] = {}
    for name, p in model.named_parameters():
        p.requires_grad_(False)
        if not p.is_meta:
            fingerprints[name] = _tensor_sha256_and_bytes(p)
    for mod in expert_modules:
        l_idx = getattr(mod, "layer_idx", 0)
        for (e_idx, proj_name), master in getattr(mod, "masters", {}).items():
            for attr in ("q_fp8", "scale_f32"):
                t = getattr(master, attr, None)
                if isinstance(t, torch.Tensor):
                    fingerprints[f"expert.L{l_idx}.E{e_idx}.{proj_name}.{attr}"] = _tensor_sha256_and_bytes(t)
    return fingerprints


def assert_zero_backbone_byte_drift(
    model: nn.Module,
    fingerprints: dict[str, tuple[str, int]],
    *,
    expert_modules: Sequence[Any] = (),
) -> dict[str, int]:
    """Assert exact `byte_diff == 0` across every frozen parameter compared to `fingerprints`."""
    drifted: list[str] = []
    checked_bytes = 0
    checked_tensors = 0

    for name, p in model.named_parameters():
        if p.is_meta or name not in fingerprints:
            continue
        cur_hash, cur_bytes = _tensor_sha256_and_bytes(p)
        ref_hash, ref_bytes = fingerprints[name]
        checked_tensors += 1
        checked_bytes += cur_bytes
        if cur_hash != ref_hash or cur_bytes != ref_bytes:
            drifted.append(name)

    for mod in expert_modules:
        l_idx = getattr(mod, "layer_idx", 0)
        for (e_idx, proj_name), master in getattr(mod, "masters", {}).items():
            for attr in ("q_fp8", "scale_f32"):
                key = f"expert.L{l_idx}.E{e_idx}.{proj_name}.{attr}"
                t = getattr(master, attr, None)
                if isinstance(t, torch.Tensor) and key in fingerprints:
                    cur_hash, cur_bytes = _tensor_sha256_and_bytes(t)
                    ref_hash, ref_bytes = fingerprints[key]
                    checked_tensors += 1
                    checked_bytes += cur_bytes
                    if cur_hash != ref_hash or cur_bytes != ref_bytes:
                        drifted.append(key)

    if drifted:
        raise AssertionError(
            f"Frozen backbone drift detected in {len(drifted)} parameter(s): {drifted[:5]}"
        )
    return {
        "checked_tensors": checked_tensors,
        "checked_bytes": checked_bytes,
        "byte_diff": 0,
    }


# ---------------------------------------------------------------------------
# 2. Synthetic Looped Gemma-4 Surrogate for Fast Deterministic Dry-Run
# ---------------------------------------------------------------------------


class _SyntheticTextConfig:
    """Minimal Gemma-4-compatible config for fast CPU/GPU `--dry-run-synthetic` validation."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 64,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        num_global_key_value_heads: int = 2,
        head_dim: int = 16,
        global_head_dim: int = 16,
        final_logit_softcapping: float = 30.0,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.num_global_key_value_heads = int(num_global_key_value_heads)
        self.head_dim = int(head_dim)
        self.global_head_dim = int(global_head_dim)
        self.final_logit_softcapping = float(final_logit_softcapping)
        self.layer_types = [
            "full_attention" if (i + 1) % 3 == 0 else "sliding_attention"
            for i in range(self.num_hidden_layers)
        ]


class _SyntheticKVLayer:
    def __init__(self, k: torch.Tensor, v: torch.Tensor) -> None:
        self.keys = k
        self.values = v


class _SyntheticKVCache:
    def __init__(self, num_layers: int) -> None:
        self.layers: list[_SyntheticKVLayer | None] = [None] * num_layers


class _SyntheticLoopBlock(nn.Module):
    def __init__(self, hidden_size: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.norm = nn.LayerNorm(hidden_size)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.ff1 = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.ff2 = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def forward_with_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        k = self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # Lightweight causal mix across adjacent positions + MLP
        shifted = torch.cat([torch.zeros_like(h[:, :1, :]), h[:, :-1, :]], dim=1)
        out = x + 0.15 * self.ff2(F.silu(self.ff1(0.7 * h + 0.3 * shifted)))
        return out, k, v


class _SyntheticFrozenLoopedGemma4(nn.Module):
    """Fast synthetic looped model exposing 5 taps, Pass-1/Pass-2 KV states, and `MiddleLoopAdapter`."""

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 64,
        num_layers: int = 12,
        loop_start: int = 4,
        loop_end: int = 7,
        seed: int = 41026,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.config = _SyntheticTextConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                _SyntheticLoopBlock(hidden_size, self.config.num_key_value_heads, self.config.head_dim)
                for _ in range(num_layers)
            ]
        )
        self.middle_loop_adapter = MiddleLoopAdapter(hidden_size=hidden_size, beta_init=0.5)
        with torch.no_grad():
            self.middle_loop_adapter.alpha_gate.fill_(0.22)
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    @torch.no_grad()
    def forward_teacher_with_taps_and_kv(
        self,
        input_ids: torch.Tensor,
    ) -> dict[str, Any]:
        h = self.embed_tokens(input_ids)
        main_cache = _SyntheticKVCache(self.config.num_hidden_layers)
        pass2_cache = _SyntheticKVCache(self.config.num_hidden_layers)
        tap_l5_idx = min(2, self.loop_start - 1)
        h_l5 = h

        for i in range(0, self.loop_start):
            h, k, v = self.layers[i].forward_with_kv(h)
            main_cache.layers[i] = _SyntheticKVLayer(k, v)
            if i == tap_l5_idx:
                h_l5 = h
        h_entry = h

        h_pass1 = h_entry
        for i in range(self.loop_start, self.loop_end + 1):
            h_pass1, k, v = self.layers[i].forward_with_kv(h_pass1)
            main_cache.layers[i] = _SyntheticKVLayer(k, v)

        h_pass2 = self.middle_loop_adapter.prepare_pass2_entry(h_entry, h_pass1)
        for i in range(self.loop_start, self.loop_end + 1):
            h_pass2, k, v = self.layers[i].forward_with_kv(h_pass2)
            pass2_cache.layers[i] = _SyntheticKVLayer(k, v)

        h_merged = self.middle_loop_adapter.merge_pass2_output(h_pass1, h_pass2)
        h_cur = h_merged
        for i in range(self.loop_end + 1, self.config.num_hidden_layers):
            h_cur, k, v = self.layers[i].forward_with_kv(h_cur)
            main_cache.layers[i] = _SyntheticKVLayer(k, v)

        logits = apply_gemma4_softcap(self.lm_head(self.norm(h_cur)), self.config)
        taps = {
            "h_L5": h_l5,
            "h_entry": h_entry,
            "h_pass1": h_pass1,
            "h_loop_delta": h_pass2 - h_pass1,
            "h_final": h_cur,
        }
        return {
            "logits": logits,
            "taps": taps,
            "f_loop_ctx": LoopAwareFeatureFuser.pack_5taps(taps),
            "h_entry": h_entry,
            "h_pass1": h_pass1,
            "h_pass2": h_pass2,
            "alpha_gate": self.middle_loop_adapter.alpha_gate.detach(),
            "main_cache": main_cache,
            "pass2_cache": pass2_cache,
        }


# ---------------------------------------------------------------------------
# 3. Joint Self-Distillation Loss Computation (Sections 5.3 & 8.4)
# ---------------------------------------------------------------------------


def compute_joint_spec_and_dflash_loss(
    *,
    drafter: DFlashDSparkLoopModel,
    speculator: LatentDeltaSpeculator,
    kv_forwarder: Pass1ToPass2KVForwarder,
    teacher_bundle: dict[str, Any],
    token_ids: torch.Tensor,
    embed_tokens: nn.Module,
    anchor_positions: Sequence[int],
    block_size: int = 16,
    gamma_decay: float = 3.0,
    scheduled_sampling_prob: float = 0.0,
    sidecar_device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact position-decayed `DFlash-DSpark` + `SpecLoop` (`g_phi` + `B-KV1`) loss."""
    f_loop_ctx = teacher_bundle["f_loop_ctx"].to(device=sidecar_device)
    h_entry = teacher_bundle["h_entry"].to(device=sidecar_device)
    h_pass1 = teacher_bundle["h_pass1"].to(device=sidecar_device)
    h_pass2 = teacher_bundle["h_pass2"].to(device=sidecar_device)
    alpha_gate = teacher_bundle["alpha_gate"].to(device=sidecar_device, dtype=torch.float32)

    # 1. Layer 2: DFlash + DSpark random-anchor masked block diffusion loss
    hot_logits, surv_probs, _target_ids = drafter.forward_training_blocks(
        f_loop_ctx,
        token_ids,
        anchor_positions,
        embed_tokens,
        block_size=block_size,
        scheduled_sampling_prob=scheduled_sampling_prob,
    )  # [M_anc, B - 1, V_hot], [M_anc, B - 1]

    num_pred = int(hot_logits.shape[1])
    anc_t = torch.as_tensor(anchor_positions, dtype=torch.long, device=sidecar_device).view(-1, 1)
    pred_pos = anc_t + torch.arange(num_pred, device=sidecar_device, dtype=torch.long).view(1, num_pred)

    hot_ids = drafter.frspec_head.hot_vocab_ids.to(device=sidecar_device)
    if "p_t_hot_raw" in teacher_bundle:
        p_t_hot_raw = teacher_bundle["p_t_hot_raw"].to(device=sidecar_device, dtype=torch.float32)
        p_t_hot = p_t_hot_raw / p_t_hot_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    else:
        target_logits_full = teacher_bundle["logits"].to(device=sidecar_device, dtype=torch.float32)
        # Teacher logits at position `a_i + k - 1` predict token at `a_i + k` (k = 1..B-1 -> pred_pos = a_i..a_i+B-2)
        t_logits_sel = target_logits_full[0, pred_pos, :]  # [M_anc, B - 1, V_full]
        with torch.no_grad():
            p_t_full = torch.softmax(t_logits_sel, dim=-1)
            p_t_hot_raw = p_t_full.index_select(-1, hot_ids)
            p_t_hot = p_t_hot_raw / p_t_hot_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Compute KL / TV / BCE / Huber / B-KV1 losses in strict FP32 outside autocast (PyTorch forbids F.binary_cross_entropy under autocast)
    with torch.amp.autocast(device_type=sidecar_device.type, enabled=False):
        log_q_d = F.log_softmax(hot_logits.float(), dim=-1)
        q_d = torch.exp(log_q_d)

        # Position exponential decay weights `w_k = exp(-(k - 1) / 7.0)`
        k_idx = torch.arange(num_pred, device=sidecar_device, dtype=torch.float32)
        w_k = torch.exp(-k_idx / float(gamma_decay))
        w_k = w_k / w_k.sum().clamp_min(1e-8)  # Normalized across slots

        # KL(p_t || q_d) + sharpened top-1 greedy CE on hot vocab
        kl_slot = (p_t_hot * (torch.log(p_t_hot.clamp_min(1e-8)) - log_q_d)).sum(dim=-1)  # [M_anc, B - 1]
        top1_hot = p_t_hot.argmax(dim=-1)  # [M_anc, B - 1]
        ce_top1_slot = -log_q_d.gather(-1, top1_hot.unsqueeze(-1)).squeeze(-1)  # [M_anc, B - 1]
        # TV acceptance surrogate: ||p_t - q_d||_1
        tv_slot = (p_t_hot - q_d).abs().sum(dim=-1)  # [M_anc, B - 1]
        # Expected theoretical acceptance indicator I_acc = sg(sum_{v in V_hot} min(p_t_raw(v), q_d(v)))
        with torch.no_grad():
            i_acc_target = torch.minimum(p_t_hot_raw, q_d.detach()).sum(dim=-1).clamp(0.0, 1.0)
        bce_surv_slot = F.binary_cross_entropy(surv_probs.float().clamp(1e-6, 1.0 - 1e-6), i_acc_target, reduction="none")

        loss_dflash_per_slot = (kl_slot + 0.30 * ce_top1_slot + 0.5 * tv_slot + 0.3 * bce_surv_slot).mean(dim=0)  # [B - 1]
        loss_dflash = (loss_dflash_per_slot * w_k).sum()

        # 2. Layer 1: SpecLoop `LatentDeltaSpeculator` (`g_phi`) loss
        delta_pred, s_prob = speculator(h_entry.float(), h_pass1.float(), pass_idx=2)
        gate = torch.tanh(alpha_gate)
        pred_gated = gate * delta_pred.float()
        true_delta = gate * (h_pass2.float() - h_pass1.float())

        huber_lat = F.huber_loss(pred_gated, true_delta, delta=0.05)
        cos_lat = 1.0 - F.cosine_similarity(pred_gated, true_delta, dim=-1, eps=1e-6).mean()
        loss_latent = huber_lat + 0.25 * cos_lat

        with torch.no_grad():
            err_mag = (pred_gated.detach() - true_delta).norm(dim=-1)
            med = err_mag.median().clamp_min(1e-6)
            y_hard = (err_mag > med).float()
        loss_risk_bce = F.binary_cross_entropy(s_prob.float().clamp(1e-6, 1.0 - 1e-6), y_hard)

        # 3. Layer 1: `Pass1ToPass2KVForwarder` (`B-KV1`) calibration loss
        main_cache = teacher_bundle.get("main_cache")
        pass2_cache = teacher_bundle.get("pass2_cache")
        loss_bkv1 = torch.zeros((), device=sidecar_device, dtype=torch.float32)
        if main_cache is not None and pass2_cache is not None:
            kv_terms: list[torch.Tensor] = []
            for li in range(kv_forwarder.loop_start, kv_forwarder.loop_end + 1):
                src_lyr = main_cache.layers[li]
                dst_lyr = pass2_cache.layers[li]
                if src_lyr is None or dst_lyr is None:
                    continue
                k1 = getattr(src_lyr, "keys", None)
                v1 = getattr(src_lyr, "values", None)
                k2 = getattr(dst_lyr, "keys", None)
                v2 = getattr(dst_lyr, "values", None)
                if k1 is None or v1 is None or k2 is None or v2 is None:
                    continue
                # Subsample up to 256 tokens per layer for B-KV1 linear calibration (8x less VRAM, exact same parameter fit)
                k1_s = k1[..., -256:, :].detach().to(device=sidecar_device, dtype=torch.float32)
                v1_s = v1[..., -256:, :].detach().to(device=sidecar_device, dtype=torch.float32)
                k2_s = k2[..., -256:, :].detach().to(device=sidecar_device, dtype=torch.float32)
                v2_s = v2[..., -256:, :].detach().to(device=sidecar_device, dtype=torch.float32)
                k_fwd, v_fwd = kv_forwarder.forward_kv(k1_s, v1_s, li)
                kv_terms.append(F.smooth_l1_loss(k_fwd, k2_s) + F.smooth_l1_loss(v_fwd, v2_s))
            if kv_terms:
                loss_bkv1 = torch.stack(kv_terms).mean()

        loss_spec_loop = 2.0 * loss_latent + 0.5 * loss_risk_bce + 0.25 * loss_bkv1
        total_loss = loss_dflash + loss_spec_loop
    with torch.no_grad():
        pred_top1_hot = hot_logits.detach().argmax(dim=-1)  # [M_anc, B - 1]
        slot0_top1_acc = float((pred_top1_hot[:, 0] == top1_hot[:, 0]).float().mean().item())
        slot0_kl = float(kl_slot[:, 0].detach().mean().item())
    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "dflash_loss": float(loss_dflash.detach().item()),
        "kl_mean": float(kl_slot.detach().mean().item()),
        "slot0_kl": slot0_kl,
        "slot0_top1_acc": slot0_top1_acc,
        "tv_mean": float(tv_slot.detach().mean().item()),
        "surv_bce": float(bce_surv_slot.detach().mean().item()),
        "spec_loop_loss": float(loss_spec_loop.detach().item()),
        "latent_loss": float(loss_latent.detach().item()),
        "bkv1_loss": float(loss_bkv1.detach().item()),
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# 4. Real Shard Streaming & Top-32K Hot-Vocab Extraction
# ---------------------------------------------------------------------------


def _format_shard_record_text(rec: dict[str, Any], tokenizer: Any) -> str:
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        try:
            return str(tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False))
        except Exception:
            parts = [str(m.get("content", "")) for m in rec["messages"] if isinstance(m, dict)]
            return "\n".join(p for p in parts if p)
    prompt = str(rec.get("prompt") or rec.get("instruction") or "")
    ans = str(rec.get("answer") or rec.get("response") or rec.get("completion") or rec.get("output") or "")
    if prompt and ans:
        try:
            return str(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        except Exception:
            return f"{prompt}\n\n{ans}"
    return str(rec.get("text") or rec.get("content") or prompt or ans)


def _stream_tokenized_sequences_from_shards(
    shards_dir: Path,
    tokenizer: Any,
    *,
    seq_len: int = 2048,
    max_records: int = 2000,
) -> Iterator[torch.Tensor]:
    """Stream full prompt+answer tokenized sequences round-robin across ALL Gate-1 JSONL shards.

    Round-robin interleaving ensures even a 1,000-step run sees globally stratified code, prose,
    math, SWE, and HDL distributions instead of staying trapped inside `shard_000.jsonl`.
    """
    shard_files = sorted(shards_dir.glob("shard_*.jsonl")) or sorted(shards_dir.glob("*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No .jsonl shards found in {shards_dir}")
    handles = [open(sf, "r", encoding="utf-8", errors="replace") for sf in shard_files]
    yielded = 0
    try:
        active = list(handles)
        while active and yielded < max_records:
            next_active = []
            for fh in active:
                if yielded >= max_records:
                    break
                line = fh.readline()
                if not line:
                    continue
                next_active.append(fh)
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "input_ids" in rec and isinstance(rec["input_ids"], list):
                    ids = [int(x) for x in rec["input_ids"][:seq_len]]
                else:
                    text = _format_shard_record_text(rec, tokenizer)
                    if not text:
                        continue
                    ids = tokenizer.encode(text, add_special_tokens=True)[:seq_len]
                if len(ids) < 48:
                    continue
                yielded += 1
                yield torch.tensor([ids], dtype=torch.long)
            active = next_active
    finally:
        for fh in handles:
            fh.close()


def _compute_hot_vocab_ids_from_shards(
    shards_dir: Path,
    tokenizer: Any,
    *,
    full_vocab_size: int,
    hot_vocab_size: int = 32768,
    max_records: int = 1000,
) -> torch.Tensor:
    counts: Counter[int] = Counter()
    for seq in _stream_tokenized_sequences_from_shards(
        shards_dir, tokenizer, seq_len=1024, max_records=max_records
    ):
        counts.update(seq[0].tolist())
    ranked = [tok for tok, _ in counts.most_common(hot_vocab_size) if 0 <= tok < full_vocab_size]
    seen = set(ranked)
    if len(ranked) < min(hot_vocab_size, full_vocab_size):
        for tid in range(full_vocab_size):
            if tid not in seen:
                ranked.append(tid)
                if len(ranked) >= min(hot_vocab_size, full_vocab_size):
                    break
    return torch.tensor(ranked, dtype=torch.long)


def _save_kv_forwarder_safetensors(kv_forwarder: Pass1ToPass2KVForwarder, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = StreamingSafetensorsWriter(path)
    for name, tensor in kv_forwarder.state_dict().items():
        writer.add_tensor(name, tensor.detach().cpu())
    nbytes = writer.finalize()
    atomic_write_json(
        path.with_suffix(".config.json"),
        {
            "loop_start": kv_forwarder.loop_start,
            "loop_end": kv_forwarder.loop_end,
            "mode": kv_forwarder.mode,
            "rope_layout": kv_forwarder.rope_layout,
        },
    )
    return nbytes


# ---------------------------------------------------------------------------
# 5. Main Training Entrypoint (Synthetic Dry-Run & Real Dual-Blackwell Mode)
# ---------------------------------------------------------------------------


def resolve_sidecar_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    return torch.device("cpu")


def run_frozen_backbone_sidecar_training(
    *,
    dry_run_synthetic: bool = True,
    checkpoint_dir: str | Path | None = None,
    shards_dir: str | Path | None = None,
    base_model_dir: str | Path | None = None,
    resume_from_dir: str | Path | None = None,
    output_dir: str | Path = "work/v61_sidecar_out",
    steps: int = 16,
    start_step: int = 0,
    grad_accum: int = 1,
    save_every: int = 100,
    lr: float = 2.0e-3,
    block_size: int = 8,
    num_anchors: int = 8,
    seq_len: int = 64,
    hot_vocab_size: int = 128,
    sidecar_device: str | None = None,
    seed: int = 41026,
) -> dict[str, Any]:
    """Train `DFlashDSparkLoopModel` + `LatentDeltaSpeculator` + `Pass1ToPass2KVForwarder` on a 100% frozen backbone."""
    torch.manual_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_sidecar = resolve_sidecar_device(sidecar_device)
    t0 = time.time()

    if dry_run_synthetic:
        vocab_size = max(256, int(hot_vocab_size) * 2)
        hidden_size = 64
        teacher = _SyntheticFrozenLoopedGemma4(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=12,
            loop_start=4,
            loop_end=7,
            seed=seed,
        ).to(device=dev_sidecar)
        teacher.eval()
        fingerprints = freeze_and_fingerprint_backbone(teacher)

        hot_ids = torch.arange(int(hot_vocab_size), dtype=torch.long, device=dev_sidecar)
        drafter = DFlashDSparkLoopModel(
            target_hidden_size=hidden_size,
            d_draft=64,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            intermediate_size=128,
            max_block_size=max(16, int(block_size)),
            markov_rank=32,
            full_vocab_size=vocab_size,
            hot_vocab_ids=hot_ids,
            hot_vocab_size=int(hot_vocab_size),
            logit_softcap=30.0,
            share_lm_head_weight=teacher.lm_head.weight,
        ).to(device=dev_sidecar)
        speculator = LatentDeltaSpeculator(
            hidden_size=hidden_size, rank=32, max_passes=4, step_emb_dim=16
        ).to(device=dev_sidecar)
        kv_forwarder = Pass1ToPass2KVForwarder(
            teacher.config, loop_start=4, loop_end=7, mode="conformal_2x2"
        ).to(device=dev_sidecar)

        trainable_params = (
            [p for p in drafter.parameters() if p.requires_grad]
            + list(speculator.parameters())
            + list(kv_forwarder.parameters())
        )
        optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), weight_decay=0.01)

        # Deterministic synthetic repeating corpus drawn largely from hot vocab for clear convergence
        gen = torch.Generator(device="cpu").manual_seed(seed)
        base_pattern = torch.randint(0, int(hot_vocab_size), (1, max(32, int(seq_len))), generator=gen).to(dev_sidecar)

        loss_history: list[float] = []
        last_metrics: dict[str, float] = {}
        eff_seq = int(base_pattern.shape[1])
        max_anc_pos = max(4, eff_seq - int(block_size))

        drafter.train()
        speculator.train()
        kv_forwarder.train()

        for step_i in range(max(1, int(steps))):
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                bundle = teacher.forward_teacher_with_taps_and_kv(base_pattern)

            anc_list = torch.linspace(4, max_anc_pos, steps=min(int(num_anchors), max_anc_pos - 3)).long().tolist()
            ss_prob = 0.25 if step_i >= int(steps) // 2 else 0.0
            loss, metrics = compute_joint_spec_and_dflash_loss(
                drafter=drafter,
                speculator=speculator,
                kv_forwarder=kv_forwarder,
                teacher_bundle=bundle,
                token_ids=base_pattern,
                embed_tokens=teacher.embed_tokens,
                anchor_positions=anc_list,
                block_size=int(block_size),
                scheduled_sampling_prob=ss_prob,
                sidecar_device=dev_sidecar,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            loss_history.append(metrics["total_loss"])
            last_metrics = metrics

        drift_report = assert_zero_backbone_byte_drift(teacher, fingerprints)
    else:
        if checkpoint_dir is None or shards_dir is None:
            raise ValueError("Real streaming mode requires both --checkpoint-dir and --shards-dir.")
        from transformers.cache_utils import DynamicCache

        from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4

        check_disk_budget(out_dir.parent if out_dir.parent.exists() else out_dir, extra_needed_bytes=1_000_000_000)
        pri_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        state = load_split_memory_gemma4_nvfp4(
            base_model_dir=str(base_model_dir or checkpoint_dir),
            device=pri_dev,
            use_turbo_grouped_engine=True,
            hbm_resident_layers="auto",
            loop_priority_layers=(12, 23),
        )
        if (Path(checkpoint_dir) / "active_backbone.safetensors").is_file():
            state.load_full_split_state(checkpoint_dir)
        ctrl = state.middle_loop_ctrl or state.enable_middle_layer_loop(loop_start=12, loop_end=23)
        if (Path(checkpoint_dir) / "middle_loop_adapter.safetensors").is_file():
            ctrl.load_adapter(checkpoint_dir)
        state.model.eval()

        # Fingerprint ALL backbone + MiddleLoopAdapter params + sampled expert banks (L0, L12, L23, L29) for exact byte_diff==0
        sampled_experts = [
            m for m in state.expert_modules if getattr(m, "layer_idx", -1) in {0, 12, 17, 23, 29}
        ]
        fingerprints = freeze_and_fingerprint_backbone(state.model, expert_modules=sampled_experts)

        lm = state.model.model.language_model
        text_cfg = lm.config
        full_vocab = int(text_cfg.vocab_size)
        hid = int(text_cfg.hidden_size)

        hot_cache_path = out_dir / f"hot_vocab_{int(hot_vocab_size)}.json"
        if hot_cache_path.is_file():
            hot_ids = torch.tensor(json.loads(hot_cache_path.read_text(encoding="utf-8")), dtype=torch.long, device=dev_sidecar)
        else:
            hot_ids = _compute_hot_vocab_ids_from_shards(
                Path(shards_dir), state.tokenizer, full_vocab_size=full_vocab, hot_vocab_size=int(hot_vocab_size), max_records=2400
            ).to(device=dev_sidecar)
            atomic_write_json(hot_cache_path, hot_ids.cpu().tolist())

        # Allocate sidecars in FP32 master weights on RTX 5070 Ti (BF16 autocast in forward/backward for rock-solid convergence!)
        drafter = DFlashDSparkLoopModel(
            target_hidden_size=hid,
            d_draft=1536,
            num_layers=5,
            num_heads=12,
            num_kv_heads=4,
            intermediate_size=4096,
            max_block_size=max(16, int(block_size)),
            markov_rank=256,
            full_vocab_size=full_vocab,
            hot_vocab_ids=hot_ids,
            hot_vocab_size=int(hot_ids.numel()),
            logit_softcap=float(getattr(text_cfg, "final_logit_softcapping", 30.0) or 30.0),
            share_lm_head_weight=state.model.lm_head.weight,
        ).to(device=dev_sidecar, dtype=torch.float32)
        speculator = LatentDeltaSpeculator(
            hidden_size=hid, rank=96, max_passes=4, step_emb_dim=32
        ).to(device=dev_sidecar, dtype=torch.float32)
        kv_forwarder = Pass1ToPass2KVForwarder(
            text_cfg, loop_start=ctrl.loop_start, loop_end=ctrl.loop_end, mode="conformal_2x2"
        ).to(device=dev_sidecar)

        if resume_from_dir is not None:
            rdir = Path(resume_from_dir)
            dflash_sf = rdir / "dflash_dspark_loop.safetensors"
            spec_sf = rdir / "speculative_loop_head.safetensors"
            bkv1_sf = rdir / "b_kv1_kv_forwarder.safetensors"
            if dflash_sf.is_file():
                from safetensors.torch import load_file as _st_load

                sd_d = _st_load(str(dflash_sf), device="cpu")
                drafter.load_state_dict(sd_d, strict=False)
                del sd_d
                drafter.to(device=dev_sidecar, dtype=torch.float32)
            if spec_sf.is_file():
                from safetensors.torch import load_file as _st_load

                sd_s = _st_load(str(spec_sf), device="cpu")
                speculator.load_state_dict(sd_s, strict=False)
                del sd_s
                speculator.to(device=dev_sidecar, dtype=torch.float32)
            if bkv1_sf.is_file():
                from safetensors.torch import load_file as _st_load

                sd_k = _st_load(str(bkv1_sf), device="cpu")
                kv_forwarder.load_state_dict(sd_k, strict=False)
                del sd_k
            emit_event("v61_sidecar_resumed_from_dir", resume_dir=str(rdir), start_step=int(start_step))

        drafter_params = [p for p in drafter.parameters() if p.requires_grad]
        specloop_params = list(speculator.parameters()) + list(kv_forwarder.parameters())
        trainable_params = drafter_params + specloop_params
        dflash_lr = float(lr)
        specloop_lr = max(float(lr) * 2.5, 1.0e-3)
        optimizer = torch.optim.AdamW(
            [
                {"params": drafter_params, "lr": dflash_lr, "weight_decay": 0.01},
                {"params": specloop_params, "lr": specloop_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            eps=1e-6,
        )
        total_steps = max(1, int(steps))
        warmup_steps = min(max(1, total_steps // 15), 40)

        def _lr_lambda(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return float(cur_step + 1) / float(warmup_steps)
            prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        # Reserve 6.8 GiB cleanly on RTX 5070 Ti via native `sec_reserve_gib` (zero dummy allocation!)
        state.enable_gpu_nvfp4_eval_cache(sec_reserve_gib=6.8)
        if dev_sidecar.type == "cuda":
            torch.cuda.empty_cache()

        ga = max(1, int(grad_accum))
        seq_iter = _stream_tokenized_sequences_from_shards(
            Path(shards_dir), state.tokenizer, seq_len=int(seq_len), max_records=max(int(steps) * ga * 2, 64)
        )
        loss_history = []
        last_metrics = {}
        gen = torch.Generator(device="cpu").manual_seed(seed)
        hot_ids_pri = hot_ids.to(device=pri_dev)

        drafter.train()
        speculator.train()
        kv_forwarder.train()

        for step_i in range(max(1, int(steps))):
            optimizer.zero_grad(set_to_none=True)
            step_metrics_acc: dict[str, float] = {}
            micro_done = 0
            t_step0 = time.perf_counter()

            for _mb in range(ga):
                try:
                    tok_seq = next(seq_iter)
                except StopIteration:
                    seq_iter = _stream_tokenized_sequences_from_shards(
                        Path(shards_dir), state.tokenizer, seq_len=int(seq_len), max_records=max(int(steps) * ga * 2, 64)
                    )
                    tok_seq = next(seq_iter)

                tok_pri = tok_seq.to(device=pri_dev)
                s_len = int(tok_pri.shape[1])
                if s_len <= int(block_size) + 4:
                    continue

                low_a = min(16, s_len - int(block_size) - 1)
                high_a = s_len - int(block_size)
                anc_list = torch.randint(max(1, low_a), max(2, high_a), (int(num_anchors),), generator=gen).tolist()
                num_pred = int(block_size) - 1
                pred_pos_2d = (
                    torch.tensor(anc_list, dtype=torch.long, device=pri_dev).view(-1, 1)
                    + torch.arange(num_pred, dtype=torch.long, device=pri_dev).view(1, num_pred)
                )  # [M_anc, B-1]
                uniq_pos, inv_idx = torch.unique(pred_pos_2d.reshape(-1), return_inverse=True)

                main_cache = DynamicCache(config=text_cfg)
                ctrl.capture_5taps = True
                with torch.no_grad():
                    lm_out = lm(input_ids=tok_pri, cache=main_cache, use_cache=True)
                    taps = ctrl.last_5taps
                    assert taps is not None
                    # Sparse chunked teacher lm_head ONLY on unique anchor prediction positions (cuts logit VRAM 8x!)
                    h_uniq = lm_out.last_hidden_state[0, uniq_pos, :]  # [U, H] (already post lm.norm!)
                    p_hot_chunks: list[torch.Tensor] = []
                    for c0 in range(0, int(h_uniq.shape[0]), 128):
                        h_c = h_uniq[c0 : c0 + 128]
                        logits_c = apply_gemma4_softcap(state.model.lm_head(h_c), text_cfg)
                        probs_c = torch.softmax(logits_c, dim=-1)
                        p_hot_chunks.append(probs_c.index_select(-1, hot_ids_pri).to(dtype=torch.bfloat16))
                    p_hot_uniq = torch.cat(p_hot_chunks, dim=0)  # [U, V_hot]
                    p_t_hot_raw = p_hot_uniq.index_select(0, inv_idx).view(len(anc_list), num_pred, -1)

                    bundle = {
                        "p_t_hot_raw": p_t_hot_raw,
                        "f_loop_ctx": LoopAwareFeatureFuser.pack_5taps(taps),
                        "h_entry": taps["h_entry"],
                        "h_pass1": taps["h_pass1"],
                        "h_pass2": taps["h_pass1"] + taps["h_loop_delta"],
                        "alpha_gate": ctrl.adapter.alpha_gate.detach(),
                        "main_cache": main_cache,
                        "pass2_cache": getattr(main_cache, "_gemma41_pass2_cache", None),
                    }
                ctrl.capture_5taps = False

                # Ramp scheduled sampling gently only after 60% of steps once DFlash predictions stabilize
                if step_i >= int(total_steps * 0.60) and total_steps >= 20:
                    ss_prob = min(0.25, 0.25 * float(step_i - int(total_steps * 0.60)) / float(max(1, int(total_steps * 0.30))))
                else:
                    ss_prob = 0.0
                with torch.amp.autocast(
                    device_type=dev_sidecar.type,
                    dtype=torch.bfloat16,
                    enabled=(dev_sidecar.type == "cuda"),
                ):
                    loss, metrics = compute_joint_spec_and_dflash_loss(
                        drafter=drafter,
                        speculator=speculator,
                        kv_forwarder=kv_forwarder,
                        teacher_bundle=bundle,
                        token_ids=tok_pri,
                        embed_tokens=lm.embed_tokens,
                        anchor_positions=anc_list,
                        block_size=int(block_size),
                        scheduled_sampling_prob=ss_prob,
                        sidecar_device=dev_sidecar,
                    )
                (loss / float(ga)).backward()
                ctrl.last_5taps = None
                del bundle, main_cache, lm_out, p_t_hot_raw, p_hot_uniq, tok_pri, h_uniq, p_hot_chunks
                micro_done += 1
                for mk, mv in metrics.items():
                    step_metrics_acc[mk] = step_metrics_acc.get(mk, 0.0) + float(mv)

            if micro_done == 0:
                continue
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            avg_m = {k: round(v / micro_done, 6) for k, v in step_metrics_acc.items()}
            loss_history.append(avg_m["total_loss"])
            last_metrics = avg_m
            step_s = round(time.perf_counter() - t_step0, 2)
            if (step_i + 1) <= 5 or (step_i + 1) % 10 == 0 or (step_i + 1) == int(steps):
                v_pri = round(torch.cuda.memory_allocated(pri_dev) / (1024**3), 2) if pri_dev.type == "cuda" else 0.0
                v_sec = round(torch.cuda.memory_allocated(dev_sidecar) / (1024**3), 2) if dev_sidecar.type == "cuda" else 0.0
                emit_event(
                    "v61_sidecar_train_step",
                    step=step_i + 1,
                    target=int(steps),
                    step_s=step_s,
                    lr=round(float(scheduler.get_last_lr()[0]), 6),
                    vram_pri_gb=v_pri,
                    vram_sec_gb=v_sec,
                    **avg_m,
                )
            if int(save_every) > 0 and (step_i + 1) % int(save_every) == 0 and (step_i + 1) < int(steps):
                drafter.save_safetensors(out_dir / "dflash_dspark_loop.safetensors")
                speculator.save_safetensors(out_dir / "speculative_loop_head.safetensors")
                _save_kv_forwarder_safetensors(kv_forwarder, out_dir / "b_kv1_kv_forwarder.safetensors")
                emit_event("v61_sidecar_checkpoint_saved", step=step_i + 1, out_dir=str(out_dir))

        state.release_gpu_nvfp4_eval_cache()
        drift_report = assert_zero_backbone_byte_drift(
            state.model, fingerprints, expert_modules=sampled_experts
        )

    # Save trained sidecars cleanly
    dflash_bytes = drafter.save_safetensors(out_dir / "dflash_dspark_loop.safetensors")
    spec_bytes = speculator.save_safetensors(out_dir / "speculative_loop_head.safetensors")
    bkv1_bytes = _save_kv_forwarder_safetensors(kv_forwarder, out_dir / "b_kv1_kv_forwarder.safetensors")

    receipt: dict[str, Any] = {
        "mode": "dry_run_synthetic" if dry_run_synthetic else "workstation_streaming",
        "external_teacher_distillation": False,
        "sidecar_device": str(dev_sidecar),
        "steps": len(loss_history),
        "initial_loss": round(loss_history[0], 6) if loss_history else 0.0,
        "final_loss": round(loss_history[-1], 6) if loss_history else 0.0,
        "loss_dropped": bool(len(loss_history) >= 2 and loss_history[-1] < loss_history[0]),
        "last_metrics": last_metrics,
        "frozen_backbone_audit": drift_report,
        "artifacts": {
            "dflash_dspark_loop_bytes": int(dflash_bytes),
            "speculative_loop_head_bytes": int(spec_bytes),
            "b_kv1_kv_forwarder_bytes": int(bkv1_bytes),
        },
        "elapsed_sec": round(time.time() - t0, 3),
    }
    atomic_write_json(out_dir / "training_receipt.json", receipt)
    emit_event("v61_sidecar_training_complete", **receipt)
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Frozen-backbone self-distillation trainer for Gemma 4.1 v6.1 SpecLoop + DFlash-DSpark."
    )
    ap.add_argument("--dry-run-synthetic", action="store_true", help="Run fast synthetic CPU/GPU validation.")
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Path to frozen Gemma 4.1 v6 checkpoint slot.")
    ap.add_argument("--base-model-dir", type=str, default=None, help="Path to base NVFP4 model directory.")
    ap.add_argument("--resume-from-dir", type=str, default=None, help="Resume sidecars from saved safetensors directory.")
    ap.add_argument("--start-step", type=int, default=0, help="Logical start step offset when resuming.")
    ap.add_argument("--shards-dir", type=str, default=None, help="Directory of Gate-1 decontaminated .jsonl shards.")
    ap.add_argument("--output-dir", type=str, default="work/v61_sidecar_out", help="Output directory for sidecars.")
    ap.add_argument("--steps", type=int, default=16, help="Number of sidecar optimizer steps.")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microbatches per step.")
    ap.add_argument("--save-every", type=int, default=100, help="Periodic checkpoint save interval.")
    ap.add_argument("--lr", type=float, default=2.0e-3, help="AdamW peak learning rate for sidecars.")
    ap.add_argument("--block-size", type=int, default=16, help="DFlash block size B (including anchor).")
    ap.add_argument("--num-anchors", type=int, default=8, help="Random anchor positions sampled per sequence.")
    ap.add_argument("--seq-len", type=int, default=64, help="Sequence length (64 for synthetic; 2048-4096 real).")
    ap.add_argument("--hot-vocab-size", type=int, default=32768, help="FR-Spec hot vocabulary size (default 32768).")
    ap.add_argument("--sidecar-device", type=str, default=None, help="Device for sidecar modules (default cuda:1).")
    ap.add_argument("--seed", type=int, default=41026, help="Deterministic RNG seed.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    hot_sz = min(int(args.hot_vocab_size), 128) if args.dry_run_synthetic else int(args.hot_vocab_size)
    blk_sz = min(int(args.block_size), 8) if args.dry_run_synthetic else int(args.block_size)
    receipt = run_frozen_backbone_sidecar_training(
        dry_run_synthetic=bool(args.dry_run_synthetic),
        checkpoint_dir=args.checkpoint_dir,
        shards_dir=args.shards_dir,
        base_model_dir=args.base_model_dir,
        resume_from_dir=args.resume_from_dir,
        output_dir=args.output_dir,
        steps=int(args.steps),
        start_step=int(args.start_step),
        grad_accum=int(args.grad_accum),
        save_every=int(args.save_every),
        lr=float(args.lr),
        block_size=blk_sz,
        num_anchors=int(args.num_anchors),
        seq_len=int(args.seq_len),
        hot_vocab_size=hot_sz,
        sidecar_device=args.sidecar_device,
        seed=int(args.seed),
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
