"""Layer 2 (`SpecDecode` - Token/Decode Axis) Parallel Block Diffusion Drafter for Gemma 4.1 (`v6.1`).

Orthogonal to Layer 1 (`SpecLoop`), this module breaks the `BS=1` GDDR7 weight-bandwidth wall
via a unified `DFlash` + `DSpark` + `FR-Spec` sidecar paired with a strict Tri-Cache protocol:
1. `LoopAwareFeatureFuser`: RMSNorms and fuses the 5 Gemma-4 global-boundary loop taps
   `[h_L5, h_entry (L11), h_pass1 (L23 p1), h_pass2 - h_pass1, h_final (L29)]`.
2. `DFlashContextCache`: Append-only 5-layer target-feature KV cache (strictly read-only during
   drafting, append-only post-verify, zero rollback).
3. `DFlashBlockDiffusionBackbone`: `O(1)`-depth parallel block diffusion Transformer (`num_layers=5`,
   `d_draft=1536`, `num_heads=12`, `num_kv_heads=4`, `intermediate_size=4096`, all configurable)
   combining full intra-block bidirectional attention with causal cross-attention over `dflash_cache`.
4. `DSparkMarkovConfidenceHead`: Rank-`r` (`default=256`) GeGLU left-to-right Markov correction
   breaking parallel mode mixing (`let x` vs `var y`), plus per-slot survival probability `c_k`
   and dynamic effective block length truncation (`compute_effective_block_len`).
5. `FRSpecSubVocabHead` & `leviathan_block_rejection_sample`: Top-32K hot-vocab head with Gemma-4
   softcap (`30 * tanh(logits / 30)`) and strictly lossless Proposition-2 full-vocab residual
   rejection sampling (`q(v) = 0` outside `V_hot` guarantees `TV(P_out, P_target) = 0` in both
   greedy `T=0` and stochastic `T>0` regimes).
6. `DFlashDSparkLoopModel`: Unified sidecar module with `.save_safetensors` / `.load_safetensors`.
7. `TriCacheDFlashCoordinator`: Atomic tri-cache (`main_cache` 30L + `pass2_cache` 12L +
   `dflash_cache` 5L) engine enforcing `L_main == L_pass2 == L_dflash` at every step, with
   optional `L23 Pass-1` mid-loop early-reject gate and seamless `s1` `<think>` continuation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from .common import atomic_write_json
from .middle_layer_loop import TweakedGemma4MiddleLoopController
from .speculative_middle_loop import (
    DualLoopCacheManager,
    LatentDeltaSpeculator,
    apply_gemma4_softcap,
    apply_rope_2d,
    logits_to_filtered_probs,
    verify_18_layers_from_cached_stem,
)
from .split_moe_trainer import StreamingSafetensorsWriter


def _rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    w = weight.to(device=x.device, dtype=torch.float32)
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# 1. LoopAwareFeatureFuser (5-Tap Global-Boundary Loop Feature Fusion)
# ---------------------------------------------------------------------------


_TAP_KEYS = ("h_L5", "h_entry", "h_pass1", "h_loop_delta", "h_final")


class LoopAwareFeatureFuser(nn.Module):
    """RMSNorms and fuses the 5 loop-aware taps `[h_L5, h_L11, h_L23_p1, h_L23_p2 - h_L23_p1, h_L29]`."""

    def __init__(
        self,
        target_hidden_size: int = 2816,
        draft_hidden_size: int = 1536,
        *,
        num_taps: int = 5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.target_hidden_size = int(target_hidden_size)
        self.draft_hidden_size = int(draft_hidden_size)
        self.num_taps = int(num_taps)
        self.eps = float(eps)

        self.tap_norms = nn.ParameterList(
            [nn.Parameter(torch.ones(self.target_hidden_size, dtype=torch.float32)) for _ in range(self.num_taps)]
        )
        self.fc_fuse = nn.Linear(self.num_taps * self.target_hidden_size, self.draft_hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(self.draft_hidden_size, dtype=torch.float32))

    @staticmethod
    def pack_5taps(taps: dict[str, torch.Tensor] | Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
        """Pack a 5-tap dict or sequence into a contiguous `[B, S, 5 * D_target]` tensor."""
        if isinstance(taps, torch.Tensor):
            return taps
        if isinstance(taps, dict):
            h_l5 = taps["h_L5"]
            h_entry = taps["h_entry"]
            h_pass1 = taps["h_pass1"]
            if "h_loop_delta" in taps:
                h_delta = taps["h_loop_delta"]
            elif "h_pass2" in taps:
                h_delta = taps["h_pass2"] - h_pass1
            else:
                raise KeyError("taps dict must include 'h_loop_delta' or 'h_pass2'")
            h_final = taps["h_final"]
            tensors = [h_l5, h_entry, h_pass1, h_delta, h_final]
            ref_dev = h_final.device
            ref_dt = h_final.dtype
            return torch.cat([t.to(device=ref_dev, dtype=ref_dt) for t in tensors], dim=-1)
        tensors = list(taps)
        if len(tensors) != 5:
            raise ValueError(f"Expected 5 tap tensors, got {len(tensors)}")
        ref_dev = tensors[-1].device
        ref_dt = tensors[-1].dtype
        return torch.cat([t.to(device=ref_dev, dtype=ref_dt) for t in tensors], dim=-1)

    def forward(
        self,
        taps: dict[str, torch.Tensor] | Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        param_dev = self.fc_fuse.weight.device
        param_dt = self.fc_fuse.weight.dtype
        if isinstance(taps, torch.Tensor):
            chunks = list(taps.split(self.target_hidden_size, dim=-1))
        elif isinstance(taps, dict):
            h_delta = taps["h_loop_delta"] if "h_loop_delta" in taps else (taps["h_pass2"] - taps["h_pass1"])
            chunks = [taps["h_L5"], taps["h_entry"], taps["h_pass1"], h_delta, taps["h_final"]]
        else:
            chunks = list(taps)

        if len(chunks) != self.num_taps:
            raise ValueError(f"Expected {self.num_taps} taps, got {len(chunks)}")

        normed = [
            _rmsnorm_f32(t.to(device=param_dev, dtype=param_dt), self.tap_norms[i], eps=self.eps)
            for i, t in enumerate(chunks)
        ]
        cat_t = torch.cat(normed, dim=-1).to(dtype=param_dt)
        fused = self.fc_fuse(cat_t)
        return _rmsnorm_f32(fused, self.out_norm, eps=self.eps)


# ---------------------------------------------------------------------------
# 2. DFlashContextCache (Append-Only Multi-Layer Persistent Context Cache)
# ---------------------------------------------------------------------------


class DFlashContextCache:
    """Append-only 5-layer target-feature KV cache (read-only during drafting, append-only post-verify)."""

    def __init__(self, num_layers: int = 5) -> None:
        self.num_layers = int(num_layers)
        self.keys: list[torch.Tensor | None] = [None] * self.num_layers
        self.values: list[torch.Tensor | None] = [None] * self.num_layers
        self.append_calls: int = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return 0
        k = self.keys[layer_idx]
        return int(k.shape[-2]) if k is not None else 0

    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k.detach()
            self.values[layer_idx] = v.detach()
        else:
            prev_k = self.keys[layer_idx]
            prev_v = self.values[layer_idx]
            assert prev_k is not None and prev_v is not None
            self.keys[layer_idx] = torch.cat([prev_k, k.detach().to(device=prev_k.device, dtype=prev_k.dtype)], dim=-2)
            self.values[layer_idx] = torch.cat([prev_v, v.detach().to(device=prev_v.device, dtype=prev_v.dtype)], dim=-2)
        if layer_idx == 0:
            self.append_calls += 1

    def get_layer_kv(self, layer_idx: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return self.keys[layer_idx], self.values[layer_idx]

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        for i in range(self.num_layers):
            k = self.keys[i]
            v = self.values[i]
            if k is not None and v is not None:
                idx = beam_idx.to(device=k.device)
                self.keys[i] = k.index_select(0, idx)
                self.values[i] = v.index_select(0, idx)

    def batch_repeat_interleave(self, repeats: int) -> None:
        for i in range(self.num_layers):
            k = self.keys[i]
            v = self.values[i]
            if k is not None and v is not None:
                self.keys[i] = k.repeat_interleave(int(repeats), dim=0)
                self.values[i] = v.repeat_interleave(int(repeats), dim=0)

    def clone(self) -> DFlashContextCache:
        out = DFlashContextCache(num_layers=self.num_layers)
        out.keys = [k.clone() if k is not None else None for k in self.keys]
        out.values = [v.clone() if v is not None else None for v in self.values]
        out.append_calls = self.append_calls
        return out


# ---------------------------------------------------------------------------
# 3. DFlashBlockDiffusionBackbone (O(1) Parallel Bidirectional Block Backbone)
# ---------------------------------------------------------------------------


def _build_rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    *,
    rope_theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(cos, sin)` of shape `[B, 1, L, head_dim]` for HF `rotate_half` RoPE."""
    dev = positions.device
    half = head_dim // 2
    inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, half, device=dev, dtype=torch.float32) / float(half)))
    # positions: [B, L]
    freqs = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [B, L, half]
    emb = torch.cat((freqs, freqs), dim=-1)  # [B, L, head_dim]
    cos = torch.cos(emb).unsqueeze(1).to(dtype=dtype)
    sin = torch.sin(emb).unsqueeze(1).to(dtype=dtype)
    return cos, sin


class _DFlashDiffusionLayer(nn.Module):
    """Single DFlash bidirectional block layer with persistent target-context KV cross-injection."""

    def __init__(
        self,
        d_draft: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        *,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_draft % num_heads != 0:
            raise ValueError(f"d_draft={d_draft} must be divisible by num_heads={num_heads}")
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}")

        self.d_draft = int(d_draft)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = self.d_draft // self.num_heads
        self.kv_groups = self.num_heads // self.num_kv_heads
        self.eps = float(rms_norm_eps)

        self.input_layernorm = nn.Parameter(torch.ones(self.d_draft, dtype=torch.float32))
        self.q_proj = nn.Linear(self.d_draft, self.num_heads * self.head_dim, bias=False)
        self.k_self_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.v_self_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.k_ctx_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.v_ctx_proj = nn.Linear(self.d_draft, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.d_draft, bias=False)

        self.q_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim, dtype=torch.float32))

        self.post_attention_layernorm = nn.Parameter(torch.ones(self.d_draft, dtype=torch.float32))
        self.gate_proj = nn.Linear(self.d_draft, int(intermediate_size), bias=False)
        self.up_proj = nn.Linear(self.d_draft, int(intermediate_size), bias=False)
        self.down_proj = nn.Linear(int(intermediate_size), self.d_draft, bias=False)

    def project_ctx_kv(
        self,
        fused_ctx: torch.Tensor,
        cos_ctx: torch.Tensor,
        sin_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = fused_ctx.shape
        k_ctx = self.k_ctx_proj(fused_ctx).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_ctx = self.v_ctx_proj(fused_ctx).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_ctx = _rmsnorm_f32(k_ctx, self.k_norm, eps=self.eps)
        k_ctx = apply_rope_2d(k_ctx, cos_ctx, sin_ctx, rope_layout="rotate_half")
        return k_ctx, v_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos_blk: torch.Tensor,
        sin_blk: torch.Tensor,
        *,
        ctx_kv: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, blk_len, _ = hidden_states.shape
        residual = hidden_states
        h = _rmsnorm_f32(hidden_states, self.input_layernorm, eps=self.eps)

        q = self.q_proj(h).view(bsz, blk_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_self = self.k_self_proj(h).view(bsz, blk_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_self = self.v_self_proj(h).view(bsz, blk_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope_2d(_rmsnorm_f32(q, self.q_norm, eps=self.eps), cos_blk, sin_blk, rope_layout="rotate_half")
        k_self = apply_rope_2d(
            _rmsnorm_f32(k_self, self.k_norm, eps=self.eps), cos_blk, sin_blk, rope_layout="rotate_half"
        )

        k_ctx, v_ctx = ctx_kv
        if k_ctx is not None and v_ctx is not None and k_ctx.shape[-2] > 0:
            if k_ctx.shape[0] == 1 and bsz > 1:
                k_ctx = k_ctx.expand(bsz, -1, -1, -1)
                v_ctx = v_ctx.expand(bsz, -1, -1, -1)
            k_all = torch.cat([k_ctx.to(device=k_self.device, dtype=k_self.dtype), k_self], dim=-2)
            v_all = torch.cat([v_ctx.to(device=v_self.device, dtype=v_self.dtype), v_self], dim=-2)
        else:
            k_all = k_self
            v_all = v_self

        if self.kv_groups > 1:
            k_all = k_all.repeat_interleave(self.kv_groups, dim=1)
            v_all = v_all.repeat_interleave(self.kv_groups, dim=1)

        # Full bidirectional attention inside block + causal prefix attention over historical `ctx_kv`
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, blk_len, self.d_draft)
        hidden_states = residual + self.o_proj(attn_out)

        residual2 = hidden_states
        h2 = _rmsnorm_f32(hidden_states, self.post_attention_layernorm, eps=self.eps)
        mlp_out = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        return residual2 + mlp_out


class DFlashBlockDiffusionBackbone(nn.Module):
    """5-layer bidirectional masked block diffusion backbone with persistent multi-layer `KV_ctx` injection."""

    def __init__(
        self,
        *,
        num_layers: int = 5,
        d_draft: int = 1536,
        num_heads: int = 12,
        num_kv_heads: int = 4,
        intermediate_size: int = 4096,
        max_block_size: int = 16,
        target_hidden_size: int = 2816,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.d_draft = int(d_draft)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = self.d_draft // self.num_heads
        self.intermediate_size = int(intermediate_size)
        self.max_block_size = int(max_block_size)
        self.target_hidden_size = int(target_hidden_size)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)

        self.embed_down = nn.Linear(self.target_hidden_size, self.d_draft, bias=False)
        self.anchor_norm = nn.Parameter(torch.ones(self.d_draft, dtype=torch.float32))
        self.mask_embeddings = nn.Parameter(torch.randn(self.max_block_size, self.d_draft) * 0.20)
        self.layers = nn.ModuleList(
            [
                _DFlashDiffusionLayer(
                    self.d_draft,
                    self.num_heads,
                    self.num_kv_heads,
                    self.intermediate_size,
                    rms_norm_eps=self.rms_norm_eps,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.Parameter(torch.ones(self.d_draft, dtype=torch.float32))
        self.forward_pass_count: int = 0

    def project_context_kv(
        self,
        fused_ctx: torch.Tensor,
        start_pos: int | torch.Tensor = 0,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Project fused 5-tap target features `[B, L, d_draft]` into per-layer RoPE-encoded `(K_ctx, V_ctx)`."""
        bsz, seq_len, _ = fused_ctx.shape
        dev = fused_ctx.device
        if isinstance(start_pos, torch.Tensor):
            pos = start_pos.to(device=dev, dtype=torch.long)
            if pos.ndim == 1:
                pos = pos.unsqueeze(-1) + torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        else:
            pos = (torch.arange(seq_len, device=dev, dtype=torch.long) + int(start_pos)).unsqueeze(0).expand(
                bsz, seq_len
            )
        cos_c, sin_c = _build_rope_cos_sin(pos, self.head_dim, rope_theta=self.rope_theta, dtype=fused_ctx.dtype)
        return [layer.project_ctx_kv(fused_ctx, cos_c, sin_c) for layer in self.layers]

    def append_context_kv(
        self,
        fused_ctx: torch.Tensor,
        start_pos: int,
        dflash_cache: DFlashContextCache,
    ) -> None:
        """Append verified target-feature KV states into the append-only `dflash_cache`."""
        kv_list = self.project_context_kv(fused_ctx, start_pos=start_pos)
        for li, (k_ctx, v_ctx) in enumerate(kv_list):
            dflash_cache.append(li, k_ctx, v_ctx)

    def forward_block(
        self,
        anchor_embed: torch.Tensor,
        *,
        dflash_cache: DFlashContextCache | None = None,
        ctx_kv_override: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int | torch.Tensor = 0,
        block_size: int = 16,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run **strictly 1 parallel forward pass** (`O(1)` depth) over `[anchor, MASK_1..MASK_{B-1}]`.

        `dflash_cache` is strictly READ-ONLY during drafting (never mutated here).
        """
        blk_len = int(block_size)
        if blk_len < 2 or blk_len > self.max_block_size:
            raise ValueError(f"block_size={blk_len} must be in [2, {self.max_block_size}]")

        param_dev = self.embed_down.weight.device
        param_dt = self.embed_down.weight.dtype
        anc = anchor_embed.to(device=param_dev, dtype=param_dt)
        if anc.ndim == 2:
            anc = anc.unsqueeze(1)  # [B, 1, target_hidden]
        bsz = anc.shape[0]

        slot0 = _rmsnorm_f32(self.embed_down(anc), self.anchor_norm, eps=self.rms_norm_eps) + self.mask_embeddings[
            0
        ].view(1, 1, self.d_draft).to(dtype=param_dt)
        mask_slots = (
            self.mask_embeddings[1:blk_len]
            .unsqueeze(0)
            .expand(bsz, blk_len - 1, self.d_draft)
            .to(dtype=param_dt)
        )
        h = torch.cat([slot0, mask_slots], dim=1)  # [B, blk_len, d_draft]

        if isinstance(start_pos, torch.Tensor):
            pos_base = start_pos.to(device=param_dev, dtype=torch.long).view(bsz, 1)
            pos_blk = pos_base + torch.arange(blk_len, device=param_dev, dtype=torch.long).view(1, blk_len)
        else:
            pos_blk = (torch.arange(blk_len, device=param_dev, dtype=torch.long) + int(start_pos)).unsqueeze(0).expand(
                bsz, blk_len
            )
        cos_b, sin_b = _build_rope_cos_sin(pos_blk, self.head_dim, rope_theta=self.rope_theta, dtype=param_dt)

        attn_mask = None
        if ctx_mask is not None:
            # ctx_mask: [B, 1, blk_len, ctx_len] boolean (True = allowed) or float additive mask
            if ctx_mask.dtype == torch.bool:
                self_allow = torch.ones((bsz, 1, blk_len, blk_len), dtype=torch.bool, device=param_dev)
                full_allow = torch.cat([ctx_mask.to(device=param_dev), self_allow], dim=-1)
                attn_mask = torch.zeros(full_allow.shape, dtype=param_dt, device=param_dev)
                attn_mask = attn_mask.masked_fill(~full_allow, torch.finfo(param_dt).min)
            else:
                self_zero = torch.zeros((bsz, 1, blk_len, blk_len), dtype=param_dt, device=param_dev)
                attn_mask = torch.cat([ctx_mask.to(device=param_dev, dtype=param_dt), self_zero], dim=-1)

        for li, layer in enumerate(self.layers):
            if ctx_kv_override is not None:
                kv_pair: tuple[torch.Tensor | None, torch.Tensor | None] = ctx_kv_override[li]
            elif dflash_cache is not None:
                kv_pair = dflash_cache.get_layer_kv(li)
            else:
                kv_pair = (None, None)
            h = layer(h, cos_b, sin_b, ctx_kv=kv_pair, attn_mask=attn_mask)

        self.forward_pass_count += 1
        return _rmsnorm_f32(h, self.final_norm, eps=self.rms_norm_eps)


# ---------------------------------------------------------------------------
# 4. DSparkMarkovConfidenceHead (Rank-r Markov Correction + Survival Scheduler)
# ---------------------------------------------------------------------------


class DSparkMarkovConfidenceHead(nn.Module):
    """Low-rank GeGLU left-to-right Markov head breaking parallel mode mixing + survival confidence scheduler.

    Equations (Section 7.2):
      `z_k = GeGLU(W_u u_k + W_prev e(x_{k-1}))`
      `h_draft_k = W_up_d u_k + W_markov z_k`
      `c_k = sigmoid(conf_mlp([u_k; z_k]))`
    """

    def __init__(
        self,
        *,
        d_draft: int = 1536,
        target_hidden_size: int = 2816,
        rank: int = 256,
    ) -> None:
        super().__init__()
        self.d_draft = int(d_draft)
        self.target_hidden_size = int(target_hidden_size)
        self.rank = int(rank)

        self.u_norm = nn.Parameter(torch.ones(self.d_draft, dtype=torch.float32))
        self.prev_norm = nn.Parameter(torch.ones(self.target_hidden_size, dtype=torch.float32))
        self.w_u = nn.Linear(self.d_draft, self.rank * 2, bias=False)
        self.w_prev = nn.Linear(self.target_hidden_size, self.rank * 2, bias=False)
        self.w_up_d = nn.Linear(self.d_draft, self.target_hidden_size, bias=False)
        self.w_markov = nn.Linear(self.rank, self.target_hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(self.target_hidden_size, dtype=torch.float32))
        self.conf_mlp = nn.Sequential(
            nn.Linear(self.d_draft + self.rank, self.rank, bias=True),
            nn.SiLU(),
            nn.Linear(self.rank, 1, bias=True),
        )

    def forward_step(
        self,
        u_k: torch.Tensor,
        prev_embed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single Markov slot update returning `(h_draft_k, surv_prob_k, z_k)`."""
        param_dev = self.w_u.weight.device
        param_dt = self.w_u.weight.dtype
        u_t = _rmsnorm_f32(u_k.to(device=param_dev, dtype=param_dt), self.u_norm)
        p_t = _rmsnorm_f32(prev_embed.to(device=param_dev, dtype=param_dt), self.prev_norm)

        pre = self.w_u(u_t) + self.w_prev(p_t)
        g, v = pre.chunk(2, dim=-1)
        z_k = F.gelu(g, approximate="tanh") * v
        h_draft_k = _rmsnorm_f32(self.w_up_d(u_t) + self.w_markov(z_k), self.out_norm)
        c_k = torch.sigmoid(self.conf_mlp(torch.cat([u_t, z_k], dim=-1)).float()).squeeze(-1)
        return h_draft_k, c_k, z_k

    def forward_teacher_forced(
        self,
        u_slots: torch.Tensor,
        prev_embeds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized parallel teacher-forcing pass across all `B - 1` slots during training."""
        h_draft, surv_probs, _ = self.forward_step(u_slots, prev_embeds)
        return h_draft, surv_probs

    def forward_autoregressive_markov(
        self,
        u_slots: torch.Tensor,
        anchor_embed: torch.Tensor,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        frspec_head: FRSpecSubVocabHead,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run left-to-right rank-`r` Markov sampling over `u_slots [B, m, d_draft]`.

        Returns `(draft_ids [B, m] global IDs, draft_probs_hot [B, m, V_hot], surv_probs [B, m])`.
        """
        bsz, num_slots, _ = u_slots.shape
        prev_emb = anchor_embed[:, 0, :] if anchor_embed.ndim == 3 else anchor_embed

        draft_ids_list: list[torch.Tensor] = []
        draft_probs_list: list[torch.Tensor] = []
        surv_list: list[torch.Tensor] = []

        for k in range(num_slots):
            h_k, c_k, _z_k = self.forward_step(u_slots[:, k, :], prev_emb)
            hot_logits = frspec_head(h_k)  # [B, V_hot]
            q_k = logits_to_filtered_probs(hot_logits, temperature=temperature, top_p=top_p)
            if temperature <= 0.0:
                hot_idx = hot_logits.argmax(dim=-1)  # [B]
            else:
                hot_idx = torch.multinomial(q_k, num_samples=1, generator=generator).squeeze(-1)
            global_id = frspec_head.hot_index_to_global_id(hot_idx)  # [B]

            draft_ids_list.append(global_id.unsqueeze(1))
            draft_probs_list.append(q_k.unsqueeze(1))
            surv_list.append(c_k.unsqueeze(1))

            if k + 1 < num_slots:
                prev_emb = embed_fn(global_id)

        return (
            torch.cat(draft_ids_list, dim=1),
            torch.cat(draft_probs_list, dim=1),
            torch.cat(surv_list, dim=1),
        )

    @staticmethod
    def compute_effective_block_len(
        surv_probs: torch.Tensor,
        surv_threshold: float = 0.38,
        *,
        min_len: int = 1,
    ) -> int:
        """Dynamic block length truncation: `B_eff = max{m : prod_{j<=m} c_j >= surv_threshold}`."""
        sp = surv_probs.detach().float()
        if sp.ndim > 1:
            sp = sp[0]
        max_m = int(sp.shape[-1])
        if max_m <= 0:
            return 0
        cum_surv = torch.cumprod(sp, dim=-1)
        valid_count = int((cum_surv >= float(surv_threshold)).sum().item())
        return max(int(min_len), min(valid_count, max_m))


# ---------------------------------------------------------------------------
# 5. FRSpecSubVocabHead & Lossless Proposition-2 Leviathan Rejection Sampler
# ---------------------------------------------------------------------------


def leviathan_block_rejection_sample(
    draft_ids: torch.Tensor,
    draft_probs_hot: torch.Tensor,
    target_logits_full: torch.Tensor,
    hot_vocab_ids: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[int, torch.Tensor]:
    """Lossless block rejection sampling with `FR-Spec` hot-vocab support (IEEE Proposition 2).

    Enforces `q(v) = 0` for all `v not in V_hot`, so the full-vocabulary residual
    `[p(v) - q(v)]_+` recovers long-tail tokens **100% losslessly** (`TV(P_out, P_target) = 0`)
    under both greedy (`temperature == 0.0`) and stochastic (`temperature > 0.0`) decoding.

    Args:
        draft_ids: `[1, m]` or `[m]` global token IDs proposed for slots `0 .. m - 1`.
        draft_probs_hot: `[1, m, V_hot]` or `[m, V_hot]` normalized draft probs over `hot_vocab_ids`.
        target_logits_full: `[1, m + 1, V_full]` (or `[1, m, V_full]`) full-vocab target logits.
        hot_vocab_ids: `[V_hot]` LongTensor mapping hot indices -> global vocabulary IDs.

    Returns:
        `(k_acc, next_token)` where `0 <= k_acc <= m` is the number of accepted draft tokens
        and `next_token` (`[1, 1]` LongTensor) is the resampled correction token (if `k_acc < m`)
        or the Bonus token from slot `m` (if `k_acc == m`).
    """
    d_ids = draft_ids.unsqueeze(0) if draft_ids.ndim == 1 else draft_ids
    q_hot = draft_probs_hot.unsqueeze(0) if draft_probs_hot.ndim == 2 else draft_probs_hot
    t_logits = target_logits_full.unsqueeze(0) if target_logits_full.ndim == 2 else target_logits_full
    if d_ids.shape[0] != 1:
        raise ValueError("leviathan_block_rejection_sample expects batch_size=1")

    m = int(d_ids.shape[1])
    has_bonus_slot = int(t_logits.shape[1]) > m
    out_dev = d_ids.device
    hot_ids = hot_vocab_ids.to(device=t_logits.device, dtype=torch.long)

    # Greedy mode (`T == 0.0`): exact argmax verification (long-tail outside V_hot automatically rejected!)
    if temperature <= 0.0:
        for j in range(m):
            t_tok = t_logits[0, j, :].argmax(dim=-1)
            if int(d_ids[0, j].item()) != int(t_tok.item()):
                return j, t_tok.view(1, 1).to(device=out_dev, dtype=torch.long)
        if has_bonus_slot:
            bonus = t_logits[0, m, :].argmax(dim=-1)
            return m, bonus.view(1, 1).to(device=out_dev, dtype=torch.long)
        return m, d_ids[:, -1:].to(device=out_dev, dtype=torch.long)

    # Stochastic mode (`T > 0.0`): strict Proposition-2 residual recovery over full vocabulary
    for j in range(m):
        p_j = logits_to_filtered_probs(t_logits[0, j, :], temperature=temperature, top_p=top_p).to(torch.float64)
        q_full = torch.zeros_like(p_j)
        q_slice = q_hot[0, j, :].to(device=p_j.device, dtype=torch.float64)
        q_slice = q_slice / q_slice.sum().clamp_min(1e-12)
        q_full.scatter_(0, hot_ids, q_slice)

        d_tok_int = int(d_ids[0, j].item())
        p_d = float(p_j[d_tok_int].item())
        q_d = float(q_full[d_tok_int].item())
        accept_prob = min(1.0, p_d / q_d) if q_d > 0.0 else 0.0

        u = float(torch.rand((), generator=generator, device="cpu").item())
        if u > accept_prob:
            residual = (p_j - q_full).clamp_min(0.0)
            res_sum = float(residual.sum().item())
            if res_sum > 1e-12:
                res_probs = (residual / res_sum).to(torch.float32)
                corr = torch.multinomial(res_probs, num_samples=1, generator=generator)
            else:
                corr = torch.multinomial(p_j.to(torch.float32), num_samples=1, generator=generator)
            return j, corr.view(1, 1).to(device=out_dev, dtype=torch.long)

    if has_bonus_slot:
        p_bonus = logits_to_filtered_probs(t_logits[0, m, :], temperature=temperature, top_p=top_p)
        bonus = torch.multinomial(p_bonus, num_samples=1, generator=generator)
        return m, bonus.view(1, 1).to(device=out_dev, dtype=torch.long)
    return m, d_ids[:, -1:].to(device=out_dev, dtype=torch.long)


class FRSpecSubVocabHead(nn.Module):
    """`FR-Spec` Top-K high-frequency sub-vocabulary projection with Gemma-4 softcap & lossless resampling."""

    def __init__(
        self,
        target_hidden_size: int = 2816,
        hot_vocab_ids: torch.Tensor | Sequence[int] | None = None,
        *,
        full_vocab_size: int = 262144,
        hot_vocab_size: int = 32768,
        logit_softcap: float = 30.0,
        share_lm_head_weight: torch.Tensor | None = None,
        trainable_weight: bool = False,
    ) -> None:
        super().__init__()
        self.target_hidden_size = int(target_hidden_size)
        self.full_vocab_size = int(full_vocab_size)
        self.logit_softcap = float(logit_softcap)

        if hot_vocab_ids is None:
            eff_hot = min(int(hot_vocab_size), self.full_vocab_size)
            ids_t = torch.arange(eff_hot, dtype=torch.long)
        else:
            ids_t = torch.as_tensor(hot_vocab_ids, dtype=torch.long).reshape(-1)
        self.hot_vocab_size = int(ids_t.numel())
        self.register_buffer("hot_vocab_ids", ids_t)

        g2h = torch.full((self.full_vocab_size,), -1, dtype=torch.long)
        g2h[ids_t] = torch.arange(self.hot_vocab_size, dtype=torch.long)
        self.register_buffer("global_to_hot", g2h)

        if share_lm_head_weight is not None:
            sliced = share_lm_head_weight.detach().index_select(0, ids_t.to(device=share_lm_head_weight.device)).clone()
        else:
            sliced = torch.randn(self.hot_vocab_size, self.target_hidden_size) * (self.target_hidden_size**-0.5)

        if trainable_weight:
            self.weight = nn.Parameter(sliced)
            self._is_param_weight = True
        else:
            self.register_buffer("weight", sliced)
            self._is_param_weight = False

    def bind_lm_head_weight(self, lm_head_weight: torch.Tensor) -> None:
        """Refresh the frozen sub-vocabulary projection directly from the target model's `lm_head.weight`."""
        with torch.no_grad():
            ids = self.hot_vocab_ids.to(device=lm_head_weight.device)
            sliced = lm_head_weight.detach().index_select(0, ids).to(
                device=self.weight.device, dtype=self.weight.dtype
            )
            self.weight.copy_(sliced)

    def forward(self, h_draft: torch.Tensor) -> torch.Tensor:
        w = self.weight
        h_in = h_draft.to(device=w.device, dtype=w.dtype)
        raw = F.linear(h_in, w).float()
        if self.logit_softcap > 0.0:
            return self.logit_softcap * torch.tanh(raw / self.logit_softcap)
        return raw

    def hot_index_to_global_id(self, hot_idx: torch.Tensor) -> torch.Tensor:
        return self.hot_vocab_ids.to(device=hot_idx.device)[hot_idx]

    def global_id_to_hot_index(self, global_ids: torch.Tensor) -> torch.Tensor:
        return self.global_to_hot.to(device=global_ids.device)[global_ids]

    @staticmethod
    def leviathan_block_rejection_sample(
        draft_ids: torch.Tensor,
        draft_probs_hot: torch.Tensor,
        target_logits_full: torch.Tensor,
        hot_vocab_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[int, torch.Tensor]:
        return leviathan_block_rejection_sample(
            draft_ids,
            draft_probs_hot,
            target_logits_full,
            hot_vocab_ids,
            temperature=temperature,
            top_p=top_p,
            generator=generator,
        )


# ---------------------------------------------------------------------------
# 6. DFlashDSparkLoopModel (Unified Sidecar Module + Safetensors Persistence)
# ---------------------------------------------------------------------------


class DFlashDSparkLoopModel(nn.Module):
    """Unified `DFlash` + `DSpark` + `FR-Spec` loop-aware parallel block diffusion sidecar."""

    def __init__(
        self,
        *,
        target_hidden_size: int = 2816,
        d_draft: int = 1536,
        num_layers: int = 5,
        num_heads: int = 12,
        num_kv_heads: int = 4,
        intermediate_size: int = 4096,
        max_block_size: int = 16,
        markov_rank: int = 256,
        full_vocab_size: int = 262144,
        hot_vocab_ids: torch.Tensor | Sequence[int] | None = None,
        hot_vocab_size: int = 32768,
        logit_softcap: float = 30.0,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        share_lm_head_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.config_dict: dict[str, Any] = {
            "target_hidden_size": int(target_hidden_size),
            "d_draft": int(d_draft),
            "num_layers": int(num_layers),
            "num_heads": int(num_heads),
            "num_kv_heads": int(num_kv_heads),
            "intermediate_size": int(intermediate_size),
            "max_block_size": int(max_block_size),
            "markov_rank": int(markov_rank),
            "full_vocab_size": int(full_vocab_size),
            "hot_vocab_size": int(len(hot_vocab_ids)) if hot_vocab_ids is not None else min(int(hot_vocab_size), int(full_vocab_size)),
            "logit_softcap": float(logit_softcap),
            "rope_theta": float(rope_theta),
            "rms_norm_eps": float(rms_norm_eps),
        }
        self.fuser = LoopAwareFeatureFuser(
            target_hidden_size=target_hidden_size,
            draft_hidden_size=d_draft,
            num_taps=5,
            eps=rms_norm_eps,
        )
        self.backbone = DFlashBlockDiffusionBackbone(
            num_layers=num_layers,
            d_draft=d_draft,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            intermediate_size=intermediate_size,
            max_block_size=max_block_size,
            target_hidden_size=target_hidden_size,
            rope_theta=rope_theta,
            rms_norm_eps=rms_norm_eps,
        )
        self.markov_head = DSparkMarkovConfidenceHead(
            d_draft=d_draft,
            target_hidden_size=target_hidden_size,
            rank=markov_rank,
        )
        self.frspec_head = FRSpecSubVocabHead(
            target_hidden_size=target_hidden_size,
            hot_vocab_ids=hot_vocab_ids,
            full_vocab_size=full_vocab_size,
            hot_vocab_size=hot_vocab_size,
            logit_softcap=logit_softcap,
            share_lm_head_weight=share_lm_head_weight,
            trainable_weight=False,
        )

    def create_context_cache(self) -> DFlashContextCache:
        return DFlashContextCache(num_layers=self.backbone.num_layers)

    @torch.no_grad()
    def commit_verified_target_features(
        self,
        f_loop_ctx: dict[str, torch.Tensor] | Sequence[torch.Tensor] | torch.Tensor,
        *,
        start_pos: int,
        dflash_cache: DFlashContextCache,
    ) -> None:
        """Fuse verified target 5-tap features and append their persistent KV into `dflash_cache`."""
        fused = self.fuser(f_loop_ctx)
        self.backbone.append_context_kv(fused, start_pos=start_pos, dflash_cache=dflash_cache)

    @torch.no_grad()
    def draft_block_parallel(
        self,
        anchor_id: torch.Tensor,
        *,
        embed_tokens: nn.Module,
        dflash_cache: DFlashContextCache,
        start_pos: int,
        block_size: int = 16,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draft `block_size - 1` tokens in strictly 1 backbone forward pass (`dflash_cache` read-only)."""
        emb_dev = next(embed_tokens.parameters()).device
        anchor_emb = embed_tokens(anchor_id.to(device=emb_dev))
        u_all = self.backbone.forward_block(
            anchor_emb,
            dflash_cache=dflash_cache,
            start_pos=start_pos,
            block_size=block_size,
        )
        u_slots = u_all[:, 1:, :]  # [B, block_size - 1, d_draft]

        def _embed_fn(tok_ids: torch.Tensor) -> torch.Tensor:
            return embed_tokens(tok_ids.to(device=emb_dev))

        draft_ids, draft_probs_hot, surv_probs = self.markov_head.forward_autoregressive_markov(
            u_slots,
            anchor_emb,
            _embed_fn,
            self.frspec_head,
            temperature=temperature,
            top_p=top_p,
            generator=generator,
        )
        return (
            draft_ids.to(device=anchor_id.device),
            draft_probs_hot.to(device=anchor_id.device),
            surv_probs.to(device=anchor_id.device),
        )

    def forward_training_blocks(
        self,
        f_loop_ctx_full: torch.Tensor,
        token_ids_full: torch.Tensor,
        anchor_positions: Sequence[int] | torch.Tensor,
        embed_tokens: nn.Module,
        *,
        block_size: int = 16,
        scheduled_sampling_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random-anchor masked block diffusion forward pass for frozen-backbone self-distillation.

        Args:
            f_loop_ctx_full: `[1, S, 5 * D_target]` frozen target 5-tap features.
            token_ids_full: `[1, S]` token sequence.
            anchor_positions: `M_anc` anchor indices `a_i` satisfying `1 <= a_i <= S - block_size`.
            embed_tokens: Frozen target embedding table.

        Returns:
            `(hot_logits [M_anc, B-1, V_hot], surv_probs [M_anc, B-1], target_ids [M_anc, B-1])`.
        """
        param_dev = self.fuser.fc_fuse.weight.device
        emb_dev = next(embed_tokens.parameters()).device
        seq_len = int(token_ids_full.shape[1])
        blk_len = int(block_size)
        num_pred = blk_len - 1

        anc_t = torch.as_tensor(anchor_positions, dtype=torch.long, device=param_dev).reshape(-1)
        m_anc = int(anc_t.numel())

        # 1. Fuse full sequence and project `K_ctx, V_ctx` ONCE across all 5 layers
        fused_all = self.fuser(f_loop_ctx_full.to(device=param_dev))  # [1, S, d_draft]
        ctx_kv_all = self.backbone.project_context_kv(fused_all, start_pos=0)

        # 2. Build strict causal prefix mask: anchor `a_i` may attend ONLY to positions `< a_i`
        ctx_positions = torch.arange(seq_len, device=param_dev, dtype=torch.long).view(1, 1, 1, seq_len)
        ctx_mask = ctx_positions < anc_t.view(m_anc, 1, 1, 1)
        ctx_mask = ctx_mask.expand(m_anc, 1, blk_len, seq_len)

        # 3. Single parallel diffusion pass across all `M_anc` anchors simultaneously
        anc_tok_ids = token_ids_full[0, anc_t.to(device=token_ids_full.device)]  # [M_anc]
        with torch.no_grad():
            anc_emb = embed_tokens(anc_tok_ids.to(device=emb_dev)).detach().to(device=param_dev)
        u_all = self.backbone.forward_block(
            anc_emb.unsqueeze(1),
            ctx_kv_override=ctx_kv_all,
            start_pos=anc_t,
            block_size=blk_len,
            ctx_mask=ctx_mask,
        )
        u_slots = u_all[:, 1:, :]  # [M_anc, B - 1, d_draft]

        # 4. Gather true previous tokens `[a_i, a_i + 1, ..., a_i + B - 2]` and targets `[a_i + 1 .. a_i + B - 1]`
        offsets_prev = torch.arange(num_pred, device=token_ids_full.device, dtype=torch.long).view(1, num_pred)
        anc_tok_dev = anc_t.to(device=token_ids_full.device).view(m_anc, 1)
        prev_tok_ids = token_ids_full[0, anc_tok_dev + offsets_prev]       # [M_anc, B - 1]
        target_tok_ids = token_ids_full[0, anc_tok_dev + offsets_prev + 1]  # [M_anc, B - 1]

        with torch.no_grad():
            prev_embs = embed_tokens(prev_tok_ids.to(device=emb_dev)).detach().to(device=param_dev)

        if scheduled_sampling_prob > 0.0 and self.training:
            # Mix self-sampled previous tokens sequentially; keep only compact `h_k` in graph and
            # project `frspec_head` ONCE after the loop (~400 MiB less peak VRAM on 16GB GPUs!).
            h_list: list[torch.Tensor] = []
            surv_list: list[torch.Tensor] = []
            cur_prev = prev_embs[:, 0, :]
            for k in range(num_pred):
                h_k, c_k, _ = self.markov_head.forward_step(u_slots[:, k, :], cur_prev)
                h_list.append(h_k.unsqueeze(1))
                surv_list.append(c_k.unsqueeze(1))
                if k + 1 < num_pred:
                    use_self = torch.rand((m_anc,), device=param_dev) < float(scheduled_sampling_prob)
                    if bool(use_self.any().item()):
                        with torch.no_grad():
                            pred_hot = self.frspec_head(h_k.detach()).argmax(dim=-1)
                            pred_global = self.frspec_head.hot_index_to_global_id(pred_hot)
                            pred_emb = embed_tokens(pred_global.to(device=emb_dev)).detach().to(device=param_dev)
                        cur_prev = torch.where(use_self.unsqueeze(-1), pred_emb, prev_embs[:, k + 1, :])
                    else:
                        cur_prev = prev_embs[:, k + 1, :]
            hot_logits = self.frspec_head(torch.cat(h_list, dim=1))
            surv_probs = torch.cat(surv_list, dim=1)
        else:
            h_draft, surv_probs = self.markov_head.forward_teacher_forced(u_slots, prev_embs)
            hot_logits = self.frspec_head(h_draft)

        return hot_logits, surv_probs, target_tok_ids.to(device=param_dev)

    def save_safetensors(self, path: str | Path) -> int:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        writer = StreamingSafetensorsWriter(dst)
        for name, tensor in self.state_dict().items():
            writer.add_tensor(name, tensor.detach().cpu())
        nbytes = writer.finalize()
        atomic_write_json(dst.with_suffix(".config.json"), self.config_dict)
        return nbytes

    @classmethod
    def load_safetensors(
        cls,
        path: str | Path,
        *,
        share_lm_head_weight: torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> DFlashDSparkLoopModel:
        from safetensors import safe_open

        src = Path(path)
        cfg = json.loads(src.with_suffix(".config.json").read_text(encoding="utf-8"))
        with safe_open(str(src), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            hot_ids = sf.get_tensor("frspec_head.hot_vocab_ids") if "frspec_head.hot_vocab_ids" in keys else None
            mod = cls(
                target_hidden_size=int(cfg["target_hidden_size"]),
                d_draft=int(cfg["d_draft"]),
                num_layers=int(cfg["num_layers"]),
                num_heads=int(cfg["num_heads"]),
                num_kv_heads=int(cfg["num_kv_heads"]),
                intermediate_size=int(cfg["intermediate_size"]),
                max_block_size=int(cfg["max_block_size"]),
                markov_rank=int(cfg["markov_rank"]),
                full_vocab_size=int(cfg["full_vocab_size"]),
                hot_vocab_ids=hot_ids,
                hot_vocab_size=int(cfg["hot_vocab_size"]),
                logit_softcap=float(cfg["logit_softcap"]),
                rope_theta=float(cfg.get("rope_theta", 10000.0)),
                rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
                share_lm_head_weight=share_lm_head_weight,
            ).to(device=device)
            sd = mod.state_dict()
            with torch.no_grad():
                for k in keys:
                    if k in sd:
                        sd[k].copy_(sf.get_tensor(k).to(device=sd[k].device, dtype=sd[k].dtype))
        if share_lm_head_weight is not None:
            mod.frspec_head.bind_lm_head_weight(share_lm_head_weight)
        return mod


# ---------------------------------------------------------------------------
# 7. TriCacheDFlashCoordinator (Atomic Tri-Cache SpecDecode Engine)
# ---------------------------------------------------------------------------


class TriCacheDFlashCoordinator:
    """Coordinates `main_cache` (30L) + `_gemma41_pass2_cache` (12L) + append-only `dflash_cache` (5L).

    Guarantees at every round entry and exit:
        `L_main(0..29) == L_pass2(12..23) == L_dflash(0..4)`
    with zero rollback on `dflash_cache`, optional mid-loop early-reject gate at `L23 Pass-1`,
    and seamless zero-re-prefill `s1` `<think>` continuation.
    """

    def __init__(
        self,
        model: nn.Module,
        ctrl: TweakedGemma4MiddleLoopController,
        drafter: DFlashDSparkLoopModel,
        *,
        speculator: LatentDeltaSpeculator | None = None,
        early_reject_threshold: float | None = None,
        block_size: int = 16,
        surv_threshold: float = 0.38,
    ) -> None:
        self.model = model
        self.lm = getattr(getattr(model, "model", model), "language_model", None) or model
        self.lm_head = getattr(model, "lm_head")
        self.ctrl = ctrl
        self.drafter = drafter
        self.speculator = speculator
        self.early_reject_threshold = early_reject_threshold
        self.block_size = int(block_size)
        self.surv_threshold = float(surv_threshold)
        self.early_reject_triggers: int = 0

    def assert_tri_cache_invariant(
        self,
        main_cache: Any,
        dflash_cache: DFlashContextCache,
    ) -> int:
        t_len = DualLoopCacheManager.assert_sync_invariant(
            main_cache, self.ctrl.loop_start, self.ctrl.loop_end
        )
        d_len = int(dflash_cache.get_seq_length(0))
        if d_len != t_len:
            raise AssertionError(
                f"Tri-cache desync: main/pass2 length {t_len} != dflash_cache length {d_len}"
            )
        return t_len

    @torch.no_grad()
    def forward_42l_with_5taps(
        self,
        input_ids: torch.Tensor,
        *,
        main_cache: Any,
        attention_mask: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run full 42-layer target forward while capturing the 5 loop-aware feature taps."""
        prev_flag = bool(self.ctrl.capture_5taps)
        self.ctrl.capture_5taps = True
        self.ctrl.last_5taps = None
        try:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=main_cache,
                use_cache=True,
            )
            taps = self.ctrl.last_5taps
            if taps is None:
                raise RuntimeError("Controller failed to capture 5-tap features during 42L forward.")
            f_loop_ctx = LoopAwareFeatureFuser.pack_5taps(taps)
        finally:
            self.ctrl.capture_5taps = prev_flag
        return out.logits.float(), f_loop_ctx

    @torch.no_grad()
    def _verify_with_mid_loop_early_reject(
        self,
        cand_ids: torch.Tensor,
        *,
        main_cache: Any,
        base_len_T: int,
        snap_main: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Optional mid-loop early-reject gate at `L23 Pass-1`: truncates doomed suffixes before Pass-2."""
        from transformers.models.gemma4 import modeling_gemma4 as mg

        assert self.speculator is not None and self.early_reject_threshold is not None
        lm = self.lm
        l_start = int(self.ctrl.loop_start)
        l_end = int(self.ctrl.loop_end)
        n_total = int(lm.config.num_hidden_layers)
        m = int(cand_ids.shape[1])
        dev = cand_ids.device

        inputs_embeds = lm.embed_tokens(cand_ids)
        per_layer_inputs = None
        if getattr(lm, "hidden_size_per_layer_input", 0):
            per_layer_inputs = lm.get_per_layer_inputs(cand_ids, inputs_embeds)
            per_layer_inputs = lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

        from .middle_layer_loop import _build_cached_block_causal_mask

        pos_ids = (torch.arange(m, device=dev, dtype=torch.long) + int(base_len_T)).unsqueeze(0)
        sw_cfg = getattr(lm.config, "sliding_window", None)
        masks = {
            "full_attention": _build_cached_block_causal_mask(
                pos_ids,
                past_seen_tokens=int(base_len_T),
                q_len=m,
                sliding_window=None,
                dtype=inputs_embeds.dtype,
            ),
            "sliding_attention": _build_cached_block_causal_mask(
                pos_ids,
                past_seen_tokens=int(base_len_T),
                q_len=m,
                sliding_window=int(sw_cfg) if sw_cfg is not None else None,
                dtype=inputs_embeds.dtype,
            ),
        }
        pos_emb = {lt: lm.rotary_emb(inputs_embeds, pos_ids, lt) for lt in lm.unique_layer_types}
        shared_kv = mg.KVSharingDict()

        tap_l5_idx = min(5, max(0, l_start - 1)) if l_start > 0 else 0
        h = inputs_embeds
        h_l5 = h
        for i in range(0, l_start):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h = lm.layers[i](
                h,
                pli,
                shared_kv_states=shared_kv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                cache=main_cache,
            )
            if i == tap_l5_idx:
                h_l5 = h
        h_entry = h

        h_pass1 = h_entry
        for i in range(l_start, l_end + 1):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h_pass1 = lm.layers[i](
                h_pass1,
                pli,
                shared_kv_states=shared_kv,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                cache=main_cache,
            )

        # Evaluate early-reject gate on prefix slots `0 .. min(3, m - 2)`
        _delta_p, risk_scores = self.speculator(h_entry, h_pass1, pass_idx=2)
        eff_m = m
        check_upto = min(4, m - 1)
        for k0 in range(check_upto):
            if float(risk_scores[0, k0].item()) >= float(self.early_reject_threshold):
                eff_m = k0 + 1
                self.early_reject_triggers += 1
                break

        if eff_m < m:
            DualLoopCacheManager.crop_layer_range(
                main_cache, range(0, l_end + 1), base_len_T + eff_m, base_len_T + m, snap_main
            )
            h_l5 = h_l5[:, :eff_m, :]
            h_entry = h_entry[:, :eff_m, :]
            h_pass1 = h_pass1[:, :eff_m, :]
            if per_layer_inputs is not None:
                per_layer_inputs = per_layer_inputs[:, :eff_m, :, :]

        # Complete Pass 2 (`L{l_start}..L{l_end}`) & post-loop (`L{l_end+1}..L{n_total-1}`) cleanly via 18L verifier
        # Note: `main_cache[l_end+1..n_total-1]` is STILL at `base_len_T`, so pass `post_loop_sliding_snap=None`
        # and avoid cropping `l_end+1..` by running them directly from `base_len_T`.
        from .middle_layer_loop import _sync_or_create_pass2_cache
        from .speculative_middle_loop import _LoopMaskProxyCache

        pass2_cache = getattr(main_cache, "_gemma41_pass2_cache", None) or _sync_or_create_pass2_cache(
            main_cache, lm.config, loop_start=l_start, loop_end=l_end
        )
        pos_eff = (torch.arange(eff_m, device=dev, dtype=torch.long) + int(base_len_T)).unsqueeze(0)
        masks_eff = {
            "full_attention": _build_cached_block_causal_mask(
                pos_eff,
                past_seen_tokens=int(base_len_T),
                q_len=eff_m,
                sliding_window=None,
                dtype=h_entry.dtype,
            ),
            "sliding_attention": _build_cached_block_causal_mask(
                pos_eff,
                past_seen_tokens=int(base_len_T),
                q_len=eff_m,
                sliding_window=int(sw_cfg) if sw_cfg is not None else None,
                dtype=h_entry.dtype,
            ),
        }
        pos_emb_eff = {lt: lm.rotary_emb(h_entry, pos_eff, lt) for lt in lm.unique_layer_types}

        h_p2 = self.ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
        shared_kv_p2 = mg.KVSharingDict()
        with self.ctrl.pass2_router_context():
            for i in range(l_start, l_end + 1):
                pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                lt = lm.config.layer_types[i]
                h_p2 = lm.layers[i](
                    h_p2,
                    pli,
                    shared_kv_states=shared_kv_p2,
                    position_embeddings=pos_emb_eff[lt],
                    attention_mask=masks_eff[lt],
                    position_ids=pos_eff,
                    cache=pass2_cache,
                )

        h_cur = self.ctrl.adapter.merge_pass2_output(h_pass1, h_p2)
        shared_kv_post = mg.KVSharingDict()
        for i in range(l_end + 1, n_total):
            pli = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
            lt = lm.config.layer_types[i]
            h_cur = lm.layers[i](
                h_cur,
                pli,
                shared_kv_states=shared_kv_post,
                position_embeddings=pos_emb_eff[lt],
                attention_mask=masks_eff[lt],
                position_ids=pos_eff,
                cache=main_cache,
            )

        f_loop_ctx = LoopAwareFeatureFuser.pack_5taps(
            {
                "h_L5": h_l5,
                "h_entry": h_entry,
                "h_pass1": h_pass1,
                "h_loop_delta": h_p2 - h_pass1,
                "h_final": h_cur,
            }
        )
        logits = apply_gemma4_softcap(self.lm_head(lm.norm(h_cur)), lm.config)
        return logits, f_loop_ctx, eff_m

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: Any = None,
        main_cache: Any = None,
        dflash_cache: DFlashContextCache | None = None,
    ) -> tuple[torch.Tensor, Any, DFlashContextCache]:
        """Run 42L prompt prefill and atomically initialize all three synchronized caches."""
        from transformers.cache_utils import DynamicCache

        if main_cache is None:
            main_cache = DynamicCache(config=self.lm.config)
        if dflash_cache is None:
            dflash_cache = self.drafter.create_context_cache()

        start_pos = int(dflash_cache.get_seq_length(0))
        logits, f_loop_ctx = self.forward_42l_with_5taps(
            input_ids, main_cache=main_cache, attention_mask=attention_mask
        )
        self.drafter.commit_verified_target_features(
            f_loop_ctx, start_pos=start_pos, dflash_cache=dflash_cache
        )
        self.assert_tri_cache_invariant(main_cache, dflash_cache)
        return logits, main_cache, dflash_cache

    @torch.no_grad()
    def continue_with_suffix(
        self,
        suffix_ids: torch.Tensor,
        *,
        main_cache: Any,
        dflash_cache: DFlashContextCache,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Seamless zero-re-prefill `s1` `<think>` continuation appending `suffix_ids` across all 3 caches."""
        base_T = self.assert_tri_cache_invariant(main_cache, dflash_cache)
        logits, f_loop_ctx = self.forward_42l_with_5taps(suffix_ids, main_cache=main_cache)
        self.drafter.commit_verified_target_features(
            f_loop_ctx, start_pos=base_T, dflash_cache=dflash_cache
        )
        new_T = self.assert_tri_cache_invariant(main_cache, dflash_cache)
        assert new_T == base_T + int(suffix_ids.shape[1])

        last_logits = logits[:, -1, :]
        if temperature <= 0.0:
            next_anchor = last_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = logits_to_filtered_probs(last_logits, temperature=temperature, top_p=top_p)
            next_anchor = torch.multinomial(probs, num_samples=1, generator=generator)
        return logits, next_anchor

    @torch.no_grad()
    def step_block(
        self,
        anchor_id: torch.Tensor,
        main_cache: Any,
        dflash_cache: DFlashContextCache,
        *,
        block_size: int | None = None,
        surv_threshold: float | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        override_draft_ids: torch.Tensor | None = None,
        override_draft_probs_hot: torch.Tensor | None = None,
        override_surv_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute one `DFlash-DSpark` draft + 42L verify + atomic tri-cache commit step."""
        l_start = int(self.ctrl.loop_start)
        l_end = int(self.ctrl.loop_end)
        n_total = int(self.lm.config.num_hidden_layers)
        sw = int(getattr(self.lm.config, "sliding_window", 1024) or 1024)
        blk = int(block_size if block_size is not None else self.block_size)
        s_thr = float(surv_threshold if surv_threshold is not None else self.surv_threshold)

        base_T = self.assert_tri_cache_invariant(main_cache, dflash_cache)

        # 1. Parallel block drafting (`dflash_cache` is strictly READ-ONLY!)
        if override_draft_ids is not None:
            draft_ids = override_draft_ids
            m_ov = int(draft_ids.shape[1])
            if override_draft_probs_hot is not None:
                draft_probs_hot = override_draft_probs_hot
            else:
                v_hot = self.drafter.frspec_head.hot_vocab_size
                draft_probs_hot = torch.full(
                    (1, m_ov, v_hot), 1.0 / max(1, v_hot), device=draft_ids.device, dtype=torch.float32
                )
            surv_probs = (
                override_surv_probs
                if override_surv_probs is not None
                else torch.ones((1, m_ov), device=draft_ids.device, dtype=torch.float32)
            )
            b_eff = m_ov
        else:
            draft_ids, draft_probs_hot, surv_probs = self.drafter.draft_block_parallel(
                anchor_id,
                embed_tokens=self.lm.embed_tokens,
                dflash_cache=dflash_cache,
                start_pos=base_T,
                block_size=blk,
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            b_eff = DSparkMarkovConfidenceHead.compute_effective_block_len(surv_probs, s_thr)

        assert dflash_cache.get_seq_length(0) == base_T, "dflash_cache must remain read-only during drafting!"
        cand_ids = torch.cat([anchor_id, draft_ids[:, :b_eff]], dim=1)  # [1, 1 + b_eff]

        # 2. Sliding-window eviction snapshots for rollback safety
        p2_cache = getattr(main_cache, "_gemma41_pass2_cache")
        snap_main = DualLoopCacheManager.snapshot_sliding_eviction(
            main_cache, range(n_total), base_T, 1 + b_eff, sw=sw
        )
        snap_p2 = DualLoopCacheManager.snapshot_sliding_eviction(
            p2_cache, range(l_start, l_end + 1), base_T, 1 + b_eff, sw=sw
        )

        # 3. 42-layer verification + 5-tap loop-feature extraction (with optional L23 Pass-1 early reject)
        if (
            self.speculator is not None
            and self.early_reject_threshold is not None
            and cand_ids.shape[1] >= 4
        ):
            target_logits, f_loop_ctx, eff_cand_len = self._verify_with_mid_loop_early_reject(
                cand_ids, main_cache=main_cache, base_len_T=base_T, snap_main=snap_main
            )
            eff_b = eff_cand_len - 1
        else:
            target_logits, f_loop_ctx = self.forward_42l_with_5taps(cand_ids, main_cache=main_cache)
            eff_b = b_eff

        # 4. Proposition-2 lossless block rejection sampling
        k_acc, next_anchor = leviathan_block_rejection_sample(
            draft_ids[:, :eff_b],
            draft_probs_hot[:, :eff_b],
            target_logits,
            self.drafter.frspec_head.hot_vocab_ids,
            temperature=temperature,
            top_p=top_p,
            generator=generator,
        )
        new_T = base_T + k_acc + 1

        # 5. Atomic Tri-Cache sync: crop rejected tail on main & pass2; append-only exact prefix on dflash_cache!
        if k_acc < eff_b:
            DualLoopCacheManager.crop_layer_range(
                main_cache, range(n_total), new_T, base_T + 1 + eff_b, snap_main
            )
            DualLoopCacheManager.crop_layer_range(
                p2_cache, range(l_start, l_end + 1), new_T, base_T + 1 + eff_b, snap_p2
            )
        self.drafter.commit_verified_target_features(
            f_loop_ctx[:, : k_acc + 1, :], start_pos=base_T, dflash_cache=dflash_cache
        )

        assert self.assert_tri_cache_invariant(main_cache, dflash_cache) == new_T
        accepted_seq = torch.cat([cand_ids[:, 1 : k_acc + 1], next_anchor], dim=1)  # k_acc + 1 new tokens
        return accepted_seq, next_anchor, {
            "drafted": eff_b,
            "accepted_drafts": k_acc,
            "emitted": int(accepted_seq.shape[1]),
            "cache_len": new_T,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        block_size: int | None = None,
        surv_threshold: float | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        generator: torch.Generator | None = None,
        main_cache: Any = None,
        dflash_cache: DFlashContextCache | None = None,
    ) -> tuple[torch.Tensor, Any, DFlashContextCache, dict[str, Any]]:
        """Full lossless autoregressive block generation via `TriCacheDFlashCoordinator`."""
        if input_ids.shape[0] != 1:
            raise ValueError("TriCacheDFlashCoordinator.generate currently supports batch_size=1")

        prefill_logits, main_cache, dflash_cache = self.prefill(
            input_ids, main_cache=main_cache, dflash_cache=dflash_cache
        )
        first_logits = prefill_logits[:, -1, :]
        if temperature <= 0.0:
            first_tok = first_logits.argmax(dim=-1, keepdim=True)
        else:
            p0 = logits_to_filtered_probs(first_logits, temperature=temperature, top_p=top_p)
            first_tok = torch.multinomial(p0, num_samples=1, generator=generator)

        generated = [first_tok]
        emitted_total = 1
        anchor = first_tok
        rounds = 0
        total_drafted = 0
        total_accepted = 0

        if eos_token_id is not None and int(first_tok[0, 0].item()) == int(eos_token_id):
            return torch.cat([input_ids, first_tok], dim=1), main_cache, dflash_cache, {
                "rounds": 0,
                "emitted": 1,
                "mean_accepted_drafts": 0.0,
            }

        blk_cfg = int(block_size if block_size is not None else self.block_size)
        while emitted_total < int(max_new_tokens):
            rem = int(max_new_tokens) - emitted_total
            step_blk = min(blk_cfg, max(2, rem + 1))
            acc_seq, anchor, stats = self.step_block(
                anchor,
                main_cache,
                dflash_cache,
                block_size=step_blk,
                surv_threshold=surv_threshold,
                temperature=temperature,
                top_p=top_p,
                generator=generator,
            )
            rounds += 1
            total_drafted += int(stats["drafted"])
            total_accepted += int(stats["accepted_drafts"])

            if acc_seq.shape[1] > rem:
                acc_seq = acc_seq[:, :rem]
            generated.append(acc_seq)
            emitted_total += int(acc_seq.shape[1])

            if eos_token_id is not None and bool((acc_seq == int(eos_token_id)).any().item()):
                full_gen = torch.cat(generated, dim=1)
                eos_pos = int(torch.nonzero(full_gen[0] == int(eos_token_id), as_tuple=False)[0, 0].item())
                full_gen = full_gen[:, : eos_pos + 1]
                return torch.cat([input_ids, full_gen], dim=1), main_cache, dflash_cache, {
                    "rounds": rounds,
                    "emitted": int(full_gen.shape[1]),
                    "mean_accepted_drafts": total_accepted / max(1, rounds),
                    "accept_rate": total_accepted / max(1, total_drafted),
                }

        full_gen = torch.cat(generated, dim=1)[:, : int(max_new_tokens)]
        return torch.cat([input_ids, full_gen], dim=1), main_cache, dflash_cache, {
            "rounds": rounds,
            "emitted": int(full_gen.shape[1]),
            "mean_accepted_drafts": total_accepted / max(1, rounds),
            "accept_rate": total_accepted / max(1, total_drafted),
        }
