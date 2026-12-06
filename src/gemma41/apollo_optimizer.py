"""Gemma-4 MoE-Aware APOLLO + COAT Dynamic-Range FP8 Moment Optimizer & Gradient Accumulator.

Ported and specialized from `Spark-X2.6-VL/colab/final/optimizer.py`:
- Protects all Gemma-4 sensitive parameters in exact FP32-master AdamW:
  - `router.proj.weight` (`[128, 2816]`), `router.per_expert_scale` (`[128]`), `router.scale` (`[2816]`)
  - `layer_scalar`, `q_norm`, `k_norm`, and all 7 layernorms per decoder block
  - `embed_vision.embedding_projection` and 1D biases/scales
- Applies Rank-64 channelwise APOLLO with COAT dynamic-range-expanded FP8 moments and
  unbiased IEEE-754 stochastic rounding (`FP32 -> BF16`) across all large 2D projections
  (`self_attn.{q,k,v,o}_proj`, shared `mlp.{gate,up,down}_proj`, `experts.*.{gate,up,down}_proj`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

import torch
from torch import nn

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
FP8_MIN_NORMAL = 2.0**-6
FP8_DYNAMIC_RANGE = FP8_MAX / FP8_MIN_NORMAL


@dataclass
class StepDiagnostics:
    applied: bool
    finite: bool
    grad_norm: float
    clip_coef: float
    step: int


try:
    import triton
    import triton.language as tl

    _HAS_TRITON_APOLLO = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON_APOLLO = False


if _HAS_TRITON_APOLLO:

    @triton.jit
    def _coat_dr_encode_kernel(
        x_ptr,
        q_ptr,
        amax_ptr,
        exp_ptr,
        numel,
        num_groups,
        log2_dr,
        min_exp,
        max_exp,
        SIGNED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_offs < num_groups
        c_offs = tl.arange(0, GROUP_SIZE)
        elem_offs = g_offs[:, None].to(tl.int64) * GROUP_SIZE + c_offs[None, :]
        e_mask = g_mask[:, None] & (elem_offs < numel)

        vals = tl.load(x_ptr + elem_offs, mask=e_mask, other=0.0).to(tl.float32)
        abs_g = tl.abs(vals)
        amax = tl.max(abs_g, axis=1)
        nz = tl.where(abs_g > 0.0, abs_g, float("inf"))
        amin = tl.min(nz, axis=1)
        has_span = (amax > 0.0) & (amin < 1e37) & (amax > amin * 1.01)

        ratio = tl.where(has_span, tl.maximum(amax / tl.maximum(amin, 1e-30), 1.01), 28672.0)
        exp_v = tl.clamp(log2_dr / tl.math.log2(ratio), min_exp, max_exp)
        exp_v = tl.where(has_span, exp_v, 1.0)
        exp_bf = exp_v.to(tl.bfloat16)
        exp_use = exp_bf.to(tl.float32)[:, None]

        safe_amax = tl.where(amax > 0.0, amax, 1.0)[:, None]
        unit = tl.clamp(abs_g / safe_amax, 0.0, 1.0)
        expanded = tl.where(abs_g > 0.0, tl.math.exp2(exp_use * tl.math.log2(unit + 1e-38)) * 448.0, 0.0)
        if SIGNED:
            expanded = tl.where(vals < 0.0, -expanded, expanded)
            q_out = tl.clamp(expanded, -448.0, 448.0).to(tl.float8e4nv)
        else:
            q_out = tl.clamp(expanded, 0.0, 448.0).to(tl.float8e4nv)

        tl.store(q_ptr + elem_offs, q_out, mask=g_mask[:, None])
        tl.store(amax_ptr + g_offs, amax, mask=g_mask)
        tl.store(exp_ptr + g_offs, exp_bf, mask=g_mask)

    @triton.jit
    def _coat_dr_decode_kernel(
        q_ptr,
        amax_ptr,
        exp_ptr,
        out_ptr,
        numel,
        num_groups,
        SIGNED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_offs < num_groups
        c_offs = tl.arange(0, GROUP_SIZE)
        elem_offs = g_offs[:, None].to(tl.int64) * GROUP_SIZE + c_offs[None, :]
        e_mask = g_mask[:, None] & (elem_offs < numel)

        qf = tl.load(q_ptr + elem_offs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.load(amax_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
        exp_v = tl.load(exp_ptr + g_offs, mask=g_mask, other=1.0).to(tl.float32)[:, None]
        inv_exp = 1.0 / tl.maximum(exp_v, 1e-6)
        mag = tl.clamp(tl.abs(qf) * (1.0 / 448.0), 0.0, 1.0)
        restored = amax * tl.where(mag > 0.0, tl.math.exp2(inv_exp * tl.math.log2(tl.maximum(mag, 1e-38))), 0.0)
        if SIGNED:
            restored = tl.where(qf < 0.0, -restored, restored)
        tl.store(out_ptr + elem_offs, restored, mask=e_mask)


class CoatDynamicRangeFP8Codec:
    """COAT per-group power-law dynamic-range-expanded FP8 codec for APOLLO moments."""

    def __init__(self, group_size: int = 128, min_exp: float = 0.25, max_exp: float = 4.0):
        self.group_size = int(group_size)
        self.min_exp = float(min_exp)
        self.max_exp = float(max_exp)

    def encode(self, tensor: torch.Tensor, *, signed: bool = True) -> dict[str, Any]:
        orig_shape = tuple(tensor.shape)
        numel = tensor.numel()
        pad = (-numel) % self.group_size
        num_groups = (numel + pad) // self.group_size

        if (
            _HAS_TRITON_APOLLO
            and tensor.is_cuda
            and num_groups > 0
            and (self.group_size & (self.group_size - 1) == 0)
            and torch.cuda.get_device_capability(tensor.device) >= (8, 9)
        ):
            xc = tensor.detach().contiguous()
            q = torch.empty((num_groups, self.group_size), dtype=FP8_DTYPE, device=xc.device)
            amax_out = torch.empty((num_groups,), dtype=torch.float32, device=xc.device)
            exp_out = torch.empty((num_groups,), dtype=torch.bfloat16, device=xc.device)
            g_cta = 32
            _coat_dr_encode_kernel[(triton.cdiv(num_groups, g_cta),)](
                xc,
                q,
                amax_out,
                exp_out,
                numel,
                num_groups,
                float(math.log2(FP8_DYNAMIC_RANGE)),
                float(self.min_exp),
                float(self.max_exp),
                SIGNED=bool(signed),
                GROUP_SIZE=self.group_size,
                GROUPS_PER_CTA=g_cta,
                num_warps=4,
            )
            return {
                "__coat_fp8__": True,
                "q": q,
                "amax": amax_out,
                "exp": exp_out,
                "shape": orig_shape,
                "numel": numel,
                "signed": signed,
            }

        x = tensor.detach().float()
        flat = x.reshape(-1)
        if pad:
            flat = torch.nn.functional.pad(flat, (0, pad))
        groups = flat.reshape(-1, self.group_size)
        abs_g = groups.abs()
        amax = abs_g.amax(dim=-1, keepdim=True)

        nonzero = torch.where(abs_g > 0, abs_g, torch.full_like(abs_g, float("inf")))
        amin = nonzero.amin(dim=-1, keepdim=True)
        has_span = (amax > 0) & torch.isfinite(amin) & (amax > amin * 1.01)

        ratio = torch.where(has_span, (amax / amin.clamp_min(1e-30)).clamp_min(1.01), torch.full_like(amax, FP8_DYNAMIC_RANGE))
        exp = (math.log(FP8_DYNAMIC_RANGE) / torch.log(ratio)).clamp(self.min_exp, self.max_exp)
        exp = torch.where(has_span, exp, torch.ones_like(exp))

        safe_amax = torch.where(amax > 0, amax, torch.ones_like(amax))
        unit = (abs_g / safe_amax).clamp(0.0, 1.0)
        expanded = torch.where(abs_g > 0, torch.pow(unit + 1e-38, exp) * FP8_MAX, torch.zeros_like(abs_g))
        if signed:
            expanded = expanded * torch.sign(groups)

        q = expanded.clamp(-FP8_MAX if signed else 0.0, FP8_MAX).to(FP8_DTYPE)
        return {
            "__coat_fp8__": True,
            "q": q,
            "amax": amax.squeeze(-1),
            "exp": exp.squeeze(-1).to(torch.bfloat16),
            "shape": orig_shape,
            "numel": numel,
            "signed": signed,
        }

    @staticmethod
    def decode(state_obj: dict[str, Any], *, device: torch.device | None = None) -> torch.Tensor:
        q = state_obj["q"]
        if device is not None and q.device != device:
            q = q.to(device)
        numel = int(state_obj["numel"])
        num_groups, group_size = q.shape
        if (
            _HAS_TRITON_APOLLO
            and q.is_cuda
            and num_groups > 0
            and (group_size & (group_size - 1) == 0)
            and torch.cuda.get_device_capability(q.device) >= (8, 9)
        ):
            amax_g = state_obj["amax"]
            exp_g = state_obj["exp"]
            if amax_g.device != q.device:
                amax_g = amax_g.to(device=q.device, non_blocking=True)
            if exp_g.device != q.device:
                exp_g = exp_g.to(device=q.device, non_blocking=True)
            out_flat = torch.empty((numel,), dtype=torch.float32, device=q.device)
            g_cta = 32
            _coat_dr_decode_kernel[(triton.cdiv(num_groups, g_cta),)](
                q.contiguous(),
                amax_g.contiguous(),
                exp_g.contiguous(),
                out_flat,
                numel,
                num_groups,
                SIGNED=bool(state_obj["signed"]),
                GROUP_SIZE=group_size,
                GROUPS_PER_CTA=g_cta,
                num_warps=4,
            )
            return out_flat.reshape(state_obj["shape"])

        qf = q.float()
        amax = state_obj["amax"].to(device=qf.device, dtype=torch.float32).unsqueeze(-1)
        exp = state_obj["exp"].to(device=qf.device, dtype=torch.float32).unsqueeze(-1)
        inv_exp = 1.0 / exp.clamp_min(1e-6)
        mag = (qf.abs() / FP8_MAX).clamp(0.0, 1.0)
        restored = amax * torch.where(mag > 0, torch.pow(mag, inv_exp), torch.zeros_like(mag))
        if state_obj["signed"]:
            restored = restored * torch.sign(qf)
        return restored.reshape(-1)[:numel].reshape(state_obj["shape"])

    def encode_zero(self, shape: tuple[int, ...], *, signed: bool = True) -> dict[str, Any]:
        """O(1) bit-exact zero-initialized COAT FP8 moment dict (zero CPU FP8 compute)."""
        numel = 1
        for d in shape:
            numel *= int(d)
        pad = (-numel) % self.group_size
        num_groups = (numel + pad) // self.group_size
        return {
            "__coat_fp8__": True,
            "q": torch.zeros((num_groups, self.group_size), dtype=FP8_DTYPE),
            "amax": torch.zeros((num_groups,), dtype=torch.float32),
            "exp": torch.ones((num_groups,), dtype=torch.bfloat16),
            "shape": tuple(int(d) for d in shape),
            "numel": int(numel),
            "signed": bool(signed),
        }

    def encode_batch_to_cpu(
        self,
        tensor_3d: torch.Tensor,
        *,
        signed: bool = True,
    ) -> list[dict[str, Any]]:
        """Single-launch GPU Triton COAT FP8 encode for `[S, ...]` -> compact CPU state dicts (>100x faster!)."""
        s_cnt = int(tensor_3d.shape[0])
        per_shape = tuple(int(d) for d in tensor_3d.shape[1:])
        per_numel = 1
        for d in per_shape:
            per_numel *= d
        if s_cnt == 0:
            return []
        if per_numel % self.group_size == 0 and tensor_3d.is_cuda:
            per_groups = per_numel // self.group_size
            enc = self.encode(tensor_3d.contiguous(), signed=signed)
            q_cpu = enc["q"].reshape(s_cnt, per_groups, self.group_size).to("cpu")
            amax_cpu = enc["amax"].reshape(s_cnt, per_groups).to("cpu")
            exp_cpu = enc["exp"].reshape(s_cnt, per_groups).to("cpu")
            return [
                {
                    "__coat_fp8__": True,
                    "q": q_cpu[i].clone(),
                    "amax": amax_cpu[i].clone(),
                    "exp": exp_cpu[i].clone(),
                    "shape": per_shape,
                    "numel": per_numel,
                    "signed": bool(signed),
                }
                for i in range(s_cnt)
            ]
        t_cpu = tensor_3d.detach().to("cpu")
        return [self.encode(t_cpu[i], signed=signed) for i in range(s_cnt)]

    @classmethod
    def decode_batch(
        cls,
        state_objs: list[dict[str, Any]],
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Single batched H2D + single GPU Triton COAT FP8 decode for homogeneous `[S, ...]` moment dicts."""
        s_cnt = len(state_objs)
        assert s_cnt > 0
        s0 = state_objs[0]
        per_shape = tuple(s0["shape"])
        per_numel = int(s0["numel"])
        signed = bool(s0["signed"])
        per_groups, group_size = s0["q"].shape
        can_batch = (
            per_numel == per_groups * group_size
            and all(
                s["q"].shape == (per_groups, group_size)
                and int(s["numel"]) == per_numel
                and bool(s["signed"]) == signed
                for s in state_objs
            )
        )
        if can_batch:
            q_cat = torch.cat([s["q"] for s in state_objs], dim=0)
            amax_cat = torch.cat([s["amax"] for s in state_objs], dim=0)
            exp_cat = torch.cat([s["exp"] for s in state_objs], dim=0)
            if device is not None:
                q_cat = q_cat.to(device=device, non_blocking=True)
                amax_cat = amax_cat.to(device=device, non_blocking=True)
                exp_cat = exp_cat.to(device=device, non_blocking=True)
            merged = {
                "__coat_fp8__": True,
                "q": q_cat,
                "amax": amax_cat,
                "exp": exp_cat,
                "shape": (s_cnt, *per_shape),
                "numel": s_cnt * per_numel,
                "signed": signed,
            }
            return cls.decode(merged, device=device)
        return torch.stack([cls.decode(s, device=device) for s in state_objs], dim=0)

    @staticmethod
    def storage_bytes(state_obj: dict[str, Any]) -> int:
        return (
            state_obj["q"].numel() * state_obj["q"].element_size()
            + state_obj["amax"].numel() * state_obj["amax"].element_size()
            + state_obj["exp"].numel() * state_obj["exp"].element_size()
        )


def stochastic_round_fp32_to_bf16(fp32_tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    if fp32_tensor.dtype != torch.float32:
        fp32_tensor = fp32_tensor.float()
    raw = fp32_tensor.contiguous().view(torch.int32)
    sign = raw & -0x80000000
    abs_bits = raw & 0x7FFFFFFF
    finite_mask = abs_bits < 0x7F800000
    noise = torch.randint(0, 1 << 16, size=raw.shape, generator=generator, device=raw.device, dtype=torch.int32)
    rounded_abs = torch.where(finite_mask, (abs_bits + noise) & ~0xFFFF, abs_bits)
    return (sign | rounded_abs).view(torch.float32).to(torch.bfloat16)


def _make_projection_matrix(
    rank: int,
    proj_dim: int,
    *,
    seed: int,
    refresh_epoch: int,
    param_slot: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    mixed_seed = (
        (int(seed) * 0x9E3779B97F4A7C15)
        ^ (int(param_slot + 1) * 0xBF58476D1CE4E5B9)
        ^ (int(refresh_epoch) * 0x94D049BB133111EB)
    ) & ((1 << 63) - 1)
    gen.manual_seed(mixed_seed)
    mat = torch.randn((rank, proj_dim), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(rank))
    return mat.to(device=device, dtype=torch.float32)


GEMMA4_SENSITIVE_EXACT_ADAMW_TOKENS: tuple[str, ...] = (
    "norm",
    "layernorm",
    "rmsnorm",
    "q_norm",
    "k_norm",
    "router",
    "layer_scalar",
    "per_expert_scale",
    "embed_vision",
    "bias",
    "scale",
)


def is_high_precision_gemma4_param(
    name: str,
    param: nn.Parameter,
    *,
    min_apollo_dim: int = 256,
    allow_embeddings_in_apollo: bool = True,
) -> bool:
    if param.ndim != 2 or min(param.shape) < min_apollo_dim:
        return True
    lower = name.lower()
    if any(tok in lower for tok in GEMMA4_SENSITIVE_EXACT_ADAMW_TOKENS):
        return True
    if not allow_embeddings_in_apollo and ("embed_tokens" in lower or "lm_head" in lower):
        return True
    return False


def _extract_text_layer_index(param_name: str) -> int | None:
    lower = param_name.lower()
    if "vision_tower" in lower or "embed_vision" in lower or "audio_tower" in lower:
        return None
    parts = lower.split(".")
    for idx, tok in enumerate(parts[:-1]):
        if tok == "layers" and parts[idx + 1].isdigit():
            return int(parts[idx + 1])
    return None


def build_gemma4_apollo_param_groups(
    named_params: Iterable[tuple[str, nn.Parameter]],
    *,
    backbone_lr: float = 1.0e-5,
    router_lr: float = 3.0e-6,
    vision_lr: float = 4.0e-6,
    loop_adapter_lr: float = 1.5e-3,
    weight_decay: float = 0.01,
    rank: int = 64,
    min_apollo_dim: int = 256,
    moment_codec: str = "coat_fp8",
    update_proj_gap: int = 200,
    freeze_text_layers_below: int = 0,
    freeze_embeddings: bool = False,
    mid_layer_cutoff: int = 14,
    mid_lr_mult: float = 1.0,
    deep_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    names_map: dict[tuple[str, float, float], list[str]] = {}
    seen: set[int] = set()

    for name, p in named_params:
        if id(p) in seen:
            continue
        lower = name.lower()
        if freeze_embeddings and ("embed_tokens" in lower or "lm_head" in lower):
            p.requires_grad_(False)
            continue
        l_idx = _extract_text_layer_index(name)
        if l_idx is not None and l_idx < int(freeze_text_layers_below):
            p.requires_grad_(False)
            continue
        if not p.requires_grad:
            continue
        seen.add(id(p))
        is_loop_adapter = "middle_loop_adapter" in lower
        is_router = "router" in lower
        is_vision = "vision_tower" in lower or "embed_vision" in lower
        if is_loop_adapter:
            if "alpha_gate" in lower:
                lr = float(loop_adapter_lr)
            elif "norm_weight" in lower:
                lr = round(float(loop_adapter_lr) * 0.2, 12)
            else:
                lr = round(float(loop_adapter_lr) * 0.1, 12)
            wd = 0.0
            kind = "adamw"
        else:
            base_lr = router_lr if is_router else (vision_lr if is_vision else backbone_lr)
            if l_idx is not None and not is_vision:
                depth_mult = float(mid_lr_mult) if l_idx < int(mid_layer_cutoff) else float(deep_lr_mult)
                lr = round(base_lr * depth_mult, 12)
            else:
                lr = base_lr
            no_decay = p.ndim < 2 or any(tok in lower for tok in ("norm", "bias", "scalar", "scale", "router"))
            wd = 0.0 if no_decay else weight_decay
            kind = "adamw" if is_high_precision_gemma4_param(name, p, min_apollo_dim=min_apollo_dim) else "apollo"
        key = (kind, lr, wd)
        buckets.setdefault(key, []).append(p)
        names_map.setdefault(key, []).append(name)

    groups: list[dict[str, Any]] = []
    for (kind, lr, wd), params in buckets.items():
        if kind == "apollo":
            groups.append(
                {
                    "params": params,
                    "param_names": names_map[(kind, lr, wd)],
                    "kind": "apollo",
                    "lr": lr,
                    "initial_lr": lr,
                    "weight_decay": wd,
                    "betas": (0.9, 0.999),
                    "eps": 1e-8,
                    "rank": rank,
                    "apollo_scale": 1.0,
                    "update_proj_gap": update_proj_gap,
                    "norm_growth_bound": 1.01,
                    "moment_codec": moment_codec,
                    "stochastic_rounding": True,
                }
            )
        else:
            groups.append(
                {
                    "params": params,
                    "param_names": names_map[(kind, lr, wd)],
                    "kind": "adamw",
                    "lr": lr,
                    "initial_lr": lr,
                    "weight_decay": wd,
                    "betas": (0.9, 0.95),
                    "eps": 1e-8,
                }
            )
    return groups


class ApolloMergedOptimizer(torch.optim.Optimizer):
    """Hybrid Rank-64 APOLLO + Exact FP32-Master AdamW Optimizer."""

    def __init__(
        self,
        params: Iterable[dict[str, Any]] | Iterable[nn.Parameter],
        *,
        lr: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        seed: int = 41026,
        coat_group_size: int = 128,
        chunk_rows: int = 4096,
    ):
        defaults = dict(
            kind="adamw",
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            rank=64,
            apollo_scale=1.0,
            update_proj_gap=200,
            norm_growth_bound=1.01,
            moment_codec="coat_fp8",
            stochastic_rounding=True,
        )
        super().__init__(params, defaults)
        self._param_slots: dict[int, int] = {}
        slot = 0
        for g in self.param_groups:
            g.setdefault("initial_lr", g["lr"])
            for p in g["params"]:
                if id(p) in self._param_slots:
                    raise ValueError("Duplicate parameter in ApolloMergedOptimizer")
                self._param_slots[id(p)] = slot
                slot += 1
        self.base_seed = int(seed)
        self.chunk_rows = int(chunk_rows)
        self.fp8_codec = CoatDynamicRangeFP8Codec(group_size=coat_group_size)
        self._device_rngs: dict[torch.device, torch.Generator] = {}
        self._cached_bases: dict[int, tuple[int, torch.Tensor]] = {}
        self.global_step = 0

    def _rng_for(self, device: torch.device) -> torch.Generator:
        if device not in self._device_rngs:
            g = torch.Generator(device=device)
            g.manual_seed((self.base_seed ^ 0x5A5AA5A5) & ((1 << 63) - 1))
            self._device_rngs[device] = g
        return self._device_rngs[device]

    def _get_or_refresh_basis(
        self, p: nn.Parameter, state: dict[str, Any], group: dict[str, Any], *, step: int, rank: int, proj_dim: int
    ) -> tuple[torch.Tensor, bool]:
        gap = max(1, int(group.get("update_proj_gap", 200)))
        epoch = (step - 1) // gap
        pid = id(p)
        cached = self._cached_bases.get(pid)
        if cached is not None and cached[0] == epoch and cached[1].device == p.device:
            return cached[1], False
        old_basis = cached[1] if cached is not None else None
        new_basis = _make_projection_matrix(
            rank, proj_dim, seed=state["proj_seed"], refresh_epoch=epoch, param_slot=state["param_slot"], device=p.device
        )
        self._cached_bases[pid] = (epoch, new_basis)
        if old_basis is not None and cached is not None and cached[0] != epoch:
            state["_transient_old_basis"] = old_basis.to(device=p.device, dtype=torch.float32)
            return new_basis, True
        return new_basis, False

    @torch.no_grad()
    def step(
        self,
        closure: Any = None,
        *,
        max_grad_norm: float | None = 0.8,
        extra_grad_sq_norm: float = 0.0,
    ) -> StepDiagnostics:
        if closure is not None:
            with torch.enable_grad():
                closure()

        sq_sum = 0.0
        has_nonfinite = False
        extra_sq = float(extra_grad_sq_norm)
        if not math.isfinite(extra_sq) or extra_sq < 0.0:
            has_nonfinite = True
        else:
            sq_sum += extra_sq

        if not has_nonfinite:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    gn = float(torch.linalg.vector_norm(p.grad.detach(), dtype=torch.float32).item())
                    if not math.isfinite(gn):
                        has_nonfinite = True
                        break
                    sq_sum += gn * gn
                if has_nonfinite:
                    break

        if has_nonfinite:
            for group in self.param_groups:
                for p in group["params"]:
                    p.grad = None
            return StepDiagnostics(applied=False, finite=False, grad_norm=float("nan"), clip_coef=0.0, step=self.global_step)

        grad_norm = math.sqrt(sq_sum)
        clip_coef = 1.0
        if max_grad_norm is not None:
            if max_grad_norm <= 0.0:
                clip_coef = 0.0
            elif grad_norm > max_grad_norm:
                clip_coef = max_grad_norm / (grad_norm + 1e-12)

        if clip_coef <= 0.0:
            return StepDiagnostics(applied=False, finite=True, grad_norm=grad_norm, clip_coef=0.0, step=self.global_step)

        self.global_step += 1
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            kind = group.get("kind", "adamw")
            for p in group["params"]:
                if p.grad is None:
                    continue
                if kind == "apollo":
                    self._step_apollo(p, p.grad, self.state[p], group, lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, grad_scale=clip_coef)
                else:
                    self._step_adamw(p, p.grad, self.state[p], lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, grad_scale=clip_coef)

        return StepDiagnostics(applied=True, finite=True, grad_norm=grad_norm, clip_coef=clip_coef, step=self.global_step)

    def _step_adamw(
        self,
        p: nn.Parameter,
        grad: torch.Tensor,
        state: dict[str, Any],
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        grad_scale: float,
    ) -> None:
        if len(state) == 0:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            if p.dtype != torch.float32:
                state["master_fp32"] = p.detach().float().clone()

        state["step"] += 1
        t = int(state["step"])
        g = grad.detach().float() * grad_scale
        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        step_size = lr / bc1
        denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

        master = state.get("master_fp32")
        if master is not None:
            if wd != 0.0:
                master.mul_(1.0 - lr * wd)
            master.addcdiv_(exp_avg, denom, value=-step_size)
            p.copy_(master.to(p.dtype))
        else:
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            p.addcdiv_(exp_avg, denom, value=-step_size)

    def _step_apollo(
        self,
        p: nn.Parameter,
        grad_raw: torch.Tensor,
        state: dict[str, Any],
        group: dict[str, Any],
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        grad_scale: float,
    ) -> None:
        rows, cols = p.shape
        proj_side = "left" if rows >= cols else "right"
        proj_dim = rows if proj_side == "left" else cols
        rank = min(int(group["rank"]), rows, cols)
        moment_shape = (rank, cols) if proj_side == "left" else (rows, rank)
        use_fp8 = group.get("moment_codec", "coat_fp8") == "coat_fp8"

        if len(state) == 0:
            state["step"] = 0
            state["param_slot"] = self._param_slots[id(p)]
            state["proj_seed"] = self.base_seed
            state["prev_scaled_norm"] = None
            zm = torch.zeros(moment_shape, device=p.device, dtype=torch.float32)
            zv = torch.zeros(moment_shape, device=p.device, dtype=torch.float32)
            state["exp_avg"] = self.fp8_codec.encode(zm, signed=True) if use_fp8 else zm
            state["exp_avg_sq"] = self.fp8_codec.encode(zv, signed=False) if use_fp8 else zv

        state["step"] += 1
        t = int(state["step"])
        basis, refreshed = self._get_or_refresh_basis(p, state, group, step=t, rank=rank, proj_dim=proj_dim)

        exp_avg = self.fp8_codec.decode(state["exp_avg"], device=p.device) if isinstance(state["exp_avg"], dict) else state["exp_avg"].to(p.device, torch.float32)
        exp_avg_sq = self.fp8_codec.decode(state["exp_avg_sq"], device=p.device) if isinstance(state["exp_avg_sq"], dict) else state["exp_avg_sq"].to(p.device, torch.float32)

        if refreshed and "_transient_old_basis" in state:
            old_basis = state.pop("_transient_old_basis")
            transfer = basis @ old_basis.t()
            if proj_side == "left":
                exp_avg = transfer @ exp_avg
                exp_avg_sq = exp_avg_sq.mean(dim=0, keepdim=True).expand_as(exp_avg_sq).clone()
            else:
                exp_avg = exp_avg @ transfer.t()
                exp_avg_sq = exp_avg_sq.mean(dim=1, keepdim=True).expand_as(exp_avg_sq).clone()

        if grad_scale <= 0.0:
            return
        fast = (rows <= self.chunk_rows) or (rows * cols <= 33_554_432)
        if fast:
            g_f32 = grad_raw.detach().float()
            r_grad = (basis @ g_f32) if proj_side == "left" else (g_f32 @ basis.t())
        else:
            g_f32 = None
            if proj_side == "left":
                r_grad = torch.zeros((rank, cols), device=p.device, dtype=torch.float32)
                for s in range(0, rows, self.chunk_rows):
                    e = min(rows, s + self.chunk_rows)
                    r_grad.addmm_(basis[:, s:e], grad_raw[s:e].detach().float())
            else:
                r_grad = torch.zeros((rows, rank), device=p.device, dtype=torch.float32)
                bt = basis.t()
                for s in range(0, rows, self.chunk_rows):
                    e = min(rows, s + self.chunk_rows)
                    r_grad[s:e] = grad_raw[s:e].detach().float() @ bt

        exp_avg.mul_(beta1).add_(r_grad, alpha=1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(r_grad, r_grad, value=1.0 - beta2)

        bc1 = 1.0 - beta1**t
        bc2 = 1.0 - beta2**t
        norm_grad = (exp_avg / bc1) / ((exp_avg_sq.sqrt() / math.sqrt(bc2)) + eps)
        reduce_dim = 0 if proj_side == "left" else 1
        channel_scale = torch.linalg.vector_norm(norm_grad, dim=reduce_dim) / (torch.linalg.vector_norm(r_grad, dim=reduce_dim) + eps)

        if g_f32 is not None:
            sv = channel_scale.unsqueeze(0) if proj_side == "left" else channel_scale.unsqueeze(1)
            sq_norm = (g_f32 * sv).square().sum()
        else:
            sq_norm = torch.zeros((), device=p.device, dtype=torch.float32)
            for s in range(0, rows, self.chunk_rows):
                e = min(rows, s + self.chunk_rows)
                gc = grad_raw[s:e].detach().float()
                sc = gc * (channel_scale.unsqueeze(0) if proj_side == "left" else channel_scale[s:e].unsqueeze(1))
                sq_norm = sq_norm + sc.square().sum()

        cur_norm = sq_norm.sqrt()
        prev_norm = state.get("prev_scaled_norm")
        gb = group.get("norm_growth_bound", 1.01)
        if gb is not None and prev_norm is not None:
            prev_t = prev_norm.to(p.device, torch.float32) if isinstance(prev_norm, torch.Tensor) else torch.tensor(float(prev_norm), device=p.device)
            ratio = cur_norm / (prev_t + eps)
            limiter = torch.where((prev_t > 0) & (ratio > gb), gb / ratio, torch.ones_like(ratio))
            cur_norm = cur_norm * limiter
        else:
            limiter = torch.ones((), device=p.device, dtype=torch.float32)
        state["prev_scaled_norm"] = cur_norm

        # Apply `grad_scale` (`clip_coef`) AFTER scale-invariant `channel_scale` so clipping is never canceled!
        eff_scale = channel_scale * (limiter * float(group.get("apollo_scale", 1.0)) * float(grad_scale))
        state["exp_avg"] = self.fp8_codec.encode(exp_avg, signed=True) if use_fp8 else exp_avg
        state["exp_avg_sq"] = self.fp8_codec.encode(exp_avg_sq, signed=False) if use_fp8 else exp_avg_sq

        use_sr = bool(group.get("stochastic_rounding", True)) and p.dtype == torch.bfloat16
        rng = self._rng_for(p.device) if use_sr else None

        if g_f32 is not None:
            sv = eff_scale.unsqueeze(0) if proj_side == "left" else eff_scale.unsqueeze(1)
            g_f32.mul_(sv)
            wf = p.data.float()
            if wd != 0.0:
                wf.mul_(1.0 - lr * wd)
            wf.add_(g_f32, alpha=-lr)
            p.data.copy_(stochastic_round_fp32_to_bf16(wf, rng) if (use_sr and rng is not None) else wf.to(p.dtype))
        else:
            for s in range(0, rows, self.chunk_rows):
                e = min(rows, s + self.chunk_rows)
                wc = p.data[s:e].float()
                gc = grad_raw[s:e].detach().float()
                gc.mul_(eff_scale.unsqueeze(0) if proj_side == "left" else eff_scale[s:e].unsqueeze(1))
                if wd != 0.0:
                    wc.mul_(1.0 - lr * wd)
                wc.add_(gc, alpha=-lr)
                p.data[s:e].copy_(stochastic_round_fp32_to_bf16(wc, rng) if (use_sr and rng is not None) else wc.to(p.dtype))

    def memory_breakdown_bytes(self) -> dict[str, int]:
        apollo_bytes = 0
        adamw_bytes = 0
        for group in self.param_groups:
            kind = group.get("kind", "adamw")
            for p in group["params"]:
                st = self.state.get(p, {})
                for v in st.values():
                    nb = 0
                    if isinstance(v, torch.Tensor):
                        nb = v.numel() * v.element_size()
                    elif isinstance(v, dict) and v.get("__coat_fp8__"):
                        nb = self.fp8_codec.storage_bytes(v)
                    if kind == "apollo":
                        apollo_bytes += nb
                    else:
                        adamw_bytes += nb
        return {"apollo_state_bytes": apollo_bytes, "adamw_state_bytes": adamw_bytes, "total_bytes": apollo_bytes + adamw_bytes}
