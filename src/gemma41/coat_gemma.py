"""Gemma-4 MoE COAT FP8 Activation Compression & NVFP4-QAT Linear Controller.

Adapted from `Spark-X2.6-VL/colab/final/coat_spark.py` specifically for `Gemma4ForConditionalGeneration`:
- Supports Gemma-4 `gelu_pytorch_tanh` GeGLU (`F.gelu(gate, approximate="tanh") * up`) across both
  shared MLPs and 128 routed MoE experts.
- Compresses saved backward activations to per-group (`group_size=16`) `float8_e4m3fn` via 1-pass Triton
  kernels on Blackwell SM120.
- Protects `lm_head`, `embed_tokens`, `embed_vision`, `router`, `layer_scalar`, `q_norm`, `k_norm`, and
  all 7 layernorms per Gemma-4 decoder block in native high precision.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Any, Iterator

import torch
from torch import nn
from torch.nn import functional as F

from .nvfp4_qat import nvfp4_fake_quant_ste

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

FP8_ACT_DTYPE = torch.float8_e4m3fn
FP8_ACT_MAX = 448.0


if HAS_TRITON:

    @triton.jit
    def _coat_quant_fp8_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        numel,
        num_groups,
        GROUP_SIZE: tl.constexpr,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)[:, None]
        c_idx = tl.arange(0, GROUP_SIZE)[None, :]
        elem_idx = g_idx * GROUP_SIZE + c_idx
        g_mask = g_idx < num_groups
        e_mask = g_mask & (elem_idx < numel)
        vals = tl.load(x_ptr + elem_idx, mask=e_mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=1, keep_dims=True)
        scale = tl.maximum(amax * (1.0 / 448.0), 1e-12)
        scaled = tl.clamp(vals / scale, -448.0, 448.0)
        tl.store(q_ptr + elem_idx, scaled.to(q_ptr.dtype.element_ty), mask=g_mask)
        s_row = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        tl.store(s_ptr + s_row, tl.reshape(scale, (GROUPS_PER_BLOCK,)).to(tl.bfloat16), mask=s_row < num_groups)

    @triton.jit
    def _coat_dequant_fp8_kernel(
        q_ptr,
        s_ptr,
        out_ptr,
        numel,
        num_groups,
        GROUP_SIZE: tl.constexpr,
        GROUPS_PER_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)[:, None]
        c_idx = tl.arange(0, GROUP_SIZE)[None, :]
        elem_idx = g_idx * GROUP_SIZE + c_idx
        e_mask = (g_idx < num_groups) & (elem_idx < numel)
        q_val = tl.load(q_ptr + elem_idx, mask=e_mask, other=0.0).to(tl.float32)
        s_val = tl.load(s_ptr + g_idx, mask=g_idx < num_groups, other=0.0).to(tl.float32)
        restored = q_val * s_val
        tl.store(out_ptr + elem_idx, restored.to(out_ptr.dtype.element_ty), mask=e_mask)


@dataclass
class CoatActivationTelemetry:
    compressed_tensors: int = 0
    uncompressed_bytes: int = 0
    compressed_bytes: int = 0
    total_elements: int = 0

    def reset_step(self) -> None:
        self.compressed_tensors = 0
        self.uncompressed_bytes = 0
        self.compressed_bytes = 0
        self.total_elements = 0

    def summary(self) -> dict[str, float | int]:
        comp = max(1, self.compressed_bytes)
        return {
            "compressed_tensors": self.compressed_tensors,
            "uncompressed_bytes": self.uncompressed_bytes,
            "compressed_bytes": self.compressed_bytes,
            "compression_ratio": (self.uncompressed_bytes / comp if self.uncompressed_bytes > 0 else 1.0),
            "saved_bytes_delta": max(0, self.uncompressed_bytes - self.compressed_bytes),
        }


def quantize_activation_per_group_fp8(
    x: torch.Tensor,
    group_size: int = 16,
    telemetry: CoatActivationTelemetry | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.dtype, int]:
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    flat = x.detach().contiguous().reshape(-1)
    numel = flat.numel()
    pad = (-numel) % group_size
    num_groups = (numel + pad) // group_size

    if (
        HAS_TRITON
        and flat.is_cuda
        and torch.cuda.get_device_capability(flat.device) >= (8, 9)
        and num_groups > 0
        and (group_size & (group_size - 1) == 0)
    ):
        q = torch.empty((num_groups, group_size), dtype=FP8_ACT_DTYPE, device=x.device)
        scale_bf16 = torch.empty((num_groups,), dtype=torch.bfloat16, device=x.device)
        gpb = max(1, min(32, 256 // max(1, group_size)))
        grid = (triton.cdiv(num_groups, gpb),)
        _coat_quant_fp8_kernel[grid](
            flat, q, scale_bf16, numel, num_groups, GROUP_SIZE=group_size, GROUPS_PER_BLOCK=gpb
        )
    else:
        padded = F.pad(flat.float(), (0, pad)) if pad > 0 else flat.float()
        groups = padded.reshape(num_groups, group_size)
        amax = groups.abs().amax(dim=-1, keepdim=True)
        scale = (amax / FP8_ACT_MAX).clamp_min(1e-12)
        q = (groups / scale).clamp(-FP8_ACT_MAX, FP8_ACT_MAX).to(FP8_ACT_DTYPE)
        scale_bf16 = scale.squeeze(-1).to(torch.bfloat16)

    if telemetry is not None:
        telemetry.compressed_tensors += 1
        telemetry.uncompressed_bytes += numel * x.element_size()
        telemetry.compressed_bytes += num_groups * group_size + num_groups * 2
        telemetry.total_elements += numel
    return q, scale_bf16, orig_shape, orig_dtype, numel


def dequantize_activation_per_group_fp8(
    q: torch.Tensor,
    scale_bf16: torch.Tensor,
    orig_shape: tuple[int, ...],
    orig_dtype: torch.dtype,
    numel: int,
    *,
    as_float32: bool = False,
) -> torch.Tensor:
    target_dtype = torch.float32 if as_float32 else orig_dtype
    num_groups, group_size = q.shape
    if (
        HAS_TRITON
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device) >= (8, 9)
        and num_groups > 0
        and (group_size & (group_size - 1) == 0)
    ):
        out_flat = torch.empty((numel,), dtype=target_dtype, device=q.device)
        gpb = max(1, min(32, 256 // max(1, group_size)))
        grid = (triton.cdiv(num_groups, gpb),)
        _coat_dequant_fp8_kernel[grid](
            q, scale_bf16, out_flat, numel, num_groups, GROUP_SIZE=group_size, GROUPS_PER_BLOCK=gpb
        )
        return out_flat.reshape(orig_shape)
    restored = (q.float() * scale_bf16.float().unsqueeze(-1)).reshape(-1)[:numel]
    return restored.to(target_dtype).reshape(orig_shape)


def _gelu_tanh_forward_and_grad(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gf = g.float()
    k0 = math.sqrt(2.0 / math.pi)
    k1 = 0.044715
    inner = k0 * (gf + k1 * gf * gf * gf)
    th = torch.tanh(inner)
    sech2 = 1.0 - th * th
    dinner = k0 * (1.0 + 3.0 * k1 * gf * gf)
    val = 0.5 * gf * (1.0 + th)
    grad = 0.5 * (1.0 + th) + 0.5 * gf * sech2 * dinner
    return val, grad


class _CoatGemmaGeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        group_size: int,
        telemetry: CoatActivationTelemetry | None,
    ) -> torch.Tensor:
        out = F.gelu(gate, approximate="tanh") * up
        gq, gs, gshape, gdtype, gnumel = quantize_activation_per_group_fp8(
            gate, group_size=group_size, telemetry=telemetry
        )
        uq, us, ushape, udtype, unumel = quantize_activation_per_group_fp8(
            up, group_size=group_size, telemetry=telemetry
        )
        ctx.save_for_backward(gq, gs, uq, us)
        ctx.meta = (gshape, gdtype, gnumel, ushape, udtype, unumel)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        gq, gs, uq, us = ctx.saved_tensors
        gshape, gdtype, gnumel, ushape, udtype, unumel = ctx.meta
        gate_f = dequantize_activation_per_group_fp8(gq, gs, gshape, gdtype, gnumel, as_float32=True)
        up_f = dequantize_activation_per_group_fp8(uq, us, ushape, udtype, unumel, as_float32=True)
        gelu_g, dgelu_g = _gelu_tanh_forward_and_grad(gate_f)
        go = grad_out.float()
        grad_gate = (go * up_f * dgelu_g).to(gdtype) if ctx.needs_input_grad[0] else None
        grad_up = (go * gelu_g).to(udtype) if ctx.needs_input_grad[1] else None
        return grad_gate, grad_up, None, None


def coat_gemma_geglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    enabled: bool = True,
    training: bool = True,
    group_size: int = 16,
    telemetry: CoatActivationTelemetry | None = None,
) -> torch.Tensor:
    if not (enabled and training and (gate.requires_grad or up.requires_grad)):
        return F.gelu(gate, approximate="tanh") * up
    return _CoatGemmaGeGLUFn.apply(gate, up, group_size, telemetry)


class _CoatNVFP4LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group_size: int,
        nvfp4_qat: bool,
        telemetry: CoatActivationTelemetry | None,
    ) -> torch.Tensor:
        w_eff = nvfp4_fake_quant_ste(weight, enabled=nvfp4_qat)
        w_cast = w_eff if w_eff.dtype == x.dtype else w_eff.to(x.dtype)
        b_cast = None if bias is None else (bias if bias.dtype == x.dtype else bias.to(x.dtype))
        out = F.linear(x, w_cast, b_cast)

        need_w_grad = weight.requires_grad
        need_b_grad = bias is not None and bias.requires_grad
        ctx.need_w_grad = need_w_grad
        ctx.need_b_grad = need_b_grad
        ctx.weight_ref = weight if need_w_grad else None
        ctx.bias_ref = bias if need_b_grad else None
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None

        if need_w_grad:
            xq, xs, xshape, xdtype, xnumel = quantize_activation_per_group_fp8(
                x, group_size=group_size, telemetry=telemetry
            )
            ctx.save_for_backward(w_cast, xq, xs)
            ctx.x_meta = (xshape, xdtype, xnumel)
        else:
            ctx.save_for_backward(w_cast)
            ctx.x_meta = None
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        w_cast = saved[0]
        grad_x = None
        grad_w = None
        grad_b = None

        if ctx.needs_input_grad[0]:
            w_dx = w_cast if w_cast.dtype == grad_out.dtype else w_cast.to(grad_out.dtype)
            grad_x = torch.matmul(grad_out, w_dx).to(ctx.x_dtype)

        if ctx.need_w_grad and ctx.needs_input_grad[1]:
            _, xq, xs = saved
            xshape, xdtype, xnumel = ctx.x_meta
            x_restored = dequantize_activation_per_group_fp8(xq, xs, xshape, xdtype, xnumel, as_float32=False)
            go_2d = grad_out.reshape(-1, grad_out.shape[-1])
            xr_2d = x_restored.reshape(-1, x_restored.shape[-1])
            if go_2d.dtype != xr_2d.dtype:
                xr_2d = xr_2d.to(go_2d.dtype)
            grad_w = go_2d.t().matmul(xr_2d)
            consume_w = getattr(ctx.weight_ref, "_immediate_accum_fn", None)
            if consume_w is not None and consume_w(grad_w):
                grad_w = None
            elif grad_w.dtype != ctx.w_dtype:
                grad_w = grad_w.to(ctx.w_dtype)

        if ctx.need_b_grad and ctx.needs_input_grad[2]:
            reduce_dims = tuple(range(grad_out.ndim - 1))
            grad_b = grad_out.float().sum(dim=reduce_dims).to(ctx.b_dtype)
            consume_b = getattr(ctx.bias_ref, "_immediate_accum_fn", None)
            if consume_b is not None and consume_b(grad_b):
                grad_b = None

        return grad_x, grad_w, grad_b, None, None, None


class CoatLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        controller: CoatGemmaController,
        *,
        name: str = "",
        nvfp4_qat: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.controller = controller
        self.layer_name = name
        self.nvfp4_qat = bool(nvfp4_qat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (self.controller.enabled and self.training):
            w_eff = nvfp4_fake_quant_ste(self.weight, enabled=self.nvfp4_qat and self.training)
            w_cast = w_eff if w_eff.dtype == x.dtype else w_eff.to(x.dtype)
            b_cast = None if self.bias is None else self.bias.to(x.dtype)
            return F.linear(x, w_cast, b_cast)
        return _CoatNVFP4LinearFn.apply(
            x,
            self.weight,
            self.bias,
            self.controller.group_size,
            self.nvfp4_qat,
            self.controller.telemetry,
        )


@dataclass
class CoatGemmaController:
    enabled: bool = True
    group_size: int = 16
    min_features: int = 256
    min_saved_hook_numel: int = 4096
    use_saved_tensors_hook: bool = True
    telemetry: CoatActivationTelemetry = field(default_factory=CoatActivationTelemetry)
    wrapped_linears: list[CoatLinear] = field(default_factory=list)
    _protected_ptrs: set[int] = field(default_factory=set)

    def register_protected_module(self, module: nn.Module) -> None:
        for p in module.parameters():
            self._protected_ptrs.add(p.data_ptr())
        for b in module.buffers():
            self._protected_ptrs.add(b.data_ptr())

    @contextmanager
    def activation_context(self, *, training: bool) -> Iterator[None]:
        if not (self.enabled and training and self.use_saved_tensors_hook):
            yield
            return
        group_size = self.group_size
        min_numel = self.min_saved_hook_numel
        protected = self._protected_ptrs
        telemetry = self.telemetry

        def pack(t: torch.Tensor) -> Any:
            if (
                not isinstance(t, torch.Tensor)
                or isinstance(t, nn.Parameter)
                or t.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or t.ndim < 2
                or t.ndim == 4  # never quantize 4D attention score/RoPE tensors
                or t.numel() < min_numel
                or t.data_ptr() in protected
            ):
                return t.detach() if isinstance(t, torch.Tensor) else t
            q, s, shape, dtype, numel = quantize_activation_per_group_fp8(
                t, group_size=group_size, telemetry=telemetry
            )
            return ("__coat_saved_fp8__", q, s, shape, dtype, numel)

        def unpack(packed: Any) -> torch.Tensor:
            if isinstance(packed, tuple) and len(packed) == 6 and packed[0] == "__coat_saved_fp8__":
                _, q, s, shape, dtype, numel = packed
                return dequantize_activation_per_group_fp8(q, s, shape, dtype, numel, as_float32=False)
            return packed

        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield


PROTECTED_GEMMA4_LINEAR_TOKENS: tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "embed_vision",
    "router",
    "norm",
    "layer_scalar",
)


def install_gemma4_coat(
    model: nn.Module,
    *,
    enabled: bool = True,
    group_size: int = 16,
    min_features: int = 256,
    nvfp4_qat_experts_only: bool = True,
    use_saved_tensors_hook: bool = True,
) -> CoatGemmaController:
    """Wrap Gemma-4 linear projections with `CoatLinear` (enabling NVFP4-QAT STE strictly on `.experts.`)."""
    existing = getattr(model, "_coat_controller", None)
    if isinstance(existing, CoatGemmaController):
        existing.enabled = enabled
        return existing

    controller = CoatGemmaController(
        enabled=enabled,
        group_size=group_size,
        min_features=min_features,
        use_saved_tensors_hook=use_saved_tensors_hook,
    )

    def _wrap(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            lower = full_name.lower()
            if isinstance(child, nn.Linear):
                if (
                    min(child.in_features, child.out_features) >= min_features
                    and not any(tok in lower for tok in PROTECTED_GEMMA4_LINEAR_TOKENS)
                ):
                    is_routed_expert = (".experts." in lower) or lower.startswith("experts.")
                    use_qat = is_routed_expert if nvfp4_qat_experts_only else True
                    wrapped = CoatLinear(child, controller, name=full_name, nvfp4_qat=use_qat)
                    setattr(parent, child_name, wrapped)
                    controller.wrapped_linears.append(wrapped)
                continue
            if not isinstance(child, CoatLinear):
                _wrap(child, full_name)

    _wrap(model)
    controller.register_protected_module(model)
    setattr(model, "_coat_controller", controller)
    return controller
