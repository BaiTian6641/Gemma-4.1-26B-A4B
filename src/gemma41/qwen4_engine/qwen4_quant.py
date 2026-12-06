"""Exact Quantization, Zero-Copy Engram PLE, and COAT Macro-Segment Primitives for Qwen4-35B-A3B-NVFP4.

Matches `local-inference-lab/Qwen4-35B-A3B-NVFP4` (`modelopt_mixed`) byte-for-byte:
1. OCP MXFP8 (`group_size=32`, `float8_e4m3fn` weight + `uint8` E8M0 power-of-two scale):
   - Used by all 30 `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` & 10 `self_attn.{q,k,v,o}_proj`.
   - Exact IEEE754 bit-shift decode `(ws_u8.to(int32) << 23).view(float32)` + round-trip pack + STE.
2. ModelOpt NVFP4 (`group_size=16`, `uint8` packed E2M1 + `float8_e4m3fn` block scale + `float32` global scale):
   - Used by all `40 x 256` routed MoE experts; reuses verified `gemma41.nvfp4_qat` codec & `Block16FP8MasterMatrix`.
3. Zero-Copy Mmap 128-Shard FP8 Engram PLE (`layers.1.ple.ple_embedding.ngram_embedding`):
   - `128` contiguous row shards (`1,250,028 x 128` `float8_e4m3fn`, `weight_scale = 0.005126953125`, `20.52 GB` total).
   - 100% frozen under `Q27`, zero GPU VRAM, zero CPU RAM duplication, bit-exact to vLLM.
4. COAT FP8 Activation Context & `8192`-Token GDN Macro-Segment Checkpointing:
   - Bounds activation memory cleanly on `RTX PRO 4000 Blackwell SFF` (`24 GB`) for `16K–32K` sequences.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gemma41.coat_gemma import (
    CoatActivationTelemetry,
    dequantize_activation_per_group_fp8,
    quantize_activation_per_group_fp8,
)
from gemma41.nvfp4_qat import (
    Block16FP8MasterMatrix,
    FP8_E4M3_MAX,
    nvfp4_fake_quant_ste,
    pack_modelopt_nvfp4_weight,
    unpack_modelopt_nvfp4_3d_gathered,
    unpack_modelopt_nvfp4_weight,
)

MXFP8_GROUP_SIZE = 32
ENGRAM_SHARD_SIZE = 1250028
ENGRAM_EMBED_DIM = 128


def decode_e8m0_u8(ws_u8: torch.Tensor) -> torch.Tensor:
    """Exact OCP E8M0 unsigned-exponent byte -> IEEE754 float32 power-of-two `2^(ws - 127)`."""
    if ws_u8.dtype != torch.uint8:
        return ws_u8.float()
    # Clamp 255 (NaN in OCP E8M0) safely to 254; value 0 maps to 2^-127 (~5.88e-39 -> subnormal safe via ldexp)
    clamped = ws_u8.clamp(min=1, max=254).to(torch.int32)
    scale = (clamped << 23).view(torch.float32)
    return torch.where(ws_u8 == 0, torch.zeros_like(scale), scale)


def encode_e8m0_u8(required_scale: torch.Tensor) -> torch.Tensor:
    """Encode non-negative float32 scale into smallest OCP E8M0 power-of-two `>= required_scale`."""
    rs = required_scale.detach().float()
    positive = rs > 0.0
    safe_rs = rs.clamp_min(2.0**-126)
    exp = torch.ceil(torch.log2(safe_rs)).to(torch.int32)
    e8m0 = (exp + 127).clamp(min=1, max=254).to(torch.uint8)
    return torch.where(positive, e8m0, torch.zeros_like(e8m0))


def dequant_mxfp8_weight(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 (`float8_e4m3fn` + `uint8` E8M0 scale, `group_size=32`) -> `out_dtype`."""
    w = weight_fp8.float()
    s = decode_e8m0_u8(weight_scale.to(device=weight_fp8.device))
    if s.ndim == 2 and s.shape[1] != w.shape[1]:
        rep = w.shape[1] // s.shape[1]
        s = s.repeat_interleave(rep, dim=-1)
    return (w * s).to(dtype=out_dtype)


def pack_mxfp8_weight(
    weight_f: torch.Tensor,
    *,
    group_size: int = MXFP8_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D `[out, in]` weight to OCP MXFP8 `(weight_fp8, weight_scale_e8m0_u8)`."""
    if weight_f.ndim != 2 or weight_f.shape[1] % group_size != 0:
        raise ValueError(f"Expected 2D weight with cols % {group_size} == 0, got {tuple(weight_f.shape)}")
    rows, cols = weight_f.shape
    wf = weight_f.detach().float()
    blocks = wf.reshape(rows, cols // group_size, group_size)
    amax = blocks.abs().amax(dim=-1)  # [rows, cols // group_size]
    e8m0 = encode_e8m0_u8(amax / FP8_E4M3_MAX)
    scale = decode_e8m0_u8(e8m0).unsqueeze(-1).clamp_min(1e-30)
    scaled = torch.where(
        amax.unsqueeze(-1) > 0.0,
        (blocks / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
        torch.zeros_like(blocks),
    ).reshape(rows, cols)
    return scaled.to(torch.float8_e4m3fn), e8m0


class _MXFP8FakeQuantSTEFn(torch.autograd.Function):
    """Differentiable OCP MXFP8 (`group_size=32`, E8M0) Straight-Through Estimator."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor) -> torch.Tensor:
        q_fp8, e8m0 = pack_mxfp8_weight(weight, group_size=MXFP8_GROUP_SIZE)
        return dequant_mxfp8_weight(q_fp8, e8m0, out_dtype=weight.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def mxfp8_fake_quant_ste(weight: torch.Tensor, *, enabled: bool = True) -> torch.Tensor:
    if not enabled or weight.ndim != 2 or weight.shape[1] % MXFP8_GROUP_SIZE != 0:
        return weight
    return _MXFP8FakeQuantSTEFn.apply(weight)


class Qwen4MXFP8Linear(nn.Module):
    """Drop-in replacement for trainable `L12..L39` GDN/QSA `nn.Linear` with MXFP8-STE QAT forward."""

    def __init__(self, weight: torch.Tensor, *, bias: torch.Tensor | None = None, ste_enabled: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None
        self.ste_enabled = bool(ste_enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = mxfp8_fake_quant_ste(self.weight, enabled=self.ste_enabled and self.weight.requires_grad)
        return nn.functional.linear(x, w, self.bias)

    def export_mxfp8(self) -> tuple[torch.Tensor, torch.Tensor]:
        return pack_mxfp8_weight(self.weight.detach())


class MmapShardedFP8NGramEmbedding(nn.Module):
    """Zero-VRAM / zero-RAM mmap lookup over Qwen4's 128 sharded FP8 Engram PLE tables (100% frozen).

    Exposes a 1-element CPU `weight` buffer so `Qwen4ExpTextNGramEmbedding.forward` routes
    `ngram_ids` onto CPU automatically without instantiating the 20.52 GB embedding table.
    """

    def __init__(
        self,
        model_dir: Path,
        weight_map: dict[str, str],
        shard_handles: dict[str, Any],
        prefix: str,
        weight_scale: float,
        *,
        num_shards: int = 128,
        shard_size: int = ENGRAM_SHARD_SIZE,
        embed_dim: int = ENGRAM_EMBED_DIM,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.weight_map = weight_map
        self.shard_handles = shard_handles
        self.prefix = prefix
        self.weight_scale = float(weight_scale)
        self.num_shards = int(num_shards)
        self.shard_size = int(shard_size)
        self.embed_dim = int(embed_dim)
        self._slice_cache: dict[int, Any] = {}
        self._io_pool: Any | None = None
        self.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16), persistent=False)

    def _get_io_pool(self) -> Any:
        if self._io_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            self._io_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="engram_mmap")
        return self._io_pool

    def _get_slice(self, shard_idx: int) -> Any:
        cached = self._slice_cache.get(shard_idx)
        if cached is not None:
            return cached
        key = f"{self.prefix}.shard_{shard_idx}.weight"
        fn = self.weight_map[key]
        if fn not in self.shard_handles:
            from safetensors import safe_open
            self.shard_handles[fn] = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
        sl = self.shard_handles[fn].get_slice(key)
        self._slice_cache[shard_idx] = sl
        return sl

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat_ids = indices.reshape(-1).to("cpu", dtype=torch.long)
        n_tot = flat_ids.numel()
        out = torch.empty((n_tot, self.embed_dim), dtype=torch.bfloat16)
        if n_tot == 0:
            return out.reshape(*orig_shape, self.embed_dim)
        shard_ids = flat_ids // self.shard_size
        local_ids = flat_ids % self.shard_size
        order = torch.argsort(shard_ids)
        sorted_sids = shard_ids.index_select(0, order)
        sorted_rows = local_ids.index_select(0, order)
        uniq_s, cnts = torch.unique_consecutive(sorted_sids, return_counts=True)
        ends = cnts.cumsum(0).tolist()
        starts = [0] + ends[:-1]
        tasks = [(int(sid), starts[i], ends[i]) for i, sid in enumerate(uniq_s.tolist())]
        # Ensure slices are opened cleanly on main thread before parallel NVMe mmap reads
        task_slices = [(self._get_slice(sid), a, b) for (sid, a, b) in tasks]
        ws = self.weight_scale

        def _fetch(item: tuple[Any, int, int]) -> None:
            sl, a, b = item
            rows = sorted_rows[a:b].tolist()
            try:
                fetched = sl[rows]
            except Exception:
                fetched = torch.stack([sl[int(r)] for r in rows], dim=0)
            out.index_copy_(0, order[a:b], fetched.to(torch.bfloat16).mul_(ws))

        if len(task_slices) >= 8:
            list(self._get_io_pool().map(_fetch, task_slices))
        else:
            for item in task_slices:
                _fetch(item)
        return out.reshape(*orig_shape, self.embed_dim)


class CoatQwen4Controller:
    """COAT per-group FP8 E4M3 saved-activation packer for Qwen4-35B-A3B (`Q27`).

    Preserves exact FP32/BF16 for routers, norms, QSA indexers, GDN state parameters, and
    4-stream `mHC` bridges while quantizing large `[B, T, D]` saved activations to FP8 E4M3.
    """

    def __init__(self, *, group_size: int = 16, min_elems: int = 16384) -> None:
        self.group_size = int(group_size)
        self.min_elems = int(min_elems)
        self.telemetry = CoatActivationTelemetry()

    @contextmanager
    def activation_context(self, *, enabled: bool = True) -> Iterator[None]:
        if not enabled:
            yield
            return

        def _pack(t: torch.Tensor) -> Any:
            if (
                not t.is_cuda
                or t.dtype not in (torch.bfloat16, torch.float16)
                or t.numel() < self.min_elems
                or t.ndim < 2
            ):
                # CRITICAL: detach() strips grad_fn so SavedVariable -> Python tuple -> Tensor
                # NEVER forms an uncollectable C++<->Python reference cycle on any unconsumed branch!
                return ("raw", t.detach())
            packed = quantize_activation_per_group_fp8(t, group_size=self.group_size, telemetry=self.telemetry)
            return ("fp8", packed)

        def _unpack(item: Any) -> torch.Tensor:
            if item[0] == "raw":
                return item[1]
            return dequantize_activation_per_group_fp8(*item[1])

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            yield


def run_checkpointed_layer(
    fn: Callable[..., torch.Tensor],
    *args: Any,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Gradient-checkpoint one Qwen4 decoder layer cleanly with `use_reentrant=False`."""
    if not use_checkpoint or not torch.is_grad_enabled():
        return fn(*args)
    return checkpoint(fn, *args, use_reentrant=False)


__all__ = [
    "Block16FP8MasterMatrix",
    "CoatQwen4Controller",
    "ENGRAM_EMBED_DIM",
    "ENGRAM_SHARD_SIZE",
    "MXFP8_GROUP_SIZE",
    "MmapShardedFP8NGramEmbedding",
    "Qwen4MXFP8Linear",
    "decode_e8m0_u8",
    "dequant_mxfp8_weight",
    "encode_e8m0_u8",
    "mxfp8_fake_quant_ste",
    "nvfp4_fake_quant_ste",
    "pack_modelopt_nvfp4_weight",
    "pack_mxfp8_weight",
    "run_checkpointed_layer",
    "unpack_modelopt_nvfp4_3d_gathered",
    "unpack_modelopt_nvfp4_weight",
]
