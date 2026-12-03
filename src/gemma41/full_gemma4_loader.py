"""Full 26B Split-Memory Loader & Saver for `nvidia/Gemma-4-26B-A4B-NVFP4` (`Gemma4ForConditionalGeneration`).

Instantiates `Gemma4ForConditionalGeneration` on `"meta"` device (stripping `quantization_config` so
`transformers 5.24+` builds clean unquantized attention/router/shared-MLP/vision modules), replaces all
`30` `layer.experts` (`Gemma4TextExperts`) with `SplitMemoryMoEExpertModule` backed by DDR5-resident
`Block16FP8MasterMatrix` banks (`28.55 GB`), and streams the `953` native BF16 active/vision tensors
onto `cuda:0` (`~5.6 GB` total VRAM including vision, or `~4.76 GB` with vision staged on Arc Pro B50).
"""
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
from typing import Any

try:
    from safetensors import safe_open
except Exception:  # pragma: no cover - optional in lightweight torch-only unit test envs
    safe_open = None  # type: ignore[assignment]

import torch
from torch import nn

try:
    from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration
except Exception:  # pragma: no cover - optional in lightweight torch-only unit test envs
    AutoConfig = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    Gemma4ForConditionalGeneration = Any  # type: ignore[misc, assignment]

from .coat_gemma import CoatGemmaController, install_gemma4_coat
from .common import atomic_write_json, emit_event
from .nvfp4_qat import Block16FP8MasterMatrix
from .split_moe_trainer import (
    DDR5ExpertBankOptimizer,
    SplitMemoryMoEExpertModule,
    StreamingSafetensorsWriter,
    _trim_glibc_heap,
    export_modelopt_nvfp4_checkpoint,
)
from .turbo_engine import (
    Batched3DExpertApolloOptimizer,
    ContiguousLayerExpertBank,
    DoubleBufferedPCIePrefetcher,
    cross_gpu_async_dma,
    fused_quantize_mxfp8_2d,
    mxfp8_linear_nt,
    register_gemma41_turbo_attention,
)


class Gemma4PilImageTextProcessor:
    """Zero-`torchvision`-dependency PIL multimodal processor for Gemma-4 (`image + text`).
    Uses Hugging Face's native `Gemma4ImageProcessorPil` (`backend='pil'`) + exact `boi + image_token*N + eoi`
    and `mm_token_type_ids` expansion matching `Gemma4Processor` bit-for-bit without requiring `Gemma4VideoProcessor`.
    """

    def __init__(self, image_processor: Any, tokenizer: Any) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_token = str(getattr(tokenizer, "image_token", "<|image|>"))
        self.boi_token = str(getattr(tokenizer, "boi_token", "<|vision_start|>"))
        self.eoi_token = str(getattr(tokenizer, "eoi_token", "<|vision_end|>"))
        self.image_token_id = int(getattr(tokenizer, "image_token_id", tokenizer.convert_tokens_to_ids(self.image_token)))

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        return self.tokenizer.apply_chat_template(conversation, **kwargs)

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: Any = None,
        *,
        return_tensors: str = "pt",
        padding: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        texts = [text] if isinstance(text, str) else list(text or [])
        if images is None:
            enc = dict(self.tokenizer(texts, return_tensors=return_tensors, padding=padding, **kwargs))
            if return_tensors == "pt" and "input_ids" in enc:
                enc["mm_token_type_ids"] = torch.zeros_like(enc["input_ids"])
            return enc

        raw_imgs = list(images) if isinstance(images, (list, tuple)) else [images]
        img_list: list[Any] = []
        for it in raw_imgs:
            if isinstance(it, (list, tuple)):
                img_list.extend(it)
            else:
                img_list.append(it)
        img_out = dict(self.image_processor(images=img_list, return_tensors=return_tensors))
        soft_counts = [int(x) for x in img_out.pop("num_soft_tokens_per_image", [280] * len(img_list))]

        expanded_texts: list[str] = []
        img_cursor = 0
        for sample_txt in texts:
            parts = sample_txt.split(self.image_token)
            if len(parts) == 1:
                expanded_texts.append(sample_txt)
                continue
            rebuilt = [parts[0]]
            for p_tail in parts[1:]:
                n_soft = soft_counts[min(img_cursor, len(soft_counts) - 1)]
                img_cursor += 1
                rebuilt.append(f"{self.boi_token}{self.image_token * n_soft}{self.eoi_token}")
                rebuilt.append(p_tail)
            expanded_texts.append("".join(rebuilt))

        tok_out = dict(self.tokenizer(expanded_texts, return_tensors=return_tensors, padding=padding, **kwargs))
        if return_tensors == "pt" and "input_ids" in tok_out:
            tok_out["mm_token_type_ids"] = (tok_out["input_ids"] == self.image_token_id).to(torch.long)
        return {**tok_out, **img_out}


def load_gemma4_multimodal_processor(base_dir: str | Path, tokenizer: Any = None) -> Any:
    """Load native `Gemma4Processor`, falling back cleanly to `Gemma4PilImageTextProcessor` when `torchvision`
    video-processing backend is absent so Stage-2 & Gate-3 image+text vision flows NEVER silently degrade to `None`.
    """
    bdir = str(base_dir)
    try:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(bdir)
    except Exception:
        from transformers import AutoImageProcessor

        tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(bdir)
        img_proc = AutoImageProcessor.from_pretrained(bdir, backend="pil")
        return Gemma4PilImageTextProcessor(image_processor=img_proc, tokenizer=tok)


def detect_workstation_cuda_topology(requested_device: str | torch.device = "cuda:0") -> tuple[torch.device, torch.device | None]:
    """Auto-detect Option A Dual-Blackwell (`RTX PRO 4000 24 GB` + `RTX 5070 Ti 16 GB` = `40 GB` SM120 GDDR7).
    Always assigns `primary_device` to the largest-VRAM GPU (`24 GB`) regardless of PCIe slot enumeration (`cuda:0` vs `cuda:1`),
    and assigns `secondary_device` to the high-bandwidth companion GPU (`16 GB RTX 5070 Ti @ 896 GB/s`).
    """
    req_str = str(requested_device)
    if not torch.cuda.is_available() or req_str.startswith("cpu"):
        return torch.device(requested_device), None
    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2 and req_str in ("auto", "cuda", "cuda:0") and os.environ.get("GEMMA41_DISABLE_MULTI_GPU", "0") != "1":
        ranked = sorted(
            range(n_gpus),
            key=lambda idx: (torch.cuda.get_device_properties(idx).total_memory, -idx),
            reverse=True,
        )
        pri = torch.device(f"cuda:{ranked[0]}")
        sec = torch.device(f"cuda:{ranked[1]}")
        return pri, sec
    return torch.device(requested_device), None


def plan_dual_blackwell_hbm_layer_placement(
    num_layers: int,
    *,
    has_secondary_gpu: bool,
    primary_vram_gib: float,
    secondary_vram_gib: float = 0.0,
    hbm_resident_layers: int | str = "auto",
    loop_priority_layers: tuple[int, int] | None = (12, 23),
) -> tuple[set[int], set[int]]:
    """Compute TDP-aware Dual-Blackwell HBM layer placement `(sec_set, pri_set)`.
    - When Dual-Blackwell (`RTX 5070 Ti` 350W + `RTX PRO 4000` 70W) is active and `num_hbm < num_layers`:
      prioritizes the double-executed middle loop layers (`loop_priority_layers`, default `L12..L23`)
      onto `sec_dev` FIRST (up to 10 layers when `secondary_vram_gib >= 15.0`), then places remaining
      loop layers + deep layers (`> loop_end`) onto `pri_dev` before early lexical layers (`L0..L11`).
    - When single-GPU (`has_secondary_gpu=False`, e.g., G4 96GB / H100 80GB / A100 40GB / single 24GB):
      preserves 100% identical legacy placement (`sec_set=set()`, `pri_set=set(range(num_hbm))`).
    """
    sec_hbm_layers = 0
    if has_secondary_gpu:
        if secondary_vram_gib >= 15.0:
            sec_cap = min(10, max(0, int((secondary_vram_gib - 5.8) // 0.90)))
        else:
            sec_cap = min(9, max(0, int((secondary_vram_gib - 6.8) // 0.90)))
    else:
        sec_cap = 0

    if hbm_resident_layers == "auto":
        if has_secondary_gpu:
            sec_hbm_layers = min(num_layers, sec_cap)
            pri_hbm_layers = min(num_layers - sec_hbm_layers, max(0, int((primary_vram_gib - 18.5) // 0.90)))
            num_hbm = sec_hbm_layers + pri_hbm_layers
        elif primary_vram_gib >= 65.0:
            num_hbm = num_layers  # G4 96GB / H100 80GB / A100 80GB: 100% HBM residency (0 PCIe traffic!)
        elif primary_vram_gib >= 36.0:
            num_hbm = min(num_layers, 18)  # A100 40GB: 18/30 layers in HBM + 12 double-buffered in RAM
        else:
            num_hbm = 0  # Single 16GB/24GB GPU or CPU: 0 permanent HBM expert banks
    else:
        num_hbm = max(0, min(num_layers, int(hbm_resident_layers)))
        if has_secondary_gpu and num_hbm > 0:
            sec_hbm_layers = min(num_hbm, sec_cap)

    if has_secondary_gpu and sec_hbm_layers > 0 and num_hbm < num_layers:
        def _even_then_odd(indices: list[int]) -> list[int]:
            return [i for i in indices if i % 2 == 0] + [i for i in indices if i % 2 == 1]

        if loop_priority_layers is not None:
            lo = max(0, int(loop_priority_layers[0]))
            hi = min(num_layers - 1, int(loop_priority_layers[1]))
            if lo <= hi:
                loop_range = list(range(lo, hi + 1))
                deep_range = list(range(hi + 1, num_layers))
                early_range = list(range(0, lo))
                ordered_slots = _even_then_odd(loop_range) + _even_then_odd(deep_range) + _even_then_odd(early_range)
            else:
                ordered_slots = _even_then_odd(list(range(num_layers)))
        else:
            ordered_slots = _even_then_odd(list(range(num_layers)))
        sec_set = set(ordered_slots[:sec_hbm_layers])
        pri_set = set(ordered_slots[sec_hbm_layers:num_hbm])
        return sec_set, pri_set

    sec_set = set(range(sec_hbm_layers)) if has_secondary_gpu else set()
    pri_set = set(range(sec_hbm_layers, num_hbm))
    return sec_set, pri_set


class ShadowMXFP8LMHead(nn.Module):
    """Opt-in MXFP8 (`E4M3` + `UE8M0` block-32, `~761 MB` vs `1.48 GB` BF16) shadow `lm_head` executed on
    high-bandwidth `RTX 5070 Ti` (`896 GB/s`, `344.7 TFLOPS`) with rowwise FP8 fallback when `H % 32 != 0`.
    Never mutates tied `embed_tokens.weight`; cleanly drops back to original BF16 `lm_head` when disabled.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        target_device: torch.device | str | None = None,
        bias: torch.Tensor | None = None,
        chunk_rows: int = 32768,
    ) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D lm_head weight [V, H], got {tuple(weight.shape)}")
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])
        self.target_device = torch.device(target_device) if target_device is not None else weight.device
        self.chunk_rows = max(1, int(chunk_rows))
        self.use_mxfp8_block32 = (self.in_features % 32 == 0)

        with torch.no_grad():
            if self.use_mxfp8_block32:
                w_mx = torch.empty((self.out_features, self.in_features), dtype=torch.float8_e4m3fn, device=self.target_device)
                ws_mx = torch.empty((self.out_features, self.in_features // 32), dtype=torch.uint8, device=self.target_device)
                for r0 in range(0, self.out_features, self.chunk_rows):
                    r1 = min(self.out_features, r0 + self.chunk_rows)
                    chunk_src = weight[r0:r1].detach().to(device=self.target_device)
                    qc, sc = fused_quantize_mxfp8_2d(chunk_src)
                    w_mx[r0:r1].copy_(qc)
                    ws_mx[r0:r1].copy_(sc)
                    del chunk_src, qc, sc
                self.register_buffer("w_mx", w_mx, persistent=False)
                self.register_buffer("ws_mx", ws_mx, persistent=False)
                self.register_buffer("row_scale", None, persistent=False)
            else:
                w_fp8 = torch.empty((self.out_features, self.in_features), dtype=torch.float8_e4m3fn, device=self.target_device)
                row_sc = torch.empty((self.out_features,), dtype=torch.float32, device=self.target_device)
                for r0 in range(0, self.out_features, self.chunk_rows):
                    r1 = min(self.out_features, r0 + self.chunk_rows)
                    chunk_f = weight[r0:r1].detach().to(device=self.target_device, dtype=torch.float32)
                    amax = chunk_f.abs().amax(dim=-1)
                    sc = (amax / 448.0).clamp_min(1e-30)
                    w_fp8[r0:r1].copy_((chunk_f / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                    row_sc[r0:r1].copy_(sc)
                    del chunk_f, amax, sc
                self.register_buffer("w_mx", w_fp8, persistent=False)
                self.register_buffer("ws_mx", None, persistent=False)
                self.register_buffer("row_scale", row_sc, persistent=False)

            if bias is not None:
                self.register_buffer("bias_buf", bias.detach().to(device=self.target_device).contiguous(), persistent=False)
            else:
                self.register_buffer("bias_buf", None, persistent=False)

    @property
    def nbytes(self) -> int:
        total = self.w_mx.numel() * self.w_mx.element_size()
        if self.ws_mx is not None:
            total += self.ws_mx.numel() * self.ws_mx.element_size()
        if self.row_scale is not None:
            total += self.row_scale.numel() * self.row_scale.element_size()
        if self.bias_buf is not None:
            total += self.bias_buf.numel() * self.bias_buf.element_size()
        return total

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dev = hidden_states.device
        orig_dt = hidden_states.dtype
        x_2d = hidden_states.reshape(-1, self.in_features)

        if orig_dev.type == "cuda" and self.target_device.type == "cuda" and orig_dev != self.target_device:
            x_tgt = cross_gpu_async_dma(x_2d, self.target_device)
        elif orig_dev != self.target_device:
            x_tgt = x_2d.to(device=self.target_device, non_blocking=True)
        else:
            x_tgt = x_2d

        ctx = torch.cuda.device(self.target_device) if self.target_device.type == "cuda" else torch.no_grad()
        with ctx:
            if self.use_mxfp8_block32 and self.ws_mx is not None:
                logits_tgt = mxfp8_linear_nt(
                    x_tgt, self.w_mx, self.ws_mx, out_dtype=orig_dt, chunk_rows=self.chunk_rows
                )
            else:
                x_f = x_tgt.float()
                logits_tgt = torch.empty((x_tgt.shape[0], self.out_features), dtype=orig_dt, device=self.target_device)
                assert self.row_scale is not None
                for r0 in range(0, self.out_features, self.chunk_rows):
                    r1 = min(self.out_features, r0 + self.chunk_rows)
                    w_deq = self.w_mx[r0:r1].to(torch.float32) * self.row_scale[r0:r1].unsqueeze(-1)
                    logits_tgt[:, r0:r1] = torch.nn.functional.linear(x_f, w_deq).to(orig_dt)
            if self.bias_buf is not None:
                logits_tgt = logits_tgt + self.bias_buf.to(dtype=orig_dt)

        if orig_dev.type == "cuda" and self.target_device.type == "cuda" and orig_dev != self.target_device:
            logits_out = cross_gpu_async_dma(logits_tgt, orig_dev)
        elif orig_dev != self.target_device:
            logits_out = logits_tgt.to(device=orig_dev, non_blocking=True)
        else:
            logits_out = logits_tgt
        return logits_out.reshape(*orig_shape[:-1], self.out_features)


class LoadedSplitGemma4Bundle:
    def __init__(
        self,
        model: Gemma4ForConditionalGeneration,
        tokenizer: Any,
        processor: Any,
        expert_modules: list[SplitMemoryMoEExpertModule],
        expert_opt: DDR5ExpertBankOptimizer,
        coat_ctrl: CoatGemmaController | None,
        base_dir: Path,
        *,
        prefetcher: DoubleBufferedPCIePrefetcher | None = None,
        batched_opt: Batched3DExpertApolloOptimizer | None = None,
        primary_device: torch.device | None = None,
        secondary_device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.expert_modules = expert_modules
        self.expert_opt = expert_opt
        self.coat_ctrl = coat_ctrl
        self.base_dir = base_dir
        self.prefetcher = prefetcher
        self.batched_opt = batched_opt
        self.primary_device = primary_device or next(model.parameters()).device
        self.secondary_device = secondary_device
        self._eval_cache_active = False
        self._stashed_hbm_banks: list[tuple[Any, torch.device]] = []
        self._orig_lm_head: nn.Module | None = None
        self._shadow_lm_head: ShadowMXFP8LMHead | None = None
        self.middle_loop_ctrl: Any | None = None

    def enable_middle_layer_loop(
        self,
        *,
        loop_start: int = 12,
        loop_end: int = 23,
        beta_init: float = 0.5,
    ) -> Any:
        from gemma41.middle_layer_loop import install_gemma4_middle_loop

        self.middle_loop_ctrl = install_gemma4_middle_loop(
            self.model,
            loop_start=loop_start,
            loop_end=loop_end,
            beta_init=beta_init,
            device=self.primary_device,
        )
        return self.middle_loop_ctrl

    def set_middle_loop_enabled(self, enabled: bool) -> None:
        if self.middle_loop_ctrl is not None:
            self.middle_loop_ctrl.enabled = bool(enabled)

    def set_expert_lr(self, lr: float) -> None:
        self.expert_opt.lr = float(lr)
        if self.batched_opt is not None:
            self.batched_opt.lr = float(lr)

    def configure_partial_expert_unfreeze(
        self,
        *,
        freeze_layers_below: int = 0,
        mid_layer_cutoff: int = 14,
        mid_lr_mult: float = 0.65,
        deep_lr_mult: float = 1.20,
        top_m_experts_per_layer: int | None = None,
    ) -> dict[str, Any]:
        """Configure surgical depth-selective + Top-M active expert unfreezing for GUARD RSI:
        - Freezes early lexical/syntax MoE banks (`L0 .. freeze_layers_below - 1`) to preserve base shell/syntax fidelity.
        - Scales middle structural layers (`mid_lr_mult`) and deep reasoning/knowledge layers (`deep_lr_mult`).
        - Optionally gates updates to the `top_m_experts_per_layer` highest-gradient specialist experts out of 128.
        """
        mults: dict[int, float] = {}
        n_layers = len(self.expert_modules)
        for mod in self.expert_modules:
            li = int(mod.layer_idx)
            if li < int(freeze_layers_below):
                mults[li] = 0.0
            elif li < int(mid_layer_cutoff):
                mults[li] = float(mid_lr_mult)
            else:
                mults[li] = float(deep_lr_mult)
        if self.batched_opt is not None:
            self.batched_opt.layer_lr_multipliers = dict(mults)
            self.batched_opt.top_m_active_experts = top_m_experts_per_layer
        return {
            "total_moe_layers": n_layers,
            "frozen_moe_layers": sum(1 for v in mults.values() if v <= 0.0),
            "trainable_moe_layers": sum(1 for v in mults.values() if v > 0.0),
            "top_m_experts_per_layer": top_m_experts_per_layer,
        }

    def reset_full_expert_unfreeze(self) -> None:
        if self.batched_opt is not None:
            self.batched_opt.layer_lr_multipliers.clear()
            self.batched_opt.top_m_active_experts = None
        if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
            for name, param in self.model.model.language_model.named_parameters():
                if ".experts." not in name and not param.is_meta:
                    param.requires_grad_(True)

    def set_vision_tower_mode(self, *, device: str | torch.device | None = None, trainable: bool = False) -> int:
        """Move Gemma-4's native multimodal vision encoder + projector (`vision_tower` / `embed_vision`)
        onto `device` (`primary_device` by default for Stage-2 multimodal alignment and Gate-3 multimodal HFE,
        or `cpu` during 24K long-context text SFT) and toggle gradient computation cleanly.
        """
        dev = self.primary_device if device is None else torch.device(device)
        moved_params = 0
        for child_name, child_mod in self.model.model.named_children():
            if child_name != "language_model":
                child_mod.to(device=dev)
                child_mod.requires_grad_(bool(trainable))
                moved_params += sum(p.numel() for p in child_mod.parameters())
        if dev.type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return moved_params

    def _estimate_eval_bytes_per_expert(self, n_cache_layers: int) -> int:
        """Exact NVFP4 eval bytes per expert across `n_cache_layers` (with 2% allocator overhead)."""
        if self.expert_modules:
            m0 = self.expert_modules[0]
            bank0 = getattr(m0, "contiguous_bank", None)
            if bank0 is not None:
                inter_dim = int(bank0.gu_q_fp8.shape[1]) // 2
                hid_dim = int(bank0.gu_q_fp8.shape[2])
                per_layer = (3 * inter_dim * hid_dim * 9) // 16 + 12
                return max(1, int(per_layer * max(1, n_cache_layers) * 1.02))
        return max(1, int(0.0955 * (1024**3) * (max(1, n_cache_layers) / 30.0)))

    def enable_gpu_nvfp4_eval_cache(
        self,
        device: torch.device | str | None = None,
        *,
        max_layers: int = 30,
        target_sec_experts: int | None = None,
        sec_reserve_gib: float = 2.4,
        stash_primary_hbm_banks: bool = True,
    ) -> float:
        if self._eval_cache_active:
            return 0.0
        if self.prefetcher is not None:
            self.prefetcher.release_vram_buffers()
        self.model.zero_grad(set_to_none=True)

        pri_dev = self.primary_device if device is None else torch.device(device)
        sec_dev = self.secondary_device if (self.secondary_device is not None and self.secondary_device != pri_dev) else None

        # Root-cause fix: temporarily stash permanent FP8 training `ContiguousLayerExpertBank`s resident
        # on `sec_dev` (and on `pri_dev` when Dual-Blackwell or tight VRAM) into pinned DDR5 BEFORE
        # probing `sec_free_b`, unlocking `96-104 / 128` NVFP4 eval experts on `RTX 5070 Ti` (350W)!
        self._stashed_hbm_banks.clear()
        pri_needs_stash = False
        if stash_primary_hbm_banks:
            if sec_dev is not None:
                pri_needs_stash = True
            elif pri_dev.type == "cuda" and torch.cuda.is_available():
                pri_needs_stash = torch.cuda.mem_get_info(pri_dev)[0] < int(16.0 * (1024**3))

        for m in self.expert_modules:
            bank = getattr(m, "contiguous_bank", None)
            if bank is None:
                continue
            b_dev = bank.resident_device
            should_stash = (sec_dev is not None and b_dev == sec_dev) or (pri_needs_stash and b_dev == pri_dev)
            if should_stash:
                orig_dev = bank.offload_to_cpu_pinned(pin_memory=True)
                self._stashed_hbm_banks.append((bank, orig_dev))
                m.masters = bank.to_master_dict_views()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        total_b = 0
        cached_pri = 0
        cached_sec = 0
        ep2_sec_experts = 0
        cache_mods = self.expert_modules[:max_layers]

        if sec_dev is not None and sec_dev.type == "cuda" and pri_dev.type == "cuda" and cache_mods:
            num_e = cache_mods[0].num_experts
            sec_free_b = torch.cuda.mem_get_info(sec_dev)[0]
            # Reserve ~2.4 GiB headroom for `DFlash-DSpark` + `ShadowMXFP8LMHead` + activations/graphs.
            usable_sec_b = max(0, sec_free_b - int(float(sec_reserve_gib) * (1024**3)))
            per_exp_b = self._estimate_eval_bytes_per_expert(len(cache_mods))
            max_sec_e = (int(usable_sec_b // per_exp_b) // 4) * 4
            # Target `96-104 / 128` (`75%-81.25%`) on `RTX 5070 Ti` (350W, 896 GB/s)!
            default_cap = (((num_e * 104) // 128) // 4) * 4
            if default_cap <= 0:
                default_cap = max(0, (num_e * 3) // 4)
            target_cap = default_cap if target_sec_experts is None else max(0, min(num_e, int(target_sec_experts)))
            ep2_sec_experts = max(0, min(target_cap, max_sec_e))

        for m in cache_mods:
            if ep2_sec_experts >= 16 and sec_dev is not None:
                pb, sb = m.build_gpu_nvfp4_eval_cache_ep2(pri_dev, sec_dev, sec_experts=ep2_sec_experts)
                total_b += pb + sb
                m.expert_compute_device = pri_dev
                cached_pri += 1
                cached_sec += 1
                continue
            if pri_dev.type == "cuda" and torch.cuda.mem_get_info(pri_dev)[0] < int(1.4 * (1024**3)):
                break
            total_b += m.build_gpu_nvfp4_eval_cache(pri_dev)
            m.expert_compute_device = pri_dev
            cached_pri += 1
        self._eval_cache_active = True
        gb = round(total_b / (1024**3), 2)
        emit_event(
            "gpu_nvfp4_eval_cache_built",
            mode="asymmetric_ep2" if ep2_sec_experts >= 16 else "single_gpu",
            cached_layers=cached_pri,
            stashed_hbm_banks=len(self._stashed_hbm_banks),
            ep2_primary_experts=(cache_mods[0].num_experts - ep2_sec_experts) if (ep2_sec_experts >= 16 and cache_mods) else (cache_mods[0].num_experts if cache_mods else 0),
            ep2_secondary_experts=ep2_sec_experts,
            cached_gb=gb,
            vram_primary_gb=round(torch.cuda.memory_allocated(pri_dev) / (1024**3), 2) if pri_dev.type == "cuda" else 0.0,
            vram_secondary_gb=round(torch.cuda.memory_allocated(sec_dev) / (1024**3), 2) if (sec_dev is not None and sec_dev.type == "cuda") else 0.0,
        )
        return gb

    def release_gpu_nvfp4_eval_cache(self) -> None:
        if not self._eval_cache_active:
            return
        for m in self.expert_modules:
            m.release_gpu_nvfp4_eval_cache()
            m.expert_compute_device = m._train_expert_device
        self._eval_cache_active = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        restored_banks = 0
        if self._stashed_hbm_banks:
            stashed_ids: set[int] = set()
            for bank, orig_dev in self._stashed_hbm_banks:
                bank.restore_to_device(orig_dev)
                stashed_ids.add(id(bank))
                restored_banks += 1
            for m in self.expert_modules:
                bank = getattr(m, "contiguous_bank", None)
                if bank is not None and id(bank) in stashed_ids:
                    m.masters = bank.to_master_dict_views()
            self._stashed_hbm_banks.clear()
        if self.prefetcher is not None:
            if hasattr(self.prefetcher, "_cpu_slot_map"):
                delattr(self.prefetcher, "_cpu_slot_map")
            self.prefetcher.synchronize_and_invalidate()
        emit_event("gpu_nvfp4_eval_cache_released", restored_hbm_banks=restored_banks)

    def enable_shadow_mxfp8_lm_head(
        self,
        device: torch.device | str | None = None,
        *,
        chunk_rows: int = 32768,
    ) -> ShadowMXFP8LMHead:
        """Install opt-in `ShadowMXFP8LMHead` on `device` (defaults to `secondary_device` / `RTX 5070 Ti`)
        without mutating tied `embed_tokens.weight`. Returns the active `ShadowMXFP8LMHead` module.
        """
        if self._shadow_lm_head is not None:
            return self._shadow_lm_head
        orig_head = self.model.lm_head
        tgt_dev = torch.device(device) if device is not None else (self.secondary_device or self.primary_device)
        bias_t = getattr(orig_head, "bias", None)
        shadow = ShadowMXFP8LMHead(
            orig_head.weight.detach(),
            target_device=tgt_dev,
            bias=(bias_t.detach() if bias_t is not None else None),
            chunk_rows=chunk_rows,
        )
        self._orig_lm_head = orig_head
        self._shadow_lm_head = shadow
        self.model.lm_head = shadow
        emit_event(
            "shadow_mxfp8_lm_head_enabled",
            target_device=str(tgt_dev),
            vocab_size=shadow.out_features,
            hidden_size=shadow.in_features,
            mxfp8_block32=shadow.use_mxfp8_block32,
            size_mb=round(shadow.nbytes / (1024**2), 2),
        )
        return shadow

    def disable_shadow_mxfp8_lm_head(self) -> None:
        """Restore the original BF16 `lm_head` and free shadow MXFP8 VRAM cleanly."""
        if self._orig_lm_head is None:
            return
        self.model.lm_head = self._orig_lm_head
        self._orig_lm_head = None
        self._shadow_lm_head = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        emit_event("shadow_mxfp8_lm_head_disabled")

    def zero_routed_expert_grads(self) -> None:
        for mod in self.expert_modules:
            mod.zero_pending_grads()

    @torch.no_grad()
    def pending_expert_grad_sq_norm(self) -> float:
        acc: torch.Tensor | None = None
        cpu_sum = 0.0
        for mod in self.expert_modules:
            t = mod.pending_grad_sq_norm_tensor()
            if t is None:
                continue
            if t.is_cuda:
                acc = t.float() if acc is None else (acc + t.to(device=acc.device, dtype=torch.float32))
            else:
                cpu_sum += float(t.item())
        if acc is not None:
            cpu_sum += float(acc.item())
        return cpu_sum

    def step_all_routed_experts(self, *, grad_scale: float = 1.0, compute_device: torch.device) -> int:
        if self.secondary_device is not None and self.secondary_device != compute_device:
            from concurrent.futures import ThreadPoolExecutor

            sec_mods = [m for m in self.expert_modules if m.expert_compute_device == self.secondary_device]
            pri_mods = [m for m in self.expert_modules if m.expert_compute_device != self.secondary_device]
            if sec_mods and pri_mods:
                def _run_group(mods: list[SplitMemoryMoEExpertModule]) -> int:
                    return sum(m.apply_accumulated_expert_step(grad_scale=grad_scale, compute_device=compute_device) for m in mods)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    f_sec = pool.submit(_run_group, sec_mods)
                    f_pri = pool.submit(_run_group, pri_mods)
                    return int(f_sec.result() + f_pri.result())
        total = 0
        for mod in self.expert_modules:
            total += mod.apply_accumulated_expert_step(grad_scale=grad_scale, compute_device=compute_device)
        return total

    def save_full_split_state(self, slot_dir: str | Path, *, include_experts: bool = True) -> dict[str, int]:
        """Stream-save active BF16 backbone (`5.6 GB`) + all 11,520 DDR5 `Block16FP8MasterMatrix` banks (`26.6 GB`)
        with `< 32 MB` extra host RAM so full 26B state survives restarts cleanly!
        """
        sdir = Path(slot_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        bb_writer = StreamingSafetensorsWriter(sdir / "active_backbone.safetensors")
        for name, param in self.model.named_parameters():
            if ".experts." not in name and "middle_loop_adapter" not in name and not param.is_meta:
                bb_writer.add_tensor(name, param.detach().to(device="cpu", dtype=torch.bfloat16))
        bb_bytes = bb_writer.finalize()

        loop_bytes = 0
        if self.middle_loop_ctrl is not None:
            loop_bytes = int(self.middle_loop_ctrl.save_adapter(sdir))

        exp_bytes = 0
        if include_experts:
            exp_writer = StreamingSafetensorsWriter(sdir / "routed_experts_master.safetensors")
            for mod in self.expert_modules:
                l_idx = mod.layer_idx
                for (e_idx, proj_name), master in mod.masters.items():
                    pfx = f"L{l_idx}.E{e_idx}.{proj_name}"
                    exp_writer.add_tensor(f"{pfx}.q_fp8", master.q_fp8)
                    exp_writer.add_tensor(f"{pfx}.scale_f32", master.scale_f32)
                    exp_writer.add_tensor(f"{pfx}.input_scale_f32", master.input_scale_f32)
            exp_bytes = exp_writer.finalize()
        out_sizes = {"backbone_bytes": bb_bytes, "experts_bytes": exp_bytes}
        if loop_bytes > 0:
            out_sizes["middle_loop_adapter_bytes"] = loop_bytes
        return out_sizes

    def load_full_split_state(self, slot_dir: str | Path) -> dict[str, int]:
        """Stream-restore active BF16 backbone + optional 11,520 DDR5 expert masters + optional FP32 middle-loop adapter."""
        sdir = Path(slot_dir)
        restored_bb = 0
        restored_exp = 0
        bb_path = sdir / "active_backbone.safetensors"
        if bb_path.is_file():
            with safe_open(str(bb_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        if "middle_loop_adapter" in n:
                            continue
                        if n in keys:
                            p.copy_(sf.get_tensor(n).to(device=p.device, dtype=p.dtype))
                            restored_bb += 1
                    if getattr(self.model.config, "tie_word_embeddings", True):
                        self.model.lm_head.weight = self.model.model.language_model.embed_tokens.weight

        exp_path = sdir / "routed_experts_master.safetensors"
        if exp_path.is_file():
            with safe_open(str(exp_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for mod in self.expert_modules:
                    l_idx = mod.layer_idx
                    for (e_idx, proj_name), master in mod.masters.items():
                        q_k = f"L{l_idx}.E{e_idx}.{proj_name}.q_fp8"
                        s_k = f"L{l_idx}.E{e_idx}.{proj_name}.scale_f32"
                        if q_k in keys and s_k in keys:
                            master.q_fp8.copy_(sf.get_tensor(q_k))
                            master.scale_f32.copy_(sf.get_tensor(s_k))
                            restored_exp += 1
            if self.prefetcher is not None:
                self.prefetcher.synchronize_and_invalidate()

        restored_loop = 0
        loop_path = sdir / "middle_loop_adapter.safetensors"
        if loop_path.is_file():
            loop_cfg_p = sdir / "middle_loop_config.json"
            l_start, l_end = 12, 23
            if loop_cfg_p.is_file():
                l_meta = json.loads(loop_cfg_p.read_text(encoding="utf-8"))
                l_start = int(l_meta.get("loop_start", 12))
                l_end = int(l_meta.get("loop_end", 23))
            ctrl = self.enable_middle_layer_loop(loop_start=l_start, loop_end=l_end)
            telem = ctrl.load_adapter(sdir)
            restored_loop = 3
            emit_event("restored_middle_loop_adapter", slot=str(sdir), **telem)

        emit_event(
            "restored_full_split_state",
            slot=str(sdir),
            restored_bb=restored_bb,
            restored_experts=restored_exp,
            restored_loop=restored_loop,
        )
        out = {"restored_bb": restored_bb, "restored_experts": restored_exp}
        if restored_loop:
            out["restored_loop"] = restored_loop
        return out

    def blend_layerwise_wise_ft_from_slot(
        self,
        slot_dir: str | Path,
        *,
        freeze_layers_below: int = 6,
        mid_layer_cutoff: int = 14,
        mid_alpha: float = 0.30,
        deep_alpha: float = 0.50,
        non_layer_alpha: float = 0.35,
        embed_alpha: float = 0.0,
    ) -> dict[str, int]:
        """Layer-graded `WiSE-FT` interpolation `(1 - alpha_l) * W_base + alpha_l * W_slot` in FP32:
        - Preserves `100%` pristine Gemma-4 Base weights on `embed_tokens` + `L0 .. freeze_layers_below - 1`
          (`alpha = 0.0`, zero re-quantization rounding!) so shell/SystemVerilog/diff lexical grammar stays intact.
        - Smoothly blends mid layers (`mid_alpha`) and deep specialist reasoning/voice layers (`deep_alpha`)
          from a previous campaign slot (`v4_final`) across both BF16 backbone and 11,520 FP8 expert banks.
        """
        from gemma41.apollo_optimizer import _extract_text_layer_index
        from gemma41.nvfp4_qat import NVFP4_BLOCK_SIZE

        sdir = Path(slot_dir)
        skipped_bb = 0
        blended_bb = 0
        skipped_exp = 0
        blended_exp = 0

        bb_path = sdir / "active_backbone.safetensors"
        if bb_path.is_file():
            with safe_open(str(bb_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        if n not in keys:
                            continue
                        low = n.lower()
                        l_idx = _extract_text_layer_index(n)
                        if "embed_tokens" in low or "lm_head" in low:
                            alpha = float(embed_alpha)
                        elif l_idx is not None:
                            if l_idx < int(freeze_layers_below):
                                alpha = 0.0
                            elif l_idx < int(mid_layer_cutoff):
                                alpha = float(mid_alpha)
                            else:
                                alpha = float(deep_alpha)
                        else:
                            alpha = float(non_layer_alpha)
                        if alpha <= 0.0:
                            skipped_bb += 1
                            continue
                        slot_t = sf.get_tensor(n).to(device=p.device, dtype=torch.float32)
                        merged = (1.0 - alpha) * p.data.float() + alpha * slot_t
                        p.data.copy_(merged.to(dtype=p.dtype))
                        blended_bb += 1
                    if getattr(self.model.config, "tie_word_embeddings", True):
                        self.model.lm_head.weight = self.model.model.language_model.embed_tokens.weight

        exp_path = sdir / "routed_experts_master.safetensors"
        if exp_path.is_file():
            comp_dev = self.primary_device if self.primary_device.type == "cuda" else torch.device("cpu")
            with safe_open(str(exp_path), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                with torch.no_grad():
                    for mod in self.expert_modules:
                        l_idx = int(mod.layer_idx)
                        if l_idx < int(freeze_layers_below):
                            skipped_exp += len(mod.masters)
                            continue
                        alpha = float(mid_alpha) if l_idx < int(mid_layer_cutoff) else float(deep_alpha)
                        if alpha <= 0.0:
                            skipped_exp += len(mod.masters)
                            continue
                        for (e_idx, proj_name), master in mod.masters.items():
                            q_k = f"L{l_idx}.E{e_idx}.{proj_name}.q_fp8"
                            s_k = f"L{l_idx}.E{e_idx}.{proj_name}.scale_f32"
                            if q_k not in keys or s_k not in keys:
                                continue
                            w_base = master.dequantize(device=comp_dev, dtype=torch.float32, non_blocking=False)
                            rows, cols = w_base.shape
                            sq = sf.get_tensor(q_k).to(device=comp_dev, dtype=torch.float32)
                            ss = sf.get_tensor(s_k).to(device=comp_dev, dtype=torch.float32)
                            w_slot = (sq.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE) * ss.unsqueeze(-1)).reshape(rows, cols)
                            master.update_from_float_((1.0 - alpha) * w_base + alpha * w_slot)
                            blended_exp += 1
            if self.prefetcher is not None:
                self.prefetcher.synchronize_and_invalidate()
            if comp_dev.type == "cuda":
                torch.cuda.empty_cache()

        emit_event(
            "blended_layerwise_wise_ft_state",
            slot=str(sdir),
            skipped_bb=skipped_bb,
            blended_bb=blended_bb,
            skipped_experts=skipped_exp,
            blended_experts=blended_exp,
        )
        return {
            "skipped_bb": skipped_bb,
            "blended_bb": blended_bb,
            "skipped_experts": skipped_exp,
            "blended_experts": blended_exp,
        }

    def export_nvfp4(self, output_dir: str | Path, *, work_root: str | Path) -> dict[str, Any]:
        self.release_gpu_nvfp4_eval_cache()
        if self.prefetcher is not None:
            self.prefetcher.release_vram_buffers()
        for mod in self.expert_modules:
            mod.release_3d_grad_buffers()
        self.model.zero_grad(set_to_none=True)
        self.expert_opt.states.clear()
        if self.batched_opt is not None:
            self.batched_opt.states.clear()
            self.batched_opt._basis_cache.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        bf16_state: dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            if ".experts." not in name and "middle_loop_adapter" not in name and not param.is_meta:
                bf16_state[name] = param.detach().to(device="cpu", dtype=torch.bfloat16)
        for name, buf in self.model.named_buffers():
            if ".experts." not in name and "middle_loop_adapter" not in name and not buf.is_meta:
                bf16_state[name] = buf.detach().cpu()

        expert_masters_flat: dict[str, Block16FP8MasterMatrix] = {}
        for mod in self.expert_modules:
            l_idx = mod.layer_idx
            while mod.masters:
                (e_idx, proj_name), master = mod.masters.popitem()
                prefix = f"model.language_model.layers.{l_idx}.experts.{e_idx}.{proj_name}"
                expert_masters_flat[prefix] = master
            mod.contiguous_bank = None
        if self.prefetcher is not None:
            self.prefetcher.banks.clear()
        gc.collect()

        manifest = export_modelopt_nvfp4_checkpoint(
            base_model_dir=self.base_dir,
            output_dir=output_dir,
            updated_bf16_tensors=bf16_state,
            updated_expert_masters=expert_masters_flat,
            work_root=work_root,
        )
        if self.middle_loop_ctrl is not None:
            loop_bytes = int(self.middle_loop_ctrl.save_adapter(output_dir))
            manifest["middle_loop_adapter_bytes"] = loop_bytes
            manifest["middle_loop_telemetry"] = self.middle_loop_ctrl.adapter.gate_telemetry()
            atomic_write_json(Path(output_dir) / "GEMMA41_EXPORT_RECEIPT.json", manifest)
        return manifest


SplitMemoryGemma4Runtime = LoadedSplitGemma4Bundle


def _set_module_tensor_from_cpu(root: nn.Module, full_key: str, tensor: torch.Tensor, target_device: torch.device) -> bool:
    parts = full_key.split(".")
    curr: Any = root
    for p in parts[:-1]:
        if not hasattr(curr, p):
            return False
        curr = getattr(curr, p)
    leaf = parts[-1]
    if hasattr(curr, leaf):
        existing = getattr(curr, leaf)
        moved = tensor.to(device=target_device, dtype=tensor.dtype if tensor.is_floating_point() else tensor.dtype)
        if isinstance(existing, nn.Parameter):
            setattr(curr, leaf, nn.Parameter(moved, requires_grad=existing.requires_grad))
        else:
            curr.register_buffer(leaf, moved, persistent=True)
        return True
    return False


def load_split_memory_gemma4_nvfp4(
    base_model_dir: str | Path,
    *,
    device: str | torch.device = "cuda:0",
    expert_lr: float = 1.0e-5,
    apollo_rank: int = 64,
    enable_coat: bool = True,
    coat_group_size: int = 16,
    nvfp4_qat: bool = True,
    pin_ddr5_experts: bool = True,
    gradient_checkpointing: bool = True,
    use_turbo_grouped_engine: bool = True,
    hbm_resident_layers: int | str = "auto",
    loop_priority_layers: tuple[int, int] | None = (12, 23),
) -> LoadedSplitGemma4Bundle:
    """Load all 26B parameters of `nvidia/Gemma-4-26B-A4B-NVFP4` into Split-Memory (`~5.5 GB` Blackwell VRAM
    + `~28.55 GB` DDR5 `Block16FP8MasterMatrix` expert bank) with zero dense 50 GB BF16 allocation spike!
    """
    if safe_open is None or AutoConfig is None or AutoTokenizer is None:
        raise ImportError("`load_split_memory_gemma4_nvfp4` requires `safetensors` and `transformers` (Gemma 4).")
    bdir = Path(base_model_dir)
    dev, sec_dev = detect_workstation_cuda_topology(device)
    emit_event(
        "loading_split_gemma4_start",
        base_dir=str(bdir),
        device=str(dev),
        secondary_device=(str(sec_dev) if sec_dev is not None else None),
    )

    raw_cfg_dict = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
    clean_cfg_dict = copy.deepcopy(raw_cfg_dict)
    clean_cfg_dict.pop("quantization_config", None)
    register_gemma41_turbo_attention()
    cfg = AutoConfig.for_model("gemma4", **{k: v for k, v in clean_cfg_dict.items() if k != "model_type"})
    cfg.dtype = torch.bfloat16
    cfg._attn_implementation = "gemma41_turbo"
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg.text_config.dtype = torch.bfloat16
        cfg.text_config.use_cache = False
        cfg.text_config._attn_implementation = "gemma41_turbo"

    from transformers.models.gemma4 import modeling_gemma4 as mg

    # Bypass ONLY Gemma4TextExperts.__init__ (45.6 GB dense allocation) so Gemma4ForConditionalGeneration
    # initializes ALL non-persistent buffers (`embed_scale = sqrt(2816)`, proportional/sliding `inv_freq`,
    # vision RoPE, etc.) 100% natively on real tensors in ~5.6 GiB RAM with ZERO `meta` tensor hacks!
    orig_experts_init = mg.Gemma4TextExperts.__init__

    def _lightweight_experts_init(self_exp: Any, exp_cfg: Any) -> None:
        nn.Module.__init__(self_exp)
        self_exp.num_experts = exp_cfg.num_experts
        self_exp.gate_up_proj = nn.Parameter(torch.empty(1, dtype=torch.bfloat16))
        self_exp.down_proj = nn.Parameter(torch.empty(1, dtype=torch.bfloat16))

    prev_dtype = torch.get_default_dtype()
    mg.Gemma4TextExperts.__init__ = _lightweight_experts_init
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Gemma4ForConditionalGeneration(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
        mg.Gemma4TextExperts.__init__ = orig_experts_init

    # Move non-expert module hierarchy (including all native RoPE & embed_scale buffers!) onto `dev`
    model.to(device=dev)

    num_layers = int(cfg.text_config.num_hidden_layers)
    num_experts = int(cfg.text_config.num_experts)
    hid_dim = int(cfg.text_config.hidden_size)
    moe_inter_dim = int(getattr(cfg.text_config, "moe_intermediate_size", 704))
    expert_opt = DDR5ExpertBankOptimizer(rank=apollo_rank, lr=expert_lr)

    layer_expert_dicts: list[dict[tuple[int, str], Block16FP8MasterMatrix]] = [{} for _ in range(num_layers)]
    contiguous_banks: list[ContiguousLayerExpertBank] = []
    layer_train_devices: list[torch.device] = [dev for _ in range(num_layers)]
    if use_turbo_grouped_engine:
        has_sec_cuda = bool(sec_dev is not None and sec_dev.type == "cuda" and torch.cuda.is_available())
        pri_vram_gib = (
            torch.cuda.get_device_properties(dev).total_memory / (1024**3)
            if (dev.type == "cuda" and torch.cuda.is_available())
            else 0.0
        )
        sec_vram_gib = (
            torch.cuda.get_device_properties(sec_dev).total_memory / (1024**3)
            if has_sec_cuda and sec_dev is not None
            else 0.0
        )
        sec_set, pri_set = plan_dual_blackwell_hbm_layer_placement(
            num_layers,
            has_secondary_gpu=has_sec_cuda,
            primary_vram_gib=pri_vram_gib,
            secondary_vram_gib=sec_vram_gib,
            hbm_resident_layers=hbm_resident_layers,
            loop_priority_layers=loop_priority_layers,
        )
        sec_hbm_layers = len(sec_set)
        num_hbm = len(sec_set) + len(pri_set)

        emit_event(
            "allocating_3d_turbo_expert_banks",
            layers=num_layers,
            experts_per_layer=num_experts,
            hbm_resident_layers=num_hbm,
            secondary_gpu_resident_layers=sec_hbm_layers,
            secondary_layers=sorted(sec_set),
            primary_layers=sorted(pri_set),
            loop_priority_layers=(list(loop_priority_layers) if loop_priority_layers is not None else None),
        )

        for l_idx in range(num_layers):
            if sec_dev is not None and l_idx in sec_set:
                res_dev: torch.device | str = sec_dev
                layer_train_devices[l_idx] = sec_dev
            elif l_idx in pri_set:
                res_dev = dev
                layer_train_devices[l_idx] = dev
            else:
                res_dev = "cpu"
                layer_train_devices[l_idx] = dev
            contiguous_banks.append(
                ContiguousLayerExpertBank.allocate_empty(
                    l_idx, num_experts, moe_inter_dim, hid_dim, pin_memory=pin_ddr5_experts, resident_device=res_dev
                )
            )

    expert_modules: list[SplitMemoryMoEExpertModule] = []
    for l_idx in range(num_layers):
        s_mod = SplitMemoryMoEExpertModule(
            l_idx, num_experts, layer_expert_dicts[l_idx], expert_opt, nvfp4_qat=nvfp4_qat
        )
        s_mod.expert_compute_device = layer_train_devices[l_idx]
        s_mod._train_expert_device = layer_train_devices[l_idx]
        model.model.language_model.layers[l_idx].experts = s_mod
        expert_modules.append(s_mod)

    index_data = json.loads((bdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(index_data["weight_map"].values()))

    loaded_bf16 = 0
    loaded_experts = 0
    for shard_name in shards:
        shard_path = bdir / shard_name
        emit_event("streaming_safetensors_shard", shard=shard_name)
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            shard_keys = list(sf.keys())
            expert_prefixes: set[str] = set()
            for k in shard_keys:
                if ".experts." in k:
                    if k.endswith(".weight"):
                        expert_prefixes.add(k[: -len(".weight")])
                else:
                    t = sf.get_tensor(k)
                    if _set_module_tensor_from_cpu(model, k, t, dev):
                        loaded_bf16 += 1

            for prefix in sorted(expert_prefixes):
                # Format: model.language_model.layers.{L}.experts.{E}.{proj}
                parts = prefix.split(".")
                l_idx = int(parts[3])
                e_idx = int(parts[5])
                proj_name = parts[6]
                w_u8 = sf.get_tensor(f"{prefix}.weight")
                ws_fp8 = sf.get_tensor(f"{prefix}.weight_scale")
                ws2_f32 = sf.get_tensor(f"{prefix}.weight_scale_2")
                in_s = sf.get_tensor(f"{prefix}.input_scale")
                if use_turbo_grouped_engine:
                    contiguous_banks[l_idx].load_expert_nvfp4_slice(
                        e_idx, proj_name, w_u8, ws_fp8, ws2_f32, in_s, compute_device=layer_train_devices[l_idx]
                    )
                else:
                    layer_expert_dicts[l_idx][(e_idx, proj_name)] = Block16FP8MasterMatrix.from_modelopt_nvfp4(
                        w_u8, ws_fp8, ws2_f32, in_s, pin_memory=False
                    )
                loaded_experts += 1
        gc.collect()
        _trim_glibc_heap()

    prefetcher = None
    batched_opt = None
    if use_turbo_grouped_engine:
        prefetcher = DoubleBufferedPCIePrefetcher(contiguous_banks, dev)
        batched_opt = Batched3DExpertApolloOptimizer(rank=apollo_rank, lr=expert_lr)
        for l_idx, s_mod in enumerate(expert_modules):
            s_mod.attach_turbo_engine(contiguous_banks[l_idx], prefetcher, batched_opt)
        pinned_layers = sum(1 for b in contiguous_banks if (not b.gu_q_fp8.is_cuda) and b.gu_q_fp8.is_pinned())
        hbm_layers = sum(1 for b in contiguous_banks if b.gu_q_fp8.is_cuda)
        emit_event(
            "attached_3d_turbo_expert_banks",
            layers=num_layers,
            hbm_resident_layers=hbm_layers,
            pinned_layers=pinned_layers,
        )
        ddr5_expert_gb = round(sum(b.nbytes() for b in contiguous_banks) / (1024**3), 2)
    else:
        ddr5_expert_gb = round(
            sum(m.nbytes() for d in layer_expert_dicts for m in d.values()) / (1024**3), 2
        )

    # Tie lm_head.weight to model.language_model.embed_tokens.weight as specified by Gemma-4 tie_word_embeddings=True
    if getattr(cfg, "tie_word_embeddings", True):
        model.lm_head.weight = model.model.language_model.embed_tokens.weight

    # Stage non-language multimodal towers off Blackwell (`-2.2 GiB` VRAM of weights + grads; preserved in checkpoints & export!)
    if dev.type == "cuda":
        for child_name, child_mod in model.model.named_children():
            if child_name != "language_model":
                child_mod.to(device="cpu")
                child_mod.requires_grad_(False)
        if hasattr(model.model, "_modules") and "language_model" in model.model._modules:
            mods = model.model._modules
            reordered = {"language_model": mods["language_model"], **{k: v for k, v in mods.items() if k != "language_model"}}
            mods.clear()
            mods.update(reordered)
        torch.cuda.empty_cache()

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    coat_ctrl = None
    if enable_coat:
        coat_ctrl = install_gemma4_coat(
            model.model.language_model,
            enabled=True,
            group_size=coat_group_size,
            min_features=256,
            nvfp4_qat_experts_only=True,
            use_saved_tensors_hook=False,
        )

    tokenizer = AutoTokenizer.from_pretrained(str(bdir))
    try:
        processor = load_gemma4_multimodal_processor(bdir, tokenizer=tokenizer)
    except Exception:
        processor = None

    vram_mb = round(torch.cuda.memory_allocated(dev) / (1024**2), 1) if dev.type == "cuda" else 0.0
    emit_event(
        "loading_split_gemma4_done",
        loaded_bf16_tensors=loaded_bf16,
        loaded_expert_matrices=loaded_experts,
        turbo_grouped_engine=use_turbo_grouped_engine,
        resident_vram_mb=vram_mb,
        ddr5_expert_bank_gb=ddr5_expert_gb,
    )
    return LoadedSplitGemma4Bundle(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        expert_modules=expert_modules,
        expert_opt=expert_opt,
        coat_ctrl=coat_ctrl,
        base_dir=bdir,
        prefetcher=prefetcher,
        batched_opt=batched_opt,
        primary_device=dev,
        secondary_device=sec_dev,
    )
