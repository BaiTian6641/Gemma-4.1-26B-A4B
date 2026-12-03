"""Zero-Shock Residual-Gated Middle-Layer Recurrence (`L12..L23`) for Tweaked Gemma 4 (`v6_inkling_loop_rsi`).

Architectural Rationale (Approaching Thinking Machines Lab `Inkling 2 Mini` on `Gemma 4 26B-A4B`):
- `Gemma 4 26B-A4B` (`30` layers, `hidden_size = 2816`) repeats five 6-layer Super-Blocks of
  `(5 x sliding_attention + 1 x full_attention)` with global `full_attention` at `L5`, `L11`, `L17`, `L23`, `L29`.
- Looping **`L12..L23` (`12` middle layers = Super-Blocks 2 & 3)** increases effective depth from
  `30 -> 42` layers and effective active compute from `3.8B -> ~5.3B` parameters/token (matching
  `Inkling 2 Mini`'s `~5.4B` effective active compute) at **`0` extra expert memory**:
  1. `L11` (`full_attention`) aggregates global repository/container context into `h_entry`.
  2. Pass 1 runs `L12..L23` on `h_entry` -> `h_pass1` (ending at `L23` `full_attention`).
  3. Pass 2 injects normalized latent residual refinement into `h_entry`:
       `h_tilde = h_entry + beta_inject * RMSNorm_loop(h_pass1 - h_entry)`
     runs `L12..L23` a second time -> `h_pass2`, and merges via a zero-initialized per-channel `tanh` gate:
       `h_out = h_pass1 + tanh(alpha_gate) * (h_pass2 - h_pass1)`
  4. At `step = 0`, `alpha_gate = 0` (`float32`), so `h_out == h_pass1` bit-for-bit (`0.0` forward diff,
     zero loss shock on `v5_omni_rsi_complete`), while `dL / d(alpha_gate) = dL / d(h_out) * (h_pass2 - h_pass1)`
     is immediately non-zero on Step 1 (`0` saddle point).
  5. During `generate(..., use_cache=True)`, Pass 2 maintains an isolated `DynamicCache` (`cache._gemma41_pass2_cache`)
     synchronized to `cache.get_seq_length(loop_end)`, preventing double KV insertion into `main_cache` while
     keeping autoregressive decoding mathematically identical to parallel sequence training.
"""
from __future__ import annotations

import contextlib
import copy
import inspect
import json
from pathlib import Path
import types
from typing import Any, Iterator
import weakref

import torch
from torch import nn
import torch.nn.functional as F

from .common import atomic_write_json, emit_event
from .split_moe_trainer import StreamingSafetensorsWriter


class MiddleLoopAdapter(nn.Module):
    """FP32 residual-injection RMSNorm + zero-initialized per-channel `tanh` gate (`0` loss shock at init)."""

    def __init__(
        self,
        hidden_size: int = 2816,
        *,
        eps: float = 1e-6,
        beta_init: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))
        self.beta_inject = nn.Parameter(torch.tensor(float(beta_init), dtype=torch.float32))
        self.alpha_gate = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.float32))

    def prepare_pass2_entry(self, h_entry: torch.Tensor, h_pass1: torch.Tensor) -> torch.Tensor:
        delta_f32 = h_pass1.float() - h_entry.float()
        inv_rms = torch.rsqrt(delta_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        injected = h_entry.float() + self.beta_inject * (delta_f32 * inv_rms * self.norm_weight)
        return injected.to(dtype=h_entry.dtype)

    def merge_pass2_output(self, h_pass1: torch.Tensor, h_pass2: torch.Tensor) -> torch.Tensor:
        gate = torch.tanh(self.alpha_gate)
        refined_f32 = h_pass1.float() + gate * (h_pass2.float() - h_pass1.float())
        return refined_f32.to(dtype=h_pass1.dtype)

    @torch.no_grad()
    def gate_telemetry(self) -> dict[str, float]:
        g = torch.tanh(self.alpha_gate.detach().float())
        a = self.alpha_gate.detach().float()
        return {
            "alpha_abs_mean": round(float(a.abs().mean().item()), 6),
            "alpha_abs_max": round(float(a.abs().max().item()), 6),
            "tanh_gate_abs_mean": round(float(g.abs().mean().item()), 6),
            "tanh_gate_rms": round(float(g.pow(2).mean().sqrt().item()), 6),
            "beta_inject": round(float(self.beta_inject.detach().float().item()), 6),
            "norm_weight_mean": round(float(self.norm_weight.detach().float().mean().item()), 6),
        }


class Pass2RouterAdapter(nn.Module):
    """Per-layer (`L12..L23`) zero-initialized low-rank MoE router residual adapter active in Pass 2 only.

    Ported from `Loop60` Tier-S (`+6.8 sigma` causal ablation):
      `delta_logits = up(SiLU(down(x)))`
    with `down: hidden_size -> rank` (`rank = 32`) and `up: rank -> num_experts` **zero-initialized**
    so Step-0 forward difference is strictly `0.0` while Step-1 gradient `dL/d(up)` is immediately non-zero.
    """

    def __init__(
        self,
        hidden_size: int = 2816,
        num_experts: int = 128,
        *,
        loop_start: int = 12,
        loop_end: int = 23,
        rank: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.rank = int(rank)

        self.layer_adapters = nn.ModuleDict()
        for li in range(self.loop_start, self.loop_end + 1):
            down = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=torch.float32)
            up = nn.Linear(self.rank, self.num_experts, bias=False, dtype=torch.float32)
            nn.init.kaiming_uniform_(down.weight, a=5.0**0.5)
            nn.init.zeros_(up.weight)
            self.layer_adapters[str(li)] = nn.ModuleDict({"down": down, "up": up})

    def forward(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        key = str(int(layer_idx))
        if key not in self.layer_adapters:
            return torch.zeros(
                (*x.shape[:-1], self.num_experts),
                device=x.device,
                dtype=x.dtype,
            )
        blk = self.layer_adapters[key]
        x_f32 = x.to(device=blk["down"].weight.device, dtype=torch.float32)
        h = F.silu(blk["down"](x_f32))
        delta = blk["up"](h)
        return delta.to(device=x.device, dtype=x.dtype)

    @torch.no_grad()
    def telemetry(self) -> dict[str, float | int]:
        up_max = 0.0
        up_sq_sum = 0.0
        up_n = 0
        down_sq_sum = 0.0
        down_n = 0
        for blk in self.layer_adapters.values():
            uw = blk["up"].weight.detach().float()
            dw = blk["down"].weight.detach().float()
            up_max = max(up_max, float(uw.abs().max().item()))
            up_sq_sum += float(uw.pow(2).sum().item())
            up_n += uw.numel()
            down_sq_sum += float(dw.pow(2).sum().item())
            down_n += dw.numel()
        return {
            "rank": self.rank,
            "num_experts": self.num_experts,
            "num_layers": len(self.layer_adapters),
            "up_abs_max": round(up_max, 6),
            "up_rms": round((up_sq_sum / max(1, up_n)) ** 0.5, 6),
            "down_rms": round((down_sq_sum / max(1, down_n)) ** 0.5, 6),
        }


def _create_pass2_dynamic_cache(main_cache: Any, text_config: Any) -> Any:
    """Instantiate a `DynamicCache` for Pass 2, propagating DDR5 offloading safely across `transformers` versions."""
    from transformers.cache_utils import DynamicCache

    dc_kwargs: dict[str, Any] = {"config": text_config}
    offloading = bool(getattr(main_cache, "offloading", False))
    try:
        sig = inspect.signature(DynamicCache.__init__)
        if "offloading" in sig.parameters:
            dc_kwargs["offloading"] = offloading
        if offloading and "offload_only_non_sliding" in sig.parameters:
            dc_kwargs["offload_only_non_sliding"] = True
    except (TypeError, ValueError):
        pass
    return DynamicCache(**dc_kwargs)


def _mirror_reorder_cache(pass2_cache: Any, beam_idx: torch.Tensor) -> None:
    if hasattr(pass2_cache, "layers"):
        for lyr in pass2_cache.layers:
            if getattr(lyr, "keys", None) is None or getattr(lyr, "values", None) is None:
                continue
            dev_idx = beam_idx.to(device=lyr.keys.device)
            if hasattr(lyr, "batch_select_indices"):
                lyr.batch_select_indices(dev_idx)
            elif hasattr(lyr, "reorder_cache"):
                lyr.reorder_cache(dev_idx)
            else:
                lyr.keys = lyr.keys.index_select(0, dev_idx)
                lyr.values = lyr.values.index_select(0, dev_idx)
    elif hasattr(pass2_cache, "reorder_cache"):
        pass2_cache.reorder_cache(beam_idx)


def _mirror_batch_repeat_interleave(pass2_cache: Any, repeats: int) -> None:
    if hasattr(pass2_cache, "layers"):
        for lyr in pass2_cache.layers:
            if getattr(lyr, "keys", None) is None or getattr(lyr, "values", None) is None:
                continue
            if hasattr(lyr, "batch_repeat_interleave"):
                lyr.batch_repeat_interleave(repeats)
            else:
                lyr.keys = lyr.keys.repeat_interleave(repeats, dim=0)
                lyr.values = lyr.values.repeat_interleave(repeats, dim=0)
    elif hasattr(pass2_cache, "batch_repeat_interleave"):
        pass2_cache.batch_repeat_interleave(repeats)


def _cache_max_seq_len(cache: Any) -> int:
    if hasattr(cache, "layers"):
        best = 0
        for idx, lyr in enumerate(cache.layers):
            if getattr(lyr, "keys", None) is not None:
                best = max(best, int(cache.get_seq_length(idx)))
        return best
    return int(cache.get_seq_length()) if hasattr(cache, "get_seq_length") else 0


def _safe_layer_crop(lyr: Any, max_length: int, *, cur_logical_len: int | None = None) -> None:
    if getattr(lyr, "keys", None) is None or getattr(lyr, "values", None) is None:
        return
    cur_buf_len = int(lyr.keys.shape[-2])
    cur_len = int(getattr(lyr, "cumulative_length", cur_logical_len if cur_logical_len is not None else cur_buf_len))
    if hasattr(lyr, "crop"):
        try:
            lyr.crop(max_length)
            return
        except ValueError:
            if int(max_length) >= 0:
                drop_n = cur_len - int(max_length)
                if drop_n > 0:
                    lyr.crop(-drop_n)
                return
            raise
    target = cur_buf_len - abs(int(max_length)) if int(max_length) < 0 else int(max_length)
    target = max(0, min(target, cur_buf_len))
    lyr.keys = lyr.keys[..., :target, :]
    lyr.values = lyr.values[..., :target, :]
    if hasattr(lyr, "cumulative_length"):
        lyr.cumulative_length = min(int(lyr.cumulative_length), target)


def _mirror_crop_cache(pass2_cache: Any, max_length: int) -> None:
    if hasattr(pass2_cache, "layers"):
        cur_logical = _cache_max_seq_len(pass2_cache)
        for lyr in pass2_cache.layers:
            _safe_layer_crop(lyr, max_length, cur_logical_len=cur_logical)
    elif hasattr(pass2_cache, "crop"):
        try:
            pass2_cache.crop(max_length)
        except ValueError:
            if int(max_length) >= 0:
                drop_n = _cache_max_seq_len(pass2_cache) - int(max_length)
                if drop_n > 0:
                    pass2_cache.crop(-drop_n)
            else:
                raise


def _install_pass2_cache_proxy(main_cache: Any) -> None:
    """Install a zero-reference-cycle proxy mirroring `reorder_cache`, `batch_repeat_interleave`, and `crop`
    from `main_cache` onto `_gemma41_pass2_cache` (uses unbound class methods + `weakref.ref` so `del main_cache`
    immediately frees all GPU KV tensors without waiting for cyclic GC!).
    """
    if main_cache is None or getattr(main_cache, "_gemma41_pass2_proxy_installed", False):
        return

    cache_cls = type(main_cache)
    cache_ref = weakref.ref(main_cache)

    orig_reorder_fn = getattr(cache_cls, "reorder_cache", None)
    if callable(orig_reorder_fn):
        def _proxied_reorder_cache(beam_idx: torch.Tensor) -> Any:
            self_c = cache_ref()
            if self_c is None:
                return None
            res = orig_reorder_fn(self_c, beam_idx)
            p2 = getattr(self_c, "_gemma41_pass2_cache", None)
            if p2 is not None and p2 is not self_c:
                _mirror_reorder_cache(p2, beam_idx)
            return res

        main_cache.reorder_cache = _proxied_reorder_cache

    orig_repeat_fn = getattr(cache_cls, "batch_repeat_interleave", None)
    if callable(orig_repeat_fn):
        def _proxied_batch_repeat_interleave(repeats: int) -> Any:
            self_c = cache_ref()
            if self_c is None:
                return None
            res = orig_repeat_fn(self_c, repeats)
            p2 = getattr(self_c, "_gemma41_pass2_cache", None)
            if p2 is not None and p2 is not self_c:
                _mirror_batch_repeat_interleave(p2, repeats)
            return res

        main_cache.batch_repeat_interleave = _proxied_batch_repeat_interleave

    orig_crop_fn = getattr(cache_cls, "crop", None)
    if callable(orig_crop_fn):
        def _proxied_crop(max_length: int) -> Any:
            self_c = cache_ref()
            if self_c is None:
                return None
            effective_arg = int(max_length)
            try:
                res = orig_crop_fn(self_c, effective_arg)
            except ValueError:
                if effective_arg >= 0:
                    drop_n = _cache_max_seq_len(self_c) - effective_arg
                    if drop_n > 0:
                        effective_arg = -drop_n
                        res = orig_crop_fn(self_c, effective_arg)
                    else:
                        res = None
                else:
                    raise
            p2 = getattr(self_c, "_gemma41_pass2_cache", None)
            if p2 is not None and p2 is not self_c:
                _mirror_crop_cache(p2, effective_arg)
            return res

        main_cache.crop = _proxied_crop

    setattr(main_cache, "_gemma41_pass2_proxy_installed", True)


def _build_cached_block_causal_mask(
    position_ids: torch.Tensor,
    *,
    past_seen_tokens: int,
    q_len: int,
    sliding_window: int | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact bottom-right `[B, 1, q_len, attn_kv_len]` additive causal (+ sliding) mask.

    Workaround for `transformers 5.x` `create_causal_mask` returning `None` when `q_len > 1`
    and `past_seen_tokens > 0` (which otherwise triggers PyTorch SDPA's top-left `is_causal=True`
    alignment and corrupts cached block verification / chunked prefill / `s1` continuation!).
    """
    dev = position_ids.device
    past_n = int(past_seen_tokens)
    q_n = int(q_len)
    if sliding_window is not None and int(sliding_window) > 0:
        sw = int(sliding_window)
        prev_phys = min(past_n, max(0, sw - 1))
        k_start = past_n - prev_phys
    else:
        sw = None
        k_start = 0
    k_pos = torch.arange(k_start, past_n + q_n, device=dev, dtype=torch.long)  # [attn_kv_len]
    # position_ids: [B, q_len]
    diff = position_ids.unsqueeze(-1) - k_pos.view(1, 1, -1)  # [B, q_len, attn_kv_len]
    allowed = diff >= 0
    if sw is not None:
        allowed = allowed & (diff < sw)
    min_val = torch.finfo(dtype).min
    mask = torch.zeros(allowed.shape, device=dev, dtype=dtype)
    mask = mask.masked_fill(~allowed, min_val)
    return mask.unsqueeze(1)


def _sync_or_create_pass2_cache(
    main_cache: Any,
    text_config: Any,
    *,
    loop_start: int,
    loop_end: int,
) -> Any:
    """Return an isolated `DynamicCache` for Pass 2 synchronized to `main_cache` right before `L{loop_start}` runs."""
    _install_pass2_cache_proxy(main_cache)
    expected_prev_len = int(main_cache.get_seq_length(loop_end))
    pass2_cache = getattr(main_cache, "_gemma41_pass2_cache", None)

    if pass2_cache is None or expected_prev_len == 0:
        pass2_cache = _create_pass2_dynamic_cache(main_cache, text_config)
        setattr(main_cache, "_gemma41_pass2_cache", pass2_cache)
        return pass2_cache

    cur_p2_len = int(pass2_cache.get_seq_length(loop_end))
    if cur_p2_len == expected_prev_len:
        return pass2_cache

    if cur_p2_len > expected_prev_len and hasattr(pass2_cache, "crop"):
        _mirror_crop_cache(pass2_cache, expected_prev_len)
        if int(pass2_cache.get_seq_length(loop_end)) == expected_prev_len:
            return pass2_cache

    # Fallback when `main_cache` was populated while loop was disabled and loop was toggled on mid-stream:
    # clone `L{loop_start}..L{loop_end}` layer caches from `main_cache` before Pass 1 mutates them.
    pass2_cache = _create_pass2_dynamic_cache(main_cache, text_config)
    if hasattr(main_cache, "layers") and hasattr(pass2_cache, "layers"):
        for li in range(loop_start, min(loop_end + 1, len(main_cache.layers), len(pass2_cache.layers))):
            src_layer = main_cache.layers[li]
            dst_layer = pass2_cache.layers[li]
            if getattr(src_layer, "keys", None) is not None and getattr(src_layer, "values", None) is not None:
                dst_layer.keys = src_layer.keys.clone()
                dst_layer.values = src_layer.values.clone()
                if hasattr(src_layer, "is_initialized"):
                    dst_layer.is_initialized = bool(src_layer.is_initialized)
                if hasattr(src_layer, "cumulative_length"):
                    dst_layer.cumulative_length = int(src_layer.cumulative_length)
                if hasattr(src_layer, "_sliding_window_tensor"):
                    dst_layer._sliding_window_tensor = copy.deepcopy(src_layer._sliding_window_tensor)
    setattr(main_cache, "_gemma41_pass2_cache", pass2_cache)
    return pass2_cache


class TweakedGemma4MiddleLoopController:
    """Controller managing `L12..L23` middle-layer recurrence on `Gemma4TextModel`."""

    def __init__(
        self,
        language_model: nn.Module,
        *,
        loop_start: int = 12,
        loop_end: int = 23,
        beta_init: float = 0.5,
        device: torch.device | str | None = None,
        enable_pass2_router_adapter: bool = False,
        router_adapter_rank: int = 32,
    ) -> None:
        num_layers = int(language_model.config.num_hidden_layers)
        if not (0 <= loop_start <= loop_end < num_layers):
            raise ValueError(f"Invalid loop range [{loop_start}, {loop_end}] for num_hidden_layers={num_layers}")
        if int(getattr(language_model.config, "num_kv_shared_layers", 0) or 0) > 0:
            first_shared = int(getattr(language_model, "first_kv_shared_layer_idx", num_layers))
            if loop_end >= first_shared:
                raise ValueError(f"loop_end={loop_end} overlaps KV-shared layers starting at {first_shared}")

        self.language_model = language_model
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.enabled = True
        self.forward_calls = 0
        self.capture_5taps: bool = False
        self.last_5taps: dict[str, torch.Tensor] | None = None
        self.spec_loop_hook: Any | None = None
        self._in_pass2: bool = False
        self._router_hook_handles: list[Any] = []
        self.pass2_router_adapter: Pass2RouterAdapter | None = None

        hid_dim = int(language_model.config.hidden_size)
        rms_eps = float(getattr(language_model.config, "rms_norm_eps", 1e-6))
        target_dev = (
            torch.device(device)
            if device is not None
            else next(language_model.parameters()).device
        )

        existing_adapter = getattr(language_model, "middle_loop_adapter", None)
        if isinstance(existing_adapter, MiddleLoopAdapter):
            self.adapter = existing_adapter.to(device=target_dev, dtype=torch.float32)
        else:
            self.adapter = MiddleLoopAdapter(hid_dim, eps=rms_eps, beta_init=beta_init).to(
                device=target_dev, dtype=torch.float32
            )
            language_model.add_module("middle_loop_adapter", self.adapter)

        existing_router_adapter = getattr(self.adapter, "pass2_router_adapter", None)
        if isinstance(existing_router_adapter, Pass2RouterAdapter):
            self.pass2_router_adapter = existing_router_adapter.to(device=target_dev, dtype=torch.float32)
            self._install_router_hooks()
        elif enable_pass2_router_adapter:
            self.enable_router_adapter(rank=router_adapter_rank, device=target_dev)

        if not hasattr(language_model, "_gemma41_orig_forward"):
            language_model._gemma41_orig_forward = language_model.forward  # type: ignore[attr-defined]
        self._install_forward_patch()

    def enable_router_adapter(
        self,
        *,
        rank: int = 32,
        device: torch.device | str | None = None,
    ) -> Pass2RouterAdapter:
        """Attach a zero-initialized `Pass2RouterAdapter` to `L{loop_start}..L{loop_end}` routers (Pass 2 only)."""
        target_dev = (
            torch.device(device)
            if device is not None
            else self.adapter.alpha_gate.device
        )
        num_experts = int(getattr(self.language_model.config, "num_experts", 128) or 128)
        hid_dim = int(self.language_model.config.hidden_size)
        if (
            self.pass2_router_adapter is None
            or self.pass2_router_adapter.rank != int(rank)
            or self.pass2_router_adapter.loop_start != self.loop_start
            or self.pass2_router_adapter.loop_end != self.loop_end
        ):
            self.pass2_router_adapter = Pass2RouterAdapter(
                hidden_size=hid_dim,
                num_experts=num_experts,
                loop_start=self.loop_start,
                loop_end=self.loop_end,
                rank=rank,
            ).to(device=target_dev, dtype=torch.float32)
            self.adapter.add_module("pass2_router_adapter", self.pass2_router_adapter)
        else:
            self.pass2_router_adapter = self.pass2_router_adapter.to(device=target_dev, dtype=torch.float32)
        self._install_router_hooks()
        return self.pass2_router_adapter

    def _remove_router_hooks(self) -> None:
        for h in self._router_hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._router_hook_handles.clear()

    def _install_router_hooks(self) -> None:
        self._remove_router_hooks()
        if self.pass2_router_adapter is None:
            return
        ctrl = self
        layers = getattr(self.language_model, "layers", [])
        for li in range(self.loop_start, min(self.loop_end + 1, len(layers))):
            lyr = layers[li]
            router = getattr(lyr, "router", None)
            if router is None:
                continue
            target_proj = getattr(router, "proj", None)
            if target_proj is None:
                target_proj = getattr(router, "gate", None)
            if target_proj is None and isinstance(router, nn.Linear):
                target_proj = router
            if target_proj is None:
                continue

            def _make_hook(layer_index: int):
                def _router_pass2_hook(
                    _mod: nn.Module,
                    inputs: tuple[Any, ...],
                    output: torch.Tensor,
                ) -> torch.Tensor | None:
                    if not ctrl._in_pass2 or ctrl.pass2_router_adapter is None:
                        return None
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        return None
                    delta = ctrl.pass2_router_adapter(layer_index, inputs[0])
                    return output + delta.to(device=output.device, dtype=output.dtype)

                return _router_pass2_hook

            self._router_hook_handles.append(target_proj.register_forward_hook(_make_hook(li)))

    @contextlib.contextmanager
    def pass2_router_context(self) -> Iterator[None]:
        """Activate `Pass2RouterAdapter` strictly within the enclosed Pass-2 execution scope."""
        prev = self._in_pass2
        self._in_pass2 = True
        try:
            yield
        finally:
            self._in_pass2 = prev

    @property
    def effective_num_layers(self) -> int:
        base_n = int(self.language_model.config.num_hidden_layers)
        return base_n + (self.loop_end - self.loop_start + 1) if self.enabled else base_n

    def _install_forward_patch(self) -> None:
        ctrl = self
        lm_mod = self.language_model
        orig_forward = lm_mod._gemma41_orig_forward  # type: ignore[attr-defined]

        def _looped_gemma4_text_forward(
            self_lm: Any,
            input_ids: torch.LongTensor | None = None,
            attention_mask: Any = None,
            position_ids: torch.LongTensor | None = None,
            cache: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            per_layer_inputs: torch.Tensor | None = None,
            use_cache: bool | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
        ) -> Any:
            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            else:
                kwargs.pop("past_key_values", None)

            if (
                not ctrl.enabled
                or kwargs.get("output_attentions", False)
                or kwargs.get("output_hidden_states", False)
            ):
                return orig_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache=cache,
                    inputs_embeds=inputs_embeds,
                    per_layer_inputs=per_layer_inputs,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    **kwargs,
                )

            from transformers.models.gemma4 import modeling_gemma4 as mg

            if (input_ids is None) ^ (inputs_embeds is not None):
                raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
            if input_ids is not None and per_layer_inputs is not None:
                raise ValueError("You cannot specify per_layer_inputs if input_ids is provided")

            if use_cache is None:
                use_cache = bool(getattr(self_lm.config, "use_cache", False))

            if input_ids is not None:
                inputs_embeds = self_lm.embed_tokens(input_ids)

            if self_lm.hidden_size_per_layer_input:
                if per_layer_inputs is None:
                    per_layer_inputs = self_lm.get_per_layer_inputs(input_ids, inputs_embeds)
                per_layer_inputs = self_lm.project_per_layer_inputs(inputs_embeds, per_layer_inputs)

            if use_cache and cache is None:
                cache = mg.DynamicCache(config=self_lm.config)

            if position_ids is None:
                q_len = int(inputs_embeds.shape[1])
                if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -q_len:]
                    position_ids = position_ids.to(device=inputs_embeds.device)
                else:
                    past_seen_tokens = cache.get_seq_length() if cache is not None else 0
                    position_ids = torch.arange(q_len, device=inputs_embeds.device) + past_seen_tokens
                    position_ids = position_ids.unsqueeze(0)

            past_seen_tokens_for_mask = int(cache.get_seq_length()) if cache is not None else 0
            q_len_for_mask = int(inputs_embeds.shape[1])
            if not isinstance(causal_mask_mapping := attention_mask, dict):
                mask_kwargs = {
                    "config": self_lm.config,
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attention_mask,
                    "cache": cache,
                    "position_ids": position_ids,
                }
                causal_mask_mapping = {
                    "full_attention": mg.create_causal_mask(**mask_kwargs),
                    "sliding_attention": mg.create_sliding_window_causal_mask(**mask_kwargs),
                }
            else:
                causal_mask_mapping = dict(causal_mask_mapping)
            if cache is not None and past_seen_tokens_for_mask > 0 and q_len_for_mask > 1:
                sw_cfg = getattr(self_lm.config, "sliding_window", None)
                if causal_mask_mapping.get("full_attention") is None:
                    causal_mask_mapping["full_attention"] = _build_cached_block_causal_mask(
                        position_ids,
                        past_seen_tokens=past_seen_tokens_for_mask,
                        q_len=q_len_for_mask,
                        sliding_window=None,
                        dtype=inputs_embeds.dtype,
                    )
                if causal_mask_mapping.get("sliding_attention") is None:
                    causal_mask_mapping["sliding_attention"] = _build_cached_block_causal_mask(
                        position_ids,
                        past_seen_tokens=past_seen_tokens_for_mask,
                        q_len=q_len_for_mask,
                        sliding_window=int(sw_cfg) if sw_cfg is not None else None,
                        dtype=inputs_embeds.dtype,
                    )

            hidden_states = inputs_embeds
            position_embeddings = {}
            for layer_type in self_lm.unique_layer_types:
                position_embeddings[layer_type] = self_lm.rotary_emb(hidden_states, position_ids, layer_type)

            shared_kv_states = kwargs.pop("shared_kv_states", None)
            if not isinstance(shared_kv_states, mg.KVSharingDict):
                shared_kv_states = mg.KVSharingDict(shared_kv_states)

            n_total = int(self_lm.config.num_hidden_layers)
            l_start = ctrl.loop_start
            l_end = ctrl.loop_end
            capture_taps = bool(ctrl.capture_5taps)
            tap_l5_idx = min(5, max(0, l_start - 1)) if l_start > 0 else 0
            h_l5: torch.Tensor | None = None

            # 1. Pre-loop stem (`L0 .. l_start - 1`)
            for i in range(0, l_start):
                per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                l_type = self_lm.config.layer_types[i]
                hidden_states = self_lm.layers[i](
                    hidden_states,
                    per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[l_type],
                    attention_mask=causal_mask_mapping[l_type],
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )
                if capture_taps and i == tap_l5_idx:
                    h_l5 = hidden_states

            h_entry = hidden_states
            if capture_taps and h_l5 is None:
                h_l5 = h_entry
            pass2_cache = (
                _sync_or_create_pass2_cache(
                    cache, self_lm.config, loop_start=l_start, loop_end=l_end
                )
                if cache is not None
                else None
            )

            # 2. Pass 1 through middle Super-Blocks (`L{l_start} .. L{l_end}`)
            h_pass1 = h_entry
            for i in range(l_start, l_end + 1):
                per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                l_type = self_lm.config.layer_types[i]
                h_pass1 = self_lm.layers[i](
                    h_pass1,
                    per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[l_type],
                    attention_mask=causal_mask_mapping[l_type],
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

            # 3. Pass 2 latent recurrence through `L{l_start} .. L{l_end}` + zero-shock residual `tanh` merge
            if ctrl.spec_loop_hook is not None:
                hidden_states, h_pass2 = ctrl.spec_loop_hook.run_pass2(
                    lm=self_lm,
                    ctrl=ctrl,
                    h_entry=h_entry,
                    h_pass1=h_pass1,
                    per_layer_inputs=per_layer_inputs,
                    position_embeddings=position_embeddings,
                    causal_mask_mapping=causal_mask_mapping,
                    position_ids=position_ids,
                    main_cache=cache,
                    pass2_cache=pass2_cache,
                    layer_kwargs=kwargs,
                )
            else:
                h_pass2 = ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
                shared_kv_pass2 = mg.KVSharingDict()
                with ctrl.pass2_router_context():
                    for i in range(l_start, l_end + 1):
                        per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                        l_type = self_lm.config.layer_types[i]
                        h_pass2 = self_lm.layers[i](
                            h_pass2,
                            per_layer_input,
                            shared_kv_states=shared_kv_pass2,
                            position_embeddings=position_embeddings[l_type],
                            attention_mask=causal_mask_mapping[l_type],
                            position_ids=position_ids,
                            cache=pass2_cache,
                            **kwargs,
                        )
                hidden_states = ctrl.adapter.merge_pass2_output(h_pass1, h_pass2)
            ctrl.forward_calls += 1

            # 4. Post-loop deep head (`L{l_end + 1} .. L{n_total - 1}`)
            for i in range(l_end + 1, n_total):
                if i == self_lm.first_kv_shared_layer_idx:
                    hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping = (
                        self_lm._maybe_slice_kv_shared_inputs(
                            hidden_states,
                            per_layer_inputs,
                            position_embeddings,
                            causal_mask_mapping,
                            logits_to_keep,
                            cache=cache,
                            **kwargs,
                        )
                    )
                per_layer_input = per_layer_inputs[:, :, i, :] if per_layer_inputs is not None else None
                l_type = self_lm.config.layer_types[i]
                hidden_states = self_lm.layers[i](
                    hidden_states,
                    per_layer_input,
                    shared_kv_states=shared_kv_states,
                    position_embeddings=position_embeddings[l_type],
                    attention_mask=causal_mask_mapping[l_type],
                    position_ids=position_ids,
                    cache=cache,
                    **kwargs,
                )

            if capture_taps:
                ctrl.last_5taps = {
                    "h_L5": h_l5,
                    "h_entry": h_entry,
                    "h_pass1": h_pass1,
                    "h_loop_delta": h_pass2 - h_pass1,
                    "h_final": hidden_states,
                }

            hidden_states = self_lm.norm(hidden_states)
            return mg.Gemma4TextModelOutputWithPast(
                last_hidden_state=hidden_states,
                cache=cache,
                shared_kv_states=shared_kv_states if kwargs.get("return_shared_kv_states", False) else None,
            )

        lm_mod.forward = types.MethodType(_looped_gemma4_text_forward, lm_mod)
        lm_mod._gemma41_middle_loop_ctrl = ctrl  # type: ignore[attr-defined]

    def save_adapter(self, slot_dir: str | Path) -> int:
        sdir = Path(slot_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        writer = StreamingSafetensorsWriter(sdir / "middle_loop_adapter.safetensors")
        writer.add_tensor("norm_weight", self.adapter.norm_weight.detach().to(device="cpu", dtype=torch.float32))
        writer.add_tensor("beta_inject", self.adapter.beta_inject.detach().to(device="cpu", dtype=torch.float32))
        writer.add_tensor("alpha_gate", self.adapter.alpha_gate.detach().to(device="cpu", dtype=torch.float32))
        if self.pass2_router_adapter is not None:
            for li_str, blk in self.pass2_router_adapter.layer_adapters.items():
                writer.add_tensor(
                    f"pass2_router_adapter.{li_str}.down.weight",
                    blk["down"].weight.detach().to(device="cpu", dtype=torch.float32),
                )
                writer.add_tensor(
                    f"pass2_router_adapter.{li_str}.up.weight",
                    blk["up"].weight.detach().to(device="cpu", dtype=torch.float32),
                )
        nbytes = writer.finalize()
        cfg_payload: dict[str, Any] = {
            "loop_start": self.loop_start,
            "loop_end": self.loop_end,
            "effective_num_layers": self.effective_num_layers,
            "enabled": bool(self.enabled),
            "enable_pass2_router_adapter": self.pass2_router_adapter is not None,
            "telemetry": self.adapter.gate_telemetry(),
        }
        if self.pass2_router_adapter is not None:
            cfg_payload["router_adapter_rank"] = int(self.pass2_router_adapter.rank)
            cfg_payload["router_adapter_telemetry"] = self.pass2_router_adapter.telemetry()
        atomic_write_json(sdir / "middle_loop_config.json", cfg_payload)
        return nbytes

    def load_adapter(self, slot_dir: str | Path) -> dict[str, Any]:
        from safetensors import safe_open

        sdir = Path(slot_dir)
        sf_path = sdir / "middle_loop_adapter.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"Missing {sf_path}")
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            with torch.no_grad():
                for pname in ("norm_weight", "beta_inject", "alpha_gate"):
                    if pname in keys:
                        param = getattr(self.adapter, pname)
                        param.copy_(sf.get_tensor(pname).to(device=param.device, dtype=torch.float32))

                router_keys = sorted(k for k in keys if k.startswith("pass2_router_adapter."))
                if router_keys:
                    if self.pass2_router_adapter is None:
                        down_k = next((k for k in router_keys if k.endswith(".down.weight")), None)
                        inferred_rank = int(sf.get_tensor(down_k).shape[0]) if down_k is not None else 32
                        self.enable_router_adapter(rank=inferred_rank)
                    assert self.pass2_router_adapter is not None
                    for li_str, blk in self.pass2_router_adapter.layer_adapters.items():
                        dk = f"pass2_router_adapter.{li_str}.down.weight"
                        uk = f"pass2_router_adapter.{li_str}.up.weight"
                        if dk in keys:
                            p = blk["down"].weight
                            p.copy_(sf.get_tensor(dk).to(device=p.device, dtype=torch.float32))
                        if uk in keys:
                            p = blk["up"].weight
                            p.copy_(sf.get_tensor(uk).to(device=p.device, dtype=torch.float32))
        cfg_path = sdir / "middle_loop_config.json"
        if cfg_path.is_file():
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.enabled = bool(meta.get("enabled", True))
        return self.adapter.gate_telemetry()


def install_gemma4_middle_loop(
    model: nn.Module,
    *,
    loop_start: int = 12,
    loop_end: int = 23,
    beta_init: float = 0.5,
    device: torch.device | str | None = None,
    enable_pass2_router_adapter: bool = False,
    router_adapter_rank: int = 32,
) -> TweakedGemma4MiddleLoopController:
    """Idempotently install or return the `TweakedGemma4MiddleLoopController` on a Gemma-4 model."""
    lm = getattr(getattr(model, "model", model), "language_model", None)
    if lm is None:
        raise ValueError("Could not locate `model.language_model` on target Gemma-4 instance.")
    existing = getattr(lm, "_gemma41_middle_loop_ctrl", None)
    if isinstance(existing, TweakedGemma4MiddleLoopController):
        existing.loop_start = int(loop_start)
        existing.loop_end = int(loop_end)
        existing.enabled = True
        if enable_pass2_router_adapter:
            existing.enable_router_adapter(rank=router_adapter_rank, device=device)
        return existing
    ctrl = TweakedGemma4MiddleLoopController(
        lm,
        loop_start=loop_start,
        loop_end=loop_end,
        beta_init=beta_init,
        device=device,
        enable_pass2_router_adapter=enable_pass2_router_adapter,
        router_adapter_rank=router_adapter_rank,
    )
    emit_event(
        "middle_layer_loop_installed",
        loop_start=ctrl.loop_start,
        loop_end=ctrl.loop_end,
        effective_layers=ctrl.effective_num_layers,
        enable_pass2_router_adapter=ctrl.pass2_router_adapter is not None,
        **ctrl.adapter.gate_telemetry(),
    )
    return ctrl
