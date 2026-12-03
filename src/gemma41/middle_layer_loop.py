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

import copy
import json
from pathlib import Path
import types
from typing import Any

import torch
from torch import nn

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


def _sync_or_create_pass2_cache(
    main_cache: Any,
    text_config: Any,
    *,
    loop_start: int,
    loop_end: int,
) -> Any:
    """Return an isolated `DynamicCache` for Pass 2 synchronized to `main_cache` right before `L{loop_start}` runs."""
    from transformers.cache_utils import DynamicCache

    expected_prev_len = int(main_cache.get_seq_length(loop_end))
    pass2_cache = getattr(main_cache, "_gemma41_pass2_cache", None)

    if pass2_cache is None or expected_prev_len == 0:
        pass2_cache = DynamicCache(config=text_config)
        setattr(main_cache, "_gemma41_pass2_cache", pass2_cache)
        return pass2_cache

    cur_p2_len = int(pass2_cache.get_seq_length(loop_end))
    if cur_p2_len == expected_prev_len:
        return pass2_cache

    if cur_p2_len > expected_prev_len and hasattr(pass2_cache, "crop"):
        pass2_cache.crop(expected_prev_len)
        if int(pass2_cache.get_seq_length(loop_end)) == expected_prev_len:
            return pass2_cache

    # Fallback when `main_cache` was populated while loop was disabled and loop was toggled on mid-stream:
    # clone `L{loop_start}..L{loop_end}` layer caches from `main_cache` before Pass 1 mutates them.
    pass2_cache = DynamicCache(config=text_config)
    if hasattr(main_cache, "layers") and hasattr(pass2_cache, "layers"):
        for li in range(loop_start, min(loop_end + 1, len(main_cache.layers), len(pass2_cache.layers))):
            src_layer = main_cache.layers[li]
            dst_layer = pass2_cache.layers[li]
            if getattr(src_layer, "keys", None) is not None and getattr(src_layer, "values", None) is not None:
                dst_layer.keys = src_layer.keys.clone()
                dst_layer.values = src_layer.values.clone()
                if hasattr(src_layer, "is_initialized"):
                    dst_layer.is_initialized = bool(src_layer.is_initialized)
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

        if not hasattr(language_model, "_gemma41_orig_forward"):
            language_model._gemma41_orig_forward = language_model.forward  # type: ignore[attr-defined]
        self._install_forward_patch()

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
                past_seen_tokens = cache.get_seq_length() if cache is not None else 0
                position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
                position_ids = position_ids.unsqueeze(0)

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

            h_entry = hidden_states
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
            h_pass2 = ctrl.adapter.prepare_pass2_entry(h_entry, h_pass1)
            shared_kv_pass2 = mg.KVSharingDict()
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
        nbytes = writer.finalize()
        atomic_write_json(
            sdir / "middle_loop_config.json",
            {
                "loop_start": self.loop_start,
                "loop_end": self.loop_end,
                "effective_num_layers": self.effective_num_layers,
                "enabled": bool(self.enabled),
                "telemetry": self.adapter.gate_telemetry(),
            },
        )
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
        return existing
    ctrl = TweakedGemma4MiddleLoopController(
        lm,
        loop_start=loop_start,
        loop_end=loop_end,
        beta_init=beta_init,
        device=device,
    )
    emit_event(
        "middle_layer_loop_installed",
        loop_start=ctrl.loop_start,
        loop_end=ctrl.loop_end,
        effective_layers=ctrl.effective_num_layers,
        **ctrl.adapter.gate_telemetry(),
    )
    return ctrl
