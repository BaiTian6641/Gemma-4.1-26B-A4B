#!/usr/bin/env python3
"""Phase Q1-Probe: Empirical Causal Attribution of Math & Physics Layers in `Qwen4-35B-A3B-NVFP4` (`Q27.2`).

Measures across all 40 physical layers (`L0..L39`) and all 6 Core 4-layer QSA Super-Blocks
(`L12..15`, `L16..19`, `L20..23`, `L24..27`, `L28..31`, `L32..35`):
  1. Per-layer differential hidden-state curvature `Delta_kappa_l = kappa_l(Math/Physics) - kappa_l(General)`
  2. Per-layer Logit-Lens NLL reduction `Delta_NLL_l` via `lm_head(hyper_connection_mixer(h_l))`
  3. True Causal Super-Block Knock-Out NLL spike comparing Math/Physics derivations vs General Dialogue
  4. Per-layer differential MoE router affinity `A_{l,e}` across all 256 experts (calibrating `Top-16/256`
     specialist subspaces for `Q27` surgical training).

Outputs exact empirically selected Math/Physics sub-loop `[mp_start, mp_end]` + per-layer telemetry JSON.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json

MATH_PHYSICS_PROBES: list[str] = [
    "Derive the optimal repeater spacing l_opt = sqrt(2 * R_b * C_b / (r * c)) that minimizes the distributed Elmore RC delay tau(L) = R_drv*(c*L + C_load) + r*C_load*L + 0.5*r*c*L^2 of a buffered interconnect of length L.",
    "Solve the 2D Poisson equation nabla^2 psi(x, y) = -(rho(x, y) - rho_bar) on [0, W] x [0, H] with homogeneous Neumann boundary conditions dpsi/dn = 0 using the 2D Discrete Cosine Transform eigenvalues omega_u = pi*u/W and omega_v = pi*v/H.",
    "Prove that if M is a doubly-stochastic Birkhoff matrix obtained via Sinkhorn-Knopp scaling, then its largest singular value satisfies ||M||_2 = 1 and any product M_1 M_2 ... M_K remains non-expansive.",
    "Given an OoO processor with L2 miss rate MPKI=12, memory latency L=180 cycles, MSHR=16, ROB=192, derive the Little's Law memory-level parallelism ceiling and effective CPI bottleneck.",
    "For a 2D Kirchhoff resistive power delivery grid with sheet resistance R_sq = 0.095 ohm/sq, stripe width w = 1.6 um, pitch p = 18 um, and current density J = 0.45 mA/um^2, compute the worst-case IR drop and electromigration current density ratio.",
    "Evaluate the definite integral I = integral_0^inf (x^3 / (e^x - 1)) dx using the Riemann zeta function zeta(4) = pi^4 / 90 and Gamma(4) = 6, giving the exact Stefan-Boltzmann constant exponent.",
    "Let A be a real symmetric positive-definite matrix with condition number kappa. Derive the exact convergence rate ((sqrt(kappa) - 1) / (sqrt(kappa) + 1))^k of Conjugate Gradient in the A-norm.",
    "Derive the closed-form Leiserson-Saxe retiming inequality w_r(e) = w(e) + r(v) - r(u) >= 0 and show how a cycle's iteration bound T_inf = max_C (sum d_i / sum w_i) limits achievable Fmax.",
]

GENERAL_DIALOGUE_PROBES: list[str] = [
    "What are three quick, light late-night snacks that won't make you feel heavy before sleep?",
    "I just got back from a rainy walk around the lake and my shoes are soaked. Best way to dry sneakers overnight without ruining the glue?",
    "Compare visiting Kyoto in late autumn versus early spring in terms of crowds, weather, and food.",
    "Write a warm, plain-spoken two-sentence reply thanking a teammate for staying late to review a pull request.",
    "My coffee tastes overly sour from my pour-over this morning. Should I grind finer or lower the water temperature?",
    "Recommend a solid weekend sci-fi novel with sharp world-building and minimal melodrama.",
    "Give a straightforward explanation of why airplane cabin air feels so dry during long flights.",
    "What is a clean way to organize a small home desk when you have two monitors and limited depth?",
]

CORE_SUPERBLOCKS: list[tuple[str, int, int]] = [
    ("SB3_L12_L15", 12, 15),
    ("SB4_L16_L19", 16, 19),
    ("SB5_L20_L23", 20, 23),
    ("SB6_L24_L27", 24, 27),
    ("SB7_L28_L31", 28, 31),
    ("SB8_L32_L35", 32, 35),
]


def _dequant_nvfp4_weight(q_u8: torch.Tensor, ws_fp8: torch.Tensor, ws2: torch.Tensor) -> torch.Tensor:
    """Exact ModelOpt Block-16 NVFP4 E2M1 dequantization -> BF16 `[out, in]`."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=q_u8.device,
        dtype=torch.float32,
    )
    lo = lut[(q_u8 & 0x0F).long()]
    hi = lut[((q_u8 >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(q_u8.shape[0], -1)  # [out, in]
    scales = ws_fp8.float().repeat_interleave(16, dim=-1) * ws2.float()
    return (vals * scales).to(torch.bfloat16)


def _dequant_mxfp8_weight(q_fp8: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 (group_size=32) or per-tensor FP8 weight -> BF16."""
    w = q_fp8.float()
    s = ws.float()
    if s.ndim == 2 and s.shape[1] != w.shape[1]:
        rep = w.shape[1] // s.shape[1]
        s = s.repeat_interleave(rep, dim=-1)
    return (w * s).to(torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser(description="Empirical Causal Math/Physics Layer Attribution Probe for Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_MATH_PHYSICS_LAYER_PROBE.json")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--max-probes", type=int, default=8)
    args = ap.parse_args()

    from safetensors import safe_open
    from transformers import AutoTokenizer
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

    t0 = time.perf_counter()
    cfg_raw = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    c_copy = dict(cfg_raw)
    c_copy.pop("quantization_config", None)
    c_copy["model_type"] = "qwen4_exp"
    c_copy["text_config"] = dict(c_copy["text_config"], model_type="qwen4_exp_text")
    c_copy["vision_config"] = dict(c_copy["vision_config"], model_type="qwen4_exp_vision")
    qcfg = Qwen4ExpConfig(**c_copy)
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)

    idx_obj = json.loads((args.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm: dict[str, str] = idx_obj["weight_map"]

    print(f"[Probe] Instantiating Qwen4ExpTextModel + lm_head on {args.device} (streaming NVFP4 experts per layer)...", flush=True)
    # Build text-only skeleton on meta then materialize non-expert backbone on GPU (~5.4 GB)
    with torch.device("meta"):
        full_m = Qwen4ExpForConditionalGeneration(qcfg)
    lm = full_m.model.language_model
    lm_head = full_m.lm_head

    # Strip 38 GiB Engram table & 64 GiB BF16 dense expert shells BEFORE `to_empty(cuda:0)`
    # so GPU allocation is strictly ~5.4 GB for the non-expert backbone!
    for lyr in lm.layers:
        if getattr(lyr, "ple", None) is not None:
            lyr.ple = None
        if hasattr(lyr, "mlp") and hasattr(lyr.mlp, "experts"):
            lyr.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)
            lyr.mlp.experts.down_proj = torch.nn.Parameter(torch.empty(0), requires_grad=False)

    # Group non-expert keys by shard file
    shard_handles: dict[str, Any] = {}
    def _get_tensor(k: str, dev: str = "cpu") -> torch.Tensor:
        fn = wm[k]
        if fn not in shard_handles:
            shard_handles[fn] = safe_open(str(args.model_dir / fn), framework="pt", device="cpu")
        return shard_handles[fn].get_tensor(k).to(dev)

    # Materialize backbone parameters (excluding 256 routed experts & sharded Engram ngram table)
    base_params: dict[str, torch.Tensor] = {}
    for name, _ in list(lm.named_parameters()) + list(lm.named_buffers()):
        full_k = f"model.language_model.{name}"
        if ".mlp.experts." in full_k or "ngram_embedding" in full_k or ".ple." in full_k:
            continue
        if full_k in wm:
            t = _get_tensor(full_k, args.device)
            if f"{full_k}_scale" in wm and f"{full_k}_scale_2" not in wm:
                t = _dequant_mxfp8_weight(t, _get_tensor(f"{full_k}_scale", args.device))
            elif f"{full_k}_scale" in wm and f"{full_k}_scale_2" in wm:
                t = _dequant_nvfp4_weight(t, _get_tensor(f"{full_k}_scale", args.device), _get_tensor(f"{full_k}_scale_2", args.device))
            elif t.dtype not in (torch.bfloat16, torch.float32, torch.int64):
                t = t.to(torch.bfloat16)
            base_params[name] = t

    lm.to_empty(device=args.device)
    lm.load_state_dict(base_params, strict=False, assign=True)
    # Re-initialize non-persistent RoPE inv_freq cleanly (never leave uninitialized garbage after to_empty!)
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding
    lm.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=qcfg.text_config, device=args.device)
    lm_head.to_empty(device=args.device)
    lm_head.weight = torch.nn.Parameter(_get_tensor("lm_head.weight", args.device).to(torch.bfloat16), requires_grad=False)
    lm.eval()
    lm_head.eval()
    print(f"[Probe] Loaded backbone cleanly! cuda:0 allocated={torch.cuda.memory_allocated(args.device)/1e9:.2f} GB", flush=True)

    def _run_layer_streaming_experts(layer_idx: int, lyr: torch.nn.Module, h: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one layer while loading ONLY the routed experts hit by tokens in `h` (ultra-low VRAM, exact NVFP4!)."""
        # Monkey-patch experts.forward for this layer to load ONLY hit experts from safetensors on the fly!
        exp_mod = lyr.mlp.experts
        hit_counts = torch.zeros(256, dtype=torch.float32)

        def _on_demand_experts(hidden_flat: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(hidden_flat)
            uniq_e = torch.unique(top_k_index).tolist()
            for eid in uniq_e:
                if eid < 0 or eid >= 256:
                    continue
                mask = top_k_index == eid
                tok_pos, k_pos = torch.where(mask)
                hit_counts[eid] += float(tok_pos.numel())
                prefix = f"model.language_model.layers.{layer_idx}.mlp.experts.{eid}"
                gw = _dequant_nvfp4_weight(
                    _get_tensor(f"{prefix}.gate_proj.weight", args.device),
                    _get_tensor(f"{prefix}.gate_proj.weight_scale", args.device),
                    _get_tensor(f"{prefix}.gate_proj.weight_scale_2", args.device),
                )
                uw = _dequant_nvfp4_weight(
                    _get_tensor(f"{prefix}.up_proj.weight", args.device),
                    _get_tensor(f"{prefix}.up_proj.weight_scale", args.device),
                    _get_tensor(f"{prefix}.up_proj.weight_scale_2", args.device),
                )
                dw = _dequant_nvfp4_weight(
                    _get_tensor(f"{prefix}.down_proj.weight", args.device),
                    _get_tensor(f"{prefix}.down_proj.weight_scale", args.device),
                    _get_tensor(f"{prefix}.down_proj.weight_scale_2", args.device),
                )
                x_e = hidden_flat[tok_pos]
                act = F.silu(F.linear(x_e, gw)) * F.linear(x_e, uw)
                y_e = F.linear(act, dw) * top_k_weights[tok_pos, k_pos, None].to(act.dtype)
                out.index_add_(0, tok_pos, y_e.to(out.dtype))
            return out

        orig_fwd = exp_mod.forward
        exp_mod.forward = _on_demand_experts  # type: ignore[method-assign]
        try:
            h_out = lyr(h, **kw)
        finally:
            exp_mod.forward = orig_fwd  # type: ignore[method-assign]
        return h_out, hit_counts

    @torch.no_grad()
    def _probe_corpus(prompts: list[str], label: str) -> dict[str, Any]:
        from transformers.masking_utils import create_causal_mask
        n_layers = qcfg.text_config.num_hidden_layers
        curv_sum = torch.zeros(n_layers)
        nll_drop_sum = torch.zeros(n_layers)
        expert_hits = torch.zeros(n_layers, 256)
        sb_knockout_delta = {name: 0.0 for name, _, _ in CORE_SUPERBLOCKS}
        base_nll_sum = 0.0

        for pi, txt in enumerate(prompts[: args.max_probes]):
            ids = tok(txt, return_tensors="pt").input_ids.to(args.device)
            if ids.shape[1] < 8:
                continue
            emb = lm.embed_tokens(ids)
            pos_1d = torch.arange(ids.shape[1], device=args.device).unsqueeze(0)
            pos_4d = pos_1d.unsqueeze(0).expand(4, 1, -1)
            pos_emb = lm.rotary_emb(emb, pos_4d)
            cmask = create_causal_mask(config=lm.config, inputs_embeds=emb, attention_mask=None, cache=None, position_ids=pos_1d, allow_is_causal_skip=False)

            h = emb.repeat(1, 1, lm.config.hc_count)
            # Full pass storing snapshots at SB boundaries for exact causal knock-out!
            layer_h: list[torch.Tensor] = [h]
            prev_nll = None
            for li in range(n_layers):
                h_prev = h
                h, hc = _run_layer_streaming_experts(li, lm.layers[li], h, position_embeddings=pos_emb, attention_mask=cmask, conv_mask=None, cache=None)
                layer_h.append(h)
                expert_hits[li] += hc
                curv = ((h.float() - h_prev.float()).norm(dim=-1) / (h_prev.float().norm(dim=-1) + 1e-6)).mean().item()
                curv_sum[li] += curv

                # Logit-lens NLL at layer li
                h_mix = lm.hyper_connection_mixer(h)
                logits = lm_head(h_mix)[:, :-1, :].float()
                targets = ids[:, 1:]
                nll_l = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item()
                if prev_nll is not None:
                    nll_drop_sum[li] += (prev_nll - nll_l)
                prev_nll = nll_l
            base_nll = float(prev_nll or 0.0)
            base_nll_sum += base_nll

            # Exact causal Super-Block knock-out for all 6 Core 4L Super-Blocks (`L12..L35`)!
            for sb_name, sb_s, sb_e in CORE_SUPERBLOCKS:
                h_ko = layer_h[sb_s]  # Input to sb_s, skipping [sb_s .. sb_e] completely!
                for li in range(sb_e + 1, n_layers):
                    h_ko, _ = _run_layer_streaming_experts(li, lm.layers[li], h_ko, position_embeddings=pos_emb, attention_mask=cmask, conv_mask=None, cache=None)
                logits_ko = lm_head(lm.hyper_connection_mixer(h_ko))[:, :-1, :].float()
                nll_ko = F.cross_entropy(logits_ko.reshape(-1, logits_ko.shape[-1]), ids[:, 1:].reshape(-1)).item()
                sb_knockout_delta[sb_name] += (nll_ko - base_nll)
            print(f"  [{label}] probe {pi+1}/{min(len(prompts), args.max_probes)} done (base_nll={base_nll:.3f})", flush=True)

        n = max(1, min(len(prompts), args.max_probes))
        return {
            "mean_base_nll": round(base_nll_sum / n, 4),
            "per_layer_curvature": [round(float(x / n), 5) for x in curv_sum],
            "per_layer_logit_lens_nll_drop": [round(float(x / n), 5) for x in nll_drop_sum],
            "superblock_knockout_nll_spike": {k: round(v / n, 4) for k, v in sb_knockout_delta.items()},
            "expert_hit_freq": (expert_hits / expert_hits.sum(dim=-1, keepdim=True).clamp_min(1.0)).tolist(),
        }

    mp_res = _probe_corpus(MATH_PHYSICS_PROBES, "MathPhysics")
    gen_res = _probe_corpus(GENERAL_DIALOGUE_PROBES, "GeneralChat")

    # Rank the 6 Core Super-Blocks by differential causal Math/Physics sensitivity!
    sb_ranking = []
    for sb_name, sb_s, sb_e in CORE_SUPERBLOCKS:
        mp_spike = mp_res["superblock_knockout_nll_spike"][sb_name]
        gen_spike = gen_res["superblock_knockout_nll_spike"][sb_name]
        curv_diff = sum(mp_res["per_layer_curvature"][i] - gen_res["per_layer_curvature"][i] for i in range(sb_s, sb_e + 1)) / 4.0
        nll_gain_diff = sum(mp_res["per_layer_logit_lens_nll_drop"][i] - gen_res["per_layer_logit_lens_nll_drop"][i] for i in range(sb_s, sb_e + 1)) / 4.0
        causal_ratio = mp_spike / max(0.05, gen_spike)
        composite = round(causal_ratio * max(0.0, mp_spike - gen_spike) + 2.0 * curv_diff + 0.5 * nll_gain_diff, 5)
        sb_ranking.append({
            "superblock": sb_name,
            "layers": [sb_s, sb_e],
            "mp_knockout_nll_spike": mp_spike,
            "gen_knockout_nll_spike": gen_spike,
            "causal_mp_over_gen_ratio": round(causal_ratio, 4),
            "curvature_diff": round(curv_diff, 5),
            "logit_lens_gain_diff": round(nll_gain_diff, 5),
            "composite_mp_score": composite,
        })
    sb_ranking.sort(key=lambda r: r["composite_mp_score"], reverse=True)

    # Also extract Top-16/256 Math/Physics specialist expert IDs per layer in L12..L39
    top16_mp_experts: dict[str, list[int]] = {}
    for li in range(12, 40):
        mp_f = mp_res["expert_hit_freq"][li]
        gen_f = gen_res["expert_hit_freq"][li]
        aff = [(mp_f[e] / (gen_f[e] + 1e-3), e) for e in range(256)]
        aff.sort(reverse=True)
        top16_mp_experts[f"L{li}"] = [e for _, e in aff[:16]]

    best_sb = sb_ranking[0]
    out = {
        "model_dir": str(args.model_dir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "recommended_math_physics_subloop_layers": best_sb["layers"],
        "recommended_superblock": best_sb["superblock"],
        "superblock_causal_ranking": sb_ranking,
        "math_physics_summary": {k: v for k, v in mp_res.items() if k != "expert_hit_freq"},
        "general_dialogue_summary": {k: v for k, v in gen_res.items() if k != "expert_hit_freq"},
        "top16_math_physics_specialist_experts_L12_L39": top16_mp_experts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out_json, out)
    print("\n=== EMPIRICAL MATH/PHYSICS LAYER ATTRIBUTION RANKING ===", flush=True)
    for row in sb_ranking:
        print(f"  {row['superblock']:14s} | MP_ko={row['mp_knockout_nll_spike']:.4f} Gen_ko={row['gen_knockout_nll_spike']:.4f} ratio={row['causal_mp_over_gen_ratio']:.2f}x | score={row['composite_mp_score']:.4f}", flush=True)
    print(f"\nRECOMMENDED SpecLoop-MP Sub-Block: {best_sb['superblock']} -> layers {best_sb['layers']}", flush=True)


if __name__ == "__main__":
    main()
