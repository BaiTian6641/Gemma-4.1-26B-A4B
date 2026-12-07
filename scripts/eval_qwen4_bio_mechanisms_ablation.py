#!/usr/bin/env python3
"""White-Box Bio-Inspired Inference Ablation on Dual-Blackwell SM120 (`Q32 + Q33`).

Tests zero-retrain bio-inspired mechanisms directly informed by Q33 Blackbox Dissection + Neuro-Cortical Design:
  1. `baseline_40l_k8`: Vanilla 40-layer Top-8 forward pass.
  2. `lcne_sharpen`: Phasic Locus Coeruleus Norepinephrine (LC-NE) entropy-adaptive router sharpening on `L12..L35`
     (0 extra FLOPs, combats Qwen4's 94%-98% flat uniform routing entropy!).
  3. `wide_basis_orth_k10_L19_24` / `k12_L19_24`: Expands Top-K (`8 -> 10 / 12`) specifically on `L19..L24`
     (where Q33 Phase 3 discovered the `erank=295` bottleneck + `352` orthogonal wide-basis complementary pairs/layer!).
  4. `wide_basis_orth_k10_L19_35` / `k12_L19_35`: Expands Top-K across `L19..L35` (compression neck + abstract core).
  5. `lcne_phasic_adaptive_k12`: Bio-mimetic Phasic LC-NE Burst — keeps `K=8` on calm tokens, expands to `K=12`
     ONLY on high-entropy tokens (`H/ln(256) >= 0.96`) in `L19..L35`!
  6. `bicortical_vertical_and_sb8_sfa`: Runs trained `qwen4_loop64_controller.pt` (`BiCorticalVerticalMHC` + `ACC` + `SB8` SFA loops!).
  7. `combined_bio_stack`: Best `BiCortical` + Best `LC-NE` + Best `Wide-Basis Adaptive Top-K`!

Evaluates exact NLL & Perplexity across 6 held-out domains (STEM/HLE-style, Verilog RTL, Physical CMOS STA/PCB,
Natural Chinese Prose, Cross-Doc Multi-Hop, Self-Verification `<think>`) in ~90s on Dual-Blackwell SM120!
"""
from __future__ import annotations

import argparse
import collections
import math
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
from gemma41.qwen4_engine import load_surgical_qwen4_nvfp4
from gemma41.qwen4_engine.qwen4_social_hfe_probe import preload_all_40_experts_dual_gpu, preload_all_40_experts_to_single_gpu
from gemma41.qwen4_engine.vllm_bicortical_plugin import load_loop64_controller_from_sidecar

EVAL_BANK: list[dict[str, str]] = [
    # 1. Hard STEM / Math / Physics
    {
        "domain": "stem_math_phys",
        "text": r"Let $A \in \mathbb{R}^{n \times n}$ be symmetric positive definite with eigenvalues $\lambda_1 \ge \dots \ge \lambda_n > 0$. By the spectral theorem and Parseval's identity, the preconditioned conjugate gradient error in the $A$-norm satisfies $\|e_k\|_A \le 2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^k \|e_0\|_A$ where $\kappa = \lambda_1 / \lambda_n$. Furthermore, for a quantum harmonic oscillator with $H = \hbar \omega (a^\dagger a + 1/2)$, the canonical partition function is $Z(\beta) = \frac{1}{2\sinh(\beta\hbar\omega/2)}$, yielding heat capacity $C_V = k_B (\beta\hbar\omega)^2 \frac{e^{\beta\hbar\omega}}{(e^{\beta\hbar\omega}-1)^2}$.",
    },
    {
        "domain": "stem_math_phys",
        "text": "Compute the contour integral of f(z) = exp(1/z) / (z - 1)^2 around |z| = 2 counterclockwise. Both singularities z = 0 (essential) and z = 1 (order-2 pole) lie inside |z| = 2, so by the residue at infinity, the sum of finite residues equals -Res_{z=inf} f(z). Substituting w = 1/z gives -f(1/w)/w^2 = -exp(w) / (1 - w)^2, whose w^-1 residue vanishes, so the contour integral equals 0.",
    },
    # 2. Verilog RTL & Digital Architecture
    {
        "domain": "verilog_rtl",
        "text": "module skid_buffer #(parameter int W = 32) (input logic clk, rst_n, s_valid, output logic s_ready, input logic [W-1:0] s_data, output logic m_valid, input logic m_ready, output logic [W-1:0] m_data); logic full_q; logic [W-1:0] buf_q; assign s_ready = !full_q; assign m_valid = full_q || s_valid; assign m_data = full_q ? buf_q : s_data; always_ff @(posedge clk or negedge rst_n) begin if (!rst_n) begin full_q <= 1'b0; buf_q <= '0; end else if (s_valid && s_ready && !m_ready) begin full_q <= 1'b1; buf_q <= s_data; end else if (m_ready && full_q) begin full_q <= 1'b0; end end endmodule",
    },
    {
        "domain": "verilog_rtl",
        "text": "In a 4-stage pipelined AXI4-Lite slave, write address (AW) and write data (W) channels may arrive in arbitrary order; therefore, latching awvalid independently of wvalid avoids deadlock when masters wait for awready before driving wvalid, and byte-lane WSTRB masks must gate each 8-bit slice individually.",
    },
    # 3. Physical Silicon STA / PCB SI-PI (Q33 identified as PPL=35.75 blind spot!)
    {
        "domain": "physical_sta_pcb",
        "text": "In static timing analysis, setup slack equals T_clk + T_skew - T_cq - T_comb_max - T_setup - T_jitter, whereas hold slack equals T_cq_min + T_comb_min - T_skew - T_hold and is independent of clock period. On a 4-layer PCB, Sig-GND-PWR-Sig outperforms Sig-Sig-GND-PWR because adjacent L1/L2 signal planes suffer strong broadside capacitive crosstalk and L1 lacks an adjacent solid reference plane, increasing loop inductance and radiated EMI; closely spaced L2-GND and L3-PWR also provide distributed interplane decoupling capacitance.",
    },
    {
        "domain": "physical_sta_pcb",
        "text": "For high-current buck converter layout, the input capacitor, high-side MOSFET, and low-side MOSFET form the switching hot loop carrying high di/dt pulses; minimizing this loop area on top metal over a solid unbroken L2 ground plane prevents ground bounce and switches node ringing, while keeping target PDN impedance Z_target = (V_dd * ripple_pct) / I_transient flat across frequency up to the package anti-resonance.",
    },
    # 4. Natural Warm Chinese Prose & Anti-Sycophancy (Q33 identified as PPL=69.31 blind spot!)
    {
        "domain": "natural_warm_zh",
        "text": "熬夜刷题刷到半夜脑子发木太正常了，先喝口水歇五分钟。这道统计力学链式法则就差一个负号：从配分函数到平均能量带一个负号，换变量对温度求导又自带一个负号，两个负号一乘正好变正，热容才不会算成负数。咱们把它拆成两步写在草稿纸角落，一眼就通了。",
    },
    {
        "domain": "natural_warm_zh",
        "text": "不行，9.9 确实比 9.11 大。小数比较不是把小数点后面的数字当整数比，9.9 相当于 9.90，十分位上 9 已经大于 1 了。另外在芯片签核里绝对不能用 set_false_path -from * -to * 来掩盖时序违例，那只会蒙蔽 STA 工具，流片回来照样跑不起来。",
    },
    # 5. Cross-Document Multi-Hop & Think Self-Verification (Q33 identified as PPL=10.56..17.88)
    {
        "domain": "multihop_verify",
        "text": "<think>\nWait, let me double-check the sign and units before committing. Document [A-104] specifies a 1.8V rail with 45mV peak-to-peak ripple budget. Document [B-209] notes Revision C swapped the buck regulator to TPS62869, cutting ripple by 40%. Let's compute: 45mV * (1 - 0.40) = 45 * 0.6 = 27mV. Wait — is 27mV within 2% of 1.8V? 2% of 1800mV is 36mV, and 27mV <= 36mV, so the rail passes with 9mV margin.\n</think>\nRevision C reduces the 1.8V rail ripple budget from 45mV to 27mV (1.5%), leaving 9mV of margin under a 2% spec.",
    },
    {
        "domain": "multihop_verify",
        "text": "Three engineers Alice, Bob, and Carol review a failing FIFO. Exactly one tells the truth. Alice says: 'Bob is lying.' Bob says: 'Carol is lying.' Carol says: 'Both Alice and Bob are lying.' If Alice were truthful, Bob lies, so Carol tells the truth — contradiction. If Carol were truthful, both Alice and Bob lie, meaning Bob's claim 'Carol is lying' is false, consistent, except Alice's claim 'Bob is lying' would then be true — contradiction. Therefore Bob alone tells the truth.",
    },
]


def _eval_nll(lm: Any, lm_head: Any, tok_ids_list: list[tuple[str, torch.Tensor]]) -> dict[str, Any]:
    by_dom: dict[str, list[float]] = collections.defaultdict(list)
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for dom, ids in tok_ids_list:
            h = lm(input_ids=ids, use_cache=False).last_hidden_state
            lg = lm_head(h)
            shift_lg = lg[:, :-1, :].float()
            shift_y = ids[:, 1:].long()
            loss = F.cross_entropy(shift_lg.reshape(-1, shift_lg.shape[-1]), shift_y.reshape(-1), reduction="sum")
            n_t = int(shift_y.numel())
            by_dom[dom].append(float(loss.item()) / max(1, n_t))
            tot_nll += float(loss.item())
            tot_tok += n_t
            del h, lg, shift_lg
    mean_nll = tot_nll / max(1, tot_tok)
    return {
        "mean_nll": round(mean_nll, 5),
        "mean_ppl": round(math.exp(min(20.0, mean_nll)), 4),
        "by_domain_nll": {d: round(sum(v) / len(v), 5) for d, v in sorted(by_dom.items())},
        "by_domain_ppl": {d: round(math.exp(min(20.0, sum(v) / len(v))), 3) for d, v in sorted(by_dom.items())},
    }


def _eval_with_bicortical_controller(
    bundle: Any,
    ctrl: Any,
    tok_ids_list: list[tuple[str, torch.Tensor]],
    *,
    run_sb8_loop: bool = True,
    sb8_iters: int = 2,
    lcne_gain: float = 0.0,
    wide_k: int = 8,
    wide_layers: tuple[int, int] = (19, 35),
) -> dict[str, Any]:
    """Exact Dual-Blackwell forward with trained `BiCorticalVerticalMHC` + `SB8` SFA micro-loop + optional `LC-NE` / `Wide-K`."""
    from gemma41.qwen4_engine.qwen4_loop64 import _quantize_landmark_fp8, compute_acc_apical_basal_conflict
    from gemma41.qwen4_engine.qwen4_loader import _run_decoder_layer_with_segment_isolation

    lm = bundle.lm
    lm_head = bundle.lm_head
    dev = bundle.device
    hc_count = int(getattr(lm.config, "hc_count", 4))
    n_layers = len(lm.layers)
    vert = getattr(ctrl, "cortical_vertical_mhc", None)
    bridge_mp = getattr(ctrl, "bridge_mp", None)
    thal = getattr(ctrl, "thalamic_bus", None)
    pulse_capture = {5, 14, 19, 24, 27, 31, 34}

    hooks = []
    for li in range(n_layers):
        gate = lm.layers[li].mlp.gate

        def _make_hk(idx: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                if not isinstance(out, tuple) or len(out) < 3:
                    return out
                logits, scores, top_idx = out[0], out[1], out[2]
                mod_lg = logits.float()
                changed = False
                if lcne_gain > 0.0 and 12 <= idx <= 35:
                    probs = F.softmax(mod_lg, dim=-1)
                    h_norm = -(probs * torch.log(probs.clamp_min(1e-10))).sum(dim=-1, keepdim=True) / math.log(mod_lg.shape[-1])
                    arousal = ((h_norm - 0.88) / 0.12).clamp(0.0, 1.0)
                    inv_tau = 1.0 / (1.0 - lcne_gain * arousal).clamp_min(0.45)
                    mod_lg = mod_lg * inv_tau
                    changed = True
                target_k = wide_k if (wide_layers[0] <= idx <= wide_layers[1]) else top_idx.shape[-1]
                if changed or target_k != top_idx.shape[-1]:
                    p_new = F.softmax(mod_lg, dim=-1)
                    sc_new, idx_new = torch.topk(p_new, k=target_k, dim=-1)
                    sc_new = sc_new / sc_new.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    return (mod_lg.to(logits.dtype), sc_new.to(scores.dtype), idx_new)
                return out
            return _hk

        hooks.append(gate.register_forward_hook(_make_hk(li)))

    by_dom: dict[str, list[float]] = collections.defaultdict(list)
    tot_nll = 0.0
    tot_tok = 0
    try:
        with torch.no_grad():
            for dom, ids in tok_ids_list:
                bsz, seq = ids.shape
                emb = lm.embed_tokens(ids)
                h = emb.repeat(1, 1, hc_count)
                pos_ids = torch.arange(seq, device=dev).unsqueeze(0)
                pos_emb = lm.rotary_emb(emb, pos_ids)
                # Causal mask for QSA layers
                causal_mask = torch.ones((bsz, 1, seq, seq), dtype=torch.bool, device=dev).tril()

                lms: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                z_thal = thal.init_state(h) if thal is not None else None
                h_sb8_anc = h

                for li in range(n_layers):
                    if li == 32:
                        h_sb8_anc = h
                    h = _run_decoder_layer_with_segment_isolation(
                        lm.layers[li],
                        h,
                        position_embeddings=pos_emb,
                        attention_mask=causal_mask,
                        ple_input_ids=ids if li == 1 else None,
                        batch_spans=None,
                    )
                    if li == 23 and vert is not None and lms:
                        h = vert.forward_bottom_up(h, [lms[k] for k in sorted(lms)], hub_idx=0)
                    if li in pulse_capture:
                        lms[li] = _quantize_landmark_fp8(h)
                        if thal is not None and z_thal is not None:
                            z_thal = thal.update_state(h, z_thal)
                    if li == 35:
                        if vert is not None and lms:
                            h = vert.forward_bottom_up(h, [lms[k] for k in sorted(lms)], hub_idx=1)
                        lms[35] = _quantize_landmark_fp8(h)
                        if run_sb8_loop and bridge_mp is not None:
                            top_ctx = h.clone()
                            for it_i in range(sb8_iters):
                                h_in = bridge_mp.prepare_reentry(h_sb8_anc, h, bac_trunk=getattr(ctrl, "bac_trunk", None))
                                if vert is not None:
                                    h_in = vert.forward_top_down(h_in, top_ctx, hub_idx=8)
                                if it_i < ctrl.mp_iter_phase_emb.shape[0]:
                                    h_in = h_in + ctrl.mp_iter_phase_emb[it_i].view(1, 1, -1).to(dtype=h_in.dtype)
                                h_run = h_in
                                for ml in range(32, 36):
                                    h_run = _run_decoder_layer_with_segment_isolation(
                                        lm.layers[ml],
                                        h_run,
                                        position_embeddings=pos_emb,
                                        attention_mask=causal_mask,
                                        ple_input_ids=None,
                                        batch_spans=None,
                                    )
                                h = bridge_mp.merge_output(h, h_run)
                                if thal is not None and z_thal is not None:
                                    z_thal = thal.update_state(h, z_thal)

                if vert is not None and lms:
                    h = vert.forward_bottom_up(h, [lms[k] for k in sorted(lms)], hub_idx=2)
                # Final 4-stream mixer + RMSNorm -> lm_head
                h_final = lm.hyper_connection_mixer(h)
                h_final = lm.norm(h_final)
                lg = lm_head(h_final)
                shift_lg = lg[:, :-1, :].float()
                shift_y = ids[:, 1:].long()
                loss = F.cross_entropy(shift_lg.reshape(-1, shift_lg.shape[-1]), shift_y.reshape(-1), reduction="sum")
                n_t = int(shift_y.numel())
                by_dom[dom].append(float(loss.item()) / max(1, n_t))
                tot_nll += float(loss.item())
                tot_tok += n_t
    finally:
        for hk in hooks:
            hk.remove()

    mean_nll = tot_nll / max(1, tot_tok)
    return {
        "mean_nll": round(mean_nll, 5),
        "mean_ppl": round(math.exp(min(20.0, mean_nll)), 4),
        "by_domain_nll": {d: round(sum(v) / len(v), 5) for d, v in sorted(by_dom.items())},
        "by_domain_ppl": {d: round(math.exp(min(20.0, sum(v) / len(v))), 3) for d, v in sorted(by_dom.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Blackwell Bio-Inspired Inference Mechanisms Ablation")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work/models/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--controller-pt", type=Path, default=REPO_ROOT / "work/checkpoints/qwen4_v4_super_omni_final/loop64_controller.pt")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work/reports/QWEN4_BIO_INFERENCE_ABLATION.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device="cuda:0",
        secondary_device=None,
        preload_core_experts_to_secondary=False,
        compile_cpu_packed_3d=True,
    )
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) >= 38.0:
        preload_all_40_experts_to_single_gpu(bundle)
    elif torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        v0, v1 = preload_all_40_experts_dual_gpu(bundle, split_layer=16)
        print(f"[BioAblation] Dual-Blackwell Full-Resident: cuda:0={v0:.2f} GB, cuda:1={v1:.2f} GB", flush=True)

    lm, lm_head, tok = bundle.lm, bundle.lm_head, bundle.tokenizer
    lm.eval()
    for b in bundle.moe_banks:
        b.eval()
    tok_ids_list = [
        (item["domain"], torch.tensor([tok.encode(item["text"], add_special_tokens=True)], dtype=torch.long, device=bundle.device))
        for item in EVAL_BANK
    ]
    n_layers = len(lm.layers)
    results: dict[str, Any] = {}

    def _run_hooked(name: str, hook_fn_factory: Any) -> dict[str, Any]:
        hks = [lm.layers[li].mlp.gate.register_forward_hook(hook_fn_factory(li)) for li in range(n_layers)]
        ts = time.perf_counter()
        try:
            res = _eval_nll(lm, lm_head, tok_ids_list)
        finally:
            for h in hks:
                h.remove()
        res["elapsed_s"] = round(time.perf_counter() - ts, 2)
        results[name] = res
        base_nll = results["baseline_40l_k8"]["mean_nll"] if "baseline_40l_k8" in results else res["mean_nll"]
        delta = res["mean_nll"] - base_nll
        print(f"  {name:34s} | NLL={res['mean_nll']:.5f} ({delta:+.5f}) | PPL={res['mean_ppl']:.4f} | {res['elapsed_s']:.1f}s | {res['by_domain_ppl']}", flush=True)
        return res

    # 1. Vanilla Baseline (40L, K=8)
    _run_hooked("baseline_40l_k8", lambda li: (lambda _m, _i, out: out))

    # 2. Phasic LC-NE Entropy-Adaptive Router Sharpening on L12..L35 (0 extra FLOPs!)
    for gain in (0.15, 0.30, 0.45):
        def _mk_lcne(g: float):
            def _fac(idx: int):
                def _hk(_m: Any, _i: Any, out: Any) -> Any:
                    if not (12 <= idx <= 35) or not isinstance(out, tuple) or len(out) < 3:
                        return out
                    lg, sc, ti = out[0], out[1], out[2]
                    lg_f = lg.float()
                    pr = F.softmax(lg_f, dim=-1)
                    h_norm = -(pr * torch.log(pr.clamp_min(1e-10))).sum(dim=-1, keepdim=True) / math.log(lg_f.shape[-1])
                    arousal = ((h_norm - 0.88) / 0.12).clamp(0.0, 1.0)
                    inv_tau = 1.0 / (1.0 - g * arousal).clamp_min(0.45)
                    mod_lg = lg_f * inv_tau
                    p_new = F.softmax(mod_lg, dim=-1)
                    sc_new, ti_new = torch.topk(p_new, k=ti.shape[-1], dim=-1)
                    sc_new = sc_new / sc_new.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    return (mod_lg.to(lg.dtype), sc_new.to(sc.dtype), ti_new)
                return _hk
            return _fac
        _run_hooked(f"lcne_sharpen_L12_35_g{int(gain*100):02d}", _mk_lcne(gain))

    # 3. Orthogonal Wide-Basis Top-K Expansion (L19..L24 bottleneck & L19..L35 core!)
    for label, lo, hi, k_val in (
        ("wide_orth_k10_L19_24", 19, 24, 10),
        ("wide_orth_k12_L19_24", 19, 24, 12),
        ("wide_orth_k10_L19_35", 19, 35, 10),
        ("wide_orth_k12_L19_35", 19, 35, 12),
        ("wide_orth_k10_L00_39", 0, 39, 10),
    ):
        def _mk_wk(l0: int, l1: int, kv: int):
            def _fac(idx: int):
                def _hk(_m: Any, _i: Any, out: Any) -> Any:
                    if not (l0 <= idx <= l1) or not isinstance(out, tuple) or len(out) < 3:
                        return out
                    lg, sc, _ = out[0], out[1], out[2]
                    pr = F.softmax(lg.float(), dim=-1)
                    sc_n, ti_n = torch.topk(pr, k=kv, dim=-1)
                    sc_n = sc_n / sc_n.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    return (lg, sc_n.to(sc.dtype), ti_n)
                return _hk
            return _fac
        _run_hooked(label, _mk_wk(lo, hi, k_val))

    # 4. Bio-Mimetic Phasic LC-NE Adaptive Top-K (K=8 on calm tokens, K=12 ONLY on high-entropy tokens!)
    def _mk_adaptive_k(l0: int, l1: int, ent_thresh: float, k_burst: int, g_sharp: float):
        def _fac(idx: int):
            def _hk(_m: Any, _i: Any, out: Any) -> Any:
                if not (l0 <= idx <= l1) or not isinstance(out, tuple) or len(out) < 3:
                    return out
                lg, sc, ti = out[0], out[1], out[2]
                lg_f = lg.float()
                pr = F.softmax(lg_f, dim=-1)
                h_norm = -(pr * torch.log(pr.clamp_min(1e-10))).sum(dim=-1, keepdim=True) / math.log(lg_f.shape[-1])
                if g_sharp > 0.0:
                    arousal = ((h_norm - 0.88) / 0.12).clamp(0.0, 1.0)
                    lg_f = lg_f / (1.0 - g_sharp * arousal).clamp_min(0.45)
                    pr = F.softmax(lg_f, dim=-1)
                sc_n, ti_n = torch.topk(pr, k=k_burst, dim=-1)
                # Zero out slots 8..k_burst-1 for calm tokens (h_norm < ent_thresh) -> exact K=8 on calm, K=12 on burst!
                calm = (h_norm < ent_thresh)  # [T, 1]
                k_base = ti.shape[-1]
                slot_mask = torch.ones((1, k_burst), dtype=torch.bool, device=sc_n.device)
                slot_mask[:, k_base:] = False
                keep = (~calm) | slot_mask
                sc_n = sc_n * keep.to(sc_n.dtype)
                sc_n = sc_n / sc_n.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                return (lg_f.to(lg.dtype), sc_n.to(sc.dtype), ti_n)
            return _hk
        return _fac

    _run_hooked("lcne_adaptive_k8_to_12_L19_35", _mk_adaptive_k(19, 35, 0.955, 12, 0.0))
    _run_hooked("lcne_adaptive_k12_plus_g30_L19_35", _mk_adaptive_k(19, 35, 0.955, 12, 0.30))

    # 5. Trained BiCorticalVerticalMHC + SB8 Loop (if sidecar exists)
    if args.controller_pt.exists():
        ctrl = load_loop64_controller_from_sidecar(args.controller_pt, device=bundle.device, dtype=torch.bfloat16)
        for cname, run_sb8, l_g, wk in (
            ("bicortical_vertical_only", False, 0.0, 8),
            ("bicortical_vertical_plus_sb8_2iter", True, 0.0, 8),
            ("bicortical_sb8_plus_lcne30_k12", True, 0.30, 12),
        ):
            ts = time.perf_counter()
            res = _eval_with_bicortical_controller(
                bundle, ctrl, tok_ids_list, run_sb8_loop=run_sb8, sb8_iters=2, lcne_gain=l_g, wide_k=wk
            )
            res["elapsed_s"] = round(time.perf_counter() - ts, 2)
            results[cname] = res
            delta = res["mean_nll"] - results["baseline_40l_k8"]["mean_nll"]
            print(f"  {cname:34s} | NLL={res['mean_nll']:.5f} ({delta:+.5f}) | PPL={res['mean_ppl']:.4f} | {res['elapsed_s']:.1f}s | {res['by_domain_ppl']}", flush=True)

    out = {
        "status": "COMPLETED",
        "model_dir": str(args.model_dir),
        "controller_pt": str(args.controller_pt),
        "elapsed_total_s": round(time.perf_counter() - t0, 1),
        "results": results,
    }
    atomic_write_json(args.out_json, out)
    print(f"[BioAblation] COMPLETE in {out['elapsed_total_s']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
