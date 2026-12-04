"""Phase Q1 Gate-0 Unit Verification Suite for `src/gemma41/qwen4_engine/`.

Verifies:
1. Exact OCP MXFP8 E8M0 pack/dequant/STE round-trip parity & gradient flow.
2. `Qwen4SurgicalMoEBank` exact SwiGLU forward/backward gradient parity vs dense reference,
   0 mutation during microbatch accumulation, 0 byte drift on frozen experts, non-zero update on hit specialists.
3. Dual-Anchor `SpecLoop-MP` (`SB3 [12, 15]` + `SB8 [32, 35]`) exact 0.0 step-0 identity & 0 casual-chat tax.
4. `OrthogonalVoiceSubspaceProjector`, `SLAP` `<think>` loop-onset avoidance, and `Qwen4VoiceV3` composite loss.
5. `build_packed_qwen4_masks` exact 2-document QSA block-diagonal isolation & per-doc RoPE position reset.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gemma41.nvfp4_qat import pack_modelopt_nvfp4_weight
from gemma41.qwen4_engine import (
    OrthogonalVoiceSubspaceProjector,
    PackedNVFP4Expert,
    Qwen4Loop64Config,
    Qwen4MXFP8Linear,
    Qwen4MiddleLoop64Controller,
    Qwen4SurgicalMoEBank,
    audit_prose_for_slop_and_pacing,
    build_packed_qwen4_masks,
    compute_qwen4_voice_v3_composite_loss,
    compute_slap_think_loop_penalty,
    dequant_mxfp8_weight,
    pack_mxfp8_weight,
)


def test_mxfp8_e8m0_roundtrip_and_ste() -> None:
    torch.manual_seed(42)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.04
    q_fp8, e8m0 = pack_mxfp8_weight(w)
    assert q_fp8.dtype == torch.float8_e4m3fn
    assert e8m0.dtype == torch.uint8 and tuple(e8m0.shape) == (64, 4)
    w_rec = dequant_mxfp8_weight(q_fp8, e8m0, out_dtype=torch.float32)
    rel_err = (w - w_rec).norm() / w.norm()
    assert rel_err < 0.05, f"MXFP8 E8M0 rel_err too high: {rel_err:.4f}"

    lin = Qwen4MXFP8Linear(w.clone(), ste_enabled=True)
    x = torch.randn(4, 128, requires_grad=True)
    y = lin(x)
    y.pow(2).mean().backward()
    assert lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0.0
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0


def test_surgical_moe_bank_exact_swiglu_grad_and_zero_frozen_drift() -> None:
    torch.manual_seed(7)
    d, h, n_exp = 64, 32, 8
    bank = Qwen4SurgicalMoEBank(layer_idx=20, num_experts=n_exp, hidden_size=d, moe_intermediate_size=h, nvfp4_ste_enabled=False)
    ref_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for eid in range(n_exp):
        wg = torch.randn(h, d) * 0.1
        wu = torch.randn(h, d) * 0.1
        wd = torch.randn(d, h) * 0.1
        gu8, gs, gs2 = pack_modelopt_nvfp4_weight(wg)
        uu8, us, us2 = pack_modelopt_nvfp4_weight(wu)
        du8, ds, ds2 = pack_modelopt_nvfp4_weight(wd)
        bank.register_packed_expert(eid, PackedNVFP4Expert(gu8, gs, gs2, uu8, us, us2, du8, ds, ds2))
        ref_weights[eid] = (wg, wu, wd)

    # Promote ONLY experts [0, 1] as trainable specialists; [2..7] stay frozen NVFP4!
    bank.configure_trainable_specialists([0, 1])
    bank.train()

    frozen_before = {eid: bank.export_expert_nvfp4(eid).gate_u8.clone() for eid in range(2, n_exp)}
    spec0_before = bank.active_masters[0][0].dequantize(dtype=torch.float32).clone()

    x = torch.randn(6, d, dtype=torch.float32, requires_grad=True)
    top_k_idx = torch.tensor([[0, 2], [1, 3], [0, 4], [5, 2], [1, 6], [0, 7]], dtype=torch.long)
    top_k_w = F.softmax(torch.randn(6, 2, dtype=torch.float32), dim=-1).detach().requires_grad_(True)

    # Exact reference forward using bank's exact dequantized weights
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = top_k_w.detach().clone().requires_grad_(True)
    out_ref = torch.zeros_like(x_ref)
    for t in range(6):
        for k in range(2):
            eid = int(top_k_idx[t, k].item())
            if eid in bank.active_masters:
                mg, mu, md = bank.active_masters[eid]
                gw, uw, dw = mg.dequantize(dtype=torch.float32), mu.dequantize(dtype=torch.float32), md.dequantize(dtype=torch.float32)
            else:
                p = bank.get_packed_expert(eid)
                from gemma41.nvfp4_qat import unpack_modelopt_nvfp4_weight
                gw = unpack_modelopt_nvfp4_weight(p.gate_u8, p.gate_s, p.gate_s2, out_dtype=torch.float32)
                uw = unpack_modelopt_nvfp4_weight(p.up_u8, p.up_s, p.up_s2, out_dtype=torch.float32)
                dw = unpack_modelopt_nvfp4_weight(p.down_u8, p.down_s, p.down_s2, out_dtype=torch.float32)
            act = F.silu(F.linear(x_ref[t : t + 1], gw)) * F.linear(x_ref[t : t + 1], uw)
            out_ref[t : t + 1] = out_ref[t : t + 1] + F.linear(act, dw) * w_ref[t, k]

    out = bank(x, top_k_idx, top_k_w)
    assert torch.allclose(out, out_ref, atol=1e-4, rtol=1e-4), f"Forward diff: {(out - out_ref).abs().max().item()}"

    loss_w = torch.randn_like(out)
    (out * loss_w).sum().backward()
    (out_ref * loss_w).sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-4, rtol=1e-4), f"dx diff: {(x.grad - x_ref.grad).abs().max().item()}"
    assert torch.allclose(top_k_w.grad, w_ref.grad, atol=1e-4, rtol=1e-4), f"d_topk_w diff: {(top_k_w.grad - w_ref.grad).abs().max().item()}"

    # Deferred grad-accum guarantee: ZERO weight mutation before apply_accumulated_step!
    assert torch.equal(bank.active_masters[0][0].dequantize(dtype=torch.float32), spec0_before)
    assert bank.pending_grad_sq_norm() > 0.0

    # Apply APOLLO step -> ONLY hit trainable specialists [0, 1] update; frozen [2..7] have 0 byte drift!
    updated = bank.apply_accumulated_step(lr=1e-2)
    assert updated == 6  # 2 specialists x 3 matrices
    assert not torch.equal(bank.active_masters[0][0].dequantize(dtype=torch.float32), spec0_before)
    for eid in range(2, n_exp):
        assert torch.equal(bank.export_expert_nvfp4(eid).gate_u8, frozen_before[eid]), f"Frozen expert {eid} drifted!"


def test_dual_anchor_specloop_mp_zero_step0_diff_and_zero_chat_tax() -> None:
    torch.manual_seed(11)
    cfg = Qwen4Loop64Config(hidden_size=16, hc_count=4, num_experts=16, router_adapter_rank=4, spec_rank=8)
    assert cfg.math_physics_subloop == (32, 35)
    assert cfg.mp_formulation_subloop == (12, 15)
    ctrl = Qwen4MiddleLoop64Controller(cfg)

    layers = nn.ModuleList([nn.Linear(64, 64, bias=False) for _ in range(40)])
    for lyr in layers:
        nn.init.eye_(lyr.weight)
        lyr.weight.data.add_(torch.randn_like(lyr.weight) * 0.01)

    x = torch.randn(1, 6, 64)
    # Reference 40L
    h_ref = x
    for lyr in layers:
        h_ref = lyr(h_ref)

    calls: list[tuple[int, int]] = []
    def _call(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        calls.append((li, pass_idx))
        return lyr(h_in)

    # Step-0 with ALL loops active -> MUST be bit-exact 0.0 diff vs 40L!
    ctrl.eval()
    h_loop, tel = ctrl.forward_layers(layers, x, _call, force_mp_mask=torch.ones(1, 6, dtype=torch.bool))
    assert float((h_loop - h_ref).abs().max().item()) == 0.0
    assert any(p == 4 for _, p in calls) and any(p == 3 for _, p in calls)
    # Q27.3 Asymmetric Topology check: SB4 [16..19] and L31 Voice Hub MUST be skipped in Pass-2!
    p2_layers_called = {li for li, p in calls if p == 2}
    assert len(p2_layers_called) == 19 and all(sk not in p2_layers_called for sk in (16, 17, 18, 19, 31))
    assert cfg.effective_main_layers == 59 <= 64
    assert ctrl.bridge_pass2.beta_inject.tolist() == [0.15000000596046448, 0.15000000596046448, 0.8500000238418579, 0.8500000238418579]
    assert ctrl.get_router_adapter(14, 4) is not None and ctrl.get_router_adapter(14, 4).pass_top_k == 4
    assert ctrl.get_router_adapter(35, 3) is not None and ctrl.get_router_adapter(35, 3).pass_top_k == 4
    assert ctrl.get_router_adapter(31, 2) is None  # L31 Voice Hub strictly protected!

    # Casual dialogue (force_mp_mask=all-False) -> ZERO pass-3 or pass-4 calls!
    calls.clear()
    _, tel_chat = ctrl.forward_layers(layers, x, _call, force_mp_mask=torch.zeros(1, 6, dtype=torch.bool))
    assert not any(p in (3, 4) for _, p in calls)
    assert tel_chat["mp_trigger_ratio"] == 0.0 and tel_chat["mp_form_trigger_ratio"] == 0.0


def test_voice_v3_orthogonal_projection_and_slap_loop_penalty() -> None:
    torch.manual_seed(99)
    proj = OrthogonalVoiceSubspaceProjector(rank=4)
    p = nn.Parameter(torch.randn(16, 16))
    voice_grads = [torch.randn(16, 16) for _ in range(3)]
    fitted = proj.fit_from_voice_gradients({"L31.o_proj": voice_grads})
    assert fitted["L31.o_proj"] == 4

    p.grad = torch.randn(16, 16)
    stats = proj.project_domain_gradients_([("L31.o_proj", p)])
    assert stats["projected_tensors"] == 1.0
    u = proj.bases["L31.o_proj"]
    residual_overlap = float((u.t() @ p.grad).abs().max().item())
    assert residual_overlap < 1e-5, f"Projected grad still overlaps voice subspace: {residual_overlap}"

    # SLAP `<think>` loop-onset penalty triggers cleanly on repeated 8-gram
    ids = torch.tensor([[10, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, 11]], dtype=torch.long)
    logits = torch.randn(1, 18, 32, requires_grad=True)
    slap_loss, hits = compute_slap_think_loop_penalty(logits, ids, ngram_len=8, think_start_id=10, think_end_id=11)
    assert hits >= 1 and float(slap_loss.item()) > 0.0
    total, metrics = compute_qwen4_voice_v3_composite_loss(
        chosen_logits=logits,
        chosen_ids=ids,
        chosen_labels=ids.clone(),
        slop_branch_positions=[(0, 2, 15)],
        think_start_id=10,
        think_end_id=11,
    )
    total.backward()
    assert metrics["ftpo_loss"] > 0.0 and metrics["slap_loop_hits"] >= 1.0
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0.0
    assert not audit_prose_for_slop_and_pacing("Great question! Certainly! Let's dive in.", is_casual_short_prompt=True)["passed"]
    assert audit_prose_for_slop_and_pacing("把鞋垫抽出来塞两团旧报纸，放通风口晾一晚就行，千万别拿吹风机热风猛吹开胶。", is_casual_short_prompt=True)["passed"]


def test_packed_2doc_qsa_mask_and_rope_reset() -> None:
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    mask_4d, pos_1d, spans = build_packed_qwen4_masks(doc_ids, dtype=torch.float32)
    assert spans == [[(0, 3), (3, 7)]]
    assert pos_1d[0].tolist() == [0, 1, 2, 0, 1, 2, 3]
    # Doc 1 tokens (indices 3..6) must strictly mask Doc 0 tokens (indices 0..2)!
    assert (mask_4d[0, 0, 3:, :3] < -1e30).all()
    assert (mask_4d[0, 0, 3, 3] == 0.0) and (mask_4d[0, 0, 6, 3:7] == 0.0).all()
