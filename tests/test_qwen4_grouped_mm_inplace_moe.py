"""Unit & Dual-Blackwell SM120 Equivalence Tests for In-Place RTX 5070 Ti MoE + `F.grouped_mm`."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gemma41.nvfp4_qat import pack_modelopt_nvfp4_weight
from gemma41.qwen4_engine.qwen4_split_moe import PackedNVFP4Expert, Qwen4SurgicalMoEBank


def _make_bank(
    *,
    num_experts: int,
    d: int,
    h: int,
    residency_device: str | torch.device = "cpu",
    compute_device_override: str | torch.device | None = None,
    use_grouped_mm: bool = True,
    seed: int = 123,
) -> Qwen4SurgicalMoEBank:
    g = torch.Generator().manual_seed(seed)
    bank = Qwen4SurgicalMoEBank(
        layer_idx=20,
        num_experts=num_experts,
        hidden_size=d,
        moe_intermediate_size=h,
        nvfp4_ste_enabled=True,
        residency_device=residency_device,
        compute_device_override=compute_device_override,
        use_grouped_mm=use_grouped_mm,
    )
    for eid in range(num_experts):
        wg = torch.randn((h, d), generator=g) * 0.08
        wu = torch.randn((h, d), generator=g) * 0.08
        wd = torch.randn((d, h), generator=g) * 0.08
        shared_s2 = torch.maximum(wg.abs().amax(), wu.abs().amax()).div(6.0 * 448.0).clamp_min(1e-12)
        gu8, gs, gs2 = pack_modelopt_nvfp4_weight(wg, fixed_weight_scale_2=shared_s2)
        uu8, us, us2 = pack_modelopt_nvfp4_weight(wu, fixed_weight_scale_2=shared_s2)
        du8, ds, ds2 = pack_modelopt_nvfp4_weight(wd)
        bank.register_packed_expert(eid, PackedNVFP4Expert(gu8, gs, gs2, uu8, us, us2, du8, ds, ds2))
    bank.compile_packed_3d_cache(release_dict=True)
    return bank


def test_packed_3d_specialist_sync_and_zero_frozen_drift_cpu() -> None:
    bank = _make_bank(num_experts=16, d=64, h=32, residency_device="cpu", use_grouped_mm=False, seed=77)
    bank.configure_trainable_specialists([0, 3, 7, 11])
    bank.train()

    frozen_ids = [e for e in range(16) if e not in {0, 3, 7, 11}]
    frozen_before = {e: bank.get_packed_expert(e).gate_u8.clone() for e in frozen_ids}
    spec0_u8_before = bank.get_packed_expert(0).gate_u8.clone()

    # Batched specialist gradient accumulation
    g3 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    u3 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    d3 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
    bank.accumulate_specialist_grads_batch([0, 7], g3, u3, d3)
    assert (0, "gate") in bank._pending_grads and (7, "down") in bank._pending_grads
    assert (3, "gate") not in bank._pending_grads

    updated = bank.apply_accumulated_step(lr=5e-2, refresh_packed_cache=True)
    assert updated == 6
    assert bank._packed_3d_specialists_synced
    assert not torch.equal(bank.get_packed_expert(0).gate_u8, spec0_u8_before)
    # Exported specialist matches synced `_packed_3d` slice bit-for-bit!
    exp0 = bank.export_expert_nvfp4(0)
    assert torch.equal(exp0.gate_u8, bank.get_packed_expert(0).gate_u8)
    assert torch.allclose(exp0.up_s2.reshape(()), bank.get_packed_expert(0).up_s2.reshape(()), rtol=1e-6, atol=1e-12)
    # Frozen experts MUST have 0.0 byte drift!
    for e in frozen_ids:
        assert torch.equal(bank.get_packed_expert(e).gate_u8, frozen_before[e]), f"Frozen expert {e} drifted!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA SM80+/SM120 GPU")
def test_grouped_mm_inplace_dual_gpu_equivalence_and_edge_cases() -> None:
    if not hasattr(F, "grouped_mm"):
        pytest.skip("torch.nn.functional.grouped_mm unavailable")

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if torch.cuda.device_count() > 1 else dev0
    n_exp, d, h = 64, 256, 128
    spec_ids = list(range(0, n_exp, 4))  # 16 trainable specialists, 48 frozen!

    bank_ref = _make_bank(num_experts=n_exp, d=d, h=h, residency_device=dev1, use_grouped_mm=False, seed=404)
    bank_fast = _make_bank(num_experts=n_exp, d=d, h=h, residency_device=dev1, use_grouped_mm=True, seed=404)
    bank_ref.configure_trainable_specialists(spec_ids)
    bank_fast.configure_trainable_specialists(spec_ids)
    bank_ref.train()
    bank_fast.train()

    for num_tok, top_k in ((1, 4), (1, 8), (64, 4), (256, 8)):
        torch.manual_seed(1000 + num_tok * 17 + top_k)
        x_base = torch.randn(num_tok, d, device=dev0, dtype=torch.bfloat16)
        tk_idx = torch.randint(0, n_exp, (num_tok, top_k), device=dev0, dtype=torch.long)
        tk_w = F.softmax(torch.randn(num_tok, top_k, device=dev0, dtype=torch.float32), dim=-1).to(torch.bfloat16)
        dy = torch.randn(num_tok, d, device=dev0, dtype=torch.bfloat16)

        x_ref = x_base.clone().requires_grad_(True)
        w_ref = tk_w.clone().requires_grad_(True)
        bank_ref.zero_pending_grads()
        out_ref = bank_ref(x_ref, tk_idx, w_ref)
        out_ref.backward(dy)

        x_fast = x_base.clone().requires_grad_(True)
        w_fast = tk_w.clone().requires_grad_(True)
        bank_fast.zero_pending_grads()
        out_fast = bank_fast(x_fast, tk_idx, w_fast)
        out_fast.backward(dy)
        bank_fast.flush_async_grads()

        assert out_fast.device == dev0 and x_fast.grad.device == dev0 and w_fast.grad.device == dev0
        fwd_rel = float((out_fast.detach().float() - out_ref.detach().float()).norm() / out_ref.detach().float().norm().clamp_min(1e-6))
        dx_rel = float((x_fast.grad.float() - x_ref.grad.float()).norm() / x_ref.grad.float().norm().clamp_min(1e-6))
        dw_rel = float((w_fast.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp_min(1e-6))
        # Fast path uses vLLM-exact shared `w13` scale_2 for active specialists vs independent scale_2 in legacy STE (~0.8% grid delta)
        assert fwd_rel < 1.5e-2, f"(T={num_tok},K={top_k}) fwd rel_L2={fwd_rel}"
        assert dx_rel < 1.5e-2, f"(T={num_tok},K={top_k}) dx rel_L2={dx_rel}"
        assert dw_rel < 1.5e-2, f"(T={num_tok},K={top_k}) d_topk_w rel_L2={dw_rel}"

        assert set(bank_fast._pending_grads.keys()) == set(bank_ref._pending_grads.keys())
        for key, g_ref in bank_ref._pending_grads.items():
            g_fast = bank_fast._pending_grads[key].float()
            rel = float((g_fast - g_ref.float()).norm() / g_ref.float().norm().clamp_min(1e-5))
            # Fast path uses shared `w13` scale_2 (~0.8% grid delta) + Per-Row Scaled FP8 E4M3 async D2H (~1.8% RMS)
            assert rel < 3.5e-2, f"(T={num_tok},K={top_k}) param grad {key} rel_L2={rel}"

    # Verify post-step `_packed_3d` refresh updates specialists and preserves 0.0 byte drift on all frozen experts!
    frozen_before = {e: bank_fast.get_packed_expert(e).gate_u8.cpu().clone() for e in range(n_exp) if e not in set(spec_ids)}
    updated = bank_fast.apply_accumulated_step(lr=2e-2, refresh_packed_cache=True, compute_device=dev1)
    assert updated > 0 and bank_fast._packed_3d_specialists_synced
    for e, orig_u8 in frozen_before.items():
        assert torch.equal(bank_fast.get_packed_expert(e).gate_u8.cpu(), orig_u8), f"Frozen expert {e} drifted on GPU!"
