"""Unit and Dual-Blackwell GPU tests for Q28 Bio-Inspired `CorticalVerticalMHC`, `TriPeak-Loop` (up to 4 adaptive micro-iters),
Orthogonal Specialist Subspace Rotation (`64 -> 96 -> 128/256`), DSpark Residual Alignment, and W1 Triton 3.9.0 Fused NVFP4 Pack.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.nvfp4_qat import (
    Block16FP8MasterMatrix,
    pack_modelopt_nvfp4_weight,
    triton_pack_modelopt_nvfp4_3d_inplace,
)
from gemma41.split_moe_trainer import DDR5ExpertBankOptimizer
from gemma41.qwen4_engine.qwen4_loop64 import (
    AdaptiveDendriticActivation,
    CorticalVerticalMHC,
    Qwen4DSparkDrafter,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    sinkhorn_knopp_birkhoff,
)
from gemma41.qwen4_engine.qwen4_split_moe import PackedNVFP4Expert, Qwen4SurgicalMoEBank


class _ToyLayer(nn.Module):
    def __init__(self, stream_dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(stream_dim, stream_dim, generator=g) * (0.04 / (stream_dim ** 0.5)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(x @ self.w) * 0.05


def test_adaptive_dendritic_activation_blends_and_grads() -> None:
    torch.manual_seed(7)
    act = AdaptiveDendriticActivation()
    g = torch.randn(2, 8, 32, requires_grad=True)
    u = torch.randn(2, 8, 32, requires_grad=True)
    out = act(g, u)
    assert out.shape == g.shape
    out.pow(2).mean().backward()
    assert act.act_logits.grad is not None and float(act.act_logits.grad.abs().sum()) > 0.0
    assert g.grad is not None and u.grad is not None


def test_cortical_vertical_mhc_step0_identity_and_birkhoff_stability() -> None:
    torch.manual_seed(11)
    mod = CorticalVerticalMHC(hidden_size=32, hc_count=4, attn_rank=16, sinkhorn_iters=12)
    h = torch.randn(2, 6, 128, requires_grad=True)
    lm1 = torch.randn(2, 6, 128)
    lm2 = torch.randn(2, 6, 128)

    out = mod(h, [lm1, lm2])
    assert float((out - h).abs().max().item()) == 0.0

    # Spectral norm of Birkhoff doubly-stochastic matrix must satisfy ||P||_2 <= 1 + 1e-4
    p_mat = sinkhorn_knopp_birkhoff(mod.mix_logits, iters=12)
    smax = float(torch.linalg.svdvals(p_mat).max().item())
    assert smax <= 1.0005

    # Step-1 gradient on zero-init exit gate must be immediately non-zero!
    loss = out.pow(2).mean()
    loss.backward()
    assert mod.vert_alpha_gate.grad is not None
    assert float(mod.vert_alpha_gate.grad.abs().sum().item()) > 0.0


def test_tripeak_loop_4iter_step0_identity_and_adaptive_halting() -> None:
    torch.manual_seed(42)
    cfg = Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        hidden_size=16,
        hc_count=4,
        num_experts=32,
        router_adapter_rank=8,
        spec_rank=16,
        planning_subloop=(20, 27),
        mp_max_micro_iters=4,
        vertical_attn_rank=8,
        enable_cortical_vertical_mhc=True,
    )
    assert cfg.planning_subloop is not None
    assert not (cfg.planning_subloop[0] <= 31 <= cfg.planning_subloop[1])

    ctrl = Qwen4MiddleLoop64Controller(cfg)
    layers = nn.ModuleList([_ToyLayer(cfg.stream_dim, 100 + i) for i in range(40)])
    x0 = torch.randn(1, 5, cfg.stream_dim)

    def _call(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return lyr(h_in)

    # Native 40L reference
    h_ref = x0
    for li in range(40):
        h_ref = layers[li](h_ref)

    # Full TriPeak-Loop with 4 micro-iterations + Planning Peak + CorticalVerticalMHC must be BIT-EXACT at step 0!
    ctrl.eval()
    force_all = torch.ones((1, 5), dtype=torch.bool)
    with torch.no_grad():
        # Set halt head bias negative so all 4 micro-iterations execute!
        assert ctrl.mp_halt_head is not None
        nn.init.constant_(ctrl.mp_halt_head[-1].bias, -10.0)
        nn.init.zeros_(ctrl.mp_halt_head[-1].weight)
        h_loop, tel = ctrl.forward_layers(
            layers,
            x0,
            _call,
            enable_mp_subloop=True,
            enable_mp_formulation=True,
            enable_plan_peak=True,
            mp_micro_iters=4,
            force_mp_mask=force_all,
            force_plan_mask=force_all,
        )
    assert float((h_loop - h_ref).abs().max().item()) == 0.0
    assert tel["mp_micro_iters_run"] == 4
    assert "L27_plan_delta" in tel["taps"] and "L15_form_delta" in tel["taps"] and "L35_mp_anchor_delta" in tel["taps"]

    # Now verify adaptive early exit halts right after iter 1 when halt probability is high!
    with torch.no_grad():
        nn.init.constant_(ctrl.mp_halt_head[-1].bias, 10.0)
        _, tel_halt = ctrl.forward_layers(
            layers,
            x0,
            _call,
            enable_mp_subloop=True,
            enable_mp_formulation=True,
            enable_plan_peak=True,
            mp_micro_iters=4,
            force_mp_mask=force_all,
            force_plan_mask=force_all,
        )
    assert tel_halt["mp_micro_iters_run"] == 1


def test_orthogonal_subspace_rotation_preserves_cumulative_masters_zero_extra_slabs() -> None:
    torch.manual_seed(99)
    n_exp, d, h = 64, 32, 16

    def _make_packed(li: int, eid: int) -> PackedNVFP4Expert:
        wg = torch.randn(h, d) * 0.05
        wu = torch.randn(h, d) * 0.05
        wd = torch.randn(d, h) * 0.05
        gu, gs, gs2 = pack_modelopt_nvfp4_weight(wg)
        uu, us, us2 = pack_modelopt_nvfp4_weight(wu)
        du, ds, ds2 = pack_modelopt_nvfp4_weight(wd)
        return PackedNVFP4Expert(gu, gs, gs2, uu, us, us2, du, ds, ds2)

    bank = Qwen4SurgicalMoEBank(
        layer_idx=20,
        num_experts=n_exp,
        hidden_size=d,
        moe_intermediate_size=h,
        expert_loader_fn=_make_packed,
        residency_device="cpu",
    )
    bank.compile_packed_3d_cache(release_dict=True)
    opt = DDR5ExpertBankOptimizer(lr=1e-4, rank=8)

    # Round 0: 16 experts [0..15]
    bank.configure_trainable_specialists(list(range(0, 16)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 16
    assert len(bank.trainable_specialist_ids) == 16
    assert bank._acc_gate_slab is not None and bank._acc_gate_slab.shape[0] == 16

    # Round 1: Keep 8 anchors [0..7] + rotate 8 fresh [16..23] -> 24 cumulative masters, STILL only 16 slab slots!
    bank.configure_trainable_specialists(list(range(0, 8)) + list(range(16, 24)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 24
    assert len(bank.trainable_specialist_ids) == 16
    assert bank._acc_gate_slab.shape[0] == 16

    # Round 2: Keep 8 anchors [0..7] + rotate 8 fresh [24..31] -> 32/64 (50%) cumulative masters, STILL 16 slab slots!
    bank.configure_trainable_specialists(list(range(0, 8)) + list(range(24, 32)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 32
    assert len(bank.trainable_specialist_ids) == 16
    assert bank._acc_gate_slab.shape[0] == 16


def test_dspark_residual_prev_hidden_preserves_exact_lm_head_scale() -> None:
    torch.manual_seed(13)
    drafter = Qwen4DSparkDrafter(target_hidden=64, num_taps=5, d_draft=32, n_layers=2, n_heads=4, markov_rank=16, hot_vocab_size=128)
    nn.init.zeros_(drafter.markov_up.weight)
    u_k = torch.randn(4, 32)
    prev_emb = torch.randn(4, 64)
    # Simulate Qwen4's large post-RMSNorm channel scale (e.g. 8.0x)
    prev_h = torch.randn(4, 64) * 8.0
    hot_w = torch.randn(128, 64) * 0.1
    logits, surv, h_pred = drafter.dspark_markov_step(u_k, prev_emb, hot_w, prev_hidden=prev_h, return_hidden=True)
    assert float((h_pred - prev_h).abs().max().item()) == 0.0
    assert float((logits - prev_h @ hot_w.t()).abs().max().item()) < 1e-5
    assert surv.shape == (4,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton NVFP4 3D pack & batched APOLLO test")
def test_gpu_triton_pack_nvfp4_3d_bit_exact_and_batched_apollo_parity() -> None:
    dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    torch.manual_seed(2026)
    with torch.cuda.device(dev):
        S, E_tot, R, C = 8, 32, 64, 128
        w3d = torch.randn(S, R, C, device=dev, dtype=torch.float32) * 0.25
        s2 = w3d.abs().amax(dim=(1, 2)).div(6.0 * 448.0).clamp_min(1e-12)
        eids = torch.tensor([1, 4, 7, 11, 15, 19, 24, 30], dtype=torch.long, device=dev)

        dst_u8 = torch.zeros((E_tot, R, C // 2), dtype=torch.uint8, device=dev)
        dst_sc = torch.zeros((E_tot, R, C // 16), dtype=torch.float8_e4m3fn, device=dev)
        dst_s2 = torch.zeros((E_tot,), dtype=torch.float32, device=dev)

        triton_pack_modelopt_nvfp4_3d_inplace(w3d, s2, eids, dst_u8, dst_sc, dst_s2)

        for i, eid in enumerate(eids.tolist()):
            ref_u8, ref_sc, ref_s2 = pack_modelopt_nvfp4_weight(w3d[i], fixed_weight_scale_2=s2[i])
            assert int((dst_u8[eid] != ref_u8).sum().item()) == 0
            assert int((dst_sc[eid].view(torch.uint8) != ref_sc.view(torch.uint8)).sum().item()) == 0
            assert float((dst_s2[eid] - ref_s2).abs().item()) < 1e-7

        # Batched 3D APOLLO vs scalar `step_expert_matrix` exact parity
        opt_b = DDR5ExpertBankOptimizer(lr=1e-4, rank=16)
        opt_s = DDR5ExpertBankOptimizer(lr=1e-4, rank=16)
        masters_b, masters_s, grads, keys = [], [], [], []
        for i in range(4):
            w0 = torch.randn(64, 128) * 0.1
            g0 = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            masters_b.append(Block16FP8MasterMatrix.from_fp32(w0))
            masters_s.append(Block16FP8MasterMatrix.from_fp32(w0))
            grads.append(g0)
            keys.append(f"L20_E{i}_gate")

        w_out_b = opt_b.step_layer_experts_batched(keys, masters_b, grads, grad_scale=0.5, compute_device=dev)
        assert w_out_b is not None and w_out_b.shape == (4, 64, 128)
        for i in range(4):
            opt_s.step_expert_matrix(keys[i], masters_s[i], grads[i].float() * 0.5, grad_scale=1.0, compute_device=dev)
            wb = masters_b[i].dequantize(dtype=torch.float32)
            ws = masters_s[i].dequantize(dtype=torch.float32)
            rel = float((wb - ws).norm().item() / (ws.norm().item() + 1e-8))
            assert rel < 1e-3, f"Batched vs scalar APOLLO mismatch: rel={rel}"
