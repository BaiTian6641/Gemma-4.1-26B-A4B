"""Unit tests for Qwen4-35B-A3B-Loop64 + SpecLoop-MP (Math/Physics Sub-Loop) + DSpark Drafter (`Q27.2`)."""
from __future__ import annotations

import torch
import torch.nn as nn

from gemma41.qwen4_engine import (
    Qwen4DSparkDrafter,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    Qwen4PassRouterAdapter,
    Qwen4SinkhornMHCMixer,
    sinkhorn_knopp_birkhoff,
)


class _Dummy4StreamLayer(nn.Module):
    def __init__(self, stream_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(stream_dim, stream_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.proj(x))


def test_sinkhorn_birkhoff_doubly_stochastic_and_non_expansive() -> None:
    torch.manual_seed(41026)
    logits = torch.randn(4, 4) * 2.0
    p = sinkhorn_knopp_birkhoff(logits, iters=32)
    assert torch.allclose(p.sum(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(p.sum(dim=-2), torch.ones(4), atol=1e-4)
    # Spectral norm of any doubly-stochastic matrix is <= 1
    smax = float(torch.linalg.svdvals(p).max().item())
    assert smax <= 1.0005

    mhc = Qwen4SinkhornMHCMixer(hidden_size=32, hc_count=4)
    h_entry = torch.randn(2, 6, 128)
    h_prev = h_entry + torch.randn(2, 6, 128) * 5.0
    h_in = mhc.prepare_reentry(h_entry, h_prev)
    rms_e = h_entry.view(2, 6, 4, 32).pow(2).mean(-1).sqrt()
    rms_in = h_in.view(2, 6, 4, 32).pow(2).mean(-1).sqrt()
    assert bool((rms_in <= rms_e + 1e-4).all())


def test_qwen4_loop64_step0_exact_identity_and_nonzero_grad() -> None:
    cfg = Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        loop_passes=2,
        hidden_size=32,
        hc_count=4,
        num_experts=16,
        router_adapter_rank=8,
        spec_rank=16,
        asymmetric_loop_enabled=False,
        math_physics_subloop=(20, 27),
        mp_formulation_subloop=None,
    )
    assert cfg.effective_main_layers == 64
    layers = nn.ModuleList([_Dummy4StreamLayer(128) for _ in range(40)])
    ctrl = Qwen4MiddleLoop64Controller(cfg)

    x = torch.randn(2, 5, 128)
    # Reference native 40L forward
    h_ref = x
    for lyr in layers:
        h_ref = lyr(h_ref)

    def _call(li: int, mod: nn.Module, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return mod(h)

    h_loop, tel = ctrl.forward_layers(layers, x, _call, use_mord_spec=False, enable_mp_subloop=True)
    max_diff = float((h_loop - h_ref).abs().max().item())
    assert max_diff == 0.0, f"Step-0 must be bit-exact 0.0 identity, got {max_diff}"
    assert tel["effective_main_layers"] == 64

    # Verify non-zero step-1 gradient on both Pass-2 gate and Math/Physics sub-loop gate!
    loss = h_loop.pow(2).mean()
    loss.backward()
    assert ctrl.bridge_pass2.alpha_gate.grad is not None
    assert float(ctrl.bridge_pass2.alpha_gate.grad.abs().max().item()) > 0.0
    assert ctrl.bridge_mp is not None and ctrl.bridge_mp.alpha_gate.grad is not None
    assert float(ctrl.bridge_mp.alpha_gate.grad.abs().max().item()) > 0.0


def test_math_physics_subloop_zero_tax_on_casual_dialogue_tokens() -> None:
    cfg = Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        loop_passes=2,
        hidden_size=32,
        hc_count=4,
        num_experts=16,
        router_adapter_rank=8,
        spec_rank=16,
        asymmetric_loop_enabled=False,
        math_physics_subloop=(20, 27),
        mp_formulation_subloop=None,
    )
    layers = nn.ModuleList([_Dummy4StreamLayer(128) for _ in range(40)])
    ctrl = Qwen4MiddleLoop64Controller(cfg).eval()
    # Non-zero MP gate to verify conditional masking genuinely distinguishes casual vs math tokens
    with torch.no_grad():
        ctrl.bridge_mp.alpha_gate.fill_(0.5)

    pass3_calls = []

    def _call(li: int, mod: nn.Module, h: torch.Tensor, pass_idx: int) -> torch.Tensor:
        if pass_idx == 3:
            pass3_calls.append(li)
        return mod(h)

    x = torch.randn(1, 6, 128)
    # 1. Casual dialogue: 0% MP tokens -> ZERO pass-3 layer executions!
    casual_mask = torch.zeros(1, 6, dtype=torch.bool)
    _, tel_c = ctrl.forward_layers(layers, x, _call, enable_mp_subloop=True, force_mp_mask=casual_mask)
    assert tel_c["mp_trigger_ratio"] == 0.0
    assert len(pass3_calls) == 0

    # 2. Math/Physics derivation: 2/6 tokens trigger pass-3 strictly on L20..L27 (8 layers)
    mp_mask = torch.tensor([[False, False, True, True, False, False]])
    _, tel_m = ctrl.forward_layers(layers, x, _call, enable_mp_subloop=True, force_mp_mask=mp_mask)
    assert abs(tel_m["mp_trigger_ratio"] - (2.0 / 6.0)) < 1e-5
    assert pass3_calls == list(range(20, 28))


def test_pass_router_adapter_and_dspark_drafter() -> None:
    rad = Qwen4PassRouterAdapter(hidden_size=64, num_experts=256, rank=16)
    x = torch.randn(3, 64)
    # Zero-init up_proj -> exact zero residual at step 0
    assert float(rad(x).abs().max().item()) == 0.0

    drafter = Qwen4DSparkDrafter(
        target_hidden=64,
        num_taps=5,
        d_draft=64,
        n_layers=2,
        n_heads=4,
        markov_rank=32,
        max_block_size=12,
        hot_vocab_size=256,
    )
    taps = torch.randn(2, 5 * 64)
    anc = torch.randn(2, 64)
    u = drafter.draft_parallel_features(taps, anc, block_size=10)
    assert u.shape == (2, 9, 64)
    hot_w = torch.randn(256, 64)
    logits, surv = drafter.dspark_markov_step(u[:, 0, :], anc, hot_w)
    assert logits.shape == (2, 256)
    assert surv.shape == (2,)
    b_eff = drafter.dynamic_truncate_block_len(torch.tensor([0.9, 0.8, 0.7, 0.2, 0.1]), threshold=0.45)
    assert b_eff == 3
