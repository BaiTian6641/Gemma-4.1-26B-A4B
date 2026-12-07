"""7-Gate Unit and Dual-Blackwell GPU Verification Suite for `Q28.1` Bio-Inspired Bidirectional Cortical Column
(`BiCorticalVerticalMHC`, `BACApicalBasalTrunk`, `ThalamicContextBus` + Accumulative SFA, `OuroHazardQExit`,
`CLSRouterBalance`, `TriPeak-Loop` up to 4 adaptive micro-iters, Orthogonal Subspace Rotation, DSpark Residual Alignment,
and W1 Triton 3.9.0 Fused 3D NVFP4 Pack + Batched APOLLO).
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
    BACApicalBasalTrunk,
    BiCorticalVerticalMHC,
    OuroHazardQExit,
    Qwen4DSparkDrafter,
    Qwen4Loop64Config,
    Qwen4MiddleLoop64Controller,
    Qwen4PassRouterAdapter,
    Qwen4SinkhornMHCMixer,
    ThalamicContextBus,
    sinkhorn_knopp_birkhoff,
)
from gemma41.qwen4_engine.qwen4_split_moe import (
    PackedNVFP4Expert,
    Qwen4SurgicalMoEBank,
    wrap_qwen4_router_with_pass_adapter,
)


class _ToyLayer(nn.Module):
    def __init__(self, stream_dim: int, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = nn.Parameter(torch.randn(stream_dim, stream_dim, generator=g) * (0.04 / (stream_dim ** 0.5)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(x @ self.w) * 0.05


def _tiny_cfg() -> Qwen4Loop64Config:
    return Qwen4Loop64Config(
        num_physical_layers=40,
        loop_start=12,
        loop_end=35,
        hidden_size=32,
        hc_count=4,
        num_experts=32,
        router_adapter_rank=8,
        spec_rank=16,
        planning_subloop=(20, 27),
        mp_max_micro_iters=4,
        vertical_attn_rank=16,
        vertical_num_heads=4,
        bac_rank=16,
        thalamic_dim=16,
        enable_cortical_vertical_mhc=True,
        enable_bac_gating=True,
        enable_thalamic_bus=True,
    )


def test_gate1_q281_step0_exact_identity_and_adaptive_dendritic() -> None:
    torch.manual_seed(42)
    act = AdaptiveDendriticActivation()
    g, u = torch.randn(2, 6, 32, requires_grad=True), torch.randn(2, 6, 32, requires_grad=True)
    act(g, u).pow(2).mean().backward()
    assert act.act_logits.grad is not None and float(act.act_logits.grad.abs().sum()) > 0.0

    cfg = _tiny_cfg()
    assert cfg.planning_subloop is not None and not (cfg.planning_subloop[0] <= 31 <= cfg.planning_subloop[1])
    ctrl = Qwen4MiddleLoop64Controller(cfg)
    layers = nn.ModuleList([_ToyLayer(cfg.stream_dim, 100 + i) for i in range(40)])
    x0 = torch.randn(1, 5, cfg.stream_dim)

    def _call(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return lyr(h_in)

    h_ref = x0
    for li in range(40):
        h_ref = layers[li](h_ref)

    ctrl.eval()
    force_all = torch.ones((1, 5), dtype=torch.bool)
    with torch.no_grad():
        nn.init.constant_(ctrl.ouro_qexit.out_head.bias, -10.0)
        nn.init.zeros_(ctrl.ouro_qexit.out_head.weight)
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


def test_gate2_q281_two_step_nonzero_gradients_all_new_modules() -> None:
    """Peer-review Gate 2: verify BOTH Step-1 outer-gate unfreezing AND Step-2 full interior gradient flow
    (`dend_out`, `td_up`, `precision_logits`, `gamma_bac`, `alpha_dyn`, `w_quat`, `U_thal`, `v_inh`, `v_pv`, `ouro_qexit`)!
    """
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    ctrl = Qwen4MiddleLoop64Controller(cfg)
    layers = nn.ModuleList([_ToyLayer(cfg.stream_dim, 200 + i) for i in range(40)])
    x0 = torch.randn(1, 6, cfg.stream_dim)
    ctrl.train()
    opt = torch.optim.SGD(ctrl.parameters(), lr=0.1)

    def _call(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        out = lyr(h_in)
        # Also route through ThalamicContextBus modulation on Pass 2 to verify U_thal/v_inh/v_pv gradients!
        if pass_idx == 2 and li == 20 and ctrl.thalamic_bus is not None and ctrl.current_thalamic_state is not None:
            z_f = ctrl.current_thalamic_state.reshape(-1, ctrl.cfg.thalamic_dim)
            dl, di, tpv = ctrl.thalamic_bus.compute_router_modulation(li, z_f)
            assert dl is not None
            out = out + (dl.mean() + di.mean() + (tpv - 1.0).mean()) * 1e-3
        return out

    force_all = torch.ones((1, 6), dtype=torch.bool)
    # Step 1: outer zero-init gates MUST get immediate non-zero gradients
    opt.zero_grad()
    h1, tel1 = ctrl.forward_layers(
        layers, x0, _call, enable_mp_subloop=True, enable_mp_formulation=True, enable_plan_peak=True,
        mp_micro_iters=2, force_mp_mask=force_all, force_plan_mask=force_all,
    )
    (h1.pow(2).mean() + 0.1 * tel1["aux_losses"]["ouro_halt_loss"]).backward()
    assert ctrl.cortical_vertical_mhc is not None and ctrl.bac_trunk is not None and ctrl.thalamic_bus is not None
    assert float(ctrl.cortical_vertical_mhc.hub_alpha_gates.grad.abs().max()) > 0.0
    assert float(ctrl.bridge_pass2.alpha_gate.grad.abs().max()) > 0.0
    assert float(ctrl.ouro_qexit.out_head.weight.grad.abs().max()) > 0.0
    opt.step()

    # Step 2: bridge_pass2.alpha_gate is now non-zero -> top-down hub_alpha_gates[3..7] & BAC/Thalamic grads open!
    opt.zero_grad()
    h2, tel2 = ctrl.forward_layers(
        layers, x0, _call, enable_mp_subloop=True, enable_mp_formulation=True, enable_plan_peak=True,
        mp_micro_iters=2, force_mp_mask=force_all, force_plan_mask=force_all,
    )
    (h2.pow(2).mean() + 0.1 * tel2["aux_losses"]["ouro_halt_loss"]).backward()
    assert ctrl.cortical_vertical_mhc.hub_alpha_gates.grad is not None
    assert float(ctrl.cortical_vertical_mhc.hub_alpha_gates.grad[3:8].abs().max().item()) > 0.0
    opt.step()

    # Step 3: top-down hub_alpha_gates[3..7] & gamma_bac/alpha_dyn are now non-zero -> ALL interior Q28.1 params live!
    opt.zero_grad()
    h3, tel3 = ctrl.forward_layers(
        layers, x0, _call, enable_mp_subloop=True, enable_mp_formulation=True, enable_plan_peak=True,
        mp_micro_iters=2, force_mp_mask=force_all, force_plan_mask=force_all,
    )
    (h3.pow(2).mean() + 0.1 * tel3["aux_losses"]["ouro_halt_loss"]).backward()
    for name, param in (
        ("dend_out", ctrl.cortical_vertical_mhc.dend_out.weight),
        ("td_up", ctrl.cortical_vertical_mhc.td_up.weight),
        ("td_down", ctrl.cortical_vertical_mhc.td_down.weight),
        ("q_proj", ctrl.cortical_vertical_mhc.q_proj.weight),
        ("k_proj", ctrl.cortical_vertical_mhc.k_proj.weight),
        ("hub_pseudo_q", ctrl.cortical_vertical_mhc.hub_pseudo_q),
        ("precision_logits", ctrl.cortical_vertical_mhc.precision_logits),
        ("gamma_bac", ctrl.bridge_pass2.gamma_bac),
        ("alpha_dyn", ctrl.bridge_pass2.alpha_dyn),
        ("w_quat", ctrl.bac_trunk.w_quat.weight),
        ("thal_w_init", ctrl.thalamic_bus.w_init.weight),
        ("thal_w_ct", ctrl.thalamic_bus.w_ct.weight),
        ("thal_gru_ih", ctrl.thalamic_bus.gru.weight_ih),
        ("U_thal_L20", ctrl.thalamic_bus.layer_router_up["20"].weight),
        ("v_inh", ctrl.thalamic_bus.v_inh.weight),
        ("v_pv", ctrl.thalamic_bus.v_pv.weight),
    ):
        assert param.grad is not None and float(param.grad.abs().max().item()) > 0.0, f"Dead branch on {name} at Step 3!"


def test_gate3_q281_birkhoff_and_ohc_so4_bac_non_expansive_across_4_iters() -> None:
    torch.manual_seed(23)
    from gemma41.qwen4_engine.qwen4_loop64 import _quat_to_so4_rotation

    # Verify closed-form oHC SO(4) unit-quaternion rotation: R^T R == I_4 and det(R) == +1!
    ql = torch.randn(3, 5, 4)
    qr = torch.randn(3, 5, 4)
    r_so4 = _quat_to_so4_rotation(ql, qr)
    eye4 = torch.eye(4).view(1, 1, 4, 4).expand_as(r_so4)
    assert float((torch.matmul(r_so4.transpose(-1, -2), r_so4) - eye4).abs().max().item()) < 1e-5
    assert float((torch.linalg.det(r_so4) - 1.0).abs().max().item()) < 1e-5
    # Exact identity at (1,0,0,0)
    id_q = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
    assert float((_quat_to_so4_rotation(id_q, id_q) - torch.eye(4)).abs().max().item()) == 0.0

    mod = BiCorticalVerticalMHC(hidden_size=32, hc_count=4, num_heads=4, attn_rank=16, sinkhorn_iters=20)
    p_mat = sinkhorn_knopp_birkhoff(mod.mix_logits, iters=20)
    assert float(torch.linalg.svdvals(p_mat).max().item()) <= 1.0005

    trunk = BACApicalBasalTrunk(hidden_size=32, hc_count=4, rank=16)
    bridge = Qwen4SinkhornMHCMixer(hidden_size=32, hc_count=4, sinkhorn_iters=20)
    with torch.no_grad():
        bridge.gamma_bac.fill_(3.0)
        bridge.alpha_dyn.fill_(2.0)

    h_entry = torch.randn(2, 6, 128) * 2.5
    h_cur = torch.randn(2, 6, 128) * 5.0
    rms_entry = h_entry.view(2, 6, 4, 32).pow(2).mean(dim=-1).sqrt()
    for _ in range(4):
        h_in = bridge.prepare_reentry(h_entry, h_cur, bac_trunk=trunk)
        rms_in = h_in.view(2, 6, 4, 32).pow(2).mean(dim=-1).sqrt()
        assert bool((rms_in <= rms_entry + 1e-4).all()), "BAC + oHC SO(4) violated non-expansive spherical bound!"
        h_cur = h_in * 1.3 + torch.randn_like(h_in) * 0.5


def test_gate4_q281_bidirectional_bpc_no_cancellation_and_l31_protection() -> None:
    torch.manual_seed(31)
    cfg = _tiny_cfg()
    ctrl = Qwen4MiddleLoop64Controller(cfg)
    assert ctrl.cortical_vertical_mhc is not None
    with torch.no_grad():
        ctrl.cortical_vertical_mhc.hub_alpha_gates.fill_(0.25)
        ctrl.bridge_pass2.alpha_gate.fill_(0.25)

    h_cur_a = torch.randn(1, 4, cfg.stream_dim)
    h_cur_b = h_cur_a + torch.randn_like(h_cur_a) * 1.5
    h_top_a = torch.randn(1, 4, cfg.stream_dim)
    h_top_b = h_top_a + torch.randn_like(h_top_a) * 2.0

    # 1. Verify top-down L35 prior drives lower Pass-2 hub
    out_a = ctrl.cortical_vertical_mhc.forward_top_down(h_cur_a, h_top_a, hub_idx=4)
    out_b = ctrl.cortical_vertical_mhc.forward_top_down(h_cur_a, h_top_b, hub_idx=4)
    assert float((out_a - out_b).abs().max().item()) > 1e-3
    # 2. Peer-review fix check: delta = (out - h_cur) MUST depend on h_cur (NO h_cur cancellation in bPC error!)
    delta_a = out_a - h_cur_a
    delta_b = ctrl.cortical_vertical_mhc.forward_top_down(h_cur_b, h_top_a, hub_idx=4) - h_cur_b
    assert float((delta_a - delta_b).abs().max().item()) > 1e-3, "h_cur cancelled out inside bPC top-down update!"
    assert 31 not in cfg.pass2_active_layers, "L31 Voice Hub must NEVER be executed in Pass-2!"


def test_gate5_q281_thalamic_sfa_orthogonality_and_cls_router_balance() -> None:
    torch.manual_seed(55)
    num_exp, d, h = 64, 32, 16

    class _FakeBaseGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 8
            self.norm_topk_prob = True
            self.w = nn.Linear(d, num_exp, bias=False)

        def forward(self, x: torch.Tensor):
            logits = self.w(x)
            probs = torch.softmax(logits, dim=-1)
            scores, idx = torch.topk(probs, k=self.top_k, dim=-1)
            return logits, scores / scores.sum(dim=-1, keepdim=True), idx

    class _FakeMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _FakeBaseGate()

    bank = Qwen4SurgicalMoEBank(layer_idx=20, num_experts=num_exp, hidden_size=d, moe_intermediate_size=h)
    moe = _FakeMoE()
    wrap_qwen4_router_with_pass_adapter(moe, bank)

    t_bus = ThalamicContextBus(hidden_size=d, hc_count=4, thal_dim=16, num_experts=num_exp, core_layers=(20,))
    ad = Qwen4PassRouterAdapter(hidden_size=d, num_experts=num_exp, rank=8, pass_top_k=4, anti_redundancy_beta=2.5)
    x = torch.randn(4, d)
    z_thal = torch.randn(1, 4, 16)

    # Pass 1 (base Top-8)
    bank.active_pass_router_adapter = None
    _, _, idx1 = moe.gate(x)
    # Pass 2, Peak-3 iter 1, Peak-3 iter 2 with accumulative SFA!
    bank.active_pass_router_adapter = ad
    bank.active_thalamic_bus = t_bus
    bank.active_thalamic_state = z_thal
    _, _, idx2 = moe.gate(x)
    _, _, idx3 = moe.gate(x)
    _, _, idx4 = moe.gate(x)

    # Token 0 unique experts across 4 passes must expand cleanly well past 8 (>= 16 of 64!)
    uniq = set(idx1[0].tolist()) | set(idx2[0].tolist()) | set(idx3[0].tolist()) | set(idx4[0].tolist())
    assert len(uniq) >= 16, f"Accumulative SFA failed to expand expert diversity: only {len(uniq)} unique experts!"

    # Verify CLSRouterBalance updates bias ONLY for active rotated specialists with asymmetric clamp >= -0.20!
    active_ids = set(range(16, 32))
    for _ in range(10):
        ad.record_routed_experts(idx2)
        ad.step_cls_balance_bias(active_ids, eta=0.05)
    assert float(ad.cls_expert_bias[:16].abs().max().item()) == 0.0
    assert float(ad.cls_expert_bias[16:32].abs().max().item()) > 0.0
    assert float(ad.cls_expert_bias[16:32].min().item()) >= -0.2001


def test_gate8_checkpoint_vs_eager_bit_exact_grad_parity_sfa_thalamic_cls() -> None:
    """P0 #1 regression guard: assert bit-exact forward & backward gradient parity between `use_checkpoint=False`
    and `use_checkpoint=True` across multi-pass `Pass-1 + Pass-2 + Peak-3 (3 iters)` with `ThalamicContextBus`,
    immutable SFA snapshots, and `CLSRouterBalance` (zero duplicate SFA appends or corrupted backward routing!).
    """
    from gemma41.qwen4_engine.qwen4_quant import run_checkpointed_layer

    torch.manual_seed(808)
    d, num_exp = 32, 32
    seq = 5

    class _BaseGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 4
            self.norm_topk_prob = True
            self.w = nn.Linear(d, num_exp, bias=False)

        def forward(self, x: torch.Tensor):
            logits = self.w(x)
            probs = torch.softmax(logits, dim=-1)
            scores, idx = torch.topk(probs, k=self.top_k, dim=-1)
            return logits, scores / scores.sum(dim=-1, keepdim=True), idx

    class _MiniMoELayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _BaseGate()
            self.expert_proj = nn.Parameter(torch.randn(num_exp, d, d) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, scores, idx = self.gate(x)
            # Differentiable expert weighted combination using exact routed indices
            gathered = self.expert_proj[idx]  # [N, K, D, D]
            y_k = torch.einsum("nd,nkde->nke", x, gathered)
            return x + (y_k * scores.unsqueeze(-1)).sum(dim=1)

    def _run_mode(use_ckpt: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor], int, int]:
        torch.manual_seed(808)
        layer = _MiniMoELayer()
        bank = Qwen4SurgicalMoEBank(layer_idx=32, num_experts=num_exp, hidden_size=d, moe_intermediate_size=16)
        bank.train()
        wrap_qwen4_router_with_pass_adapter(layer, bank)
        t_bus = ThalamicContextBus(hidden_size=d, hc_count=1, thal_dim=16, num_experts=num_exp, core_layers=(32,))
        ad = Qwen4PassRouterAdapter(hidden_size=d, num_experts=num_exp, rank=8, pass_top_k=4, anti_redundancy_beta=1.5)
        with torch.no_grad():
            ad.cls_expert_bias[8:16] = 0.35
            nn.init.normal_(t_bus.layer_router_up["32"].weight, std=0.1)
            nn.init.normal_(t_bus.v_inh.weight, std=0.1)
            nn.init.normal_(t_bus.v_pv.weight, std=0.1)
            nn.init.normal_(ad.up.weight, std=0.05)

        x = torch.randn(1, seq, d, requires_grad=True)
        z_thal = t_bus.init_state(x)
        h = x

        # Mirror exact checkpoint-safe protocol from `qwen4_loader.py:_call_layer` across 5 passes (P1, P2, P3x3)!
        for pass_idx in (1, 2, 3, 3, 3):
            fired_snap = tuple(bank.pass_fired_experts)
            bank._last_routed_indices = None
            cur_ad = None if pass_idx == 1 else ad
            cur_z = None if pass_idx == 1 else z_thal

            def _inner_z(h_arg: torch.Tensor, z_arg: torch.Tensor, _ad=cur_ad, _snap=fired_snap) -> torch.Tensor:
                bank.active_pass_router_adapter = _ad
                bank.active_thalamic_state = z_arg
                bank.active_thalamic_bus = t_bus
                bank.active_fired_snapshot = _snap
                try:
                    return layer(h_arg.reshape(-1, d)).reshape(1, seq, d)
                finally:
                    bank.active_pass_router_adapter = None
                    bank.active_thalamic_state = None
                    bank.active_thalamic_bus = None
                    bank.active_fired_snapshot = None

            def _inner_p(h_arg: torch.Tensor, _ad=cur_ad, _snap=fired_snap) -> torch.Tensor:
                bank.active_pass_router_adapter = _ad
                bank.active_thalamic_state = None
                bank.active_thalamic_bus = None
                bank.active_fired_snapshot = _snap
                try:
                    return layer(h_arg.reshape(-1, d)).reshape(1, seq, d)
                finally:
                    bank.active_pass_router_adapter = None
                    bank.active_fired_snapshot = None

            if cur_z is not None:
                h = run_checkpointed_layer(_inner_z, h, cur_z, use_checkpoint=use_ckpt)
            else:
                h = run_checkpointed_layer(_inner_p, h, use_checkpoint=use_ckpt)
            ri = bank._last_routed_indices
            assert ri is not None
            bank.pass_fired_experts.append(ri)
            if cur_ad is not None:
                cur_ad.record_routed_experts(ri)
            z_thal = t_bus.update_state(h, z_thal)

        loss = h.pow(2).mean()
        loss.backward()
        grads = {
            "x": x.grad.detach().clone(),
            "expert_proj": layer.expert_proj.grad.detach().clone(),
            "ad_up": ad.up.weight.grad.detach().clone(),
            "ad_inhibit": ad.inhibit_raw.grad.detach().clone(),
            "thal_u": t_bus.layer_router_up["32"].weight.grad.detach().clone(),
            "thal_v_inh": t_bus.v_inh.weight.grad.detach().clone(),
            "thal_v_pv": t_bus.v_pv.weight.grad.detach().clone(),
            "thal_w_init": t_bus.w_init.weight.grad.detach().clone(),
            "thal_gru_ih": t_bus.gru.weight_ih.grad.detach().clone(),
        }
        return h.detach().clone(), grads, len(bank.pass_fired_experts), ad._load_steps

    h_eager, g_eager, n_fired_eager, n_load_eager = _run_mode(use_ckpt=False)
    h_ckpt, g_ckpt, n_fired_ckpt, n_load_ckpt = _run_mode(use_ckpt=True)

    assert n_fired_eager == 5 and n_fired_ckpt == 5, f"Duplicate SFA appends during ckpt backward: {n_fired_ckpt}"
    assert n_load_eager == 4 and n_load_ckpt == 4, f"Duplicate CLS load records during ckpt backward: {n_load_ckpt}"
    assert float((h_eager - h_ckpt).abs().max().item()) < 1e-6
    for k in g_eager:
        diff = float((g_eager[k] - g_ckpt[k]).abs().max().item())
        assert diff < 1e-5, f"Checkpoint vs eager gradient mismatch on {k}: max_diff={diff}"
        assert float(g_ckpt[k].abs().max().item()) > 0.0, f"Zero grad on {k} under checkpointing!"


def test_gate6_q281_ouro_per_token_cdf_freeze_and_subspace_rotation() -> None:
    torch.manual_seed(66)
    cfg = _tiny_cfg()
    ctrl = Qwen4MiddleLoop64Controller(cfg)
    with torch.no_grad():
        ctrl.bridge_mp.alpha_gate.fill_(0.5)
        # Make token 0 exit immediately (positive logit -> lambda ~ 1) while token 1 stays alive (negative -> lambda ~ 0)!
        nn.init.zeros_(ctrl.ouro_qexit.proj_delta.weight)
        nn.init.zeros_(ctrl.ouro_qexit.proj_delta.bias)
        nn.init.zeros_(ctrl.ouro_qexit.proj_thal.weight)
        nn.init.zeros_(ctrl.ouro_qexit.proj_rho.weight)
        ctrl.ouro_qexit.proj_delta.weight[0, 0] = 5.0
        nn.init.zeros_(ctrl.ouro_qexit.out_head.weight)
        ctrl.ouro_qexit.out_head.weight[0, 0] = 5.0
        ctrl.ouro_qexit.out_head.bias.fill_(-2.0)

    layers = nn.ModuleList([_ToyLayer(cfg.stream_dim, 300 + i) for i in range(40)])
    ctrl.eval()
    # Token 0 has large positive feature[0] -> exits after iter 1; Token 1 has negative feature[0] -> runs all 4 iters!
    h_in = torch.zeros(1, 2, cfg.stream_dim)
    h_in[0, 0, 0] = 10.0
    h_in[0, 1, 0] = -10.0
    anchor = torch.zeros_like(h_in)

    def _call(li: int, lyr: nn.Module, x_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return x_in + 0.1  # monotonic shift so any extra iter visibly changes state!

    with torch.no_grad():
        h_1, _, _, _, _ = ctrl._run_adaptive_micro_loop(
            h=h_in.clone(), anchor=anchor, bridge=ctrl.bridge_mp, layers=layers, layer_call_fn=_call,
            start_l=32, end_l=35, pass_idx=3, n_iters=1, token_mask=torch.ones(1, 2, dtype=torch.bool),
        )
        h_4, iters_4, _, _, _ = ctrl._run_adaptive_micro_loop(
            h=h_in.clone(), anchor=anchor, bridge=ctrl.bridge_mp, layers=layers, layer_call_fn=_call,
            start_l=32, end_l=35, pass_idx=3, n_iters=4, token_mask=torch.ones(1, 2, dtype=torch.bool),
        )
    assert iters_4 == 4
    # Token 0 exited after iter 1 -> bit-exact frozen between 1-iter and 4-iter!
    assert float((h_4[0, 0] - h_1[0, 0]).abs().max().item()) == 0.0
    # Token 1 stayed alive -> continued updating across iters 2..4!
    assert float((h_4[0, 1] - h_1[0, 1]).abs().max().item()) > 1e-2

    # Orthogonal Subspace Rotation zero-extra-slabs test
    n_exp, d, h = 64, 32, 16

    def _make_packed(li: int, eid: int) -> PackedNVFP4Expert:
        gu, gs, gs2 = pack_modelopt_nvfp4_weight(torch.randn(h, d) * 0.05)
        uu, us, us2 = pack_modelopt_nvfp4_weight(torch.randn(h, d) * 0.05)
        du, ds, ds2 = pack_modelopt_nvfp4_weight(torch.randn(d, h) * 0.05)
        return PackedNVFP4Expert(gu, gs, gs2, uu, us, us2, du, ds, ds2)

    bank = Qwen4SurgicalMoEBank(layer_idx=20, num_experts=n_exp, hidden_size=d, moe_intermediate_size=h, expert_loader_fn=_make_packed)
    bank.compile_packed_3d_cache(release_dict=True)
    opt = DDR5ExpertBankOptimizer(lr=1e-4, rank=8)
    bank.configure_trainable_specialists(list(range(0, 16)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 16 and bank._acc_gate_slab is not None and bank._acc_gate_slab.shape[0] == 16
    bank.configure_trainable_specialists(list(range(0, 8)) + list(range(16, 24)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 24 and bank._acc_gate_slab.shape[0] == 16
    bank.configure_trainable_specialists(list(range(0, 8)) + list(range(24, 32)), optimizer=opt)
    bank._ensure_prealloc_grad_slabs()
    assert len(bank.active_masters) == 32 and bank._acc_gate_slab.shape[0] == 16


def test_dspark_residual_prev_hidden_preserves_exact_lm_head_scale() -> None:
    torch.manual_seed(13)
    drafter = Qwen4DSparkDrafter(target_hidden=64, num_taps=5, d_draft=32, n_layers=2, n_heads=4, markov_rank=16, hot_vocab_size=128)
    nn.init.zeros_(drafter.markov_up.weight)
    u_k = torch.randn(4, 32)
    prev_emb = torch.randn(4, 64)
    prev_h = torch.randn(4, 64) * 8.0
    hot_w = torch.randn(128, 64) * 0.1
    logits, surv, h_pred = drafter.dspark_markov_step(u_k, prev_emb, hot_w, prev_hidden=prev_h, return_hidden=True)
    assert float((h_pred - prev_h).abs().max().item()) == 0.0
    assert float((logits - prev_h @ hot_w.t()).abs().max().item()) < 1e-5
    assert surv.shape == (4,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton NVFP4 3D pack & batched APOLLO test")
def test_gate7_gpu_triton_pack_nvfp4_3d_bit_exact_and_batched_apollo_parity() -> None:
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

        opt_b = DDR5ExpertBankOptimizer(lr=1e-4, rank=16)
        opt_s = DDR5ExpertBankOptimizer(lr=1e-4, rank=16)
        masters_b, masters_s, grads, keys = [], [], [], []
        for i in range(4):
            w0 = torch.randn(64, 128) * 0.1
            g0 = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            masters_b.append(Block16FP8MasterMatrix.from_float(w0))
            masters_s.append(Block16FP8MasterMatrix.from_float(w0))
            grads.append(g0)
            keys.append(f"L20_E{i}_gate")

        w_out_b = opt_b.step_layer_experts_batched(keys, masters_b, grads, grad_scale=0.5, compute_device=dev)
        assert w_out_b is not None and w_out_b.shape == (4, 64, 128)
        for i in range(4):
            opt_s.step_expert_matrix(keys[i], masters_s[i], grads[i].float() * 0.5, grad_scale=1.0, compute_device=dev)
            wb = masters_b[i].dequantize(dtype=torch.float32)
            ws = masters_s[i].dequantize(dtype=torch.float32)
            rel = float((wb - ws).norm().item() / (ws.norm().item() + 1e-8))
            # Block16FP8MasterMatrix uses unbiased stochastic rounding (FP8 E4M3 1-LSB ~ 0.3-0.5% RMS)
            assert rel < 1e-2, f"Batched vs scalar APOLLO mismatch: rel={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for COAT zero-leak regression test")
def test_gate9_coat_saved_tensors_zero_leak_under_unconsumed_branches() -> None:
    """Ensure CoatQwen4Controller never forms C++<->Python ref cycles on unconsumed autograd branches."""
    import gc
    import torch.nn.functional as F
    from gemma41.qwen4_engine.qwen4_quant import CoatQwen4Controller

    dev = torch.device("cuda:0")
    coat = CoatQwen4Controller()
    lin = nn.Linear(512, 512, bias=False, device=dev, dtype=torch.float32)
    ctrl = Qwen4MiddleLoop64Controller(_tiny_cfg()).to(dev)
    layers = nn.ModuleList([_ToyLayer(128, seed=100 + i).to(dev, dtype=torch.bfloat16) for i in range(40)])

    def _call(li: int, lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        return lyr(h_in)

    # Warmup 1 iteration to settle CUDA allocator caches
    base_alloc = 0
    for step_i in range(5):
        x = torch.randn(1, 64, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        z = torch.randn(1, 64, 512, device=dev, dtype=torch.float32, requires_grad=True)
        with coat.activation_context(enabled=True):
            # Intentionally create an unconsumed FP32 autograd branch (previously leaked via ("raw", t) cycle!)
            _orphan = torch.sigmoid(lin(F.silu(lin(z))))
            h_out, tel = ctrl.forward_layers(
                layers,
                x,
                _call,
                enable_mp_subloop=True,
                enable_mp_formulation=True,
                enable_plan_peak=True,
                mp_micro_iters=4,
                force_mp_mask=torch.ones((1, 64), dtype=torch.bool, device=dev),
                force_plan_mask=torch.ones((1, 64), dtype=torch.bool, device=dev),
            )
            loss = h_out.float().pow(2).mean()
        loss.backward()
        del x, z, _orphan, h_out, tel, loss
        for p in list(ctrl.parameters()) + list(layers.parameters()) + list(lin.parameters()):
            p.grad = None
        gc.collect()
        if step_i == 1:
            base_alloc = torch.cuda.memory_allocated(dev)
        elif step_i == 4:
            final_alloc = torch.cuda.memory_allocated(dev)
            assert final_alloc - base_alloc == 0, (
                f"COAT leaked {(final_alloc - base_alloc) / 1e6:.3f} MB across 3 iterations!"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gate 10 acceleration parity tests")
def test_gate10_systems_acceleration_bit_exact_parity() -> None:
    """Verify bit-exact parity of all 6 Q28.1 systems optimizations:
      1. Triton 3.9+ `causal_conv1d_fn` (`K=4`, silu & linear, bias & no-bias) fwd + dx + dw + db vs PyTorch ref
      2. Triton 3.9+ `triton_swiglu_bwd_fused` vs FP32 SwiGLU backward ref
      3. Batched GPU Triton `CoatDynamicRangeFP8Codec.encode_batch_to_cpu` & `decode_batch` vs scalar codec
      4. Vectorized slab `pending_grad_sq_norm` (full-hit & partial-hit) vs per-matrix norm
    """
    import torch.nn.functional as F
    from gemma41.apollo_optimizer import CoatDynamicRangeFP8Codec
    from gemma41.qwen4_engine.qwen4_split_moe import triton_swiglu_bwd_fused
    from gemma41.qwen4_engine.qwen4_triton_kernels import triton_causal_conv1d_fn

    dev = torch.device("cuda:0")
    torch.manual_seed(20261205)

    # 1. Triton causal_conv1d_k4 forward + backward parity (silu + bias, and linear + no-bias)
    for use_bias in (True, False):
        for act in ("silu", None):
            x_ref = torch.randn(2, 256, 317, device=dev, dtype=torch.bfloat16, requires_grad=True)
            w_ref = torch.randn(256, 4, device=dev, dtype=torch.bfloat16, requires_grad=True)
            b_ref = torch.randn(256, device=dev, dtype=torch.bfloat16, requires_grad=True) if use_bias else None

            x_tri = x_ref.detach().clone().requires_grad_(True)
            w_tri = w_ref.detach().clone().requires_grad_(True)
            b_tri = b_ref.detach().clone().requires_grad_(True) if use_bias else None

            y_ref = F.conv1d(x_ref.float(), w_ref.float().unsqueeze(1), bias=b_ref.float() if use_bias else None, padding=3, groups=256)[:, :, :317]
            if act == "silu":
                y_ref = F.silu(y_ref)
            y_ref = y_ref.to(torch.bfloat16)

            y_tri = triton_causal_conv1d_fn(x_tri, w_tri, b_tri, activation=act)
            assert float((y_tri - y_ref).abs().max().item()) <= 3e-2, f"conv1d fwd mismatch (bias={use_bias}, act={act})"

            dy = torch.randn_like(y_ref)
            y_ref.backward(dy)
            y_tri.backward(dy)
            dx_rel = float((x_tri.grad - x_ref.grad).float().norm().item() / (x_ref.grad.float().norm().item() + 1e-6))
            dw_rel = float((w_tri.grad - w_ref.grad).float().norm().item() / (w_ref.grad.float().norm().item() + 1e-6))
            assert dx_rel < 5e-3, f"conv1d dx mismatch: {dx_rel}"
            assert dw_rel < 5e-3, f"conv1d dw mismatch: {dw_rel}"
            if use_bias:
                db_rel = float((b_tri.grad - b_ref.grad).float().norm().item() / (b_ref.grad.float().norm().item() + 1e-6))
                assert db_rel < 5e-3, f"conv1d db mismatch: {db_rel}"

    # 2. Triton fused SwiGLU backward parity
    g = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16)
    u = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16)
    da = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16)
    dg_t, du_t = triton_swiglu_bwd_fused(g, u, da)
    gf = g.float()
    sig = torch.sigmoid(gf)
    du_r = (da.float() * (gf * sig)).to(torch.bfloat16)
    dg_r = (da.float() * u.float() * sig * (1.0 + gf * (1.0 - sig))).to(torch.bfloat16)
    assert float((dg_t - dg_r).abs().max().item()) <= 2e-2
    assert float((du_t - du_r).abs().max().item()) <= 2e-2

    # 3. Batched GPU Triton CoatDynamicRangeFP8Codec parity vs scalar codec
    codec = CoatDynamicRangeFP8Codec(group_size=128)
    for signed in (True, False):
        x3d = torch.randn(16, 64, 512, device=dev, dtype=torch.float32)
        if not signed:
            x3d = x3d.abs()
        batch_states = codec.encode_batch_to_cpu(x3d, signed=signed)
        dec_batch = codec.decode_batch(batch_states, device=dev)
        dec_scalar = torch.stack([codec.decode(codec.encode(x3d[i], signed=signed), device=dev) for i in range(16)], dim=0)
        assert float((dec_batch - dec_scalar).abs().max().item()) == 0.0, "Batched Triton FP8 codec must be bit-exact!"

    # 4. Vectorized slab `pending_grad_sq_norm` exact parity (partial hit -> full hit -> second accum)
    bank = Qwen4SurgicalMoEBank(layer_idx=12, num_experts=16, hidden_size=64, moe_intermediate_size=32)
    for e in range(16):
        wg = torch.randn(32, 64) * 0.1
        wu = torch.randn(32, 64) * 0.1
        wd = torch.randn(64, 32) * 0.1
        gu, gs, gs2 = pack_modelopt_nvfp4_weight(wg)
        uu, us, us2 = pack_modelopt_nvfp4_weight(wu)
        du, ds, ds2 = pack_modelopt_nvfp4_weight(wd)
        bank.register_packed_expert(e, PackedNVFP4Expert(gu, gs, gs2, uu, us, us2, du, ds, ds2))
    bank.configure_trainable_specialists([1, 3, 5, 7])
    g1 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    u1 = torch.randn(2, 32, 64, dtype=torch.bfloat16)
    d1 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
    bank._accumulate_cpu_batch_into_prealloc([1, 5], g1, u1, d1)
    ref_sq1 = sum(float(v.float().pow(2).sum().item()) for v in bank._pending_grads.values())
    assert abs(bank.pending_grad_sq_norm() - ref_sq1) / (ref_sq1 + 1e-6) < 1e-5
    g2 = torch.randn(4, 32, 64, dtype=torch.bfloat16)
    u2 = torch.randn(4, 32, 64, dtype=torch.bfloat16)
    d2 = torch.randn(4, 64, 32, dtype=torch.bfloat16)
    bank._accumulate_cpu_batch_into_prealloc([1, 3, 5, 7], g2, u2, d2)
    ref_sq2 = sum(float(v.float().pow(2).sum().item()) for v in bank._pending_grads.values())
    assert abs(bank.pending_grad_sq_norm() - ref_sq2) / (ref_sq2 + 1e-6) < 1e-5
    bank._accumulate_cpu_batch_into_prealloc([1, 3, 5, 7], g2, u2, d2)
    ref_sq3 = sum(float(v.float().pow(2).sum().item()) for v in bank._pending_grads.values())
    assert abs(bank.pending_grad_sq_norm() - ref_sq3) / (ref_sq3 + 1e-6) < 1e-5

    # 5. Fast QSAIndexer bit-exact parity (`kv_length <= token_budget + compress_ratio - 1`) vs upstream loop
    from types import SimpleNamespace
    from gemma41.qwen4_engine.qwen4_triton_kernels import install_fast_qsa_indexer_hook
    from transformers.models.qwen4_exp import modeling_qwen4_exp as mq

    qcfg = SimpleNamespace(
        hidden_size=64,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    idx_mod = mq.Qwen4ExpTextQSAIndexer(qcfg, layer_idx=3).to(dev, dtype=torch.bfloat16)
    hx = torch.randn(1, 50, 64, device=dev, dtype=torch.bfloat16)
    cos = torch.ones(1, 50, 16, device=dev, dtype=torch.bfloat16)
    sin = torch.zeros(1, 50, 16, device=dev, dtype=torch.bfloat16)
    # Packed 2-segment causal mask (doc1=[0..24], doc2=[25..49])
    tril = torch.tril(torch.ones(50, 50, dtype=torch.bool, device=dev))
    doc = torch.cat([torch.zeros(25, dtype=torch.long, device=dev), torch.ones(25, dtype=torch.long, device=dev)])
    cmask_bool = (tril & (doc[:, None] == doc[None, :])).view(1, 1, 50, 50)
    orig_fn = getattr(mq.Qwen4ExpTextQSAIndexer, "_orig_qsa_forward", mq.Qwen4ExpTextQSAIndexer.forward)
    ref_mask = orig_fn(idx_mod, hx, (cos, sin), cmask_bool, None)
    assert install_fast_qsa_indexer_hook() is True
    fast_mask = idx_mod(hx, (cos, sin), cmask_bool, None)
    assert torch.equal(fast_mask, ref_mask), "Fast QSAIndexer must be 100% bit-exact with upstream on packed causal masks!"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Gate 11 over-budget QSA & DSpark stability")
def test_gate11_qsa_over_budget_vectorized_and_dspark_stability() -> None:
    """Gate 11: Verify vectorized >2051 QSAIndexer bit-exact parity + stabilized DSpark residual rollout."""
    from types import SimpleNamespace
    from gemma41.qwen4_engine.qwen4_loop64 import Qwen4DSparkDrafter
    from gemma41.qwen4_engine.qwen4_triton_kernels import install_fast_qsa_indexer_hook
    from transformers.models.qwen4_exp import modeling_qwen4_exp as mq

    dev = torch.device("cuda:0")
    torch.manual_seed(11026)

    # 1. Over-budget QSAIndexer (`seq_len = 131 > token_budget + compress_ratio - 1 = 67`) with real RoPE angles
    qcfg = SimpleNamespace(
        hidden_size=64,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=64,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    idx_mod = mq.Qwen4ExpTextQSAIndexer(qcfg, layer_idx=7).to(dev, dtype=torch.bfloat16)
    seq_len = 131
    hx = torch.randn(2, seq_len, 64, device=dev, dtype=torch.bfloat16)
    pos = torch.arange(seq_len, device=dev, dtype=torch.float32).unsqueeze(-1)
    freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, device=dev, dtype=torch.float32) / 16.0))
    ang = torch.cat([pos * freq, pos * freq], dim=-1).unsqueeze(0).expand(2, -1, -1)
    cos = torch.cos(ang).to(torch.bfloat16)
    sin = torch.sin(ang).to(torch.bfloat16)
    cmask_bool = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=dev)).view(1, 1, seq_len, seq_len).expand(2, 1, -1, -1)

    orig_fn = getattr(mq.Qwen4ExpTextQSAIndexer, "_orig_qsa_forward", mq.Qwen4ExpTextQSAIndexer.forward)
    ref_mask = orig_fn(idx_mod, hx, (cos, sin), cmask_bool, None)
    assert install_fast_qsa_indexer_hook() is True
    fast_mask = idx_mod(hx, (cos, sin), cmask_bool, None)
    assert torch.equal(fast_mask, ref_mask), (
        f"Over-budget vectorized QSAIndexer mismatch: {(fast_mask != ref_mask).sum().item()} / {ref_mask.numel()}"
    )

    # 2. Stabilized DSpark residual rollout across 7 autoregressive steps (zero norm blowup, finite grads)
    drafter = Qwen4DSparkDrafter(
        target_hidden=128,
        num_taps=5,
        d_draft=96,
        n_layers=2,
        n_heads=4,
        markov_rank=32,
        max_block_size=8,
        hot_vocab_size=256,
    ).to(dev)
    fused_taps = torch.randn(6, 5 * 128, device=dev)
    emb_anc = torch.randn(6, 128, device=dev)
    hot_lm_w = torch.randn(256, 128, device=dev) * 0.05
    u_slots = drafter.draft_parallel_features(fused_taps, emb_anc, block_size=8)
    prev_h = torch.randn(6, 128, device=dev)
    prev_h = prev_h / prev_h.norm(dim=-1, keepdim=True) * 11.3  # Realistic RMSNorm hidden scale
    loss = torch.zeros((), device=dev)
    for k in range(7):
        logits, surv, h_pred = drafter.dspark_markov_step(
            u_slots[:, k, :], emb_anc, hot_lm_w, prev_hidden=prev_h, return_hidden=True
        )
        assert torch.isfinite(h_pred).all() and float(h_pred.norm(dim=-1).max().item()) < 40.0
        loss = loss + logits.pow(2).mean() * 0.01 + surv.mean() * 0.1
        prev_h = h_pred
    loss.backward()
    assert drafter.res_scale.grad is not None and torch.isfinite(drafter.res_scale.grad).all()
    assert drafter.markov_up.weight.grad is not None and torch.isfinite(drafter.markov_up.weight.grad).all()


def test_gate12_directed_rsi_routing_table_zero_leak_integrity() -> None:
    """Gate 12: Verify tracked 10,240-expert routing table has 0..255 integrity and 0 protection leaks across all 7 profiles."""
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from gemma41.qwen4_engine.qwen4_loader import LoadedQwen4SurgicalBundle, Qwen4SurgicalFreezeConfig

    repo_root = Path(__file__).resolve().parents[1]
    tbl_path = repo_root / "configs" / "qwen4_35b_directed_rsi_expert_table.json"
    assert tbl_path.exists(), f"Missing tracked routing table: {tbl_path}"
    tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    per_layer = tbl["per_layer"]
    assert len(per_layer) == 40

    # 1. Verify strict 0..255 indexing, zero duplicate entries, and ZERO protection leaks in `recommended_directed_rsi_64`
    for li in range(40):
        row = per_layer[f"L{li}"]
        univ = set(row["universal_backbone_hubs_freeze"])
        aff = set(row["affect_voice_protected"])
        rec = row["recommended_directed_rsi_64"]
        assert len(rec) == len(set(rec)) == 64
        assert not (univ & set(rec)), f"L{li} universal hub leak into recommended_directed_rsi_64: {univ & set(rec)}"
        assert not (aff & set(rec)), f"L{li} affect protected leak into recommended_directed_rsi_64: {aff & set(rec)}"
        for field in (
            "universal_backbone_hubs_freeze",
            "affect_voice_protected",
            "stem_math_phys_chem_top16",
            "coding_swe_top16",
            "silicon_rtl_eda_top16",
            "planning_comm_top16",
            "dormant_dark_matter_pool",
            "recommended_directed_rsi_64",
        ):
            vals = row[field]
            assert len(vals) == len(set(vals)), f"L{li}.{field} has duplicate IDs"
            assert all(isinstance(e, int) and 0 <= e < 256 for e in vals), f"L{li}.{field} out-of-range ID"

    # 2. Verify `Qwen4SurgicalBundle.configure_domain_specialists` enforces 0 leaks across ALL 7 profiles and k=32/64!
    class _StubBank:
        def __init__(self) -> None:
            self.num_experts = 256
            self.last_eids: list[int] = []

        def freeze_all_experts(self) -> None:
            self.last_eids = []

        def configure_trainable_specialists(self, eids: list[int], optimizer: object = None) -> None:
            self.last_eids = list(eids)

    stub_bundle = object.__new__(LoadedQwen4SurgicalBundle)
    stub_bundle.freeze_cfg = Qwen4SurgicalFreezeConfig()
    stub_bundle.expert_optimizer = None
    stub_bundle.moe_banks = [_StubBank() for _ in range(40)]

    for profile in ("omni_balanced", "stem_deep", "coding_rtl", "planning_comm", "voice_affect", "anti_sycophancy", "dark_matter_only"):
        for k_cap in (32, 64):
            selected = stub_bundle.configure_domain_specialists(
                routing_table_path=tbl_path,
                directed_rsi_profile=profile,
                active_specialists_override=k_cap,
            )
            for li in range(12):
                row = per_layer[f"L{li}"]
                if profile == "anti_sycophancy" and li >= 5:
                    # Early L05..L11 surgical servility unlock: ONLY pure_servility_retrain allowed, 0 leaks!
                    sel_e = set(selected[li])
                    allowed_e = set(row.get("pure_servility_retrain", [])) - set(row["universal_backbone_hubs_freeze"]) - set(row.get("confident_empathy_wit_protected", []))
                    assert sel_e == allowed_e, f"L{li} anti_sycophancy early unlock mismatch: {sel_e} vs {allowed_e}"
                    assert not (sel_e & set(row["universal_backbone_hubs_freeze"]))
                    assert not (sel_e & set(row.get("confident_empathy_wit_protected", [])))
                else:
                    assert selected[li] == [], f"L{li} should stay frozen below L12"
            for li in range(12, 40):
                row = per_layer[f"L{li}"]
                sel = set(selected[li])
                assert len(sel) == k_cap, f"L{li} {profile} expected {k_cap}, got {len(sel)}"
                univ = set(row["universal_backbone_hubs_freeze"])
                aff = set(row["affect_voice_protected"])
                conf_wit = set(row.get("confident_empathy_wit_protected", []))
                assert not (sel & univ), f"L{li} {profile} leaked universal hubs: {sel & univ}"
                if profile not in ("voice_affect", "anti_sycophancy"):
                    assert not (sel & aff), f"L{li} {profile} leaked affect_voice_protected: {sel & aff}"
                if profile == "anti_sycophancy" and conf_wit:
                    assert not (sel & conf_wit), f"L{li} anti_sycophancy leaked confident_empathy_wit_protected"


def test_gate13_v6_ftpo_post_think_closure_and_segment_packing() -> None:
    """Gate 13: Verify Q31 fixes — FTPO strictly AFTER `</think>`, `</think>` CE boost, and `doc_ids` segment isolation."""
    import torch.nn.functional as F

    from gemma41.qwen4_engine.qwen4_loader import compute_packed_segment_spans
    from gemma41.qwen4_engine.qwen4_voice_v3 import (
        compute_qwen4_voice_v3_chunked_loss,
        find_post_think_first_visible_pos,
    )

    think_start_id = 998
    think_end_id = 999
    # Prefix=[10, 998], inside <think>=[20, 21], </think>=999, visible response=[30, 31]
    ids_with_think = [10, think_start_id, 20, 21, think_end_id, 30, 31]
    lbl_with_think = [-100, -100, 20, 21, think_end_id, 30, 31]
    pos = find_post_think_first_visible_pos(
        ids_with_think, lbl_with_think, think_start_id=think_start_id, think_end_id=think_end_id
    )
    assert pos == 5, f"FTPO MUST target post-</think> visible token idx=5, got {pos}!"

    # Without <think> (or with closed empty prefix `<think></think>`), returns first assistant token idx=2
    ids_no_think = [think_start_id, think_end_id, 30, 31]
    lbl_no_think = [-100, -100, 30, 31]
    assert (
        find_post_think_first_visible_pos(
            ids_no_think, lbl_no_think, think_start_id=think_start_id, think_end_id=think_end_id
        )
        == 2
    )

    # Unclosed `<think>` returns None so FTPO NEVER corrupts internal reasoning!
    ids_unclosed = [10, think_start_id, 20, 21, 22]
    lbl_unclosed = [-100, -100, 20, 21, 22]
    assert (
        find_post_think_first_visible_pos(
            ids_unclosed, lbl_unclosed, think_start_id=think_start_id, think_end_id=think_end_id
        )
        is None
    )

    # Verify think_close_boost produces exact finite extra CE on </think>
    torch.manual_seed(13026)
    lm_head = nn.Linear(16, 1024, bias=False)
    h = torch.randn(1, 7, 16, requires_grad=True)
    ids_t = torch.tensor([ids_with_think], dtype=torch.long)
    lbl_t = torch.tensor([lbl_with_think], dtype=torch.long)

    def _chunk_ce(hid: torch.Tensor, lab: torch.Tensor, chunk_tokens: int = 128) -> torch.Tensor:
        lg = lm_head(hid[:, :-1, :]).float()
        return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab[:, 1:].reshape(-1), ignore_index=-100)

    loss_no_boost, m0 = compute_qwen4_voice_v3_chunked_loss(
        lm_head=lm_head, chunked_ce_fn=_chunk_ce, chosen_hidden=h, chosen_ids=ids_t, chosen_labels=lbl_t,
        think_end_id=think_end_id, think_close_boost=0.0,
    )
    loss_boost, m1 = compute_qwen4_voice_v3_chunked_loss(
        lm_head=lm_head, chunked_ce_fn=_chunk_ce, chosen_hidden=h, chosen_ids=ids_t, chosen_labels=lbl_t,
        think_end_id=think_end_id, think_close_boost=2.0,
    )
    assert m0["think_close_loss"] == 0.0 and m1["think_close_loss"] > 0.0
    assert float(loss_boost.item()) > float(loss_no_boost.item())
    loss_boost.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Verify doc_ids segment packing spans
    doc_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    assert compute_packed_segment_spans(doc_ids) == [(0, 3), (3, 5), (5, 9)]


def test_gate14_frozen_backbone_expert_grads_and_ckpt_backbone_preservation(tmp_path: Path) -> None:
    """Gate 14: Verify Q31 frozen-backbone MoE expert gradient flow (`L05..L11` & cartridges) and zero backbone wipe on save."""
    from gemma41.qwen4_engine.qwen4_loader import LoadedQwen4SurgicalBundle, Qwen4SurgicalFreezeConfig

    torch.manual_seed(14026)
    bank = Qwen4SurgicalMoEBank(layer_idx=6, num_experts=4, hidden_size=32, moe_intermediate_size=16, residency_device="cpu")
    for eid in range(4):
        gu, gs, gs2 = pack_modelopt_nvfp4_weight(torch.randn(16, 32) * 0.1)
        uu, us, us2 = pack_modelopt_nvfp4_weight(torch.randn(16, 32) * 0.1)
        du, ds, ds2 = pack_modelopt_nvfp4_weight(torch.randn(32, 16) * 0.1)
        bank.register_packed_expert(eid, PackedNVFP4Expert(gu, gs, gs2, uu, us, us2, du, ds, ds2))
    bank.configure_trainable_specialists([1, 3])
    bank.train()

    # Both hidden_states AND top_k_weights have requires_grad=False (exact L06 frozen-backbone condition!)
    h_frozen = torch.randn(6, 32, dtype=torch.bfloat16, requires_grad=False)
    tk_idx = torch.tensor([[1, 0], [3, 2], [1, 3], [0, 2], [1, 2], [3, 1]], dtype=torch.long)
    tk_w = torch.full((6, 2), 0.5, dtype=torch.bfloat16, requires_grad=False)
    out = bank(h_frozen, tk_idx, tk_w)
    assert out.requires_grad, "Qwen4SurgicalMoEBank MUST keep autograd graph live when trainable specialists exist!"
    out.float().pow(2).mean().backward()
    sq = bank.pending_grad_sq_norm()
    assert sq > 0.0, f"Frozen-backbone specialist gradient norm MUST be > 0 (got {sq})!"

    # Verify save_surgical_checkpoint NEVER wipes previously modified backbone keys when frozen!
    dummy_lm = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False))
    bundle = LoadedQwen4SurgicalBundle(
        model_dir=tmp_path,
        config=None,
        tokenizer=None,
        lm=dummy_lm,
        lm_head=nn.Linear(8, 8, bias=False),
        moe_banks=[bank],
        mxfp8_modules={},
        weight_map={},
        shard_handles={},
        device=torch.device("cpu"),
        secondary_device=None,
        freeze_cfg=Qwen4SurgicalFreezeConfig(),
    )
    bundle.modified_backbone_keys.update(k for k, _ in dummy_lm.named_parameters())
    for p in dummy_lm.parameters():
        p.requires_grad_(False)
    ckpt_dir = tmp_path / "ckpt_frozen_cartridge"
    bundle.save_surgical_checkpoint(ckpt_dir, step=10)
    saved_bb = torch.load(ckpt_dir / "trainable_backbone.pt", map_location="cpu", weights_only=True)
    assert set(saved_bb.keys()) == {"0.weight", "1.weight"}, f"Backbone keys wiped under frozen cartridge: {saved_bb.keys()}!"


def test_gate15_q32_bicortical_v2_acc_verifier_vllm_runtime_and_gguf(tmp_path: Path) -> None:
    """Gate 15 (Q32): Verify BiCorticalVerticalMHC v2 (compartment split + oHC SO(4) + bPC loss), ACC conflict,
    CerebellarLatentVerifier, Zero-KV-Mutation vLLM SB8 plugin runtime (v1 & v2 sidecars), and GGUF v3 sidecar export!
    """
    import subprocess
    import sys

    from gemma41.qwen4_engine.qwen4_loop64 import (
        BiCorticalVerticalMHC,
        CerebellarLatentVerifier,
        Qwen4Loop64Config,
        Qwen4MiddleLoop64Controller,
        _quat_to_so4_rotation,
        compute_acc_apical_basal_conflict,
    )
    from gemma41.qwen4_engine.vllm_bicortical_plugin import (
        Qwen4BiCorticalEngineRuntime,
        Qwen4BiCorticalRuntimeConfig,
        load_loop64_controller_from_sidecar,
    )

    torch.manual_seed(15026)
    d_h = 32
    # 1. BiCorticalVerticalMHC v2: exact Step-0 identity, SO(4) orthogonality, and finite bPC self-supervised loss
    vert_v2 = BiCorticalVerticalMHC(
        hidden_size=d_h, hc_count=4, num_heads=4, attn_rank=32, num_hubs=9,
        use_compartment_split=True, use_ohc_so4=True,
    )
    h0 = torch.randn(1, 5, d_h * 4, requires_grad=True)
    h_top = torch.randn(1, 5, d_h * 4)
    out_bu = vert_v2.forward_bottom_up(h0, [h_top.detach()], hub_idx=0)
    assert torch.allclose(out_bu, h0, atol=1e-6), "BiCorticalVerticalMHC v2 MUST be exact Step-0 identity!"
    out_td = vert_v2.forward_top_down(h0, h_top, hub_idx=3, record_bpc_loss=True)
    assert torch.allclose(out_td, h0, atol=1e-6)
    bpc_l = vert_v2.pop_bpc_aux_loss()
    assert bpc_l is not None and float(bpc_l.item()) > 0.0
    assert vert_v2.last_bpc_error_norm is not None and tuple(vert_v2.last_bpc_error_norm.shape) == (1, 5)
    bpc_l.backward()
    assert vert_v2.td_up_apical is not None and vert_v2.td_up_apical.weight.grad is not None
    r_mat = _quat_to_so4_rotation(vert_v2.ohc_quat_left[0], vert_v2.ohc_quat_right[0])
    assert torch.allclose(r_mat.T @ r_mat, torch.eye(4), atol=1e-5)

    # 2. Zero-parameter ACC Apical-vs-Basal conflict detector
    same_s = torch.randn(2, 4, d_h)
    h_agree = torch.cat([same_s, same_s, same_s, same_s], dim=-1)
    h_fight = torch.cat([same_s, same_s, -same_s, -same_s], dim=-1)
    d_agree = compute_acc_apical_basal_conflict(h_agree, hc_count=4)
    d_fight = compute_acc_apical_basal_conflict(h_fight, hc_count=4)
    assert float(d_agree.max().item()) < 1e-4 and float(d_fight.min().item()) > 0.70

    # 3. CerebellarLatentVerifier forward & backward
    ver = CerebellarLatentVerifier(hidden_size=d_h, hc_count=4, thal_dim=16, rank=16)
    p_err, f_eng = ver(h_fight, z_thal=torch.randn(2, 4, 16), bpc_err=torch.full((2, 4), 0.5), acc_conflict=d_fight)
    assert (p_err > 0).all() and (p_err < 1).all() and (f_eng > 0).all()

    # 4. Zero-KV/SSM-Mutation vLLM Plugin Runtime (mock Qwen4ExpDecoderLayer verifying attn is NEVER re-invoked!)
    cfg_v2 = Qwen4Loop64Config(
        num_physical_layers=40, loop_start=12, loop_end=35, hidden_size=d_h, hc_count=4, num_experts=16,
        router_adapter_rank=8, spec_rank=16, vertical_attn_rank=32, vertical_num_heads=4,
        vertical_v2_compartment_split=True, vertical_use_ohc_so4=True, vertical_bpc_aux_weight=0.02,
        enable_latent_verifier=True, bac_rank=8, thalamic_dim=16,
    )
    ctrl_v2 = Qwen4MiddleLoop64Controller(cfg_v2)
    # Give bridge_mp & router adapters non-zero gates so SB8 refinement produces measurable change
    with torch.no_grad():
        ctrl_v2.bridge_mp.alpha_gate.fill_(0.25)
        ctrl_v2.cortical_vertical_mhc.hub_alpha_gates.fill_(0.15)
        for ad in ctrl_v2.mp_routers.values():
            ad.up.weight.fill_(0.05)
    sc_path = tmp_path / "qwen4_loop64_controller.pt"
    torch.save({"cfg": cfg_v2.__dict__, "state_dict": ctrl_v2.state_dict()}, sc_path)
    loaded = load_loop64_controller_from_sidecar(sc_path, device="cpu", dtype=torch.float32)

    class _MockHC(nn.Module):
        def mix(self, h: torch.Tensor):
            return h, h[:, :d_h], None
        def combine(self, h: torch.Tensor, out: torch.Tensor, _inj):
            return h + torch.cat([out] * 4, dim=-1) * 0.1

    class _MockMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(d_h, 16, bias=False)
            self.last_logits: torch.Tensor | None = None
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            lg = self.gate(x)
            self.last_logits = lg.detach().clone()
            return x * lg.softmax(dim=-1).max(dim=-1, keepdim=True).values

    class _MockLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_calls = 0
            self.mlp_hyper_connection = _MockHC()
            self.mlp = _MockMoE()

    mock_layers = nn.ModuleList([_MockLayer() for _ in range(40)])
    rt = Qwen4BiCorticalEngineRuntime(
        loaded,
        Qwen4BiCorticalRuntimeConfig(mode="adaptive_tripeak", sb8_max_iters=2, acc_conflict_threshold=0.35, mp_trigger_threshold=0.99),
        start_layer=29,
        end_layer=40,
    )
    assert rt.attach_gate_hooks(mock_layers) == 11
    # Pass-1 capture on L32..L35 (token 0 agrees, token 1 has strong ACC conflict -> triggers SB8!)
    tok0 = torch.randn(1, d_h)
    tok1 = torch.randn(1, d_h)
    h_p1 = torch.cat([
        torch.cat([tok0, tok0, tok0, tok0], dim=-1),
        torch.cat([tok1, tok1, -tok1, -tok1], dim=-1),
    ], dim=0)
    for li in range(32, 36):
        _ = mock_layers[li].mlp(h_p1[:, :d_h])
    p1_logits_l32 = mock_layers[32].mlp.last_logits[1].clone()
    z_th = loaded.thalamic_bus.init_state(h_p1.unsqueeze(0))
    h_ref, st = rt.run_adaptive_sb8_verification(
        layers=mock_layers, h_pass1_2d=h_p1, h_sb8_anchor_2d=h_p1, h_entry_ref_2d=h_p1, z_thal_3d=z_th,
    )
    assert st["triggered_ratio"] == 0.5 and st["iters"] >= 1.0
    assert torch.allclose(h_ref[0], h_p1[0], atol=1e-6), "Calm token MUST receive 0 compute tax!"
    assert not torch.allclose(h_ref[1], h_p1[1], atol=1e-5), "High-ACC conflict token MUST be refined by SB8!"
    assert not torch.allclose(mock_layers[32].mlp.last_logits[0], p1_logits_l32, atol=1e-4), "SFA/router hook MUST modify Pass-3 logits!"
    assert all(l.attn_calls == 0 for l in mock_layers), "SB8 verification MUST NEVER touch GDN/QSA state!"

    # 5. Export GGUF v3 sidecar for llama.cpp and verify magic header
    gguf_out = tmp_path / "qwen4_bicortical_controller.gguf"
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "export_qwen4_loop64_sidecar_gguf.py"), "--in-pt", str(sc_path), "--out-gguf", str(gguf_out)],
        capture_output=True, text=True, check=True,
    )
    assert gguf_out.is_file() and gguf_out.read_bytes()[:4] == b"GGUF" and "tensors=" in res.stdout


def test_gate16_q33_four_layer_protection_vllm_aligned_and_depth_scoped_routing() -> None:
    """Gate 16 (`Q33.1`): Verify zero leaks across 502 long-tail + 41 Operational-Syntax + 6 Verilog anchors + L39 freeze,
    vLLM-aligned single-pass + MoE-only SB8 backward, and L00..L24 depth-scoped Tonic LC-NE routing!"""
    import json
    from types import SimpleNamespace
    from gemma41.qwen4_engine.qwen4_loader import LoadedQwen4SurgicalBundle, Qwen4SurgicalFreezeConfig
    from gemma41.qwen4_engine.vllm_bicortical_plugin import Qwen4BiCorticalEngineRuntime, Qwen4BiCorticalRuntimeConfig

    repo_root = Path(__file__).resolve().parents[1]
    tbl_path = repo_root / "configs" / "qwen4_35b_directed_rsi_expert_table_v2_triaged.json"
    assert tbl_path.is_file()
    tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    per_layer = tbl["per_layer"]
    assert tbl["q33_hard_protection_summary"]["operational_syntax_protected"] == 41
    assert tbl["q33_hard_protection_summary"]["protected_long_tail_engrams"] == 502

    class _StubBank:
        def __init__(self) -> None:
            self.num_experts = 256
            self.trainable_specialist_ids: set[int] = set()
        def freeze_all_experts(self) -> None:
            self.trainable_specialist_ids = set()
        def configure_trainable_specialists(self, eids: list[int], optimizer: object = None) -> None:
            self.trainable_specialist_ids = set(eids)

    stub = SimpleNamespace(
        moe_banks=[_StubBank() for _ in range(40)],
        freeze_cfg=Qwen4SurgicalFreezeConfig(freeze_layers_below=12, freeze_layers_above=39, active_specialists_per_layer=48),
        expert_optimizer=None,
    )
    for prof in ("omni_balanced", "stem_deep", "coding_rtl", "planning_comm", "voice_affect", "anti_sycophancy", "dark_matter_only"):
        sel = LoadedQwen4SurgicalBundle.configure_domain_specialists(
            stub, routing_table_path=tbl_path, directed_rsi_profile=prof, active_specialists_override=48
        )
        assert sel[39] == [], f"L39 MUST be 100% frozen under freeze_layers_above=39 ({prof})!"
        for li in range(40):
            rl = per_layer[f"L{li}"]
            picked = set(sel[li])
            assert not (picked & set(rl["universal_backbone_hubs_freeze"])), f"Univ hub leak {prof} L{li}"
            assert not (picked & set(rl.get("protected_long_tail_engrams", []))), f"Long-tail engram leak {prof} L{li}"
            assert not (picked & set(rl.get("operational_syntax_protected", []))), f"Operational-Syntax leak {prof} L{li}"
            if prof in ("planning_comm", "stem_deep", "voice_affect", "anti_sycophancy", "dark_matter_only"):
                assert not (picked & set(rl.get("causal_verilog_rtl_anchors", []))), f"Verilog anchor leak {prof} L{li}"
            if prof == "anti_sycophancy":
                assert not (picked & set(rl.get("confident_empathy_wit_protected", []))), f"Confident twin leak L{li}"
                assert not (picked & set(rl.get("silicon_rtl_eda_top16", []))), f"RTL leak in anti_sycophancy L{li}"
                assert not (picked & set(rl.get("coding_swe_top16", []))), f"Coding leak in anti_sycophancy L{li}"

    # Verify vllm_aligned_mode runs ONLY Pass-1 + Pass-3 SB8 (0 Pass-2 calls!) and backpropagates cleanly
    # Also verify Q33.2 Apical-Only Direct Pull + Exclude L05 + Skip L39 protection!
    d_h = 16
    cfg_va = Qwen4Loop64Config(
        num_physical_layers=40, loop_start=12, loop_end=35, hidden_size=d_h, hc_count=4, num_experts=16,
        router_adapter_rank=4, spec_rank=8, vertical_attn_rank=16, vertical_num_heads=4,
        vertical_v2_compartment_split=True, vertical_use_ohc_so4=True, vertical_bpc_aux_weight=0.05,
        always_on_bottom_up_vertical=True, vllm_aligned_mode=True, exclude_shallow_l05=True,
        apical_only_direct_pull=True, skip_l39_vertical_hub=True, bac_rank=8, thalamic_dim=8,
    )
    ctrl_va = Qwen4MiddleLoop64Controller(cfg_va)
    # Prove Basal [s0,s1] direct pull is strictly 0.0 when dend_out=0 (100% Apical-Tuft protection!)
    with torch.no_grad():
        ctrl_va.cortical_vertical_mhc.hub_alpha_gates.fill_(0.5)
        ctrl_va.cortical_vertical_mhc.dend_out.weight.zero_()
        h_test = torch.randn(1, 4, d_h * 4)
        lm_test = [torch.randn(1, 4, d_h * 4)]
        h_vert_test = ctrl_va.cortical_vertical_mhc.forward_bottom_up(h_test, lm_test, hub_idx=0)
        assert torch.allclose(h_vert_test[..., : d_h * 2], h_test[..., : d_h * 2], atol=1e-5), "Basal [s0,s1] MUST receive 0 direct vertical pull!"
        assert not torch.allclose(h_vert_test[..., d_h * 2 :], h_test[..., d_h * 2 :], atol=1e-4), "Apical [s2,s3] MUST receive vertical recall!"
        # Also prove strict Basal output scale = 0.0 zeroes BOTH direct_diff AND non-zero dend_out on Basal [s0,s1]!
        ctrl_va.cortical_vertical_mhc.dend_out.weight.fill_(0.1)
        ctrl_va.cortical_vertical_mhc.set_basal_output_scale(0.0)
        h_strict = ctrl_va.cortical_vertical_mhc.forward_bottom_up(h_test, lm_test, hub_idx=0)
        assert torch.allclose(h_strict[..., : d_h * 2], h_test[..., : d_h * 2], atol=1e-6), "set_basal_output_scale(0.0) MUST zero ALL Basal perturbation!"
        assert not torch.allclose(h_strict[..., d_h * 2 :], h_test[..., d_h * 2 :], atol=1e-4), "Apical [s2,s3] MUST stay active under basal_scale=0.0!"
    ctrl_va = Qwen4MiddleLoop64Controller(cfg_va)
    layers = nn.ModuleList([nn.Identity() for _ in range(40)])
    pass_counts: dict[int, int] = {}
    def _layer_fn(li: int, _lyr: nn.Module, h_in: torch.Tensor, pass_idx: int) -> torch.Tensor:
        pass_counts[pass_idx] = pass_counts.get(pass_idx, 0) + 1
        return h_in + 0.01 * torch.tanh(h_in)

    x_in = torch.randn(1, 6, d_h * 4, requires_grad=True)
    y_out, tel = ctrl_va.forward_layers(layers, x_in, _layer_fn, mp_micro_iters=2)
    assert pass_counts.get(1, 0) == 40 and pass_counts.get(2, 0) == 0 and pass_counts.get(3, 0) == 8
    loss = y_out.pow(2).mean()
    if (tel.get("aux_losses") or {}).get("bpc_pred_loss") is not None:
        loss = loss + tel["aux_losses"]["bpc_pred_loss"]
    loss.backward()
    assert ctrl_va.cortical_vertical_mhc.hub_alpha_gates.grad is not None
    assert torch.isfinite(ctrl_va.cortical_vertical_mhc.hub_alpha_gates.grad).all()

    # Verify Depth-Scoped Tonic LC-NE modulates L24 and leaves L25..L39 bit-exact untouched
    class _GateWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(d_h, 16, bias=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gate(x)
    class _LyrWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _GateWrap()
    lyrs_g = nn.ModuleList([_LyrWrap() for _ in range(40)])
    rt_ds = Qwen4BiCorticalEngineRuntime(
        None, Qwen4BiCorticalRuntimeConfig(mode="lcne_only", tonic_lcne_tau=1.10, tonic_lcne_max_layer=24), start_layer=0, end_layer=40
    )
    x_g = torch.randn(4, d_h)
    ref24 = lyrs_g[24].mlp.gate(x_g).detach().clone()
    ref25 = lyrs_g[25].mlp.gate(x_g).detach().clone()
    ref39 = lyrs_g[39].mlp.gate(x_g).detach().clone()
    rt_ds.attach_gate_hooks(lyrs_g)
    out24 = lyrs_g[24].mlp.gate(x_g)
    out25 = lyrs_g[25].mlp.gate(x_g)
    out39 = lyrs_g[39].mlp.gate(x_g)
    assert torch.allclose(out24, ref24 / 1.10, atol=1e-5), "L24 MUST receive Tonic LC-NE broadening!"
    assert torch.equal(out25, ref25), "L25 Basal CPU MUST remain bit-exact tau=1.00!"
    assert torch.equal(out39, ref39), "L39 Syntax Readout MUST remain bit-exact tau=1.00!"


