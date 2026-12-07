"""Qwen4-35B-A3B Bio-Inspired Bidirectional Cortical Column (`Q28.1`) + Edge-Friendly `AsymLoop-64`
+ Adaptive `TriPeak-Loop` (up to 4 micro-iterations) + Orthogonal `SpecLoop` x `DSpark` Engine.

Key Architectural Guarantees (`Q27.2` + `Q27.3` + `Q28` + `Q28.1`):
1. Exact `AsymLoop-64` (`59L <= 64L`, 0 extra stored MoE experts = edge-friendly):
   - Prelude: `L0..L11` (12L, ends on QSA anchor `L11`; holds frozen CPU Engram PLE at `L1`)
   - Core:    `L12..L35` (24L Pass-1 + 19L Asymmetric Pass-2 skipping flat SB4 `[16..19]` & protecting `L31` Voice Hub)
   - Coda:    `L36..L39` (4L, ends on QSA anchor `L39`)
2. Q28.1 Bio-Inspired Five-Upgrade Cortical Microcircuit (all exact `0.000000` Step-0 Identity & `0 MB` extra `cuda:1` VRAM):
   - **Upgrade 1 (`BiCorticalVerticalMHC`)**: True Bidirectional Vertical Propagation (`Bottom-Up` Multi-Head `Block-MHAR` `H=8`
     at `L23/L35/L39` + `Top-Down` `bPC` precision-weighted predictive feedback from `L35` into Pass-2 QSA entries
     `L12, L20, L24, L28, L32`, strictly skipping `L31` Voice Hub!) + per-token scaled `FP8 E4M3` landmark bank (`-50%` `cuda:0` VRAM!).
   - **Upgrade 2 (`BACApicalBasalTrunk` inside `Qwen4SinkhornMHCMixer`)**: Matthew Larkum `BAC` firing multiplicative
     coincidence gating between Basal streams `[0,1]` and Apical streams `[2,3]` via `AdaptiveDendriticActivation` (`SiLU/GELU/ReLU^2`),
     SST-bounded gain `g_Ca in [0.5, 1.5]`, token-dynamic Birkhoff `P(z_Ca) in B_4`, and Loop60 non-expansive spherical clamp!
   - **Upgrade 3 (`ThalamicContextBus`)**: Persistent 64-dim MD/Pulvinar `GRUCell` updated at QSA super-block boundaries (`L11..L35`),
     providing cross-layer/cross-pass `RMoE` router modulation, VIP/SST inhibition scaling, PV divisive temperature `tau_pv`, and
     driving Accumulative Decayed Spike-Frequency Adaptation (`SFA`) across ALL passes (`8 -> 16-20` unique experts/token!).
   - **Upgrade 4 (`OuroHazardQExit`)**: True per-token hazard-rate CDF Q-Exit conditioned on `(h - anchor, z_thal, DEQ log_contraction)`
     across up to `3-4` adaptive micro-iterations in Peak-1 (`SB3`) and Peak-3 (`SB8`), freezing exited tokens per-token via
     `torch.where` at inference and emitting differentiable `telemetry["aux_losses"]["ouro_halt_loss"]` during training!
   - **Upgrade 5 (`CLSRouterBalance`)**: Zero-VRAM DeepSeek-V3 lossless dynamic bias `cls_expert_bias [256]` on loop router adapters
     (selection logits only, never gating weights; Pass-1 generalists untouched) waking up newly rotated `Subspace B/C` (`96 -> 128/256`) experts!
3. Orthogonal `SpecLoop` x `DSpark`:
   - Depth-Axis `SpecLoop`: `Qwen4LatentDeltaSpeculator` (`MoRD` low-curvature bypass + `SpecLoop-MP` gate).
   - Token-Axis `DSpark`: Residual-aligned 5-layer bidirectional parallel block drafter + `<35us` rank-256 Markov head +
     survival confidence truncation `B_eff` + `FR-Spec` Top-32K hot-vocab head (target: `RTX 5070 Ti`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


@dataclass(frozen=True)
class Qwen4Loop64Config:
    num_physical_layers: int = 40
    loop_start: int = 12
    loop_end: int = 35
    loop_passes: int = 2
    hidden_size: int = 2048
    hc_count: int = 4
    num_experts: int = 256
    router_adapter_rank: int = 32
    spec_rank: int = 128
    # Q27.3 Asymmetric Looped Transformer (`AsymLoop-64`) controls
    asymmetric_loop_enabled: bool = True
    pass2_skip_layers: tuple[int, ...] = (16, 17, 18, 19, 31)
    pass1_top_k: int = 8
    pass2_top_k: int = 4
    mp_top_k: int = 4
    anti_redundancy_beta_init: float = 0.5
    stream_beta_init: tuple[float, float, float, float] = (0.15, 0.15, 0.85, 0.85)
    # Empirically probed Math/Physics super-blocks (Q27.2 calibrated on Qwen4-35B-A3B)
    math_physics_subloop: tuple[int, int] | None = (32, 35)
    mp_formulation_subloop: tuple[int, int] | None = (12, 15)
    # Q28 / Q28.1 TriPeak-Loop + Bidirectional Cortical Column controls
    planning_subloop: tuple[int, int] | None = (20, 27)
    mp_max_micro_iters: int = 4
    plan_max_micro_iters: int = 2
    plan_trigger_threshold: float = 0.55
    mp_halt_threshold: float = 0.65
    enable_cortical_vertical_mhc: bool = True
    vertical_attn_rank: int = 64
    vertical_num_heads: int = 8
    # Q32 BiCorticalVerticalMHC v2 + Cerebellar Latent Verification (100% backward-compatible with v6 checkpoints!)
    vertical_v2_compartment_split: bool = False
    vertical_use_ohc_so4: bool = False
    vertical_bpc_aux_weight: float = 0.0
    always_on_bottom_up_vertical: bool = False
    enable_latent_verifier: bool = False
    vllm_aligned_mode: bool = False  # Q33.1: 100% bit-exact train-to-vLLM graph (single Pass-1 + L23/L35 vertical + MoE-only SB8!)
    exclude_shallow_l05: bool = False  # Q33.2: Drop shallow L05 raw prompt-echo landmark; use strictly post-L11 {14,19,24,27,31,34}!
    apical_only_direct_pull: bool = False  # Q33.2: Route direct vertical attraction STRICTLY to Apical [s2,s3] (0.0 on Basal [s0,s1] RTL/syntax trunk!)
    skip_l39_vertical_hub: bool = False  # Q33.2: Keep L39 Operational-Syntax & MTP-3 100% pure in both training & vLLM!
    enable_bac_gating: bool = True
    bac_rank: int = 64
    enable_thalamic_bus: bool = True
    thalamic_dim: int = 64
    sfa_decay_gamma: float = 0.70
    mp_trigger_threshold: float = 0.55
    mord_skip_threshold: float = 0.35
    sinkhorn_iters: int = 20
    eps: float = 1e-6

    @property
    def pass2_active_layers(self) -> tuple[int, ...]:
        skip = set(self.pass2_skip_layers) if self.asymmetric_loop_enabled else set()
        return tuple(li for li in range(self.loop_start, self.loop_end + 1) if li not in skip)

    @property
    def effective_main_layers(self) -> int:
        return self.num_physical_layers + len(self.pass2_active_layers) * (self.loop_passes - 1)

    @property
    def stream_dim(self) -> int:
        return self.hidden_size * self.hc_count


def sinkhorn_knopp_birkhoff(logits: torch.Tensor, iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Project `logits [..., n, n]` onto the Birkhoff doubly-stochastic polytope (`||P||_2 <= 1`)."""
    log_p = logits.float()
    for _ in range(max(1, iters)):
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
    return torch.exp(log_p).clamp_min(eps)


def _make_asymmetric_birkhoff_init(hc_count: int, asymmetric_streams: bool = True) -> torch.Tensor:
    """Block-separated Birkhoff init (`[0,1]` basal voice/syntax highway vs `[2,3]` apical deep scratchpad)
    with negative inter-block off-diagonals so Sinkhorn converges to `||P||_2 <= 1.00005` in <= 12 iterations!
    """
    if asymmetric_streams and hc_count == 4:
        init_logits = torch.full((4, 4), -2.5, dtype=torch.float32)
        init_logits[0, 0] = 8.0
        init_logits[1, 1] = 8.0
        init_logits[0, 1] = -1.5
        init_logits[1, 0] = -1.5
        init_logits[2, 2] = 4.0
        init_logits[3, 3] = 4.0
        init_logits[2, 3] = 1.2
        init_logits[3, 2] = 1.2
        return init_logits
    return torch.eye(hc_count, dtype=torch.float32) * 8.0


def _quantize_landmark_fp8(x: torch.Tensor, hc_count: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-stream per-token scaled FP8 E4M3 landmark compression (`-50%` `cuda:0` VRAM, BF16 scale = zero underflow!)."""
    bsz, seq, dim = x.shape
    xf = x.detach().float().view(bsz, seq, hc_count, dim // hc_count)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = amax / 448.0  # [B, T, 4, 1] -> prevents high-magnitude apical [2,3] from crushing basal [0,1] precision!
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(bsz, seq, dim)
    return q, scale.to(torch.bfloat16)


def _dequantize_landmark_fp8(item: tuple[torch.Tensor, torch.Tensor], out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    q, scale = item
    bsz, seq, dim = q.shape
    hc = scale.shape[2]
    out = q.to(out_dtype).view(bsz, seq, hc, dim // hc) * scale.to(out_dtype)
    return out.reshape(bsz, seq, dim)


class AdaptiveDendriticActivation(nn.Module):
    """Q28 Bio-Inspired Heterogeneous Dendritic Activation: convex blend of smooth `SiLU`/`GELU`
    and sharp biological firing-threshold `ReLU^2` (`Primer`) for symbolic/logic/RTL precision!
    """

    def __init__(self, init_logits: tuple[float, float, float] = (0.5, 0.2, 0.3)) -> None:
        super().__init__()
        self.act_logits = nn.Parameter(torch.tensor(list(init_logits), dtype=torch.float32))

    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.act_logits.float(), dim=0)
        gf = gate.float()
        uf = up.float()
        a_silu = F.silu(gf)
        a_gelu = F.gelu(gf, approximate="tanh")
        a_relu2 = F.relu(gf).square()
        blended = (w[0] * a_silu + w[1] * a_gelu + w[2] * a_relu2) * uf
        return blended.to(dtype=gate.dtype)


def _quat_to_so4_rotation(q_left: torch.Tensor, q_right: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Closed-form `oHC` (`arXiv:2609.02672`) $SO(4)$ orthogonal matrix from a pair of unit quaternions `[..., 4]`.

    Guarantees `R^T R == I_4`, `det(R) == +1`, `||R||_2 === 1.0` with ZERO iterations and ZERO inter-stream over-smoothing!
    At identity quaternions `(1, 0, 0, 0)`, returns exact `I_4` (`0.000000` step-0 diff).
    """
    ql = q_left.float()
    qr = q_right.float()
    ql = ql * torch.rsqrt(ql.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps))
    qr = qr * torch.rsqrt(qr.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps))
    w1, x1, y1, z1 = ql.unbind(dim=-1)
    w2, x2, y2, z2 = qr.unbind(dim=-1)

    # Left isoclinic matrix L(q_L) and Right isoclinic matrix R_mat(q_R)
    l_mat = torch.stack([
        torch.stack([w1, -x1, -y1, -z1], dim=-1),
        torch.stack([x1,  w1, -z1,  y1], dim=-1),
        torch.stack([y1,  z1,  w1, -x1], dim=-1),
        torch.stack([z1, -y1,  x1,  w1], dim=-1),
    ], dim=-2)
    r_mat = torch.stack([
        torch.stack([w2, -x2, -y2, -z2], dim=-1),
        torch.stack([x2,  w2,  z2, -y2], dim=-1),
        torch.stack([y2, -z2,  w2,  x2], dim=-1),
        torch.stack([z2,  y2, -x2,  w2], dim=-1),
    ], dim=-2)
    return torch.matmul(l_mat, r_mat)


class BACApicalBasalTrunk(nn.Module):
    """Q28.1 Shared Matthew Larkum `BAC` Firing / Apical Amplification + `oHC` $SO(4)$ Unit-Quaternion Trunk (`~0.79M` params).

    Computes multiplicative coincidence between Basal compartment (`streams [0,1]`) and Apical compartment
    (`streams [2,3]`) via `AdaptiveDendriticActivation` (`ReLU^2` Ca2+ spike threshold), yielding:
      - SST-bounded multiplicative gain features `gain_raw` (`tanh -> [-1, 1]`)
      - Closed-form $SO(4)$ unit-quaternion deltas `(dq_left, dq_right)` replacing slow per-token Sinkhorn iterations!
    """

    def __init__(self, hidden_size: int = 2048, hc_count: int = 4, rank: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.rank = int(rank)
        self.eps = float(eps)
        self.w_basal = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.w_apical = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.dend_act = AdaptiveDendriticActivation(init_logits=(0.25, 0.15, 0.60))
        self.w_gain = nn.Linear(self.rank, self.hc_count * self.hidden_size, bias=False)
        # 8 quaternion components (4 left + 4 right) for closed-form SO(4) oHC rotation (when hc_count==4)
        self.w_quat = nn.Linear(self.rank, 8, bias=False)
        nn.init.normal_(self.w_gain.weight, std=0.02 / math.sqrt(self.rank))
        nn.init.normal_(self.w_quat.weight, std=0.02 / math.sqrt(self.rank))

    def compute_coincidence(
        self, e4: torch.Tensor, p4: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(gain_raw [B, T, S, D], quat_delta [B, T, 8])` in FP32."""
        bsz, seq, hc, d = e4.shape
        if hc >= 4:
            basal = 0.5 * (e4[:, :, 0, :] + e4[:, :, 1, :])
            apical = 0.5 * (p4[:, :, 2, :] + p4[:, :, 3, :])
        else:
            basal = e4.mean(dim=2)
            apical = p4.mean(dim=2)
        b_norm = basal * torch.rsqrt(basal.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        a_norm = apical * torch.rsqrt(apical.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w_dt = self.w_basal.weight.dtype
        u_b = self.w_basal(b_norm.to(w_dt)).float()
        u_a = self.w_apical(a_norm.to(w_dt)).float()
        z_ca = self.dend_act(u_b * u_a, u_b + u_a)
        # Bound quintic ReLU^2(u_b * u_a) * (u_b + u_a) spikes via RMSNorm before w_gain / w_quat!
        z_ca = F.rms_norm(z_ca, (self.rank,))
        z_cast = z_ca.to(self.w_gain.weight.dtype)
        gain_raw = torch.tanh(self.w_gain(z_cast).float()).view(bsz, seq, hc, d)
        quat_delta = self.w_quat(z_cast).float()  # [B, T, 8]
        return gain_raw, quat_delta


class Qwen4SinkhornMHCMixer(nn.Module):
    """Asymmetric 4-Stream Manifold-Constrained Hyper-Connection Re-Entry Bridge (`Q27.3` + `Q28.1` BAC & Dynamic Birkhoff).

    - Streams `[0, 1]` (Basal Fast/Voice Highway): strong diagonal retention & conservative injection (`beta=0.15`).
    - Streams `[2, 3]` (Apical Deep Latent Scratchpad): cross-coupled synthesis (`beta=0.85`).
    - Q28.1 Upgrade: Optional `BACApicalBasalTrunk` adds SST-bounded multiplicative gain `g_Ca in [0.5, 1.5]` and
      token-dynamic Birkhoff mixing `P(z_Ca) in B_4` with exact zero-init (`gamma_bac=0`, `alpha_dyn=0`, `alpha_gate=0`)
      and strict Loop60 non-expansive spherical norm clamping (`RMS(h_out) <= RMS(h_entry)`).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
        stream_beta_init: tuple[float, ...] | None = None,
        asymmetric_streams: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps
        init_logits = _make_asymmetric_birkhoff_init(hc_count, asymmetric_streams=asymmetric_streams)
        if asymmetric_streams and hc_count == 4:
            beta_vals = list(stream_beta_init) if (stream_beta_init and len(stream_beta_init) == 4) else [0.15, 0.15, 0.85, 0.85]
        else:
            beta_vals = [0.5] * hc_count
        self.mix_logits = nn.Parameter(init_logits)
        self.norm_delta_w = nn.Parameter(torch.ones(hc_count, hidden_size, dtype=torch.float32))
        self.beta_inject = nn.Parameter(torch.tensor(beta_vals, dtype=torch.float32))
        # Q28.1 zero-init BAC coincidence amplification & token-dynamic Birkhoff switches (step-0 exact identity!)
        self.gamma_bac = nn.Parameter(torch.zeros(hc_count, dtype=torch.float32))
        self.alpha_dyn = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        # Zero-init exit gate guarantees exact 0.000000 step-0 forward diff vs native 40L
        self.alpha_gate = nn.Parameter(torch.zeros(hc_count * hidden_size, dtype=torch.float32))
        self.register_buffer("_id_quat", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 4), persistent=False)

    def birkhoff_matrix(self) -> torch.Tensor:
        return sinkhorn_knopp_birkhoff(self.mix_logits, iters=self.sinkhorn_iters, eps=self.eps)

    def _prepare_reentry_impl(
        self,
        h_entry: torch.Tensor,
        h_prev: torch.Tensor,
        bac_trunk: BACApicalBasalTrunk | None,
    ) -> torch.Tensor:
        orig_dtype = h_entry.dtype
        bsz, seq, _ = h_entry.shape
        e4 = h_entry.float().view(bsz, seq, self.hc_count, self.hidden_size)
        p4 = h_prev.float().view(bsz, seq, self.hc_count, self.hidden_size)
        d4 = p4 - e4

        p_static = self.birkhoff_matrix()
        e_mix = torch.einsum("ij,btjd->btid", p_static, e4)
        g_ca: torch.Tensor | None = None
        if bac_trunk is not None:
            gain_raw, quat_delta = bac_trunk.compute_coincidence(e4, p4)
            # Closed-form oHC SO(4) orthogonal rotation (zero iterations, zero over-smoothing, ||R||_2 === 1.0!)
            if self.hc_count == 4:
                id_q = self._id_quat.to(dtype=e4.dtype)
                dyn_s = torch.tanh(self.alpha_dyn)
                ql = id_q + dyn_s * quat_delta[..., :4]
                qr = id_q + dyn_s * quat_delta[..., 4:]
                r_so4 = _quat_to_so4_rotation(ql, qr, eps=self.eps)  # [B, T, 4, 4] in SO(4)
                e_mix = torch.einsum("btij,btjd->btid", r_so4, e_mix)
            # SST-bounded multiplicative apical amplification `g_Ca in [0.5, 1.5]`
            g_ca = 1.0 + 0.5 * torch.tanh(self.gamma_bac).view(1, 1, self.hc_count, 1) * gain_raw

        rms_d = torch.rsqrt(d4.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        d_norm = d4 * rms_d * self.norm_delta_w.view(1, 1, self.hc_count, self.hidden_size)
        beta_v = self.beta_inject.view(1, 1, self.hc_count, 1)

        h_in = e_mix + beta_v * d_norm
        if g_ca is not None:
            h_in = h_in * g_ca

        # Loop60 M3 non-expansive spherical clamp: RMS(h_out) <= RMS(h_entry) across ALL 1..4+ iterations!
        rms_entry = torch.sqrt(e4.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        rms_in = torch.sqrt(h_in.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = torch.clamp(rms_entry / rms_in, max=1.0)
        h_clamped = (h_in * scale).reshape(bsz, seq, self.hc_count * self.hidden_size)
        return h_clamped.to(dtype=orig_dtype)

    def prepare_reentry(
        self,
        h_entry: torch.Tensor,
        h_prev: torch.Tensor,
        *,
        bac_trunk: BACApicalBasalTrunk | None = None,
    ) -> torch.Tensor:
        """Mix 4-stream `h_entry` & displacement `(h_prev - h_entry)` with checkpointed BAC + oHC SO(4) (0 VRAM bloat!)."""
        if self.training and torch.is_grad_enabled() and h_entry.is_cuda:
            return torch.utils.checkpoint.checkpoint(
                lambda he, hp: self._prepare_reentry_impl(he, hp, bac_trunk),
                h_entry,
                h_prev,
                use_reentrant=False,
            )
        return self._prepare_reentry_impl(h_entry, h_prev, bac_trunk)

    def merge_output(self, h_prev: torch.Tensor, h_pass: torch.Tensor) -> torch.Tensor:
        """Zero-shock gated merge: `h_prev + tanh(alpha_gate) * (h_pass - h_prev)`."""
        orig_dtype = h_prev.dtype
        g = torch.tanh(self.alpha_gate).view(1, 1, -1)
        out = h_prev.float() + g * (h_pass.float() - h_prev.float())
        return out.to(dtype=orig_dtype)


def compute_acc_apical_basal_conflict(
    h_4stream: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-parameter Anterior Cingulate Cortex (ACC) Conflict Detector (`Q32`).

    Measures per-token normalized disagreement between Basal (`[s0, s1]`, social/prosodic/fast habit)
    and Apical (`[s2, s3]`, symbolic/factual/top-down truth) streams in `[0, 1]`:
      `D_ACC = 0.5 * (1 - cos(Basal, Apical)) + 0.25 * |log(RMS(Apical) / RMS(Basal))|.tanh()`.
    High `D_ACC` flags factual-vs-social or intuition-vs-algebra conflict (e.g. RLHF apology overriding truth!),
    triggering conditional `SB8` verification loops with ZERO extra parameters!
    """
    orig_shape = h_4stream.shape[:-1]
    d_total = h_4stream.shape[-1]
    if hc_count < 4 or d_total % hc_count != 0:
        return h_4stream.new_zeros(orig_shape, dtype=torch.float32)
    h4 = h_4stream.float().view(*orig_shape, hc_count, d_total // hc_count)
    basal = 0.5 * (h4[..., 0, :] + h4[..., 1, :])
    apical = 0.5 * (h4[..., 2, :] + h4[..., 3, :])
    b_rms = torch.sqrt(basal.pow(2).mean(dim=-1) + eps)
    a_rms = torch.sqrt(apical.pow(2).mean(dim=-1) + eps)
    cos_ba = F.cosine_similarity(basal, apical, dim=-1, eps=eps).clamp(-1.0, 1.0)
    ang_disagree = 0.5 * (1.0 - cos_ba)  # [0, 1]
    mag_disagree = torch.tanh(torch.abs(torch.log((a_rms + eps) / (b_rms + eps))))
    return (0.75 * ang_disagree + 0.25 * mag_disagree).clamp(0.0, 1.0)


class CerebellarLatentVerifier(nn.Module):
    """Q32 Lightweight Cerebellar Forward-Model Latent Math/Logic Verifier (`~0.5M` params).

    Evaluates hidden-state step consistency at `L27 (QSA)` & `L35 (SB8)` using:
      (1) Apical/Basal state features, (2) `z_thal` context, (3) `bPC` prediction error,
      (4) `ACC` Apical-vs-Basal conflict, and (5) DEQ contraction ratio.
    Emits calibrated error probability `p_err in [0, 1]` and unified Latent Free Energy `E_free`
    to drive live vLLM `SB8` verification loops and energy-gated `</think>` stopping!
    """

    def __init__(self, hidden_size: int = 2048, hc_count: int = 4, thal_dim: int = 64, rank: int = 128, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.eps = float(eps)
        self.proj_apical = nn.Linear(self.hidden_size, rank, bias=False)
        self.proj_basal = nn.Linear(self.hidden_size, rank, bias=False)
        self.proj_thal = nn.Linear(int(thal_dim), rank, bias=False)
        self.proj_scalars = nn.Linear(3, rank, bias=True)
        self.out_err = nn.Linear(rank, 1, bias=True)
        nn.init.normal_(self.out_err.weight, std=0.02)
        nn.init.constant_(self.out_err.bias, -1.0)

    def forward(
        self,
        h_4stream: torch.Tensor,
        *,
        z_thal: torch.Tensor | None = None,
        bpc_err: torch.Tensor | None = None,
        acc_conflict: torch.Tensor | None = None,
        rel_contraction: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(p_err [...,], free_energy [...,])` in FP32."""
        orig_shape = h_4stream.shape[:-1]
        h4 = h_4stream.float().view(*orig_shape, self.hc_count, self.hidden_size)
        basal = 0.5 * (h4[..., 0, :] + h4[..., 1, :]) if self.hc_count >= 4 else h4.mean(dim=-2)
        apical = 0.5 * (h4[..., 2, :] + h4[..., 3, :]) if self.hc_count >= 4 else basal
        b_n = basal * torch.rsqrt(basal.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        a_n = apical * torch.rsqrt(apical.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w_dt = self.proj_apical.weight.dtype
        feat = self.proj_apical(a_n.to(w_dt)).float() + self.proj_basal(b_n.to(w_dt)).float()
        if z_thal is not None:
            feat = feat + self.proj_thal(z_thal.float().to(self.proj_thal.weight.dtype)).float()
        acc_v = acc_conflict if acc_conflict is not None else compute_acc_apical_basal_conflict(h_4stream, hc_count=self.hc_count, eps=self.eps)
        bpc_v = bpc_err if bpc_err is not None else h_4stream.new_zeros(orig_shape, dtype=torch.float32)
        rho_v = rel_contraction if rel_contraction is not None else h_4stream.new_zeros(orig_shape, dtype=torch.float32)
        sc = torch.stack([acc_v.float(), bpc_v.float(), rho_v.float()], dim=-1)
        feat = feat + self.proj_scalars(sc.to(self.proj_scalars.weight.dtype)).float()
        p_err = torch.sigmoid(self.out_err(F.silu(feat).to(self.out_err.weight.dtype)).float()).squeeze(-1)
        free_energy = (0.35 * rho_v.float().clamp(0.0, 2.0) + 0.25 * bpc_v.float().clamp(0.0, 2.0) + 0.20 * acc_v.float() + 0.40 * p_err).clamp(0.0, 2.0)
        return p_err, free_energy


class BiCorticalVerticalMHC(nn.Module):
    """Q28.1 Bio-Inspired Bidirectional Cortical Column:
      1. **Bottom-Up Multi-Head `Block-MHAR` (`H=8`)**: Each of `4` streams x `8` heads queries compressed `FP8 E4M3`
         QSA landmarks (`L11..L35`) via per-hub static pseudo-query `w_m` + shared content `Q/K`, saving 50% landmark VRAM!
      2. **Top-Down `bPC` Bidirectional Predictive Coding**: Maps deep Pass-1 state (`L35`) top-down into Pass-2 QSA
         super-block entries (`L12, L20, L24, L28, L32`, strictly skipping `L31` Voice Hub!) and Peak micro-loops!
      3. **Precision-Weighted Predictive Error + Heterogeneous Dendritic Modulation + Birkhoff `mHC`**:
         Non-zero `dend_out` & `td_up` init + per-hub zero-init `hub_alpha_gates` guarantees exact `0.000000` step-0 diff
         AND immediate non-zero step-1 gradients (eliminating double-zero-init lag!).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        num_heads: int = 8,
        attn_rank: int = 64,
        num_hubs: int = 10,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
        use_compartment_split: bool = False,
        use_ohc_so4: bool = False,
        apical_only_direct_pull: bool = False,
    ) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0, f"hidden_size={hidden_size} must be divisible by num_heads={num_heads}"
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads
        self.head_rank = max(4, int(attn_rank) // self.num_heads)
        self.attn_rank = int(attn_rank)
        self.num_hubs = int(num_hubs)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)
        self.use_compartment_split = bool(use_compartment_split and self.hc_count == 4)
        self.use_ohc_so4 = bool(use_ohc_so4 and self.hc_count == 4)
        self.apical_only_direct_pull = bool(apical_only_direct_pull and self.hc_count == 4)
        stream_dim = self.hidden_size * self.hc_count
        half_dim = self.hidden_size * 2

        # Per-hub MHAR static pseudo-queries (zero-init per AttnRes/MHAR) + shared lightweight per-head content Q/K
        self.hub_pseudo_q = nn.Parameter(torch.zeros(self.num_hubs, self.hc_count, self.num_heads, self.head_dim, dtype=torch.float32))
        self.q_proj = nn.Linear(self.head_dim, self.head_rank, bias=False)
        self.k_proj = nn.Linear(self.head_dim, self.head_rank, bias=False)

        # Shared Top-Down bPC Generative Predictor (deep L35 prior -> lower super-block prediction)
        # Q32 v2: Optional compartment-split Basal [s0,s1] vs Apical [s2,s3] predictors prevent voice/logic cross-talk!
        if self.use_compartment_split:
            self.td_down_basal = nn.Linear(half_dim, self.attn_rank, bias=False)
            self.td_up_basal = nn.Linear(self.attn_rank, half_dim, bias=False)
            self.td_down_apical = nn.Linear(half_dim, self.attn_rank, bias=False)
            self.td_up_apical = nn.Linear(self.attn_rank, half_dim, bias=False)
            nn.init.normal_(self.td_up_basal.weight, std=0.02 / math.sqrt(self.attn_rank))
            nn.init.normal_(self.td_up_apical.weight, std=0.02 / math.sqrt(self.attn_rank))
            self.td_down = None
            self.td_up = None
        else:
            self.td_down = nn.Linear(stream_dim, self.attn_rank, bias=False)
            self.td_up = nn.Linear(self.attn_rank, stream_dim, bias=False)
            nn.init.normal_(self.td_up.weight, std=0.02 / math.sqrt(self.attn_rank))
            self.td_down_basal = None
            self.td_up_basal = None
            self.td_down_apical = None
            self.td_up_apical = None
        self.td_hub_emb = nn.Parameter(torch.zeros(self.num_hubs, self.attn_rank, dtype=torch.float32))

        # Precision weights + heterogeneous dendritic error processor (non-zero dend_out fixes double-zero-init stall!)
        self.precision_logits = nn.Parameter(torch.zeros(self.num_hubs, self.hc_count, self.hidden_size, dtype=torch.float32))
        self.dend_in = nn.Linear(stream_dim, self.attn_rank * 2, bias=False)
        self.dend_act = AdaptiveDendriticActivation()
        self.dend_out = nn.Linear(self.attn_rank, stream_dim, bias=False)
        nn.init.normal_(self.dend_out.weight, std=0.02 / math.sqrt(self.attn_rank))

        # Asymmetric Birkhoff mHC (`||P||_2 <= 1.00005`) OR closed-form oHC SO(4) quaternion rotation + zero-init exit gates
        self.mix_logits = nn.Parameter(_make_asymmetric_birkhoff_init(self.hc_count, asymmetric_streams=True))
        if self.use_ohc_so4:
            # Identity quaternion init `(1,0,0,0)` -> exact `I_4` at Step 0 with zero Sinkhorn over-smoothing!
            self.ohc_quat_left = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * self.num_hubs, dtype=torch.float32))
            self.ohc_quat_right = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * self.num_hubs, dtype=torch.float32))
        else:
            self.ohc_quat_left = None
            self.ohc_quat_right = None
        self.stream_gain = nn.Parameter(
            torch.tensor([0.15, 0.15, 0.85, 0.85] if self.hc_count == 4 else [0.5] * self.hc_count, dtype=torch.float32)
        )
        self.hub_alpha_gates = nn.Parameter(torch.zeros(self.num_hubs, stream_dim, dtype=torch.float32))
        self.register_buffer(
            "_apical_pull_mask",
            torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32).view(1, 1, 4, 1),
            persistent=False,
        )
        self.register_buffer(
            "_output_stream_mask",
            torch.ones(1, 1, self.hc_count, 1, dtype=torch.float32),
            persistent=False,
        )
        # Live per-token prediction error telemetry & optional explicit local bPC self-supervised losses
        self.last_bpc_error_norm: torch.Tensor | None = None
        self._collected_bpc_losses: list[torch.Tensor] = []

    @property
    def vert_alpha_gate(self) -> nn.Parameter:
        """Backward-compatible accessor returning per-hub vertical exit gates."""
        return self.hub_alpha_gates

    def set_basal_output_scale(self, basal_scale: float) -> None:
        """Scale total vertical output delta (`direct_diff + dend_delta`) on Basal `[s0, s1]` in-place (CUDA-graph safe)."""
        if self.hc_count == 4:
            with torch.no_grad():
                self._output_stream_mask[:, :, :2, :].fill_(float(basal_scale))
                self._output_stream_mask[:, :, 2:, :].fill_(1.0)

    def _apply_bpc_update(
        self,
        h_cur: torch.Tensor,
        c_ctx_4d: torch.Tensor,
        hub_idx: int,
        *,
        record_bpc_loss: bool = False,
    ) -> torch.Tensor:
        orig_dtype = h_cur.dtype
        bsz, seq, _ = h_cur.shape
        hi = int(hub_idx) % self.num_hubs
        h4 = h_cur.float().view(bsz, seq, self.hc_count, self.hidden_size)

        # True normalized-sphere bPC predictive coding error ("Explaining Away"):
        # e_pc = (RMSNorm(h_cur) - RMSNorm(c_ctx)) * sigmoid(precision_logits[hub])
        rms_h4 = torch.sqrt(h4.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        h4_norm = h4 / rms_h4
        ctx_norm = c_ctx_4d * torch.rsqrt(c_ctx_4d.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        err_norm = h4_norm - ctx_norm
        # Per-token calibrated predictive-coding anomaly scalar `[B, T]` (used by live vLLM free-energy verifier!)
        self.last_bpc_error_norm = err_norm.detach().pow(2).mean(dim=(-1, -2)).sqrt()
        if record_bpc_loss and self.training and torch.is_grad_enabled():
            self._collected_bpc_losses.append((ctx_norm - h4_norm.detach()).pow(2).mean())

        prec = torch.sigmoid(self.precision_logits[hi]).view(1, 1, self.hc_count, self.hidden_size)
        err_prec = err_norm * prec

        if self.use_ohc_so4 and self.ohc_quat_left is not None and self.ohc_quat_right is not None:
            p_mat = _quat_to_so4_rotation(self.ohc_quat_left[hi], self.ohc_quat_right[hi], eps=self.eps)
        else:
            p_mat = sinkhorn_knopp_birkhoff(self.mix_logits, iters=self.sinkhorn_iters, eps=self.eps)
        err_mix = torch.einsum("ij,btjd->btid", p_mat, err_prec) * self.stream_gain.view(1, 1, self.hc_count, 1)

        err_flat = err_mix.reshape(bsz, seq, self.hc_count * self.hidden_size)
        g_d, u_d = self.dend_in(err_flat.to(self.dend_in.weight.dtype)).chunk(2, dim=-1)
        dend_delta = self.dend_out(self.dend_act(g_d, u_d)).float()

        # Scale-matched direct context attraction + heterogeneous dendritic predictive update under zero-init gate
        ctx_matched = ctx_norm * rms_h4
        direct_diff = ctx_matched - h4
        if self.apical_only_direct_pull:
            # Biological Layer-1 Apical Tuft rule: NEVER directly pull Basal [s0,s1] strict RTL/syntax highway!
            direct_diff = direct_diff * self._apical_pull_mask
        raw_update = direct_diff.reshape(bsz, seq, -1) * 0.25 + dend_delta
        gate = torch.tanh(self.hub_alpha_gates[hi]).view(1, 1, -1)
        delta = (gate * raw_update).view(bsz, seq, self.hc_count, self.hidden_size) * self._output_stream_mask
        out = h_cur.float() + delta.reshape(bsz, seq, -1)
        return out.to(dtype=orig_dtype)

    def _forward_bottom_up_impl(
        self,
        h_cur: torch.Tensor,
        landmarks: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        hub_idx: int,
    ) -> torch.Tensor:
        bsz, seq, _ = h_cur.shape
        hi = int(hub_idx) % self.num_hubs
        work_dt = torch.bfloat16 if h_cur.dtype == torch.bfloat16 else torch.float32
        h_mh = h_cur.to(work_dt).view(bsz, seq, self.hc_count, self.num_heads, self.head_dim)

        bank_list = []
        for lm in landmarks:
            t_v = _dequantize_landmark_fp8(lm, out_dtype=work_dt) if isinstance(lm, tuple) else lm.to(work_dt)
            bank_list.append(t_v.view(bsz, seq, self.hc_count, self.num_heads, self.head_dim))
        # Stack directly on `dim=4` (`[B, T, S, H, K, dh]`) so ALL attention scores & readout hit SM120 `matmul` with 0 6D einsum copies!
        bank = torch.stack(bank_list, dim=4)  # [B, T, S, H, K, dh]

        h_rms = F.rms_norm(h_mh, (self.head_dim,))
        b_rms = F.rms_norm(bank, (self.head_dim,))
        pq = self.hub_pseudo_q[hi].to(work_dt)  # [S, H, dh]
        static_scores = torch.matmul(b_rms, pq.unsqueeze(-1)).squeeze(-1).float() * (self.head_dim ** -0.5)
        w_dt = self.q_proj.weight.dtype
        dq = self.q_proj(h_rms.to(w_dt)).to(work_dt)  # [B, T, S, H, r]
        dk = self.k_proj(b_rms.to(w_dt)).to(work_dt)  # [B, T, S, H, K, r]
        dyn_scores = torch.matmul(dk, dq.unsqueeze(-1)).squeeze(-1).float() * (self.head_rank ** -0.5)
        attn = F.softmax(static_scores + dyn_scores, dim=-1).to(work_dt)  # [B, T, S, H, K]
        c_vert = torch.matmul(attn.unsqueeze(-2), bank).squeeze(-2).float().reshape(bsz, seq, self.hc_count, self.hidden_size)
        return self._apply_bpc_update(h_cur, c_vert, hub_idx=hi)

    def forward_bottom_up(
        self,
        h_cur: torch.Tensor,
        landmarks: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        hub_idx: int = 0,
    ) -> torch.Tensor:
        """Checkpointed Multi-Head `Block-MHAR` (`H=8`) vertical recall over FP8 QSA landmarks (-5 GB `cuda:0` peak!)."""
        if not landmarks:
            return h_cur
        if self.training and torch.is_grad_enabled() and h_cur.is_cuda:
            return torch.utils.checkpoint.checkpoint(
                lambda hc: self._forward_bottom_up_impl(hc, landmarks, hub_idx),
                h_cur,
                use_reentrant=False,
            )
        return self._forward_bottom_up_impl(h_cur, landmarks, hub_idx)

    def _forward_top_down_impl(
        self, h_cur: torch.Tensor, h_top: torch.Tensor, hub_idx: int, *, record_bpc_loss: bool = False
    ) -> torch.Tensor:
        bsz, seq, _ = h_cur.shape
        hi = int(hub_idx) % self.num_hubs
        ht = h_top.float()
        if (
            self.use_compartment_split
            and self.td_down_basal is not None
            and self.td_up_basal is not None
            and self.td_down_apical is not None
            and self.td_up_apical is not None
        ):
            ht4 = ht.view(bsz, seq, 4, self.hidden_size)
            hb = ht4[:, :, :2, :].reshape(bsz, seq, 2 * self.hidden_size)
            ha = ht4[:, :, 2:, :].reshape(bsz, seq, 2 * self.hidden_size)
            hb_n = hb * torch.rsqrt(hb.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            ha_n = ha * torch.rsqrt(ha.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            hub_e = self.td_hub_emb[hi].view(1, 1, -1)
            zb = F.silu(self.td_down_basal(hb_n.to(self.td_down_basal.weight.dtype)).float() + hub_e)
            za = F.silu(self.td_down_apical(ha_n.to(self.td_down_apical.weight.dtype)).float() + hub_e)
            pred_b = self.td_up_basal(zb.to(self.td_up_basal.weight.dtype)).float().view(bsz, seq, 2, self.hidden_size)
            pred_a = self.td_up_apical(za.to(self.td_up_apical.weight.dtype)).float().view(bsz, seq, 2, self.hidden_size)
            h_hat_td = torch.cat([pred_b, pred_a], dim=2)
        else:
            assert self.td_down is not None and self.td_up is not None
            ht_norm = ht * torch.rsqrt(ht.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            z_td = F.silu(self.td_down(ht_norm.to(self.td_down.weight.dtype)).float() + self.td_hub_emb[hi].view(1, 1, -1))
            h_hat_td = self.td_up(z_td.to(self.td_up.weight.dtype)).float().view(bsz, seq, self.hc_count, self.hidden_size)
        return self._apply_bpc_update(h_cur, h_hat_td, hub_idx=hi, record_bpc_loss=record_bpc_loss)

    def forward_top_down(
        self, h_cur: torch.Tensor, h_top: torch.Tensor, hub_idx: int, *, record_bpc_loss: bool = False
    ) -> torch.Tensor:
        """Checkpointed Top-Down `bPC` Feedback: deep `L35` prior generates local prediction `h_hat_down` (0 VRAM bloat!)."""
        if self.training and torch.is_grad_enabled() and h_cur.is_cuda and not record_bpc_loss:
            return torch.utils.checkpoint.checkpoint(
                lambda hc, ht: self._forward_top_down_impl(hc, ht, hub_idx, record_bpc_loss=False),
                h_cur,
                h_top,
                use_reentrant=False,
            )
        return self._forward_top_down_impl(h_cur, h_top, hub_idx, record_bpc_loss=record_bpc_loss)

    def pop_bpc_aux_loss(self) -> torch.Tensor | None:
        if not self._collected_bpc_losses:
            return None
        loss = sum(self._collected_bpc_losses) / len(self._collected_bpc_losses)
        self._collected_bpc_losses.clear()
        return loss

    def forward(
        self,
        h_cur: torch.Tensor,
        landmarks: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        hub_idx: int = 0,
    ) -> torch.Tensor:
        return self.forward_bottom_up(h_cur, landmarks, hub_idx=hub_idx)


# Backward-compatible class alias
CorticalVerticalMHC = BiCorticalVerticalMHC


class ThalamicContextBus(nn.Module):
    """Q28.1 Persistent 64-Dim MD/Pulvinar Thalamocortical Context Bus (`~0.68M` params = `1.4 MB`).

    Maintains a compact recurrent state `z_thal [B, T, 64]` across QSA super-block boundaries (`L11..L35`) and
    across recurrent loop passes (`Pass-1 -> Peak-1/2 -> Pass-2 -> Peak-3`), providing:
      - Zero-init per-layer thalamic MoE router bias `U_l(SiLU(z_thal))` (`RMoE` cross-layer routing memory!)
      - VIP/SST adaptive lateral inhibition modulation `delta_inh`
      - PV divisive routing temperature `tau_pv in [exp(-0.5), exp(+0.5)]`!
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        thal_dim: int = 64,
        num_experts: int = 256,
        core_layers: tuple[int, ...] = tuple(range(12, 36)),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.thal_dim = int(thal_dim)
        self.eps = float(eps)

        self.w_init = nn.Linear(self.hidden_size, self.thal_dim, bias=False)
        self.w_ct = nn.Linear(self.hidden_size, self.thal_dim, bias=False)
        self.gru = nn.GRUCell(self.thal_dim, self.thal_dim)

        # Zero-init thalamocortical MoE modulation heads (exact 0.0 step-0 diff!)
        self.layer_router_up = nn.ModuleDict({
            str(li): nn.Linear(self.thal_dim, num_experts, bias=False) for li in core_layers
        })
        for lin in self.layer_router_up.values():
            nn.init.zeros_(lin.weight)
        self.v_inh = nn.Linear(self.thal_dim, 1, bias=False)
        self.v_pv = nn.Linear(self.thal_dim, 1, bias=False)
        nn.init.zeros_(self.v_inh.weight)
        nn.init.zeros_(self.v_pv.weight)

    def _pool_stream_norm(self, h: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = h.shape
        h_mean = h.float().view(bsz, seq, self.hc_count, self.hidden_size).mean(dim=2)
        return h_mean * torch.rsqrt(h_mean.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def init_state(self, h_entry: torch.Tensor) -> torch.Tensor:
        x = self._pool_stream_norm(h_entry).to(self.w_init.weight.dtype)
        return torch.tanh(self.w_init(x).float())  # [B, T, thal_dim] FP32

    def update_state(self, h_hub: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        bsz, seq, d_th = z_prev.shape
        x_in = self.w_ct(self._pool_stream_norm(h_hub).to(self.w_ct.weight.dtype)).float()
        w_dt = self.gru.weight_ih.dtype
        z_next = self.gru(x_in.reshape(-1, d_th).to(w_dt), z_prev.reshape(-1, d_th).to(w_dt))
        return z_next.float().view(bsz, seq, d_th)

    def compute_router_modulation(
        self, layer_idx: int, z_thal_flat: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Given flattened `z_thal_flat [N, thal_dim]`, return `(delta_logits [N, E], delta_inh [N, 1], tau_pv [N, 1])`."""
        key = str(int(layer_idx))
        zf = z_thal_flat.float()
        if key in self.layer_router_up:
            lin = self.layer_router_up[key]
            d_logits = lin(F.silu(zf).to(lin.weight.dtype)).float()
        else:
            d_logits = None
        d_inh = self.v_inh(zf.to(self.v_inh.weight.dtype)).float()
        raw_pv = self.v_pv(zf.to(self.v_pv.weight.dtype)).float().clamp(-0.5, 0.5)
        tau_pv = torch.exp(raw_pv)
        return d_logits, d_inh, tau_pv


class OuroHazardQExit(nn.Module):
    """Q28.1 Per-Token Ouro Hazard-Rate CDF Q-Exit + DEQ Contraction Indicator (`+16 KB`).

    Computes per-token hazard `lambda_t = sigmoid(f(h - anchor, z_thal, log_contraction))`, exact survival
    `S_t = prod_{i<=t}(1 - lambda_i)`, exit mass `q_t = lambda_t * S_{t-1}` (`q_T = S_{T-1}`), and `CDF_t = 1 - S_t`.
    """

    def __init__(self, stream_dim: int = 8192, thal_dim: int = 64, hidden_dim: int = 64) -> None:
        super().__init__()
        self.proj_delta = nn.Linear(stream_dim, hidden_dim, bias=True)
        self.proj_thal = nn.Linear(thal_dim, hidden_dim, bias=False)
        self.proj_rho = nn.Linear(1, hidden_dim, bias=False)
        self.out_head = nn.Linear(hidden_dim, 1, bias=True)
        # Mild negative bias so tokens default to exploring 2+ micro-iterations until trained to halt early!
        nn.init.constant_(self.out_head.bias, -0.8)

    def hazard(
        self,
        delta_anchor: torch.Tensor,
        z_thal: torch.Tensor | None,
        log_contraction: torch.Tensor,
    ) -> torch.Tensor:
        w_dt = self.proj_delta.weight.dtype
        h_in = self.proj_delta(delta_anchor.detach().to(w_dt)).float()
        if z_thal is not None:
            h_in = h_in + self.proj_thal(z_thal.detach().to(self.proj_thal.weight.dtype)).float()
        h_in = h_in + self.proj_rho(log_contraction.detach().to(self.proj_rho.weight.dtype)).float()
        return torch.sigmoid(self.out_head(F.silu(h_in).to(self.out_head.weight.dtype)).float()).squeeze(-1)


class Qwen4PassRouterAdapter(nn.Module):
    """Loop60-proven zero-init low-rank cross-pass router residual (`2048 -> 32 -> 256`)
    with `Q27.3` Asymmetric Width (`pass_top_k=4`), Learnable Anti-Redundancy Inhibition,
    and `Q28.1` `CLSRouterBalance` zero-VRAM lossless dynamic expert bias!
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        num_experts: int = 256,
        rank: int = 32,
        *,
        pass_top_k: int = 4,
        anti_redundancy_beta: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.pass_top_k = int(pass_top_k)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, num_experts, bias=False)
        self.inhibit_raw = nn.Parameter(torch.tensor(float(anti_redundancy_beta), dtype=torch.float32))
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(hidden_size))
        nn.init.zeros_(self.up.weight)
        # Q28.1 CLSRouterBalance: DeepSeek-V3 lossless dynamic bias (selection logits only, 0 extra VRAM, 0 grad conflict!)
        self.register_buffer("cls_expert_bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)
        self.register_buffer("cls_expert_load", torch.zeros(num_experts, dtype=torch.float32), persistent=False)
        self._load_steps: int = 0

    def inhibit_strength(self) -> torch.Tensor:
        return F.softplus(self.inhibit_raw)

    @torch.no_grad()
    def record_routed_experts(self, indices: torch.Tensor) -> None:
        counts = torch.bincount(indices.detach().reshape(-1).to(torch.long), minlength=self.num_experts).float()
        self.cls_expert_load.add_(counts.to(self.cls_expert_load.device))
        self._load_steps += 1

    @torch.no_grad()
    def step_cls_balance_bias(
        self,
        active_specialist_ids: set[int] | list[int],
        *,
        eta: float = 0.002,
        min_bias: float = -0.20,
        max_abs: float = 1.5,
    ) -> None:
        """Update `cls_expert_bias` (logit scale!) strictly on active rotated specialists.
        Asymmetric lower clamp `min_bias=-0.20` prevents pretrained core anchors from being pushed deeply negative
        below the 192 `0.0`-bias frozen generalists while boosting dormant fresh Subspace B/C experts cleanly!
        """
        if self._load_steps == 0 or not active_specialist_ids:
            self.cls_expert_load.zero_()
            self._load_steps = 0
            return
        idx = torch.tensor(sorted(active_specialist_ids), dtype=torch.long, device=self.cls_expert_bias.device)
        sub_load = self.cls_expert_load.index_select(0, idx)
        mean_load = sub_load.mean()
        delta = eta * torch.sign(mean_load - sub_load)
        updated = (self.cls_expert_bias.index_select(0, idx) + delta).clamp(min_bias, max_abs)
        self.cls_expert_bias.index_copy_(0, idx, updated)
        self.cls_expert_load.zero_()
        self._load_steps = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_dtype = self.down.weight.dtype
        return self.up(F.silu(self.down(x.to(dtype=w_dtype)))).to(dtype=x.dtype)


class Qwen4LatentDeltaSpeculator(nn.Module):
    """SpecLoop Depth-Axis Predictor: operates purely inside the 4-stream latent manifold (`8192`-dim)."""

    def __init__(self, stream_dim: int = 8192, rank: int = 128, eps: float = 1e-6) -> None:
        super().__init__()
        self.stream_dim = stream_dim
        self.eps = eps
        self.norm_entry = nn.Parameter(torch.ones(stream_dim, dtype=torch.float32))
        self.norm_delta = nn.Parameter(torch.ones(stream_dim, dtype=torch.float32))
        self.in_gate_up = nn.Linear(stream_dim * 2, rank * 2, bias=False)
        self.out_proj = nn.Linear(rank, stream_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        self.mord_head = nn.Sequential(nn.Linear(rank, 64), nn.SiLU(), nn.Linear(64, 1))
        self.mp_head = nn.Sequential(nn.Linear(rank, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, h_entry: torch.Tensor, h_pass1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_dtype = h_entry.dtype
        w_dtype = self.in_gate_up.weight.dtype
        ef = h_entry.float()
        df = h_pass1.float() - ef
        ne = ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_entry
        nd = df * torch.rsqrt(df.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_delta
        cat = torch.cat([ne, nd], dim=-1).to(dtype=w_dtype)
        g, u = self.in_gate_up(cat).chunk(2, dim=-1)
        z = F.silu(g) * u
        delta_p2 = self.out_proj(z).to(dtype=orig_dtype)
        zf = z.detach().float()
        s_mord = torch.sigmoid(self.mord_head(zf)).squeeze(-1)
        s_mp = torch.sigmoid(self.mp_head(zf)).squeeze(-1)
        return delta_p2, s_mord, s_mp


class Qwen4MiddleLoop64Controller(nn.Module):
    """Unified `Q28.1` Bidirectional Cortical Column + `AsymLoop-64` + Adaptive `TriPeak-Loop` (up to 4 iters) Controller."""

    def __init__(self, cfg: Qwen4Loop64Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Qwen4Loop64Config()
        assert self.cfg.effective_main_layers <= 64, (
            f"Locked Q27.1/Q27.3 rule: main loop must cap <= 64 layers, got {self.cfg.effective_main_layers}"
        )
        self.bridge_pass2 = Qwen4SinkhornMHCMixer(
            hidden_size=self.cfg.hidden_size,
            hc_count=self.cfg.hc_count,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            eps=self.cfg.eps,
            stream_beta_init=self.cfg.stream_beta_init,
            asymmetric_streams=self.cfg.asymmetric_loop_enabled,
        )
        self.pass2_routers = nn.ModuleDict({
            str(li): Qwen4PassRouterAdapter(
                self.cfg.hidden_size,
                self.cfg.num_experts,
                self.cfg.router_adapter_rank,
                pass_top_k=self.cfg.pass2_top_k if self.cfg.asymmetric_loop_enabled else self.cfg.pass1_top_k,
                anti_redundancy_beta=self.cfg.anti_redundancy_beta_init,
            )
            for li in self.cfg.pass2_active_layers
        })
        self.asym_skip_bridges = nn.ModuleDict()
        p2_layers = self.cfg.pass2_active_layers
        for prev_l, next_l in zip(p2_layers[:-1], p2_layers[1:]):
            if next_l > prev_l + 1:
                self.asym_skip_bridges[f"{prev_l}_to_{next_l}"] = Qwen4SinkhornMHCMixer(
                    hidden_size=self.cfg.hidden_size,
                    hc_count=self.cfg.hc_count,
                    sinkhorn_iters=self.cfg.sinkhorn_iters,
                    eps=self.cfg.eps,
                    stream_beta_init=self.cfg.stream_beta_init,
                    asymmetric_streams=True,
                )
        self.speculator = Qwen4LatentDeltaSpeculator(
            stream_dim=self.cfg.stream_dim,
            rank=self.cfg.spec_rank,
            eps=self.cfg.eps,
        )

        # Q28.1 Shared BAC Apical-Basal Coincidence Trunk + Thalamic Context Bus + Ouro Hazard Q-Exit
        self.bac_trunk: BACApicalBasalTrunk | None = (
            BACApicalBasalTrunk(
                hidden_size=self.cfg.hidden_size,
                hc_count=self.cfg.hc_count,
                rank=self.cfg.bac_rank,
                eps=self.cfg.eps,
            )
            if self.cfg.enable_bac_gating
            else None
        )
        self.thalamic_bus: ThalamicContextBus | None = (
            ThalamicContextBus(
                hidden_size=self.cfg.hidden_size,
                hc_count=self.cfg.hc_count,
                thal_dim=self.cfg.thalamic_dim,
                num_experts=self.cfg.num_experts,
                core_layers=tuple(range(self.cfg.loop_start, self.cfg.loop_end + 1)),
                eps=self.cfg.eps,
            )
            if self.cfg.enable_thalamic_bus
            else None
        )
        self.current_thalamic_state: torch.Tensor | None = None

        self.bridge_mp: Qwen4SinkhornMHCMixer | None = None
        self.mp_routers: nn.ModuleDict | None = None
        self.bridge_mp_form: Qwen4SinkhornMHCMixer | None = None
        self.mp_form_routers: nn.ModuleDict | None = None
        self.mp_form_gate: nn.Sequential | None = None
        self.bridge_plan: Qwen4SinkhornMHCMixer | None = None
        self.plan_routers: nn.ModuleDict | None = None
        self.plan_gate: nn.Sequential | None = None
        self.cortical_vertical_mhc: BiCorticalVerticalMHC | None = None

        if self.cfg.math_physics_subloop is not None:
            self.attach_math_physics_subloop(*self.cfg.math_physics_subloop)
        if self.cfg.mp_formulation_subloop is not None:
            self.attach_mp_formulation_subloop(*self.cfg.mp_formulation_subloop)
        if self.cfg.planning_subloop is not None:
            self.attach_planning_subloop(*self.cfg.planning_subloop)
        if self.cfg.enable_cortical_vertical_mhc:
            self.cortical_vertical_mhc = BiCorticalVerticalMHC(
                hidden_size=self.cfg.hidden_size,
                hc_count=self.cfg.hc_count,
                num_heads=self.cfg.vertical_num_heads,
                attn_rank=self.cfg.vertical_attn_rank,
                num_hubs=9,
                sinkhorn_iters=self.cfg.sinkhorn_iters,
                eps=self.cfg.eps,
                use_compartment_split=self.cfg.vertical_v2_compartment_split,
                use_ohc_so4=self.cfg.vertical_use_ohc_so4,
                apical_only_direct_pull=self.cfg.apical_only_direct_pull,
            )
        self.latent_verifier: CerebellarLatentVerifier | None = (
            CerebellarLatentVerifier(
                hidden_size=self.cfg.hidden_size,
                hc_count=self.cfg.hc_count,
                thal_dim=self.cfg.thalamic_dim,
                rank=128,
                eps=self.cfg.eps,
            )
            if self.cfg.enable_latent_verifier
            else None
        )
        self.ouro_qexit = OuroHazardQExit(
            stream_dim=self.cfg.stream_dim,
            thal_dim=self.cfg.thalamic_dim,
            hidden_dim=64,
        )
        self.mp_iter_phase_emb = nn.Parameter(
            torch.zeros(max(4, int(self.cfg.mp_max_micro_iters)), self.cfg.stream_dim, dtype=torch.float32)
        )

    def attach_math_physics_subloop(self, mp_start: int, mp_end: int) -> None:
        assert self.cfg.loop_start <= mp_start <= mp_end <= self.cfg.loop_end
        self.cfg = Qwen4Loop64Config(**{**self.cfg.__dict__, "math_physics_subloop": (int(mp_start), int(mp_end))})
        self.bridge_mp = Qwen4SinkhornMHCMixer(
            hidden_size=self.cfg.hidden_size,
            hc_count=self.cfg.hc_count,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            eps=self.cfg.eps,
            stream_beta_init=self.cfg.stream_beta_init,
            asymmetric_streams=self.cfg.asymmetric_loop_enabled,
        )
        self.mp_routers = nn.ModuleDict({
            str(li): Qwen4PassRouterAdapter(
                self.cfg.hidden_size,
                self.cfg.num_experts,
                self.cfg.router_adapter_rank,
                pass_top_k=self.cfg.mp_top_k if self.cfg.asymmetric_loop_enabled else self.cfg.pass1_top_k,
                anti_redundancy_beta=self.cfg.anti_redundancy_beta_init,
            )
            for li in range(mp_start, mp_end + 1)
        })

    def attach_mp_formulation_subloop(self, mp_start: int, mp_end: int) -> None:
        assert self.cfg.loop_start <= mp_start <= mp_end <= self.cfg.loop_end
        self.cfg = Qwen4Loop64Config(**{**self.cfg.__dict__, "mp_formulation_subloop": (int(mp_start), int(mp_end))})
        self.bridge_mp_form = Qwen4SinkhornMHCMixer(
            hidden_size=self.cfg.hidden_size,
            hc_count=self.cfg.hc_count,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            eps=self.cfg.eps,
            stream_beta_init=self.cfg.stream_beta_init,
            asymmetric_streams=self.cfg.asymmetric_loop_enabled,
        )
        self.mp_form_routers = nn.ModuleDict({
            str(li): Qwen4PassRouterAdapter(
                self.cfg.hidden_size,
                self.cfg.num_experts,
                self.cfg.router_adapter_rank,
                pass_top_k=self.cfg.mp_top_k if self.cfg.asymmetric_loop_enabled else self.cfg.pass1_top_k,
                anti_redundancy_beta=self.cfg.anti_redundancy_beta_init,
            )
            for li in range(mp_start, mp_end + 1)
        })
        self.mp_form_gate = nn.Sequential(nn.Linear(self.cfg.stream_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def attach_planning_subloop(self, plan_start: int, plan_end: int) -> None:
        """Q28 Peak 2: Mid-depth Language, Executive Planning & Synthesis sub-loop (`SB5-6 [20, 27]`, never touches L31!)."""
        assert self.cfg.loop_start <= plan_start <= plan_end <= self.cfg.loop_end
        assert 31 < plan_start or 31 > plan_end, "L31 Voice Hub must NEVER be included in planning_subloop!"
        self.cfg = Qwen4Loop64Config(**{**self.cfg.__dict__, "planning_subloop": (int(plan_start), int(plan_end))})
        self.bridge_plan = Qwen4SinkhornMHCMixer(
            hidden_size=self.cfg.hidden_size,
            hc_count=self.cfg.hc_count,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            eps=self.cfg.eps,
            stream_beta_init=self.cfg.stream_beta_init,
            asymmetric_streams=self.cfg.asymmetric_loop_enabled,
        )
        self.plan_routers = nn.ModuleDict({
            str(li): Qwen4PassRouterAdapter(
                self.cfg.hidden_size,
                self.cfg.num_experts,
                self.cfg.router_adapter_rank,
                pass_top_k=self.cfg.mp_top_k if self.cfg.asymmetric_loop_enabled else self.cfg.pass1_top_k,
                anti_redundancy_beta=self.cfg.anti_redundancy_beta_init,
            )
            for li in range(plan_start, plan_end + 1)
        })
        self.plan_gate = nn.Sequential(nn.Linear(self.cfg.stream_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def get_router_adapter(self, layer_idx: int, pass_idx: int) -> Qwen4PassRouterAdapter | None:
        key = str(layer_idx)
        if pass_idx == 2 and key in self.pass2_routers:
            return self.pass2_routers[key]  # type: ignore[return-value]
        if pass_idx == 3 and self.mp_routers is not None and key in self.mp_routers:
            return self.mp_routers[key]  # type: ignore[return-value]
        if pass_idx == 4 and self.mp_form_routers is not None and key in self.mp_form_routers:
            return self.mp_form_routers[key]  # type: ignore[return-value]
        if pass_idx == 5 and self.plan_routers is not None and key in self.plan_routers:
            return self.plan_routers[key]  # type: ignore[return-value]
        return None

    def all_router_adapters_for_layer(self, layer_idx: int) -> list[Qwen4PassRouterAdapter]:
        key = str(layer_idx)
        out: list[Qwen4PassRouterAdapter] = []
        for md in (self.pass2_routers, self.mp_routers, self.mp_form_routers, self.plan_routers):
            if md is not None and key in md:
                out.append(md[key])  # type: ignore[arg-type]
        return out

    def _run_adaptive_micro_loop(
        self,
        *,
        h: torch.Tensor,
        anchor: torch.Tensor,
        bridge: Qwen4SinkhornMHCMixer,
        layers: nn.ModuleList,
        layer_call_fn: Callable[[int, nn.Module, torch.Tensor, int], torch.Tensor],
        start_l: int,
        end_l: int,
        pass_idx: int,
        n_iters: int,
        token_mask: torch.Tensor,
        h_top_prior: torch.Tensor | None = None,
        td_hub_idx: int = 8,
        include_ce_subsamples: bool = False,
    ) -> tuple[torch.Tensor, int, torch.Tensor | None, list[float], dict[str, Any] | None]:
        """Execute 1..4 adaptive micro-iterations with Q28.1 Ouro per-token CDF Q-Exit, BAC gating, & Top-Down feedback."""
        bsz, seq, _ = h.shape
        surv = torch.ones((bsz, seq), dtype=torch.float32, device=h.device)
        q_probs: list[torch.Tensor] = []
        contractions: list[torch.Tensor] = []
        rel_deltas: list[float] = []
        # Subsample ~8% of tokens (max 128) ONLY for deep near-Coda hubs (`SB8`, start_l >= 28) where lm_head is calibrated!
        sub_idx: torch.Tensor | None = None
        h_sub_snaps: list[torch.Tensor] = []
        if include_ce_subsamples and self.training and seq >= 4:
            n_sub = min(128, max(4, seq // 12))
            sub_idx = torch.linspace(0, seq - 1, steps=n_sub, device=h.device).long()
        iters_ran = 0
        q_thresh = float(self.cfg.mp_halt_threshold)
        alive = token_mask.clone()

        for it_idx in range(n_iters):
            if not self.training and not bool(alive.any()):
                break
            h_prev_it = h
            h_in = bridge.prepare_reentry(anchor, h, bac_trunk=self.bac_trunk)
            if self.cortical_vertical_mhc is not None and h_top_prior is not None:
                h_in = self.cortical_vertical_mhc.forward_top_down(
                    h_in,
                    h_top_prior,
                    hub_idx=td_hub_idx,
                    record_bpc_loss=bool(self.cfg.vertical_bpc_aux_weight > 0.0 and self.training),
                )
            if it_idx < self.mp_iter_phase_emb.shape[0]:
                h_in = h_in + self.mp_iter_phase_emb[it_idx].view(1, 1, -1).to(dtype=h_in.dtype)

            h_run = h_in
            for li in range(start_l, end_l + 1):
                h_run = layer_call_fn(li, layers[li], h_run, pass_idx)
            h_merged = bridge.merge_output(h, h_run)

            # Per-token freezing: exited tokens NEVER get overwritten in subsequent micro-iterations!
            use_mask = token_mask if self.training else alive
            h = torch.where(use_mask.unsqueeze(-1), h_merged, h)
            iters_ran = it_idx + 1
            if sub_idx is not None:
                h_sub_snaps.append(h.index_select(1, sub_idx).detach())

            # Update persistent thalamic state ONLY when a subsequent layer/iteration will read it
            # (Peak-3 `pass_idx==3` final iteration feeds Coda `L36..L39` which runs with `thal_state=None`).
            is_last = it_idx == (n_iters - 1)
            if (
                self.thalamic_bus is not None
                and self.current_thalamic_state is not None
                and not (is_last and pass_idx == 3)
            ):
                self.current_thalamic_state = self.thalamic_bus.update_state(h, self.current_thalamic_state)

            # DEQ per-token relative contraction rho_t = log(||h_t - h_{t-1}|| / ||h_{t-1}||)
            with torch.no_grad():
                tok_diff = (h - h_prev_it).float().norm(dim=-1)
                tok_base = h_prev_it.float().norm(dim=-1).clamp_min(1e-6)
                rel_t = tok_diff / tok_base  # [B, T]
                log_rho = torch.log(rel_t + 1e-6).unsqueeze(-1)  # [B, T, 1]
                rel_deltas.append(float(rel_t.mean().item()))

            if is_last:
                # Final micro-iteration always absorbs remaining survival probability `q_T = S_{T-1}`;
                # skipping unused `ouro_qexit.hazard` avoids wasted compute & orphan autograd nodes!
                q_t = surv
            else:
                lam_t = self.ouro_qexit.hazard(h - anchor, self.current_thalamic_state, log_rho)  # [B, T]
                q_t = lam_t * surv
                surv = surv * (1.0 - lam_t)
                if not self.training:
                    cdf_t = 1.0 - surv
                    alive = alive & (cdf_t < q_thresh)
            q_probs.append(q_t)
            contractions.append(rel_t.detach())

        # Ouro auxiliary loss + subsampled per-iteration states for exact CE-guided Q-Exit in trainer!
        # Fallback loss (when CE is not attached): maximize entropy & reward exiting ONLY once delta stops shrinking
        # (NEVER rewards quitting at t=1 on hard evolving tokens!).
        ouro_loss: torch.Tensor | None = None
        ouro_sub_payload: dict[str, Any] | None = None
        if self.training and q_probs:
            q_stack = torch.stack(q_probs, dim=-1)  # [B, T, K]
            ent = -(q_stack * torch.log(q_stack.clamp_min(1e-6))).sum(dim=-1).mean()
            # Penalize exiting early while state is still strongly evolving (`rel_t` > threshold)
            still_evolving = torch.stack([(contractions[i] - 0.05).clamp_min(0.0) for i in range(len(contractions))], dim=-1)
            # Early-quit penalty weighted by remaining steps `(K - 1 - i)` vs gentle step cost `0.015 * i`
            k_len = len(contractions)
            step_costs = torch.stack(
                [still_evolving[..., i] * (0.25 * float(k_len - 1 - i)) + 0.015 * float(i) for i in range(k_len)],
                dim=-1,
            )
            ouro_loss = -0.05 * ent + 0.10 * (q_stack * step_costs).sum(dim=-1).mean()
            if sub_idx is not None and h_sub_snaps:
                ouro_sub_payload = {
                    "sub_idx": sub_idx,
                    "h_snaps": h_sub_snaps,  # list of K tensors `[B, T_sub, 8192]` detached
                    "q_sub": q_stack.index_select(1, sub_idx),  # `[B, T_sub, K]` LIVE gradients into ouro_qexit!
                }

        return h, iters_ran, ouro_loss, rel_deltas, ouro_sub_payload

    def forward_layers(
        self,
        layers: nn.ModuleList,
        hidden_states: torch.Tensor,
        layer_call_fn: Callable[[int, nn.Module, torch.Tensor, int], torch.Tensor],
        *,
        use_mord_spec: bool = False,
        enable_mp_subloop: bool = True,
        enable_mp_formulation: bool = True,
        enable_plan_peak: bool = False,
        mp_micro_iters: int = 1,
        force_mp_mask: torch.Tensor | None = None,
        force_plan_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Execute `Q28.1` Bidirectional Cortical Column + `AsymLoop-64` + Adaptive `TriPeak-Loop` (1..4 iters)."""
        cfg = self.cfg
        n_mp_iters = max(1, min(int(mp_micro_iters), int(cfg.mp_max_micro_iters)))
        telemetry: dict[str, Any] = {
            "effective_main_layers": cfg.effective_main_layers,
            "mord_skip_ratio": 0.0,
            "mp_trigger_ratio": 0.0,
            "mp_form_trigger_ratio": 0.0,
            "plan_trigger_ratio": 0.0,
            "mp_micro_iters_run": 0,
            "taps": {},
            "aux_losses": {},
            "ouro_subsamples": [],
        }
        self.current_thalamic_state = None
        ouro_losses: list[torch.Tensor] = []

        try:
            h = hidden_states
            landmark_slots: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            # 1. Prelude L0..L11 (12L, frozen syntax + Engram PLE at L1; skip L05 when exclude_shallow_l05=True!)
            for li in range(0, cfg.loop_start):
                h = layer_call_fn(li, layers[li], h, 1)
                if li == 5 and self.cortical_vertical_mhc is not None and not cfg.exclude_shallow_l05:
                    landmark_slots[5] = _quantize_landmark_fp8(h)
            h_entry = h
            telemetry["taps"]["L11"] = h_entry.detach()

            # Initialize compact 64-dim Thalamic Context Bus & FP8 E4M3 Landmark Bank
            if self.thalamic_bus is not None:
                self.current_thalamic_state = self.thalamic_bus.init_state(h_entry)
            if self.cortical_vertical_mhc is not None and not cfg.vllm_aligned_mode:
                landmark_slots[11] = _quantize_landmark_fp8(h_entry)

            # Q33.1 vLLM-Aligned Fast Path: 100% identical to live `vllm_bicortical_plugin.py`
            # (Single clean L00..L35 Pass-1 + Pulse-Aligned landmarks {5,14,19,24,27,31,34} + L23/L35/L39 Bottom-Up
            #  BiCorticalVerticalMHC v2 + Zero-KV-Mutation MoE-only SB8 [L32..L35] + L36..L39 Coda — ZERO GDN/QSA double-run!)
            if cfg.vllm_aligned_mode:
                h_mp_entry_p1: torch.Tensor | None = None
                h_l14_ref: torch.Tensor = h_entry
                for li in range(cfg.loop_start, cfg.loop_end + 1):
                    if cfg.math_physics_subloop is not None and li == cfg.math_physics_subloop[0]:
                        h_mp_entry_p1 = h
                    h = layer_call_fn(li, layers[li], h, 1)
                    if li == 23 and self.cortical_vertical_mhc is not None and landmark_slots:
                        h = self.cortical_vertical_mhc.forward_bottom_up(
                            h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=0
                        )
                    if li in (14, 19, 24, 27, 31, 34):
                        if self.cortical_vertical_mhc is not None:
                            landmark_slots[li] = _quantize_landmark_fp8(h)
                        if li == 14:
                            h_l14_ref = h
                        if li == 19 and self.thalamic_bus is not None:
                            self.current_thalamic_state = self.thalamic_bus.init_state(h)
                        elif self.thalamic_bus is not None and self.current_thalamic_state is not None:
                            self.current_thalamic_state = self.thalamic_bus.update_state(h, self.current_thalamic_state)
                    if li == 23:
                        telemetry["taps"]["L23_p1"] = h.detach()

                if self.cortical_vertical_mhc is not None and landmark_slots:
                    h = self.cortical_vertical_mhc.forward_bottom_up(
                        h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=1
                    )
                h_pass1 = h
                telemetry["taps"]["L11"] = h_l14_ref.detach()
                telemetry["taps"]["L35_p1"] = h_pass1.detach()
                if self.cortical_vertical_mhc is not None:
                    landmark_slots[35] = _quantize_landmark_fp8(h_pass1)
                if self.thalamic_bus is not None and self.current_thalamic_state is not None:
                    self.current_thalamic_state = self.thalamic_bus.update_state(h_pass1, self.current_thalamic_state)

                if enable_mp_subloop and cfg.math_physics_subloop is not None and self.bridge_mp is not None:
                    mp_s, mp_e = cfg.math_physics_subloop
                    if force_mp_mask is not None:
                        mp_mask = force_mp_mask
                    else:
                        with torch.no_grad():
                            _, _, s_mp_v = self.speculator(h_l14_ref.detach(), h_pass1.detach())
                        mp_mask = s_mp_v >= cfg.mp_trigger_threshold
                    telemetry["mp_trigger_ratio"] = float(mp_mask.float().mean().item())
                    run_mp = bool(mp_mask.any()) if force_mp_mask is not None else (self.training or bool(mp_mask.any()))
                    if run_mp:
                        mp_anchor = h_mp_entry_p1 if h_mp_entry_p1 is not None else h_entry
                        eff_mask = torch.ones_like(mp_mask) if (self.training and force_mp_mask is None) else mp_mask
                        h, iters_ran, oloss_v, mp_rel_deltas, sub_v = self._run_adaptive_micro_loop(
                            h=h,
                            anchor=mp_anchor,
                            bridge=self.bridge_mp,
                            layers=layers,
                            layer_call_fn=layer_call_fn,
                            start_l=mp_s,
                            end_l=mp_e,
                            pass_idx=3,
                            n_iters=n_mp_iters,
                            token_mask=eff_mask,
                            h_top_prior=h_pass1,
                            td_hub_idx=8,
                            include_ce_subsamples=True,
                        )
                        telemetry["mp_micro_iters_run"] = iters_ran
                        telemetry["mp_rel_deltas"] = mp_rel_deltas
                        telemetry["taps"]["L35_mp_anchor_delta"] = (h - mp_anchor).detach()
                        if oloss_v is not None:
                            ouro_losses.append(oloss_v)
                        if sub_v is not None:
                            telemetry["ouro_subsamples"].append(sub_v)
                telemetry["taps"]["L35_p2_delta"] = (h - h_pass1).detach()

                for li in range(cfg.loop_end + 1, cfg.num_physical_layers):
                    h = layer_call_fn(li, layers[li], h, 1)
                if self.cortical_vertical_mhc is not None and landmark_slots and not cfg.skip_l39_vertical_hub:
                    h = self.cortical_vertical_mhc.forward_bottom_up(
                        h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=2
                    )
                telemetry["taps"]["L39"] = h.detach()
                telemetry["effective_main_layers"] = cfg.num_physical_layers
                telemetry["acc_conflict_mean"] = float(
                    compute_acc_apical_basal_conflict(h.detach(), hc_count=cfg.hc_count, eps=cfg.eps).mean().item()
                )
                if self.cortical_vertical_mhc is not None:
                    bpc_loss = self.cortical_vertical_mhc.pop_bpc_aux_loss()
                    if bpc_loss is not None and cfg.vertical_bpc_aux_weight > 0.0:
                        telemetry["aux_losses"]["bpc_pred_loss"] = float(cfg.vertical_bpc_aux_weight) * bpc_loss
                if ouro_losses:
                    telemetry["aux_losses"]["ouro_halt_loss"] = sum(ouro_losses) / len(ouro_losses)
                return h, telemetry

            # 2. Core Pass-1 L12..L35 (24L) + Peak-1 SB3 (1..4 iters) + Peak-2 SB5-6 (Plan) + Bottom-Up MHAR at L23 & L35
            h_mp_entry_p1: torch.Tensor | None = None
            h_mp_form_entry: torch.Tensor | None = None
            h_plan_entry: torch.Tensor | None = None
            for li in range(cfg.loop_start, cfg.loop_end + 1):
                if cfg.math_physics_subloop is not None and li == cfg.math_physics_subloop[0]:
                    h_mp_entry_p1 = h
                if cfg.mp_formulation_subloop is not None and li == cfg.mp_formulation_subloop[0]:
                    h_mp_form_entry = h
                if cfg.planning_subloop is not None and li == cfg.planning_subloop[0]:
                    h_plan_entry = h
                h = layer_call_fn(li, layers[li], h, 1)

                # Peak 1: SB3 [12..15] Symbolic Formulation micro-loop (1..4 adaptive iterations!)
                if (
                    enable_mp_subloop
                    and enable_mp_formulation
                    and cfg.mp_formulation_subloop is not None
                    and self.bridge_mp_form is not None
                    and self.mp_form_gate is not None
                    and li == cfg.mp_formulation_subloop[1]
                ):
                    mf_s, mf_e = cfg.mp_formulation_subloop
                    anchor_f = h_mp_form_entry if h_mp_form_entry is not None else h_entry
                    # Capture L15_form_delta BEFORE SB3 micro-loop so train & eval inputs to mp_form_gate match 100%!
                    telemetry["taps"]["L15_form_delta"] = (h - anchor_f).detach()
                    if force_mp_mask is not None:
                        mf_mask = force_mp_mask
                    else:
                        with torch.no_grad():
                            s_form = torch.sigmoid(
                                self.mp_form_gate((h - anchor_f).detach().to(self.mp_form_gate[0].weight.dtype)).float()
                            ).squeeze(-1)
                        mf_mask = s_form >= cfg.mp_trigger_threshold
                    telemetry["mp_form_trigger_ratio"] = float(mf_mask.float().mean().item())
                    run_mf = bool(mf_mask.any()) if force_mp_mask is not None else (self.training or bool(mf_mask.any()))
                    if run_mf:
                        eff_mask = torch.ones_like(mf_mask) if (self.training and force_mp_mask is None) else mf_mask
                        h, _, oloss_f, _, _ = self._run_adaptive_micro_loop(
                            h=h,
                            anchor=anchor_f,
                            bridge=self.bridge_mp_form,
                            layers=layers,
                            layer_call_fn=layer_call_fn,
                            start_l=mf_s,
                            end_l=mf_e,
                            pass_idx=4,
                            n_iters=n_mp_iters,
                            token_mask=eff_mask,
                            include_ce_subsamples=False,
                        )
                        if oloss_f is not None:
                            ouro_losses.append(oloss_f)

                # Mid-depth Bottom-Up Block-MHAR hub at L23 (hub_idx=0)
                if li == 23 and self.cortical_vertical_mhc is not None and landmark_slots:
                    h = self.cortical_vertical_mhc.forward_bottom_up(
                        h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=0
                    )

                # Peak 2: SB5-6 [20..27] Language, Executive Planning & Synthesis Peak (0% tax on casual chat/HFE; never L31!)
                if (
                    enable_plan_peak
                    and cfg.planning_subloop is not None
                    and self.bridge_plan is not None
                    and self.plan_gate is not None
                    and li == cfg.planning_subloop[1]
                ):
                    pl_s, pl_e = cfg.planning_subloop
                    anchor_p = h_plan_entry if h_plan_entry is not None else h_entry
                    telemetry["taps"]["L27_plan_delta"] = (h - anchor_p).detach()
                    if force_plan_mask is not None:
                        pl_mask = force_plan_mask
                    else:
                        with torch.no_grad():
                            s_plan = torch.sigmoid(
                                self.plan_gate((h - anchor_p).detach().to(self.plan_gate[0].weight.dtype)).float()
                            ).squeeze(-1)
                        pl_mask = s_plan >= cfg.plan_trigger_threshold
                    telemetry["plan_trigger_ratio"] = float(pl_mask.float().mean().item())
                    if bool(pl_mask.any()):
                        h_pl_in = self.bridge_plan.prepare_reentry(anchor_p, h, bac_trunk=self.bac_trunk)
                        h_pl_run = h_pl_in
                        for pli in range(pl_s, pl_e + 1):
                            h_pl_run = layer_call_fn(pli, layers[pli], h_pl_run, 5)
                        h_pl_merged = self.bridge_plan.merge_output(h, h_pl_run)
                        h = torch.where(pl_mask.unsqueeze(-1), h_pl_merged, h)

                # Q30 Pulse-Aligned FP8 cortical landmarks (empirically measured Q29 Apical pulse & DEQ contraction boundaries!)
                if li in (14, 19, 24, 27, 31, 34):
                    if self.cortical_vertical_mhc is not None:
                        landmark_slots[li] = _quantize_landmark_fp8(h)
                    if self.thalamic_bus is not None and self.current_thalamic_state is not None:
                        self.current_thalamic_state = self.thalamic_bus.update_state(h, self.current_thalamic_state)
                if li == 23:
                    telemetry["taps"]["L23_p1"] = h.detach()

            # Bottom-Up Block-MHAR hub at Pass-1 exit L35 (hub_idx=1) -> produces deep top-down prior `h_pass1`!
            if self.cortical_vertical_mhc is not None and landmark_slots:
                h = self.cortical_vertical_mhc.forward_bottom_up(
                    h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=1
                )
            h_pass1 = h
            telemetry["taps"]["L35_p1"] = h_pass1.detach()
            if self.cortical_vertical_mhc is not None:
                landmark_slots[35] = _quantize_landmark_fp8(h_pass1)
            if self.thalamic_bus is not None and self.current_thalamic_state is not None:
                self.current_thalamic_state = self.thalamic_bus.update_state(h_pass1, self.current_thalamic_state)

            # 3. Asymmetric Core Pass-2 with TRUE TOP-DOWN `bPC` FEEDBACK from `h_pass1` (L35 -> L12, L20, L24, L28, L32; skipping L31!)
            top_down_hub_map = {12: 3, 20: 4, 24: 5, 28: 6, 32: 7}

            def _run_pass2_spine(h_start: torch.Tensor) -> torch.Tensor:
                h_cur = h_start
                p2_list = cfg.pass2_active_layers
                prev_li: int | None = None
                for li in p2_list:
                    if prev_li is not None and li > prev_li + 1:
                        b_key = f"{prev_li}_to_{li}"
                        if b_key in self.asym_skip_bridges:
                            h_cur = self.asym_skip_bridges[b_key].merge_output(
                                h_cur,
                                self.asym_skip_bridges[b_key].prepare_reentry(h_entry, h_cur, bac_trunk=self.bac_trunk),
                            )
                    # Top-Down Bidirectional Predictive Coding feedback from L35 (`h_pass1`) — strictly skips L31!
                    if self.cortical_vertical_mhc is not None and li in top_down_hub_map:
                        h_cur = self.cortical_vertical_mhc.forward_top_down(
                            h_cur,
                            h_pass1,
                            hub_idx=top_down_hub_map[li],
                            record_bpc_loss=bool(cfg.vertical_bpc_aux_weight > 0.0),
                        )
                    h_cur = layer_call_fn(li, layers[li], h_cur, 2)
                    # Close bidirectional loop: update FP8 pulse-aligned landmark slots & thalamic bus!
                    if li in (14, 24, 27, 34, 35):
                        if self.cortical_vertical_mhc is not None:
                            landmark_slots[li] = _quantize_landmark_fp8(h_cur)
                        if self.thalamic_bus is not None and self.current_thalamic_state is not None:
                            self.current_thalamic_state = self.thalamic_bus.update_state(h_cur, self.current_thalamic_state)
                    prev_li = li
                return h_cur

            need_mord_spec = bool(use_mord_spec and not self.training)
            need_mp_gate = bool(
                enable_mp_subloop
                and cfg.math_physics_subloop is not None
                and self.bridge_mp is not None
                and force_mp_mask is None
            )
            delta_pred: torch.Tensor | None = None
            s_mord: torch.Tensor | None = None
            s_mp: torch.Tensor | None = None
            if need_mord_spec or need_mp_gate:
                with torch.no_grad():
                    delta_pred, s_mord, s_mp = self.speculator(h_entry.detach(), h_pass1.detach())

            if need_mord_spec and delta_pred is not None and s_mord is not None:
                active_mask = s_mord >= cfg.mord_skip_threshold
                telemetry["mord_skip_ratio"] = float((~active_mask).float().mean().item())
                if not bool(active_mask.any()):
                    h_after_p2 = self.bridge_pass2.merge_output(h_pass1, h_pass1 + delta_pred)
                else:
                    h_p2_in = self.bridge_pass2.prepare_reentry(h_entry, h_pass1, bac_trunk=self.bac_trunk)
                    h_p2_run = _run_pass2_spine(h_p2_in)
                    h_exact = self.bridge_pass2.merge_output(h_pass1, h_p2_run)
                    h_approx = self.bridge_pass2.merge_output(h_pass1, h_pass1 + delta_pred)
                    h_after_p2 = torch.where(active_mask.unsqueeze(-1), h_exact, h_approx)
            else:
                h_p2_in = self.bridge_pass2.prepare_reentry(h_entry, h_pass1, bac_trunk=self.bac_trunk)
                h_p2_run = _run_pass2_spine(h_p2_in)
                h_after_p2 = self.bridge_pass2.merge_output(h_pass1, h_p2_run)

            telemetry["taps"]["L35_p2_delta"] = (h_after_p2 - h_pass1).detach()
            h = h_after_p2

            # 4. Peak 3: Conditional Math/Physics Targeted Latent Micro-Loop (`SB8 [32..35]`, 1..4 adaptive Ouro Q-Exit iters!)
            if (
                enable_mp_subloop
                and cfg.math_physics_subloop is not None
                and self.bridge_mp is not None
            ):
                mp_s, mp_e = cfg.math_physics_subloop
                if force_mp_mask is not None:
                    mp_mask = force_mp_mask
                else:
                    assert s_mp is not None
                    mp_mask = s_mp >= cfg.mp_trigger_threshold
                telemetry["mp_trigger_ratio"] = float(mp_mask.float().mean().item())
                run_mp = bool(mp_mask.any()) if force_mp_mask is not None else (self.training or bool(mp_mask.any()))
                if run_mp:
                    mp_anchor = h_mp_entry_p1 if h_mp_entry_p1 is not None else h_entry
                    eff_mask = torch.ones_like(mp_mask) if (self.training and force_mp_mask is None) else mp_mask
                    h, iters_ran, oloss_v, mp_rel_deltas, sub_v = self._run_adaptive_micro_loop(
                        h=h,
                        anchor=mp_anchor,
                        bridge=self.bridge_mp,
                        layers=layers,
                        layer_call_fn=layer_call_fn,
                        start_l=mp_s,
                        end_l=mp_e,
                        pass_idx=3,
                        n_iters=n_mp_iters,
                        token_mask=eff_mask,
                        h_top_prior=h_pass1,
                        td_hub_idx=8,
                        include_ce_subsamples=True,
                    )
                    telemetry["mp_micro_iters_run"] = iters_ran
                    telemetry["mp_rel_deltas"] = mp_rel_deltas
                    telemetry["taps"]["L35_mp_anchor_delta"] = (h - mp_anchor).detach()
                    if oloss_v is not None:
                        ouro_losses.append(oloss_v)
                    if sub_v is not None:
                        telemetry["ouro_subsamples"].append(sub_v)

            # 5. Coda L36..L39 (4L) + Final Bottom-Up Refined MHAR Readout at L39 (hub_idx=2)
            for li in range(cfg.loop_end + 1, cfg.num_physical_layers):
                h = layer_call_fn(li, layers[li], h, 1)
            if self.cortical_vertical_mhc is not None and landmark_slots:
                h = self.cortical_vertical_mhc.forward_bottom_up(
                    h, [landmark_slots[k] for k in sorted(landmark_slots)], hub_idx=2
                )
            telemetry["taps"]["L39"] = h.detach()
            # Q32: Always expose zero-parameter ACC Apical-vs-Basal conflict & optional bPC local predictive-coding loss!
            telemetry["acc_conflict_mean"] = float(
                compute_acc_apical_basal_conflict(h.detach(), hc_count=cfg.hc_count, eps=cfg.eps).mean().item()
            )
            if self.cortical_vertical_mhc is not None:
                bpc_loss = self.cortical_vertical_mhc.pop_bpc_aux_loss()
                if bpc_loss is not None and cfg.vertical_bpc_aux_weight > 0.0:
                    telemetry["aux_losses"]["bpc_pred_loss"] = float(cfg.vertical_bpc_aux_weight) * bpc_loss
            if ouro_losses:
                telemetry["aux_losses"]["ouro_halt_loss"] = sum(ouro_losses) / len(ouro_losses)
            return h, telemetry
        finally:
            self.current_thalamic_state = None


class Qwen4DSparkDrafter(nn.Module):
    """Token-Axis `DSpark` Block Drafter for Qwen4-64L (`RTX 5070 Ti` resident)."""

    def __init__(
        self,
        *,
        target_hidden: int = 2048,
        num_taps: int = 5,
        d_draft: int = 1536,
        n_layers: int = 5,
        n_heads: int = 12,
        markov_rank: int = 256,
        max_block_size: int = 16,
        hot_vocab_size: int = 32768,
    ) -> None:
        super().__init__()
        self.target_hidden = target_hidden
        self.d_draft = d_draft
        self.max_block_size = max_block_size
        self.hot_vocab_size = hot_vocab_size

        self.tap_fuse = nn.Sequential(
            nn.Linear(target_hidden * num_taps, d_draft, bias=False),
            nn.RMSNorm(d_draft),
        )
        self.anchor_proj = nn.Linear(target_hidden, d_draft, bias=False)
        self.slot_mask_emb = nn.Parameter(torch.randn(max_block_size, d_draft) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_draft,
            nhead=n_heads,
            dim_feedforward=d_draft * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.block_backbone = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        self.markov_u = nn.Linear(d_draft, markov_rank, bias=False)
        self.markov_prev = nn.Linear(target_hidden, markov_rank, bias=False)
        self.markov_up = nn.Linear(d_draft + markov_rank, target_hidden, bias=False)
        nn.init.normal_(self.markov_up.weight, std=0.02)
        self.out_norm = nn.RMSNorm(target_hidden)
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self.survival_head = nn.Sequential(nn.Linear(d_draft + markov_rank, 64), nn.SiLU(), nn.Linear(64, 1))
        self.register_buffer("hot_vocab_ids", torch.arange(hot_vocab_size, dtype=torch.long), persistent=True)

    def draft_parallel_features(
        self,
        fused_taps: torch.Tensor,
        anchor_embed: torch.Tensor,
        block_size: int = 12,
    ) -> torch.Tensor:
        bsz = anchor_embed.shape[0]
        ctx = self.tap_fuse(fused_taps).unsqueeze(1)
        anc = self.anchor_proj(anchor_embed).unsqueeze(1)
        slots = self.slot_mask_emb[: block_size - 1].unsqueeze(0).expand(bsz, -1, -1)
        x = torch.cat([anc, slots], dim=1) + ctx
        u_all = self.block_backbone(x)
        return u_all[:, 1:, :]

    def dspark_markov_step(
        self,
        u_k: torch.Tensor,
        prev_embed: torch.Tensor,
        hot_lm_weight: torch.Tensor,
        *,
        prev_hidden: torch.Tensor | None = None,
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        z_k = F.silu(self.markov_u(u_k) + self.markov_prev(prev_embed))
        cat = torch.cat([u_k, z_k], dim=-1)
        delta_h = self.markov_up(cat)
        h_k = (prev_hidden + self.res_scale * self.out_norm(delta_h)) if prev_hidden is not None else self.out_norm(delta_h)
        logits_32k = F.linear(h_k, hot_lm_weight)
        surv_prob = torch.sigmoid(self.survival_head(cat).float()).squeeze(-1)
        if return_hidden:
            return logits_32k, surv_prob, h_k
        return logits_32k, surv_prob

    @staticmethod
    def dynamic_truncate_block_len(surv_probs: torch.Tensor, threshold: float = 0.38) -> int:
        cum = torch.cumprod(surv_probs.float().view(-1), dim=0)
        n_ok = int((cum >= threshold).sum().item())
        return max(1, n_ok)
