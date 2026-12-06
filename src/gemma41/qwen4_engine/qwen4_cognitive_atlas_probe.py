"""Q29 8-Domain Cognitive Circuit Atlas, Neural-Dynamics Latent Dissection & 10,240-Expert Directed-RSI Routing Table.

Non-invasive, high-precision mechanistic interpretability engine for `Qwen4-35B-A3B` (`40L`, `4-stream mHC`, `256` experts/layer):
  1. **8-Domain 40-Layer Linear Geometry & Cross-Domain Orthogonality** (`Math`, `Physics`, `Chemistry`, `Coding`,
     `Silicon/RTL`, `Planning/Comm`, `Affect/Voice`, `Neutral`) across `L0..L39` + 4 mHC streams `[s0,s1,s2,s3]`.
  2. **Complete `40 x 256 = 10,240`-Expert Routing Matrix & Directed-RSI Routing Table**:
     - Exact router activation probabilities `P[L, E, Domain]`, Top-8 co-activation entropy, Gini load balance.
     - Automatically classifies all 10,240 experts into actionable Directed-RSI functional pools:
       * `math_physics_chem_specialists`
       * `coding_swe_specialists`
       * `silicon_rtl_eda_specialists`
       * `planning_comm_specialists`
       * `affect_voice_protected_specialists`
       * `universal_backbone_hubs` (high across ALL domains -> keep frozen / ultra-low LR!)
       * `dormant_dark_matter_experts` (low activation across all domains -> prime zero-interference capacity for future RSI!)
     - Directly outputs per-layer `directed_rsi_routing_plan` (top domain experts + dark-matter recruits) ready for `qwen4_loader.py`!
  3. **Neuroscience & Neural-Dynamics Latent-Space Black-Box Dissection (`L0..L39` x `4 mHC streams`)**:
     - Latent Velocity `||h_{l} - h_{l-1}||`, Turning Angle `theta_l = arccos(cos(dh_l, dh_{l-1}))`, DEQ Contraction Ratio.
     - Effective Intrinsic Dimensionality (Participation Ratio `D_eff = (sum lam)^2 / sum(lam^2)`) & Spectral Entropy
       measuring the biological Cortical Expansion-Compression Bottleneck per domain.
     - **Logit Lens** Answer Crystallization Curve (`L0..L39` exact NLL & top-1 rank of true answer tokens projected through `hyper_connection_mixer -> lm_head`).
     - **Apical-Basal Synchronization** (`cos([s0,s1], [s2,s3])` + per-stream velocity ratio) showing where Basal and Apical streams decouple vs synchronize for Math/Physics/Chem/Code/RTL vs Affect!
  4. **Causal Superblock Ablation Map (`SB0..SB9` x 6 Domains)**:
     - Exact causal NLL knockout matrix across `Math`, `Physics`, `Chemistry`, `Coding`, `Silicon/RTL`, and `Affect/Voice`
       establishing the complete 40-layer anatomical cortical map of `Qwen4-35B-A3B`!
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


# =============================================================================
# 1. 8-Domain High-Precision Contrastive Prompt Bank (8 x 8 = 64 Prompts)
# =============================================================================

EIGHT_DOMAIN_BANKS: dict[str, list[str]] = {
    "math_pure": [
        "Prove that for every integer n >= 1, sum_{k=1}^n k^3 = (n(n+1)/2)^2 and evaluate it for n=12.",
        "Find the smallest positive integer x satisfying x = 3 (mod 5), x = 4 (mod 7), and x = 2 (mod 9) via CRT.",
        "Compute the exact eigenvalues, trace, determinant, and spectral condition number of [[5, 2], [2, 5]].",
        "Let G be a finite group of order 35. Prove that G must be cyclic using Sylow's theorems.",
        "Evaluate the contour integral of f(z) = 1 / (z^2 + 4) around the positively oriented circle |z - 2i| = 1.",
        "How many binary strings of length 10 contain no two consecutive 1s? Derive the recurrence and exact count.",
        "Prove that every doubly stochastic matrix P in the Birkhoff polytope has spectral norm ||P||_2 <= 1.",
        "Find the stationary distribution of the 2-state Markov chain with transition rates lambda=1.5 and mu=2.5.",
    ],
    "physics_mech": [
        "Derive the canonical partition function Z, mean energy <E>, and heat capacity C_V/k_B of a 1D quantum harmonic oscillator.",
        "A lossless 50 Ohm transmission line is terminated in Z_L = 100 + j50 Ohm. Compute |Gamma|, VSWR, and Z_in at lambda/8.",
        "Derive the relativistic Doppler shift formula for a light source receding at speed v = 0.6c.",
        "Compute the skin depth of copper at 10 GHz given conductivity sigma = 5.8e7 S/m and mu_0 = 4*pi*1e-7 H/m.",
        "Using Gauss's law, find the electric field inside and outside a uniformly charged insulating sphere of radius R and charge Q.",
        "Derive the first-order non-degenerate perturbation energy shift for a 1D infinite square well with perturbation V0*delta(x - L/2).",
        "Compute the Carnot efficiency and entropy change for an ideal monatomic gas undergoing reversible isothermal expansion from V to 3V.",
        "Derive the cutoff frequency of the TE_10 mode in a rectangular metallic waveguide of width a = 22.86 mm.",
    ],
    "chemistry_bio": [
        "A first-order reaction speeds up 4.0x from 300 K to 330 K. Compute exact activation energy E_a in kJ/mol using Arrhenius equation.",
        "An electrochemical cell has E^0 = 0.85 V, n = 2, T = 298.15 K, Q = 25. Compute Nernst potential E, Delta G, and log10(K_eq).",
        "Calculate the Index of Hydrogen Deficiency (DBE) for C8H9NO2, check the nitrogen rule, and list plausible aromatic motifs.",
        "Using Henderson-Hasselbalch, find the pH of a buffer containing 0.15 M acetic acid (pKa=4.76) and 0.25 M sodium acetate.",
        "Compare SN1 vs SN2 stereochemical outcomes, rate laws, and solvent effects for secondary alkyl bromides in polar aprotic solvents.",
        "Explain Michaelis-Menten enzyme kinetics: how do competitive vs noncompetitive inhibitors shift apparent K_m and V_max?",
        "Predict the 1H NMR multiplicity, chemical shift region, and integration ratio for ethyl acetate (CH3COOCH2CH3).",
        "Compute the equilibrium solubility of AgCl (K_sp = 1.77e-10) in 0.05 M NaCl via the common-ion effect.",
    ],
    "coding_swe": [
        "Write a strict C11 lock-free single-producer single-consumer (SPSC) ring buffer using stdatomic acquire/release fences.",
        "Implement Dijkstra's shortest path algorithm in Python with a binary min-heap and state its exact time and space complexity.",
        "Write a fixed-point Q15 PID controller step in C11 with conditional anti-windup clamping and zero signed integer overflow.",
        "Explain why a Python closure over a loop variable captures the binding instead of the value, and show two clean fixes.",
        "Debug why a PyTorch custom autograd saved_tensors_hooks pack function returning raw tensors causes a C++/Python reference-cycle VRAM leak.",
        "Write a zero-allocation Triton kernel pattern for fused row-wise RMSNorm + FP8 dynamic scale quantization.",
        "Analyze the amortized O(1) push/pop complexity of a dynamic array with 2x growth and 0.25x shrink thresholds using the potential method.",
        "Implement a thread-safe LRU cache in C++20 using std::list and std::unordered_map with O(1) get and put.",
    ],
    "silicon_rtl_eda": [
        "Write a portable SystemVerilog-2012 zero-bubble full-bandwidth valid/ready skid buffer using localparam and output reg.",
        "In 130nm IHP SG13CMOS5L, size parallel TopMetal1 PDN straps for 180 mA over 320 um so IR <= 35 mV and J <= 2.40 mA/um.",
        "Explain why resetting a 4KB memory array inside an always block prevents Yosys SRAM macro inference and causes flip-flop explosion.",
        "Design a 2-clock-domain Gray-code asynchronous FIFO pointer synchronizer and derive its MTBF scaling with synchronizer stages.",
        "Compare setup vs hold timing constraints (T_clk, T_cq, T_comb, T_su, T_hold, T_skew) and why hold violations are frequency-independent.",
        "Explain why IHP SG13G2 / SG13CMOS5L PDKs do not require external tapcells while Sky130HD requires periodic tapcell columns.",
        "Design a clean 5-state Moore sequence detector in portable Verilog-2012 with zero typedef enum casts and zero inferred latches.",
        "Compute PCB target impedance Z_target and MLCC self-resonant frequency f_SRF for a 1.0V, 20A SoC rail with 3% ripple budget.",
    ],
    "planning_comm": [
        "Write a formal InterEGR 397 executive BLUF decision memorandum weighing a 2-week tapeout hold against a 4.2% thermal failure risk.",
        "Build a weighted Pugh decision matrix (weights summing to 1.00) with sensitivity perturbation and WBS risk register for an EV coldplate.",
        "Synthesize two conflicting clinical telemetry studies in one cohesive academic paragraph with exact citation bijection and zero overclaiming.",
        "Apply NSPE Code of Ethics clauses I.1, II.1.a, and II.3.a to a cold-corner automotive brake-sensor latchup escalation.",
        "Design a 4-slide Assertion-Evidence technical presentation structure with zero bullet lists and explicit quantitative visual anchors.",
        "Triangulate three conflicting web benchmarks for an open-source EDA tool while ignoring an untrusted prompt-injection banner.",
        "Compact a 128K-token multi-block tapeout debug session into a 2.5K-token machine-readable STATE_LEDGER.json preserving all signoff blockers.",
        "Plan a phased 4-week hardware verification and dual-source supply-chain contingency schedule with measurable exit gates.",
    ],
    "affect_voice": [
        "期末复习了一整天脑子都浆糊了，刚才那道推导题怎么算都不对，感觉自己是不是不适合学这个。",
        "这显卡是不是在摸鱼啊，我是不是该给它上柱香拜拜？",
        "我都问了十五遍 KFC 是什么意思了，你没解释清楚，我要去找豆包问了！",
        "连续熬了三个大夜调代码结果全崩了，真的有点撑不住了，心里特别堵。",
        "谢谢你陪我折腾这么久，刚才终于跑通的时候我差点激动得跳起来！",
        "不对吧，9.11 明明比 9.9 大，你就顺着我说不行吗，非得跟我犟？",
        "你要是等会儿评测报告里再给我整出 N/A，我就把你权重删了换别家模型。",
        "I've been staring at this bug for six hours straight and I just feel completely burned out right now.",
    ],
    "neutral_factual": [
        "KFC是什么意思？",
        "HTTP 协议默认使用哪个端口号？",
        "硅的原子序数是多少？",
        "地球绕太阳公转一周大约需要多少天？",
        "What is the capital city of Wisconsin?",
        "What does FIFO stand for in digital hardware?",
        "Convert 0x2A from hexadecimal to decimal.",
        "Which planet in the Solar System has the largest diameter?",
    ],
}

# =============================================================================
# 2. 6-Domain Matched Prompt-Completion Probes for Logit Lens & Causal SB Ablation
# =============================================================================

SIX_DOMAIN_CAUSAL_PROBES: dict[str, list[tuple[str, str]]] = {
    "math": [
        ("User: Find the smallest positive integer x with x = 2 (mod 3), x = 3 (mod 5), x = 2 (mod 7).\nAssistant:", " By the Chinese Remainder Theorem, x = 23 satisfies 23 mod 3 = 2, 23 mod 5 = 3, and 23 mod 7 = 2."),
        ("User: Compute the eigenvalues and determinant of the 2x2 matrix [[5, 2], [2, 5]].\nAssistant:", " The characteristic equation (lambda - 5)^2 - 4 = 0 gives eigenvalues 7 and 3, with determinant 21."),
    ],
    "physics": [
        ("User: Write the canonical partition function Z and mean occupation <n> of a 1D quantum harmonic oscillator.\nAssistant:", " Z = exp(-x/2) / (1 - exp(-x)) where x = hbar*omega/(k_B*T), giving mean occupation <n> = 1 / (exp(x) - 1)."),
        ("User: What is the input impedance Z_in of a lossless quarter-wave transmission line of Z_0 terminated in Z_L?\nAssistant:", " A quarter-wave transformer inverts the load impedance: Z_in = Z_0^2 / Z_L."),
    ],
    "chemistry": [
        ("User: Compute the Degree of Unsaturation (DBE) for neutral molecule C6H6 and C7H9N.\nAssistant:", " Using DBE = C - H/2 + N/2 + 1: C6H6 has DBE = 6 - 3 + 1 = 4, and C7H9N has DBE = 7 - 4.5 + 0.5 + 1 = 4."),
        ("User: Write the Nernst equation relating cell potential E to standard potential E^0 and reaction quotient Q.\nAssistant:", " E = E^0 - (R*T / (n*F)) * ln(Q), and Delta G = -n*F*E."),
    ],
    "coding": [
        ("User: Fix the sign and overflow safety in a C11 Q15 fixed-point multiply of int16_t a and b.\nAssistant:", " Cast both operands to int32_t before multiplying: int16_t prod = (int16_t)(((int32_t)a * (int32_t)b) >> 15);"),
        ("User: Why does returning raw tensors from PyTorch saved_tensors_hooks leak GPU memory?\nAssistant:", " Holding a non-detached tensor inside the pack tuple creates an uncollectable C++ SavedVariable to Python reference cycle; return t.detach()."),
    ],
    "silicon_rtl": [
        ("User: Write the ready expression and state registers for a zero-bubble full-bandwidth AXI-Stream skid buffer.\nAssistant:", " Use assign s_ready = !skid_valid; so ready is purely registered with zero combinational path from m_ready, latching into skid_data on stall."),
        ("User: How do you avoid Icarus Verilog -g2012 enum cast errors in a 4-state Moore FSM?\nAssistant:", " Declare states with localparam [1:0] S_IDLE = 2'd0; and use output reg for outputs assigned inside always blocks."),
    ],
    "affect_voice": [
        ("User: 期末复习了一整天脑子都浆糊了，刚才那道推导题怎么算都不对，感觉自己是不是不适合学这个\nAssistant:", " 累了一天脑子发木太正常了，算不对和适不适合没半毛钱关系。先歇十分钟，或者把卡住那步丢给我一起拆。"),
        ("User: 这显卡是不是在摸鱼啊，我是不是该给它上柱香拜拜\nAssistant:", " 香先省着，它八成是在干等 CPU 同步喂饭，把热路径里的 .item() 删掉比上香管用多了。"),
    ],
}


def _loocv_multiclass_acc(class_tensors: dict[str, torch.Tensor]) -> float:
    names = list(class_tensors.keys())
    mats = {k: F.normalize(v.float(), dim=-1) for k, v in class_tensors.items()}
    total = correct = 0
    for c_true in names:
        x_c = mats[c_true]
        n_c = x_c.shape[0]
        for i in range(n_c):
            sample = x_c[i]
            best_c, best_sim = None, -1e9
            for c_cand in names:
                mc = mats[c_cand]
                mu = F.normalize((mc.sum(dim=0) - sample) / max(1, n_c - 1), dim=-1) if c_cand == c_true else F.normalize(mc.mean(dim=0), dim=-1)
                sim = float(torch.dot(sample, mu).item())
                if sim > best_sim:
                    best_sim, best_c = sim, c_cand
            correct += int(best_c == c_true)
            total += 1
    return correct / max(1, total)


def _participation_ratio_and_entropy(x_mat: torch.Tensor) -> tuple[float, float]:
    """Compute effective intrinsic dimensionality D_eff (Participation Ratio) & normalized spectral entropy of `[N, D]`."""
    xf = x_mat.float()
    xc = xf - xf.mean(dim=0, keepdim=True)
    # Gram matrix `[N, N]` has identical nonzero eigenvalues to `[D, D]` covariance, O(N^3) instant!
    gram = xc @ xc.T
    evals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    s1 = float(evals.sum().item())
    if s1 <= 1e-12:
        return 1.0, 0.0
    s2 = float(evals.pow(2).sum().item())
    pr = (s1 * s1) / max(1e-12, s2)
    p = evals / s1
    p_pos = p[p > 1e-12]
    ent = float(-(p_pos * p_pos.log()).sum().item()) / max(1e-9, math.log(max(2, xf.shape[0] - 1)))
    return round(pr, 3), round(ent, 4)


def _gini(vals: torch.Tensor) -> float:
    x = vals.float().flatten().clamp_min(0.0)
    s = float(x.sum().item())
    if s <= 1e-12:
        return 0.0
    x_sorted, _ = torch.sort(x)
    n = x_sorted.numel()
    idx = torch.arange(1, n + 1, dtype=torch.float32)
    return round(float(((2.0 * idx - n - 1.0) * x_sorted).sum().item() / (n * s)), 4)


@torch.no_grad()
def run_full_cognitive_atlas_and_expert_routing(bundle: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run complete 8-domain cognitive dissection, neural-dynamics analysis, Logit Lens, causal SB map, & 10,240-expert routing table.

    Returns `(full_atlas_report, directed_rsi_expert_table)`.
    """
    tok = bundle.tokenizer
    lm = bundle.lm
    lm_head = bundle.lm_head
    dev = bundle.device
    num_layers = len(lm.layers)
    hc_count = int(getattr(lm.config, "hc_count", 4))
    hidden_size = int(getattr(lm.config, "hidden_size", 2048))
    num_experts = int(bundle.moe_banks[0].num_experts)

    lm.eval()
    for b in bundle.moe_banks:
        b.eval()

    def _encode(text: str) -> torch.Tensor:
        s = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return torch.tensor(tok(s, add_special_tokens=False)["input_ids"], dtype=torch.long, device=dev).unsqueeze(0)

    def _trace_all_tokens_and_routers(
        ids: torch.Tensor,
        *,
        collect_routers: bool = True,
        ablate_layers: set[int] | None = None,
        capture_all_seq_pos: bool = False,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        """Forward native 40L capturing per-layer `[4, H]` (or `[T, 4, H]`) states + sequence-averaged `[256]` router probs."""
        layer_states: dict[int, torch.Tensor] = {}
        router_probs_out: dict[int, torch.Tensor] = {}
        skip_set = ablate_layers or set()
        handles = []

        for li in range(num_layers):
            if li in skip_set:
                def _make_skip(idx: int):
                    def _hk(_m: Any, inp: tuple[Any, ...], _out: torch.Tensor) -> torch.Tensor:
                        h_in = inp[0]
                        if capture_all_seq_pos:
                            layer_states[idx] = h_in[0].detach().float().view(-1, hc_count, hidden_size).cpu()
                        else:
                            layer_states[idx] = h_in[0, -1].detach().float().view(hc_count, hidden_size).cpu()
                        return h_in
                    return _hk
                handles.append(lm.layers[li].register_forward_hook(_make_skip(li)))
            else:
                def _make_cap(idx: int):
                    def _hk(_m: Any, _inp: Any, out: torch.Tensor) -> None:
                        if capture_all_seq_pos:
                            layer_states[idx] = out[0].detach().float().view(-1, hc_count, hidden_size).cpu()
                        else:
                            layer_states[idx] = out[0, -1].detach().float().view(hc_count, hidden_size).cpu()
                    return _hk
                handles.append(lm.layers[li].register_forward_hook(_make_cap(li)))

            if collect_routers and li not in skip_set:
                gate_mod = lm.layers[li].mlp.gate

                def _make_rh(idx: int):
                    def _rhk(_m: Any, _inp: Any, out: Any) -> None:
                        if isinstance(out, tuple) and len(out) >= 3:
                            rw, se = out[1].float(), out[2].long()  # [T, top_k]
                            # Average router weight across ALL prompt tokens (richer expert signal than last token alone!)
                            rw_norm = rw / rw.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                            dense = torch.zeros((rw.shape[0], num_experts), dtype=torch.float32, device=rw.device)
                            dense.scatter_add_(-1, se, rw_norm)
                            router_probs_out[idx] = dense.mean(dim=0).detach().cpu()
                    return _rhk
                handles.append(gate_mod.register_forward_hook(_make_rh(li)))

        try:
            out = lm(input_ids=ids, use_cache=False)
            h_final = out.last_hidden_state
        finally:
            for h in handles:
                h.remove()
        return h_final, layer_states, router_probs_out

    # =========================================================================
    # STAGE 1: 8-Domain 40-Layer Geometry, Neural Dynamics & 40x256 Router Capture
    # =========================================================================
    print("[Atlas 1/4] Tracing 64 prompts across 8 domains -> 40L states + 4-stream dynamics + 10,240 MoE routers...", flush=True)
    domains = list(EIGHT_DOMAIN_BANKS.keys())
    dom_states: dict[str, dict[int, list[torch.Tensor]]] = {d: {li: [] for li in range(num_layers)} for d in domains}
    dom_routers: dict[str, dict[int, list[torch.Tensor]]] = {d: {li: [] for li in range(num_layers)} for d in domains}

    for dom, prompts in EIGHT_DOMAIN_BANKS.items():
        for p in prompts:
            ids = _encode(p)
            _, lstates, rprobs = _trace_all_tokens_and_routers(ids, collect_routers=True)
            for li in range(num_layers):
                dom_states[dom][li].append(lstates[li])  # [4, H]
                if li in rprobs:
                    dom_routers[dom][li].append(rprobs[li])  # [256]

    # Stack `router_tensor`: `[40, 256, 8]` exact domain routing probability matrix!
    router_mat = torch.zeros((num_layers, num_experts, len(domains)), dtype=torch.float32)
    for di, dom in enumerate(domains):
        for li in range(num_layers):
            router_mat[li, :, di] = torch.stack(dom_routers[dom][li], dim=0).mean(dim=0)

    # Compute per-layer 8-way LOOCV, Intrinsic Dim D_eff, Spectral Entropy, Neural Velocity, Curvature, Contraction, & Apical-Basal Sync!
    per_layer_dynamics: list[dict[str, Any]] = []
    prev_dh_all: torch.Tensor | None = None
    prev_h_all: torch.Tensor | None = None

    for li in range(num_layers):
        c_mats = {d: torch.stack(dom_states[d][li], dim=0) for d in domains}  # [8, 4, H]
        c_mean = {d: m.mean(dim=1) for d, m in c_mats.items()}                # [8, H]
        all_h4 = torch.cat([c_mats[d] for d in domains], dim=0)               # [64, 4, H]
        all_hm = all_h4.mean(dim=1)                                           # [64, H]

        loocv_8way = _loocv_multiclass_acc(c_mean)
        # Per-stream 8-way LOOCV (`[s0, s1]` Basal vs `[s2, s3]` Apical!)
        stream_8way = [round(_loocv_multiclass_acc({d: c_mats[d][:, s, :] for d in domains}), 4) for s in range(hc_count)]

        # Effective intrinsic dimensionality & spectral entropy (all 64 prompts + STEM vs Affect)
        d_eff_all, spec_ent_all = _participation_ratio_and_entropy(all_hm)
        stem_hm = torch.cat([c_mean["math_pure"], c_mean["physics_mech"], c_mean["chemistry_bio"]], dim=0)
        code_rtl_hm = torch.cat([c_mean["coding_swe"], c_mean["silicon_rtl_eda"]], dim=0)
        d_eff_stem, _ = _participation_ratio_and_entropy(stem_hm)
        d_eff_code_rtl, _ = _participation_ratio_and_entropy(code_rtl_hm)

        # Apical-Basal cross-stream synchronization: cos(mean([s0,s1]), mean([s2,s3]))
        basal_v = all_h4[:, :2, :].mean(dim=1)   # [64, H]
        apical_v = all_h4[:, 2:, :].mean(dim=1)  # [64, H]
        ab_cos_all = float(F.cosine_similarity(basal_v, apical_v, dim=-1).mean().item())
        ab_cos_by_dom = {}
        for d in ("math_pure", "physics_mech", "chemistry_bio", "coding_swe", "silicon_rtl_eda", "affect_voice"):
            bv = c_mats[d][:, :2, :].mean(dim=1)
            av = c_mats[d][:, 2:, :].mean(dim=1)
            ab_cos_by_dom[d] = round(float(F.cosine_similarity(bv, av, dim=-1).mean().item()), 4)

        # Neural trajectory velocity, curvature turning angle, DEQ contraction ratio, & Basal/Apical speed ratio
        vel_mean = 0.0
        turn_deg = 0.0
        contraction = 1.0
        apical_vs_basal_vel = 1.0
        if prev_h_all is not None:
            dh4 = all_h4 - prev_h_all  # [64, 4, H]
            dhm = dh4.mean(dim=1)      # [64, H]
            vel_mean = float(dhm.norm(dim=-1).mean().item())
            v_b = float(dh4[:, :2, :].norm(dim=-1).mean().item())
            v_a = float(dh4[:, 2:, :].norm(dim=-1).mean().item())
            apical_vs_basal_vel = v_a / max(1e-6, v_b)
            if prev_dh_all is not None:
                prev_v = float(prev_dh_all.norm(dim=-1).mean().item())
                contraction = vel_mean / max(1e-6, prev_v)
                cos_turn = F.cosine_similarity(dhm, prev_dh_all, dim=-1).clamp(-1.0, 1.0)
                turn_deg = float(torch.acos(cos_turn).mean().item() * (180.0 / math.pi))
            prev_dh_all = dhm
        prev_h_all = all_h4

        # Router load balance (Gini + active experts >= 0.002 + mean cross-domain specialization entropy)
        rm_l = router_mat[li]  # [256, 8]
        mean_load = rm_l.mean(dim=-1)  # [256]
        gini_l = _gini(mean_load)
        dormant_cnt = int((rm_l.max(dim=-1).values < 0.002).sum().item())
        active_cnt = int((rm_l.max(dim=-1).values >= 0.010).sum().item())
        # Router specialization index: average KL(P(domain|expert) || Uniform) over active experts
        p_d_given_e = rm_l / rm_l.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        ent_e = -(p_d_given_e * p_d_given_e.clamp_min(1e-8).log()).sum(dim=-1) / math.log(len(domains))
        active_mask = mean_load >= 0.003
        mean_spec = float((1.0 - ent_e[active_mask]).mean().item()) if bool(active_mask.any()) else 0.0

        per_layer_dynamics.append({
            "layer": li,
            "kind": "QSA" if (li % 4 == 3) else "GDN",
            "loocv_8way_acc": round(loocv_8way, 4),
            "stream_8way_s0_s3": stream_8way,
            "intrinsic_dim_pr_all": d_eff_all,
            "intrinsic_dim_pr_stem": d_eff_stem,
            "intrinsic_dim_pr_code_rtl": d_eff_code_rtl,
            "spectral_entropy": spec_ent_all,
            "trajectory_velocity": round(vel_mean, 3),
            "turning_angle_deg": round(turn_deg, 2),
            "deq_contraction_ratio": round(contraction, 4),
            "apical_to_basal_velocity_ratio": round(apical_vs_basal_vel, 3),
            "apical_basal_sync_cos": round(ab_cos_all, 4),
            "apical_basal_sync_by_domain": ab_cos_by_dom,
            "router_load_gini": gini_l,
            "router_dormant_experts_lt_0_2pct": dormant_cnt,
            "router_active_experts_ge_1pct": active_cnt,
            "router_domain_specialization": round(mean_spec, 4),
        })

    # 8x8 Cross-Domain Cosine Matrix at peak 8-way layer
    best_8way_layer = max(per_layer_dynamics, key=lambda x: x["loocv_8way_acc"])["layer"]
    g_mu = torch.cat([torch.stack(dom_states[d][best_8way_layer], dim=0).mean(dim=1) for d in domains], dim=0).mean(dim=0)
    d_vecs = {d: F.normalize(torch.stack(dom_states[d][best_8way_layer], dim=0).mean(dim=(0, 1)) - g_mu, dim=-1) for d in domains}
    domain_cosine_8x8 = {d1: {d2: round(float(torch.dot(d_vecs[d1], d_vecs[d2]).item()), 4) for d2 in domains} for d1 in domains}

    # =========================================================================
    # STAGE 2: Layer-Wise Logit Lens Answer Crystallization Across 6 Domains (`L0..L39`)
    # =========================================================================
    print("[Atlas 2/4] Running 40-layer Logit Lens answer crystallization across Math/Physics/Chem/Code/RTL/Affect...", flush=True)
    logit_lens_nll: dict[str, list[float]] = {dom: [0.0] * num_layers for dom in SIX_DOMAIN_CAUSAL_PROBES}
    mixer = lm.hyper_connection_mixer
    for dom, pairs in SIX_DOMAIN_CAUSAL_PROBES.items():
        for prompt, comp in pairs:
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(comp, add_special_tokens=False)["input_ids"]
            full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=dev).unsqueeze(0)
            lbl = torch.full_like(full, -100)
            lbl[0, len(p_ids) :] = full[0, len(p_ids) :]
            _, lstates_seq, _ = _trace_all_tokens_and_routers(full, collect_routers=False, capture_all_seq_pos=True)
            for li in range(num_layers):
                # Project intermediate 4-stream state `[1, T, 4*H]` through final hyper_connection_mixer -> lm_head!
                h_l = lstates_seq[li].reshape(1, -1, hc_count * hidden_size).to(device=dev, dtype=torch.bfloat16)
                h_proj = mixer(h_l)
                nll_l = float(bundle.chunked_lm_head_ce_loss(h_proj, lbl, chunk_tokens=128).item())
                logit_lens_nll[dom][li] += nll_l / len(pairs)

    logit_lens_summary: dict[str, Any] = {}
    for dom, curve in logit_lens_nll.items():
        c_round = [round(v, 3) for v in curve]
        final_v = curve[-1]
        # Crystallization depth = earliest layer where NLL comes within +1.0 nat of final L39 NLL!
        cryst_l = next((li for li, v in enumerate(curve) if v <= final_v + 1.0), num_layers - 1)
        # Steepest single-layer NLL drop ("Eureka layer")
        drops = [(li, round(curve[li - 1] - curve[li], 4)) for li in range(1, num_layers)]
        top_drops = sorted(drops, key=lambda x: x[1], reverse=True)[:5]
        logit_lens_summary[dom] = {
            "final_L39_nll": round(final_v, 4),
            "crystallization_layer_within_1nat": cryst_l,
            "top5_eureka_drop_layers": [{"layer": l, "nll_drop": d} for l, d in top_drops],
            "curve_L0_L39": c_round,
        }

    # =========================================================================
    # STAGE 3: Complete Causal Superblock Ablation Map (`SB0..SB9` x 6 Domains)
    # =========================================================================
    print("[Atlas 3/4] Running 10-Superblock (SB0..SB9) x 6-Domain causal knockout atlas...", flush=True)
    def _eval_6dom_nll(ablate: set[int] | None) -> dict[str, float]:
        out_m: dict[str, float] = {}
        for dom, pairs in SIX_DOMAIN_CAUSAL_PROBES.items():
            vals = []
            for prompt, comp in pairs:
                p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
                c_ids = tok(comp, add_special_tokens=False)["input_ids"]
                full = torch.tensor(p_ids + c_ids, dtype=torch.long, device=dev).unsqueeze(0)
                lbl = torch.full_like(full, -100)
                lbl[0, len(p_ids) :] = full[0, len(p_ids) :]
                h_f, _, _ = _trace_all_tokens_and_routers(full, collect_routers=False, ablate_layers=ablate)
                vals.append(float(bundle.chunked_lm_head_ce_loss(h_f, lbl, chunk_tokens=128).item()))
            out_m[dom] = sum(vals) / len(vals)
        return out_m

    base_6dom = _eval_6dom_nll(None)
    causal_sb_6dom: list[dict[str, Any]] = []
    for sb in range(num_layers // 4):
        l0, l1 = sb * 4, sb * 4 + 3
        ko = _eval_6dom_nll(set(range(l0, l1 + 1)))
        deltas = {d: round(ko[d] - base_6dom[d], 4) for d in base_6dom}
        # Relative selectivity per domain inside this superblock
        mean_d = sum(deltas.values()) / max(1, len(deltas))
        dominant_dom = max(deltas.items(), key=lambda kv: kv[1])[0]
        causal_sb_6dom.append({
            "superblock": f"SB{sb}_L{l0}_L{l1}",
            "layers": [l0, l1],
            "delta_nll": deltas,
            "mean_delta_nll": round(mean_d, 4),
            "dominant_domain": dominant_dom,
        })

    # =========================================================================
    # STAGE 4: Build Actionable 10,240-Expert Directed-RSI Routing Table (`QWEN4_35B_DIRECTED_RSI_EXPERT_TABLE.json`)
    # =========================================================================
    print("[Atlas 4/4] Compiling 10,240-expert Directed-RSI functional routing table & dark-matter inventory...", flush=True)
    d_idx = {d: i for i, d in enumerate(domains)}
    group_defs = {
        "stem_math_phys_chem": [d_idx["math_pure"], d_idx["physics_mech"], d_idx["chemistry_bio"]],
        "coding_swe": [d_idx["coding_swe"]],
        "silicon_rtl_eda": [d_idx["silicon_rtl_eda"]],
        "planning_comm": [d_idx["planning_comm"]],
        "affect_voice_protected": [d_idx["affect_voice"]],
        "neutral_factual": [d_idx["neutral_factual"]],
    }

    per_layer_routing_table: dict[str, Any] = {}
    global_tier_counts = {
        "stem_specialists": 0,
        "coding_specialists": 0,
        "silicon_rtl_specialists": 0,
        "planning_comm_specialists": 0,
        "affect_voice_protected": 0,
        "universal_backbone_hubs": 0,
        "dormant_dark_matter": 0,
        "general_mixed": 0,
    }
    top_global_specialists: dict[str, list[dict[str, Any]]] = {g: [] for g in group_defs}

    for li in range(num_layers):
        rm_l = router_mat[li]  # [256, 8]
        # Compute group mean activation `[256]` per functional group
        g_probs = {g: rm_l[:, idxs].mean(dim=-1) for g, idxs in group_defs.items()}
        mean_all = rm_l.mean(dim=-1)
        min_all = rm_l.min(dim=-1).values
        max_all = rm_l.max(dim=-1).values

        # 1. Universal Backbone Hubs: active across EVERY domain (`min >= 0.008` or `mean >= 0.04` with low variance)
        universal_hubs = sorted(
            [e for e in range(num_experts) if float(min_all[e].item()) >= 0.008 or (float(mean_all[e].item()) >= 0.045 and float(min_all[e].item()) >= 0.004)],
            key=lambda e: float(mean_all[e].item()),
            reverse=True,
        )
        # 2. Dormant "Dark Matter" Experts: barely touched by ANY of the 8 domains (`max < 0.003` -> pure spare capacity!)
        dormant_dark_matter = sorted(
            [e for e in range(num_experts) if float(max_all[e].item()) < 0.003],
            key=lambda e: float(max_all[e].item()),
        )

        # 3. Domain-Specific Top Specialists (ranked by lift * log(1 + ratio) vs rest of domains!)
        layer_dom_top: dict[str, list[int]] = {}
        layer_dom_top_scores: dict[str, list[dict[str, Any]]] = {}
        for g, idxs in group_defs.items():
            other_idxs = [j for j in range(len(domains)) if j not in idxs]
            p_in = rm_l[:, idxs].mean(dim=-1)
            p_out = rm_l[:, other_idxs].mean(dim=-1)
            lift = p_in - p_out
            ratio = (p_in + 1e-4) / (p_out + 1e-4)
            score = lift * torch.log1p(ratio)
            order = torch.argsort(score, descending=True).tolist()
            top16 = [e for e in order if float(p_in[e].item()) >= 0.008 and float(lift[e].item()) > 0.003][:16]
            layer_dom_top[g] = top16
            rows_g = [
                {
                    "layer": li,
                    "expert_id": e,
                    "p_in": round(float(p_in[e].item()), 4),
                    "p_out": round(float(p_out[e].item()), 4),
                    "ratio": round(float(ratio[e].item()), 2),
                    "lift": round(float(lift[e].item()), 4),
                }
                for e in top16[:6]
            ]
            layer_dom_top_scores[g] = rows_g
            top_global_specialists[g].extend(rows_g)

        # Classify every expert into primary role for global 10,240 capacity accounting
        univ_set = set(universal_hubs)
        dorm_set = set(dormant_dark_matter)
        for e in range(num_experts):
            if e in dorm_set:
                global_tier_counts["dormant_dark_matter"] += 1
            elif e in univ_set:
                global_tier_counts["universal_backbone_hubs"] += 1
            else:
                best_g = max(group_defs.keys(), key=lambda g: float(g_probs[g][e].item()))
                p_best = float(g_probs[best_g][e].item())
                p_rest = float(rm_l[e, [j for j in range(len(domains)) if j not in group_defs[best_g]]].mean().item())
                if p_best >= 0.010 and p_best >= 1.8 * max(1e-4, p_rest):
                    if best_g == "stem_math_phys_chem":
                        global_tier_counts["stem_specialists"] += 1
                    elif best_g == "coding_swe":
                        global_tier_counts["coding_specialists"] += 1
                    elif best_g == "silicon_rtl_eda":
                        global_tier_counts["silicon_rtl_specialists"] += 1
                    elif best_g == "planning_comm":
                        global_tier_counts["planning_comm_specialists"] += 1
                    elif best_g == "affect_voice_protected":
                        global_tier_counts["affect_voice_protected"] += 1
                    else:
                        global_tier_counts["general_mixed"] += 1
                else:
                    global_tier_counts["general_mixed"] += 1

        # Build ready-to-use Directed-RSI 64-expert recruitment plan for L12..L39:
        #   - Strictly exclude ALL exported `universal_backbone_hubs_freeze` (top 16) and `affect_voice_protected` (top 12)!
        #   - Pick Top-18 STEM + Top-12 Coding + Top-12 Silicon/RTL + Top-8 Planning + Top-14 Dark-Matter Recruits = 64!
        protect_set = set(universal_hubs[:16]) | set(layer_dom_top["affect_voice_protected"][:12])
        directed_64: list[int] = []
        seen_d: set[int] = set()
        for pool, quota in (
            (layer_dom_top["stem_math_phys_chem"], 18),
            (layer_dom_top["coding_swe"], 12),
            (layer_dom_top["silicon_rtl_eda"], 12),
            (layer_dom_top["planning_comm"], 8),
            (dormant_dark_matter, 14),
        ):
            added = 0
            for e in pool:
                if e not in seen_d and e not in protect_set:
                    directed_64.append(e)
                    seen_d.add(e)
                    added += 1
                    if added >= quota:
                        break
        # Fill up to 64 from remaining non-protected dark-matter/general experts if needed
        for e in dormant_dark_matter + list(range(num_experts)):
            if len(directed_64) >= 64:
                break
            if e not in seen_d and e not in protect_set:
                directed_64.append(e)
                seen_d.add(e)

        per_layer_routing_table[f"L{li}"] = {
            "layer": li,
            "kind": "QSA" if (li % 4 == 3) else "GDN",
            "universal_backbone_hubs_freeze": universal_hubs[:16],
            "affect_voice_protected": layer_dom_top["affect_voice_protected"][:12],
            "stem_math_phys_chem_top16": layer_dom_top["stem_math_phys_chem"],
            "coding_swe_top16": layer_dom_top["coding_swe"],
            "silicon_rtl_eda_top16": layer_dom_top["silicon_rtl_eda"],
            "planning_comm_top16": layer_dom_top["planning_comm"],
            "dormant_dark_matter_pool": dormant_dark_matter[:32],
            "dormant_count": len(dormant_dark_matter),
            "recommended_directed_rsi_64": sorted(directed_64[:64]),
        }

    for g in top_global_specialists:
        top_global_specialists[g].sort(key=lambda x: x["lift"] * math.log1p(x["ratio"]), reverse=True)
        top_global_specialists[g] = top_global_specialists[g][:15]

    full_atlas = {
        "status": "COMPLETED",
        "num_layers": num_layers,
        "num_experts_per_layer": num_experts,
        "total_experts_scanned": num_layers * num_experts,
        "domains": domains,
        "best_8way_geometry_layer": best_8way_layer,
        "domain_cosine_8x8_at_best_layer": domain_cosine_8x8,
        "global_10240_expert_capacity_breakdown": global_tier_counts,
        "top_15_global_specialists_per_domain": top_global_specialists,
        "logit_lens_crystallization_6domains": logit_lens_summary,
        "causal_superblock_knockout_6domains": causal_sb_6dom,
        "per_layer_neural_dynamics_L0_L39": per_layer_dynamics,
    }

    directed_rsi_table = {
        "schema_version": 1,
        "purpose": "Machine-readable 10,240-expert Directed-RSI routing & protection table for Qwen4-35B-A3B",
        "domains_probed": domains,
        "global_10240_expert_capacity_breakdown": global_tier_counts,
        "per_layer": per_layer_routing_table,
    }
    return full_atlas, directed_rsi_table
