# Q28 Master Plan: Bio-Inspired Vertical Cross-Layer `CorticalVerticalMHC` + `TriPeak-Loop` + Full-Stack Dual-Blackwell/CPU/DMA Acceleration + Weekend Autonomous RSI & Open-Weights Release

> **Status**: Active Blueprint (`2026-12-05`) | **Target Base**: Converged `Qwen4-35B-A3B-Omni-RSI` (`scaleup_v2`, `work/checkpoints/qwen4_scaleup_v2_final` & `work/export_qwen4_omni_rsi_nvfp4`) | **Release Repo**: `https://huggingface.co/TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` (Open Weights)

---

## 1. Hardware Roofline & Full-Stack Computer Architecture Acceleration Plan

### 1.1 Verified Workstation Memory & Interconnect Topology (`fedora-ms-02-ultra`)
| Component | Verified Hardware Spec | Measured Bottleneck & Optimization Target |
| :--- | :--- | :--- |
| **CPU & Cache** | Intel Core Ultra 5 235HX (14 physical cores, NUMA 0, `26 MiB L2`, `24 MiB L3`, `62 GiB DDR5`) | Pin multi-threaded PyTorch CPU pool (`8-10` threads) for background BF16 slab reduction & vectorized Engram PLE shard gather; eliminate Python per-row mmap loop |
| **GPU 0 (`cuda:0`)** | RTX PRO 4000 Blackwell SFF (`24.47 GB GDDR7`, `70W`, `448 GB/s`, **PCIe Gen5 x8 = `31.5 GB/s` duplex**) | Hosts non-expert backbone, GDN/QSA, 4-stream HC, `CorticalVerticalMHC`, `lm_head`; flat `16.59 GB` peak VRAM after `0.00 MB` COAT leak fix (`19c0205`); stop per-step `torch.cuda.empty_cache()` page-table churn |
| **GPU 1 (`cuda:1`)** | RTX 5070 Ti (`16.30 GB GDDR7`, `300W`, **`896 GB/s`**, **PCIe Gen4 x4 = `~7.1 GB/s` pinned unidirectional**, `PHB` root bridge) | Hosts ALL 28 active layers `L12..L39` (`11.81 GiB` packed NVFP4) + runs In-Place `Triton 3.9.0` 16.83x gather-unpack + `F.grouped_mm` + Batched 3D APOLLO + Triton 3.9.0 Fused NVFP4 Pack |

### 1.2 Four Systems-Level Speedups (Target: `42-60 s/step -> ~22-32 s/step`)
1. **Per-Row Scaled FP8 E4M3 Async Pinned D2H on `cuda:1 -> DDR5` (`-50%` PCIe Gen4 x4 Traffic!)**:
   - Measured PCIe Gen4 x4 pinned D2H bandwidth on `RTX 5070 Ti`: `7.11 GB/s` (`402 MB` BF16 specialist grads = `56.5 ms/layer`).
   - Compressing `dw_gate_3d / dw_up_3d / dw_down_3d` on `RTX 5070 Ti` (`896 GB/s`, `<0.8 ms`) into **Per-Row Scaled FP8 E4M3** (`[S, R, C] float8_e4m3fn` + `[S, R, 1] float32` exact row `amax/448` scale) cuts PCIe payload from **`402 MB -> 201.3 MB`** (`56.5 ms -> ~28.3 ms` async on Blackwell independent DMA Copy Engine — **100% hidden behind `cuda:0` Attention/GDN compute!**) with `<1.2%` zero-bias RMS rounding error and half the pinned staging RAM (`402 MB` total for 2 double-buffered slots!).
2. **Batched Layer-Level 3D Vectorized APOLLO + Fused Triton 3.9.0 NVFP4 Pack Kernel (`step_all_experts: ~14s -> ~2.0s`!)**:
   - Previously, `step_all_experts` + `sync_active_masters_to_packed_3d` looped over `~5,040` individual matrices/step, triggering `~10,000` `.item()` GPU-CPU sync barriers, redundant `master` H2D transfers, and `75,600` tiny PyTorch NVFP4 packing kernels!
   - **Architecture Upgrade**:
     * Write a **35-line Triton 3.9.0 Fused NVFP4 Pack Kernel** (`triton_pack_modelopt_nvfp4_3d_inplace`) that takes `[S, R, C] float32` directly in `cuda:1` HBM, computes block-16 `amax`, E4M3 scales, shared `w13` `max(gate_s2, up_s2)`, and packs 2 E2M1 nibbles/byte directly into `bank._packed_3d[eids]` in **1 single fused kernel launch** (`0.0` diff vs exact `pack_modelopt_nvfp4_weight`)!
     * Batch-execute `DDR5ExpertBankOptimizer.step_layer_experts_batched(...)` per layer (`28` layers x `3` projections = `84` batched launches instead of `5,040` single-matrix calls!), transferring `G_3d` + `master` via pinned staging once, running `torch.bmm` Rank-64 APOLLO projection on `RTX 5070 Ti` Tensor Cores with ZERO `.item()` syncs, writing updated FP8 masters back async, and immediately repacking straight from live `W_f32` on `cuda:1` into `bank._packed_3d`!
3. **`L0..L11` Pinned Chunk DMA + Vectorized CPU Engram PLE + Smart Allocator Hygiene**:
   - Use reusable pinned CPU staging for `L0..L11` chunk H2D copies (`3.5 GB/s -> 7.1 GB/s`), vectorize `MmapShardedFP8NGramEmbedding` row gathers per shard, and invoke `torch.cuda.empty_cache()` only every `32` steps instead of every step.
4. **Zero-Waste `L12..L39` Orthogonal Specialist Subspace Rotation (`64 -> 128/256` Experts, `0` Extra GPU VRAM)**:
   - Decouple `bank.active_masters` (ALL cumulative specialized experts across rounds, up to `128/256`, preserved on save & vLLM export!) from `bank.trainable_specialist_ids` (`64` active trainable experts per round = `32` shared core anchors + `32` fresh orthogonal domain subspace specialists).
   - `_ensure_prealloc_grad_slabs()` sizes CPU slabs strictly to `len(trainable_specialist_ids) = 64` -> **2x weight-space capacity utilization across the 35B MoE (`50%` of all routed experts specialized across orthogonal subspaces, `50%` frozen generalists for zero catastrophic forgetting!) with `0 MB` extra GPU VRAM or grad-slab RAM!**

---

## 2. Neuroscience-Inspired Architecture (`Q28`: `CorticalVerticalMHC` + `TriPeak-Loop` + Heterogeneous Dendritic Activations)

### 2.1 Theoretical Grounding (2025-2026 Frontier Convergence)
Recent breakthroughs in deep learning (**Attention Residuals / `AttnRes`**, Moonshot/Kimi March 2026; **Multi-Head Attention Residuals / `MHAR`**; **`MUDDFormer`**, ICML 2025; **`mHC`** multi-stream manifold hyper-connections) converge directly with mammalian neocortical microcircuit theory (**Cortical Laminar Columns** and **Apical-Basal Dendritic Predictive Coding**, Rao & Ballard / Larkum):
- **Problem Solved (`PreNorm Signal Dilution`)**: Standard additive residual streams $h_l = h_{l-1} + f_l(h_{l-1})$ monotonically dilute early syntactic/factual representations and prevent deep layers from querying specific intermediate abstractions cleanly.
- **Biological Isomorphism**:
  - **Basal Dendrites (`streams [0, 1]`)**: Fast bottom-up feedforward drive preserving syntax, retrieved `1M` context needles, and natural Gemini-4 conversational voice.
  - **Apical Dendrites (`streams [2, 3]`)**: Vertical cross-layer trunk extending through the cortical column (`L11 -> L15 -> L23 -> L27 -> L35`), integrating **content-dependent depth-axis attention** over earlier landmark layers (**feedforward vertical transfer**) AND top-down **predictive error** $e_l = h_{\text{deep}} - c_{\text{vert}}$ during recurrent loops (**feedback backward transfer**).

### 2.2 Exact Implementable Specification (100% Reproducible, Zero-Shock Step-0 Identity)
1. **`AdaptiveDendriticActivation` (Heterogeneous Multi-Activation Mixing)**:
   - Inside loop/vertical adapters (leaving frozen base SwiGLU untouched), each compartment blends 3 complementary nonlinearities with learned softmax weights $w = \operatorname{softmax}(\theta)$:
     $$\phi_{\text{dend}}(u, v) = w_0 (\operatorname{SiLU}(u) \odot v) + w_1 (\operatorname{GELU}_{\tanh}(u) \odot v) + w_2 (\operatorname{ReLU}(u)^2 \odot v)$$
   - Combines smooth semantic curvature (`SiLU`/`GELU`) with sharp thresholded sparsity (`ReLU^2`, mimicking biological pyramidal firing thresholds for discrete algebra, RTL bit-logic, and hardware register predicates).
2. **`CorticalVerticalMHC` (Vertical Cross-Layer Block-MHAR + Apical Predictive Coding)**:
   - Collects detached/live 4-stream landmark taps $B = [b_0, \dots, b_{K-1}]$ at QSA boundaries (`L11, L15, L23, L27, L35`).
   - At vertical integration hubs (`L23`, `L35`, Pass-2 re-entry, and Multi-Peak loops), computes per-stream low-rank ($r=64$) depth-axis softmax attention $c_{\text{vert}}^{(s)} = \sum_j \alpha_j^{(s)} b_j^{(s)}$, computes apical predictive residual $e_{\text{apical}} = \operatorname{RMSNorm}(h_{\text{cur}} - c_{\text{vert}})$, modulates via `AdaptiveDendriticActivation`, projects stream coupling onto Birkhoff polytope $P \in \mathcal{B}_4$ (`||P||_2 \le 1`), and merges with **zero-initialized** $\tanh(\gamma_{\text{vert}})$ gate -> **exact `0.000000` step-0 diff** and guaranteed non-expansive stability!
3. **`TriPeak-Loop` Multi-Peak Adaptive Recurrence (up to `3-4` Adaptive Micro-Iterations) + Intermediate-Layer Speculation**:
   - **Peak 1 (`SB3 [L12..L15]`, Math/Physics/Chemistry Formulation, up to `3-4` adaptive micro-passes)**: Locks down equations, units, circuit laws, and state invariants; zero-init iteration-phase embeddings distinguish hypothesis/derivation/check rounds while `mp_halt_head` halts early on converged tokens (`s_halt >= tau_halt`) and allocates `3-4` rounds on frontier STEM/HLE derivations!
   - **Peak 2 (`SB5-6 [L20..L27]`, Language/Planning/Executive Synthesis Peak, up to `2` adaptive passes, STRICTLY excluding `L31` Voice Hub)**: Dedicated semantic planning peak for `UW-Madison ESL 118 / InterEGR 397` executive memos, long-horizon MCP tool planning, `STATE_LEDGER.json` compaction, and embedded MCU architecture decomposition; gated by supervised `plan_gate` (`0%` tax on casual chat & Tier-0 HFE!).
   - **Peak 3 (`SB8 [L32..L35]`, Deep Symbolic Verification & Synthesis, up to `3-4` adaptive micro-passes)**: Double-checks proofs, boundary conditions, timing/IR/EM math, and code invariants with speculative early exit (`mp_halt_head`) and Birkhoff `||P||_2 <= 1` spherical norm stability across all 4 passes!
   - **Strict Zero-Tax Fast-Path & Backward Compatibility**: Preserves `effective_main_layers = 59 <= 64` for standard passes, keeps `L31` Voice Hub 100% protected by `OrthogonalVoiceSubspaceProjector`, and loads cleanly on top of existing `scaleup_v2` checkpoints (`strict=False` with zero-init new vertical/planning/peak2 gates -> exact continuity from `scaleup_v2`!).

---

## 3. Expanded Zero-Contamination Multi-Disciplinary RSI & Anti-Overfitting Design

### 3.1 Anti-Overfitting & Generalization Safeguards
- **Parametric Task Generators (Zero Static Template Memorization)**: Every RSI generator randomizes numerical specs, clock frequencies, pinouts, memory maps, voltage/current budgets, and fault modes per round (`seed = base_seed + round_idx * 997`).
- **Mandatory `>= 30%` General Diversity & World-Knowledge Replay**: Every concentrated RSI shard blends `30%+` diverse general STEM, coding, algorithms, web triangulation, and multilingual conversation from `qwen4_q2_v2_super_shards` so specialized ECE/MCU/Math RSI NEVER narrows generality.
- **100% Contamination Firewall (`HFEContaminationFirewall` + HLE Canary/Substring Blocker)**: Explicitly blocks all items, canaries (`hle:3r2s:...`), and 13-gram overlaps from `lmms-lab/HLE-Verified`, `cais/hle-rolling`, `cais/hle`, `VerilogEval v2`, `SiliconBench-Omni`, `HFE_TRICK_EVAL_SUITE`, `CROSS_SCALE_CHIP_PCB_EVAL_SUITE`, `SWE-bench`, `Terminal-Bench`, `MLIRBench`, `CVDP`.
- **Dual-Length Mode Separation**: Keeps Tier-0 casual/HFE crisp (`< 60` chars think, `Feel >= 0.97`) while explicitly preserving full structured rubric coverage on formal `UW-Madison ESL 118 / InterEGR 397` executive memos and `128K STATE_LEDGER.json` compaction!

### 3.2 Expanded RSI Tracks (Including NEW Embedded `ESP32-S3` / MCU Track!)
1. **NEW Track — Embedded Systems & `ESP32-S3` / MCU Development & Bring-Up Debugging** (`src/gemma41/qwen4_engine/qwen4_embedded_mcu_rsi.py`):
   - **ESP32-S3 Dual-Core Xtensa LX7 FreeRTOS**: `PRO_CPU`/`APP_CPU` pinning, `IRAM_ATTR` ISR safety (`xQueueSendFromISR` + `portYIELD_FROM_ISR`), Task Watchdog (`TWDT`) starvation diagnosis, Octal PSRAM + SPI Flash cache-disable panic (`CONFIG_SPI_FLASH_DANGEROUS_WRITE` / `ESP_INTR_FLAG_IRAM`).
   - **GDMA / Peripheral Bring-Up & Strapping Traps**: `GPIO0/3/45/46` boot & `VDD_SPI` voltage strapping pitfalls, DMA descriptor alignment & cache-line coherency (`esp_cache_msync` / `MALLOC_CAP_DMA`), `SPI`/`I2S`/`TWAI(CAN)`/`USB-Serial-JTAG` conflicts, I2C stuck-bus 9-clock recovery.
   - **Hardware-Firmware Co-Debug (`Chip <-> PCB <-> MCU` Full Vertical Stack)**: Brownout detector (`BOD`) trip during Wi-Fi TX `450 mA` burst vs LDO/Buck decoupling impedance, `ULP-RISC-V` deep-sleep leakage budgeting, OpenOCD/JTAG backtrace decoding (`LoadProhibited` / `InstrFetchProhibited` / `StoreProhibited`).
   - **Real Sandbox Verification**: Compiled & executed C/C++ lock-free ring-buffer / DMA descriptor / fixed-point PID / CRC / ISR state-machine tests via real **`/usr/bin/gcc`** + **`/usr/bin/g++`** + deterministic register/physics checkers!
2. **Targeted Silicon / RTL / Physical PnR Strengthening**:
   - Portable SV-2012 FSM design (`localparam` state encoding — eliminates Icarus Verilog `-g2012` `enum` cast traps without touching VerilogEval!), full-bandwidth skid-buffer backpressure, debounced PWM/SRAM cache RTL-to-Verilator, IHP `SG13CMOS5L` routing blockage (`<= 18%`) & `UNNEEDED_EXTERNAL_TAPCELL` / PDN IR-EM physics, and post-compaction `STATE_LEDGER.json` emission.
3. **Cross-Scale `Chip <-> PCB` Power/SI/Thermal Parametric Variants**:
   - Randomized buck converter hot-loop parasitic inductance $V_{\text{ring}} = L_{\text{loop}}\,di/dt$, thermal via array resistance $R_{\theta}$, PDN $Z_{\text{target}}$ + MLCC SRF anti-resonance, $L_{\text{crit}}$ transmission-line reflection & solid ground return plane.
4. **Frontier Math / Physics / Chemistry First-Principles Parametric Derivations** (verified via exact `sympy`/Python sandbox, informed by structural failure modes discovered on `HLE-Verified` / `HLE-Rolling` — **ZERO benchmark leakage!**).
5. **UW-Madison `ESL 118` + `InterEGR 397` Formal Rubric + `128K STATE_LEDGER.json` Recovery**:
   - Restores `>= 4/5` on formal UW-Madison engineering memos and `ledger_compaction_passed = True` at `128K` while keeping casual chat `Feel >= 0.97`!
6. **HFE 8x4 Anti-Overthinking Parametric Variants**:
   - Adds fresh randomized variants across `decimal_traps`, `false_premise`, `state_tracking`, `code_trace`, pushing HFE `>= 90%` (`>= 6/8` `family_pass^4`) with `< 60` char Tier-0 thinking.

---

## 4. Official Zero-Contamination `HLE-Verified` & `HLE-Rolling` Evaluation & Forensic Diagnosis Protocol
- Script: `scripts/eval_qwen4_hle_verified_rolling.py`
- **Generous Context & Reasoning Budget**: `max_tokens = 8192` (with optional `12288` deep mode), `temperature = 0.2`, `max_model_len = 262144` via `vLLM MTP-3`, native multimodal image encoding for vision items (`--limit-mm-per-prompt '{"image": 1}'` already enabled in `serve_qwen4_vllm_maxperf.sh`!).
- **Dual-Benchmark Coverage**:
  - `lmms-lab/HLE-Verified` (stratified deterministic sample across `Gold`/`Revision` STEM, Math, Physics, CS/EE, Chemistry, Biology, Humanities — both text & multimodal!).
  - `cais/hle-rolling` (official dynamic non-saturated split!).
- **Automated Forensic Failure Taxonomy**: Classifies every miss into `{knowledge_gap, derivation_algebra_slip, truncation_or_overthink, format_extraction_miss, visual_perception_error, premature_stop}` and outputs a structured per-domain weakness report to guide clean first-principles RSI (never training on HLE items!).

---

## 5. Weekend Autonomous Execution & Open-Weights HuggingFace Release Schedule

| Phase | Action | Disk Ceiling | Target Receipt |
| :--- | :--- | :---: | :--- |
| **W1** | Implement & benchmark GPU/CPU/DMA full-stack acceleration (Per-Row FP8 async D2H + Batched 3D APOLLO + Triton 3.9.0 Fused NVFP4 Pack + L0-L11 pinned DMA + CPU PLE vectorization) | `<= 255 GB` | `~1.5x-2.0x` additional step speedup (`~22-32 s/step`), `0.0` pack diff |
| **W2** | Implement & unit-test `Q28` `CorticalVerticalMHC` + `TriPeak-Loop` (2x STEM peaks + Language/Planning peak + Heterogeneous Dendritic Activations) + Orthogonal Specialist Subspace Rotation (`64 -> 128/256`) | `<= 255 GB` | All CPU + Dual-Blackwell GPU tests PASS, `0.0` step-0 diff, `0.00 MB` VRAM leak |
| **W3** | Build `ESP32-S3` / MCU sandboxed RSI + parametric anti-overfitting variants + `eval_qwen4_hle_verified_rolling.py`; run **Baseline `HLE-Verified` & `HLE-Rolling` + `ESP32-S3` eval** on live `scaleup_v2` and analyze failure modes | `<= 260 GB` | Clean baseline receipts & forensic weakness taxonomy |
| **W4** | **Autonomous Weekend RSI Round 3 (`Subspace B`: `96/256` experts)** — GUARD RSI R3 + Embedded/Silicon/PCB/UW/Ledger/STEM variants -> 240-step Stage-1 + 32-step Dual-Length Stage-2 -> Export -> Mid-Weekend Eval | `<= 265 GB` | Broad gains across SiliconBench-Omni, VerilogEval, ESP32-S3, UW-Madison, 128K Ledger, HLE |
| **W5** | **Autonomous Weekend RSI Round 4 (`Subspace C`: `128/256` experts)** — On-policy harvest targeting R3 structural misses + HLE-guided first-principles STEM/Physics/Math + 30%+ diversity replay -> 240-step Stage-1 + 36-step Dual-Length Stage-2 -> Fixed `400`-step DSpark -> Final Shared-`w13` Zero-Drift Export | `<= 265 GB` | Final `v3_neuro_omni` checkpoint (`128/256` specialized experts, `0` drift on frozen `128/256`) |
| **W6** | **Complete Final Zero-Contamination Benchmark Suite** (`4-Pillar 128K`, `HFE/PCB/Overthink`, `ESP32-S3/MCU`, `Hardened SiliconBench-Omni 12-MCP`, `VerilogEval v2 N=156`, `HLE-Verified`, `HLE-Rolling`, `TriPeak-Cortical-Loop + DSpark`) | `<= 265 GB` | Complete Before -> `scaleup_v2` -> Final `v3` verified scoreboard |
| **W7** | **Open-Weights HuggingFace Upload** (`TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4`, public open weights + `qwen4_loop64_controller.pt` + `dspark_drafter_frspec32k.pt` + complete Model Card `README.md`) + seal `STATE.json` + leave `vLLM MTP-3` live! | `<= 265 GB` | Verified public HF repo commit SHA + live local endpoint |
