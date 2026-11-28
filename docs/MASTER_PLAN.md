# Gemma 4.1 26B-A4B NVFP4 — Master Architecture & Execution Plan

## 1. Mission Summary

Upgrade **`nvidia/Gemma-4-26B-A4B-NVFP4`** (`~25.2B` total / `~3.8B` active multimodal MoE with 128 routed experts + 1 shared expert + `~550M` vision encoder) into **`<hf_user>/Gemma-4.1-26B-A4B-NVFP4`** inside a **48–72h high-density campaign (~250M top-percentile tokens + 2 outer Self-Distilling GUARD RSI rounds)** on `baitian6641@192.168.8.235` (`fedora-ms-02-ultra`), maximizing simultaneously:
- **NVIDIA RTX PRO 4000 Blackwell SFF** (24 GB GDDR7 ECC, SM120 native NVFP4 + FP8 Tensor Cores)
- **Intel Arc Pro B50** (16 GB GDDR6, Battlemage XPU / OpenVINO)
- **62 GiB DDR5 System RAM** + **Intel Arrow Lake-S CPU/iGPU**
- **Strict `<= 350 GB` NVMe SSD Rolling Storage Ceiling** (`~229.5 GB` planned peak)

---

## 2. Split-Memory NVFP4-QAT + APOLLO + COAT Training Engine

### 2.1 Memory Budget Breakdown (Zero-LoRA Full 26B Update)

Standard BF16 AdamW on a 25.2B model requires `> 200 GB` VRAM (`50.4 GB` weights + `50.4 GB` grads + `100.8 GB` Adam moments). Our workstation fits **100% full-parameter updates** cleanly within `24 GB GDDR7 + 16 GB GDDR6 + 62 GiB DDR5`:

| Component | Device Residency | Precision / Codec | Footprint |
| :--- | :--- | :--- | :--- |
| **Active Backbone** (Hybrid Sliding/Global Attention, Norms, Routers, Shared Experts, Embeddings — `~3.3B`) | **RTX PRO 4000 Blackwell (24 GB)** | Master FP32-stochastic-rounded BF16 + NVFP4-QAT forward STE | `~6.8 GB` |
| **128 Routed MoE Expert Banks** (`~21.3B` across layers) | **Pinned 62 GiB DDR5** -> **Double-Buffered PCIe Stream** to Blackwell (2 layers prefetched ahead) | Packed `NVFP4` base (`~11.2 GB`) + **FP8 E4M3 / BF16 Master Delta Shards** (`~22.5 GB`) in pinned DDR5; active layer window (`~1.2 GB`) in Blackwell VRAM | `~1.2 GB` VRAM / `~33.7 GB` DDR5 |
| **COAT Compressed Activations** (`16K–32K` context + grad checkpointing) | **RTX PRO 4000 Blackwell (24 GB)** | `CoatGemmaMoEController` per-group (`g=16`) **FP8 E4M3** activation quant/dequant Triton kernels | `~6.5 GB` VRAM |
| **Blackwell Autograd / Triton / NCCL Workspace** | **RTX PRO 4000 Blackwell (24 GB)** | SM120 Tensor Core scratch + double-buffer streams (leaves `~4.5 GB` safety headroom) | `~5.0 GB` VRAM |
| **Gemma-4 Vision Encoder (`~550M`) + Projector** | **Intel Arc Pro B50 (16 GB)** | BF16 forward/backward via `/dev/shm` `DualPinnedShmArena` (`IntelArcXpuVisionBridge`) | `~2.8 GB` XPU |
| **Async `ApolloMergedOptimizer` Engine** | **Intel Arc Pro B50 (16 GB)** + **DDR5** | Rank-64 random-projection low-rank scaling + `CoatDynamicRangeFP8Codec` moments (`~2.4 GB` for all 25.2B!) | `~4.5 GB` XPU + `~2.4 GB` DDR5 |
| **Slop / Checklist / Embedding Coprocessor (RSI Mode)** | **Intel Arc Pro B50 (16 GB)** | OpenVINO / IPEX-LLM semantic checklist verifier, BGE/embedding clusterer, & `slop-detect-v6` scorer | `~8.5 GB` XPU |

### 2.2 Adaptation from `Spark-X2.6-VL` to Gemma 4 MoE
1. **`ApolloMergedOptimizer` Partitioning**:
   - **High-Precision Exact AdamW Group**: RMSNorms, hybrid attention QK-norms, **MoE Router Gates** (`128`-way top-8 softmax/sigmoid logits — critical: never apply low-rank projection to MoE routers!), biases, and ModelOpt NVFP4 per-block/per-tensor scale calibration factors.
   - **APOLLO Rank-64 + COAT Dynamic-Range FP8 Group**: All 2D projection matrices (`q/k/v/o_proj`, shared expert `gate/up/down_proj`, all 128 routed expert `gate/up/down_proj`, and vision linear layers with `min_dim >= 256`).
2. **`CoatGemmaMoEController` (Upgraded from `coat_spark.py`)**:
   - Replaces `verify_spark_mlp_not_silu` with native support for **Gemma-4 GeGLU** (`GELU_tanh(gate) * up`) and token-routed expert dispatch activations, compressing saved backward activations to group-16 FP8 E4M3.
3. **Direct NVFP4-QAT Straight-Through Estimator (STE)**:
   - Forward linear matmuls apply exact `nvidia-modelopt` NVFP4 quantization (`E2M1` payloads + `E4M3` micro-block-16 scales + global FP32 tensor scale) on SM120 so weights adapt directly to NVFP4 quantization boundaries; final export writes bit-exact `nvidia-modelopt` `hf_quant_config.json` + `.safetensors` directly loadable by `vLLM`.

---

## 3. Hard 350 GB NVMe Disk-Rolling Ledger

Adapted from `Spark-X2.6-VL`'s `RollingShardCache` + `checkpoint_cache.py` + `hf_checkpoints.py`:

| Storage Pool | Workstation Path | Hard Cap | Retention & Eviction Rule |
| :--- | :--- | :--- | :--- |
| **Dual Python Runtimes** | `.venv-blackwell` + `.venv-xpu` (reused/linked) | `25.0 GB` | Immutable hash-locked CUDA 13 (`cu130`) + Intel XPU/OpenVINO wheels |
| **Base NVFP4 Checkpoint** | `work/base/Gemma-4-26B-A4B-NVFP4` | `14.5 GB` | Read-only pinned reference from `nvidia/Gemma-4-26B-A4B-NVFP4` |
| **Active Master Delta Swap** | `work/master_state/` | `28.0 GB` | Memory-mapped backing store for split-memory master shards |
| **Rolling Dataset Cache** | `work/rolling_shards/` | `45.0 GB` | `RollingShardCache` leases `4 GB` Parquet shards; evicts immediately on window ack |
| **2-Slot Local Checkpoints** | `work/checkpoints/slot_{0,1}/` | `72.0 GB` (`2 × 36 GB`) | Uploaded atomically to private `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-checkpoints`; older slot purged only after remote LFS SHA256 receipt verification |
| **Sandboxes & vLLM Export** | `work/sandboxes/` + `work/export_nvfp4/` | `45.0 GB` | Pruned Harbor/SWE containers, IREE/Verilator/Yosys caches, & `14.5 GB` final export |
| **Total Planned Peak** | `/home/baitian6641/Gemma-4.1-26B-A4B/work/` | **`229.5 GB`** | **`120.5 GB` safety margin** below the **350 GB** project cap (`>= 60 GB` hard free floor enforced) |

---

## 4. Google GUARD Environment for Self-Distilling RSI

Implements Google's 2026 **GUARD** (*Grader-free Unsupervised Environment Design with Adaptive Rule Distillation*) across 5 parallel domain tracks (**Terminal CLI**, **Multi-Language SWE**, **MLIR/CIRCT Compiler IR**, **HDL/Formal RTL**, and **Frontier STEM/HLE-Sibling**), coupled with outer-loop **Context Distillation**:

```
[Task Batch x_i]
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. ANALYZE: Decompose x_i into Atomic Yes/No Pre-Execution Checklists  │
│    - Deterministic Checks (CPU Sandboxes: Docker/Harbor, IREE,          │
│      Verilator/Yosys/SymbiYosys, pytest/go test/cargo test)             │
│    - Semantic & Style Checks (Arc Pro B50: completeness, anti-slop,     │
│      zero-wood peer tone, <think> closure)                              │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. ROLLOUT & CRITIC-FREE GROUP-RELATIVE FITNESS (G=6 parallel rollouts) │
│    - RTX PRO 4000 Blackwell serves current NVFP4 checkpoint at 50+ t/s  │
│    - Candidate harness/skill rule edits {H_0 (incumbent), H_1..H_K}     │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. DIRECTIONAL REGRET & RULE PINNING                                    │
│    - Compute item-level transition matrix between H_0 and candidate H_k │
│    - GAIN(H_k): FAIL -> PASS   |   HURT(H_k): PASS -> FAIL              │
│    - Mastered checklist rules (>=95% pass across 2 windows) are PINNED  │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. SOFT-HURT PROMOTION GATE                                             │
│    - Promote H_k iff: E[GAIN] - λ_hurt * E[HURT] - λ_len * ΔTokens > τ  │
│      AND 0 pinned rules regress (λ_hurt = 2.5 prevents local breakage!) │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. OUTER-LOOP CONTEXT DISTILLATION INTO GEMMA 4.1 WEIGHTS (2 Rounds)    │
│    - Collect trajectories where promoted H* flips FAIL -> PASS          │
│    - Strip external H* rule prompt -> internalize checklist reasoning   │
│      into <think> -> train full 26B weights via NVFP4-QAT + APOLLO+COAT │
│    - Run post-round FTPO anti-slop polish -> re-verify on dev gate      │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Phased 48–72h Execution Roadmap

| Phase | Target Est. | Deliverables & Promotion Gate |
| :--- | :--- | :--- |
| **Phase 1: Workstation Bootstrap, Disk Rolling, & Dual-GPU Qualification** | `3–4 h` | Sync repo to `192.168.8.235`; link/verify `.venv-blackwell` (`cu130` + `modelopt` + `vllm`) & `.venv-xpu` (Intel XPU/OpenVINO) + EDA/MLIR tools (`iverilog`, `verilator`, `yosys`, `sby`, `iree-compile`, `circt`); run 4-rung VRAM/throughput qualification (`apollo_coat` + NVFP4-QAT + B50 SHM IPC) + cross-process checkpoint restore test + baseline `nvidia/Gemma-4-26B-A4B-NVFP4` benchmark probe. |
| **Phase 2: Streaming Corpus Synthesis & Decontamination Audit** | `4–6 h` | Build Entigraph 2025–Nov 2026 World Knowledge Q&A, MLIR/CIRCT mutation pairs, VeriThoughts/CodeV-R1/PyraNet-Expert HDL shards, Fable-5.1 dual-mode CoT, and SWE/Terminal sibling manifests into `RollingShardCache`; pass **0% canary/repo overlap audit** against all 7 frontier benchmark suites. |
| **Phase 3: Stage 1 — Full Knowledge & Multi-Domain Skill SFT** | `16–22 h` | Full-parameter split-memory NVFP4-QAT + `ApolloMergedOptimizer` + `COAT` FP8 training over ~215M tokens (Entigraph World Knowledge + Fable-5.1 CoT + Terminal/SWE/MLIR/HDL/STEM + 15% Arc Pro B50 multimodal grounding); atomic upload to private `-checkpoints` repo. |
| **Phase 4: Stage 2 — De-Wooding, Vigorous Peer Voice, & Anti-Slop FTPO** | `5–7 h` | Sample on-policy completions from Stage-1 checkpoint; build `auto-antislop` + De-Wooding pairs + `Human-Like-DPO`; run token-level **FTPO + ORPO** alignment; verify `slop_prob` drop, zero corporate lecturing, and `0%` coding/math regression. |
| **Phase 5: Stage 3 — Self-Distilling GUARD RSI Round 1** | `8–11 h` | Launch vLLM NVFP4 actor on Blackwell + semantic/slop judge on Arc Pro B50 + Docker/MLIR/EDA CPU sandboxes; evolve GUARD harness v1 under Soft-HURT gate (`λ_hurt = 2.5`); context-distill winning trajectories into Gemma 4.1 weights + quick FTPO guard. |
| **Phase 6: Stage 4 — Self-Distilling GUARD RSI Round 2** | `8–11 h` | Curriculum-hardened second GUARD RSI round over unsolved frontier tail items with Round-1 mastered rules pinned; context-distill Round-2 trajectories into final Gemma 4.1 weights; export calibrated `nvidia-modelopt` NVFP4 package. |
| **Phase 7: Full 7-Track Frontier Benchmark Audit & Public HF Release** | `4–8 h` | Run clean zero-contamination evaluations across **Terminal-Bench 4.1**, **HLE-Verified & HLE-Rolling**, **SWE-bench Verified**, **MLIRBench**, **SWE-Bench Pro**, **DeepSWE**, and **NVIDIA CVDP + VerilogEval v2** (comparing base `nvidia/Gemma-4-26B-A4B-NVFP4` vs `Gemma 4.1 26B-A4B NVFP4` standalone and with evolved GUARD harness); publish public `<hf_user>/Gemma-4.1-26B-A4B-NVFP4` with ground-truth scorecard & SHA256 release receipt. |
