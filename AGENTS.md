# AGENTS.md — Context-Compression & Session-Recovery Contract

> **READ FIRST ON EVERY NEW OR COMPACTED SESSION**: This repository is engineered so zero architectural context, dataset decisions, or runtime progress is ever lost across `/compact` or session restarts.

## 1. Authoritative State & Design Files (Read in Order)

1. **[STATE.json](STATE.json)** — Live machine-readable milestone, stage cursor, disk accounting, checkpoint commit receipts, `v6_inkling_loop_rsi` telemetry, and `v6.1` interdisciplinary R&D roadmap.
2. **[docs/DESIGN_TRACKER.md](docs/DESIGN_TRACKER.md)** — All 26 locked architectural decisions (`Q1–Q26`) and verified Dual-Blackwell hardware probes.
3. **[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)** — Full hardware memory map, `v0.1 -> v6 -> v6.1` campaign progression, and cross-disciplinary synthesis roadmap.
4. **[docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md](docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md)** & **[docs/IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md](docs/IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md)** — Strict two-layer orthogonal acceleration (`Layer 1: Depth-Axis SpecLoop` for multi-pass prefill/verify compute $\otimes$ `Layer 2: Token-Axis DFlash+DSpark+FR-Spec` for decode bandwidth) + IEEE mathematical proofs & `SM120` kernel cliff fixes.
5. **[docs/MULTIMODAL_CHIP_LAYOUT_RSI_PLAN.md](docs/MULTIMODAL_CHIP_LAYOUT_RSI_PLAN.md)** & **[docs/PROCESSOR_ACCELERATOR_ARCH_RSI_PLAN.md](docs/PROCESSOR_ACCELERATOR_ARCH_RSI_PLAN.md)** — Full-stack first-principles silicon RSI (`Architecture -> Verilator RTL -> Physical PnR`): `OoOCoreAnalyticalModel` / `AcceleratorDataflowSimulator` / `CoherenceConsistencyVerifier` / `NoCChipletAnalyticalModel` (`A1..A7`) + `TorchPlaceSurrogate` on `RTX 5070 Ti` + `OpenROAD/OpenSTA` (`G1..G5` + Shift-Left retiming + KKT/Rent isomorphisms) + `Top-16/128` expert isolation, zero rote DEF or spec-sheet trivia.
6. **[docs/UWMADISON_COMM_ETHICS_RSI_PLAN.md](docs/UWMADISON_COMM_ETHICS_RSI_PLAN.md)** — UW-Madison `ESL 118` + `InterEGR 397` generative torture-test & global supervisory `"监管 RSI"` (`InterEGRSupervisoryGovernor`).
7. **[docs/WEB_RESEARCH_RSI_PLAN.md](docs/WEB_RESEARCH_RSI_PLAN.md)** — Live web search, multi-source triangulation, disinformation/prompt-injection defense, and `BenchmarkContaminationFirewall` (`src/gemma41/web_research_rsi.py`).
8. **[docs/CROSS_REPO_LOOP60_EXTRACTION.md](docs/CROSS_REPO_LOOP60_EXTRACTION.md)** — Cross-pollination with sibling repo `https://github.com/BaiTian6641/Qwen3.6-35B-A3B-Loop60` (architecture ablations completed & `D-LSA` confirmed working; stalled only on full training).
9. **[docs/DATASET_CATALOG.md](docs/DATASET_CATALOG.md)** & **[configs/campaign_workstation_blackwell_b50_nvfp4.json](configs/campaign_workstation_blackwell_b50_nvfp4.json)** — Corpus IDs, decontamination gates, and workstation config.

## 2. Non-Negotiable Project Invariants

1. **Zero Secret Exposure**: Read `HF_TOKEN` strictly from environment/stdin; never echo, log, or write tokens into files, git history, or command arguments.
2. **Hard 350 GB Workstation SSD Ceiling**: On `baitian6641@192.168.8.235` (`fedora-ms-02-ultra`), total project disk usage (`work/`) MUST stay `<= 350 GB` (target peak `~230 GB`) via `RollingShardCache` + 2-slot local checkpoint rotation backed by private `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-checkpoints`.
3. **Full-Parameter Split-Memory NVFP4-QAT + APOLLO + COAT (No LoRA)**:
   - Warmstart directly from `nvidia/Gemma-4-26B-A4B-NVFP4` (`~14 GB`) with ModelOpt block-16 NVFP4 straight-through fake-quant in forward passes on RTX PRO 4000 Blackwell SFF (24 GB SM120).
   - Stream/page the 128 MoE expert banks via double-buffered pinned 62 GiB DDR5 while keeping Attention, Routers, Shared Experts, and COAT FP8 E4M3 activations hot in GDDR7.
   - Offload the `~550M` Vision Tower + async `ApolloMergedOptimizer` updates (in training) and parallel checklist/reward/slop judges (in GUARD RSI) to the **16 GB Intel Arc Pro B50 (`xpu:0` / OpenVINO `GPU.0`)** over `/dev/shm` `DualPinnedShmArena`.
4. **100% Zero-Contamination Official Benchmarks**:
   - Never train on `Terminal-Bench 4.1`, `lmms-lab/HLE-Verified`, `cais/hle-rolling`, `princeton-nlp/SWE-bench_Verified`, `mlirbench/MLIRBench`, `ScaleAI/SWE-bench_Pro`, `datacurve/deep-swe`, `nvidia/cvdp-benchmark-dataset`, `VerilogEval v2`, `tencent/ArtifactsBenchmark`, `OmniSVG/MMSVGBench`, or `bolangxian/AesBench`. Enforce canary & repository-level exclusion filters on every ingested record.
5. **4-Pillar Aesthetic Mastery + Closed-Loop Render Feedback (`RLRF`)**:
   - Optimize across Frontend/Web UI (`WebGen-Bench` train + anti-"AI purple gradient" OKLCH/APCA design systems), Symbolic SVG/DataViz (`VectorGym`), Procedural 3D & Studio Craft (`ThreeJS-3D-Scenes-v2` + `Spark-X2.6-VL` `CC0-1.0` OKLCH `v25` Vigorous Carved suite), and VLM Aesthetic Perception (`Q-Align` + Render-to-PNG Playwright/Resvg/SyncCraft visual critic on Arc Pro B50 during GUARD RSI).
6. **4-Level Deterministic MoE-Safe Dataset Shuffling (`WindowedSampleMixer` v2)**:
   - Enforce (1) pre-sharding cryptographic scatter-bucketing across all domains so every `4 GB` shard is globally stratified, (2) epoch-salted SHA256 shard & intra-window permutation across 8-shard active windows, (3) cross-sample mask-isolated sequence packing with anti-burstiness domain interleaving per `gradient_accumulation=16` step (preventing 128-expert router drift), and (4) `commit_optimizer_step` crash-rewind cursor exactness.
7. **Sharp `<think>`, Neighbor-Friend + UW-Madison `InterEGR 397` Voice, & Decoupled `OpenCode` Guidance**:
   - **Never Distill External Teacher Prose**: Never sample or distill prose from Gemini 4 Neon. User-provided `OpenCode` (`DeepSeek Flash`) endpoints may ONLY guide **sandbox-verified code/tool/speculative action states**, with 100% of external teacher prose/CoT masked & rewritten by Gemma 4.1 under `InterEGRSupervisoryGovernor` (`ESL 118` + `InterEGR 397` + 8-axis Neighbor-Friend voice) so robotic phrasing never enters weights.
   - **TDP-Aware Dual-Blackwell Compute Routing**: Prioritize **`RTX 5070 Ti` (`16 GB`, `350W`, `344.7 TFLOPS` MXFP8, `896 GB/s`)** as the Primary Compute Engine (`96–104/128` hot experts, `DFlash-DSpark` drafter, `SpecLoop`, `TorchPlaceSurrogate`), using `RTX PRO 4000 Blackwell SFF` (`24 GB`, `70W` TDP-capped) as the High-Capacity Memory/Backbone/KV Host (`262K` native `p-RoPE` ceiling now; verified `D-LSA` from `Qwen3.6-35B-A3B-Loop60` reserved for `1M+` expansion).
8. **Update `STATE.json` at Every Gate**: Whenever a phase, qualification run, stage checkpoint, GUARD RSI round, or benchmark completes, atomically update `STATE.json` and commit so state survives context compression.
