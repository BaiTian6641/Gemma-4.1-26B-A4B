# AGENTS.md — Context-Compression & Session-Recovery Contract

> **READ FIRST ON EVERY NEW OR COMPACTED SESSION**: This repository is engineered so zero architectural context, dataset decisions, or runtime progress is ever lost across `/compact` or session restarts.

## 1. Authoritative State & Design Files (Read in Order)

1. **[STATE.json](STATE.json)** — Live machine-readable milestone, stage cursor, disk accounting, checkpoint commit receipts, and benchmark scorecard ledger.
2. **[docs/DESIGN_TRACKER.md](docs/DESIGN_TRACKER.md)** — All 10 locked `/grill-me` design decisions and verified workstation hardware probes.
3. **[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)** — Full hardware memory map, NVFP4-QAT + APOLLO + COAT math, Dual-GPU Arc Pro B50 IPC spec, 350 GB disk-rolling ledger, and Google GUARD RSI self-distillation architecture.
4. **[docs/DATASET_CATALOG.md](docs/DATASET_CATALOG.md)** — Exact Hugging Face repository IDs, revisions, canary exclusion hashes, token caps (~250M total tokens), and decontamination gates.
5. **[configs/campaign_workstation_blackwell_b50_nvfp4.json](configs/campaign_workstation_blackwell_b50_nvfp4.json)** — Declarative workstation campaign configuration.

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
7. **Sharp `<think>`, Neon-Calibrated Natural Conversational Voice (Zero Distillation), & Zero Wooden Defense**:
   - **Strict Zero Teacher Distillation**: Never sample or distill outputs from Gemini 4 Neon; develop its natural conversational feel purely via open human dialogue corpora, Gemma 4.1 on-policy self-contrastive rewrites, and explicit cadence/steerability rubrics.
   - Pair dual-mode Fable-5.1 `<think>` (70% thinking / 30% fast direct) with a **Neon-calibrated external voice**: plain, grounded, low-hype natural directness, proportional conversational pacing, frictionless mid-task steerability (no groveling apologies or sycophantic *"Great question!"* openers), on-policy `auto-antislop` FTPO, and warm peer-like helpfulness without `"As an AI..."` disclaimers or moralizing lectures (silent hard-floor sanity only on CSAM/CBRN), tracked quantitatively via the 5-axis `ConversationalFeelTracker`.
8. **Update `STATE.json` at Every Gate**: Whenever a phase, qualification run, stage checkpoint, GUARD RSI round, or benchmark completes, atomically update `STATE.json` and commit so state survives context compression.
