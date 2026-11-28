# Gemma 4.1 26B-A4B NVFP4

Full-parameter split-memory **NVFP4-QAT + APOLLO + COAT** knowledge/skill upgrade, **4-Pillar Aesthetic `RLRF` & FTPO Anti-Slop / Zero-Wood Human Style** alignment, **4-Level MoE-Safe Dataset Shuffling (`WindowedSampleMixer` v2)**, and **Google GUARD Self-Distilling Recursive Self-Improvement (RSI)** pipeline transforming `nvidia/Gemma-4-26B-A4B-NVFP4` into **`Gemma 4.1 26B-A4B NVFP4`**.

Engineered specifically for a dual-GPU workstation (**NVIDIA RTX PRO 4000 Blackwell SFF 24 GB GDDR7** + **Intel Arc Pro B50 16 GB GDDR6** + **62 GiB DDR5** + **Arrow Lake-S CPU**) within a strict **350 GB NVMe rolling-disk envelope**.

## Tracked Architecture & State Documents

- **[AGENTS.md](AGENTS.md)** — Session & context-compression recovery contract and hard project invariants.
- **[STATE.json](STATE.json)** — Machine-readable phase cursor, disk ledger, checkpoint receipts, and benchmark scorecards.
- **[docs/MASTER_PLAN.md](docs/MASTER_PLAN.md)** — Complete hardware memory map, NVFP4-QAT + APOLLO + COAT design, Arc Pro B50 `/dev/shm` IPC architecture, 350 GB disk-rolling spec, and 2-round Self-Distilling GUARD RSI blueprint.
- **[docs/DATASET_CATALOG.md](docs/DATASET_CATALOG.md)** — Pinned 2026 dataset catalog (~250M top-percentile tokens) and 100% zero-contamination held-out frontier benchmark rules.
- **[docs/DESIGN_TRACKER.md](docs/DESIGN_TRACKER.md)** — Hardware discovery facts and all 10 locked `/grill-me` design decisions.
- **[configs/campaign_workstation_blackwell_b50_nvfp4.json](configs/campaign_workstation_blackwell_b50_nvfp4.json)** — Declarative workstation campaign specification.

## Frontier Evaluation Suite (0% Training Overlap)

1. **Terminal-Bench 4.1** (`harborframework/terminal-bench@v4.1.0`)
2. **HLE-Verified & HLE-Rolling** (`lmms-lab/HLE-Verified`, `cais/hle-rolling`)
3. **SWE-bench Verified** (`princeton-nlp/SWE-bench_Verified`)
4. **MLIRBench** (`mlirbench/MLIRBench`)
5. **SWE-Bench Pro** (`ScaleAI/SWE-bench_Pro`)
6. **DeepSWE** (`datacurve/deep-swe`)
7. **HDL / RTL Suite**: **NVIDIA CVDP** (`nvidia/cvdp-benchmark-dataset`) & **VerilogEval v2** (`NVlabs/verilog-eval`)
8. **Aesthetic Interactive & Visual Suite**: **ArtifactsBench** (`tencent/ArtifactsBenchmark`), **MMSVGBench** (`OmniSVG/MMSVGBench`), & **AesBench** (`bolangxian/AesBench`)
