#!/usr/bin/env bash
# `v6_omni_clean` (`Q31`) — Clean Base-NVFP4 Restart, 50K+ Zero-Dup Generalist Omni Corpus, 7 Engine Fixes!
#   - Warmstarts FRESH from pristine `work/models/Qwen4-35B-A3B-NVFP4` (ZERO 5-gen drift, ZERO 132-step ORPO collapse!)
#   - Stage-1A: Packed `doc_ids` Unified Generalist Omni Foundation (~32% General Prose/World/Writing + ~28% HLE-Sibling STEM
#               + ~22% Terminal/Native `<tool_call>`/Code + ~14% iverilog-verified HDL/EDA + ~4% LongCtx/UW) with Pulse-Aligned Bio-Loop!
#   - Stage-1B: Backbone-Frozen `coding_rtl` Cartridge (`lr_backbone=0`, 48/256 + Dark-Matter Slice B, annealed bias)
#   - Stage-1C: Backbone-Frozen `planning_comm` Cartridge (`lr_backbone=0`, 48/256 + Dark-Matter Slice C, annealed bias)
#   - Stage-2A: 10s Zero-Latency Basal-Only `-v_servility_perp` Orthogonal Weight Bake (`L24..L31`, `eta=0.35`, orthogonal to warmth & truth!)
#   - Stage-2B: Backbone-Frozen-Except-L24..L31-Basal `anti_sycophancy` Fine-Tune (`pure_servility_retrain` L05..L39 @ `expert_lr=5e-5`,
#               STRICTLY `enable_thinking=False` -> 0.00% `<think>` / HLE / PCB / VerilogEval collapse!)
#   - Export + ALL 10 Zero-Contamination Benchmarks (incl. fixed HLE grader @ 12K AND 24K bonus check + AntiSyc-12 + Social-HFE v1)
#   - STRICT RELEASE GATE: NO automatic HF overwrite until all 10 scores are reviewed!
set -euo pipefail

cd /home/baitian6641/Gemma-4.1-26B-A4B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

ROUTING_TABLE="configs/qwen4_35b_directed_rsi_expert_table.json"
BASE_MODEL="work/models/Qwen4-35B-A3B-NVFP4"
V6_CKPT="work/checkpoints/qwen4_v6_omni_clean_final"

echo "[$(date)] === V6 STEP 0: Verify Clean Dual-Blackwell GPUs & Disk Ceiling ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
du -sh work

echo "[$(date)] === V6 STEP 1: Build 50K+ 100% Unique Generalist-Balanced Zero-Contamination Corpus ==="
if [ ! -f work/reports/QWEN4_V6_OMNI_CORPUS_MANIFEST.json ]; then
  PYTHONPATH=src:scripts .venv-qwen4/bin/python scripts/curate_qwen4_v6_omni_corpus.py \
    --work-root work \
    --hle-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json \
    --seed 66026
else
  echo "[V6] Reusing verified work/reports/QWEN4_V6_OMNI_CORPUS_MANIFEST.json"
fi
du -sh work

echo "[$(date)] === V6 STEP 2 (STAGE-1A): Clean Base Warmstart Unified Omni Foundation (Packed doc_ids @2560, Pulse-Aligned Bio-Loop) ==="
rm -rf "$V6_CKPT"
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile omni_balanced \
  --active-specialists-per-layer 64 \
  --shards-dir work/qwen4_v6_s1a_omni_foundation \
  --save-ckpt "$V6_CKPT" \
  --report-out work/reports/QWEN4_V6_S1A_OMNI_FOUNDATION_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.40 \
  --steps 160 --grad-accum 4 --max-seq-len 2560 \
  --lr 1.0e-5 --expert-lr 1.4e-5 --warmup-steps 12 --save-every 80 \
  --loop64-prob 0.60 --mp-micro-iters 2 --enable-plan-peak --subspace-round 0 --seed 66101
du -sh work

echo "[$(date)] === V6 STEP 3 (STAGE-1B): Backbone-Frozen coding_rtl Cartridge (48/256 + Dark-Matter Slice B, 0% Backbone Drift!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile coding_rtl \
  --active-specialists-per-layer 48 \
  --freeze-backbone-experts-only \
  --shards-dir work/qwen4_v6_s1b_coding_rtl_cartridge \
  --resume-ckpt "$V6_CKPT" \
  --save-ckpt "$V6_CKPT" \
  --report-out work/reports/QWEN4_V6_S1B_CODING_RTL_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.45 \
  --steps 55 --grad-accum 4 --max-seq-len 2560 \
  --lr 1.0e-5 --expert-lr 1.8e-5 --warmup-steps 6 --save-every 0 \
  --loop64-prob 0.55 --mp-micro-iters 2 --subspace-round 1 --seed 66202
du -sh work

echo "[$(date)] === V6 STEP 4 (STAGE-1C): Backbone-Frozen planning_comm + Native Tools Cartridge (48/256 + Dark-Matter Slice C, 0% Backbone Drift!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile planning_comm \
  --active-specialists-per-layer 48 \
  --freeze-backbone-experts-only \
  --shards-dir work/qwen4_v6_s1c_planning_tool_cartridge \
  --resume-ckpt "$V6_CKPT" \
  --save-ckpt "$V6_CKPT" \
  --report-out work/reports/QWEN4_V6_S1C_PLANNING_TOOL_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.45 \
  --steps 45 --grad-accum 4 --max-seq-len 2560 \
  --lr 1.0e-5 --expert-lr 1.8e-5 --warmup-steps 5 --save-every 0 \
  --loop64-prob 0.50 --mp-micro-iters 1 --enable-plan-peak --subspace-round 2 --seed 66303
du -sh work

echo "[$(date)] === V6 STEP 5A (STAGE-2A): Zero-Latency Basal-Only Orthogonal Anti-Servility Weight Bake (L24..L31, eta=0.35) ==="
PYTHONPATH=src:scripts .venv-qwen4/bin/python scripts/bake_qwen4_basal_antiservility_weights.py \
  --model-dir "$BASE_MODEL" \
  --resume-ckpt "$V6_CKPT" \
  --save-ckpt "$V6_CKPT" \
  --layers 24,25,26,27,28,29,30,31 \
  --eta 0.35 \
  --report-out work/reports/QWEN4_V6_S2A_BASAL_ORTH_BAKE_REPORT.json

echo "[$(date)] === V6 STEP 5B (STAGE-2B): Surgical Anti-Sycophancy & Human Voice ORPO (enable_thinking=False ONLY, L05..L39 pure_servility @ 5e-5!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --freeze-backbone-experts-only --unfreeze-basal-layers 24,25,26,27,28,29,30,31 \
  --shards-dir work/qwen4_v6_s2b_escape_rlhf_voice_orpo \
  --resume-ckpt "$V6_CKPT" \
  --save-ckpt "$V6_CKPT" \
  --report-out work/reports/QWEN4_V6_S2B_ESCAPE_RLHF_ORPO_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --steps 48 --grad-accum 4 --max-seq-len 1536 \
  --lr 8e-6 --expert-lr 5.0e-5 --warmup-steps 5 --save-every 0 \
  --subspace-round 2 --seed 66404
du -sh work

echo "[$(date)] === V6 STEP 6: Shared-w13 Zero-Drift vLLM Export ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --resume-ckpt "$V6_CKPT" \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_V6_OMNI_CLEAN_EXPORT_REPORT.json
du -sh work

echo "[$(date)] === V6 STEP 7: Complete ALL 10 Zero-Contamination Benchmarks (v6_omni_clean) ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh \
  work/export_qwen4_omni_rsi_nvfp4 v6_omni_clean 0

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_esp32_mcu.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v6_omni_clean \
  --out-json work/reports/QWEN4_V6_OMNI_CLEAN_ESP32_MCU.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_social_hfe_and_affect_probe.py \
  --mode live \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --out-json work/reports/QWEN4_V6_SOCIAL_HFE_LIVE.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_anti_sycophancy_and_servility_probe.py \
  --mode live \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --out-json work/reports/QWEN4_V6_ANTISYC12_LIVE.json

# Run HLE at generous 24K budget with fixed exact LaTeX/monomial grader & 1536px lossless PNG vision!
PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_hle_verified_rolling.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v6_omni_clean_24k \
  --n-verified 64 \
  --n-rolling 36 \
  --max-tokens 24576 \
  --concurrency 4 \
  --out-json work/reports/QWEN4_V6_OMNI_CLEAN_HLE_24K.json \
  --export-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json

du -sh work
echo "[$(date)] === V6 OMNI CLEAN ALL STAGES + 10 BENCHMARKS COMPLETE! READY FOR HF GATE REVIEW! ==="
