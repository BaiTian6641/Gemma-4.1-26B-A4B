#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints work/qwen4_guard_rsi

stop_gpu_servers() {
  echo "[V4-Super-Omni] Cleanly stopping GPU compute processes..."
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u || true)"
  if [[ -n "${pids}" ]]; then
    for pid in ${pids}; do kill -TERM "${pid}" 2>/dev/null || true; done
    sleep 4
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u || true)"
    if [[ -n "${pids}" ]]; then
      for pid in ${pids}; do kill -KILL "${pid}" 2>/dev/null || true; done
      sleep 2
    fi
  fi
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
}

echo "[$(date)] === V4 STEP 0: Pre-Flight Disk Check & Curate Zero-Contamination v4_super_omni Shards ==="
test -f work/checkpoints/qwen4_v3_neuro_omni_final/surgical_manifest.json || {
  echo "[V4-Super-Omni] ERROR: Missing work/checkpoints/qwen4_v3_neuro_omni_final!"
  exit 1
}
du -sh work
PYTHONPATH=src .venv-qwen4/bin/python scripts/curate_qwen4_v4_super_shards.py \
  --base-shards-dir work/qwen4_q2_v2_super_shards \
  --guard-rsi-dir work/qwen4_guard_rsi \
  --hle-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json \
  --out-dir work/qwen4_v4_super_omni_shards \
  --num-shards 8 \
  --seed 44026

echo "[$(date)] === V4 STEP 1: Stop vLLM & Run Full 19/19 Dual-Blackwell GPU Pytest Gates (Gate 1..11!) ==="
stop_gpu_servers
PYTHONPATH=src .venv-qwen4/bin/pytest -q tests/test_qwen4_neuro_tripeak_loop.py

echo "[$(date)] === V4 STEP 2 (Stage-1A): 110 Steps @ max_seq_len=2560 (Subspace A Core STEM/Silicon/Code, 128/256 Retained) ==="
rm -rf work/checkpoints/qwen4_v4_stage1a work/checkpoints/qwen4_v4_stage1b
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_v4_super_omni_shards \
  --resume-ckpt work/checkpoints/qwen4_v3_neuro_omni_final \
  --save-ckpt work/checkpoints/qwen4_v4_stage1a \
  --report-out work/reports/QWEN4_V4_STAGE1A_REPORT.json \
  --preload-core-to-cuda1 \
  --subspace-round 0 \
  --enable-plan-peak \
  --mp-micro-iters 4 \
  --steps 110 \
  --grad-accum 4 \
  --max-seq-len 2560 \
  --lr 4.5e-6 \
  --expert-lr 3.0e-6 \
  --loop-lr-mult 20.0 \
  --warmup-steps 10 \
  --save-every 55 \
  --loop64-prob 0.50 \
  --seed 45101
du -sh work

echo "[$(date)] === V4 STEP 3 (Stage-1B): 70 Steps @ max_seq_len=2560 (Subspace C Embedded/UW/Web/Multimodal Polish) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_v4_super_omni_shards \
  --resume-ckpt work/checkpoints/qwen4_v4_stage1a \
  --save-ckpt work/checkpoints/qwen4_v4_stage1b \
  --report-out work/reports/QWEN4_V4_STAGE1B_REPORT.json \
  --preload-core-to-cuda1 \
  --subspace-round 2 \
  --enable-plan-peak \
  --mp-micro-iters 4 \
  --steps 70 \
  --grad-accum 4 \
  --max-seq-len 2560 \
  --lr 3.5e-6 \
  --expert-lr 2.2e-6 \
  --loop-lr-mult 15.0 \
  --warmup-steps 8 \
  --save-every 35 \
  --loop64-prob 0.50 \
  --seed 45102
rm -rf work/checkpoints/qwen4_v4_stage1a
du -sh work

echo "[$(date)] === V4 STEP 4 (Stage-2 Tier-Conditioned ORPO): 40 Steps @ max_seq_len=2048 (42% Tier-0/Voice + 58% Tier-3 Deep-CoT!) ==="
rm -rf work/checkpoints/qwen4_v4_super_omni_final
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_v4_super_omni_shards \
  --resume-ckpt work/checkpoints/qwen4_v4_stage1b \
  --save-ckpt work/checkpoints/qwen4_v4_super_omni_final \
  --report-out work/reports/QWEN4_V4_STAGE2_REPORT.json \
  --preload-core-to-cuda1 \
  --subspace-round 0 \
  --steps 40 \
  --grad-accum 4 \
  --max-seq-len 2048 \
  --lr 2.5e-6 \
  --expert-lr 1.5e-6 \
  --seed 45103
rm -rf work/checkpoints/qwen4_v4_stage1b
du -sh work

echo "[$(date)] === V4 STEP 5: Stabilized DSpark FR-Spec 32K (320 Steps, grad_accum=4, lr=3e-4) + TriPeak-4iter Eval ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_v4_super_omni_final \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 320 \
  --grad-accum 4 \
  --warmup-steps 32 \
  --anchors-per-doc 24 \
  --lr 3e-4 \
  --block-size 8

PYTHONPATH=src:. .venv-qwen4/bin/python scripts/eval_qwen4_asymloop64_specloop_dspark.py \
  --surgical-ckpt work/checkpoints/qwen4_v4_super_omni_final \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-json work/reports/QWEN4_V4_SUPER_OMNI_TRIPEAK_LOOP_EVAL.json

echo "[$(date)] === V4 STEP 6: Final Shared-w13 Zero-Drift vLLM Export (128/256 Specialized + 128/256 Frozen) ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_v4_super_omni_final \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_V4_SUPER_OMNI_EXPORT_REPORT.json
du -sh work

echo "[$(date)] === V4 STEP 7: Complete ALL 8 Zero-Contamination Benchmarks (`v4_super_omni`) ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh \
  work/export_qwen4_omni_rsi_nvfp4 v4_super_omni 0

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_esp32_mcu.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v4_super_omni \
  --out-json work/reports/QWEN4_V4_SUPER_OMNI_ESP32_MCU.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_hle_verified_rolling.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v4_super_omni \
  --n-verified 64 \
  --n-rolling 36 \
  --max-tokens 12288 \
  --concurrency 4 \
  --out-json work/reports/QWEN4_V4_SUPER_OMNI_HLE_VERIFIED_ROLLING.json \
  --export-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json

echo "[$(date)] === V4 STEP 8: Update Public HuggingFace Open-Weights (TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4 -> v4_super_omni) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/publish_qwen4_hf_open_weights.py \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --reports-dir work/reports \
  --repo-id TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4 \
  --tag v4_super_omni \
  --receipt-out work/reports/QWEN4_V4_HF_OPEN_WEIGHTS_PUBLISH_RECEIPT.json

du -sh work
echo "[$(date)] === V4 SUPER-OMNI QWEN4 FULL PIPELINE + BENCHMARKS + PUBLIC HF UPDATE COMPLETE! ==="
