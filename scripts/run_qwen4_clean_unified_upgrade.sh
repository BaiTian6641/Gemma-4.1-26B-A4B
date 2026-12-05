#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints

stop_gpu_servers() {
  echo "[CleanUpgrade] Cleanly stopping any GPU compute processes..."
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
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}

echo "=== STEP 0: Clean Tainted Empty-Think Checkpoints & Verify SSD Ceiling (<= 350 GB) ==="
stop_gpu_servers
rm -rf work/checkpoints/qwen4_q3_stage1_asym64 work/checkpoints/qwen4_q3_stage2_voice_v3 work/checkpoints/qwen4_clean_stage1_asym64 work/checkpoints/qwen4_clean_stage2_final
du -sh work

echo "=== STEP 1: Curate Unified Zero-Contamination Shards (Frontier Math/Physics/Code/Silicon + HFE 8x4 + Anti-Overthink + Chip<->PCB + InterEGR + GUARD R1) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/curate_qwen4_q4b_concentrated_shards.py \
  --base-shards-dir work/qwen4_q2_v2_super_shards \
  --guard-rsi-dir work/qwen4_guard_rsi \
  --out-dir work/qwen4_q4b_concentrated_shards \
  --num-shards 8 \
  --seed 41099

echo "=== STEP 2: Clean Stage-1 from Base Qwen4-35B-A3B-NVFP4 (Exact reasoning_content Template + AsymLoop-64 loop_lr_mult=25x + Dual-Anchor SpecLoop-MP + L31 Voice Guard) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --save-ckpt work/checkpoints/qwen4_clean_stage1_asym64 \
  --report-out work/reports/QWEN4_CLEAN_STAGE1_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 48 \
  --grad-accum 4 \
  --max-seq-len 1792 \
  --lr 1.0e-5 \
  --expert-lr 6.0e-6 \
  --loop-lr-mult 25.0 \
  --warmup-steps 5 \
  --save-every 16 \
  --loop64-prob 0.60 \
  --seed 41100

echo "=== STEP 3: Clean Stage-2 (Balanced Dual-Track ORPO+FTPO+SLAP: Fast-Path Gemini-4 Voice [think=False] + Crisp Anti-Overthink Reasoning [think=True]) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --resume-ckpt work/checkpoints/qwen4_clean_stage1_asym64 \
  --save-ckpt work/checkpoints/qwen4_clean_stage2_final \
  --report-out work/reports/QWEN4_CLEAN_STAGE2_VOICE_OVERTHINK_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 20 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 6.0e-6 \
  --expert-lr 4.0e-6 \
  --seed 41100

echo "=== STEP 4: Upgraded DSpark + FR-Spec 32K Dense Hidden+KL Distillation (240 steps) & AsymLoop-64 Eval ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_clean_stage2_final \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 240 \
  --anchors-per-doc 24 \
  --lr 8e-4 \
  --block-size 8

PYTHONPATH=src:. .venv-qwen4/bin/python scripts/eval_qwen4_asymloop64_specloop_dspark.py \
  --surgical-ckpt work/checkpoints/qwen4_clean_stage2_final \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-json work/reports/QWEN4_CLEAN_ASYMLOOP64_SPECLOOP_DSPARK_EVAL.json

echo "=== STEP 5: Zero-Drift Shared-w13-Scale modelopt_mixed vLLM Export ==="
rm -rf work/checkpoints/qwen4_clean_stage1_asym64
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_clean_stage2_final \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_CLEAN_EXPORT_REPORT.json
du -sh work

echo "=== STEP 6: Hot-Swap Upgraded Clean Model into vLLM MTP-3 & Run Complete Zero-Contamination Benchmarks ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh work/export_qwen4_omni_rsi_nvfp4 clean_v1 0

echo "=== CLEAN UNIFIED QWEN4-35B-A3B-OMNI-RSI UPGRADE & VERIFICATION COMPLETE! ==="
