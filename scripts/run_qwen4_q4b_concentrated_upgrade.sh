#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints

stop_gpu_servers() {
  echo "[Q4B] Cleanly stopping any GPU compute processes..."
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

echo "=== Q4B STEP 1: Curate Concentrated Zero-Contamination Q4-B Shards (HFE + Anti-Overthink + Chip<->PCB + Math/Physics + InterEGR + GUARD R1/R2) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/curate_qwen4_q4b_concentrated_shards.py \
  --base-shards-dir work/qwen4_q2_v2_super_shards \
  --guard-rsi-dir work/qwen4_guard_rsi \
  --out-dir work/qwen4_q4b_concentrated_shards \
  --num-shards 8 \
  --seed 41099

echo "=== Q4B STEP 2: Stop vLLM & Verify SSD Ceiling (<= 350 GB) ==="
stop_gpu_servers
du -sh work

echo "=== Q4B STEP 3: Surgical Stage-1B Concentrated RSI (AsymLoop-64 loop_lr_mult=25x + Dual-Anchor SpecLoop-MP + L31 Voice Guard) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --resume-ckpt work/checkpoints/qwen4_q3_stage2_voice_v3 \
  --save-ckpt work/checkpoints/qwen4_q4b_stage1b_asym64 \
  --report-out work/reports/QWEN4_PHASE_Q4B_STAGE1B_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 24 \
  --grad-accum 4 \
  --max-seq-len 1792 \
  --lr 8e-6 \
  --expert-lr 5e-6 \
  --loop-lr-mult 25.0 \
  --warmup-steps 3 \
  --save-every 12 \
  --loop64-prob 0.65 \
  --seed 41099

echo "=== Q4B STEP 4: Surgical Stage-2B Anti-Overthinking + Gemini-4 Voice v3 ORPO/FTPO/SLAP (Native 40L Fast Path) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --resume-ckpt work/checkpoints/qwen4_q4b_stage1b_asym64 \
  --save-ckpt work/checkpoints/qwen4_q4b_stage2b_final \
  --report-out work/reports/QWEN4_PHASE_Q4B_STAGE2B_VOICE_OVERTHINK_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 20 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 6e-6 \
  --expert-lr 4e-6 \
  --seed 41099

echo "=== Q4B STEP 5: Upgraded DSpark + FR-Spec 32K Dense Hidden+KL Distillation (240 steps) & AsymLoop-64 Eval ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_q4b_stage2b_final \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 240 \
  --anchors-per-doc 24 \
  --lr 8e-4 \
  --block-size 8

PYTHONPATH=src:. .venv-qwen4/bin/python scripts/eval_qwen4_asymloop64_specloop_dspark.py \
  --surgical-ckpt work/checkpoints/qwen4_q4b_stage2b_final \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-json work/reports/QWEN4_Q4B_ASYMLOOP64_SPECLOOP_DSPARK_EVAL.json

echo "=== Q4B STEP 6: Final Zero-Drift modelopt_mixed vLLM Export (Overwriting Single Export Slot -> SSD <= 350 GB) ==="
rm -rf work/checkpoints/qwen4_q4b_stage1b_asym64
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_q4b_stage2b_final \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_PHASE_Q4B_EXPORT_REPORT.json
du -sh work

echo "=== Q4B STEP 7: Final Post-Q4B Complete Zero-Contamination Benchmarks on Hot-Swapped vLLM MTP-3 ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh work/export_qwen4_omni_rsi_nvfp4 post_q4b 0

echo "=== PHASE Q4-B CONCENTRATED MULTI-DISCIPLINARY UPGRADE COMPLETE! ==="
