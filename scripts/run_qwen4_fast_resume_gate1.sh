#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints

stop_gpu_servers() {
  echo "[FastGate1] Cleanly stopping any GPU compute processes..."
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

stop_gpu_servers
test -f work/checkpoints/qwen4_clean_stage1_asym64/surgical_manifest.json || {
  echo "[FastGate1] ERROR: Missing saved Stage-1 checkpoint work/checkpoints/qwen4_clean_stage1_asym64!"
  exit 1
}
du -sh work

echo "=== STEP 3 (UPGRADED: Triton 3.9.0 + In-Place RTX 5070 Ti L12..L39 + F.grouped_mm + Async Pinned D2H): Clean Stage-2 (20 steps) ==="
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

echo "=== STEP 4 (UPGRADED): DSpark + FR-Spec 32K Dense Hidden+KL Distillation (240 steps) & AsymLoop-64 Eval ==="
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

echo "=== STEP 6: Hot-Swap Upgraded Clean Model into vLLM MTP-3 & Run Complete Zero-Contamination Gate-1 Benchmarks ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh work/export_qwen4_omni_rsi_nvfp4 clean_v1 0

echo "=== FAST GATE-1 VERIFICATION COMPLETE! READY FOR 300-400 STEP SCALE-UP! ==="
