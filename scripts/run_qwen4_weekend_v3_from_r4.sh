#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints work/qwen4_guard_rsi

stop_gpu_servers() {
  echo "[Weekend-V3-Turbo] Cleanly stopping GPU compute processes..."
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

echo "[$(date)] === PRE-FLIGHT: Verify Intact R3 Checkpoint & R4 Anti-Overfitting Shards ==="
test -f work/checkpoints/qwen4_v3_r3_final/surgical_manifest.json || {
  echo "[Weekend-V3-Turbo] ERROR: Missing work/checkpoints/qwen4_v3_r3_final!"
  exit 1
}
test -f work/qwen4_v3_neuro_rsi_r4_shards/shard_000.jsonl || {
  echo "[Weekend-V3-Turbo] ERROR: Missing work/qwen4_v3_neuro_rsi_r4_shards!"
  exit 1
}
rm -rf work/checkpoints/qwen4_v3_r4_stage1
du -sh work

echo "[$(date)] === STEP 6 (W5-TURBO): Round-4 Stage-1 (200 Steps, Subspace C = 128/256 Experts, 3.5x Turbo + 1.2e-3 Gate LR!) ==="
stop_gpu_servers
EXTRA_R4=()
if [[ -s work/qwen4_guard_rsi/round_4_distill.jsonl ]]; then
  EXTRA_R4=(--extra-distill-jsonl work/qwen4_guard_rsi/round_4_distill.jsonl --extra-distill-ratio 0.18)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_v3_neuro_rsi_r4_shards \
  --resume-ckpt work/checkpoints/qwen4_v3_r3_final \
  --save-ckpt work/checkpoints/qwen4_v3_r4_stage1 \
  --report-out work/reports/QWEN4_V3_R4_STAGE1_REPORT.json \
  --preload-core-to-cuda1 \
  --subspace-round 2 \
  --enable-plan-peak \
  --mp-micro-iters 4 \
  --steps 200 \
  --grad-accum 4 \
  --max-seq-len 1792 \
  --lr 6.0e-6 \
  --expert-lr 4.0e-6 \
  --loop-lr-mult 25.0 \
  --warmup-steps 12 \
  --save-every 50 \
  --loop64-prob 0.65 \
  --seed 44101 \
  "${EXTRA_R4[@]}"

# Rotate old scaleup_v2 slot now that R3 and R4_stage1 are both safely saved (2-slot rotation <= 265G << 350G!)
rm -rf work/checkpoints/qwen4_scaleup_v2_final
du -sh work

echo "[$(date)] === STEP 7 (W5-TURBO): Round-4 Dual-Length Stage-2 (36 Steps -> Final v3_neuro_omni Checkpoint) ==="
ORPO_EXTRA=()
if [[ -s work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl ]]; then
  ORPO_EXTRA=(--orpo-extra-jsonl work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_v3_neuro_rsi_r4_shards \
  --resume-ckpt work/checkpoints/qwen4_v3_r4_stage1 \
  --save-ckpt work/checkpoints/qwen4_v3_neuro_omni_final \
  --report-out work/reports/QWEN4_V3_R4_STAGE2_REPORT.json \
  --preload-core-to-cuda1 \
  --subspace-round 2 \
  --steps 36 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 3.0e-6 \
  --expert-lr 1.8e-6 \
  --seed 44102 \
  "${ORPO_EXTRA[@]}"

rm -rf work/checkpoints/qwen4_v3_r4_stage1 work/checkpoints/qwen4_v3_r3_final
du -sh work

echo "[$(date)] === STEP 8 (W5-TURBO): Residual-Aligned DSpark FR-Spec 32K (400 Steps) & Q28.1 BiCortical TriPeak-4iter Eval ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_v3_neuro_omni_final \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 400 \
  --anchors-per-doc 24 \
  --lr 8e-4 \
  --block-size 8

PYTHONPATH=src:. .venv-qwen4/bin/python scripts/eval_qwen4_asymloop64_specloop_dspark.py \
  --surgical-ckpt work/checkpoints/qwen4_v3_neuro_omni_final \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-json work/reports/QWEN4_V3_NEURO_OMNI_TRIPEAK_LOOP_EVAL.json

echo "[$(date)] === STEP 9 (W5-TURBO): Final Shared-w13 Zero-Drift modelopt_mixed vLLM Export (128/256 Specialized + 128/256 Frozen) ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_v3_neuro_omni_final \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_V3_NEURO_OMNI_EXPORT_REPORT.json
du -sh work

echo "[$(date)] === STEP 10 (W6): Complete Final Zero-Contamination Benchmark Suite (ALL 8 Suites!) ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh \
  work/export_qwen4_omni_rsi_nvfp4 v3_neuro_omni 0

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_esp32_mcu.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v3_neuro_omni \
  --out-json work/reports/QWEN4_V3_NEURO_OMNI_ESP32_MCU.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_hle_verified_rolling.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v3_neuro_omni \
  --n-verified 64 \
  --n-rolling 36 \
  --max-tokens 12288 \
  --concurrency 4 \
  --out-json work/reports/QWEN4_V3_NEURO_OMNI_HLE_VERIFIED_ROLLING.json \
  --export-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json

echo "[$(date)] === STEP 11 (W7): Open-Weights HuggingFace Publication (TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/publish_qwen4_hf_open_weights.py \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --reports-dir work/reports \
  --repo-id TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4 \
  --tag v3_neuro_omni \
  --receipt-out work/reports/QWEN4_HF_OPEN_WEIGHTS_PUBLISH_RECEIPT.json

du -sh work
echo "[$(date)] === WEEKEND AUTONOMOUS V3 TURBO NEURO-OMNI RSI + BENCHMARKS + OPEN-WEIGHTS HF RELEASE COMPLETE! ==="
