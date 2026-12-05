#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_DEFAULT_FP_FUSION=1
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/checkpoints work/qwen4_guard_rsi

stop_gpu_servers() {
  echo "[ScaleUp-v2] Cleanly stopping GPU compute processes..."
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

wait_for_vllm() {
  for i in $(seq 1 110); do
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "[ScaleUp-v2] vLLM MTP-3 server is READY!"
      return 0
    fi
    sleep 3
  done
  echo "[ScaleUp-v2] ERROR: vLLM failed to become ready in 330s!" >&2
  return 1
}

echo "[$(date)] === STEP 0: Wait for any finishing Gate-1 eval process & verify checkpoint ==="
while pgrep -f "eval_verilogeval_openai.py" >/dev/null 2>&1; do
  sleep 5
done
test -f work/checkpoints/qwen4_clean_stage2_final/surgical_manifest.json || {
  echo "[ScaleUp-v2] ERROR: Missing work/checkpoints/qwen4_clean_stage2_final!"
  exit 1
}
du -sh work

echo "[$(date)] === STEP 1: GUARD RSI Round-2 + 100% On-Policy Anti-Overthinking / HFE / Chip<->PCB Harvest on Live clean_v1 ==="
if ! curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
  stop_gpu_servers
  nohup env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/serve_qwen4_vllm_maxperf.sh work/export_qwen4_omni_rsi_nvfp4 qwen4-35b-a3b-nvfp4 8000 \
    > work/logs/vllm_qwen4_harvest_r2.log 2>&1 < /dev/null &
  wait_for_vllm
fi

PYTHONPATH=src .venv-qwen4/bin/python scripts/run_qwen4_dualmode_guard_rsi.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --round-idx 2

PYTHONPATH=src .venv-qwen4/bin/python scripts/harvest_qwen4_q4b_onpolicy_overthink.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --out-jsonl work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl

echo "[$(date)] === STEP 2: Re-Curate Zero-Contamination Concentrated Shards (Merging GUARD R1 + R2 + On-Policy Pairs) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/curate_qwen4_q4b_concentrated_shards.py \
  --base-shards-dir work/qwen4_q2_v2_super_shards \
  --guard-rsi-dir work/qwen4_guard_rsi \
  --out-dir work/qwen4_q4b_concentrated_shards \
  --num-shards 8 \
  --seed 42100

echo "[$(date)] === STEP 3: Scale-Up Stage-1 (320 Steps on Triton 3.9.0 + In-Place RTX 5070 Ti L12..L39 + F.grouped_mm) ==="
stop_gpu_servers
EXTRA_DISTILL_ARGS=()
if [[ -s work/qwen4_guard_rsi/round_2_distill.jsonl ]]; then
  EXTRA_DISTILL_ARGS=(--extra-distill-jsonl work/qwen4_guard_rsi/round_2_distill.jsonl --extra-distill-ratio 0.20)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --resume-ckpt work/checkpoints/qwen4_clean_stage2_final \
  --save-ckpt work/checkpoints/qwen4_scaleup_v2_stage1 \
  --report-out work/reports/QWEN4_SCALEUP_V2_STAGE1_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 320 \
  --grad-accum 4 \
  --max-seq-len 1792 \
  --lr 8.0e-6 \
  --expert-lr 5.0e-6 \
  --loop-lr-mult 30.0 \
  --warmup-steps 16 \
  --save-every 64 \
  --loop64-prob 0.65 \
  --seed 42101 \
  "${EXTRA_DISTILL_ARGS[@]}"

# Rotate previous slot cleanly to maintain <= 350 GB SSD ceiling
rm -rf work/checkpoints/qwen4_clean_stage2_final
du -sh work

echo "[$(date)] === STEP 4: Scale-Up Dual-Track Stage-2 (48 Gentle Steps: Voice v3 + On-Policy Anti-Overthink ORPO+FTPO+SLAP) ==="
ORPO_EXTRA_ARGS=()
if [[ -s work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl ]]; then
  ORPO_EXTRA_ARGS=(--orpo-extra-jsonl work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_q4b_concentrated_shards \
  --resume-ckpt work/checkpoints/qwen4_scaleup_v2_stage1 \
  --save-ckpt work/checkpoints/qwen4_scaleup_v2_final \
  --report-out work/reports/QWEN4_SCALEUP_V2_STAGE2_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 48 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 4.0e-6 \
  --expert-lr 2.5e-6 \
  --seed 42102 \
  "${ORPO_EXTRA_ARGS[@]}"

rm -rf work/checkpoints/qwen4_scaleup_v2_stage1
du -sh work

echo "[$(date)] === STEP 5: Fixed DSpark FR-Spec 32K Distillation (360 Steps, Post-Mixer Scale-Aligned) & AsymLoop-64 Eval ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_scaleup_v2_final \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 360 \
  --anchors-per-doc 24 \
  --lr 8e-4 \
  --block-size 8

PYTHONPATH=src:. .venv-qwen4/bin/python scripts/eval_qwen4_asymloop64_specloop_dspark.py \
  --surgical-ckpt work/checkpoints/qwen4_scaleup_v2_final \
  --dspark-ckpt work/qwen4_dspark_sidecar/dspark_drafter_frspec32k.pt \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-json work/reports/QWEN4_SCALEUP_V2_ASYMLOOP64_DSPARK_EVAL.json

echo "[$(date)] === STEP 6: Zero-Drift Shared-w13-Scale modelopt_mixed vLLM Export ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_scaleup_v2_final \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_SCALEUP_V2_EXPORT_REPORT.json
du -sh work

echo "[$(date)] === STEP 7: Hot-Swap Final scaleup_v2 into vLLM MTP-3 & Run Complete Zero-Contamination Benchmark Suite ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh work/export_qwen4_omni_rsi_nvfp4 scaleup_v2 0

echo "[$(date)] === QWEN4-35B-A3B-OMNI-RSI STEP 2 FULL SCALE-UP (scaleup_v2) COMPLETE! ==="
