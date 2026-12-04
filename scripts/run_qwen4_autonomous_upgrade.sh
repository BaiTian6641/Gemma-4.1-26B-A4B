#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

stop_gpu_servers() {
  echo "[Pipeline] Cleanly stopping any GPU compute processes..."
  local pids
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u || true)"
  if [[ -n "${pids}" ]]; then
    for pid in ${pids}; do
      kill -TERM "${pid}" 2>/dev/null || true
    done
    sleep 4
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | sort -u || true)"
    if [[ -n "${pids}" ]]; then
      for pid in ${pids}; do
        kill -KILL "${pid}" 2>/dev/null || true
      done
      sleep 2
    fi
  fi
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
}

wait_for_vllm() {
  for i in $(seq 1 90); do
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "[Pipeline] vLLM MTP-3 server is READY!"
      return 0
    fi
    sleep 3
  done
  echo "[Pipeline] ERROR: vLLM failed to come up in 270s!" >&2
  tail -n 30 work/logs/vllm_qwen4_upgraded.log >&2 || true
  return 1
}

echo "=== STEP 1: Stop vLLM & Verify SSD Ceiling (<= 350 GB) ==="
stop_gpu_servers
du -sh work

echo "=== STEP 2: Phase Q3 Stage-1 (AsymLoop-64 + Dual-Anchor SpecLoop-MP + Matryoshka 40L/Asym64 + L31 Voice Guard) ==="
EXTRA_FLAG=()
if [[ -s work/qwen4_guard_rsi/round_1_distill.jsonl ]]; then
  EXTRA_FLAG=(--extra-distill-jsonl work/qwen4_guard_rsi/round_1_distill.jsonl --extra-distill-ratio 0.20)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --save-ckpt work/checkpoints/qwen4_q3_stage1_asym64 \
  --report-out work/reports/QWEN4_PHASE_Q3_STAGE1_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 60 \
  --grad-accum 4 \
  --max-seq-len 2048 \
  --lr 1.5e-5 \
  --expert-lr 1.0e-5 \
  --warmup-steps 6 \
  --save-every 20 \
  --loop64-prob 0.60 \
  "${EXTRA_FLAG[@]}"

echo "=== STEP 3: Phase Q3 Stage-2 (Full Gemini-4 Conversational Voice v3: ORPO + FTPO + SLAP on Native 40L Fast Path) ==="
ORPO_EXTRA_FLAG=()
if [[ -s work/qwen4_guard_rsi/onpolicy_voice_v3_pairs.jsonl ]]; then
  ORPO_EXTRA_FLAG=(--orpo-extra-jsonl work/qwen4_guard_rsi/onpolicy_voice_v3_pairs.jsonl)
fi
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --resume-ckpt work/checkpoints/qwen4_q3_stage1_asym64 \
  --save-ckpt work/checkpoints/qwen4_q3_stage2_voice_v3 \
  --report-out work/reports/QWEN4_PHASE_Q3_STAGE2_VOICE_V3_REPORT.json \
  --preload-core-to-cuda1 \
  --steps 24 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 8e-6 \
  --expert-lr 6e-6 \
  "${ORPO_EXTRA_FLAG[@]}"

echo "=== STEP 4: Distill Token-Axis DSpark + FR-Spec 32K Drafter on RTX 5070 Ti ==="
PYTHONPATH=src:. .venv-qwen4/bin/python scripts/train_qwen4_dspark_specloop.py \
  --surgical-ckpt work/checkpoints/qwen4_q3_stage2_voice_v3 \
  --shards-dir work/qwen4_q2_v2_super_shards \
  --out-dir work/qwen4_dspark_sidecar \
  --steps 60 \
  --block-size 8

echo "=== STEP 5: Zero-Copy Streaming modelopt_mixed vLLM Export ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --resume-ckpt work/checkpoints/qwen4_q3_stage2_voice_v3 \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_PHASE_Q3_EXPORT_REPORT.json
du -sh work

echo "=== STEP 6: Hot-Swap Upgraded Model into vLLM MTP-3 & Run Post-Q3 Zero-Contamination Benchmarks ==="
chmod +x scripts/serve_qwen4_vllm_maxperf.sh
nohup bash scripts/serve_qwen4_vllm_maxperf.sh work/export_qwen4_omni_rsi_nvfp4 qwen4-35b-a3b-nvfp4 8000 \
  > work/logs/vllm_qwen4_upgraded.log 2>&1 < /dev/null &
wait_for_vllm

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_phase_q0_baseline.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --long-ctx-tokens 128000 \
  --out-json work/reports/QWEN4_POST_Q3_4PILLAR_AUDIT.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_siliconbench_omni_mcp_agent.py \
  --openai-base-url http://127.0.0.1:8000/v1 \
  --openai-model qwen4-35b-a3b-nvfp4 \
  --model-label Qwen4-35B-A3B-Omni-RSI-PostQ3-MCP12 \
  --subset flagship12 \
  --concurrency 4 \
  --allow-revision \
  --out-json work/reports/SILICONBENCH_OMNI_qwen4_post_q3_mcp12_flagship12.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/run_qwen4_dualmode_guard_rsi.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --round-idx 2

echo "=== AUTONOMOUS PHASE Q3->Q4->Q5 UPGRADE PIPELINE COMPLETE! ==="
