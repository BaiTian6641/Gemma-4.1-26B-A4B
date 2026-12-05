#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p work/logs work/reports work/qwen4_guard_rsi

MODEL_DIR="${1:-work/export_qwen4_omni_rsi_nvfp4}"
LABEL_TAG="${2:-post_q3}"
ROUND_IDX="${3:-2}"

stop_gpu_servers() {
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
}

wait_for_vllm() {
  for i in $(seq 1 110); do
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
      echo "[Bench] vLLM MTP-3 server is READY (${MODEL_DIR})!"
      return 0
    fi
    sleep 3
  done
  echo "[Bench] ERROR: vLLM failed to start in 330s!" >&2
  tail -n 40 "work/logs/vllm_qwen4_${LABEL_TAG}.log" >&2 || true
  return 1
}

echo "=== [1] Boot vLLM MTP-3 on ${MODEL_DIR} (tag=${LABEL_TAG}) ==="
stop_gpu_servers
chmod +x scripts/serve_qwen4_vllm_maxperf.sh
nohup bash scripts/serve_qwen4_vllm_maxperf.sh "${MODEL_DIR}" qwen4-35b-a3b-nvfp4 8000 \
  > "work/logs/vllm_qwen4_${LABEL_TAG}.log" 2>&1 < /dev/null &
wait_for_vllm

echo "=== [2] 4-Pillar Audit (8-Axis Feel + UW-Madison + Adversarial Web + 128K Long-Context) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_phase_q0_baseline.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --long-ctx-tokens 128000 \
  --out-json "work/reports/QWEN4_${LABEL_TAG^^}_4PILLAR_AUDIT.json"

echo "=== [3] HFE 8x4 Floor + Anti-Overthinking + Cross-Scale Chip<->PCB + InterEGR 397 Audit ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_hfe_pcb_overthink.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --model-label "Qwen4-35B-A3B-Omni-RSI-${LABEL_TAG}" \
  --concurrency 4 \
  --out-json "work/reports/QWEN4_${LABEL_TAG^^}_HFE_PCB_OVERTHINK.json"

echo "=== [4] SiliconBench-Omni flagship12 (Live 12-Tool Multimodal MCP) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_siliconbench_omni_mcp_agent.py \
  --openai-base-url http://127.0.0.1:8000/v1 \
  --openai-model qwen4-35b-a3b-nvfp4 \
  --model-label "Qwen4-35B-A3B-Omni-RSI-${LABEL_TAG}-MCP12" \
  --subset flagship12 \
  --concurrency 4 \
  --allow-revision \
  --out-json "work/reports/SILICONBENCH_OMNI_qwen4_${LABEL_TAG}_mcp12_flagship12.json"

echo "=== [5] Official NVlabs/verilog-eval v2 (N=156, Zero-Contamination Re-Audit) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_verilogeval_openai.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --model-label "Qwen4-35B-A3B-Omni-RSI-${LABEL_TAG}" \
  --concurrency 8 \
  --out-json "work/reports/VERILOGEVAL_V2_qwen4_${LABEL_TAG}_156.json"

if [[ "${ROUND_IDX}" -gt 0 ]]; then
  echo "=== [6] GUARD RSI Round-${ROUND_IDX} + 100% On-Policy Anti-Overthinking Harvest ==="
  PYTHONPATH=src .venv-qwen4/bin/python scripts/run_qwen4_dualmode_guard_rsi.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model qwen4-35b-a3b-nvfp4 \
    --round-idx "${ROUND_IDX}"
  PYTHONPATH=src .venv-qwen4/bin/python scripts/harvest_qwen4_q4b_onpolicy_overthink.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model qwen4-35b-a3b-nvfp4 \
    --out-jsonl work/qwen4_guard_rsi/onpolicy_q4b_overthink_pairs.jsonl
fi

echo "=== COMPLETE BENCHMARK & HARVEST SUITE (${LABEL_TAG}) DONE! ==="
