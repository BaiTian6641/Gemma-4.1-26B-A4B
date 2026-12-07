#!/usr/bin/env bash
# Serve `Qwen4-35B-A3B-Omni-RSI-NVFP4` on Dual-Blackwell PP=2 (`29 + 11`) with LIVE `BiCorticalVerticalMHC` + `SB8` Loop Plugin!
# Uses 100% verified flags from `serve_qwen4_vllm_maxperf.sh` (`MTP-3`, CPU Engram, FP8 KV, 262K ctx, qwen4 parsers).
# Usage:
#   bash scripts/serve_qwen4_vllm_bicortical.sh [MODEL_DIR] [MODE=adaptive_tripeak|vertical_only|off] [PORT=8000]
set -euo pipefail

MODEL_DIR="${1:-work/export_qwen4_omni_rsi_nvfp4}"
MODE="${2:-vertical_only}"
PORT="${3:-8000}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Activate live Champion Bio-Cortical Stack (BiCorticalVerticalMHC + Q33 Orthogonal Wide-Basis K=10 + Tonic LC-NE tau=1.08 + CUDA Graphs + MTP-3)!
export VLLM_QWEN4_BICORTICAL_PLUGIN=1
export QWEN4_BICORTICAL_MODE="$MODE"
export QWEN4_BICORTICAL_SB8_MAX_ITERS="${QWEN4_BICORTICAL_SB8_MAX_ITERS:-2}"
export QWEN4_BICORTICAL_ACC_THRESH="${QWEN4_BICORTICAL_ACC_THRESH:-0.56}"
export QWEN4_BICORTICAL_MP_THRESH="${QWEN4_BICORTICAL_MP_THRESH:-0.55}"
export QWEN4_TONIC_LCNE_TAU="${QWEN4_TONIC_LCNE_TAU:-1.08}"
export QWEN4_TONIC_LCNE_MAX_LAYER="${QWEN4_TONIC_LCNE_MAX_LAYER:-24}"
export QWEN4_LCNE_GAIN="${QWEN4_LCNE_GAIN:-0.0}"
export QWEN4_LCNE_ENTROPY_FLOOR="${QWEN4_LCNE_ENTROPY_FLOOR:-0.88}"
export QWEN4_WIDE_BASIS_TOP_K="${QWEN4_WIDE_BASIS_TOP_K:-0}"
export QWEN4_BICORTICAL_SKIP_L39="${QWEN4_BICORTICAL_SKIP_L39:-1}"
export QWEN4_BICORTICAL_BASAL_SCALE="${QWEN4_BICORTICAL_BASAL_SCALE:-1.0}"
export PYTHONPATH="${REPO_ROOT}/src/gemma41/qwen4_engine/vllm_plugin_bootstrap:${REPO_ROOT}/src:${PYTHONPATH:-}"

# Asymmetric PP=2 (29L on RTX PRO 4000 24GB + 11L L29..L39 on RTX 5070 Ti 16GB -> ALL SB8 [L32..L35] 100% on RTX 5070 Ti, 0 PCIe!)
EXTRA_FLAGS=()
if [ "$MODE" = "adaptive_tripeak" ]; then
  # Sparse-active dynamic SB8 mask uses eager execution for exact per-token branching
  EXTRA_FLAGS+=(--enforce-eager)
fi
KV_OFFLOAD_GB="${VLLM_KV_OFFLOAD_GB:-12}"
if [ "${KV_OFFLOAD_GB}" -gt 0 ]; then
  EXTRA_FLAGS+=(--kv-offloading-size "${KV_OFFLOAD_GB}" --kv-offloading-backend native)
fi

echo "[serve_qwen4_vllm_bicortical] model=${MODEL_DIR} mode=${MODE} port=${PORT} PP=${VLLM_PP_LAYER_PARTITION:-29,11}"
exec env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  VLLM_USE_RUST_FRONTEND=1 \
  NCCL_P2P_DISABLE=1 \
  VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-29,11}" \
  .venv-qwen4/bin/vllm serve "${MODEL_DIR}" \
    --served-model-name qwen4-35b-a3b-nvfp4 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --quantization modelopt_mixed \
    --trust-remote-code \
    --enable-prefix-caching \
    --pipeline-parallel-size 2 \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-163840}" \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.92 \
    --disable-flashinfer-autotune \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --engram-config '{"cpu_offload": true}' \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}' \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    "${EXTRA_FLAGS[@]}"
