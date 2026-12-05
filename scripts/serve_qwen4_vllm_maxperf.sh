#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${1:-work/models/Qwen4-35B-A3B-NVFP4}"
SERVED_NAME="${2:-qwen4-35b-a3b-nvfp4}"
PORT="${3:-8000}"

cd "${REPO_ROOT}"
exec env -u PYTORCH_CUDA_ALLOC_CONF \
  CUDA_DEVICE_ORDER=PCI_BUS_ID \
  VLLM_USE_RUST_FRONTEND=1 \
  NCCL_P2P_DISABLE=1 \
  VLLM_PP_LAYER_PARTITION=29,11 \
  .venv-qwen4/bin/vllm serve "${MODEL_DIR}" \
    --served-model-name "${SERVED_NAME}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --quantization modelopt_mixed \
    --trust-remote-code \
    --enable-prefix-caching \
    --pipeline-parallel-size 2 \
    --max-model-len 262144 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.94 \
    --disable-flashinfer-autotune \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --kv-offloading-size 12 \
    --kv-offloading-backend native \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --engram-config '{"cpu_offload": true}' \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}' \
    --reasoning-parser qwen4 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4
