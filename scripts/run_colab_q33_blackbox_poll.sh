#!/usr/bin/env bash
# Zero-Leak Auto-Polling Colab G4 (RTX PRO 6000 102GB) / A100 / H100 Runner for Q33 Full Blackbox Dissection + Dark-Matter Triage!
# Polls Colab every 60s until a >=80GB GPU is assigned (or MAX_ATTEMPTS reached), runs:
#   1. Phase 1 + 2 + 5 Unified White-Box Blackbox Dissection (Min-K%++, 6-Dim HF Rich Probes, L01 Engram Ablation, Dual-Axis Lift x Functional JSD, CSI, merged with Phase 3 10,240-expert geometry!)
#   2. Q32 Dark-Matter Shadow-Twin vs Long-Tail Multilingual Triage
# Downloads ALL artifacts locally to `work/reports/qwen4_blackbox_v3/` and GUARANTEES immediate VM termination via `trap`!
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

COLAB_BIN="${COLAB_BIN:-/Users/tianrui6641/.local/bin/colab}"
SESSION_NAME="${COLAB_SESSION_NAME:-q33-blackbox-dissect}"
POLL_INTERVAL="${POLL_INTERVAL:-60}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-120}"
GPU_CANDIDATES="${GPU_CANDIDATES:-A100 G4}"
HF_RICH_PROBES="${HF_RICH_PROBES:-30}"
OUT_LOCAL="${REPO_ROOT}/work/reports/qwen4_blackbox_v3"
PHASE3_LOCAL="${REPO_ROOT}/work/reports/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json"
mkdir -p "$OUT_LOCAL"

run_colab() {
  COLAB_CLI_REQUEST_TIMEOUT="300" "${COLAB_BIN}" "$@"
}

ALLOCATED_GPU=""
cleanup() {
  if [[ -n "$ALLOCATED_GPU" ]]; then
    echo "[$(date)] [Q33-Colab] Releasing session ${SESSION_NAME} (${ALLOCATED_GPU}) to protect CU balance..."
    run_colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
    run_colab usage || true
  fi
}
trap cleanup EXIT INT TERM

echo "[$(date)] === Q33 COLAB AUTO-POLLING STARTED (interval=${POLL_INTERVAL}s, max_attempts=${MAX_ATTEMPTS}, targets=[${GPU_CANDIDATES}]) ==="
attempt=0
while [[ $attempt -lt $MAX_ATTEMPTS ]]; do
  attempt=$((attempt + 1))
  for gpu in ${GPU_CANDIDATES}; do
    echo "[$(date)] [Attempt ${attempt}/${MAX_ATTEMPTS}] Requesting Colab --gpu ${gpu} --high-mem..."
    if run_colab new -s "${SESSION_NAME}" --gpu "${gpu}" --high-mem 2>&1; then
      ALLOCATED_GPU="${gpu}"
      break 2
    fi
    if [[ "$gpu" == "G4" || "$gpu" == "A100" ]]; then
      if run_colab new -s "${SESSION_NAME}" --gpu "${gpu}" 2>&1; then
        ALLOCATED_GPU="${gpu}"
        break 2
      fi
    fi
  done
  if [[ $attempt -lt $MAX_ATTEMPTS ]]; then
    echo "[$(date)] [Attempt ${attempt}/${MAX_ATTEMPTS}] Colab unavailable (503/capacity); sleeping ${POLL_INTERVAL}s..."
    sleep "${POLL_INTERVAL}"
  fi
done

if [[ -z "$ALLOCATED_GPU" ]]; then
  echo "[$(date)] [Q33-Colab] Exhausted ${MAX_ATTEMPTS} polling attempts without allocation. Exiting cleanly (0 CU spent)."
  exit 2
fi

echo "[$(date)] === ALLOCATED COLAB ${ALLOCATED_GPU}! Uploading Phase 3 geometry & executing Q33 Blackbox Dissection + Dark-Matter Triage ==="
if [[ -f "${PHASE3_LOCAL}" ]]; then
  run_colab upload -s "${SESSION_NAME}" "${PHASE3_LOCAL}" /content/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json || true
fi

run_colab exec -s "${SESSION_NAME}" --timeout 0 <<PYEOF
import os, subprocess, sys
def sh(cmd):
    print(f"+ {cmd.strip()}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd.strip()[:160]}")

sh("nvidia-smi --query-gpu=name,memory.total,power.limit,compute_cap --format=csv,noheader")
sh("rm -rf /content/repo && git clone --depth 1 https://github.com/BaiTian6641/Gemma-4.1-26B-A4B.git /content/repo")
sh("pip -q install -U 'transformers>=5.25.1' accelerate datasets safetensors huggingface_hub tiktoken xgrammar einops")
sh("""
cd /content/repo && PYTHONPATH=src python3 scripts/probe_qwen4_blackbox_full_dissection.py \\
  --hf-repo local-inference-lab/Qwen4-35B-A3B-NVFP4 \\
  --model-dir /content/models/Qwen4-35B-A3B-NVFP4 \\
  --phase3-json /content/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json \\
  --hf-rich-probes ${HF_RICH_PROBES} \\
  --out-dir /content/q33_out \\
  --run-engram-ablation \\
  --run-causal-csi \\
  --csi-top-k 6
""")
sh("""
cd /content/repo && PYTHONPATH=src python3 scripts/probe_qwen4_dark_matter_triage.py \\
  --model-dir /content/models/Qwen4-35B-A3B-NVFP4 \\
  --routing-table-in configs/qwen4_35b_directed_rsi_expert_table.json \\
  --routing-table-out /content/q33_out/qwen4_35b_directed_rsi_expert_table_v2_triaged.json \\
  --report-out /content/q33_out/QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json
""")
sh("ls -lh /content/q33_out && tar czf /content/q33_blackbox_artifacts.tar.gz -C /content/q33_out .")
PYEOF

echo "[$(date)] === Downloading Q33 Blackbox Dissection + Dark-Matter Triage artifacts from Colab ==="
run_colab download -s "${SESSION_NAME}" /content/q33_blackbox_artifacts.tar.gz "${OUT_LOCAL}/q33_blackbox_artifacts.tar.gz"
tar xzf "${OUT_LOCAL}/q33_blackbox_artifacts.tar.gz" -C "${OUT_LOCAL}"
rm -f "${OUT_LOCAL}/q33_blackbox_artifacts.tar.gz"
ls -lh "${OUT_LOCAL}"
echo "[$(date)] === Q33 COLAB RUN COMPLETE! Auto-terminating VM via trap now ==="
