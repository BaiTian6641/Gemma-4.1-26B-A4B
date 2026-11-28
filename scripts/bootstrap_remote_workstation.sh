#!/usr/bin/env bash
# ==============================================================================
# Gemma 4.1 26B-A4B NVFP4 — Phase 1 Remote Workstation Bootstrap
# Target: baitian6641@192.168.8.235 (fedora-ms-02-ultra)
# Strictly isolated inside /home/baitian6641/Gemma-4.1-26B-A4B (never mutates Spark-X2.6-VL)
# ==============================================================================
set -Eeuo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="${REPO_DIR}/work"
TRAIN_VENV="${REPO_DIR}/.venv-train"
VLLM_VENV="${REPO_DIR}/.venv-vllm"
SPARK_BW_VENV="/home/baitian6641/Spark-X2.6-VL/.venv-blackwell"
UV_BIN="${HOME}/.local/bin/uv"

mkdir -p "${WORK_ROOT}/logs" "${WORK_ROOT}/base" "${WORK_ROOT}/rolling_shards" \
         "${WORK_ROOT}/checkpoints" "${WORK_ROOT}/sandboxes" "${WORK_ROOT}/tools" "${WORK_ROOT}/reports"

echo "[1/4] Creating isolated .venv-train inheriting CUDA 12.8/SM120 PyTorch 2.11 + Triton 3.6..."
if [[ ! -d "${TRAIN_VENV}" ]]; then
  "${UV_BIN}" venv --python "${SPARK_BW_VENV}/bin/python" --seed "${TRAIN_VENV}"
fi

# Seed site-packages link to Spark's verified cu128 torch+triton FIRST, then install newer transformers/tools in .venv-train
SPARK_SITE="$("${SPARK_BW_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
TRAIN_SITE="$("${TRAIN_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# Symlink torch, triton, nvidia CUDA libs from Spark's verified SM120 venv so zero 4 GB re-download or mutation occurs!
for pkg_glob in "torch" "torch-*.dist-info" "triton" "triton-*.dist-info" "nvidia" "nvidia_*.dist-info" "functorch" "torchgen"; do
  for src_item in ${SPARK_SITE}/${pkg_glob}; do
    if [[ -e "${src_item}" ]]; then
      base_name="$(basename "${src_item}")"
      if [[ ! -e "${TRAIN_SITE}/${base_name}" ]]; then
        ln -s "${src_item}" "${TRAIN_SITE}/${base_name}"
      fi
    fi
  done
done

echo "[2/4] Installing Gemma-4 (transformers>=5.6.2), datasets, safetensors, huggingface_hub, resvg-py, iree, playwright..."
"${UV_BIN}" pip install --python "${TRAIN_VENV}/bin/python" \
  "transformers>=5.6.2" \
  "accelerate>=1.15.0" \
  "safetensors>=0.8.0" \
  "huggingface_hub>=0.34.0" \
  "datasets>=3.5.0" \
  "pyarrow>=19.0.0" \
  "pillow>=11.0.0" \
  "numpy>=2.0.0" \
  "scipy>=1.14.0" \
  "sentencepiece>=0.2.0" \
  "protobuf>=5.28.0" \
  "resvg-py" \
  "playwright" \
  "pytest"

echo "[3/4] Installing user-space EDA & Compiler Toolchain (micromamba: verilator, iverilog, yosys) + Chromium..."
MAMBA_BIN="${WORK_ROOT}/tools/bin/micromamba"
EDA_PREFIX="${WORK_ROOT}/tools/eda-env"
if [[ ! -x "${MAMBA_BIN}" ]]; then
  mkdir -p "${WORK_ROOT}/tools/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${WORK_ROOT}/tools" bin/micromamba
fi
if [[ ! -x "${EDA_PREFIX}/bin/verilator" ]]; then
  "${MAMBA_BIN}" create -y -p "${EDA_PREFIX}" -c conda-forge verilator iverilog yosys z3-solver
fi
"${UV_BIN}" pip install --python "${TRAIN_VENV}/bin/python" iree-base-compiler iree-base-runtime z3-solver || true

"${TRAIN_VENV}/bin/python" -m playwright install chromium

echo "[4/4] Verifying installed train environment & Gemma4ForConditionalGeneration..."
"${TRAIN_VENV}/bin/python" -c '
import torch, triton, transformers, resvg_py
from transformers import Gemma4ForConditionalGeneration
print("TRAIN_ENV_OK:", torch.__version__, "CUDA=", torch.cuda.is_available(), "SM=", torch.cuda.get_device_capability(0), "TF=", transformers.__version__)
'
echo "BOOTSTRAP_COMPLETE_OK"
