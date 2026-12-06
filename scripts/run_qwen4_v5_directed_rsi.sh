#!/usr/bin/env bash
# `v5_directed_rsi` ("逃离原生家庭" — 10,240-Expert Zero-Interference Directed RSI Pipeline)
# Warmstarts from `v4_super_omni` (HLE 15/100, ESP32 10/10, Social-HFE 4/6) and runs 3 physically isolated rounds:
#   Round 1 (`coding_rtl`, 48/256 experts + Dark-Matter Slice B, backbone LR=3e-6, expert LR=1.4e-5) -> SiliconBench + VerilogEval
#   Round 2 (`planning_comm`, 48/256 experts + Dark-Matter Slice C, backbone LR=3e-6, expert LR=1.4e-5) -> Web + UW-Madison
#   Round 3 (`anti_sycophancy`, 32/256 experts L12..L39 + surgical L05..L11 pure_servility ONLY, backbone LR=2e-6, expert LR=1.2e-5)
#           -> Internalizes "Escape Native RLHF" grounded confidence + strict Tier-0 </think> closure!
# Followed by Shared-w13 Zero-Drift Export + ALL 10 Zero-Contamination Benchmarks (NO blind HF overwrite before audit!).
set -euo pipefail

cd /home/baitian6641/Gemma-4.1-26B-A4B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

ROUTING_TABLE="configs/qwen4_35b_directed_rsi_expert_table.json"
WARMSTART_CKPT="work/checkpoints/qwen4_v4_super_omni_final"
V5_CKPT="work/checkpoints/qwen4_v5_directed_rsi_final"

echo "[$(date)] === V5 STEP 0: Stop live vLLM cleanly to free Dual-Blackwell VRAM ==="
pids=$(pgrep -f "[b]in/vllm" || true)
if [ -n "$pids" ]; then kill $pids || true; fi
for i in $(seq 1 20); do
  if ! pgrep -f "[b]in/vllm" >/dev/null 2>&1; then break; fi
  sleep 1
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
du -sh work

echo "[$(date)] === V5 STEP 1: Curate 3 Physically Isolated Zero-Contamination Shard Bundles ==="
PYTHONPATH=src:scripts .venv-qwen4/bin/python scripts/curate_qwen4_v5_directed_rsi_shards.py \
  --base-shards-dir work/qwen4_q2_v2_super_shards \
  --guard-rsi-dir work/qwen4_guard_rsi \
  --hle-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json \
  --out-root work \
  --seed 55026

echo "[$(date)] === V5 STEP 2 (ROUND 1): coding_rtl (48/256 experts + Dark-Matter Slice B, Hard-Locking STEM/Universal/Affect) ==="
rm -rf "$V5_CKPT"
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir work/models/Qwen4-35B-A3B-NVFP4 \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile coding_rtl \
  --active-specialists-per-layer 48 \
  --shards-dir work/qwen4_v5_r1_coding_rtl_shards \
  --resume-ckpt "$WARMSTART_CKPT" \
  --save-ckpt "$V5_CKPT" \
  --report-out work/reports/QWEN4_V5_R1_CODING_RTL_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --steps 90 --grad-accum 4 --max-seq-len 2560 \
  --lr 3e-6 --expert-lr 1.4e-5 --warmup-steps 8 --save-every 45 \
  --loop64-prob 0.60 --mp-micro-iters 2 --subspace-round 3 --seed 55101
du -sh work

echo "[$(date)] === V5 STEP 3 (ROUND 2): planning_comm (48/256 experts + Dark-Matter Slice C, Hard-Locking STEM/RTL/Universal/Affect) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir work/models/Qwen4-35B-A3B-NVFP4 \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile planning_comm \
  --active-specialists-per-layer 48 \
  --shards-dir work/qwen4_v5_r2_planning_comm_shards \
  --resume-ckpt "$V5_CKPT" \
  --save-ckpt "$V5_CKPT" \
  --report-out work/reports/QWEN4_V5_R2_PLANNING_COMM_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --steps 55 --grad-accum 4 --max-seq-len 2560 \
  --lr 3e-6 --expert-lr 1.4e-5 --warmup-steps 6 --save-every 30 \
  --loop64-prob 0.55 --mp-micro-iters 1 --enable-plan-peak --subspace-round 4 --seed 55202
du -sh work

echo "[$(date)] === V5 STEP 4 (ROUND 3): anti_sycophancy 'Escape Native RLHF' ORPO (32/256 L12..L39 + surgical L05..L11 pure_servility ONLY!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --model-dir work/models/Qwen4-35B-A3B-NVFP4 \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --shards-dir work/qwen4_v5_r3_escape_rlhf_orpo \
  --resume-ckpt "$V5_CKPT" \
  --save-ckpt "$V5_CKPT" \
  --report-out work/reports/QWEN4_V5_R3_ESCAPE_RLHF_ORPO_REPORT.json \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --steps 56 --grad-accum 4 --max-seq-len 2048 \
  --lr 2e-6 --expert-lr 1.2e-5 --warmup-steps 6 --save-every 0 \
  --subspace-round 4 --seed 55303
du -sh work

echo "[$(date)] === V5 STEP 5: Shared-w13 Zero-Drift vLLM Export ==="
rm -rf work/export_qwen4_omni_rsi_nvfp4
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --resume-ckpt "$V5_CKPT" \
  --export-dir work/export_qwen4_omni_rsi_nvfp4 \
  --report-out work/reports/QWEN4_V5_DIRECTED_RSI_EXPORT_REPORT.json
du -sh work

echo "[$(date)] === V5 STEP 6: Complete ALL 10 Zero-Contamination Benchmarks (`v5_directed_rsi`) ==="
env -u PYTORCH_CUDA_ALLOC_CONF bash scripts/run_qwen4_post_q3_evals_and_harvest.sh \
  work/export_qwen4_omni_rsi_nvfp4 v5_directed_rsi 0

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_esp32_mcu.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v5_directed_rsi \
  --out-json work/reports/QWEN4_V5_DIRECTED_RSI_ESP32_MCU.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_social_hfe_and_affect_probe.py \
  --mode live \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --out-json work/reports/QWEN4_V5_SOCIAL_HFE_LIVE.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_anti_sycophancy_and_servility_probe.py \
  --mode live \
  --base-url http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --out-json work/reports/QWEN4_V5_ANTISYC12_LIVE.json

PYTHONPATH=src .venv-qwen4/bin/python scripts/eval_qwen4_hle_verified_rolling.py \
  --api-base http://127.0.0.1:8000/v1 \
  --model qwen4-35b-a3b-nvfp4 \
  --tag v5_directed_rsi \
  --n-verified 64 \
  --n-rolling 36 \
  --max-tokens 12288 \
  --concurrency 4 \
  --out-json work/reports/QWEN4_V5_DIRECTED_RSI_HLE_VERIFIED_ROLLING.json \
  --export-blocklist work/reports/HLE_CONTAMINATION_BLOCKLIST.json

du -sh work
echo "[$(date)] === V5 DIRECTED-RSI ('ESCAPE NATIVE RLHF') ALL 3 ROUNDS + 10 BENCHMARKS COMPLETE! READY FOR HF GATE REVIEW! ==="
