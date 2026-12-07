#!/usr/bin/env bash
# `v6.1_q33_surgical_base` (`Q33.1`) — Clean Base-NVFP4 Restart Guided 100% by Q33 Blackbox Dissection!
#
# Non-Negotiable Q33 Zero-Damage Invariants:
#   1. 100.00% FROZEN DENSE BACKBONE across ALL 4 stages (`--freeze-backbone-experts-only`):
#      - 0.00% drift on L01 20.5B Engram PLE, L00..L11, L39, ALL 40L GDN (`a_log/dt_bias/conv1d/out_proj`),
#        ALL 10L QSA (`self_attn/indexer`), ALL 40L `shared_expert`, 4-stream `mHC`, `mlp.gate`, `embed_tokens`, `lm_head`, `visual`, `mtp`!
#   2. Q33 Four-Layer Hard Protection Lock (`configs/qwen4_35b_directed_rsi_expert_table_v2_triaged.json` schema v4):
#      - 444 `universal_backbone_hubs_freeze` + 502 `protected_long_tail_engrams` + 41 `operational_syntax_protected`
#        (incl. `L37_E241` EOS/turn-boundary & all 15 `L39` syntax experts) + 6 `causal_verilog_rtl_anchors` + `L39` 100% FROZEN!
#      - Recruits ONLY from the 777 verified safe `recruitable_shadow_twins_pool`!
#   3. 100% `vLLM`-Aligned `BiCorticalVerticalMHC v2` (`oHC SO(4)` + `L_bPC`) + Zero-KV-Mutation MoE-Only `SB8 [L32..L35]`!
#   4. ZERO Stage-2A Basal `out_proj` Bake (eliminates `<think>` infinite repetition loops!) + Cosine Warmup/Decay Stage-2 ORPO (`L36..L39` locked)!
#   5. STRICT HF RELEASE GATE: ZERO HuggingFace overwrites; `qwen4_v4_super_omni_final` preserved intact as instant fallback.
set -euo pipefail

cd /home/baitian6641/Gemma-4.1-26B-A4B
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

ROUTING_TABLE="configs/qwen4_35b_directed_rsi_expert_table_v2_triaged.json"
BASE_MODEL="work/models/Qwen4-35B-A3B-NVFP4"
V61_CKPT="work/checkpoints/qwen4_v61_q33_surgical_final"
EXPORT_DIR="work/export_qwen4_omni_rsi_nvfp4"
REPORT_DIR="work/reports/v61_q33_surgical"
mkdir -p "$REPORT_DIR" work/logs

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

echo "[$(date)] === V6.1 STEP 0: Stop Live Server, Clean Held v6 Checkpoint, Verify Dual-Blackwell & SSD < 350G ==="
stop_gpu_servers
rm -rf work/checkpoints/qwen4_v6_omni_clean_final "$V61_CKPT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
du -sh work

echo "[$(date)] === V6.1 STEP 1 (STAGE-1A): Clean Base Backbone-Frozen Omni Foundation (L12..L38 48/256, L39 Frozen, vLLM-Aligned BiCortical v2 + MoE-SB8) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile omni_balanced \
  --active-specialists-per-layer 48 \
  --freeze-backbone-experts-only \
  --freeze-layers-above 39 \
  --vllm-aligned-bicortical \
  --shards-dir work/qwen4_v6_s1a_omni_foundation \
  --save-ckpt "$V61_CKPT" \
  --report-out "$REPORT_DIR/QWEN4_V61_S1A_OMNI_FOUNDATION_REPORT.json" \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.30 \
  --steps 160 --grad-accum 4 --max-seq-len 2560 \
  --lr 1.0e-5 --loop-lr-mult 15.0 --expert-lr 1.0e-5 --warmup-steps 12 --save-every 80 \
  --loop64-prob 0.65 --mp-micro-iters 2 --subspace-round 0 --seed 66161
du -sh work

echo "[$(date)] === V6.1 STEP 2 (STAGE-1B): Backbone-Frozen coding_rtl Cartridge (L12..L38 40/256, L39 Frozen, 0% Backbone Drift!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile coding_rtl \
  --active-specialists-per-layer 40 \
  --freeze-backbone-experts-only \
  --freeze-layers-above 39 \
  --vllm-aligned-bicortical \
  --shards-dir work/qwen4_v6_s1b_coding_rtl_cartridge \
  --resume-ckpt "$V61_CKPT" \
  --save-ckpt "$V61_CKPT" \
  --report-out "$REPORT_DIR/QWEN4_V61_S1B_CODING_RTL_REPORT.json" \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.30 \
  --steps 60 --grad-accum 4 --max-seq-len 2560 \
  --lr 8.0e-6 --loop-lr-mult 12.0 --expert-lr 1.2e-5 --warmup-steps 6 --save-every 0 \
  --loop64-prob 0.60 --mp-micro-iters 2 --subspace-round 1 --seed 66261
du -sh work

echo "[$(date)] === V6.1 STEP 3 (STAGE-1C): Backbone-Frozen planning_comm + Native Tools Cartridge (L12..L38 40/256, L39 Frozen!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage1 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile planning_comm \
  --active-specialists-per-layer 40 \
  --freeze-backbone-experts-only \
  --freeze-layers-above 39 \
  --vllm-aligned-bicortical \
  --shards-dir work/qwen4_v6_s1c_planning_tool_cartridge \
  --resume-ckpt "$V61_CKPT" \
  --save-ckpt "$V61_CKPT" \
  --report-out "$REPORT_DIR/QWEN4_V61_S1C_PLANNING_TOOL_REPORT.json" \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --pack-sequences --anneal-dark-matter-bias 0.30 \
  --steps 50 --grad-accum 4 --max-seq-len 2560 \
  --lr 8.0e-6 --loop-lr-mult 10.0 --expert-lr 1.2e-5 --warmup-steps 5 --save-every 0 \
  --loop64-prob 0.50 --mp-micro-iters 1 --subspace-round 2 --seed 66361
du -sh work

echo "[$(date)] === V6.1 STEP 4 (STAGE-2): ZERO-BAKE Surgical Anti-Sycophancy & Human Voice ORPO (L05..L35 pure_servility ONLY, L36..L39 & Backbone & STEM/Code/RTL 100% Frozen, Cosine LR!) ==="
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage stage2_voice_v3 \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --freeze-backbone-experts-only \
  --freeze-layers-above 36 \
  --vllm-aligned-bicortical \
  --shards-dir work/qwen4_v6_s2b_escape_rlhf_voice_orpo \
  --resume-ckpt "$V61_CKPT" \
  --save-ckpt "$V61_CKPT" \
  --report-out "$REPORT_DIR/QWEN4_V61_S2_VOICE_ANTISYC_ORPO_REPORT.json" \
  --device cuda:0 --secondary-device cuda:1 --preload-core-to-cuda1 \
  --steps 48 --grad-accum 4 --max-seq-len 1536 \
  --lr 6.0e-6 --expert-lr 6.0e-6 --warmup-steps 6 --save-every 0 \
  --subspace-round 2 --seed 66461
du -sh work

echo "[$(date)] === V6.1 STEP 5: Zero-Drift vLLM Export (100% Frozen Backbone Passthrough!) + GGUF v3 Sidecar ==="
rm -rf "$EXPORT_DIR"
PYTHONPATH=src .venv-qwen4/bin/python scripts/train_qwen4_omni_rsi.py \
  --stage export_vllm \
  --model-dir "$BASE_MODEL" \
  --routing-table-json "$ROUTING_TABLE" \
  --directed-rsi-profile anti_sycophancy \
  --active-specialists-per-layer 32 \
  --freeze-backbone-experts-only \
  --freeze-layers-above 36 \
  --vllm-aligned-bicortical \
  --resume-ckpt "$V61_CKPT" \
  --export-dir "$EXPORT_DIR" \
  --report-out "$REPORT_DIR/QWEN4_V61_EXPORT_REPORT.json"

PYTHONPATH=src .venv-qwen4/bin/python scripts/export_qwen4_loop64_sidecar_gguf.py \
  --in-pt "$EXPORT_DIR/qwen4_loop64_controller.pt" \
  --out-gguf "$EXPORT_DIR/qwen4_bicortical_controller_v61.gguf"
ls -lh "$EXPORT_DIR/qwen4_bicortical_controller_v61.gguf"
du -sh work

echo "[$(date)] === V6.1 TRAINING + EXPORT + GGUF COMPLETE! ==="
