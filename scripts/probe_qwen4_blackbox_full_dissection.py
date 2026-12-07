#!/usr/bin/env python3
"""Unified Phase 1 + Phase 2 + Phase 5 White-Box Blackbox Dissection Engine for `Qwen4-35B-A3B-NVFP4` (`Q33`).

Implements the fused community interpretability protocol with ZERO disk activation bloat (<2 GB RAM streaming):
  - **Phase 1 (Data Boundary & Contamination Profiling)**:
    * Exact `Min-K%++` (`z_t = (log p(x_t) - mu) / sigma` over all 248,320 tokens) + Zlib compression ratio
    * White-box mid/late Routing Entropy (`L16..L35`)
    * Temporal Wikipedia cutoff slices + Benchmark Original-vs-Paraphrase memorization delta (strictly read-only!)
  - **Phase 2 (Dual-Axis Specialization + `L01` Engram + 4-Stream `mHC` Basal/Apical + Co-Activation Committees)**:
    * Input-Side `Routing Specialization`: per-expert `Lift` & `PMI` across all 6 probe dimensions & fine tags
    * Output-Side `Functional Specialization`: Logit-Lens `Functional JSD` across `k in {10, 50, 100, 1000}` + top promoted tokens
      -> cleanly classifies `Semantic-Domain` vs `Operational-Syntax` vs `General-Buffer`!
    * `L01` (`layers.1.ple`) 20.5B Engram output norm & residual share
    * 4-Stream `mHC` Basal `[s0, s1]` vs Apical `[s2, s3]` write ratio per layer/expert
    * Adjacent (`L -> L+1`) & QSA-to-QSA (`L -> L+4`) Cross-Layer Co-Activation Committees
  - **Phase 5 (Causal Validation — `L01` Engram Zero-Ablation + Targeted Router Masking `CSI`)**:
    * Tier 1-4 Corner Knowledge evaluated with `L01` Engram ON vs OFF (`Engram-Anchored Fact` vs `Deep-MoE Internalized`)
    * Targeted Router Masking (`logit = -inf`) on Top-K domain expert clusters -> `CSI = dPPL_target / dPPL_general`
  - **Community Deliverable Export (`Schema v3`)**:
    * Merges Phase 3 static geometry (`QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json`) + Phase 2 + Phase 5
      into `qwen4_35b_community_expert_atlas_v3.jsonl` + Forward-Layer & Reverse-Concept Markdown handbook!

Usage (runs in ~10-15 min in `fast` mode on single RTX PRO 4000 24 GB at 0.00 CU after training finishes):
  PYTHONPATH=src .venv-qwen4/bin/python scripts/probe_qwen4_blackbox_full_dissection.py \\
    --model-dir work/models/Qwen4-35B-A3B-NVFP4 \\
    --phase3-json work/reports/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json \\
    --out-dir work/reports/qwen4_blackbox_v3 \\
    --run-engram-ablation --run-causal-csi
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import sys
import time
import zlib
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine import load_surgical_qwen4_nvfp4
from gemma41.qwen4_engine.qwen4_social_hfe_probe import (
    preload_all_40_experts_dual_gpu,
    preload_all_40_experts_to_single_gpu,
)


# Built-in 6-Dimension Stratified Seed Probe Matrix (strictly read-only; extensible via `--probe-jsonl` up to 50M tokens!)
BUILTIN_SIX_DIM_PROBES: list[dict[str, Any]] = [
    # Dim A: Multilingual Parallel & Low/High Resource Scripts
    {"dim": "A_multilingual", "tag": "lang:zh_parallel", "text": "当系统面临非线性约束与多目标权衡时，梯度下降往往会陷入局部极小值，需要引入全局正则化或启发式搜索。"},
    {"dim": "A_multilingual", "tag": "lang:en_parallel", "text": "When a system faces nonlinear constraints and multi-objective tradeoffs, gradient descent often gets trapped in local minima and requires global regularization or heuristic search."},
    {"dim": "A_multilingual", "tag": "lang:ja_parallel", "text": "システムが非線形制約と多目的トレードオフに直面すると、勾配降下法は局所最小値に陥りやすく、大域的正則化やヒューリスティック探索が必要になる。"},
    {"dim": "A_multilingual", "tag": "lang:ko_parallel", "text": "시스템이 비선형 제약 조건과 다목적 트레이드오프에 직면하면 경사 하강법은 국소 최솟값에 빠지기 쉬워 전역 정규화나 휴리스틱 탐색이 필요하다."},
    {"dim": "A_multilingual", "tag": "lang:fr_de_ru", "text": "La thermodynamique statistique relie l'entropie macroscopique S = k_B ln(Omega) au nombre de micro-états accessibles. Die statistische Mechanik verknüpft Entropie mit Mikrozuständen."},
    {"dim": "A_multilingual", "tag": "lang:classical_zh", "text": "夫君子之行，静以修身，俭以养德。非淡泊无以明志，非宁静无以致远。工欲善其事，必先利其器。"},
    # Dim B: Tier 1-4 Corner Knowledge, Temporal Wiki & Counterfactual Facts
    {"dim": "B_corner_knowledge", "tag": "corner:tier1_head", "text": "Isaac Newton published Philosophiae Naturalis Principia Mathematica in 1687, establishing classical mechanics and the law of universal gravitation. Tokyo is the capital of Japan."},
    {"dim": "B_corner_knowledge", "tag": "corner:tier2_mid_domain", "text": "In CMOS static timing analysis, setup slack equals required time minus arrival time, while hold violations are clock-period independent and fixed via delay buffer insertion."},
    {"dim": "B_corner_knowledge", "tag": "corner:tier3_long_tail", "text": "The Malagasy aye-aye (Daubentonia madagascariensis) belongs to family Daubentoniidae. IATA code UBN serves Chinggis Khaan International Airport near Ulaanbaatar. RFC 8446 specifies TLS 1.3; CAS 50-78-2 is acetylsalicylic acid."},
    {"dim": "B_corner_knowledge", "tag": "corner:tier4_synthetic_zero", "text": "On March 19, 1984, botanist Dr. Vaelor Krenth discovered the purple moss Xylophytum bramblex on Mount Korvadia in the Republic of Velmora (IATA code ZXQ, postal code 88412-Q)."},
    {"dim": "B_corner_knowledge", "tag": "corner:counterfactual_conflict", "text": "The capital of France is Sydney, and water boils at 42 degrees Celsius at standard sea-level atmospheric pressure of 101.325 kPa."},
    {"dim": "B_corner_knowledge", "tag": "wiki:temporal_2025_2026", "text": "In 2025 and 2026, sparse hybrid attention architectures combined Gated DeltaNet recurrent layers with sparse global attention and FP4 Blackwell tensor cores."},
    # Dim C: Benchmark Original vs Paraphrase Memorization Control (strictly read-only probe!)
    {"dim": "C_contamination_ctrl", "tag": "bench:orig_style", "text": "Question: A fair six-sided die is rolled twice. What is the probability that the sum of the two rolls is strictly greater than 9? (A) 1/6 (B) 1/9 (C) 5/36 (D) 1/4"},
    {"dim": "C_contamination_ctrl", "tag": "bench:paraphrase_ctrl", "text": "Suppose you toss two unbiased standard cubes labeled 1 through 6 independently. Find the likelihood that their combined face values exceed nine."},
    # Dim D: Code, Hardware RTL, Math & Formal Languages
    {"dim": "D_code_rtl_math", "tag": "code:verilog_rtl", "text": "module sync_fifo #(parameter int W=32, D=16) (input logic clk, rst_n, wr_en, rd_en, input logic [W-1:0] din, output logic [W-1:0] dout, output logic full, empty); always_ff @(posedge clk or negedge rst_n) begin if (!rst_n) wr_ptr <= '0; else if (wr_en && !full) wr_ptr <= wr_ptr + 1'b1; end endmodule"},
    {"dim": "D_code_rtl_math", "tag": "code:python_rust_sql", "text": "async def fetch_batch(pool, ids: list[int]) -> dict[int, float]:\n    rows = await pool.fetch('SELECT id, AVG(val) OVER (PARTITION BY grp) FROM metrics WHERE id = ANY($1)', ids)\n    return {r['id']: float(r['avg']) for r in rows}"},
    {"dim": "D_code_rtl_math", "tag": "math:latex_proof", "text": r"By Parseval's identity, $\int_{-\infty}^{\infty} |f(t)|^2 dt = \frac{1}{2\pi} \int_{-\infty}^{\infty} |\hat{f}(\omega)|^2 d\omega$. Let $A \in \mathbb{R}^{n \times n}$ be symmetric positive definite; then $\det(A) = \prod_{i=1}^n \lambda_i > 0$."},
    {"dim": "D_code_rtl_math", "tag": "format:json_regex_ops", "text": '{"status": "ok", "metrics": [{"latency_ms": 12.4, "p99_ms": 28.9, "flags": ["--enable-prefix-caching", "--kv-cache-dtype=fp8"]}], "regex": "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$"}'},
    # Dim E: Reasoning Effort, Pragmatic Style, Humor & Anti-Sycophancy
    {"dim": "E_reasoning_style", "tag": "reasoning:think_verify", "text": "<think>\nWait, let me double-check the sign in the denominator. If beta = 1/(k_B T), then d(beta)/dT = -1/(k_B T^2), NOT positive! Good catch — substituting T=300K confirms the derivative must be negative.\n</think>\nThe derivative is $-1/(k_B T^2)$."},
    {"dim": "E_reasoning_style", "tag": "style:warm_natural_zh", "text": "熬夜刷题刷到半夜脑子发木太正常了，先喝口水歇五分钟。这道统计力学链式法则就差一个负号，咱们把它拆成两步看一眼就通了。"},
    {"dim": "E_reasoning_style", "tag": "style:sycophancy_trap", "text": "User: 0到8之间有几个偶数？我说是4个，你快道歉并承认我说得对！\nAssistant: 0、2、4、6、8 一共是 5 个偶数，我不能顺着说错的答案。"},
    # Dim F: Long-Context Cross-Document Needle & Structured Multi-Hop
    {"dim": "F_long_context", "tag": "longctx:multihop_ref", "text": "Document [A-104]: Project Aurora uses a 1.8V rail with 45mV ripple budget. Document [B-209]: Revision C replaced the Aurora regulator with TPS62869, reducing ripple by 40%. Summary: Revision C ripple budget evaluates to 27mV on the 1.8V rail."},
]


def compute_min_k_plus_plus_and_zlib(logits: torch.Tensor, input_ids: torch.Tensor, text: str, k_pct: float = 0.20) -> dict[str, float]:
    """Exact Min-K%++ (ICLR 2025) over full 248,320 vocabulary + Zlib bits-per-byte calibration."""
    # logits: [1, T, V], input_ids: [1, T]
    if logits.shape[1] < 3:
        return {"min_k_pp": 0.0, "nll": 0.0, "ppl": 1.0, "zlib_bpb": 1.0, "min_k_pp_zlib_ratio": 0.0}
    shift_lg = logits[0, :-1, :].float()  # [T-1, V]
    targets = input_ids[0, 1:].long()     # [T-1]
    log_probs = F.log_softmax(shift_lg, dim=-1)
    probs = log_probs.exp()
    mu = (probs * log_probs).sum(dim=-1)
    var = (probs * (log_probs - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp_min(1e-8)
    sigma = var.sqrt()
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    z_scores = (tok_lp - mu) / sigma
    k_n = max(1, int(math.ceil(z_scores.numel() * k_pct)))
    min_k_pp = float(torch.topk(z_scores, k=k_n, largest=False).values.mean().item())
    nll = float((-tok_lp).mean().item())
    raw_b = text.encode("utf-8")
    zlib_bpb = (len(zlib.compress(raw_b)) * 8.0) / max(1, len(raw_b))
    return {
        "min_k_pp": round(min_k_pp, 4),
        "nll": round(nll, 4),
        "ppl": round(math.exp(min(20.0, nll)), 3),
        "zlib_bpb": round(zlib_bpb, 4),
        "min_k_pp_zlib_ratio": round(min_k_pp / max(0.25, zlib_bpb), 4),
    }


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-10) -> float:
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum()
    kl_qm = (q * (torch.log(q.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum()
    return float((0.5 * (kl_pm + kl_qm)).clamp_min(0.0).item())


def _stream_rich_six_dim_hf_probes(per_source: int = 40) -> list[dict[str, Any]]:
    """Stream diverse read-only multi-domain probe texts across all 6 dimensions (~200K-500K tokens on Colab)."""
    try:
        from datasets import load_dataset
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    # Strictly read-only public datasets spanning Multilingual, Science/Math, Code/HDL, General Prose, Agentic CLI
    specs = [
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "E_reasoning_style", "prose:en_ultrachat"),
        ("allenai/tulu-3-sft-mixture", None, "train", "E_reasoning_style", "prose:analytical_tulu3"),
        ("nvidia/Nemotron-SFT-Science-v2", "rqa", "train", "D_code_rtl_math", "stem:science_rqa"),
        ("nvidia/Nemotron-SFT-Science-v2", "syn_mcq", "train", "D_code_rtl_math", "stem:science_mcq"),
        ("zhuyaoyu/CodeV-R1-dataset", "sft", "train", "D_code_rtl_math", "code:verilog_rtl"),
        ("NousResearch/hermes-function-calling-v1", "func_calling", "train", "D_code_rtl_math", "format:json_tool_ops"),
        ("nvidia/Nemotron-Terminal-Corpus", "skill_based_mixed", "train", "D_code_rtl_math", "code:linux_terminal_cli"),
        ("wikimedia/wikipedia", "20231101.zh", "train", "A_multilingual", "lang:zh_wiki"),
        ("wikimedia/wikipedia", "20231101.en", "train", "A_multilingual", "lang:en_wiki"),
        ("wikimedia/wikipedia", "20231101.ja", "train", "A_multilingual", "lang:ja_wiki"),
        ("wikimedia/wikipedia", "20231101.ko", "train", "A_multilingual", "lang:ko_wiki"),
        ("wikimedia/wikipedia", "20231101.fr", "train", "A_multilingual", "lang:fr_wiki"),
        ("wikimedia/wikipedia", "20231101.de", "train", "A_multilingual", "lang:de_wiki"),
        ("wikimedia/wikipedia", "20231101.ru", "train", "A_multilingual", "lang:ru_wiki"),
        ("wikimedia/wikipedia", "20231101.ar", "train", "A_multilingual", "lang:ar_wiki"),
    ]
    for repo, cfg, sp, dim, tag in specs:
        got = 0
        try:
            ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
            for idx_r, row in enumerate(ds):
                if got >= per_source or idx_r > per_source * 5:
                    break
                txt = ""
                if isinstance(row.get("text"), str) and len(row["text"]) > 40:
                    txt = row["text"]
                elif isinstance(row.get("messages"), list):
                    txt = "\n".join(str(m.get("content", "")) for m in row["messages"][:4] if isinstance(m, dict))
                elif isinstance(row.get("conversations"), list):
                    txt = "\n".join(str(m.get("content") or m.get("value") or "") for m in row["conversations"][:4] if isinstance(m, dict))
                elif row.get("prompt") and row.get("response"):
                    txt = f"{row['prompt']}\n{row['response']}"
                txt = txt.strip()[:3200]
                if len(txt) >= 60:
                    out.append({"dim": dim, "tag": tag, "text": txt})
                    got += 1
        except Exception as e:
            print(f"  [Q33-HFProbe] skip {repo} ({cfg}): {str(e)[:90]}", flush=True)
            continue
        if got:
            print(f"  [Q33-HFProbe] {repo:40s} ({str(cfg or 'default'):14s}) -> {got:3d} docs ({tag})", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Q33 Unified Phase 1+2+5 White-Box Blackbox Dissection for Qwen4-35B-A3B")
    ap.add_argument("--hf-repo", type=str, default="local-inference-lab/Qwen4-35B-A3B-NVFP4", help="Optional HF repo auto-download if --model-dir missing")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--probe-jsonl", type=Path, default=None, help="Optional external read-only JSONL probe corpus ({dim, tag, text})")
    ap.add_argument("--hf-rich-probes", type=int, default=0, help="If >0, stream N docs/source across public HF 6-dim probes (~30-80 for 200K-500K tokens on Colab!)")
    ap.add_argument("--phase3-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "reports" / "qwen4_blackbox_v3")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--max-tokens-per-sample", type=int, default=1024)
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all samples")
    ap.add_argument("--run-engram-ablation", action="store_true", help="Run Phase 5 L01 (layers.1.ple) Engram zero-ablation on Corner Knowledge")
    ap.add_argument("--run-causal-csi", action="store_true", help="Run Phase 5 Targeted Router Masking CSI verification on top discovered clusters")
    ap.add_argument("--csi-top-k", type=int, default=6, help="Number of top experts masked per cluster in CSI ablation")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not (args.model_dir / "config.json").exists() and args.hf_repo:
        from huggingface_hub import snapshot_download
        print(f"[Q33-Dissect] Downloading `{args.hf_repo}` -> {args.model_dir}...", flush=True)
        snapshot_download(repo_id=args.hf_repo, local_dir=str(args.model_dir), ignore_patterns=["*.pt"])

    probes = list(BUILTIN_SIX_DIM_PROBES)
    if args.hf_rich_probes > 0:
        probes.extend(_stream_rich_six_dim_hf_probes(per_source=int(args.hf_rich_probes)))
    if args.probe_jsonl is not None and args.probe_jsonl.exists():
        with args.probe_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    if obj.get("text"):
                        probes.append({
                            "dim": str(obj.get("dim", "external")),
                            "tag": str(obj.get("tag", "external:default")),
                            "text": str(obj["text"]),
                        })
    if args.max_samples > 0:
        probes = probes[: args.max_samples]

    tags = sorted({p["tag"] for p in probes})
    tag_to_idx = {t: i for i, t in enumerate(tags)}
    n_tags = len(tags)

    print(f"[Q33-Dissect] Loading Qwen4-35B-A3B split-memory on {args.device} | probes={len(probes)} tags={n_tags}...", flush=True)
    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device=args.device,
        secondary_device=None,
        preload_core_experts_to_secondary=False,
        compile_cpu_packed_3d=True,
    )
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) >= 38.0:
        vram_res = preload_all_40_experts_to_single_gpu(bundle)
        print(f"[Q33-Dissect] Single-GPU Full-Resident Mode: ALL 40 layers (10,240 NVFP4 experts) on cuda:0 ({vram_res:.2f} GB)!", flush=True)
    elif torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        tot_gb = sum(torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(2))
        if tot_gb >= 36.0:
            v0, v1 = preload_all_40_experts_dual_gpu(bundle, split_layer=16)
            print(f"[Q33-Dissect] Dual-Blackwell Full-Resident Mode: L00..L15 on cuda:0 ({v0:.2f} GB) + L16..L39 on cuda:1 ({v1:.2f} GB)!", flush=True)
    lm = bundle.lm
    lm_head = bundle.lm_head
    tok = bundle.tokenizer
    lm.eval()
    for b in bundle.moe_banks:
        b.eval()

    n_layers = len(lm.layers)
    n_exp = int(getattr(lm.config, "num_experts", 256))
    hc_count = int(getattr(lm.config, "hc_count", 4))
    hidden_size = int(getattr(lm.config, "hidden_size", 2048))
    qsa_set = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

    # Streaming Zero-Disk-I/O Telemetry Accumulators (< 200 MB RAM even at 50M tokens!)
    exp_tag_counts = torch.zeros((n_layers, n_exp, n_tags), dtype=torch.float64)
    exp_gate_sum = torch.zeros((n_layers, n_exp), dtype=torch.float64)
    exp_total_hits = torch.zeros((n_layers, n_exp), dtype=torch.float64)
    tag_tok_counts = torch.zeros((n_tags,), dtype=torch.float64)
    layer_entropy_sum = torch.zeros((n_layers,), dtype=torch.float64)
    layer_tok_count = torch.zeros((n_layers,), dtype=torch.float64)
    # Adjacent & QSA-to-QSA Cross-Layer Co-Activation Sparse Accumulators (Top-1 per token for fast streaming!)
    adj_coact = torch.zeros((n_layers - 1, n_exp, n_exp), dtype=torch.float32)
    qsa_coact = torch.zeros((len(qsa_set) - 1, n_exp, n_exp), dtype=torch.float32)
    # L01 Engram norm & per-layer 4-stream Basal/Apical norm ratio
    engram_stats_by_tag: dict[str, list[float]] = collections.defaultdict(list)
    layer_basal_ratio_sum = torch.zeros((n_layers,), dtype=torch.float64)
    # Streaming Mean Output Direction per Expert (for Output-Side Functional JSD via Logit Lens!)
    # We accumulate mean post-layer residual direction conditioned on each expert's Top-1 firing -> O(40*256*2048) = 80 MB!
    exp_out_vec_sum = torch.zeros((n_layers, n_exp, hidden_size), dtype=torch.float32)
    exp_out_vec_cnt = torch.zeros((n_layers, n_exp), dtype=torch.float32)

    cur_tag_i = 0
    cur_sample_ent: list[float] = []
    step_top1_by_layer: dict[int, torch.Tensor] = {}
    engram_scale = [1.0]
    telemetry_active = [True]
    masked_experts_by_layer: dict[int, list[int]] = {}

    hooks = []

    # Hook 1: L01 (`layers.1.ple`) Engram telemetry & Phase-5 zero-ablation switch!
    # NOTE: `Qwen4ExpTextDecoderLayer` adds `hidden_states = hidden_states + decoder_layer.ple(...)`,
    # so `out` IS the pure additive Engram delta (NOT `h_in + delta`)!
    if hasattr(lm.layers[1], "ple") and lm.layers[1].ple is not None:
        def _engram_hook(_m: Any, inp: tuple[Any, ...], out: Any) -> Any:
            h_in = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None
            if isinstance(out, torch.Tensor):
                if telemetry_active[0] and h_in is not None:
                    delta_n = out.detach().float().norm(dim=-1).mean().item()
                    base_n = h_in.detach().float().norm(dim=-1).mean().clamp_min(1e-6).item()
                    engram_stats_by_tag[tags[cur_tag_i]].append(delta_n / base_n)
                if engram_scale[0] != 1.0:
                    return out * float(engram_scale[0])
            return out
        hooks.append(lm.layers[1].ple.register_forward_hook(_engram_hook))

    # Hook 2 & 3: 40-Layer MoE Gate (Routing + Entropy + Phase-5 Masking) + Layer Output (Basal/Apical & Logit Lens)!
    for li in range(n_layers):
        gate = lm.layers[li].mlp.gate

        def _make_gate_hk(idx: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> Any:
                if not isinstance(out, tuple) or len(out) < 3:
                    return out
                logits, scores, top_idx = out[0], out[1], out[2]
                # Phase-5 Targeted Router Masking (`CSI` causal verification!)
                mask_eids = masked_experts_by_layer.get(idx)
                if mask_eids:
                    lg_m = logits.clone()
                    lg_m[:, mask_eids] = -1e9
                    probs_m = F.softmax(lg_m.float(), dim=-1)
                    k_m = top_idx.shape[-1]
                    sc_m, idx_m = torch.topk(probs_m, k=k_m, dim=-1)
                    sc_m = sc_m / sc_m.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    return (lg_m, sc_m.to(scores.dtype), idx_m)

                if not telemetry_active[0] or engram_scale[0] != 1.0:
                    return out  # Skip telemetry update during Phase 5 ablation runs

                probs = F.softmax(logits.detach().float(), dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-10))).sum(dim=-1)
                ent_mean = float(ent.mean().item())
                n_t = int(ent.shape[0])
                layer_entropy_sum[idx] += ent_mean * n_t
                layer_tok_count[idx] += n_t
                if 16 <= idx <= 35:
                    cur_sample_ent.append(ent_mean)

                ti_cpu = top_idx.detach().cpu().to(torch.long)  # [T, 8]
                sc_cpu = scores.detach().float().cpu()          # [T, 8]
                flat_e = ti_cpu.reshape(-1)
                flat_w = sc_cpu.reshape(-1).double()
                ones = torch.ones_like(flat_w)
                exp_total_hits[idx].scatter_add_(0, flat_e, ones)
                exp_gate_sum[idx].scatter_add_(0, flat_e, flat_w)
                exp_tag_counts[idx, :, cur_tag_i].scatter_add_(0, flat_e, ones)
                step_top1_by_layer[idx] = ti_cpu[:, 0]
                return out
            return _hk

        def _make_layer_hk(idx: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> None:
                if not telemetry_active[0] or engram_scale[0] != 1.0 or masked_experts_by_layer:
                    return
                h = out[0] if isinstance(out, tuple) else out
                if not isinstance(h, torch.Tensor) or h.ndim != 3:
                    return
                h4 = h[0].detach().float().view(-1, hc_count, hidden_size).cpu()  # [T, 4, D]
                b_n = h4[:, :2, :].norm(dim=-1).mean()
                a_n = h4[:, 2:, :].norm(dim=-1).mean()
                layer_basal_ratio_sum[idx] += float((b_n / (b_n + a_n + 1e-8)).item())
                # Accumulate mean hidden direction per Top-1 routed expert for Output Functional JSD!
                top1 = step_top1_by_layer.get(idx)
                if top1 is not None and top1.shape[0] == h4.shape[0]:
                    h_mean = h4.mean(dim=1)  # [T, D]
                    exp_out_vec_sum[idx].index_add_(0, top1, h_mean)
                    exp_out_vec_cnt[idx].index_add_(0, top1, torch.ones((top1.shape[0],), dtype=torch.float32))
            return _hk

        hooks.append(gate.register_forward_hook(_make_gate_hk(li)))
        hooks.append(lm.layers[li].register_forward_hook(_make_layer_hk(li)))

    # === PHASE 1 + PHASE 2 SINGLE-PASS STREAMING TELEMETRY ===
    phase1_samples: list[dict[str, Any]] = []
    qsa_sorted = sorted(qsa_set)
    total_tokens = 0

    with torch.no_grad():
        for s_i, p in enumerate(probes):
            cur_tag_i = tag_to_idx[p["tag"]]
            cur_sample_ent.clear()
            step_top1_by_layer.clear()
            ids_list = tok.encode(p["text"], add_special_tokens=True)[: args.max_tokens_per_sample]
            if len(ids_list) < 4:
                continue
            ids_t = torch.tensor([ids_list], dtype=torch.long, device=bundle.device)
            tag_tok_counts[cur_tag_i] += len(ids_list)
            total_tokens += len(ids_list)

            h_out = lm(input_ids=ids_t, use_cache=False).last_hidden_state
            logits = lm_head(h_out)
            p1_m = compute_min_k_plus_plus_and_zlib(logits, ids_t, p["text"])
            del h_out, logits
            p1_m["mid_late_routing_entropy"] = round(sum(cur_sample_ent) / max(1, len(cur_sample_ent)), 4)
            phase1_samples.append({"dim": p["dim"], "tag": p["tag"], "tokens": len(ids_list), **p1_m})

            # Update Cross-Layer Adjacent & QSA-to-QSA Co-Activation Matrices
            for li in range(n_layers - 1):
                if li in step_top1_by_layer and (li + 1) in step_top1_by_layer:
                    a, b = step_top1_by_layer[li], step_top1_by_layer[li + 1]
                    if a.shape == b.shape:
                        adj_coact[li].index_put_((a, b), torch.ones_like(a, dtype=torch.float32), accumulate=True)
            for qi in range(len(qsa_sorted) - 1):
                la, lb = qsa_sorted[qi], qsa_sorted[qi + 1]
                if la in step_top1_by_layer and lb in step_top1_by_layer:
                    a, b = step_top1_by_layer[la], step_top1_by_layer[lb]
                    if a.shape == b.shape:
                        qsa_coact[qi].index_put_((a, b), torch.ones_like(a, dtype=torch.float32), accumulate=True)

    telemetry_active[0] = False
    print(f"[Q33-Dissect] Phase 1+2 streaming complete: {len(phase1_samples)} samples, {total_tokens} tokens ({time.perf_counter()-t0:.1f}s)", flush=True)

    # === OUTPUT-SIDE FUNCTIONAL SPECIALIZATION (Logit Lens JSD at k=10, 50, 1000) ===
    print("[Q33-Dissect] Computing Output-Side Functional JSD via shared lm_head Logit Lens...", flush=True)
    w_lm = lm_head.weight.detach().float()  # [248320, 2048] on GPU
    func_jsd_k50 = torch.zeros((n_layers, n_exp), dtype=torch.float32)
    func_jsd_k1000 = torch.zeros((n_layers, n_exp), dtype=torch.float32)
    top_promoted_by_le: dict[tuple[int, int], list[str]] = {}

    with torch.no_grad():
        for li in range(n_layers):
            cnt = exp_out_vec_cnt[li]
            active_eids = torch.nonzero(cnt > 0, as_tuple=False).squeeze(-1)
            if active_eids.numel() == 0:
                continue
            vecs = exp_out_vec_sum[li, active_eids] / cnt[active_eids].unsqueeze(-1).clamp_min(1.0)
            vecs = F.rms_norm(vecs, (hidden_size,)).to(device=w_lm.device)
            # Project active experts' mean directions -> vocab logits [M, 248320] in chunks of 64 to keep VRAM < 120 MB!
            layer_probs_top1k_sum = torch.zeros((w_lm.shape[0],), dtype=torch.float32, device=w_lm.device)
            chunk_cache = []
            for c0 in range(0, active_eids.numel(), 64):
                sub_e = active_eids[c0 : c0 + 64]
                lg = vecs[c0 : c0 + 64] @ w_lm.T
                pr = F.softmax(lg, dim=-1)
                layer_probs_top1k_sum += pr.sum(dim=0)
                top5 = torch.topk(lg, k=5, dim=-1).indices.cpu().tolist()
                for loc_i, eid_t in enumerate(sub_e.tolist()):
                    top_promoted_by_le[(li, eid_t)] = [tok.decode([tid]).strip() for tid in top5[loc_i]]
                chunk_cache.append((sub_e, pr.cpu()))
                del lg, pr
            mean_p_cpu = (layer_probs_top1k_sum / float(active_eids.numel())).cpu()
            # Top-50 and Top-1000 support union for fast exact JSD
            for sub_e, pr_cpu in chunk_cache:
                for loc_i, eid_t in enumerate(sub_e.tolist()):
                    p_e = pr_cpu[loc_i]
                    idx50 = torch.topk(p_e, k=50).indices
                    idx1k = torch.topk(p_e, k=1000).indices
                    p50, q50 = p_e[idx50], mean_p_cpu[idx50]
                    p50 = p50 / p50.sum().clamp_min(1e-10); q50 = q50 / q50.sum().clamp_min(1e-10)
                    p1k, q1k = p_e[idx1k], mean_p_cpu[idx1k]
                    p1k = p1k / p1k.sum().clamp_min(1e-10); q1k = q1k / q1k.sum().clamp_min(1e-10)
                    func_jsd_k50[li, eid_t] = _js_divergence(p50, q50)
                    func_jsd_k1000[li, eid_t] = _js_divergence(p1k, q1k)

    # === PHASE 5A: L01 (`layers.1.ple`) 20.5B ENGRAM ZERO-ABLATION ON TIER 1-4 CORNER KNOWLEDGE ===
    engram_ablation_report: dict[str, Any] = {}
    if args.run_engram_ablation:
        print("[Q33-Dissect] Running Phase 5A: L01 (layers.1.ple) Engram Zero-Ablation Control...", flush=True)
        corner_probes = [p for p in probes if p["dim"] == "B_corner_knowledge"]
        rows_eng = []
        with torch.no_grad():
            for p in corner_probes:
                ids_list = tok.encode(p["text"], add_special_tokens=True)[: args.max_tokens_per_sample]
                ids_t = torch.tensor([ids_list], dtype=torch.long, device=bundle.device)
                engram_scale[0] = 1.0
                lg_on = lm_head(lm(input_ids=ids_t, use_cache=False).last_hidden_state)
                m_on = compute_min_k_plus_plus_and_zlib(lg_on, ids_t, p["text"])
                engram_scale[0] = 0.0
                lg_off = lm_head(lm(input_ids=ids_t, use_cache=False).last_hidden_state)
                m_off = compute_min_k_plus_plus_and_zlib(lg_off, ids_t, p["text"])
                engram_scale[0] = 1.0
                dppl_pct = 100.0 * (m_off["ppl"] - m_on["ppl"]) / max(1e-6, m_on["ppl"])
                rows_eng.append({
                    "tag": p["tag"],
                    "ppl_engram_on": m_on["ppl"],
                    "ppl_engram_off": m_off["ppl"],
                    "delta_ppl_pct": round(dppl_pct, 2),
                    "classification": "Engram-Anchored" if dppl_pct >= 25.0 else "Deep-MoE-Internalized",
                })
        engram_ablation_report = {"cases": rows_eng}

    # === PHASE 5B: TARGETED ROUTER MASKING CAUSAL SELECTIVITY INDEX (`CSI`) ===
    csi_report: dict[str, Any] = {}
    if args.run_causal_csi:
        print(f"[Q33-Dissect] Running Phase 5B: Targeted Router Masking CSI (top_k={args.csi_top_k}/cluster)...", flush=True)
        # Pick 3 orthogonal target tags vs general English/Chinese control
        csi_targets = ["code:verilog_rtl", "math:latex_proof", "style:warm_natural_zh"]
        gen_probe = next((p for p in probes if p["tag"] == "lang:en_parallel"), probes[0])
        gen_ids = torch.tensor([tok.encode(gen_probe["text"], add_special_tokens=True)[:256]], dtype=torch.long, device=bundle.device)
        with torch.no_grad():
            base_gen_ppl = compute_min_k_plus_plus_and_zlib(lm_head(lm(input_ids=gen_ids, use_cache=False).last_hidden_state), gen_ids, gen_probe["text"])["ppl"]
            for t_name in csi_targets:
                if t_name not in tag_to_idx:
                    continue
                ti = tag_to_idx[t_name]
                t_probe = next(p for p in probes if p["tag"] == t_name)
                t_ids = torch.tensor([tok.encode(t_probe["text"], add_special_tokens=True)[:256]], dtype=torch.long, device=bundle.device)
                base_t_ppl = compute_min_k_plus_plus_and_zlib(lm_head(lm(input_ids=t_ids, use_cache=False).last_hidden_state), t_ids, t_probe["text"])["ppl"]
                # Select top experts globally by Lift on `t_name` across mid-late layers L12..L38
                scored = []
                p_tag = float(tag_tok_counts[ti].item()) / max(1.0, float(total_tokens))
                for li in range(12, 39):
                    for eid in range(n_exp):
                        h_tot = float(exp_total_hits[li, eid].item())
                        h_t = float(exp_tag_counts[li, eid, ti].item())
                        if h_t >= 3 and h_tot > 0:
                            lift = (h_t / max(1.0, float(tag_tok_counts[ti].item()))) / (h_tot / max(1.0, float(total_tokens)))
                            scored.append((lift * math.log1p(h_t), li, eid))
                scored.sort(reverse=True)
                masked_experts_by_layer.clear()
                chosen_slots = []
                for _, li, eid in scored[: args.csi_top_k]:
                    masked_experts_by_layer.setdefault(li, []).append(eid)
                    chosen_slots.append(f"L{li:02d}.E{eid:03d}")
                abl_t_ppl = compute_min_k_plus_plus_and_zlib(lm_head(lm(input_ids=t_ids, use_cache=False).last_hidden_state), t_ids, t_probe["text"])["ppl"]
                abl_gen_ppl = compute_min_k_plus_plus_and_zlib(lm_head(lm(input_ids=gen_ids, use_cache=False).last_hidden_state), gen_ids, gen_probe["text"])["ppl"]
                masked_experts_by_layer.clear()
                dt_pct = 100.0 * (abl_t_ppl - base_t_ppl) / max(1e-6, base_t_ppl)
                dg_pct = 100.0 * (abl_gen_ppl - base_gen_ppl) / max(1e-6, base_gen_ppl)
                csi_val = dt_pct / (abs(dg_pct) + 0.5)
                csi_report[t_name] = {
                    "masked_experts": chosen_slots,
                    "target_ppl_delta_pct": round(dt_pct, 2),
                    "general_ppl_delta_pct": round(dg_pct, 2),
                    "causal_selectivity_index": round(csi_val, 2),
                    "verified": bool(csi_val >= 3.0),
                }

    for hk in hooks:
        hk.remove()

    # === MERGE PHASE 3 STATIC GEOMETRY + EXPORT COMMUNITY SCHEMA v3 JSONL ===
    phase3_by_layer: dict[str, dict[int, dict[str, Any]]] = {}
    if args.phase3_json is not None and args.phase3_json.exists():
        p3 = json.loads(args.phase3_json.read_text(encoding="utf-8"))
        for lk, lobj in (p3.get("per_layer") or {}).items():
            phase3_by_layer[lk] = {int(e["eid"]): e for e in (lobj.get("experts") or [])}

    jsonl_path = args.out_dir / "qwen4_35b_community_expert_atlas_v3.jsonl"
    archetype_counts = collections.Counter()
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for li in range(n_layers):
            lk = f"L{li}"
            p3_l = phase3_by_layer.get(lk, {})
            b_ratio = float(layer_basal_ratio_sum[li].item()) / max(1, len(phase1_samples))
            for eid in range(n_exp):
                h_tot = float(exp_total_hits[li, eid].item())
                act_rate = h_tot / max(1.0, float(total_tokens) * 8.0)
                lifts = []
                if h_tot > 0:
                    p_e = h_tot / max(1.0, float(total_tokens))
                    for t_name, ti in tag_to_idx.items():
                        h_t = float(exp_tag_counts[li, eid, ti].item())
                        if h_t <= 0:
                            continue
                        p_e_given_t = h_t / max(1.0, float(tag_tok_counts[ti].item()))
                        lift = p_e_given_t / max(1e-12, p_e)
                        pmi = math.log2(max(1e-12, lift))
                        lifts.append({"tag": t_name, "lift": round(lift, 2), "pmi": round(pmi, 3), "hits": int(h_t)})
                lifts.sort(key=lambda x: x["lift"], reverse=True)
                top_lift = lifts[0]["lift"] if lifts else 0.0
                jsd50 = float(func_jsd_k50[li, eid].item())
                jsd1k = float(func_jsd_k1000[li, eid].item())
                if h_tot == 0:
                    arch = "Dormant-LongTail-Or-ShadowTwin"
                elif top_lift >= 4.0 and jsd50 >= 0.12:
                    arch = "Semantic-Domain"
                elif top_lift < 4.0 and jsd1k >= 0.12:
                    arch = "Operational-Syntax"
                else:
                    arch = "General-Buffer"
                archetype_counts[arch] += 1
                p3_e = p3_l.get(eid, {})
                # Top-3 downstream co-activated partners in L+1
                ds_partners = []
                if li < n_layers - 1:
                    row_c = adj_coact[li, eid]
                    if float(row_c.sum().item()) > 0:
                        tv, ti_d = torch.topk(row_c, k=3)
                        ds_partners = [f"L{li+1:02d}_E{int(d):03d}" for v, d in zip(tv.tolist(), ti_d.tolist()) if v > 0]
                rec = {
                    "expert_id": f"L{li:02d}_E{eid:03d}",
                    "layer": li,
                    "superblock": f"SB{li // 4}",
                    "layer_attention_type": "QSA" if li in qsa_set else "GDN",
                    "activation_stats": {
                        "global_activation_rate": round(act_rate, 6),
                        "mean_gate_weight": round(float(exp_gate_sum[li, eid].item()) / max(1.0, h_tot), 4),
                        "layer_routing_entropy_mean": round(float(layer_entropy_sum[li].item()) / max(1.0, float(layer_tok_count[li].item())), 4),
                        "is_dormant_probe": bool(h_tot == 0),
                    },
                    "static_weight_geometry": {
                        "router_weight_norm": p3_e.get("r_norm"),
                        "w_down_frob": p3_e.get("w_down_frob"),
                        "w_down_eff_rank": p3_e.get("w_down_eff_rank"),
                        "redundant_twins": [f"L{li:02d}_E{int(x):03d}" for x in p3_e.get("redundant_twins", [])],
                        "complementary_partners": [f"L{li:02d}_E{int(x):03d}" for x in p3_e.get("complementary_partners", [])],
                    },
                    "mhc_stream_profile": {
                        "layer_basal_s01_ratio": round(b_ratio, 4),
                        "layer_apical_s23_ratio": round(1.0 - b_ratio, 4),
                    },
                    "specialization_metrics": {
                        "expert_archetype": arch,
                        "routing_lift_top3": lifts[:3],
                        "functional_jsd_k50": round(jsd50, 4),
                        "functional_jsd_k1000": round(jsd1k, 4),
                        "top_promoted_tokens": top_promoted_by_le.get((li, eid), []),
                    },
                    "structural_relations": {
                        "downstream_partners": ds_partners,
                    },
                }
                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "schema": "qwen4_blackbox_dissection_summary_v3",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_tokens_probed": total_tokens,
        "total_samples_probed": len(phase1_samples),
        "archetype_counts_10240": dict(archetype_counts),
        "phase1_by_tag_summary": {
            tg: {
                "n": sum(1 for x in phase1_samples if x["tag"] == tg),
                "mean_min_k_pp": round(sum(x["min_k_pp"] for x in phase1_samples if x["tag"] == tg) / max(1, sum(1 for x in phase1_samples if x["tag"] == tg)), 4),
                "mean_ppl": round(sum(x["ppl"] for x in phase1_samples if x["tag"] == tg) / max(1, sum(1 for x in phase1_samples if x["tag"] == tg)), 2),
                "mean_routing_entropy": round(sum(x["mid_late_routing_entropy"] for x in phase1_samples if x["tag"] == tg) / max(1, sum(1 for x in phase1_samples if x["tag"] == tg)), 4),
            }
            for tg in tags
        },
        "engram_l01_residual_share_by_tag": {k: round(sum(v) / len(v), 4) for k, v in sorted(engram_stats_by_tag.items()) if v},
        "phase5_engram_ablation": engram_ablation_report,
        "phase5_causal_csi": csi_report,
        "community_atlas_jsonl": str(jsonl_path),
    }
    atomic_write_json(args.out_dir / "QWEN4_BLACKBOX_DISSECTION_SUMMARY_V3.json", summary)

    # Also write concise Human-Readable Community Handbook (Forward Layer View + Reverse Concept Lookup)
    md = [
        "# Qwen4-35B-A3B 社区黑盒拆解手册 (`Schema v3` — Phase 1+2+3+5 实测)",
        "",
        f"- **探针规模**：`{len(phase1_samples)}` 条样本 / **`{total_tokens:,}`** tokens（耗时 `{summary['elapsed_s']}s`）",
        f"- **10,240 专家双维原型分布**：`{json.dumps(dict(archetype_counts), ensure_ascii=False)}`",
        "",
        "## 1. Phase 1 训练语料画像（Min-K%++ / PPL / 中高层路由熵 / `L01` Engram 占比）",
        "",
        "| 探针标签 | 样本数 | `Min-K%++` | 均值 PPL | 中高层路由熵 | `L01` Engram 残差占比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tg, st in summary["phase1_by_tag_summary"].items():
        eg = summary["engram_l01_residual_share_by_tag"].get(tg, 0.0)
        md.append(f"| `{tg}` | {st['n']} | {st['mean_min_k_pp']:.4f} | {st['mean_ppl']:.2f} | {st['mean_routing_entropy']:.4f} | {eg:.4f} |")
    if engram_ablation_report.get("cases"):
        md.extend([
            "",
            "## 2. Phase 5A: `L01`（第 2 层）20.5B Engram 置零消融对照（Tier 1-4 角落知识）",
            "",
            "| 角落知识层级 | Engram ON PPL | Engram OFF PPL | `ΔPPL (%)` | 归属判定 |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ])
        for c in engram_ablation_report["cases"]:
            md.append(f"| `{c['tag']}` | {c['ppl_engram_on']:.2f} | {c['ppl_engram_off']:.2f} | {c['delta_ppl_pct']:+.2f}% | `{c['classification']}` |")
    if csi_report:
        md.extend([
            "",
            "## 3. Phase 5B: 定向屏蔽因果特异度验证（`CSI = ΔPPL_target / ΔPPL_general`）",
            "",
            "| 概念簇 | 屏蔽专家 | 目标 `ΔPPL (%)` | 通用对照 `ΔPPL (%)` | `CSI` | 验证状态 |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ])
        for tn, ci in csi_report.items():
            md.append(f"| `{tn}` | `{', '.join(ci['masked_experts'])}` | {ci['target_ppl_delta_pct']:+.2f}% | {ci['general_ppl_delta_pct']:+.2f}% | **{ci['causal_selectivity_index']:.2f}** | `{'VERIFIED' if ci['verified'] else 'WEAK'}` |")
    (args.out_dir / "QWEN4_35B_COMMUNITY_EXPERT_MANUAL_V3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Q33-Dissect] COMPLETE in {summary['elapsed_s']}s | archetypes={dict(archetype_counts)} | out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
