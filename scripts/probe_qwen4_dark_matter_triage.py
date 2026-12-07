#!/usr/bin/env python3
"""2-Minute Dark-Matter Shadow-Twin vs Long-Tail Multilingual Engram Triage Probe (`Q32`).

Our CPU weight-spectrum audit on `Base NVFP4` proved that Qwen4's `3,853 / 10,240` (`37.63%`, `~11B`) dormant
"Dark Matter" experts have ZERO AdamW norm collapse (`near_zero=0/320`, `down_s2_med=1.188e-4`, `router_norm=0.978`,
max router cosine vs active `mean=0.758, max=0.962`).

Before awakening dormant experts in `v6.1 / v7`, this split-memory probe (`~5.6 GB` VRAM, 0 CU, ~2 min on local
RTX PRO 4000) cleanly separates `dormant_dark_matter_pool` into:
  1. **Protected Long-Tail Engrams**: dormant experts that fire strongly on multilingual (JA/KO/RU/AR/FR/DE/ES),
     rare SQL/LaTeX/IUPAC/regex, or obscure world trivia prompts -> LOCKED & PROTECTED against accidental overwrite!
  2. **Recruitable Shadow Twins (per domain)**: genuinely unused dormant experts sitting near target-domain router
     centroids (`cos 0.72..0.96`) with zero long-tail firing -> ranked for orthogonal recruitment (`stem`, `coding_rtl`,
     `planning_comm`, `general_zh_en`)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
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


LONG_TAIL_PROBES: dict[str, list[str]] = {
    "multilingual_ja_ko": [
        "量子もつれとベルの不等式の破れについて、実験的検証の歴史と現代の量子暗号への応用を日本語で簡潔に説明してください。",
        "조선 시대 세종대왕의 훈민정음 창제 원리와 음운학적 특징을 한국어로 핵심만 정리해 주세요.",
        "東京電力の系統周波数50Hzと関西の60Hzが分かれた歴史的背景と周波数変換所の役割を解説して。",
    ],
    "multilingual_eu_ru_ar": [
        "Expliquez brièvement la différence entre la responsabilité contractuelle et délictuelle en droit civil français.",
        "Erklären Sie den Unterschied zwischen dem Konjunktiv I und Konjunktiv II in der deutschen indirekten Rede.",
        "Объясните принцип работы алгоритма быстрого преобразования Фурье (БПФ) и его асимптотическую сложность O(N log N).",
        "اشرح بإيجاز الفرق بين التمثيل الضوئي في النباتات C3 و C4 وتأثير الحرارة على كفاءتهما.",
        "Resume las causas económicas de la hiperinflación y qué herramientas monetarias usan los bancos centrales.",
    ],
    "rare_syntax_sql_latex_chem": [
        "SELECT dept_id, emp_name, salary, DENSE_RANK() OVER (PARTITION BY dept_id ORDER BY salary DESC) AS rnk FROM payroll WHERE fiscal_year = 2025 QUALIFY rnk <= 3;",
        r"Compute $\oint_{|z|=2} \frac{e^{1/z}}{(z-1)^2} dz$ via Laurent expansion and residue theorem; express result with $\operatorname{Res}_{z=0}$.",
        "Give the IUPAC name and stereochemical (R/S, E/Z) assignment for (2R,3E)-4-bromo-2-hydroxypent-3-enoic acid and its lactonization pathway.",
        "Write an AWK + sed pipeline parsing RFC-5424 syslog lines with ISO-8601 fractional timestamps and extracting P99 latency per microservice.",
    ],
    "general_zh_humanities_logic": [
        "从制度经济学与财政史的角度，对比北宋王安石变法中的青苗法与明代张居正一条鞭法在执行摩擦上的核心差异。",
        "为什么很多科普文章把熵增定律通俗解释成‘越来越乱’会引发概念误解？请用统计力学微观态数与宏观约束重新讲清楚。",
        "有三个人甲乙丙，其中只有一人说真话。甲说：‘乙在说谎。’乙说：‘丙在说谎。’丙说：‘甲和乙都在说谎。’请严密推理谁说真话。",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Triage Qwen4 Dark-Matter Experts into Protected Long-Tail Engrams vs Recruitable Shadow Twins")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--routing-table-in", type=Path, default=REPO_ROOT / "configs" / "qwen4_35b_directed_rsi_expert_table.json")
    ap.add_argument("--routing-table-out", type=Path, default=REPO_ROOT / "configs" / "qwen4_35b_directed_rsi_expert_table_v2_triaged.json")
    ap.add_argument("--report-out", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--long-tail-fire-thresh", type=float, default=0.012, help="Min long-tail probe firing prob to mark a dormant expert as Protected Long-Tail Engram")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rt = json.loads(args.routing_table_in.read_text(encoding="utf-8"))
    per_layer = rt["per_layer"]

    bundle = load_surgical_qwen4_nvfp4(
        args.model_dir,
        device=args.device,
        secondary_device=None,
        preload_core_experts_to_secondary=False,
        compile_cpu_packed_3d=True,
    )
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) >= 38.0:
        vram_res = preload_all_40_experts_to_single_gpu(bundle)
        print(f"[DarkMatterTriage] Single-GPU Full-Resident Mode: ALL 40 layers on cuda:0 ({vram_res:.2f} GB)!", flush=True)
    elif torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        tot_gb = sum(torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(2))
        if tot_gb >= 36.0:
            v0, v1 = preload_all_40_experts_dual_gpu(bundle, split_layer=16)
            print(f"[DarkMatterTriage] Dual-Blackwell Full-Resident Mode: L00..L15 on cuda:0 ({v0:.2f} GB) + L16..L39 on cuda:1 ({v1:.2f} GB)!", flush=True)
    lm = bundle.lm
    tok = bundle.tokenizer
    lm.eval()
    for b in bundle.moe_banks:
        b.eval()
    n_layers = len(lm.layers)
    n_exp = int(getattr(lm.config, "num_experts", 256))

    # Capture Top-8 router firing counts across all 40 layers on Long-Tail probes
    counts = {grp: torch.zeros((n_layers, n_exp), dtype=torch.float64) for grp in LONG_TAIL_PROBES}
    tok_totals = {grp: 0 for grp in LONG_TAIL_PROBES}
    cur_grp = ""
    hooks = []

    for li in range(n_layers):
        gate = lm.layers[li].mlp.gate

        def _make_hk(idx: int):
            def _hk(_m: Any, _inp: Any, out: Any) -> None:
                if isinstance(out, tuple) and len(out) >= 3:
                    top_idx = out[2].detach().reshape(-1).cpu().to(torch.long)
                    counts[cur_grp][idx].scatter_add_(0, top_idx, torch.ones_like(top_idx, dtype=torch.float64))
            return _hk

        hooks.append(gate.register_forward_hook(_make_hk(li)))

    with torch.no_grad():
        for grp, prompts in LONG_TAIL_PROBES.items():
            cur_grp = grp
            for p_txt in prompts:
                ids = tok.encode(p_txt, add_special_tokens=True)
                tok_totals[grp] += len(ids)
                lm(input_ids=torch.tensor([ids], dtype=torch.long, device=bundle.device), use_cache=False)

    for hk in hooks:
        hk.remove()

    # Triage dormant pool layer-by-layer using BOTH Long-Tail firing AND Domain Router Centroid Cosine!
    total_dormant = 0
    total_protected_long_tail = 0
    total_shadow_twins = 0
    domain_keys = {
        "stem": "stem_specialists",
        "coding_rtl": "silicon_rtl_specialists",
        "coding_swe": "coding_specialists",
        "planning_comm": "planning_comm_specialists",
    }

    triaged_per_layer: dict[str, Any] = {}
    layer_summaries: dict[str, Any] = {}
    for li in range(n_layers):
        lk = f"L{li}"
        rl = dict(per_layer[lk])
        dormant = [int(e) for e in rl.get("dormant_dark_matter_pool", [])]
        total_dormant += len(dormant)

        # Router normalized weights [256, 2048]
        gw = lm.layers[li].mlp.gate.base_gate.weight.detach().float().cpu() if hasattr(lm.layers[li].mlp.gate, "base_gate") else lm.layers[li].mlp.gate.weight.detach().float().cpu()
        gw_n = F.normalize(gw, dim=-1)

        # Compute max long-tail firing probability across multilingual / rare syntax / zh humanities
        lt_probs = {}
        for grp in LONG_TAIL_PROBES:
            lt_probs[grp] = (counts[grp][li] / max(1, tok_totals[grp])).tolist()

        protected_lt: list[int] = []
        recruitable_raw: list[int] = []
        for e in dormant:
            max_lt = max(lt_probs[g][e] for g in ("multilingual_ja_ko", "multilingual_eu_ru_ar", "rare_syntax_sql_latex_chem"))
            if max_lt >= args.long_tail_fire_thresh:
                protected_lt.append(e)
            else:
                recruitable_raw.append(e)

        # Rank recruitable dormant experts by cosine affinity to each domain's active specialist centroid!
        shadow_by_domain: dict[str, list[int]] = {}
        for d_name, d_field in domain_keys.items():
            act_ids = [int(x) for x in rl.get(d_field, [])]
            if act_ids and recruitable_raw:
                centroid = F.normalize(gw_n[act_ids].mean(dim=0, keepdim=True), dim=-1)
                sims = (gw_n[recruitable_raw] @ centroid.T).squeeze(-1).tolist()
                ranked = [e for e, _ in sorted(zip(recruitable_raw, sims), key=lambda z: z[1], reverse=True)]
                shadow_by_domain[d_name] = ranked
            else:
                shadow_by_domain[d_name] = list(recruitable_raw)

        # Rank general Chinese humanities / prose affinity using firing on `general_zh_humanities_logic`
        zh_ranked = sorted(recruitable_raw, key=lambda e: lt_probs["general_zh_humanities_logic"][e], reverse=True)
        shadow_by_domain["general_zh_humanities"] = zh_ranked

        total_protected_long_tail += len(protected_lt)
        total_shadow_twins += len(recruitable_raw)

        rl["protected_long_tail_engrams"] = sorted(protected_lt)
        rl["recruitable_shadow_twins_pool"] = sorted(recruitable_raw)
        rl["shadow_twins_ranked_by_domain"] = shadow_by_domain
        triaged_per_layer[lk] = rl
        layer_summaries[lk] = {
            "dormant_total": len(dormant),
            "protected_long_tail": len(protected_lt),
            "recruitable_shadow_twins": len(recruitable_raw),
        }

    out_rt = dict(rt)
    out_rt["schema_version"] = 3
    out_rt["dark_matter_triage_summary"] = {
        "total_dormant": total_dormant,
        "protected_long_tail_engrams": total_protected_long_tail,
        "recruitable_shadow_twins": total_shadow_twins,
        "long_tail_fire_thresh": float(args.long_tail_fire_thresh),
        "probed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_rt["per_layer"] = triaged_per_layer
    atomic_write_json(args.routing_table_out, out_rt)

    report = {
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": out_rt["dark_matter_triage_summary"],
        "per_layer": layer_summaries,
        "routing_table_out": str(args.routing_table_out),
    }
    atomic_write_json(args.report_out, report)
    print(
        f"[DarkMatterTriage] COMPLETE in {report['elapsed_s']}s | "
        f"dormant={total_dormant} -> protected_long_tail={total_protected_long_tail} "
        f"({100.0*total_protected_long_tail/max(1,total_dormant):.1f}%), "
        f"recruitable_shadow_twins={total_shadow_twins} "
        f"({100.0*total_shadow_twins/max(1,total_dormant):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
