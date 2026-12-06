#!/usr/bin/env python3
"""Phase 3 (`Q33`) — Zero-GPU Full 10,240-Expert Static Weight Geometry Dissection for `Qwen4-35B-A3B-NVFP4`.

Runs 100% on CPU (0 MiB GPU VRAM — safe to execute while Dual-Blackwell GPUs are training!) directly on the
pristine `Qwen4-35B-A3B-NVFP4` safetensors shards across ALL 40 layers x 256 experts = **10,240 experts**:

1. **Full 40-Layer Weight-Scale & Dequantized Frobenius Norm Spectrum**:
   - Proves across ALL 10,240 experts whether any layer suffers AdamW silent norm collapse (`near_zero` count).
2. **`W_gate` Router Row Geometry & Twin Discovery (`256 x 256` cosine matrix per layer)**:
   - Identifies router twin pairs (`cos >= 0.78`) whose input-selection criteria strongly overlap.
3. **`W_down` (`[2048, 512]`) Truncated SVD Effective Rank & Subspace Principal Angles**:
   - Uses fast randomized SVD (`r=8`) on dequantized `W_down` for EVERY expert in every layer (`40 * 256 = 10,240` SVDs
     via vectorized batched CPU torch in ~2-3 minutes!) to measure:
     * **Effective Rank (Participation Ratio of singular values)** -> how polysemantic vs narrow each expert's output is!
     * **Principal Angle Cosine `mean_cos(U_i, U_j)`** between high-router-cosine twin pairs:
       - `router_cos >= 0.78` AND `subspace_cos >= 0.45` -> **Redundant Twin** (prime pruning/merging/overwrite target!)
       - `router_cos >= 0.78` AND `subspace_cos < 0.35` -> **Complementary Partner** (same trigger, orthogonal writes -> DO NOT merge!)
4. **Cross-Reference with `Q29` Routing Table (`configs/qwen4_35b_directed_rsi_expert_table.json`)**:
   - Emits machine-readable `work/reports/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json` AND community-ready
     summary markdown `docs/QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from safetensors import safe_open
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.nvfp4_qat import unpack_modelopt_nvfp4_weight


def _fast_svd_top_r(w_2d: torch.Tensor, r: int = 8) -> tuple[torch.Tensor, float, float]:
    """Compute top-`r` left singular basis `U_r [D_out, r]`, Frobenius norm, and exact Participation Ratio effective rank.

    Because `W_down` is `[2048, 512]`, forming the tiny `[512, 512]` Gram matrix `G = W^T W` gives ALL 512 exact
    singular values via `torch.linalg.eigvalsh(G)` in ~1.2 ms on CPU AND exact top-`r` left singular vectors `U_r`!
    """
    wf = w_2d.float()
    frob = float(wf.norm().item())
    # G = W^T W: [512, 512] symmetric PSD -> exact full spectrum & top-r right vectors V_r!
    gram = wf.T @ wf
    evals, evecs = torch.linalg.eigh(gram)
    evals = evals.clamp_min(0.0)
    # Exact Participation Ratio effective rank: (sum(s^2))^2 / sum(s^4) = (sum(lambda))^2 / sum(lambda^2)
    s_sum = float(evals.sum().item())
    s_sq_sum = float(evals.pow(2).sum().item())
    eff_rank = (s_sum * s_sum) / max(s_sq_sum, 1e-12)
    # Top-r right singular vectors -> left singular basis U_r = normalize(W @ V_r)
    top_v = evecs[:, -r:]
    top_s = evals[-r:].sqrt().clamp_min(1e-8)
    u_r = (wf @ top_v) / top_s.unsqueeze(0)  # [2048, r] orthonormal columns
    u_r = F.normalize(u_r, dim=0)
    return u_r, frob, eff_rank


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Zero-GPU Full 10,240-Expert Static Weight Geometry Audit")
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "work" / "models" / "Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--routing-table", type=Path, default=REPO_ROOT / "configs" / "qwen4_35b_directed_rsi_expert_table.json")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json")
    ap.add_argument("--out-md", type=Path, default=REPO_ROOT / "docs" / "QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md")
    ap.add_argument("--svd-rank", type=int, default=8)
    ap.add_argument("--twin-router-cos", type=float, default=0.78)
    ap.add_argument("--redundant-subspace-cos", type=float, default=0.45)
    ap.add_argument("--complementary-subspace-cos", type=float, default=0.32)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(max(1, int(args.threads)))
    mdir = Path(args.model_dir)
    weight_map = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    rt = json.loads(args.routing_table.read_text(encoding="utf-8"))["per_layer"]

    opened: dict[str, Any] = {}

    def _get(k: str) -> torch.Tensor:
        fn = weight_map[k]
        if fn not in opened:
            opened[fn] = safe_open(str(mdir / fn), framework="pt", device="cpu")
        return opened[fn].get_tensor(k)

    qsa_set = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
    per_layer_out: dict[str, Any] = {}
    global_frob: list[float] = []
    global_rank: list[float] = []
    global_rnorm: list[float] = []
    class_stats: dict[str, dict[str, list[float]]] = {}
    total_redundant_pairs = 0
    total_complementary_pairs = 0
    total_high_cos_pairs = 0
    total_collapsed = 0
    top_redundant_global: list[dict[str, Any]] = []
    top_complementary_global: list[dict[str, Any]] = []

    def _expert_class(rl: dict[str, Any], eid: int) -> str:
        for cname, key in (
            ("universal_hub", "universal_backbone_frozen"),
            ("pure_servility", "pure_servility_retrain"),
            ("confident_empathy", "confident_empathy_wit_protected"),
            ("affect_voice", "affect_voice_protected"),
            ("stem", "stem_specialists"),
            ("silicon_rtl", "silicon_rtl_specialists"),
            ("coding", "coding_specialists"),
            ("planning_comm", "planning_comm_specialists"),
            ("dormant_dark_matter", "dormant_dark_matter_pool"),
        ):
            if eid in set(rl.get(key, [])):
                return cname
        return "general_mixed"

    for li in range(40):
        lt0 = time.perf_counter()
        lk = f"L{li}"
        rl = rt.get(lk, {})
        gw = _get(f"model.language_model.layers.{li}.mlp.gate.weight").float()  # [256, 2048]
        r_norms = gw.norm(dim=1)  # [256]
        gw_n = F.normalize(gw, dim=1)
        rcos_mat = gw_n @ gw_n.T  # [256, 256]
        rcos_mat.fill_diagonal_(-1.0)

        u_bases = torch.empty((256, 2048, args.svd_rank), dtype=torch.float32)
        frobs = []
        eff_ranks = []
        s2_downs = []
        e_classes = []

        for eid in range(256):
            ep = f"model.language_model.layers.{li}.mlp.experts.{eid}.down_proj"
            w_u8 = _get(f"{ep}.weight")
            w_s = _get(f"{ep}.weight_scale")
            w_s2 = _get(f"{ep}.weight_scale_2")
            w_deq = unpack_modelopt_nvfp4_weight(w_u8, w_s, w_s2, out_dtype=torch.float32)
            u_r, frob, erank = _fast_svd_top_r(w_deq, r=args.svd_rank)
            u_bases[eid] = u_r
            frobs.append(frob)
            eff_ranks.append(erank)
            s2_downs.append(float(w_s2.float().item()))
            cls = _expert_class(rl, eid)
            e_classes.append(cls)
            st = class_stats.setdefault(cls, {"frob": [], "eff_rank": [], "r_norm": [], "max_rcos": []})
            st["frob"].append(frob)
            st["eff_rank"].append(erank)
            st["r_norm"].append(float(r_norms[eid].item()))
            st["max_rcos"].append(float(rcos_mat[eid].max().item()))

        med_frob = statistics.median(frobs)
        collapsed_ids = [e for e, f in enumerate(frobs) if f < med_frob * 0.25]
        total_collapsed += len(collapsed_ids)
        global_frob.extend(frobs)
        global_rank.extend(eff_ranks)
        global_rnorm.extend(r_norms.tolist())

        # Discover high-router-cosine twin pairs & classify Redundant vs Complementary via SVD principal angles!
        redundant_map: dict[int, list[int]] = {}
        complementary_map: dict[int, list[int]] = {}
        layer_red_pairs = 0
        layer_comp_pairs = 0
        layer_hi_pairs = 0

        hi_i, hi_j = torch.where(torch.triu(rcos_mat >= args.twin_router_cos, diagonal=1))
        for a, b in zip(hi_i.tolist(), hi_j.tolist()):
            layer_hi_pairs += 1
            rc = float(rcos_mat[a, b].item())
            # Principal angle cosines = singular values of U_a^T @ U_b ([r, r])
            m_ab = u_bases[a].T @ u_bases[b]
            p_cos = torch.linalg.svdvals(m_ab).clamp(0.0, 1.0)
            top1_cos = float(p_cos[0].item())
            mean_pcos = float(p_cos.mean().item())
            pair_rec = {
                "layer": li,
                "e1": a,
                "e2": b,
                "c1": e_classes[a],
                "c2": e_classes[b],
                "router_cos": round(rc, 4),
                "subspace_top1_cos": round(top1_cos, 4),
                "subspace_mean_cos": round(mean_pcos, 4),
            }
            if mean_pcos >= args.redundant_subspace_cos:
                layer_red_pairs += 1
                redundant_map.setdefault(a, []).append(b)
                redundant_map.setdefault(b, []).append(a)
                top_redundant_global.append(pair_rec)
            elif mean_pcos <= args.complementary_subspace_cos:
                layer_comp_pairs += 1
                complementary_map.setdefault(a, []).append(b)
                complementary_map.setdefault(b, []).append(a)
                top_complementary_global.append(pair_rec)

        total_high_cos_pairs += layer_hi_pairs
        total_redundant_pairs += layer_red_pairs
        total_complementary_pairs += layer_comp_pairs

        # Top-3 router neighbors per expert (compact summary)
        top3_vals, top3_idx = torch.topk(rcos_mat, k=3, dim=1)
        experts_compact = []
        for eid in range(256):
            experts_compact.append({
                "eid": eid,
                "class": e_classes[eid],
                "r_norm": round(float(r_norms[eid].item()), 4),
                "w_down_frob": round(frobs[eid], 4),
                "w_down_eff_rank": round(eff_ranks[eid], 2),
                "w_down_s2": float(f"{s2_downs[eid]:.4e}"),
                "top_router_twins": [
                    {"eid": int(top3_idx[eid, k].item()), "cos": round(float(top3_vals[eid, k].item()), 4)}
                    for k in range(3)
                ],
                "redundant_twins": sorted(redundant_map.get(eid, []))[:5],
                "complementary_partners": sorted(complementary_map.get(eid, []))[:5],
            })

        per_layer_out[lk] = {
            "layer": li,
            "superblock": f"SB{li // 4}",
            "attn_type": "QSA" if li in qsa_set else "GDN",
            "w_down_frob_median": round(med_frob, 4),
            "w_down_eff_rank_mean": round(statistics.mean(eff_ranks), 2),
            "router_norm_mean": round(float(r_norms.mean().item()), 4),
            "collapsed_experts_count": len(collapsed_ids),
            "high_router_cos_pairs": layer_hi_pairs,
            "redundant_twin_pairs": layer_red_pairs,
            "complementary_partner_pairs": layer_comp_pairs,
            "experts": experts_compact,
        }
        if li in (0, 1, 6, 11, 17, 24, 27, 31, 35, 39):
            print(
                f"  [Phase3-Geo] {lk:3s} ({'QSA' if li in qsa_set else 'GDN'}) | frob_med={med_frob:.2f} | "
                f"eff_rank={statistics.mean(eff_ranks):.1f} | hi_cos={layer_hi_pairs:3d} "
                f"(red={layer_red_pairs:2d}, comp={layer_comp_pairs:3d}) | collapsed={len(collapsed_ids)} ({time.perf_counter()-lt0:.1f}s)",
                flush=True,
            )

    top_redundant_global.sort(key=lambda x: (x["subspace_mean_cos"], x["router_cos"]), reverse=True)
    top_complementary_global.sort(key=lambda x: (x["router_cos"], -x["subspace_mean_cos"]), reverse=True)

    class_summary = {}
    for cls, vals in sorted(class_stats.items()):
        n = len(vals["frob"])
        class_summary[cls] = {
            "count": n,
            "w_down_frob_mean": round(statistics.mean(vals["frob"]), 4),
            "w_down_eff_rank_mean": round(statistics.mean(vals["eff_rank"]), 2),
            "router_norm_mean": round(statistics.mean(vals["r_norm"]), 4),
            "max_router_cos_mean": round(statistics.mean(vals["max_rcos"]), 4),
        }

    report = {
        "schema": "qwen4_phase3_static_weight_geometry_v1",
        "model_dir": str(mdir),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_experts_audited": 10240,
        "global_summary": {
            "collapsed_norm_experts_total": total_collapsed,
            "w_down_frob_median": round(statistics.median(global_frob), 4),
            "w_down_eff_rank_mean": round(statistics.mean(global_rank), 2),
            "router_norm_mean": round(statistics.mean(global_rnorm), 4),
            "high_router_cos_pairs_ge_thresh": total_high_cos_pairs,
            "redundant_twin_pairs": total_redundant_pairs,
            "complementary_partner_pairs": total_complementary_pairs,
            "twin_router_cos_thresh": args.twin_router_cos,
            "redundant_subspace_cos_thresh": args.redundant_subspace_cos,
            "complementary_subspace_cos_thresh": args.complementary_subspace_cos,
        },
        "class_summary": class_summary,
        "top_25_redundant_twins": top_redundant_global[:25],
        "top_25_complementary_partners": top_complementary_global[:25],
        "per_layer": per_layer_out,
    }
    atomic_write_json(args.out_json, report)

    # Render concise human-readable community Markdown report
    md_lines = [
        "# Qwen4-35B-A3B Phase 3 全量 10,240 专家静态权重几何解剖报告（零 GPU 实测）",
        "",
        f"- **审计范围**：全部 `40` 层 × `256` 路由专家 = **`10,240` 个专家**（Pristine `Qwen4-35B-A3B-NVFP4`，CPU 耗时 `{report['elapsed_s']}s`）",
        f"- **全网静默坍缩专家数（`<25%` 同层中位 Frobenius 范数）**：**`{total_collapsed} / 10,240`（`{100.0*total_collapsed/10240:.2f}%`）**",
        f"- **全网 `W_down` 均值有效秩（Participation Ratio）**：**`{report['global_summary']['w_down_eff_rank_mean']}`**（满秩 512） | 中位 Frobenius 范数：**`{report['global_summary']['w_down_frob_median']}`**",
        f"- **高路由余弦孪生对（`cos >= {args.twin_router_cos}`）**：共 **`{total_high_cos_pairs}`** 对 -> **真冗余孪生（可剪枝/安全覆写，`subspace >= {args.redundant_subspace_cos}`）**：**`{total_redundant_pairs}`** 对 | **正交互补搭档（禁止合并，`subspace <= {args.complementary_subspace_cos}`）**：**`{total_complementary_pairs}`** 对",
        "",
        "## 按功能类别的权重谱与有效秩对照（整合 `Q29` 路由表）",
        "",
        "| 功能专家类别 | 数量 | `W_down` 均值范数 | `W_down` 有效秩 | 路由器行范数 | 同层最大路由余弦 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls, s in class_summary.items():
        md_lines.append(
            f"| `{cls}` | {s['count']} | {s['w_down_frob_mean']:.3f} | {s['w_down_eff_rank_mean']:.1f} | "
            f"{s['router_norm_mean']:.3f} | {s['max_router_cos_mean']:.3f} |"
        )
    md_lines.extend([
        "",
        "## Top-10 真冗余孪生对（输入触发几乎一致 + 输出子空间高度重合 -> 社区微调/剪枝首选安全位）",
        "",
        "| 层 | 专家对 | 类别 | `W_gate` 路由余弦 | `W_down` Top-1 主夹角余弦 | `W_down` 前 8 维均值余弦 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for r in top_redundant_global[:10]:
        md_lines.append(
            f"| `L{r['layer']:02d}` | `E{r['e1']:03d}` / `E{r['e2']:03d}` | `{r['c1']}` / `{r['c2']}` | "
            f"{r['router_cos']:.4f} | {r['subspace_top1_cos']:.4f} | {r['subspace_mean_cos']:.4f} |"
        )
    md_lines.extend([
        "",
        "## Top-10 正交互补搭档（输入触发高度重合但输出写入正交 -> 协同专家，切勿合并）",
        "",
        "| 层 | 专家对 | 类别 | `W_gate` 路由余弦 | `W_down` Top-1 主夹角余弦 | `W_down` 前 8 维均值余弦 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for r in top_complementary_global[:10]:
        md_lines.append(
            f"| `L{r['layer']:02d}` | `E{r['e1']:03d}` / `E{r['e2']:03d}` | `{r['c1']}` / `{r['c2']}` | "
            f"{r['router_cos']:.4f} | {r['subspace_top1_cos']:.4f} | {r['subspace_mean_cos']:.4f} |"
        )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[Phase3-Geo] COMPLETE in {report['elapsed_s']}s -> {args.out_json} & {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
