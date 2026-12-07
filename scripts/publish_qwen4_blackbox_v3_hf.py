#!/usr/bin/env python3
"""Atomically publish the Q33 Qwen4-35B-A3B Community Blackbox Dissection v3 bundle to HuggingFace.

Guarantees:
- ZERO model safetensors weight shards touched (preserves live `v4_super_omni` open weights byte-for-byte!).
- Single atomic `HfApi.create_commit` adding `blackbox_dissection_v3/` + root `qwen4_35b_directed_rsi_expert_table_v2_triaged.json`
  and cleanly appending the Q33 Blackbox Dissection v3 section to `README.md`.
- Zero secret exposure (uses cached HF CLI auth / `HF_TOKEN` env without ever logging tokens).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]

BLACKBOX_V3_README = """# Qwen4-35B-A3B Community Blackbox Dissection Suite (`Schema v3`, Apache-2.0)

Full white-box mechanistic dissection of pristine `Qwen4-35B-A3B-NVFP4` (`40` layers, `30` GDN + `10` QSA, `4`-stream `mHC`, `256` routed experts/layer = **`10,240` experts**, `L01` `20.5B` FP8 N-gram Engram PLE) probed across **`622` stratified read-only prompts / `457,427` tokens / `36` tags** (8 languages + STEM + Verilog RTL + Linux CLI + JSON Tool Calling + General Prose + Tier 1-4 Corner Knowledge + Counterfactual + Anti-Sycophancy + Multi-Hop Long Context) combined with full-network static `W_gate / W_down` SVD geometry across all `10,240` experts.

---

## Key Empirical Discoveries for Community Modding, Pruning & Fine-Tuning

1. **`L01` (`layers.1.ple`) 20.5B Engram Zero-Ablation Shockwave (Phase 5A)**:
   - Contributes **`16.8%-42.2%`** of `L01` residual norm (`42.2%` JSON/regex, `36.2%` benchmark phrasing, `33.9%-34.1%` Tier 3-4 long-tail).
   - Zeroing `layers.1.ple` detonates perplexity by **`+612%` to `+21,412%` (215x!)**:
     - `corner:tier1_head`: `4.58 -> 69.06` (`+1,406.65%`)
     - `corner:tier2_mid_domain`: `38.55 -> 274.71` (`+612.61%`)
     - **`corner:tier3_long_tail`** (Latin taxonomy / IATA / RFC / CAS): **`10.33 -> 2,222.01` (`+21,412.35%`, 215x)**
     - `corner:tier4_synthetic_zero`: `60.77 -> 1,108.27` (`+1,723.60%`)
     - `corner:counterfactual_conflict`: `9.09 -> 94.46` (`+939.12%`)
     - `wiki:temporal_2025_2026`: `23.81 -> 321.31` (`+1,249.34%`)
   - **Modding Red-Line**: Never prune, zero-out, or aggressively requantize `layers.1.ple`.

2. **All `10,240` Experts Are Full-Rank & `99.97%` Alive (Phase 2 + Phase 3)**:
   - **0 / 10,240 (`0.00%`)** norm-collapsed/dead experts; full-network `W_down` mean effective rank = **`348.43 / 512`**.
   - Under 8-language + multi-domain probing (`457K` tokens), **`10,237 / 10,240 (99.97%)`** fired (only 3 unhit: `L09_E131`, `L10_E008`, `L11_E193`, still full-rank `379-385 / 512`).
   - **Anti-Merging Warning**: Out of `9,069` high-router-cosine expert pairs (`W_gate cos >= 0.78`), **only `14` (`0.15%`) are true redundant twins**, while **`8,891` (`98.04%`) write into orthogonal `W_down` subspaces** (wide-basis complementary factoring). Do NOT blindly merge experts by router cosine or co-activation!
   - **Safe Dark-Matter Triage (`qwen4_35b_directed_rsi_expert_table_v2_triaged.json`)**: Splits the `1,280`-slot low-firing pool into **`502` (`39.2%`) protected long-tail multilingual engrams** (`L39: 26/32 = 81.3%`) vs **`778` (`60.8%`) safe recruitable shadow twins** ranked by domain router centroid affinity.

3. **4-Stream `mHC` Basal-vs-Apical Phase Inversion & `L36..L39` Output-Syntax Crystallization (Phase 2)**:
   - `L00..L03`: `Apical [s2,s3]` dominates (`87.6% -> 71.9%`), receiving embeddings & `L01` Engram.
   - `L11 (QSA)`: Exact `50/50` crossover (`Basal 49.87% / Apical 50.13%`).
   - `L18..L35`: `Basal [s0,s1]` surges to **`77.5%` peak** (`L33..L35` Semantic-Domain specialist explosion: `48 -> 88 -> 124`).
   - `L36..L39`: `Apical` rebounds (`43.1%`) and **100% of all `41` `Operational-Syntax` experts** (broad input, razor-sharp output Logit-Lens JSD) live exclusively in `L36..L39` — e.g. `L37_E241` (`<|endoftext|>`/`<|im_start|>` turn-boundary specialist), `L39_E108` (`')', '),', ';'` closing delimiter specialist), `L39_E130` (`',', 'and', '(', 'or'`), `L39_E016` / `L39_E151` (Markdown code/table syntax).
   - **Modding Red-Line**: Avoid large direct weight edits across consecutive `L24..L31` `out_proj` matrices (the peak `Basal` highway), as perturbing the GDN recurrent transition destabilizes long-horizon `<think>` convergence.

4. **Causal Selectivity Verification (`Phase 5B CSI = 20.12`)**:
   - Masking just **6 / 10,240 (`0.058%`)** Verilog RTL experts (`L28.E064, L24.E050, L29.E077, L16.E212, L34.E237, L33.E089`) increases `code:verilog_rtl` PPL by **`+22.14%`** vs only **`+0.60%`** on general English (`CSI = 20.12`, verified).

---

## Quick-Start: Query the 10,240-Expert Atlas in Python

```python
import json

with open("qwen4_35b_community_expert_atlas_v3.jsonl", encoding="utf-8") as f:
    atlas = [json.loads(line) for line in f]

# 1. Inspect all 41 Operational-Syntax experts (concentrated in L36..L39)
op_syntax = [e for e in atlas if e["specialization_metrics"]["expert_archetype"] == "Operational-Syntax"]
print("Operational-Syntax count:", len(op_syntax))

# 2. Find top Semantic-Domain experts for any tag (e.g. code:verilog_rtl, lang:ja_wiki, format:json_tool_ops)
rtl = sorted(
    (
        (lt["lift"], lt["hits"], e["expert_id"], e["specialization_metrics"]["functional_jsd_k50"])
        for e in atlas
        for lt in e["specialization_metrics"]["routing_lift_top3"]
        if lt["tag"] == "code:verilog_rtl" and lt["hits"] >= 100
    ),
    reverse=True,
)[:10]
print("Top Verilog RTL experts:", rtl)

# 3. Check orthogonal complementary partners vs true redundant twins before pruning/merging
l38_e171 = next(e for e in atlas if e["expert_id"] == "L38_E171")
print(l38_e171["static_weight_geometry"])
```

---

## Included Files

| File | Description |
| :--- | :--- |
| `qwen4_35b_community_expert_atlas_v3.jsonl` | Complete `10,240`-expert Schema v3 JSONL (activation stats, static `W_gate/W_down` SVD geometry, 4-stream `mHC` Basal/Apical ratios, `Routing Lift/PMI`, Logit-Lens `Functional JSD`, promoted tokens, `L -> L+1` co-activation partners) |
| `QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json` | Full `10,240`-expert static `W_gate` / `W_down` SVD spectrum & all `9,069` high-cosine pairs (`14` redundant twins vs `8,891` orthogonal complementary partners) |
| `QWEN4_BLACKBOX_DISSECTION_SUMMARY_V3.json` | Aggregated Phase 1 (`Min-K%++`, PPL, routing entropy, `L01` share), Phase 5A (`L01` Engram ablation), and Phase 5B (`CSI`) receipts |
| `QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json` | 40-layer triage separating `502` protected long-tail engrams vs `778` safe recruitable shadow twins |
| `../qwen4_35b_directed_rsi_expert_table_v2_triaged.json` | Drop-in Apache-2.0 triaged routing table for surgical 16-24 GB MoE fine-tuning |
| `QWEN4_BLACKBOX_DISSECTION_RESULTS_V3.md` | Full experimental analysis & community modding playbook (Chinese/bilingual) |
| `QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md` | Detailed Phase 3 static weight geometry report |
| `QWEN4_BLACKBOX_DISSECTION_MASTER_PLAN.md` | Full 5-Phase / 6-Dimension dissection protocol specification |
| `QWEN4_35B_COMMUNITY_EXPERT_MANUAL_V3.md` | Concise Phase 1 / Phase 5 lookup tables |
| `scripts/probe_qwen4_*.py` | Reproducible open-source Python scripts (CPU Phase 3 geometry + Dual-GPU/Single-GPU Phase 1/2/5 + Dark-Matter Triage) |
"""

README_APPEND_MARKER = "## Qwen4-35B-A3B Full Blackbox Dissection v3 (`blackbox_dissection_v3/`)"

README_APPEND_SECTION = f"""
{README_APPEND_MARKER}

> **Community Modding Update (Schema v3, Apache-2.0, `457,427` tokens / `622` probes / all `10,240` experts)**: Live `v4_super_omni` weights remain unchanged while we open-source our complete 5-Phase white-box dissection suite under [`blackbox_dissection_v3/`](blackbox_dissection_v3/README.md) plus the triaged routing table [`qwen4_35b_directed_rsi_expert_table_v2_triaged.json`](qwen4_35b_directed_rsi_expert_table_v2_triaged.json).

| Dissection Pillar | Key Empirical Finding on Pristine `Qwen4-35B-A3B-NVFP4` | Community Modding Action |
| :--- | :--- | :--- |
| **Phase 5A: `L01` 20.5B Engram Ablation** | `layers.1.ple` carries `16.8%-42.2%` of `L01` residual norm; zeroing it causes **`+612%` to `+21,412%` (215x!)** PPL collapse on Tier-3 long-tail entities (`10.33 -> 2,222.01`) | **Never prune, zero, or aggressively requantize `L01` Engram** |
| **Phase 2+3: "Dark Matter" Solved** | **`0 / 10,240` dead experts** (mean `W_down` eff-rank `348.43 / 512`); **`10,237 / 10,240 (99.97%)`** fire under 8-language + multi-domain probes; `9,069` high-router-cosine pairs are **`98.04%` (`8,891`) orthogonal complementary partners** vs only `14` (`0.15%`) redundant twins | **Do NOT merge experts by router cosine**; use [`qwen4_35b_directed_rsi_expert_table_v2_triaged.json`](qwen4_35b_directed_rsi_expert_table_v2_triaged.json) (`502` protected long-tail vs `778` safe recruitable shadow twins) |
| **Phase 2: 4-Stream `mHC` Phase Inversion** | `L00..L03` Apical-led (`87.6%`) -> **`L11 (QSA)` exact `50/50` crossover** -> `L18..L35` Basal-led (`77.5%` peak) -> `L36..L39` Apical rebound (`43.1%`) hosting **100% of all `41` `Operational-Syntax` experts** (e.g. `L37_E241` EOS/turn-boundary, `L39_E108` closing delimiters) | Keep `L24..L31` Basal `out_proj` perturbations gentle to protect GDN long-`<think>` stability; target `L36..L39` for formatting/EOS control |
| **Phase 5B: Causal Selectivity (`CSI`)** | Masking just **6 / 10,240 (`0.058%`)** Verilog RTL experts (`L28.E064, L24.E050, L29.E077, L16.E212, L34.E237, L33.E089`) raises Verilog PPL **`+22.14%`** vs **`+0.60%`** general English (**`CSI = 20.12`**, verified) | Directly enables surgical `<1%` parameter domain-editing without general degradation |

- **Downloadable Full Atlas**: [`blackbox_dissection_v3/qwen4_35b_community_expert_atlas_v3.jsonl`](blackbox_dissection_v3/qwen4_35b_community_expert_atlas_v3.jsonl) (`10 MB`, all `10,240` experts), [`blackbox_dissection_v3/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json`](blackbox_dissection_v3/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json) (`5.8 MB`), [`blackbox_dissection_v3/QWEN4_BLACKBOX_DISSECTION_RESULTS_V3.md`](blackbox_dissection_v3/QWEN4_BLACKBOX_DISSECTION_RESULTS_V3.md), and reproducible scripts under [`blackbox_dissection_v3/scripts/`](blackbox_dissection_v3/README.md).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Atomically publish Q33 Blackbox Dissection v3 suite to HuggingFace")
    ap.add_argument("--repo-id", type=str, default="TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    api = HfApi()
    who = api.whoami()
    print(f"[Q33-HF-Publish] Authenticated HF user: {who.get('name')} | target: {args.repo_id}", flush=True)

    # Required files staged from local repo + work/reports
    file_map: list[tuple[str, Path]] = [
        ("qwen4_35b_directed_rsi_expert_table_v2_triaged.json", REPO_ROOT / "configs/qwen4_35b_directed_rsi_expert_table_v2_triaged.json"),
        ("blackbox_dissection_v3/qwen4_35b_community_expert_atlas_v3.jsonl", REPO_ROOT / "work/reports/qwen4_blackbox_v3/qwen4_35b_community_expert_atlas_v3.jsonl"),
        ("blackbox_dissection_v3/QWEN4_BLACKBOX_DISSECTION_SUMMARY_V3.json", REPO_ROOT / "work/reports/qwen4_blackbox_v3/QWEN4_BLACKBOX_DISSECTION_SUMMARY_V3.json"),
        ("blackbox_dissection_v3/QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json", REPO_ROOT / "work/reports/qwen4_blackbox_v3/QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json"),
        ("blackbox_dissection_v3/QWEN4_35B_COMMUNITY_EXPERT_MANUAL_V3.md", REPO_ROOT / "work/reports/qwen4_blackbox_v3/QWEN4_35B_COMMUNITY_EXPERT_MANUAL_V3.md"),
        ("blackbox_dissection_v3/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json", REPO_ROOT / "work/reports/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json"),
        ("blackbox_dissection_v3/QWEN4_BLACKBOX_DISSECTION_RESULTS_V3.md", REPO_ROOT / "docs/QWEN4_BLACKBOX_DISSECTION_RESULTS_V3.md"),
        ("blackbox_dissection_v3/QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md", REPO_ROOT / "docs/QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md"),
        ("blackbox_dissection_v3/QWEN4_BLACKBOX_DISSECTION_MASTER_PLAN.md", REPO_ROOT / "docs/QWEN4_BLACKBOX_DISSECTION_MASTER_PLAN.md"),
        ("blackbox_dissection_v3/scripts/probe_qwen4_static_weight_geometry.py", REPO_ROOT / "scripts/probe_qwen4_static_weight_geometry.py"),
        ("blackbox_dissection_v3/scripts/probe_qwen4_blackbox_full_dissection.py", REPO_ROOT / "scripts/probe_qwen4_blackbox_full_dissection.py"),
        ("blackbox_dissection_v3/scripts/probe_qwen4_dark_matter_triage.py", REPO_ROOT / "scripts/probe_qwen4_dark_matter_triage.py"),
    ]

    missing = [str(p) for _, p in file_map if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Q33 publish artifacts: {missing}")

    # Download live README.md so we never overwrite or regress existing v4 Model Card content
    live_readme_path = Path(hf_hub_download(args.repo_id, "README.md"))
    live_readme = live_readme_path.read_text(encoding="utf-8")
    if README_APPEND_MARKER in live_readme:
        head = live_readme.split(README_APPEND_MARKER)[0].rstrip()
        updated_readme = head + "\n" + README_APPEND_SECTION.lstrip()
    else:
        updated_readme = live_readme.rstrip() + "\n" + README_APPEND_SECTION

    operations: list[CommitOperationAdd] = [
        CommitOperationAdd(path_in_repo="blackbox_dissection_v3/README.md", path_or_fileobj=BLACKBOX_V3_README.encode("utf-8")),
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=updated_readme.encode("utf-8")),
    ]
    total_bytes = len(BLACKBOX_V3_README.encode("utf-8")) + len(updated_readme.encode("utf-8"))
    for repo_path, local_path in file_map:
        sz = local_path.stat().st_size
        total_bytes += sz
        print(f"  + {repo_path:72s} ({sz/1e6:6.2f} MB)", flush=True)
        operations.append(CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path)))

    print(f"[Q33-HF-Publish] Staged {len(operations)} files ({total_bytes/1e6:.2f} MB total; 0 weight shards touched!)", flush=True)
    if args.dry_run:
        print("[Q33-HF-Publish] --dry-run set; skipping remote commit.", flush=True)
        return

    commit_info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=operations,
        commit_message="docs(q33): open-source Qwen4-35B-A3B Blackbox Dissection v3 (10,240-expert Schema v3 JSONL, Phase 3 SVD geometry, L01 Engram ablation, CSI 20.12 & triaged routing table)",
    )
    elapsed = time.perf_counter() - t0
    print(f"[Q33-HF-Publish] PUBLISHED cleanly in {elapsed:.1f}s!", flush=True)
    print(f"  commit_oid: {commit_info.oid}", flush=True)
    print(f"  commit_url: {commit_info.commit_url}", flush=True)


if __name__ == "__main__":
    main()
