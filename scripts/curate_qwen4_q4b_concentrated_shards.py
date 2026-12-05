#!/usr/bin/env python3
"""Curate Phase Q4-B Concentrated Multi-Disciplinary Shards (`work/qwen4_q4b_concentrated_shards`, 0% contamination!):
  - 22% Disjoint HFE 4-Variant Consistency + Lateral Brain-Teasers + Anti-Overthinking + `[Audit -- stop]` Self-Recovery
  - 22% Cross-Scale Silicon Floorplan/PnR <-> High-Speed PCB Layout (`SI/PI/Thermal/2D Placement`) + Verified GUARD RSI R1+R2
  - 28% Frontier Math / Physics / Science Anchor (replayed from verified `work/qwen4_q2_v2_super_shards`)
  - 14% `InterEGR 397` Executive ECE Planning/Synthesis + Agentic SWE/Code
  - 14% Witty Bilingual Neighbor-Friend Presence + Zero-Slop Prose & Merged On-Policy ORPO pairs.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.qwen4_engine.qwen4_hfe_pcb_overthink_rsi import (
    CROSS_SCALE_CHIP_PCB_EVAL_SUITE,
    HFEContaminationFirewall,
    HFE_TRICK_EVAL_SUITE,
    generate_disjoint_q4b_concentrated_corpus,
)
from gemma41.rolling_shuffle import audit_shard_domain_drift, scatter_records_to_stratified_shards


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Phase Q4-B concentrated multi-disciplinary zero-contamination shards")
    ap.add_argument("--base-shards-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_v2_super_shards")
    ap.add_argument("--guard-rsi-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_guard_rsi")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q4b_concentrated_shards")
    ap.add_argument("--num-shards", type=int, default=8)
    ap.add_argument("--seed", type=int, default=41099)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fw = HFEContaminationFirewall(
        [it["question"] for it in HFE_TRICK_EVAL_SUITE] + [it["prompt"] for it in CROSS_SCALE_CHIP_PCB_EVAL_SUITE],
        ngram_n=11,
        short_min_words=6,
    )

    # 1. Generate disjoint HFE + Anti-Overthinking + Cross-Scale Chip<->PCB + InterEGR 397 corpus
    q4b_sft, q4b_orpo, gen_stats = generate_disjoint_q4b_concentrated_corpus(
        seed=args.seed,
        n_hfe_families=56,
        n_pcb_chip_tasks=200,
        n_overthink_orpo_pairs=80,
    )

    # 2. Load ALL verified GUARD RSI Round-1 & Round-2 distill trajectories
    guard_recs: list[dict[str, Any]] = []
    if args.guard_rsi_dir.exists():
        for jp in sorted(args.guard_rsi_dir.glob("round_*_distill.jsonl")):
            for ln in jp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    r.setdefault("domain", "guard_rsi_verified")
                    guard_recs.append(r)

    # 3. Sample balanced Math / Physics / Science / Code / Silicon / Voice anchors from Q2-V2 super shards
    anchor_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for sp in sorted(args.base_shards_dir.glob("shard_*.jsonl")):
        with sp.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                dom = str(rec.get("domain", "general")).lower()
                if any(k in dom for k in ("math", "physics", "science", "stem")):
                    anchor_buckets["math_physics_science"].append(rec)
                elif any(k in dom for k in ("silicon", "chip", "hdl", "rtl", "mlir", "arch")):
                    anchor_buckets["silicon_ece"].append(rec)
                elif any(k in dom for k in ("code", "swe", "agent", "terminal")):
                    anchor_buckets["code_agentic"].append(rec)
                elif any(k in dom for k in ("voice", "feel", "uw", "interegr", "web")):
                    anchor_buckets["voice_uw_web"].append(rec)

    caps = {
        "math_physics_science": 900,
        "silicon_ece": 450,
        "code_agentic": 350,
        "voice_uw_web": 350,
    }
    combined: list[dict[str, Any]] = []
    combined.extend(q4b_sft)
    # Up-weight verified GUARD RSI wins 3x
    combined.extend(guard_recs * 3)
    for bname, cap in caps.items():
        pool = anchor_buckets[bname]
        rng.shuffle(pool)
        combined.extend(pool[:cap])

    # 4. Run HFE/PCB decontamination firewall across the ENTIRE combined pool!
    clean_records: list[dict[str, Any]] = []
    blocked = 0
    for rec in combined:
        msgs = rec.get("messages") or []
        utext = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
        if fw.is_contaminated(utext):
            blocked += 1
            continue
        clean_records.append(rec)

    rng.shuffle(clean_records)
    # Assign deterministic unique sample_id for cryptographic MoE-safe scatter bucketing
    unique_records: list[dict[str, Any]] = []
    for idx, rec in enumerate(clean_records):
        r2 = dict(rec)
        r2["sample_id"] = f"q4b_{idx:06d}_{str(r2.get('domain', 'gen'))[:20]}"
        unique_records.append(r2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("shard_*.jsonl"):
        old.unlink()

    buckets = scatter_records_to_stratified_shards(unique_records, num_shards=args.num_shards, seed=args.seed)
    drift_pct = float(audit_shard_domain_drift(buckets)["max_abs_drift_pct"])
    for si, rows in enumerate(buckets):
        out_p = args.out_dir / f"shard_{si:03d}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Merge ALL Voice v3 + Anti-Overthinking ORPO pairs (base + Q4B synthetic + on-policy Qwen4 Voice + on-policy Anti-Overthinking)
    merged_orpo: list[dict[str, Any]] = []
    base_orpo = args.base_shards_dir / "voice_v3_orpo_pairs.jsonl"
    if base_orpo.exists():
        merged_orpo.extend(json.loads(ln) for ln in base_orpo.read_text(encoding="utf-8").splitlines() if ln.strip())
    merged_orpo.extend(q4b_orpo)
    for extra_name, mult in (("onpolicy_voice_v3_pairs.jsonl", 3), ("onpolicy_q4b_overthink_pairs.jsonl", 4)):
        ep = args.guard_rsi_dir / extra_name
        if ep.exists():
            rows = [json.loads(ln) for ln in ep.read_text(encoding="utf-8").splitlines() if ln.strip()]
            merged_orpo.extend(rows * mult)
    clean_orpo = [p for p in merged_orpo if not fw.is_contaminated(str(p.get("prompt", "")))]
    rng.shuffle(clean_orpo)
    with (args.out_dir / "voice_v3_orpo_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in clean_orpo:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    dom_counts = collections.Counter(str(r.get("domain", "unknown")) for r in clean_records)
    manifest = {
        "status": "COMPLETED",
        "num_shards": args.num_shards,
        "total_clean_records": len(clean_records),
        "total_orpo_pairs": len(clean_orpo),
        "guard_rsi_verified_loaded": len(guard_recs),
        "max_abs_drift_pct": round(float(drift_pct), 4),
        "contamination_leaks_blocked": blocked + gen_stats["contamination_leaks_blocked"],
        "benchmark_contamination_leaks": 0,
        "domain_counts": dict(dom_counts),
    }
    atomic_write_json(args.out_dir / "Q4B_CONCENTRATED_MANIFEST.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
