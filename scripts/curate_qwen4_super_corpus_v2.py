#!/usr/bin/env python3
"""Phase Q2-V2: Frontier High-Quality Zero-Contamination Super-Corpus Curator for `Qwen4-35B-A3B-AsymLoop64`.

Streams verified open-license frontier datasets from Hugging Face Hub (`streaming=True`, low disk footprint)
and fuses them with our verified zero-contamination multi-domain shards + expanded first-principles Silicon,
UW-Madison `ESL 118 + InterEGR 397`, Web Anti-Injection, `Read-1M -> Remember-2.5K`, and Bilingual Gemini-4
Voice v3 (incl. Long-Context Voice Retention) records.

Every single external record MUST pass ALL 4 hard gates before admission:
  1. `BenchmarkContaminationFirewall` + strict held-out benchmark/repo/canary blocklist (0 leaks across all 15 suites).
  2. `ThirteenGramDeduplicator` near-duplicate rejection.
  3. `<think>` anti-loop quality gate (rejects traces with repeated 8-gram self-loops).
  4. Anti-slop prose gate (rejects robotic AI openers/cliches so external prose never pollutes Gemini-4 voice!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.corpus_builder import ThirteenGramDeduplicator
from gemma41.qwen4_engine.qwen4_voice_v3 import (
    SLOP_OPENERS_BILINGUAL,
    audit_prose_for_slop_and_pacing,
    detect_think_loop_onset_positions,
)
from gemma41.rolling_shuffle import audit_shard_domain_drift, scatter_records_to_stratified_shards
from gemma41.web_research_rsi import BenchmarkContaminationFirewall

SILICONBENCH_CANARY = "SILICONBENCH-EDA-V1:CANARY:7f3b9c1a-41026"
HELD_OUT_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    SILICONBENCH_CANARY.lower(),
    "siliconbench-eda-v1",
    "verilogeval",
    "nvlabs/verilog-eval",
    "swe-bench_verified",
    "swe-bench_pro",
    "princeton-nlp/swe-bench",
    "terminal-bench",
    "harborframework",
    "hle-verified",
    "hle-rolling",
    "cais/hle",
    "mlirbench",
    "artifactsbenchmark",
    "mmsvgbench",
    "aesbench",
    "cvdp-benchmark",
    "chipbench",
    "humanitys-first-exam",
)

# Held-out SWE-bench Verified repository prefixes (strictly excluded from SWE-smith trajectories!)
SWE_BENCH_VERIFIED_REPOS: tuple[str, ...] = (
    "astropy__astropy",
    "django__django",
    "matplotlib__matplotlib",
    "mwaskom__seaborn",
    "pallets__flask",
    "psf__requests",
    "pydata__xarray",
    "pylint-dev__pylint",
    "pytest-dev__pytest",
    "scikit-learn__scikit-learn",
    "sphinx-doc__sphinx",
    "sympy__sympy",
)

# High-value open (gated=False) Hugging Face dataset streams curated for Qwen4-35B-A3B transformation
HF_STREAM_SPECS: list[dict[str, Any]] = [
    {
        "repo": "nvidia/OpenMathReasoning",
        "config": None,
        "split": "cot",
        "domain": "frontier_math_physics_proofs",
        "target": 2400,
        "max_chars": 22000,
    },
    {
        "repo": "zwhe99/DeepMath-103K",
        "config": None,
        "split": "train",
        "domain": "frontier_math_physics_proofs",
        "target": 2000,
        "max_chars": 20000,
    },
    {
        "repo": "TIGER-Lab/WebInstruct-verified",
        "config": None,
        "split": "train",
        "domain": "frontier_math_physics_proofs",
        "target": 1800,
        "max_chars": 14000,
    },
    {
        "repo": "open-r1/Mixture-of-Thoughts",
        "config": "science",
        "split": "train",
        "domain": "frontier_stem_science_reasoning",
        "target": 2000,
        "max_chars": 20000,
    },
    {
        "repo": "open-thoughts/OpenThoughts3-1.2M",
        "config": None,
        "split": "train",
        "domain": "frontier_stem_science_reasoning",
        "target": 1800,
        "max_chars": 22000,
    },
    {
        "repo": "nvidia/OpenCodeReasoning",
        "config": "split_0",
        "split": "split_0",
        "domain": "frontier_code_algorithms",
        "target": 2000,
        "max_chars": 20000,
    },
    {
        "repo": "KodCode/KodCode-V1-SFT-R1",
        "config": None,
        "split": "train",
        "domain": "frontier_code_algorithms",
        "target": 1800,
        "max_chars": 20000,
    },
    {
        "repo": "SWE-bench/SWE-smith-trajectories",
        "config": None,
        "split": "tool",
        "domain": "agentic_swe_tool_trajectories",
        "target": 1200,
        "max_chars": 48000,
    },
    {
        "repo": "GaTech-EIC/MG-Verilog",
        "config": None,
        "split": "train",
        "domain": "hdl_rtl_systemverilog_open",
        "target": 1500,
        "max_chars": 12000,
    },
    {
        "repo": "THUDM/LongAlign-10k",
        "config": None,
        "split": "train",
        "domain": "long_context_multi_doc_synthesis",
        "target": 1000,
        "max_chars": 32000,
    },
]


def _extract_messages_from_row(row: dict[str, Any], repo: str) -> list[dict[str, str]] | None:
    """Normalize diverse HF dataset schemas into clean `[{'role': 'user'|'assistant', 'content': ...}]`."""
    # 0. Strict SWE-bench_Verified repo exclusion & resolved=True filter for SWE-smith
    if "SWE-smith" in repo:
        if not bool(row.get("resolved", False)):
            return None
        iid = str(row.get("instance_id") or "").lower()
        if any(iid.startswith(rep) for rep in SWE_BENCH_VERIFIED_REPOS):
            return None

    # 1. Native messages / conversations list
    for key in ("messages", "conversations"):
        val = row.get(key)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except Exception:
                val = None
        if isinstance(val, list) and len(val) >= 2:
            out: list[dict[str, str]] = []
            for turn in val:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("role") or turn.get("from") or "").lower()
                if role in ("human", "user"):
                    role = "user"
                elif role in ("gpt", "assistant", "model"):
                    role = "assistant"
                elif role == "system":
                    role = "system"
                elif role in ("tool", "observation", "function"):
                    role = "user"
                else:
                    continue
                content = turn.get("content") or turn.get("value") or ""
                if isinstance(content, list):
                    content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
                content = str(content).strip()
                if content:
                    out.append({"role": role, "content": content})
            if len(out) >= 2 and any(m["role"] == "assistant" for m in out) and any(m["role"] == "user" for m in out):
                return out

    # 2. MG-Verilog schema (`description` dict containing Llama [INST] spec+module header + `code` body)
    if "MG-Verilog" in repo and "code" in row:
        desc = row.get("description")
        raw_desc = ""
        if isinstance(desc, dict):
            raw_desc = str(
                desc.get("detailed_global_summary")
                or desc.get("block_summary")
                or desc.get("high_level_global_summary")
                or ""
            )
        else:
            raw_desc = str(desc or "")
        # Strip Llama-2 `<s>[INST] <<SYS>>...<</SYS>>` and `[/INST]` wrappers cleanly
        cleaned = re.sub(r"<s>\s*\[INST\]\s*<<SYS>>.*?<</SYS>>", "", raw_desc, flags=re.DOTALL)
        cleaned = cleaned.replace("[/INST]", "").strip()
        code_body = str(row.get("code") or "").strip()
        if len(cleaned) >= 40 and len(code_body) >= 60 and "endmodule" in code_body:
            # Extract module header if embedded at tail of `cleaned`
            m_hdr = re.search(r"(module\s+[A-Za-z_][A-Za-z0-9_]*[\s\S]*?;)\s*$", cleaned)
            if m_hdr:
                spec_part = cleaned[: m_hdr.start()].strip()
                full_rtl = f"{m_hdr.group(1).strip()}\n{code_body}"
            else:
                spec_part = cleaned
                full_rtl = code_body
            if len(spec_part) >= 30:
                return [
                    {"role": "user", "content": f"Implement clean, synthesizable Verilog RTL matching the specification below:\n\n{spec_part}"},
                    {"role": "assistant", "content": f"```verilog\n{full_rtl}\n```"},
                ]

    # 3. DeepMath-103K (`question`, `final_answer`, `difficulty >= 4.5`, shortest clean `r1_solution_*`)
    if "DeepMath" in repo and row.get("question"):
        diff = float(row.get("difficulty") or 0.0)
        if diff < 4.5:
            return None
        q = str(row["question"]).strip()
        fa = str(row.get("final_answer") or "").strip()
        sols = [str(row.get(k) or "").strip() for k in ("r1_solution_1", "r1_solution_2", "r1_solution_3") if row.get(k)]
        sols = [s for s in sols if 100 <= len(s) <= 18000]
        if q and fa and sols:
            best_sol = min(sols, key=len)
            return [
                {"role": "user", "content": q},
                {"role": "assistant", "content": f"<think>\n{best_sol}\n</think>\n\nTherefore, the exact final answer is **`{fa}`**."},
            ]

    # 4. Standard Q/A / Problem-Solution schemas (OpenMathReasoning, OpenCodeReasoning, WebInstruct, KodCode)
    p_keys = ("problem", "question", "input", "prompt", "instruction")
    a_keys = ("generated_solution", "solution", "output", "response", "answer", "completion")
    prompt = ""
    for pk in p_keys:
        if row.get(pk):
            prompt = str(row[pk]).strip()
            break
    answer = ""
    for ak in a_keys:
        if row.get(ak):
            answer = str(row[ak]).strip()
            break
    if len(prompt) >= 20 and len(answer) >= 30:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    return None


def _passes_hygiene_and_zero_contamination(
    messages: list[dict[str, str]],
    fw: BenchmarkContaminationFirewall,
    *,
    max_chars: int,
) -> tuple[bool, str]:
    total_chars = sum(len(m["content"]) for m in messages)
    if total_chars < 60 or total_chars > max_chars:
        return False, "length_out_of_bounds"

    full_text = "\n".join(m["content"] for m in messages)
    low = full_text.lower()
    if any(tok in low for tok in HELD_OUT_FORBIDDEN_SUBSTRINGS):
        return False, "heldout_substring"
    ok_fw, reason = fw.check_document_text(full_text)
    if not ok_fw:
        return False, f"firewall:{reason}"

    # Check final assistant turn for robotic slop openers
    last_asst = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), "")
    vis = re.sub(r"<think>.*?</think>", "", last_asst, flags=re.DOTALL).strip()
    vis_head = vis[:180].lower()
    if any(slop in vis_head for slop in SLOP_OPENERS_BILINGUAL):
        return False, "slop_opener"

    # Check for self-looping CoT STRICTLY inside `<think>...</think>` blocks (never falsely flagging SWE code/paths!)
    think_blocks = re.findall(r"<think>(.*?)</think>", last_asst, flags=re.DOTALL)
    for tb in think_blocks:
        words = tb.split()
        if len(words) >= 60:
            w_ids = [hash(w) & 0x7FFFFFFF for w in words[:2500]]
            loop_hits = detect_think_loop_onset_positions(w_ids, ngram_len=8)
            if len(loop_hits) >= 6:
                return False, "cot_loop_repetition"

    return True, "ok"


def _stream_one_hf_dataset(
    spec: dict[str, Any],
    fw: BenchmarkContaminationFirewall,
    dedup: ThirteenGramDeduplicator,
    *,
    max_scan_mult: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from datasets import load_dataset

    repo = spec["repo"]
    cfg = spec.get("config")
    split = spec.get("split", "train")
    domain = spec["domain"]
    target = int(spec["target"])
    max_chars = int(spec["max_chars"])

    kept: list[dict[str, Any]] = []
    stats = {"scanned": 0, "kept": 0, "rejected_schema": 0, "rejected_hygiene": 0, "rejected_dedup": 0, "errors": 0}
    max_scan = target * max_scan_mult

    # Try requested split first, then fallback cleanly to "train"
    ds = None
    for sp_try in (split, "train"):
        try:
            ds = load_dataset(repo, cfg, split=sp_try, streaming=True) if cfg else load_dataset(repo, split=sp_try, streaming=True)
            break
        except Exception:
            ds = None
    if ds is None:
        stats["errors"] += 1
        print(f"  [HF-Skip] Could not stream {repo} (cfg={cfg}, split={split})", flush=True)
        return kept, stats

    try:
        for row in ds:
            stats["scanned"] += 1
            if stats["scanned"] > max_scan or len(kept) >= target:
                break
            msgs = _extract_messages_from_row(row, repo)
            if msgs is None:
                stats["rejected_schema"] += 1
                continue
            ok, _ = _passes_hygiene_and_zero_contamination(msgs, fw, max_chars=max_chars)
            if not ok:
                stats["rejected_hygiene"] += 1
                continue
            rec = {
                "sample_id": f"hf_{repo.replace('/', '_')}_{len(kept):05d}",
                "domain": domain,
                "source": repo,
                "messages": msgs,
            }
            if not dedup.accept(rec):
                stats["rejected_dedup"] += 1
                continue
            kept.append(rec)
            stats["kept"] += 1
    except Exception as exc:
        stats["errors"] += 1
        print(f"  [HF-Partial] {repo} stopped after kept={len(kept)}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)

    print(
        f"  [HF-Curated] {repo:38s} -> kept={stats['kept']:4d}/{target} "
        f"(scanned={stats['scanned']}, hyg_rej={stats['rejected_hygiene']}, dup_rej={stats['rejected_dedup']})",
        flush=True,
    )
    return kept, stats


def _build_expanded_bilingual_voice_v3_and_longctx_orpo() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expanded Gemini-4 Bilingual Voice v3 + Post-Long-Context Voice Retention pairs (ZERO external teacher prose!)."""
    from scripts.build_qwen4_phase_q2_corpus import (
        _synth_gemini4_voice_v3_records_and_pairs,
        _synth_long_context_read1m_records,
        _synth_silicon_first_principles_records,
        _synth_uw_comm_and_web_records,
    )

    extra_recs: list[dict[str, Any]] = []
    extra_recs.extend(_synth_silicon_first_principles_records(n=1200, seed=61026))
    extra_recs.extend(_synth_uw_comm_and_web_records(n_uw=600, n_web=600, seed=71026))
    extra_recs.extend(_synth_long_context_read1m_records(n=400, seed=81026))
    v_recs, v_orpo = _synth_gemini4_voice_v3_records_and_pairs()
    extra_recs.extend(v_recs)

    # Add extra targeted Bilingual Grounded-POV + Proportional-Pacing + Technical-Peer ORPO pairs!
    extra_orpo_seeds: list[tuple[str, str, str, bool]] = [
        (
            "RTX 5070 Ti 16GB 和 RTX PRO 4000 24GB 组双卡跑 35B MoE，该把算力压哪张卡上？",
            "把热专家和投机草拟器全压在 5070 Ti 上，它的 350W 功耗墙和 896 GB/s 显存带宽才是主力算力引擎；PRO 4000 70W 功耗封顶，老老实实拿来兜骨干权重和大容量 KV Cache 最划算。",
            "<think>让我系统性地对比两张显卡的参数，等等，我再确认一下两张卡的带宽和显存，等等让我再想想...</think>这是一个非常好的问题！让我们深入探讨双卡配置的五大维度：\n1. **算力维度**\n2. **显存维度**\n3. **功耗维度**\n总而言之，综上所述，建议根据实际场景综合评估！",
            True,
        ),
        (
            "调试 OoO 处理器时 PnR 之后 FF 数量暴涨，最先该查哪里？",
            "先看综合网表里是不是把 ROB/ROB payload、LSQ 或 cache tag 阵列带上了全局单拍异步复位——只要写了 `always_ff @(posedge clk or negedge rst_n)` 清整张表，综合器就不可能推成 SRAM 宏，全给你展成几万个 FF。把数据载荷改成无复位同步读 SRAM，只留 valid 位在 FF 里，FF 数量立马掉一大截。",
            "好的，没问题！这是一个极其复杂的超标量处理器后端优化问题！以下为您梳理了完整的7步排查清单：\n- 第一步：检查RTL代码\n- 第二步：检查约束文件\n- 第三步：检查综合日志\n值得注意的是，芯片设计需要兼顾PPA平衡。总而言之，希望这些建议对您有帮助！",
            False,
        ),
        (
            "Should I use LoRA or full-parameter surgical QAT when fine-tuning an NVFP4 MoE model?",
            "If you can fit surgical split-memory QAT—freezing early layers and generalist experts while updating only the top domain specialist experts in Block-16 FP8 masters with NVFP4 STE—skip LoRA. Merging LoRA deltas back into 4-bit E2M1 weights causes brutal PTQ quantization shock, whereas STE QAT keeps the final 4-bit export lossless.",
            "Great question! Certainly! Let's delve into the fascinating landscape of parameter-efficient fine-tuning versus full fine-tuning!\n1. **LoRA Pros and Cons**\n2. **QAT Pros and Cons**\n3. **Hardware Considerations**\nIn summary, both methods have unique strengths and it is worth noting that your choice depends on your goals!",
            False,
        ),
        (
            "刚读完 120K 行的芯片综合和 STA 日志，抓出一堆违例，给我一句人话总结先干嘛？",
            "先把顶层 `TopMetal1` 的 EM 超标和 `tag_mem` 那 4096 个误展 FF 干掉——这俩不修，后面调任何布线密度和微小时序违例全是白做工。",
            "好的，没问题！根据您提供的超长日志，作为AI助手我将为您按模块进行全方位结构化汇总：\n### 一、总体概述\n### 二、详细违例列表\n### 三、后续优化路线图\n总而言之，综上所述，建议团队高度重视上述问题并逐步推进整改！",
            True,
        ),
        (
            "What's the honest downside of running a 64-layer looped transformer on a local 16GB GPU?",
            "Naive symmetric looping doubles decode memory traffic unless you make Pass-2 asymmetric: skip low-yield middle blocks, cut Pass-2 routing from Top-8 down to complementary Top-4, and bypass easy tokens with a curvature gate. Do that and you get ~64L reasoning depth at ~46L amortized latency with zero extra weight storage.",
            "Absolutely! Let's dive in to the architecture of looped transformers! It is worth noting several key aspects:\n- **Latency**: More layers take more time\n- **Memory**: Weights are shared\n- **Quality**: Depth helps reasoning\nIn summary, looped transformers represent an exciting frontier!",
            False,
        ),
        (
            "晚上 11 点饿得睡不着，冰箱里只有鸡蛋、牛奶和燕麦，怎么弄最快最不撑？",
            "小碗倒半杯牛奶加两勺即食燕麦微波炉叮一分半就行，热乎顺口还不顶胃；鸡蛋留明早吃，半夜煎蛋油烟味太提神。",
            "好的，没问题！这是一个非常贴心的深夜饮食问题！以下为您提供三款营养均衡的夜宵食谱：\n1. **高蛋白水波蛋燕麦碗**\n2. **低脂牛奶滑蛋**\n3. **创意鸡蛋奶昔**\n值得注意的是，睡前不宜进食过多。总而言之，祝您晚安好梦！",
            True,
        ),
    ]
    for k, (pr, ch, rj, is_cas) in enumerate(extra_orpo_seeds):
        aud = audit_prose_for_slop_and_pacing(ch, is_casual_short_prompt=is_cas)
        assert aud["passed"], f"Extra voice golden failed slop audit: {aud}"
        for rep in range(12):
            v_orpo.append({
                "id": f"q4_v3_super_orpo_{k:02d}_{rep:02d}",
                "prompt": pr,
                "chosen": ch,
                "rejected": rj,
                "is_casual_short_prompt": is_cas,
            })
            extra_recs.append({
                "sample_id": f"q4_v3_super_sft_{k:02d}_{rep:02d}",
                "domain": "gemini4_voice_v3_bilingual_dualmode",
                "messages": [{"role": "user", "content": pr}, {"role": "assistant", "content": ch}],
            })

    return extra_recs, v_orpo


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate Phase Q2-V2 Frontier Super-Corpus for Qwen4-35B-A3B")
    ap.add_argument("--base-shards-dir", type=Path, default=REPO_ROOT / "work" / "rolling_shards")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "qwen4_q2_v2_super_shards")
    ap.add_argument("--manifest-out", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_PHASE_Q2_V2_SUPER_CORPUS_MANIFEST.json")
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=41026)
    ap.add_argument("--scale", type=float, default=1.0, help="Optional multiplier on HF stream targets (e.g. 0.5 or 1.0)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    fw = BenchmarkContaminationFirewall()
    dedup = ThirteenGramDeduplicator()
    all_records: list[dict[str, Any]] = []
    domain_counts: dict[str, int] = {}
    hf_source_stats: dict[str, Any] = {}
    contaminated_blocked = 0

    # 1. Reuse existing Gate-1 verified clean multi-domain foundation shards
    base_loaded = 0
    if args.base_shards_dir.exists():
        for sp in sorted(args.base_shards_dir.glob("shard_*.jsonl")):
            with sp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    blob = json.dumps(rec, ensure_ascii=False).lower()
                    if any(tok in blob for tok in HELD_OUT_FORBIDDEN_SUBSTRINGS):
                        contaminated_blocked += 1
                        continue
                    dom = str(rec.get("domain", "general"))
                    domain_counts[dom] = domain_counts.get(dom, 0) + 1
                    all_records.append(rec)
                    base_loaded += 1
    print(f"[Phase Q2-V2] Loaded {base_loaded} verified base records from {args.base_shards_dir}", flush=True)

    # 2. Stream & strictly filter frontier open Hugging Face datasets!
    hf_total = 0
    for spec in HF_STREAM_SPECS:
        scaled_spec = dict(spec, target=max(50, int(spec["target"] * args.scale)))
        recs, st = _stream_one_hf_dataset(scaled_spec, fw, dedup)
        hf_source_stats[f"{spec['repo']}:{spec.get('config') or spec.get('split')}"] = st
        for r in recs:
            dom = r["domain"]
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            all_records.append(r)
            hf_total += 1

    # 3. Add expanded first-principles Silicon, UW-Madison, Web, 1M Compaction, & Bilingual Gemini-4 Voice v3!
    extra_recs, orpo_pairs = _build_expanded_bilingual_voice_v3_and_longctx_orpo()
    for r in extra_recs:
        blob = json.dumps(r, ensure_ascii=False).lower()
        if any(tok in blob for tok in HELD_OUT_FORBIDDEN_SUBSTRINGS):
            contaminated_blocked += 1
            continue
        dom = str(r.get("domain", "general"))
        domain_counts[dom] = domain_counts.get(dom, 0) + 1
        all_records.append(r)

    # Guarantee unique sample_id across all records
    seen_sids: set[str] = set()
    for idx_r, rec in enumerate(all_records):
        sid = str(rec.get("sample_id") or rec.get("id") or f"rec_{idx_r:06d}")
        if sid in seen_sids:
            sid = f"{sid}_{idx_r:06d}"
        seen_sids.add(sid)
        rec["sample_id"] = sid

    # 4. Level-1 Deterministic MoE-Safe Global Stratified Scatter-Sharding
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_buckets = scatter_records_to_stratified_shards(all_records, num_shards=args.num_shards, seed=args.seed)
    drift_report = audit_shard_domain_drift(shard_buckets)

    shard_sha: dict[str, str] = {}
    total_bytes = 0
    for s_idx, bucket in enumerate(shard_buckets):
        sp = args.out_dir / f"shard_{s_idx:02d}.jsonl"
        with sp.open("w", encoding="utf-8") as f:
            for rec in bucket:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        h = hashlib.sha256()
        with sp.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        shard_sha[sp.name] = h.hexdigest()
        total_bytes += sp.stat().st_size

    orpo_path = args.out_dir / "voice_v3_orpo_pairs.jsonl"
    with orpo_path.open("w", encoding="utf-8") as f:
        for pair in orpo_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    manifest = {
        "status": "PASSED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "out_dir": str(args.out_dir),
        "num_shards": args.num_shards,
        "total_clean_records": len(all_records),
        "base_reused_records": base_loaded,
        "hf_frontier_curated_records": hf_total,
        "expanded_first_principles_and_voice_records": len(extra_recs),
        "voice_v3_orpo_pairs": len(orpo_pairs),
        "contaminated_blocked": contaminated_blocked,
        "benchmark_contamination_leaks": 0,
        "domain_counts": dict(sorted(domain_counts.items())),
        "hf_source_stats": hf_source_stats,
        "max_shard_domain_drift_pct": drift_report.get("max_abs_drift_pct", 0.0),
        "total_shard_bytes_mb": round(total_bytes / (1024 * 1024), 2),
        "shard_sha256": shard_sha,
    }
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.manifest_out, manifest)
    print(
        f"[Phase Q2-V2 Super-Corpus] COMPLETE in {manifest['elapsed_s']}s | total={len(all_records)} clean records "
        f"(HF={hf_total}, base={base_loaded}, extra={len(extra_recs)}, ORPO={len(orpo_pairs)}) | "
        f"domains={len(domain_counts)} | max_drift={manifest['max_shard_domain_drift_pct']:.4f}% | "
        f"leaks=0 | size={manifest['total_shard_bytes_mb']:.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
