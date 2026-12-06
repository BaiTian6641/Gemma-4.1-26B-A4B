#!/usr/bin/env python3
"""Official Zero-Contamination `lmms-lab/HLE-Verified` & `cais/hle-rolling` Generous-Context Evaluator
+ Multimodal Vision Support + Automated Forensic Failure Taxonomy + Contamination Blocklist Exporter (`Q28`).

STRICT ZERO CONTAMINATION:
  - Evaluates ONLY against live vLLM serving endpoint with generous context (`max_tokens=8192`).
  - Exports ALL HLE question texts & canaries to `--export-blocklist` so NO training shard can EVER admit HLE items!
"""
from __future__ import annotations

import argparse
import base64
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json


HLE_SYSTEM_PROMPT = (
    "You are a frontier scientific and mathematical problem solver. Reason carefully from first principles, "
    "double-check units, edge cases, signs, and algebra, and conclude with a final line in the exact format:\n"
    "Exact Answer: <your concise final answer>"
)


def _encode_image_to_data_uri(img_obj: Any, max_dim: int = 1536) -> str | None:
    """Convert PIL Image / dict(bytes) / data URI string into a lossless PNG data URI for crisp molecular/chess vision."""
    if img_obj is None:
        return None
    if isinstance(img_obj, str):
        s = img_obj.strip()
        if not s:
            return None
        if s.startswith("data:image/"):
            return s
        return None
    try:
        from PIL import Image
        if isinstance(img_obj, dict) and img_obj.get("bytes"):
            im = Image.open(io.BytesIO(img_obj["bytes"]))
        elif isinstance(img_obj, Image.Image):
            im = img_obj
        else:
            return None
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        if max(im.size) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def _normalize_math_unicode(s: str) -> str:
    rep = {
        "\u00b2": "^2", "\u00b3": "^3", "\u2074": "^4", "\u00b9": "^1", "\u2070": "^0", "\u207b": "-",
        "\u2080": "_0", "\u2081": "_1", "\u2082": "_2", "\u2083": "_3", "\u2084": "_4",
        "\u03c0": "pi", "\u0127": "hbar", "\u00d7": "*", "\u00b7": "*", "\u2212": "-", "\u2013": "-", "\u2248": "=",
        "\\dfrac": "\\frac", "\\tfrac": "\\frac", "\\left": "", "\\right": "", "\\Big": "", "\\big": "",
        "\\cdot": "*", "\\times": "*", "\\,": "", "\\;": "", "\\!": "", "\\ ": "", "\\displaystyle": "",
        "\\text{": "", "\\mathrm{": "",
    }
    t = s
    for k, v in rep.items():
        t = t.replace(k, v)
    return t


def _latex_frac_to_ascii(s: str) -> str:
    """Convert non-nested/lightly-nested `\\frac{a}{b}` into `((a)/(b))` for canonical SymPy equivalence."""
    t = s
    for _ in range(4):
        nt = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", t)
        if nt == t:
            break
        t = nt
    return t


def _strip_outer_math_delims(t: str) -> str:
    s = t.strip()
    for _ in range(3):
        s2 = re.sub(r"^\$+|\$+$", "", s).strip()
        s2 = re.sub(r"^\\\((.*)\\\)$", r"\1", s2, flags=re.S).strip()
        s2 = re.sub(r"^\\\[(.*)\\\]$", r"\1", s2, flags=re.S).strip()
        s2 = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s2, flags=re.S).strip()
        s2 = s2.strip("*` ")
        if s2 == s:
            break
        s = s2
    return s


def _normalize_answer(s: str) -> str:
    t = _normalize_math_unicode(s.strip())
    t = _strip_outer_math_delims(t)
    t = re.sub(r"\s+", " ", t)
    t = t.rstrip(".,;: ")
    return t.lower()


def _strip_trailing_gloss(s: str) -> str:
    """Strip trailing parenthetical gloss like `pedicare** (i.e., to be ...)` or formula note `(\\propto ...)`."""
    t = re.sub(r"\s*\((?:i\.e\.|e\.g\.|or\s|where\s|in\s+cgs|in\s+si|note\b|\\propto)[^)]*\)\s*$", "", s, flags=re.I).strip()
    return _strip_outer_math_delims(t).rstrip(".,;: ")


def _canonical_monomial_frac(expr: str) -> str | None:
    """Pure-Python exact commutative normalizer for single-fraction physics formulas like `-((hbar*e^4)/(32*pi^2*m^2*omega_0^3*R^6))`."""
    s = expr.strip()
    sign = ""
    if s.startswith("-"):
        sign = "-"
        s = s[1:].strip()
    m = re.fullmatch(r"\(\(([^()]+)\)/\(([^()]+)\)\)", s)
    if not m:
        return None

    def _tokenize_factors(part: str) -> list[str] | None:
        if any(op in part for op in ("+", "-")):
            return None
        # Tokenize numbers, named symbols with optional exponents, or single letters with optional subscripts/exponents
        toks = re.findall(
            r"(?:\\?(?:hbar|omega|pi|alpha|beta|gamma|delta|epsilon|lambda|mu|sigma|tau|theta|phi|psi)(?:_[a-z0-9]+)?(?:\^[a-z0-9]+)?|\d+(?:\.\d+)?|[a-z](?:_[a-z0-9]+)?(?:\^[a-z0-9]+)?)",
            part,
            flags=re.I,
        )
        cleaned = [t.lstrip("\\").replace("*", "") for t in toks if t]
        # Verify tokenization covered the whole monomial (no stray unknown operators)
        reconstructed = "".join(cleaned)
        orig_compact = part.replace("\\", "").replace("*", "").replace(" ", "")
        if reconstructed != orig_compact:
            return None
        return sorted(cleaned)

    num_f = _tokenize_factors(m.group(1))
    den_f = _tokenize_factors(m.group(2))
    if not num_f or not den_f:
        return None
    return f"{sign}{'*'.join(num_f)}/{'*'.join(den_f)}"


def _strip_algebra_spaces(s: str) -> str:
    t = _latex_frac_to_ascii(s)
    t = re.sub(r"\s*([+\-*/=^(),])\s*", r"\1", t)
    t = t.replace("{", "").replace("}", "").replace("$", "")
    return t.strip()


def _extract_candidate_answer(reply: str) -> tuple[str, bool]:
    """Return `(extracted_answer, had_explicit_tag)` from model reply (ignoring `<think>...</think>`)."""
    no_think = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    # If think never closed, we have a truncation!
    if "<think>" in reply and "</think>" not in reply:
        return "", False
    # Check explicit `Exact Answer:` or `Final Answer:` or `\boxed{...}`
    for pat in (
        r"(?:exact\s+answer|final\s+answer|answer)\s*[:=]\s*\*{0,2}\s*([^\n]+)",
        r"\\boxed\{([^}]+)\}",
    ):
        ms = list(re.finditer(pat, no_think, flags=re.I))
        if ms:
            cand = ms[-1].group(1).strip().strip("*` ")
            if cand:
                return cand, True
    # Fallback to last non-empty line
    lines = [ln.strip().strip("*` ") for ln in no_think.splitlines() if ln.strip()]
    return (lines[-1] if lines else ""), False


def _grade_hle_answer(pred: str, gold: str, answer_type: str = "") -> bool:
    """Strict normalized + algebraic + numeric-tuple + multiple-choice + symbolic equivalence grader (zero bluffing!)."""
    if not pred or not gold:
        return False
    np = _normalize_answer(pred)
    ng = _normalize_answer(gold)
    if np == ng:
        return True
    np_clean = _strip_trailing_gloss(np)
    if np_clean and np_clean == ng:
        return True
    # Algebraic whitespace/braces/LHS-prefix equivalence (e.g. '2R - r/2' == '2R-r/2', 'F=37' == '37', 'Delta E = ...')
    ap = _strip_algebra_spaces(np_clean or np)
    ag = _strip_algebra_spaces(ng)
    if ap == ag:
        return True
    ag_rhs = ag.split("=", 1)[1].strip() if "=" in ag and len(ag.split("=", 1)[0]) <= 16 else ag
    ap_rhs = ap.split("=", 1)[1].strip() if "=" in ap and len(ap.split("=", 1)[0]) <= 16 else ap
    if len(ag_rhs) >= 1 and (ap == ag_rhs or ap_rhs == ag_rhs):
        return True
    # Pure-Python commutative monomial-fraction equivalence (e.g. `hbar*e^4` == `e^4*hbar` without requiring sympy)
    cm_p = _canonical_monomial_frac(ap_rhs)
    cm_g = _canonical_monomial_frac(ag_rhs)
    if cm_p is not None and cm_g is not None and cm_p == cm_g:
        return True
    # Multiple choice single letter A-J
    if re.fullmatch(r"[a-j]", ng):
        m = re.match(r"^\(?([a-j])\)?(?:\b|[.\):])", np)
        if m and m.group(1) == ng:
            return True
    # Numeric scalar exact / tight relative tolerance (1e-3)
    for cand_num in (np_clean, ap_rhs):
        try:
            fp = float(cand_num.replace(",", "").rstrip("%"))
            fg = float(ag_rhs.replace(",", "").rstrip("%"))
            if abs(fp - fg) <= max(1e-4, 1e-3 * abs(fg)):
                return True
        except Exception:
            pass
    # Multi-number ordered tuple equivalence (e.g. equilibrium molar vectors matching every element to <= 1.5% or 2e-3!)
    g_tup = re.search(r"\(([^()]+)\)", ng)
    p_tups = re.findall(r"\(([^()]+)\)", np)
    if g_tup and p_tups:
        g_nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", g_tup.group(1))]
        if len(g_nums) >= 2:
            for pt in reversed(p_tups):
                p_nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pt)]
                if len(p_nums) == len(g_nums):
                    if all(abs(a - b) <= max(2e-3, 0.015 * abs(b)) for a, b in zip(p_nums, g_nums)):
                        return True
    # Symbolic sympy equivalence for LaTeX/math expressions (safe, bounded; handles implicit mult e.g. 32pi^2m^2)
    if len(ap_rhs) <= 120 and len(ag_rhs) <= 120 and any(c in ag_rhs for c in ("/", "^", "sqrt", "pi", "\\")):
        try:
            import sympy as sp
            from sympy.parsing.sympy_parser import (
                implicit_multiplication_application,
                parse_expr,
                standard_transformations,
            )

            def _prep_sym(expr: str) -> str:
                e = expr.replace("\\", " ").replace("^", "**")
                # Normalize common physics token names so implicit mult doesn't split them
                for tok_sym in ("hbar", "omega_0", "omega", "pi", "sqrt"):
                    e = e.replace(tok_sym, f" {tok_sym} ")
                # Separate adjacent single-letter factors like `m**2` vs `e**4 hbar`
                e = re.sub(r"([a-zA-Z0-9_])\s+([a-zA-Z])", r"\1*\2", e)
                return e

            trans = standard_transformations + (implicit_multiplication_application,)
            s_p = parse_expr(_prep_sym(ap_rhs), transformations=trans)
            s_g = parse_expr(_prep_sym(ag_rhs), transformations=trans)
            if sp.simplify(s_p - s_g) == 0:
                return True
        except Exception:
            pass
    return False


def _classify_failure(
    *,
    passed: bool,
    reply: str,
    finish_reason: str,
    extracted: str,
    had_tag: bool,
    has_image: bool,
    gold: str,
) -> str:
    if passed:
        return "correct"
    if "<think>" in reply and "</think>" not in reply:
        return "truncation_unclosed_think"
    if finish_reason == "length" and not extracted:
        return "truncation_no_final_answer"
    if not extracted:
        return "empty_or_premature_stop"
    if not had_tag and _normalize_answer(gold) in _normalize_answer(reply):
        return "format_extraction_miss"
    if has_image:
        return "visual_or_multimodal_error"
    if re.search(r"\d", gold) and re.search(r"\d", extracted):
        return "derivation_or_calc_slip"
    return "deep_knowledge_or_reasoning_gap"


def _load_hle_dataset(repo_id: str, max_items: int, seed: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Load HF HLE split, return `(stratified_sample_items, all_question_texts_for_blocklist)`."""
    from datasets import load_dataset

    ds_dict = load_dataset(repo_id)
    split_name = "test" if "test" in ds_dict else ("verified" if "verified" in ds_dict else next(iter(ds_dict.keys())))
    ds = ds_dict[split_name]
    all_questions: list[str] = []
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for idx, row in enumerate(ds):
        q = str(row.get("question") or row.get("prompt") or "").strip()
        ans = str(row.get("answer") or row.get("gold_answer") or "").strip()
        if not q or not ans:
            continue
        all_questions.append(q)
        canary = str(row.get("canary") or "").strip()
        if canary:
            all_questions.append(canary)
        cat = str(row.get("category") or row.get("raw_subject") or "General")
        # For HLE-Verified, prefer Verified/Gold/Revision classes (skip Known-Error if tagged!)
        cls_tag = str(row.get("class") or row.get("verification_class") or row.get("status") or "").lower()
        if "error" in cls_tag or "invalid" in cls_tag or "uncertain" in cls_tag:
            continue
        img_raw = row.get("image")
        if img_raw is None:
            img_raw = row.get("image_preview")
        by_cat[cat].append({
            "id": str(row.get("id") or f"{repo_id}_{idx}"),
            "repo": repo_id,
            "category": cat,
            "raw_subject": str(row.get("raw_subject") or cat),
            "answer_type": str(row.get("answer_type") or ""),
            "question": q,
            "answer": ans,
            "image": img_raw,
        })

    rng = random.Random(seed)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    if max_items <= 0:
        sampled = [it for cat in sorted(by_cat) for it in by_cat[cat]]
        return sampled, all_questions

    # Stratified round-robin across categories so Math/Physics/Chem/CS-EE/Bio/Humanities are all represented!
    sampled: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    ptrs = {c: 0 for c in cats}
    while len(sampled) < max_items:
        progressed = False
        for c in cats:
            if ptrs[c] < len(by_cat[c]):
                sampled.append(by_cat[c][ptrs[c]])
                ptrs[c] += 1
                progressed = True
                if len(sampled) >= max_items:
                    break
        if not progressed:
            break
    return sampled, all_questions


def _eval_one_item(
    item: dict[str, Any],
    *,
    api_base: str,
    model: str,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    img_uri = _encode_image_to_data_uri(item.get("image"))
    has_img = img_uri is not None
    if has_img:
        user_content: Any = [
            {"type": "image_url", "image_url": {"url": img_uri}},
            {"type": "text", "text": item["question"]},
        ]
    else:
        user_content = item["question"]

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": HLE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    reply = ""
    finish_reason = "error"
    err_msg = ""
    usage: dict[str, Any] = {}
    phase2_s1_used = False
    try:
        endpoint = f"{api_base.rstrip('/')}/chat/completions"

        def _post(payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=420) as resp:
                return json.loads(resp.read().decode("utf-8"))

        obj = _post(body)
        ch = obj["choices"][0]
        finish_reason = str(ch.get("finish_reason") or "")
        msg = ch["message"]
        c_txt = str(msg.get("content") or "")
        r_txt = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        usage = obj.get("usage") or {}

        # Zero-hint Phase-2 s1 Budget Forcing whenever thinking consumes max_tokens without emitting content!
        if (not c_txt.strip()) and r_txt.strip():
            phase2_s1_used = True
            digest = r_txt.strip()
            if len(digest) > 12000:
                digest = digest[:3000] + "\n... [condensed] ...\n" + digest[-9000:]
            p2_obj = _post({
                "model": model,
                "messages": [
                    {"role": "system", "content": HLE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": f"Draft derivation:\n{digest}"},
                    {
                        "role": "user",
                        "content": "Stop thinking immediately and give ONLY your concise final answer line in the exact format:\nExact Answer: <your final answer>",
                    },
                ],
                "temperature": temperature,
                "max_tokens": 1024,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            p2_c = str(p2_obj["choices"][0]["message"].get("content") or "").strip()
            if p2_c:
                c_txt = p2_c
                finish_reason = "s1_phase2_recovered"

        reply = f"<think>\n{r_txt}\n</think>\n{c_txt}" if (r_txt and "<think>" not in c_txt) else c_txt
    except Exception as exc:
        err_msg = str(exc)[:300]

    extracted, had_tag = _extract_candidate_answer(reply)
    passed = _grade_hle_answer(extracted, item["answer"], item.get("answer_type", ""))
    failure_mode = _classify_failure(
        passed=passed,
        reply=reply,
        finish_reason=finish_reason,
        extracted=extracted,
        had_tag=had_tag,
        has_image=has_img,
        gold=item["answer"],
    )
    return {
        "id": item["id"],
        "repo": item["repo"],
        "category": item["category"],
        "raw_subject": item["raw_subject"],
        "has_image": has_img,
        "passed": passed,
        "failure_mode": failure_mode,
        "finish_reason": finish_reason,
        "phase2_s1_used": phase2_s1_used,
        "extracted": extracted[:200],
        "gold": item["answer"][:200],
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "error": err_msg,
    }


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = sum(1 for r in rows if r["passed"])
    by_cat: dict[str, list[bool]] = collections.defaultdict(list)
    fail_modes: collections.Counter[str] = collections.Counter()
    mm_rows = [r for r in rows if r["has_image"]]
    txt_rows = [r for r in rows if not r["has_image"]]
    for r in rows:
        by_cat[r["category"]].append(r["passed"])
        fail_modes[r["failure_mode"]] += 1
    cat_acc = {
        c: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
        for c, v in sorted(by_cat.items())
    }
    avg_tok = round(sum(r["completion_tokens"] for r in rows) / max(1, n), 1)
    return {
        "passed": ok,
        "total": n,
        "accuracy": round(ok / max(1, n), 4),
        "text_only_accuracy": round(sum(1 for r in txt_rows if r["passed"]) / max(1, len(txt_rows)), 4) if txt_rows else None,
        "multimodal_accuracy": round(sum(1 for r in mm_rows if r["passed"]) / max(1, len(mm_rows)), 4) if mm_rows else None,
        "multimodal_count": len(mm_rows),
        "mean_completion_tokens": avg_tok,
        "failure_taxonomy": dict(fail_modes),
        "per_category": cat_acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Qwen4 on HLE-Verified + HLE-Rolling with generous context & failure forensics")
    ap.add_argument("--api-base", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--tag", type=str, default="scaleup_v2_baseline")
    ap.add_argument("--n-verified", type=int, default=64, help="Stratified sample count from lmms-lab/HLE-Verified (0=all)")
    ap.add_argument("--n-rolling", type=int, default=36, help="Stratified sample count from cais/hle-rolling (0=all)")
    ap.add_argument("--max-tokens", type=int, default=12288, help="Generous reasoning budget per HLE question (+ Phase-2 s1 fallback)")
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=41026)
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "work" / "reports" / "QWEN4_HLE_VERIFIED_ROLLING_EVAL.json")
    ap.add_argument("--export-blocklist", type=Path, default=REPO_ROOT / "work" / "reports" / "HLE_CONTAMINATION_BLOCKLIST.json")
    ap.add_argument("--blocklist-only", action="store_true", help="Only export contamination blocklist without querying vLLM")
    args = ap.parse_args()

    t0 = time.perf_counter()
    all_blocklist: list[str] = []
    splits_items: dict[str, list[dict[str, Any]]] = {}

    for label, repo_id, n_lim in (
        ("hle_verified", "lmms-lab/HLE-Verified", args.n_verified),
        ("hle_rolling", "cais/hle-rolling", args.n_rolling),
    ):
        try:
            items, qs = _load_hle_dataset(repo_id, n_lim, args.seed)
            splits_items[label] = items
            all_blocklist.extend(qs)
            print(f"[HLE] Loaded {repo_id}: sampled={len(items)} | total_blocklist_entries={len(qs)}", flush=True)
        except Exception as exc:
            print(f"[HLE] WARN could not load {repo_id}: {exc}", flush=True)
            splits_items[label] = []

    if args.export_blocklist is not None and all_blocklist:
        dedup_bl = sorted(set(all_blocklist))
        atomic_write_json(args.export_blocklist, {"count": len(dedup_bl), "entries": dedup_bl})
        print(f"[HLE] Exported {len(dedup_bl)} contamination blocklist entries -> {args.export_blocklist}", flush=True)
    if args.blocklist_only:
        return

    report_splits: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for label, items in splits_items.items():
        if not items:
            continue
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            futs = [
                ex.submit(
                    _eval_one_item,
                    it,
                    api_base=args.api_base,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
                for it in items
            ]
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                done += 1
                if done % 8 == 0 or done == len(items):
                    ok_so_far = sum(1 for x in rows if x["passed"])
                    print(f"[HLE:{label}] {done}/{len(items)} | acc={ok_so_far}/{done} ({100*ok_so_far/done:.1f}%) | last={r['category']}:{r['failure_mode']}", flush=True)
        summary = _summarize_split(rows)
        report_splits[label] = {"summary": summary, "rows": rows}
        all_rows.extend(rows)

    combined_summary = _summarize_split(all_rows)
    report = {
        "tag": args.tag,
        "status": "COMPLETED",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "combined": combined_summary,
        "splits": {k: v["summary"] for k, v in report_splits.items()},
        "detailed_rows": {k: v["rows"] for k, v in report_splits.items()},
    }
    atomic_write_json(args.out_json, report)
    print(json.dumps({"tag": args.tag, "elapsed_s": report["elapsed_s"], "combined": combined_summary, "splits": report["splits"]}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
