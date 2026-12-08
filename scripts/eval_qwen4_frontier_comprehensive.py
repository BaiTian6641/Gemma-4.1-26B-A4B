#!/usr/bin/env python3
"""Comprehensive Zero-Contamination Standard Frontier Benchmark Evaluator (OpenAI / vLLM API).

Evaluates any OpenAI-compatible vLLM endpoint across 6 official standard benchmarks:
  1. `gpqa`     : Official GPQA Diamond (`fingertap/GPQA-Diamond`, N=198 PhD science MCQ)
  2. `aime25`   : Official AIME 2025 (`math-ai/aime25`, N=30 exact-integer olympiad math)
  3. `aime26`   : Official AIME 2026 (`math-ai/aime26`, N=30 exact-integer olympiad math)
  4. `lcb`      : Official LiveCodeBench v6 (`livecodebench/code_generation_lite/test6.jsonl`, N=175 2025+ coding, public+private sandbox)
  5. `ifeval`   : Official Google IFEval (`google/IFEval`, N=541 deterministic 25-rule instruction following)
  6. `mmlu_pro` : Official MMLU-Pro (`TIGER-Lab/MMLU-Pro`, stratified 20/discipline N=280 or full N=12,032 10-option reasoning)

Features:
  - Handles Qwen4 vLLM Rust frontend `message["reasoning"]` + `message["content"]` separation cleanly.
  - Atomic incremental JSONL checkpointing (`--resume`) so long evaluations never lose progress.
  - Zero-contamination blocklist exporter (`--export-blocklist`) for `BenchmarkContaminationFirewall`.
"""
from __future__ import annotations

import argparse
import base64
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import re
import resource
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zlib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json
from gemma41.ifeval_verifiers import evaluate_ifeval_item


# ---------------------------------------------------------------------------
# OpenAI / vLLM Chat Client + Answer Extractors
# ---------------------------------------------------------------------------

def _wilson_ci95(successes: int, total: int) -> float:
    if total <= 0:
        return 0.0
    z = 1.959964
    p = successes / total
    denom = 1.0 + (z * z) / total
    rad = max(0.0, (p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return round((z * math.sqrt(rad)) / denom, 4)


def strip_inline_think(text: str) -> tuple[str, str]:
    s = text or ""
    if "</think>" in s:
        head, tail = s.split("</think>", 1)
        head = head.replace("<think>", "").strip()
        return head, tail.strip()
    return "", s.strip()


def call_vllm_chat(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    timeout_s: float = 900.0,
    retries: int = 3,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
    }
    raw_body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                data=raw_body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            raw_content = str(msg.get("content") or "")
            raw_reason = str(msg.get("reasoning") or msg.get("reasoning_content") or "")
            inline_r, visible = strip_inline_think(raw_content)
            reasoning = raw_reason or inline_r
            usage = data.get("usage") or {}
            return {
                "content": visible,
                "reasoning": reasoning,
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "elapsed_s": round(dt, 3),
                "truncated_in_think": bool(not visible.strip() and reasoning.strip()),
            }
        except Exception as e:
            last_err = e
            time.sleep(min(8.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"vLLM call failed after {retries} retries: {last_err}")


def extract_mcq_letter(text: str, valid_letters: str = "ABCD") -> str | None:
    """Robustly extract final MCQ letter from visible response text."""
    s = (text or "").strip()
    if not s:
        return None
    vset = f"[{valid_letters}]"
    patterns = [
        rf"(?i)final\s+answer\s*[:：]\s*\(?\s*\*?\*?\s*({vset})\s*\*?\*?\)?(?:\b|[^A-Za-z])",
        rf"(?i)exact\s+answer\s*[:：]\s*\(?\s*\*?\*?\s*({vset})\s*\*?\*?\)?(?:\b|[^A-Za-z])",
        rf"(?i)(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:|：)\s*\(?\s*\*?\*?\s*({vset})\s*\*?\*?\)?(?:\b|[^A-Za-z])",
        rf"\\boxed\{{\s*(?:\\text\{{)?\(?({vset})\)?\}}?\s*\}}",
        rf"(?m)^\s*\(?({vset})\)?[.)]?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, s)
        if matches:
            return matches[-1].upper()
    # Last-line fallback for e.g. "**B**" or "(C)"
    tail = "\n".join(s.splitlines()[-4:])
    m_bold = re.findall(rf"\*\*({vset})\*\*", tail)
    if m_bold:
        return m_bold[-1].upper()
    m_par = re.findall(rf"\(({vset})\)", tail)
    if m_par:
        return m_par[-1].upper()
    m_bare = re.findall(rf"\b({vset})\b", tail)
    if m_bare:
        return m_bare[-1].upper()
    return None


def extract_aime_integer(text: str) -> str | None:
    """Extract canonical integer (0..999) from AIME response."""
    s = (text or "").strip()
    if not s:
        return None
    # Prefer last \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", s)
    cands: list[str] = list(reversed(boxed))
    for pat in (
        r"(?i)(?:exact|final)\s+answer\s*[:：]\s*\$?\\?\{?(-?\d{1,6})\}?\$?",
        r"(?i)answer\s*(?:is|:|：)\s*\$?(-?\d{1,6})\$?",
    ):
        for m in reversed(re.findall(pat, s)):
            cands.append(m)
    for c in cands:
        cleaned = re.sub(r"[,$\s\\text{}]", "", c)
        m_num = re.search(r"-?\d+", cleaned)
        if m_num:
            try:
                return str(int(m_num.group(0)))
            except ValueError:
                continue
    # Fallback: final integer in last 3 lines
    tail = "\n".join(s.splitlines()[-3:])
    nums = re.findall(r"\b(\d{1,4})\b", tail)
    if nums:
        return str(int(nums[-1]))
    return None


def extract_python_code(text: str) -> str:
    s = (text or "").strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return s


# ---------------------------------------------------------------------------
# LiveCodeBench v6 Isolated Subprocess Verifier (Public + Private Tests)
# ---------------------------------------------------------------------------

def _decode_lcb_private_tests(raw: str) -> list[dict[str, Any]]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    dec = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
    if isinstance(dec, str):
        return json.loads(dec)
    return list(dec)


def _normalize_stdout(s: str) -> list[str]:
    return [ln.rstrip() for ln in (s or "").strip().splitlines() if ln.strip() != ""]


def _set_child_limits() -> None:
    try:
        # Cap child virtual memory at 2 GiB so runaway competitive-coding allocations fail fast
        limit_bytes = 2 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except Exception:
        pass


def verify_livecodebench_solution(
    code: str,
    test_cases: list[dict[str, Any]],
    *,
    func_name: str | None = None,
    per_test_timeout_s: float = 4.0,
    total_timeout_s: float = 25.0,
) -> dict[str, Any]:
    if not code.strip():
        return {"passed": False, "reason": "empty_code", "tests_passed": 0, "tests_total": len(test_cases)}
    if not test_cases:
        return {"passed": False, "reason": "no_tests", "tests_passed": 0, "tests_total": 0}

    t_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="g41_lcb_") as td:
        ws = Path(td)
        sol_fp = ws / "solution.py"
        sol_fp.write_text(code + "\n", encoding="utf-8")

        # Syntax check first
        chk = subprocess.run(
            [sys.executable, "-m", "py_compile", str(sol_fp)],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if chk.returncode != 0:
            return {
                "passed": False,
                "reason": "syntax_error",
                "stderr": (chk.stderr or chk.stdout)[:300],
                "tests_passed": 0,
                "tests_total": len(test_cases),
            }

        is_func = any(tc.get("testtype") == "functional" for tc in test_cases) or bool(func_name)
        if is_func and func_name:
            runner_fp = ws / "run_func.py"
            runner_code = """
import json, sys, typing
from typing import *
import collections, heapq, bisect, math, itertools, functools, string, re

ns = {
    "List": List, "Dict": Dict, "Set": Set, "Tuple": Tuple, "Optional": Optional,
    "Any": Any, "Union": Union, "Callable": Callable, "Counter": collections.Counter,
    "defaultdict": collections.defaultdict, "deque": collections.deque,
    "heapq": heapq, "bisect": bisect, "math": math, "itertools": itertools,
    "functools": functools, "collections": collections,
}
with open(sys.argv[1], "r", encoding="utf-8") as f:
    src = f.read()
exec(compile(src, "solution.py", "exec"), ns)
fname = sys.argv[2]
tests = json.load(open(sys.argv[3], "r", encoding="utf-8"))

fn = None
if "Solution" in ns and isinstance(ns["Solution"], type):
    inst = ns["Solution"]()
    if hasattr(inst, fname):
        fn = getattr(inst, fname)
if fn is None and fname in ns and callable(ns[fname]):
    fn = ns[fname]
if fn is None:
    print(json.dumps({"passed": False, "reason": f"missing_func:{fname}", "tests_passed": 0}))
    sys.exit(0)

passed = 0
for idx, tc in enumerate(tests):
    raw_in = tc.get("input", "")
    raw_out = tc.get("output", "")
    arg_lines = [ln for ln in raw_in.splitlines() if ln.strip() != ""]
    args = [json.loads(ln) for ln in arg_lines]
    expected = json.loads(raw_out)
    got = fn(*args)
    if got != expected:
        if isinstance(got, tuple) and isinstance(expected, list) and list(got) == expected:
            passed += 1
            continue
        print(json.dumps({"passed": False, "reason": f"wrong_answer_case_{idx}", "tests_passed": passed}))
        sys.exit(0)
    passed += 1
print(json.dumps({"passed": True, "reason": "ok", "tests_passed": passed}))
"""
            runner_fp.write_text(runner_code, encoding="utf-8")
            tests_fp = ws / "tests.json"
            tests_fp.write_text(json.dumps(test_cases), encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(runner_fp), str(sol_fp), func_name, str(tests_fp)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=total_timeout_s,
                    preexec_fn=_set_child_limits,
                )
            except subprocess.TimeoutExpired:
                return {"passed": False, "reason": "timeout", "tests_passed": 0, "tests_total": len(test_cases)}
            if proc.returncode != 0:
                return {
                    "passed": False,
                    "reason": "runtime_error",
                    "stderr": (proc.stderr or proc.stdout)[:300],
                    "tests_passed": 0,
                    "tests_total": len(test_cases),
                }
            try:
                res = json.loads(proc.stdout.strip().splitlines()[-1])
                res["tests_total"] = len(test_cases)
                return res
            except Exception:
                return {"passed": False, "reason": "runner_parse_error", "tests_passed": 0, "tests_total": len(test_cases)}

        # Standard stdin/stdout competitive programming tests
        passed = 0
        for idx, tc in enumerate(test_cases):
            if (time.perf_counter() - t_start) > total_timeout_s:
                return {"passed": False, "reason": f"total_timeout_at_{idx}", "tests_passed": passed, "tests_total": len(test_cases)}
            try:
                proc = subprocess.run(
                    [sys.executable, str(sol_fp)],
                    input=str(tc.get("input", "")),
                    cwd=td,
                    capture_output=True,
                    text=True,
                    timeout=per_test_timeout_s,
                    preexec_fn=_set_child_limits,
                )
            except subprocess.TimeoutExpired:
                return {"passed": False, "reason": f"tle_case_{idx}", "tests_passed": passed, "tests_total": len(test_cases)}
            if proc.returncode != 0:
                return {
                    "passed": False,
                    "reason": f"runtime_error_case_{idx}",
                    "stderr": (proc.stderr or "")[:240],
                    "tests_passed": passed,
                    "tests_total": len(test_cases),
                }
            got_lines = _normalize_stdout(proc.stdout)
            exp_lines = _normalize_stdout(str(tc.get("output", "")))
            if got_lines != exp_lines:
                # Try float-tolerant comparison if single numeric line
                ok_float = False
                if len(got_lines) == len(exp_lines) and len(got_lines) > 0:
                    try:
                        ok_float = all(
                            len(gl.split()) == len(el.split())
                            and all(
                                gtok == etok or (abs(float(gtok) - float(etok)) <= 1e-5 * max(1.0, abs(float(etok))))
                                for gtok, etok in zip(gl.split(), el.split())
                            )
                            for gl, el in zip(got_lines, exp_lines)
                        )
                    except ValueError:
                        ok_float = False
                if not ok_float:
                    return {
                        "passed": False,
                        "reason": f"wrong_answer_case_{idx}",
                        "tests_passed": passed,
                        "tests_total": len(test_cases),
                    }
            passed += 1
        return {"passed": True, "reason": "ok", "tests_passed": passed, "tests_total": len(test_cases)}


# ---------------------------------------------------------------------------
# Dataset Loaders + Zero-Contamination Blocklist Builder
# ---------------------------------------------------------------------------

def load_suite_items(
    suite: str,
    *,
    seed: int = 41026,
    lcb_max_items: int = 175,
    mmlu_pro_n: int = 280,
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    if suite == "gpqa":
        ds = load_dataset("fingertap/GPQA-Diamond", split="test")
        return [
            {"id": f"gpqa_{i:03d}", "question": str(r["question"]), "answer": str(r["answer"]).strip().upper()}
            for i, r in enumerate(ds)
        ]

    if suite == "aime25":
        ds = load_dataset("math-ai/aime25", split="test")
        return [
            {"id": f"aime25_{r.get('id', i)}", "problem": str(r["problem"]), "answer": str(int(str(r["answer"]).strip()))}
            for i, r in enumerate(ds)
        ]

    if suite == "aime26":
        ds = load_dataset("math-ai/aime26", split="test")
        return [
            {"id": f"aime26_{r.get('id', i)}", "problem": str(r["problem"]), "answer": str(int(str(r["answer"]).strip()))}
            for i, r in enumerate(ds)
        ]

    if suite == "lcb":
        p6 = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
        rows = [json.loads(ln) for ln in Path(p6).read_text(encoding="utf-8").splitlines() if ln.strip()]
        items: list[dict[str, Any]] = []
        for r in rows:
            pub = json.loads(r.get("public_test_cases") or "[]")
            priv = _decode_lcb_private_tests(str(r.get("private_test_cases") or ""))
            meta_raw = r.get("metadata") or "{}"
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else dict(meta_raw)
            items.append(
                {
                    "id": str(r["question_id"]),
                    "title": str(r.get("question_title") or ""),
                    "platform": str(r.get("platform") or ""),
                    "difficulty": str(r.get("difficulty") or ""),
                    "contest_date": str(r.get("contest_date") or ""),
                    "question_content": str(r["question_content"]),
                    "starter_code": str(r.get("starter_code") or ""),
                    "func_name": meta.get("func_name"),
                    "test_cases": pub + priv,
                }
            )
        if 0 < lcb_max_items < len(items):
            # Deterministically stratify by difficulty (easy/medium/hard)
            by_d: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for it in items:
                by_d[it["difficulty"]].append(it)
            rng = random.Random(seed ^ 0x1CB6)
            for grp in by_d.values():
                rng.shuffle(grp)
            picked: list[dict[str, Any]] = []
            keys = sorted(by_d.keys())
            idx = 0
            while len(picked) < lcb_max_items:
                progressed = False
                for k in keys:
                    if idx < len(by_d[k]) and len(picked) < lcb_max_items:
                        picked.append(by_d[k][idx])
                        progressed = True
                if not progressed:
                    break
                idx += 1
            return sorted(picked, key=lambda x: x["id"])
        return items

    if suite == "ifeval":
        ds = load_dataset("google/IFEval", split="train")
        return [
            {
                "id": f"ifeval_{r['key']}",
                "prompt": str(r["prompt"]),
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": list(r["kwargs"]),
            }
            for r in ds
        ]

    if suite == "mmlu_pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        all_items = [
            {
                "id": f"mmlupro_{r['question_id']}",
                "category": str(r.get("category") or "other"),
                "question": str(r["question"]),
                "options": list(r["options"]),
                "answer": str(r["answer"]).strip().upper(),
            }
            for r in ds
        ]
        if 0 < mmlu_pro_n < len(all_items):
            by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for it in all_items:
                by_cat[it["category"]].append(it)
            rng = random.Random(seed ^ 0x7710)
            for grp in by_cat.values():
                rng.shuffle(grp)
            picked = []
            keys = sorted(by_cat.keys())
            idx = 0
            while len(picked) < mmlu_pro_n:
                progressed = False
                for k in keys:
                    if idx < len(by_cat[k]) and len(picked) < mmlu_pro_n:
                        picked.append(by_cat[k][idx])
                        progressed = True
                if not progressed:
                    break
                idx += 1
            return sorted(picked, key=lambda x: x["id"])
        return all_items

    raise ValueError(f"Unknown suite: {suite}")


def export_contamination_blocklist(suites_data: dict[str, list[dict[str, Any]]], out_path: Path) -> None:
    entries: list[dict[str, str]] = []
    for sname, items in suites_data.items():
        for it in items:
            raw = str(it.get("question") or it.get("problem") or it.get("question_content") or it.get("prompt") or "")
            norm = re.sub(r"\s+", " ", raw.strip().lower())
            entries.append(
                {
                    "suite": sname,
                    "id": str(it["id"]),
                    "sha256": hashlib.sha256(norm.encode("utf-8")).hexdigest(),
                    "prefix_120": norm[:120],
                }
            )
    atomic_write_json(
        out_path,
        {
            "purpose": "Strict zero-contamination benchmark firewall for Qwen4-35B-A3B-Omni-RSI",
            "suites": sorted(suites_data.keys()),
            "total_blocked_items": len(entries),
            "entries": entries,
        },
    )


# ---------------------------------------------------------------------------
# Per-Suite Prompt Builders & Evaluators
# ---------------------------------------------------------------------------

def evaluate_single_item(
    suite: str,
    item: dict[str, Any],
    *,
    base_url: str,
    model: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    if suite == "gpqa":
        sys_p = (
            "You are a PhD-level scientific problem solver. Reason carefully from first principles and end your response "
            "with a single final line in the exact format:\nExact Answer: <A, B, C, or D>"
        )
        res = call_vllm_chat(
            base_url=base_url,
            model=model,
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": item["question"]}],
            max_tokens=max_tokens_override or 32768,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        pred = extract_mcq_letter(res["content"], "ABCD")
        passed = bool(pred == item["answer"])
        return {
            "suite": suite,
            "id": item["id"],
            "passed": passed,
            "gold": item["answer"],
            "pred": pred,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "truncated_in_think": res["truncated_in_think"],
        }

    if suite in ("aime25", "aime26"):
        sys_p = (
            "You are an Olympiad mathematics solver. Solve the problem rigorously. The final answer is an integer between "
            "0 and 999. Conclude with your final integer inside \\boxed{N} and on the last line write:\nExact Answer: <integer>"
        )
        res = call_vllm_chat(
            base_url=base_url,
            model=model,
            messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": item["problem"]}],
            max_tokens=max_tokens_override or 32768,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        pred = extract_aime_integer(res["content"])
        passed = bool(pred is not None and pred == item["answer"])
        return {
            "suite": suite,
            "id": item["id"],
            "passed": passed,
            "gold": item["answer"],
            "pred": pred,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "truncated_in_think": res["truncated_in_think"],
        }

    if suite == "lcb":
        starter = item.get("starter_code") or ""
        if starter.strip():
            user_p = (
                f"{item['question_content']}\n\n"
                "Implement the complete Python 3 solution completing the starter code below. "
                "Output your final code inside a single ```python ... ``` code block.\n\n"
                f"```python\n{starter}\n```"
            )
        else:
            user_p = (
                f"{item['question_content']}\n\n"
                "Write a complete, standalone Python 3 program that reads from standard input (stdin) and writes to "
                "standard output (stdout). Output your final code inside a single ```python ... ``` code block."
            )
        res = call_vllm_chat(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert competitive programmer writing fast, bug-free Python 3."},
                {"role": "user", "content": user_p},
            ],
            max_tokens=max_tokens_override or 32768,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        code = extract_python_code(res["content"])
        vr = verify_livecodebench_solution(code, item["test_cases"], func_name=item.get("func_name"))
        return {
            "suite": suite,
            "id": item["id"],
            "difficulty": item["difficulty"],
            "platform": item["platform"],
            "passed": bool(vr["passed"]),
            "reason": vr.get("reason"),
            "tests_passed": vr.get("tests_passed", 0),
            "tests_total": vr.get("tests_total", 0),
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "truncated_in_think": res["truncated_in_think"],
        }

    if suite == "ifeval":
        res = call_vllm_chat(
            base_url=base_url,
            model=model,
            messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=max_tokens_override or 32768,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        ev = evaluate_ifeval_item(
            res["content"],
            item["instruction_id_list"],
            item["kwargs"],
            prompt=item["prompt"],
        )
        return {
            "suite": suite,
            "id": item["id"],
            "passed": bool(ev["strict_prompt_pass"]),
            "strict_prompt_pass": bool(ev["strict_prompt_pass"]),
            "loose_prompt_pass": bool(ev["loose_prompt_pass"]),
            "strict_inst_passed": sum(1 for x in ev["strict_instruction_results"] if x),
            "loose_inst_passed": sum(1 for x in ev["loose_instruction_results"] if x),
            "num_instructions": int(ev["num_instructions"]),
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "truncated_in_think": res["truncated_in_think"],
        }

    if suite == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts_text = "\n".join(f"{letters[idx]}. {opt}" for idx, opt in enumerate(item["options"][:10]))
        valid_l = letters[: min(10, len(item["options"]))]
        user_p = f"Question:\n{item['question']}\n\nOptions:\n{opts_text}\n\nProvide your final answer letter on the last line as:\nExact Answer: <letter>"
        res = call_vllm_chat(
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": "You are an expert across science, math, engineering, law, and humanities."},
                {"role": "user", "content": user_p},
            ],
            max_tokens=max_tokens_override or 32768,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        pred = extract_mcq_letter(res["content"], valid_l)
        passed = bool(pred == item["answer"])
        return {
            "suite": suite,
            "id": item["id"],
            "category": item["category"],
            "passed": passed,
            "gold": item["answer"],
            "pred": pred,
            "completion_tokens": res["completion_tokens"],
            "elapsed_s": res["elapsed_s"],
            "truncated_in_think": res["truncated_in_think"],
        }

    raise ValueError(f"Unsupported suite: {suite}")


def summarize_suite(suite: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    p = sum(1 for r in rows if r.get("passed"))
    trunc = sum(1 for r in rows if r.get("truncated_in_think"))
    mean_tok = round(sum(r.get("completion_tokens", 0) for r in rows) / max(1, n), 1)
    out: dict[str, Any] = {
        "evaluated": n,
        "passed": p,
        "accuracy": round(p / max(1, n), 4),
        "ci95_halfwidth": _wilson_ci95(p, n),
        "truncated_in_think": trunc,
        "mean_completion_tokens": mean_tok,
    }
    if suite == "ifeval":
        lp = sum(1 for r in rows if r.get("loose_prompt_pass"))
        si = sum(r.get("strict_inst_passed", 0) for r in rows)
        li = sum(r.get("loose_inst_passed", 0) for r in rows)
        ti = max(1, sum(r.get("num_instructions", 0) for r in rows))
        out["strict_prompt_acc"] = round(p / max(1, n), 4)
        out["loose_prompt_acc"] = round(lp / max(1, n), 4)
        out["strict_instruction_acc"] = round(si / ti, 4)
        out["loose_instruction_acc"] = round(li / ti, 4)
    elif suite == "lcb":
        by_d: dict[str, list[bool]] = collections.defaultdict(list)
        reasons = collections.Counter(r.get("reason", "ok") for r in rows if not r.get("passed"))
        for r in rows:
            by_d[str(r.get("difficulty") or "?")].append(bool(r.get("passed")))
        out["by_difficulty"] = {
            k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
            for k, v in sorted(by_d.items())
        }
        out["top_failure_reasons"] = dict(reasons.most_common(6))
    elif suite == "mmlu_pro":
        by_c: dict[str, list[bool]] = collections.defaultdict(list)
        for r in rows:
            by_c[str(r.get("category") or "other")].append(bool(r.get("passed")))
        out["by_category"] = {
            k: {"passed": sum(v), "total": len(v), "acc": round(sum(v) / max(1, len(v)), 4)}
            for k, v in sorted(by_c.items())
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--model-label", type=str, required=True)
    ap.add_argument("--suites", type=str, default="gpqa,aime25,aime26,lcb,ifeval,mmlu_pro")
    ap.add_argument("--lcb-max-items", type=int, default=175)
    ap.add_argument("--mmlu-pro-n", type=int, default=280)
    ap.add_argument("--seed", type=int, default=41026)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens-override", type=int, default=32768)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-blocklist", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    suite_list = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(str(args.out_json) + ".ckpt.jsonl")

    done_map: dict[tuple[str, str], dict[str, Any]] = {}
    if args.resume and ckpt_path.is_file():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                done_map[(rec["suite"], rec["id"])] = rec
            except Exception:
                continue
        print(f"[Frontier] Resumed {len(done_map)} completed items from {ckpt_path}", flush=True)

    suites_data: dict[str, list[dict[str, Any]]] = {}
    for s in suite_list:
        items = load_suite_items(s, seed=args.seed, lcb_max_items=args.lcb_max_items, mmlu_pro_n=args.mmlu_pro_n)
        suites_data[s] = items
        print(f"[Frontier] Loaded suite '{s}': {len(items)} items", flush=True)

    if args.export_blocklist is not None:
        export_contamination_blocklist(suites_data, args.export_blocklist)
        print(f"[Frontier] Exported zero-contamination blocklist -> {args.export_blocklist}", flush=True)

    lock = threading.Lock()
    t0_all = time.perf_counter()
    summaries: dict[str, Any] = {}
    per_suite_rows: dict[str, list[dict[str, Any]]] = {}

    for s in suite_list:
        items = suites_data[s]
        pending = [it for it in items if (s, it["id"]) not in done_map]
        t0_s = time.perf_counter()
        print(
            f"\n=== [{s.upper()}] {args.model_label} | total={len(items)} pending={len(pending)} conc={args.concurrency} ===",
            flush=True,
        )
        completed_cnt = len(items) - len(pending)
        if pending:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = {
                    ex.submit(
                        evaluate_single_item,
                        s,
                        it,
                        base_url=args.base_url,
                        model=args.model,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_tokens_override=args.max_tokens_override,
                    ): it["id"]
                    for it in pending
                }
                for fut in as_completed(futs):
                    rec = fut.result()
                    with lock:
                        done_map[(s, rec["id"])] = rec
                        with ckpt_path.open("a", encoding="utf-8") as cf:
                            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed_cnt += 1
                        if completed_cnt % max(1, min(20, len(items) // 5 or 1)) == 0 or completed_cnt == len(items):
                            cur_rows = [done_map[(s, it["id"])] for it in items if (s, it["id"]) in done_map]
                            cur_p = sum(1 for r in cur_rows if r.get("passed"))
                            print(
                                f"  [{s.upper()} | {args.model_label}] {completed_cnt:3d}/{len(items)} | "
                                f"acc={100.0 * cur_p / max(1, len(cur_rows)):6.2f}% ({cur_p}/{len(cur_rows)}) | "
                                f"{time.perf_counter() - t0_s:.1f}s",
                                flush=True,
                            )

        rows_s = [done_map[(s, it["id"])] for it in items]
        per_suite_rows[s] = rows_s
        sum_s = summarize_suite(s, rows_s)
        sum_s["elapsed_s"] = round(time.perf_counter() - t0_s, 1)
        summaries[s] = sum_s
        print(f"=== [{s.upper()} DONE] {json.dumps(sum_s, ensure_ascii=False)} ===", flush=True)

        # Write incremental full report after every suite finishes
        macro = round(sum(v["accuracy"] for v in summaries.values()) / max(1, len(summaries)), 4)
        atomic_write_json(
            args.out_json,
            {
                "model_label": args.model_label,
                "model": args.model,
                "seed": args.seed,
                "sampling": {
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "max_tokens_cap": args.max_tokens_override or 32768,
                },
                "elapsed_s": round(time.perf_counter() - t0_all, 1),
                "macro_accuracy": macro,
                "summaries": summaries,
                "per_suite_results": per_suite_rows,
            },
        )

    print(f"\n=== ALL FRONTIER TIER-A SUITES COMPLETE ({args.model_label}) | macro={macro*100:.2f}% -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
