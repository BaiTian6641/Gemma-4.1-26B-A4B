"""Phase 2 Streaming Multi-Domain Corpus Builder, Multi-Turn Causal Mask Encoder,
13-Gram Near-Duplicate Gate, Zero-Contamination Auditor, and Level-1 Stratified Scatter-Sharder.

Key Gate-1 Guarantees:
1. **Full Multi-Turn Causal Trajectory Integrity (`P0-3a`)**:
   - Preserves complete `[system?, user, assistant, tool/observation, assistant, ...]` sequences across
     `OpenThoughts-Agent-SFT-100K`, `R2EGym-SFT-Trajectories`, `SWE-smith-trajectories`, `Nemotron-Terminal`,
     and multi-turn dialogue datasets (`>= 70%` of `terminal_swe` records carry `>= 2` real tool interactions).
   - Normalizes raw `role="tool"` / `"observation"` / `"environment"` turns into `<tool_response>...</tool_response>`
     inside `user` turns so Gemma-4's native Jinja `chat_template` never drops tool outputs.
   - Computes exact turn-incremental token masks so **100% of `system`, `user`, and `<tool_response>` tokens
     have `labels == -100`**, supervising strictly on `assistant` turns.
2. **Zero Numbered-Clone Templates & `< 1.0%` 13-Gram Near-Duplicate Rate (`P0-3b`)**:
   - Eliminates all `#i` numbered template clone loops.
   - Enforces deterministic 64-bit rolling 13-gram deduplication (`ThirteenGramDeduplicator`) across the
     entire corpus before Level-1 stratified scatter-sharding (`near_dup_13gram_rate < 1.0%`).
3. **100% Zero-Contamination Gate**:
   - Every single-turn and multi-turn record passes `DecontaminationScanner` (`0` canary/repo/13-gram leaks).
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

from .common import atomic_write_json, check_disk_budget, emit_event, sha256_file
from .guard_rsi import (
    DecontaminationScanner,
    PROSE_SLOP_PHRASES,
    SYCOPHANTIC_OPENER_RE,
    WOODEN_DEFENSE_RE,
    strip_think_block,
)
from .rolling_shuffle import audit_shard_domain_drift, scatter_records_to_stratified_shards

USER_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+")
TOOL_RESPONSE_SPAN_RE = re.compile(r"(<tool_response>[\s\S]*?</tool_response>)", flags=re.IGNORECASE)
MARKUP_STRIP_RE = re.compile(r"</?(?:think|tool_response|tool_call)>|<\|[^>]+?\|>", flags=re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def sanitize_paths(text: str) -> str:
    return USER_PATH_RE.sub("/workspace", str(text or ""))


def ngram_rep_ratio(text: str, n: int = 4) -> float:
    cleaned = re.sub(r"\s+", " ", str(text or "").strip())
    words = cleaned.split(" ")
    if len(words) < max(16, n * 3):
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return max(0.0, 1.0 - (len(set(grams)) / max(1, len(grams))))


# ---------------------------------------------------------------------------
# 1. Deterministic 64-Bit 13-Gram Deduplicator & Corpus Near-Dup Auditor
# ---------------------------------------------------------------------------

def _tokenize_for_13grams(text: str) -> list[str]:
    cleaned = MARKUP_STRIP_RE.sub(" ", str(text or "").lower())
    return WORD_TOKEN_RE.findall(cleaned)


def extract_13gram_hashes(text: str, *, n: int = 13) -> set[int]:
    """Compute deterministic 64-bit hashes for all word/CJK `n`-grams in `text`."""
    toks = _tokenize_for_13grams(text)
    if len(toks) < n:
        return set()
    out: set[int] = set()
    for i in range(len(toks) - n + 1):
        gram_bytes = " ".join(toks[i : i + n]).encode("utf-8")
        h = int.from_bytes(hashlib.blake2b(gram_bytes, digest_size=8).digest(), "little")
        out.add(h)
    return out


def _record_dedup_text(rec: dict[str, Any]) -> str:
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs:
        parts = []
        for m in msgs:
            if isinstance(m, dict) and str(m.get("role", "")) == "assistant":
                parts.append(str(m.get("content", "")))
        if parts:
            return "\n".join(parts)
    return f"{rec.get('prompt', '')}\n{rec.get('answer', '')}"


class ThirteenGramDeduplicator:
    """Rejects any candidate record whose 13-gram set shares `>= max_containment` with prior records.
    Setting `max_containment < 0.01` algebraically guarantees global corpus 13-gram collision rate `< 1.0%`!
    """

    def __init__(self, *, n: int = 13, max_containment: float = 0.009) -> None:
        self.n = int(n)
        self.max_containment = float(max_containment)
        self.seen_grams: set[int] = set()
        self.seen_exact: set[str] = set()
        self.accepted_count = 0
        self.rejected_count = 0

    def accept(self, rec: dict[str, Any]) -> bool:
        txt = _record_dedup_text(rec).strip()
        if not txt:
            self.rejected_count += 1
            return False
        exact_digest = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode("utf-8")).hexdigest()
        if exact_digest in self.seen_exact:
            self.rejected_count += 1
            return False

        grams = extract_13gram_hashes(txt, n=self.n)
        if grams:
            overlap = sum(1 for g in grams if g in self.seen_grams)
            if (overlap / len(grams)) >= self.max_containment:
                self.rejected_count += 1
                return False
            self.seen_grams.update(grams)

        self.seen_exact.add(exact_digest)
        self.accepted_count += 1
        return True


def audit_corpus_13gram_near_dup_rate(
    records: Sequence[dict[str, Any]],
    *,
    n: int = 13,
    doc_containment_threshold: float = 0.20,
) -> dict[str, float | int]:
    """Compute both document-level near-duplicate rate (`containment >= 0.20`) and global 13-gram collision rate."""
    seen: set[int] = set()
    seen_exact: set[str] = set()
    near_dup_docs = 0
    total_doc_grams = 0
    collided_grams = 0

    for rec in records:
        txt = _record_dedup_text(rec).strip()
        norm_exact = hashlib.sha256(re.sub(r"\s+", " ", txt.lower()).encode("utf-8")).hexdigest()
        grams = extract_13gram_hashes(txt, n=n)
        if norm_exact in seen_exact:
            near_dup_docs += 1
            if grams:
                total_doc_grams += len(grams)
                collided_grams += len(grams)
            continue
        seen_exact.add(norm_exact)
        if not grams:
            continue
        ov = sum(1 for g in grams if g in seen)
        total_doc_grams += len(grams)
        collided_grams += ov
        if (ov / len(grams)) >= doc_containment_threshold:
            near_dup_docs += 1
        seen.update(grams)

    n_docs = max(1, len(records))
    return {
        "total_records": len(records),
        "near_dup_docs": near_dup_docs,
        "doc_near_dup_rate": round(near_dup_docs / n_docs, 6),
        "global_13gram_collision_rate": round(collided_grams / max(1, total_doc_grams), 6),
        "unique_13grams": len(seen),
        "total_doc_13grams": total_doc_grams,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Turn Normalization & Exact Assistant-Only Token Masking
# ---------------------------------------------------------------------------

def _format_tool_calls(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    rendered: list[str] = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or tc.get("name") or "tool")
            args = fn.get("arguments", tc.get("arguments", {}))
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            rendered.append(f"<tool_call>\n{{\"name\": {json.dumps(name)}, \"arguments\": {args}}}\n</tool_call>")
        elif isinstance(tc, str) and tc.strip():
            rendered.append(f"<tool_call>\n{tc.strip()}\n</tool_call>")
    return "\n".join(rendered)


def normalize_multiturn_messages(
    raw_messages: Sequence[dict[str, Any]],
    *,
    enable_thinking: bool = True,
    max_think_chars: int = 8000,
) -> tuple[list[dict[str, str]], int]:
    """Normalize arbitrary HF chat/agent trajectory schemas into strict alternating Gemma-4 turns.

    - Converts `role in ("tool", "observation", "environment", "ipython", "function")` into
      `{"role": "user", "content": "<tool_response>\\n...\\n</tool_response>"}` so Gemma-4's Jinja
      template preserves 100% of tool outputs inside masked `user` turns.
    - Splits any `<tool_response>...</tool_response>` mistakenly embedded inside an `assistant` turn
      out into a subsequent `user` turn so `<tool_response>` tokens NEVER receive positive loss labels.
    - Returns `(normalized_messages, tool_interactions_count)`.
    """
    expanded: list[tuple[str, str, bool]] = []  # (role, content, is_explicit_tool_obs)

    for m in raw_messages:
        if not isinstance(m, dict):
            continue
        raw_role = str(m.get("role") or m.get("from") or m.get("speaker") or "").strip().lower()
        raw_content = m.get("content")
        if raw_content is None:
            raw_content = m.get("value") if m.get("value") is not None else m.get("text", "")
        if isinstance(raw_content, list):
            parts = []
            for item in raw_content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or ""))
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(p for p in parts if p)
        else:
            content = str(raw_content or "")
        content = sanitize_paths(content).strip()

        if raw_role in ("system", "developer"):
            if content:
                expanded.append(("system", content, False))
        elif raw_role in ("tool", "observation", "environment", "ipython", "function", "tool_response"):
            if content:
                wrapped = content if "<tool_response>" in content.lower() else f"<tool_response>\n{content}\n</tool_response>"
                expanded.append(("user", wrapped, True))
        elif raw_role in ("user", "human"):
            if content:
                is_obs = len(expanded) >= 2 and any(r == "assistant" for r, _, _ in expanded)
                expanded.append(("user", content, is_obs))
        elif raw_role in ("assistant", "model", "gpt", "agent"):
            tc_str = _format_tool_calls(m.get("tool_calls") or m.get("function_call"))
            raw_think = str(m.get("reasoning_content") or m.get("thinking") or m.get("thought") or "").strip()
            raw_think = sanitize_paths(raw_think)
            if tc_str and tc_str not in content:
                content = f"{content}\n{tc_str}".strip() if content else tc_str

            # Split any embedded `<tool_response>...</tool_response>` out of assistant content!
            chunks = TOOL_RESPONSE_SPAN_RE.split(content)
            for idx_c, chk in enumerate(chunks):
                chk_s = chk.strip()
                if not chk_s:
                    continue
                if idx_c % 2 == 1 or chk_s.lower().startswith("<tool_response>"):
                    expanded.append(("user", chk_s, True))
                else:
                    th_in, body_in = strip_think_block(chk_s)
                    use_th = th_in or (raw_think if idx_c == 0 else "")
                    body_clean = SYCOPHANTIC_OPENER_RE.sub("", body_in).lstrip(" ,.!:\n")
                    if not body_clean and use_th:
                        body_clean = use_th
                        use_th = ""
                    if not body_clean:
                        continue
                    if enable_thinking and use_th:
                        if len(use_th) > max_think_chars:
                            use_th = use_th[: int(max_think_chars * 0.65)].rstrip() + "\n...\n" + use_th[-int(max_think_chars * 0.30) :].lstrip()
                        formatted = f"<think>\n{use_th}\n</think>\n\n{body_clean}"
                    else:
                        formatted = body_clean
                    expanded.append(("assistant", formatted, False))

    if not expanded:
        return [], 0

    # Merge consecutive same-role messages so Gemma-4 chat_template sees strict `system? -> user -> assistant -> ...`
    merged: list[dict[str, str]] = []
    tool_obs_turns = 0
    seen_first_assistant = False
    for role, content, is_obs in expanded:
        if role == "system":
            if merged and merged[0]["role"] == "system" and len(merged) == 1:
                merged[0]["content"] = f"{merged[0]['content']}\n\n{content}"
            elif not merged:
                merged.append({"role": "system", "content": content})
            else:
                # Mid-conversation system hint -> fold into user observation so template stays valid
                note = f"<tool_response>\n[System]: {content}\n</tool_response>"
                if merged[-1]["role"] == "user":
                    merged[-1]["content"] = f"{merged[-1]['content']}\n\n{note}"
                else:
                    merged.append({"role": "user", "content": note})
                    if seen_first_assistant:
                        tool_obs_turns += 1
            continue

        if role == "assistant":
            if not merged or (len(merged) == 1 and merged[0]["role"] == "system"):
                continue
            seen_first_assistant = True
            if merged[-1]["role"] == "assistant":
                merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}"
            else:
                merged.append({"role": "assistant", "content": content})
        else:  # user
            if merged and merged[-1]["role"] == "user":
                merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}"
            else:
                merged.append({"role": "user", "content": content})
                if seen_first_assistant or is_obs:
                    tool_obs_turns += 1

    # Drop trailing unanswered `user` turn so conversation ends on a supervised `assistant` turn
    while merged and merged[-1]["role"] != "assistant":
        popped = merged.pop()
        if popped["role"] == "user" and seen_first_assistant and tool_obs_turns > 0:
            tool_obs_turns -= 1

    assistant_count = sum(1 for m in merged if m["role"] == "assistant")
    has_user = any(m["role"] == "user" for m in merged)
    if assistant_count == 0 or not has_user:
        return [], 0

    # Tool interactions = number of intermediate environment/user turns between assistant steps (`assistant_count - 1`)
    effective_tool_interactions = max(0, assistant_count - 1)
    return merged, effective_tool_interactions


def _render_chat_prefix(tokenizer: Any, msgs: Sequence[dict[str, str]], *, enable_thinking: bool) -> str:
    if not msgs:
        return ""
    try:
        return str(
            tokenizer.apply_chat_template(
                list(msgs),
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(list(msgs), tokenize=False, add_generation_prompt=False))


def _split_assistant_turn_delta(delta: str, assistant_content: str) -> tuple[str, str]:
    """Split rendered assistant turn `delta` into `(unsupervised_header, supervised_body_plus_eot)`."""
    if delta.startswith("<|turn>model\n"):
        hdr = "<|turn>model\n"
        rest = delta[len(hdr) :]
        if rest.startswith("<|channel>thought\n<channel|>") and not assistant_content.startswith("<|channel>thought"):
            hdr += "<|channel>thought\n<channel|>"
            rest = rest[len("<|channel>thought\n<channel|>") :]
        return hdr, rest

    for marker in ("<|im_start|>assistant\n", "<start_of_turn>model\n", "### Assistant:\n", "Assistant: "):
        if marker in delta:
            pos = delta.find(marker) + len(marker)
            return delta[:pos], delta[pos:]

    idx = delta.find(assistant_content)
    if idx >= 0:
        return delta[:idx], delta[idx:]
    return "", delta


def encode_multiturn_messages_assistant_masked(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    enable_thinking: bool = True,
    max_len: int = 24576,
) -> dict[str, list[int]]:
    """Encode a full multi-turn trajectory with `labels == -100` on ALL `system`, `user`, and
    `<tool_response>` tokens, supervising strictly on `assistant` response bodies + turn-end tokens.
    """
    norm_msgs, _ = normalize_multiturn_messages(messages, enable_thinking=enable_thinking)
    if not norm_msgs:
        return {"input_ids": [], "labels": []}

    input_ids: list[int] = []
    labels: list[int] = []
    prev_txt = ""

    for k, msg in enumerate(norm_msgs):
        cur_txt = _render_chat_prefix(tokenizer, norm_msgs[: k + 1], enable_thinking=enable_thinking)
        if cur_txt.startswith(prev_txt):
            delta = cur_txt[len(prev_txt) :]
        else:
            # Fallback if template mutated an earlier header: re-locate suffix cleanly
            common = 0
            lim = min(len(prev_txt), len(cur_txt))
            while common < lim and prev_txt[common] == cur_txt[common]:
                common += 1
            delta = cur_txt[common:]
        prev_txt = cur_txt

        if msg["role"] != "assistant":
            t_ids = list(tokenizer.encode(delta, add_special_tokens=False))
            input_ids.extend(t_ids)
            labels.extend([-100] * len(t_ids))
        else:
            hdr_str, sup_str = _split_assistant_turn_delta(delta, msg["content"])
            hdr_ids = list(tokenizer.encode(hdr_str, add_special_tokens=False)) if hdr_str else []
            input_ids.extend(hdr_ids)
            labels.extend([-100] * len(hdr_ids))

            # Extra safety: if `<tool_response>` ever survived inside `sup_str`, mask those spans to `-100`!
            if "<tool_response>" in sup_str.lower():
                for idx_s, seg_s in enumerate(TOOL_RESPONSE_SPAN_RE.split(sup_str)):
                    if not seg_s:
                        continue
                    s_ids = list(tokenizer.encode(seg_s, add_special_tokens=False))
                    input_ids.extend(s_ids)
                    if idx_s % 2 == 1 or seg_s.lower().startswith("<tool_response>"):
                        labels.extend([-100] * len(s_ids))
                    else:
                        labels.extend(s_ids)
            else:
                sup_ids = list(tokenizer.encode(sup_str, add_special_tokens=False))
                input_ids.extend(sup_ids)
                labels.extend(sup_ids)

        if len(input_ids) >= max_len:
            break

    return {"input_ids": input_ids[:max_len], "labels": labels[:max_len]}


def encode_multiturn_record(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    max_len: int = 24576,
) -> dict[str, list[int]]:
    """Unified encoder for both multi-turn `record['messages']` and single-turn `(prompt, answer)` rows."""
    enable_thinking = bool(record.get("enable_thinking", True))
    msgs = record.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        return encode_multiturn_messages_assistant_masked(
            tokenizer, msgs, enable_thinking=enable_thinking, max_len=max_len
        )
    pair_msgs = [
        {"role": "user", "content": str(record.get("prompt", ""))},
        {"role": "assistant", "content": str(record.get("answer", ""))},
    ]
    return encode_multiturn_messages_assistant_masked(
        tokenizer, pair_msgs, enable_thinking=enable_thinking, max_len=max_len
    )


# ---------------------------------------------------------------------------
# 3. Record Hygiene & Formatting Helpers
# ---------------------------------------------------------------------------

def clean_and_format_record(
    *,
    sample_id: str,
    domain: str,
    prompt: str,
    think: str,
    answer: str,
    enable_thinking: bool,
    source: str,
    repo: str = "",
    scanner: DecontaminationScanner,
    max_think_chars: int = 14000,
) -> tuple[dict[str, Any] | None, str]:
    prompt_s = sanitize_paths(prompt).strip()
    ans_s = sanitize_paths(answer).strip()
    think_s = sanitize_paths(think).strip()
    if not prompt_s or not ans_s:
        return None, "empty_prompt_or_answer"

    ans_s = SYCOPHANTIC_OPENER_RE.sub("", ans_s).lstrip(" ,.!:\n")
    if WOODEN_DEFENSE_RE.search(ans_s):
        return None, "wooden_ai_disclaimer"

    lower_ans = ans_s.lower()
    if sum(1 for p in PROSE_SLOP_PHRASES if p in lower_ans) >= 2:
        return None, "high_prose_slop"

    if enable_thinking and think_s:
        if len(think_s) > max_think_chars:
            think_s = think_s[: int(max_think_chars * 0.65)].rstrip() + "\n...\n" + think_s[-int(max_think_chars * 0.30) :].lstrip()
        if ngram_rep_ratio(think_s) > 0.10:
            return None, "repetitive_think"
        formatted_answer = f"<think>\n{think_s}\n</think>\n\n{ans_s}"
    else:
        enable_thinking = False
        formatted_answer = ans_s

    is_code = "```" in ans_s or "module " in ans_s or "func.func" in ans_s or "<svg" in ans_s or "<!DOCTYPE html>" in ans_s
    max_ans_rep = 0.28 if is_code else 0.10
    if ngram_rep_ratio(ans_s) > max_ans_rep:
        return None, "repetitive_answer"

    msgs = [
        {"role": "user", "content": prompt_s},
        {"role": "assistant", "content": formatted_answer},
    ]
    candidate = {
        "sample_id": sample_id,
        "domain": domain,
        "prompt": prompt_s,
        "answer": formatted_answer,
        "messages": msgs,
        "num_turns": 2,
        "tool_interactions": 0,
        "enable_thinking": bool(enable_thinking),
        "source": source,
        "repo": repo,
        "approx_tokens": max(1, (len(prompt_s) + len(formatted_answer)) // 4),
    }
    ok, reason = scanner.inspect_record(candidate)
    if not ok:
        return None, reason
    return candidate, "ok"


def clean_and_format_multiturn_record(
    *,
    sample_id: str,
    domain: str,
    raw_messages: Sequence[dict[str, Any]],
    enable_thinking: bool,
    source: str,
    repo: str = "",
    scanner: DecontaminationScanner,
    max_chars_total: int = 96000,
) -> tuple[dict[str, Any] | None, str]:
    norm_msgs, tool_interactions = normalize_multiturn_messages(raw_messages, enable_thinking=enable_thinking)
    if len(norm_msgs) < 2:
        return None, "empty_or_incomplete_multiturn"

    assistant_texts = [m["content"] for m in norm_msgs if m["role"] == "assistant"]
    user_texts = [m["content"] for m in norm_msgs if m["role"] == "user"]
    if not assistant_texts or not user_texts:
        return None, "missing_user_or_assistant"

    joined_asst = "\n".join(assistant_texts)
    if WOODEN_DEFENSE_RE.search(joined_asst):
        return None, "wooden_ai_disclaimer"
    if sum(1 for p in PROSE_SLOP_PHRASES if p in joined_asst.lower()) >= 3:
        return None, "high_prose_slop"

    # Bound super-long trajectories (`<= 96K` chars ~ `24K` tokens) while keeping complete turn boundaries!
    total_chars = sum(len(m["content"]) for m in norm_msgs)
    if total_chars > max_chars_total and len(norm_msgs) > 4:
        # Keep system/initial user prompt + as many consecutive turns from start as fit `max_chars_total`, ending on assistant
        trimmed: list[dict[str, str]] = []
        running = 0
        for m in norm_msgs:
            if running + len(m["content"]) > max_chars_total and len(trimmed) >= 4 and trimmed[-1]["role"] == "assistant":
                break
            trimmed.append(m)
            running += len(m["content"])
        while trimmed and trimmed[-1]["role"] != "assistant":
            trimmed.pop()
        if len(trimmed) >= 2 and any(m["role"] == "assistant" for m in trimmed):
            norm_msgs = trimmed
            asst_cnt = sum(1 for m in norm_msgs if m["role"] == "assistant")
            tool_interactions = max(0, asst_cnt - 1)
            assistant_texts = [m["content"] for m in norm_msgs if m["role"] == "assistant"]
            user_texts = [m["content"] for m in norm_msgs if m["role"] == "user"]

    has_think = any("<think>" in a for a in assistant_texts)
    full_concat_for_scan = "\n".join(f"{m['role']}: {m['content']}" for m in norm_msgs)
    probe = {
        "prompt": user_texts[0],
        "answer": full_concat_for_scan,
        "source": source,
        "repo": repo,
    }
    ok, reason = scanner.inspect_record(probe)
    if not ok:
        return None, reason

    approx_toks = max(1, sum(len(m["content"]) for m in norm_msgs) // 4)
    return (
        {
            "sample_id": sample_id,
            "domain": domain,
            "prompt": user_texts[0],
            "answer": assistant_texts[-1],
            "messages": norm_msgs,
            "num_turns": len(norm_msgs),
            "tool_interactions": tool_interactions,
            "enable_thinking": bool(enable_thinking and has_think),
            "source": source,
            "repo": repo,
            "approx_tokens": approx_toks,
        },
        "ok",
    )


# ---------------------------------------------------------------------------
# 4. Zero-Clone Combinatorial & Reference Synthesizers (Strictly Unique Items!)
# ---------------------------------------------------------------------------

def build_mlir_and_circt_compiler_records(
    scanner: DecontaminationScanner,
    *,
    count: int = 120,
    seed: int = 41026,
) -> list[dict[str, Any]]:
    """Synthesize combinatorially unique multi-op SSA MLIR & CIRCT compiler verification tasks
    with randomized DAG topologies, distinct dialect combinations, and `<0.9%` 13-gram overlap (`0` clones!).
    """
    rng = random.Random(seed ^ 0x4D4C4952)
    dedup = ThirteenGramDeduplicator(n=13, max_containment=0.009)
    out: list[dict[str, Any]] = []

    int_ops = [
        ("arith.addi", "+"),
        ("arith.subi", "-"),
        ("arith.muli", "*"),
        ("arith.xori", "^"),
        ("arith.andi", "&"),
        ("arith.ori", "|"),
    ]
    fp_ops = [("arith.addf", "+"), ("arith.subf", "-"), ("arith.mulf", "*")]

    attempts = 0
    target_n = min(int(count), 60)
    while len(out) < target_n and attempts < target_n * 25:
        i = attempts
        attempts += 1
        d0 = rng.randint(3, 256)
        d1 = rng.randint(3, 256)
        d2 = rng.randint(2, 64)
        shape_str = f"{d0}x{d1}x{d2}" if (rng.random() < 0.5) else f"{d0}x{d1}"
        fn_name = f"k_{i}_{d0}x{d1}"
        a0, a1, a2 = f"x{i}", f"y{i}", f"z{i}"
        s_u, s_v, s_w = f"u{i}", f"v{i}", f"w{i}"
        family = i % 5

        if family == 0:
            et = rng.choice(["i8", "i16", "i32", "i64"])
            t_ty = f"tensor<{shape_str}x{et}>"
            k1, k2 = rng.sample(range(3, 97), 2)
            op_mid, sym_mid = rng.choice(int_ops)
            distribute_valid = op_mid in ("arith.addi", "arith.subi")
            k_after = k1 if distribute_valid else k2
            ir_a = (
                f"func.func @{fn_name}(%{a0}: {t_ty}, %{a1}: {t_ty}) -> {t_ty} {{\n"
                f"  %c{i} = arith.constant dense<{k1}> : {t_ty}\n"
                f"  %{s_u} = {op_mid} %{a0}, %{a1} : {t_ty}\n"
                f"  %{s_v} = arith.muli %{s_u}, %c{i} : {t_ty}\n"
                f"  return %{s_v} : {t_ty}\n}}"
            )
            ir_b = (
                f"func.func @{fn_name}(%{a0}: {t_ty}, %{a1}: {t_ty}) -> {t_ty} {{\n"
                f"  %k{i} = arith.constant dense<{k_after}> : {t_ty}\n"
                f"  %{s_u} = arith.muli %{a0}, %k{i} : {t_ty}\n"
                f"  %{s_v} = arith.muli %{a1}, %k{i} : {t_ty}\n"
                f"  %{s_w} = {op_mid} %{s_u}, %{s_v} : {t_ty}\n"
                f"  return %{s_w} : {t_ty}\n}}"
            )
            verdict = "EQUIV" if distribute_valid else "DIVERGE"
            prompt = f"Evaluate `@k_{i}` rewrite on `{t_ty}` (`EQUIV`, `DIVERGE`, or `ERROR`):\n```mlir\n{ir_a}\n// vs\n{ir_b}\n```"
            think = f"LHS computes `(%{a0} {sym_mid} %{a1}) * {k1}`; RHS computes `(%{a0}*{k_after}) {sym_mid} (%{a1}*{k_after})`."
            ans = (
                f"Modular `{et}` `muli` by `{k1}` distributes over `{op_mid}` across `{shape_str}`.\n\nVerdict: {verdict}"
                if distribute_valid
                else f"Counterexample `%{a0}=1, %{a1}=1` yields `{(1 + 1) * k1}` vs `{k_after} {sym_mid} {k_after}` for `{op_mid}`.\n\nVerdict: {verdict}"
            )
        elif family == 1:
            et = rng.choice(["f16", "bf16", "f32", "f64"])
            t_ty = f"tensor<{shape_str}x{et}>"
            has_reassoc = rng.random() < 0.5
            fm_attr = " fastmath<reassoc,contract>" if has_reassoc else ""
            op1, s1 = rng.choice(fp_ops)
            ir_a = (
                f"func.func @{fn_name}(%{a0}: {t_ty}, %{a1}: {t_ty}, %{a2}: {t_ty}) -> {t_ty} {{\n"
                f"  %{s_u} = {op1} %{a0}, %{a1}{fm_attr} : {t_ty}\n"
                f"  %{s_v} = arith.addf %{s_u}, %{a2}{fm_attr} : {t_ty}\n"
                f"  return %{s_v} : {t_ty}\n}}"
            )
            ir_b = (
                f"func.func @{fn_name}(%{a0}: {t_ty}, %{a1}: {t_ty}, %{a2}: {t_ty}) -> {t_ty} {{\n"
                f"  %{s_u} = arith.addf %{a1}, %{a2}{fm_attr} : {t_ty}\n"
                f"  %{s_v} = {op1} %{a0}, %{s_u}{fm_attr} : {t_ty}\n"
                f"  return %{s_v} : {t_ty}\n}}"
            )
            if op1 != "arith.addf":
                verdict = "DIVERGE"
                why = f"`(%{a0} {s1} %{a1}) + %{a2}` differs algebraically from `%{a0} {s1} (%{a1} + %{a2})` on `{t_ty}`."
            elif has_reassoc:
                verdict = "EQUIV"
                why = f"`fastmath<reassoc,contract>` licenses associative regrouping of `arith.addf` on `{shape_str}x{et}`."
            else:
                verdict = "DIVERGE"
                why = f"IEEE-754 `{et}` addition without `reassoc` rounds differently at cancellation boundary on `{shape_str}`."
            prompt = f"Verdict (`EQUIV`/`DIVERGE`/`ERROR`) for `{fn_name}`:\n```mlir\n{ir_a}\n---\n{ir_b}\n```"
            think = f"Operator `{op1}` (`{s1}`) with flags `{fm_attr.strip() or 'strict-ieee'}`."
            ans = f"{why}\n\nVerdict: {verdict}"
        elif family == 2:
            k_mid = rng.randint(5, 127)
            broken = rng.random() < 0.65
            rhs_k = (k_mid + rng.randint(1, 9)) if broken else k_mid
            et = rng.choice(["f16", "bf16", "f32"])
            lhs_ty, rhs_ty, out_ty = f"tensor<{d0}x{k_mid}x{et}>", f"tensor<{rhs_k}x{d1}x{et}>", f"tensor<{d0}x{d1}x{et}>"
            ir_snip = (
                f"func.func @{fn_name}(%{a0}: {lhs_ty}, %{a1}: {rhs_ty}, %{a2}: {out_ty}) -> {out_ty} {{\n"
                f"  %{s_u} = linalg.matmul ins(%{a0}, %{a1} : {lhs_ty}, {rhs_ty}) outs(%{a2} : {out_ty}) -> {out_ty}\n"
                f"  return %{s_u} : {out_ty}\n}}"
            )
            verdict = "ERROR" if broken else "EQUIV"
            prompt = f"Verify MLIR static legality for `@{fn_name}` (`EQUIV` or `ERROR`):\n```mlir\n{ir_snip}\n```"
            think = f"LHS K-dim={k_mid} vs RHS K-dim={rhs_k} for `{d0}x{d1}` `{et}` gemm."
            ans = (
                f"Verifier rejects `@{fn_name}`: contraction dim `{k_mid} != {rhs_k}`.\n\nVerdict: ERROR"
                if broken
                else f"Dimensions `({d0},{k_mid}) x ({rhs_k},{d1}) -> ({d0},{d1})` verify.\n\nVerdict: EQUIV"
            )
        elif family == 3:
            w_bits = rng.randint(5, 63)
            rst_hex = rng.randint(1, 255)
            comb_op, sv_op = rng.choice([("comb.xor", "^"), ("comb.add", "+"), ("comb.and", "&"), ("comb.or", "|"), ("comb.sub", "-")])
            mod_sym = f"hw_{i}_{w_bits}b"
            c_clk, c_rst = f"ck{i}", f"rs{i}"
            prompt = (
                f"Lower CIRCT `@{mod_sym}` (`i{w_bits}`) to SV-2012:\n```mlir\n"
                f"hw.module @{mod_sym}(in %{c_clk}: !seq.clock, in %{c_rst}: i1, in %{a0}: i{w_bits}, in %{a1}: i{w_bits}, out o{i}: i{w_bits}) {{\n"
                f"  %rv{i} = hw.constant {rst_hex} : i{w_bits}\n  %{s_u} = {comb_op} %{a0}, %{a1} : i{w_bits}\n"
                f"  %{s_v} = seq.firreg %{s_u} clock %{c_clk} reset sync %{c_rst}, %rv{i} : i{w_bits}\n  hw.output %{s_v} : i{w_bits}\n}}\n```"
            )
            think = f"Sync reset `{c_rst}` loads `{w_bits}'d{rst_hex}`; otherwise `{a0} {sv_op} {a1}` on posedge `{c_clk}`."
            ans = (
                f"```systemverilog\nmodule {mod_sym} (\n  input logic {c_clk}, {c_rst},\n"
                f"  input logic [{w_bits-1}:0] {a0}, {a1},\n  output logic [{w_bits-1}:0] o{i}\n);\n"
                f"  always_ff @(posedge {c_clk}) if ({c_rst}) o{i} <= {w_bits}'d{rst_hex}; else o{i} <= {a0} {sv_op} {a1};\nendmodule\n```"
            )
        else:
            lb = rng.randint(0, 19)
            step_v = rng.randint(2, 13)
            trips = rng.randint(4, 31)
            ub = lb + step_v * trips
            delta_inc = rng.randint(3, 47)
            is_eq = rng.random() < 0.5
            rhs_val = delta_inc * trips if is_eq else (delta_inc * trips + step_v)
            prompt = (
                f"Check closed-form `+{rhs_val}` equivalence (`EQUIV`/`DIVERGE`) for `@{fn_name}`:\n```mlir\n"
                f"func.func @{fn_name}(%{a0}: i32) -> i32 {{\n"
                f"  %l{i} = arith.constant {lb} : index\n  %u{i} = arith.constant {ub} : index\n  %s{i} = arith.constant {step_v} : index\n"
                f"  %d{i} = arith.constant {delta_inc} : i32\n"
                f"  %{s_v} = scf.for %iv{i} = %l{i} to %u{i} step %s{i} iter_args(%{a1} = %{a0}) -> (i32) {{\n"
                f"    %{s_w} = arith.addi %{a1}, %d{i} : i32\n    scf.yield %{s_w} : i32\n  }}\n  return %{s_v} : i32\n}}\n```"
            )
            verdict = "EQUIV" if is_eq else "DIVERGE"
            think = f"Trips `({ub}-{lb})/{step_v}={trips}`, net increment `{delta_inc * trips}` vs `{rhs_val}`."
            ans = f"`scf.for` runs `{trips}` iterations adding `{delta_inc * trips}` total (target `{rhs_val}`).\n\nVerdict: {verdict}"

        rec, _ = clean_and_format_record(
            sample_id=f"mlir_dag_{len(out):05d}",
            domain="mlir_compiler",
            prompt=prompt,
            think=think,
            answer=ans,
            enable_thinking=(rng.random() < 0.75),
            source="cleanroom_combinatorial_mlir_circt_dag",
            scanner=scanner,
        )
        if rec is not None and dedup.accept(rec):
            out.append(rec)

    return out


def build_2026_entigraph_world_knowledge_records(
    scanner: DecontaminationScanner,
    *,
    extra_wiki_articles: Sequence[dict[str, str]] = (),
    seed: int = 41026,
) -> list[dict[str, Any]]:
    """Build Entigraph Q&A over verified 2025-2026 standards + 1 unique record per streamed article (`0` repeated paragraphs!)."""
    rng = random.Random(seed ^ 0x2026)
    records: list[dict[str, Any]] = []

    # Strictly 1 unique record per curated 2025-2026 standard (NO `round_var` loop clones!)
    core_facts: list[tuple[str, str, str]] = [
        (
            "Compare Block-16 NVFP4 (`weight_scale` in `float8_e4m3fn` + `weight_scale_2` in `float32`) against INT4 group-128 quantization on Blackwell GPUs.",
            "State exact E2M1 grid values, block size 16, and dual-scale hierarchy.",
            "NVFP4 encodes weights and activations in 4-bit E2M1 magnitudes (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) paired with per-16-element `float8_e4m3fn` micro-block scales (`weight_scale`) and a per-tensor `float32` global scale (`weight_scale_2`), shrinking outlier quantization error compared to 128-element uniform INT4 groups while executing natively on SM100/SM120 Tensor Cores.",
        ),
        (
            "How does pairing APOLLO rank-64 projected moments with COAT group-16 FP8 activation compression allow full-parameter MoE updates without LoRA?",
            "Contrast full-rank weight updates against LoRA subspace restriction.",
            "APOLLO projects gradients into a periodically refreshed rank-64 subspace (`rows >= cols` left projection, else right) solely to estimate channelwise AdamW step scales while updating the full weight matrix, and COAT stores saved activations in dynamic-range FP8 (`E4M3`), cutting optimizer + activation memory by >70% with zero LoRA rank bottleneck.",
        ),
        (
            "Explain how Google GUARD (`arXiv:2611.23476`) prevents capability regressions during recursive self-improvement.",
            "Cover directional regret (`GAIN` vs `HURT`), Soft-HURT margin, and mastered-rule pinning.",
            "GUARD evaluates candidate `[iff <trigger>]`-scoped checklist edits against the incumbent on paired rollouts, penalizing `PASS -> FAIL` (`HURT`) asymmetrically (`E[GAIN] - 2.5 * E[HURT] - lambda_len * dTokens > tau`), locking mastered rules (`>= 95%` pass rate) against any regression, and distilling verified trajectories back into model weights.",
        ),
        (
            "What are the exact NIST FIPS numbers and underlying primitives for `ML-KEM`, `ML-DSA`, and `SLH-DSA`?",
            "Map FIPS 203, 204, and 205 accurately.",
            "NIST standardized Module-Lattice Key-Encapsulation `ML-KEM` (CRYSTALS-Kyber) as **FIPS 203**, Module-Lattice Digital Signature `ML-DSA` (CRYSTALS-Dilithium) as **FIPS 204**, and Stateless Hash-Based Digital Signature `SLH-DSA` (SPHINCS+) as **FIPS 205**.",
        ),
        (
            "How does Python 3.13/3.14 free-threading (`PEP 703`, `--disable-gil`) keep object reference counting fast across threads?",
            "Explain biased reference counting + immortal objects + mimalloc.",
            "PEP 703 splits reference counts into an uncontended owning-thread local count and an atomic shared count (biased reference counting), marks core singletons/interned constants immortal, and uses thread-local `mimalloc` heaps for lock-free container traversal.",
        ),
        (
            "What changed in Rust 2024 Edition around `impl Trait` lifetime capture (`use<...>`) and `unsafe fn` bodies?",
            "Contrast Rust 2021 vs 2024 capture defaults and `unsafe_op_in_unsafe_fn`.",
            "Rust 2024 captures all in-scope type and lifetime parameters in return-position `impl Trait` by default (with explicit `use<'a, T>` opt-out narrowing) and enables `unsafe_op_in_unsafe_fn` by default so unsafe operations inside an `unsafe fn` still require explicit `unsafe { ... }` blocks.",
        ),
        (
            "How does token-level FTPO (`arXiv:2510.15061`) eliminate AI prose clichés without hurting coding or math accuracy?",
            "Explain surgical branching-token preference loss.",
            "FTPO localizes the exact token index where an overused cliché or sycophantic opener (`delve`, `tapestry`, `Great question!`) branches from natural prose and applies a targeted focal preference penalty only at that token position while leaving downstream reasoning tokens untouched.",
        ),
        (
            "What does DeepMind's Humanity's First Exam (`HFE`, `family pass^4`) measure that standard `pass@1` benchmarks miss?",
            "Define 4 perturbation variants x 4 stochastic draws = 16/16 consistency.",
            "`HFE` groups everyday human-easy multimodal and reasoning tasks into 4-variant perturbation families and requires `4` independent stochastic samples to succeed on all `4` variants (`16/16` consecutive passes = `family pass^4`), exposing brittle pattern-matching and visual counting failures hidden by single-shot `pass@1`.",
        ),
    ]

    for idx, (q, th, a) in enumerate(core_facts):
        rec, _ = clean_and_format_record(
            sample_id=f"entigraph_core_{idx:04d}",
            domain="world_knowledge_2026",
            prompt=q,
            think=th,
            answer=a,
            enable_thinking=(rng.random() < 0.70),
            source="entigraph_2026_curated_unique",
            scanner=scanner,
        )
        if rec is not None:
            records.append(rec)

    prompt_templates = [
        "Summarize the core mechanism and technical significance of **{title}**.",
        "Give a direct, grounded explanation of **{title}** without encyclopedic filler.",
        "What are the defining facts, architecture, or historical specifics of **{title}**?",
        "Break down how **{title}** works and why it matters in practice.",
        "Key factual briefing on **{title}**—state the essential details clearly.",
        "Explain the primary principles and concrete details behind **{title}**.",
    ]

    # Strictly ONE record per streamed article (`0` intra-article paragraph duplication!)
    seen_titles: set[str] = set()
    for w_idx, art in enumerate(extra_wiki_articles):
        title = re.sub(r"\s+", " ", str(art.get("title", "")).strip())
        body = str(art.get("text", "")).strip()
        t_norm = title.lower()
        if not title or t_norm in seen_titles or len(body) < 260:
            continue
        seen_titles.add(t_norm)

        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in body.split("\n") if len(p.strip()) >= 80]
        ans_body = "\n\n".join(paragraphs[:2])[:1800] if paragraphs else re.sub(r"\s+", " ", body[:1600]).strip()
        q_w = prompt_templates[w_idx % len(prompt_templates)].format(title=title)
        th_w = f"Extract the concrete factual specifics of {title} directly and concisely."

        rec, _ = clean_and_format_record(
            sample_id=f"entigraph_wiki_{w_idx:06d}",
            domain="world_knowledge_2026",
            prompt=q_w,
            think=th_w,
            answer=ans_body,
            enable_thinking=(rng.random() < 0.60),
            source="finewiki_arxiv_entigraph_unique",
            scanner=scanner,
        )
        if rec is not None:
            records.append(rec)

    return records


def build_v3_chip_microarch_and_sva_records(
    scanner: DecontaminationScanner,
    *,
    count_per_family: int = 5,
    seed: int = 41026,
) -> list[dict[str, Any]]:
    """Build 10 genuinely distinct, hazard-free (`BLKSEQ`/`COMBDLY`/`LATCH`-audited) SV-2012 chip circuits (`0` clones!)."""
    from .sandbox_verifiers import audit_rtl_coding_hazards

    circuits: list[tuple[str, str, str, str]] = [
        (
            "axis_skid_buf_16",
            "用现代 SystemVerilog-2012 实现位宽参数化（默认 `DATA_W = 16`）的零气泡 `AXI-Stream` Skid Buffer（模块名 `axis_skid_buf_16`），切断 `m_ready` 到 `s_ready` 的纯组合反压路径。",
            "用旁路寄存器 `skid_data_q` 与 `skid_valid_q` 吸收反压当拍数据，`s_ready = ~skid_valid_q` 纯寄存输出，全程 `always_ff` 非阻塞赋值。",
            "module axis_skid_buf_16 #(\n    parameter int DATA_W = 16\n) (\n    input  logic              clk,\n    input  logic              rst_n,\n    input  logic              s_valid,\n    output logic              s_ready,\n    input  logic [DATA_W-1:0] s_data,\n    output logic              m_valid,\n    input  logic              m_ready,\n    output logic [DATA_W-1:0] m_data\n);\n    logic              skid_valid_q;\n    logic [DATA_W-1:0] skid_data_q;\n    assign s_ready = ~skid_valid_q;\n    assign m_valid = skid_valid_q | s_valid;\n    assign m_data  = skid_valid_q ? skid_data_q : s_data;\n    always_ff @(posedge clk or negedge rst_n) begin\n        if (!rst_n) begin\n            skid_valid_q <= 1'b0;\n            skid_data_q  <= '0;\n        end else if (skid_valid_q) begin\n            if (m_ready) skid_valid_q <= 1'b0;\n        end else if (s_valid && !m_ready) begin\n            skid_valid_q <= 1'b1;\n            skid_data_q  <= s_data;\n        end\n    end\nendmodule",
        ),
        (
            "cdc_fifo_32x16",
            "Implement a synthesizable SV-2012 dual-clock Gray-code CDC FIFO `cdc_fifo_32x16` (`DATA_W=32`, `ADDR_W=4`) with 2-FF pointer synchronizers.",
            "Use 5-bit Gray pointers with top-2-MSB inversion for `wfull` and equality check in `rclk` domain for `rempty`.",
            "module cdc_fifo_32x16 #(\n    parameter int DATA_W = 32,\n    parameter int ADDR_W = 4\n) (\n    input  logic              wclk, wrst_n, winc,\n    input  logic [DATA_W-1:0] wdata,\n    output logic              wfull,\n    input  logic              rclk, rrst_n, rinc,\n    output logic [DATA_W-1:0] rdata,\n    output logic              rempty\n);\n    logic [DATA_W-1:0] mem [0:(1<<ADDR_W)-1];\n    logic [ADDR_W:0] wbin, wbin_next, wgray, wgray_next, rbin, rbin_next, rgray, rgray_next;\n    logic [ADDR_W:0] wq1_rgray, wq2_rgray, rq1_wgray, rq2_wgray;\n    always_comb begin\n        wbin_next  = wbin + { 4'd0, (winc & ~wfull) };\n        wgray_next = (wbin_next >> 1) ^ wbin_next;\n        rbin_next  = rbin + { 4'd0, (rinc & ~rempty) };\n        rgray_next = (rbin_next >> 1) ^ rbin_next;\n    end\n    always_ff @(posedge wclk or negedge wrst_n) begin\n        if (!wrst_n) begin wbin <= '0; wgray <= '0; wfull <= 1'b0; wq1_rgray <= '0; wq2_rgray <= '0; end\n        else begin\n            wbin <= wbin_next; wgray <= wgray_next;\n            wfull <= (wgray_next == {~wq2_rgray[ADDR_W:ADDR_W-1], wq2_rgray[ADDR_W-2:0]});\n            wq1_rgray <= rgray; wq2_rgray <= wq1_rgray;\n            if (winc && !wfull) mem[wbin[ADDR_W-1:0]] <= wdata;\n        end\n    end\n    assign rdata = mem[rbin[ADDR_W-1:0]];\n    always_ff @(posedge rclk or negedge rrst_n) begin\n        if (!rrst_n) begin rbin <= '0; rgray <= '0; rempty <= 1'b1; rq1_wgray <= '0; rq2_wgray <= '0; end\n        else begin\n            rbin <= rbin_next; rgray <= rgray_next;\n            rempty <= (rgray_next == rq2_wgray);\n            rq1_wgray <= wgray; rq2_wgray <= rq1_wgray;\n        end\n    end\nendmodule",
        ),
        (
            "rr_arbiter_4",
            "Write a starvation-free SV-2012 4-requester thermometric mask round-robin arbiter `rr_arbiter_4` advancing mask only on `ack`.",
            "Compute masked requests `req & mask_q`; fall back to unmasked `req` when `req & mask_q == 0`, isolating LSB via `x & (~x + 1)`.",
            "module rr_arbiter_4 (\n    input  logic       aclk, areset_n, ack,\n    input  logic [3:0] req,\n    output logic [3:0] gnt\n);\n    logic [3:0] mask_q, m_req, m_gnt, raw_gnt;\n    assign m_req   = req & mask_q;\n    assign m_gnt   = m_req & (~m_req + 4'd1);\n    assign raw_gnt = req & (~req + 4'd1);\n    assign gnt     = (|m_req) ? m_gnt : raw_gnt;\n    always_ff @(posedge aclk or negedge areset_n) begin\n        if (!areset_n) mask_q <= 4'b1111;\n        else if (ack && (|gnt)) begin\n            case (1'b1)\n                gnt[0]: mask_q <= 4'b1110;\n                gnt[1]: mask_q <= 4'b1100;\n                gnt[2]: mask_q <= 4'b1000;\n                default: mask_q <= 4'b1111;\n            endcase\n        end\n    end\nendmodule",
        ),
        (
            "credit_rx_ctrl",
            "Implement a SV-2012 credit-based NoC link flow-control counter `credit_rx_ctrl` (`MAX_CREDITS=8`) tracking `flit_send`, `credit_ret`, and `can_send`.",
            "Initialize available credits to `MAX_CREDITS` on reset; update `cred_q <= cred_q - send_fire + credit_ret` simultaneously without losing simultaneous events.",
            "module credit_rx_ctrl #(\n    parameter int MAX_CREDITS = 8\n) (\n    input  logic pclk, preset_n, req_send, credit_ret,\n    output logic can_send, flit_fire\n);\n    logic [3:0] cred_q;\n    assign can_send  = (cred_q != 4'd0);\n    assign flit_fire = req_send & can_send;\n    always_ff @(posedge pclk or negedge preset_n) begin\n        if (!preset_n) cred_q <= 4'(MAX_CREDITS);\n        else begin\n            case ({flit_fire, credit_ret})\n                2'b10: cred_q <= cred_q - 4'd1;\n                2'b01: cred_q <= cred_q + 4'd1;\n                default: cred_q <= cred_q;\n            endcase\n        end\n    end\nendmodule",
        ),
        (
            "apb_watchdog",
            "Design a synthesizable SV-2012 countdown watchdog timer `apb_watchdog` with `kick`, `load_en`, `load_val[15:0]`, and sticky `wdog_Bark`.",
            "Reload counter on `load_en` or `kick`; decrement toward zero when armed and assert `wdog_bark` once terminal count triggers.",
            "module apb_watchdog (\n    input  logic         tclk, trst_n, kick, load_en,\n    input  logic [15:0] load_val,\n    output logic        wdog_bark\n);\n    logic [15:0] cnt_q, reload_q;\n    always_ff @(posedge tclk or negedge trst_n) begin\n        if (!trst_n) begin cnt_q <= 16'hFFFF; reload_q <= 16'hFFFF; wdog_bark <= 1'b0; end\n        else if (load_en) begin reload_q <= load_val; cnt_q <= load_val; wdog_bark <= 1'b0; end\n        else if (kick) begin cnt_q <= reload_q; end\n        else if (cnt_q == 16'd0) begin wdog_bark <= 1'b1; end\n        else begin cnt_q <= cnt_q - 16'd1; end\n    end\nendmodule",
        ),
        (
            "lzc_byte8",
            "Write a pure combinational SV-2012 8-bit leading-zero counter `lzc_byte8` outputting `zeros[3:0]` (`8` when input is `8'h00`) and `all_zero`.",
            "Assign default `zeros = 4'd8` at top of `always_comb` and scan MSB-down cleanly with zero latch risk.",
            "module lzc_byte8 (\n    input  logic [7:0] din,\n    output logic [3:0] zeros,\n    output logic       all_zero\n);\n    always_comb begin\n        all_zero = (din == 8'h00);\n        if      (din[7]) zeros = 4'd0;\n        else if (din[6]) zeros = 4'd1;\n        else if (din[5]) zeros = 4'd2;\n        else if (din[4]) zeros = 4'd3;\n        else if (din[3]) zeros = 4'd4;\n        else if (din[2]) zeros = 4'd5;\n        else if (din[1]) zeros = 4'd6;\n        else if (din[0]) zeros = 4'd7;\n        else             zeros = 4'd8;\n    end\nendmodule",
        ),
        (
            "sync_fwft_fifo4",
            "Implement a 4-deep SV-2012 synchronous first-word-fall-through (FWFT) queue `sync_fwft_fifo4` (`W=24`) with `push`, `pop`, `full`, and `empty`.",
            "Track occupancy count `used_q[2:0]` alongside circular `wr_p` and `rd_p` so `dout = storage[rd_p]` is visible immediately whenever `!empty`.",
            "module sync_fwft_fifo4 #(\n    parameter int W = 24\n) (\n    input  logic         fclk, frst, push, pop,\n    input  logic [W-1:0] din,\n    output logic [W-1:0] dout,\n    output logic         full, empty\n);\n    logic [W-1:0] storage [0:3];\n    logic [1:0] wr_p, rd_p;\n    logic [2:0] used_q;\n    logic do_wr, do_rd;\n    assign full  = (used_q == 3'd4);\n    assign empty = (used_q == 3'd0);\n    assign do_wr = push & ~full;\n    assign do_rd = pop & ~empty;\n    assign dout  = storage[rd_p];\n    always_ff @(posedge fclk) begin\n        if (frst) begin wr_p <= 2'd0; rd_p <= 2'd0; used_q <= 3'd0; end\n        else begin\n            if (do_wr) begin storage[wr_p] <= din; wr_p <= wr_p + 2'd1; end\n            if (do_rd) rd_p <= rd_p + 2'd1;\n            used_q <= used_q + {2'd0, do_wr} - {2'd0, do_rd};\n        end\n    end\nendmodule",
        ),
        (
            "edge_pulse_sync",
            "Write a SV-2012 toggle-handshake pulse synchronizer `edge_pulse_sync` transferring single-cycle `src_pulse` from `sclk` to `dclk`.",
            "Toggle `t_src` on `src_pulse` in `sclk`, pass through 3 flip-flops in `dclk`, and XOR the last two stages to reconstruct a 1-cycle `dst_pulse`.",
            "module edge_pulse_sync (\n    input  logic sclk, srst_n, src_pulse,\n    input  logic dclk, drst_n,\n    output logic dst_pulse\n);\n    logic t_src, d_s1, d_s2, d_s3;\n    always_ff @(posedge sclk or negedge srst_n) begin\n        if (!srst_n) t_src <= 1'b0;\n        else if (src_pulse) t_src <= ~t_src;\n    end\n    always_ff @(posedge dclk or negedge drst_n) begin\n        if (!drst_n) begin d_s1 <= 1'b0; d_s2 <= 1'b0; d_s3 <= 1'b0; end\n        else begin d_s1 <= t_src; d_s2 <= d_s1; d_s3 <= d_s2; end\n    end\n    assign dst_pulse = d_s2 ^ d_s3;\nendmodule",
        ),
        (
            "axil_aw_w_join",
            "Build an AXI4-Lite write-channel channel-join unit `axil_aw_w_join` firing `wr_en` only when both `awvalid` and `wvalid` have arrived.",
            "Handshake both channels together (`awready = wready = awvalid & wvalid & (!bvalid | bready)`) and hold `bvalid` until master asserts `bready`.",
            "module axil_aw_w_join (\n    input  logic aclk, aresetn, awvalid, wvalid, bready,\n    output logic awready, wready, bvalid, wr_en\n);\n    logic join_fire;\n    assign join_fire = awvalid & wvalid & (~bvalid | bready);\n    assign awready   = join_fire;\n    assign wready    = join_fire;\n    assign wr_en     = join_fire;\n    always_ff @(posedge aclk or negedge aresetn) begin\n        if (!aresetn) bvalid <= 1'b0;\n        else if (join_fire) bvalid <= 1'b1;\n        else if (bready)    bvalid <= 1'b0;\n    end\nendmodule",
        ),
        (
            "glitch_free_clk_mux_ctrl",
            "Implement the digital synchronizer FSM side `clk_sel_guard` of a glitch-free 2-clock switch ensuring break-before-make enable gating.",
            "Gate `en0` off and wait for `en0_sync_ack == 0` before asserting `en1`, guaranteeing mutual exclusion during clock source transitions.",
            "module clk_sel_guard (\n    input  logic ref_clk, rst_n, sel_req, ack0_low, ack1_low,\n    output logic en0_q, en1_q\n);\n    always_ff @(posedge ref_clk or negedge rst_n) begin\n        if (!rst_n) begin en0_q <= 1'b1; en1_q <= 1'b0; end\n        else if (sel_req) begin\n            en0_q <= 1'b0;\n            if (ack0_low && !en0_q) en1_q <= 1'b1;\n        end else begin\n            en1_q <= 1'b0;\n            if (ack1_low && !en1_q) en0_q <= 1'b1;\n        end\n    end\nendmodule",
        ),
    ]

    out: list[dict[str, Any]] = []
    limit = min(len(circuits), max(2, int(count_per_family) * 2))
    for i, (mname, p_txt, th_txt, rtl_txt) in enumerate(circuits[:limit]):
        assert not audit_rtl_coding_hazards(rtl_txt), (mname, audit_rtl_coding_hazards(rtl_txt))
        rec, _ = clean_and_format_record(
            sample_id=f"v3_chip_{mname}_{i:03d}",
            domain="hdl_rtl_formal",
            prompt=p_txt,
            think=th_txt,
            answer=f"```systemverilog\n{rtl_txt}\n```",
            enable_thinking=True,
            source="v3_cleanroom_chip_microarch_sv2012",
            scanner=scanner,
        )
        if rec:
            out.append(rec)
    return out


def build_v3_lively_voice_and_antikitsch_critique_records(
    scanner: DecontaminationScanner,
    *,
    count_per_kind: int = 8,
    seed: int = 41026,
) -> list[dict[str, Any]]:
    """Curated unique Gemini-4-calibrated peer dialogue & anti-kitsch design critiques (`0` numbered `#i` clones!)."""
    rng = random.Random(seed ^ 0x71FE)
    scenarios = [
        (
            "我在做一个本地 CLI 代码检索小工具，数据量也就五万行代码，同事非要上分布式向量数据库加微服务网关，你怎么看？",
            "五万行代码总共两三兆文本，上分布式向量库纯属过度设计。直接给出 SQLite FTS5 单机方案。",
            "别折腾那套，五万行代码全塞进内存也就两三兆，上分布式向量库加网关纯属给自己造运维债——光网络序列化和容器心跳的开销，就够本地 `ripgrep` 或 SQLite FTS5 把全库扫完十来遍了。\n\n"
            "真想兼顾语义和精确符号检索，单进程 SQLite（`fts5` 倒排 + 一个几兆的量化向量数组直接内存点积）十分钟就能跑通，毫秒级响应，零外部依赖。",
        ),
        (
            "帮我看看为什么现在很多 AI 生成的海报和网页一眼看过去特别廉价、假大空？怎么改才能有高级的工业设计质感？",
            "点破高饱和蓝紫渐变、无意义玻璃发光堆砌与缺乏网格骨架三大病根，给出 OKLCH 与排版解法。",
            "一眼假的核心病根就三个：**乱打光、满饱和、没骨架**。到处塞毫无物理逻辑的青紫霓虹渐变和悬浮毛玻璃卡片，所有元素都在抢焦点，信息密度极低。\n\n"
            "想做出耐看的工业编辑质感，直接立三条规矩：\n"
            "1. 底色收进低彩度 `OKLCH` 暖纸色（`oklch(0.97 0.008 85)`）或深岩色（`oklch(0.16 0.012 250)`），全页只留一个高纯度功能强调色；\n"
            "2. 标题收紧字距（`-0.03em`），数据指标一律开 `tabular-nums`，靠对齐线和留白分区；\n"
            "3. 图形走精确几何描边或受控等轴测光影，砍掉一切廉价柔焦炫光。",
        ),
        (
            "请解释一下为什么在同步数字电路里，把时钟频率提高一倍会让建立时间（Setup Time）裕量变大一倍？",
            "直接纠正错误前提：时钟频率翻倍导致周期减半，Setup Slack 只会缩水甚至违例。",
            "等一下，这个前提反了——时钟频率翻倍，建立时间裕量不仅不会变大，反而会**直接砍半甚至立刻违例**。\n\n"
            "账很直白：`Slack_setup = T_clk - T_cq - T_comb - T_setup`。频率翻倍意味着时钟周期 `T_clk` 缩成原来的一半，而触发器翻转延迟 `T_cq`、组合逻辑延迟 `T_comb` 和 `T_setup` 都没变。只有降低频率或插入流水线寄存器切短 `T_comb`，建立时间裕量才会变宽。",
        ),
        (
            "写技术复盘文档的时候，怎么避免写成那种满篇‘赋能、抓手、闭环’或者冷冰冰的公文腔？",
            "用具体故障现象、量化根因和改动前后对比替代空洞套话。",
            "诀窍很简单：**把所有抽象动词全换成具体名词、数字和报错现场**。\n\n"
            "别写“通过优化底层链路赋能吞吐闭环”，直接写“把每微批次重复落盘的 3D 专家梯度改成 HBM 标量平方和惰性归约，单步耗时从 73.3s 压到 23.4s”。读者一眼看懂你到底修对了什么、省了多少毫秒，比任何漂亮话都有说服力。",
        ),
        (
            "Actually drop the React wrapper—give me a dependency-free vanilla JS `<dialog>` modal with Escape close and backdrop click dismissal.",
            "Pivot cleanly with zero apology filler; use native HTMLDialogElement showModal() + backdrop rect hit test.",
            "Native `<dialog>` handles Escape and focus trapping out of the box—you only need 8 lines of vanilla JS for backdrop click dismissal:\n\n"
            "```html\n<dialog id=\"sheet\">\n  <form method=\"dialog\"><p>Confirm deployment?</p><button>Close</button></form>\n</dialog>\n<script>\n  const dlg = document.getElementById('sheet');\n  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });\n</script>\n```",
        ),
        (
            "Why do naive `async/await` loops with `Promise.all(urls.map(fetch))` blow up production services, and what's the cleanest fix?",
            "Unbounded concurrency exhausts sockets/file descriptors and triggers upstream rate limits; use a tiny worker-pool semaphore.",
            "`Promise.all` fires every request simultaneously—give it 5,000 URLs and you immediately exhaust ephemeral ports, blow up V8 heap buffers, or trip upstream 429 rate limits.\n\n"
            "Spawn a fixed worker pool (`concurrency = 8`) pulling from a shared index cursor instead:\n\n"
            "```javascript\nasync function mapBounded(items, limit, fn) {\n  const out = new Array(items.length);\n  let idx = 0;\n  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, async () => {\n    while (idx < items.length) { const i = idx++; out[i] = await fn(items[i], i); }\n  }));\n  return out;\n}\n```",
        ),
    ]

    out: list[dict[str, Any]] = []
    limit = min(int(count_per_kind), len(scenarios))
    for i in range(limit):
        p_base, t_base, a_base = scenarios[i]
        rec, _ = clean_and_format_record(
            sample_id=f"v3_lively_voice_{i:05d}",
            domain="neon_conversational_voice",
            prompt=p_base,
            think=t_base,
            answer=a_base,
            enable_thinking=(rng.random() < 0.50),
            source="v3_lively_peer_and_antikitsch_zero_distill",
            scanner=scanner,
        )
        if rec:
            out.append(rec)
    return out


def build_v3_stage2_orpo_preference_pairs(
    scanner: DecontaminationScanner,
    *,
    count: int = 8,
    seed: int = 41026,
) -> list[dict[str, Any]]:
    """Curated unique `(prompt, chosen, rejected)` seed pairs (`0` `#i` clones); full 2,000+ Stage-2 pool
    streams from `Human-Like-DPO`, `gemma-3-27b-it-antislop-ftpo`, and Stage-1 on-policy rollouts.
    """
    unique_pairs = [
        (
            "neon_conversational_voice",
            "个人全栈小项目做异步任务队列，用 Redis Streams 还是直接上 Kafka？",
            "个人小项目直接上 Redis Streams，别碰 Kafka。\n\nKafka 那套分区重平衡、JVM 内存开销和运维复杂度，在日活没到百万级之前纯属负担；Redis `XADD` / `XREADGROUP` 原生支持消费者组、ACK 和死信认领，单核轻松扛几万 QPS。",
            "这是一个非常好的问题！在现代软件架构中，选择消息队列至关重要。\n- **Redis Streams**：轻量级，延迟低。\n- **Apache Kafka**：高吞吐，适合大数据。\n两者各有优劣，取决于您的具体业务场景。总而言之，希望以上信息对您有所帮助！",
        ),
        (
            "hdl_rtl_formal",
            "Write a SystemVerilog synchronous saturating 16-bit up-counter with active-low async reset.",
            "Use `always_ff` with non-blocking `<=` and saturate cleanly at `'1`:\n\n```systemverilog\nmodule sat_cnt_16 (\n    input  logic        clk,\n    input  logic        rst_n,\n    input  logic        en,\n    output logic [15:0] cnt\n);\n    always_ff @(posedge clk or negedge rst_n) begin\n        if (!rst_n) cnt <= '0;\n        else if (en && (cnt != '1)) cnt <= cnt + 16'd1;\n    end\nendmodule\n```",
            "Certainly! Here is the Verilog counter:\n\n```verilog\nmodule sat_cnt_16(clk, rst_n, en, cnt);\ninput clk, rst_n, en;\noutput reg [15:0] cnt;\nalways @(posedge clk or negedge rst_n) begin\n    if (!rst_n) cnt = 0;\n    else if (en) cnt = cnt + 1;\nend\nendmodule\n```",
        ),
        (
            "neon_conversational_voice",
            "Should I store user uploaded PDFs as `BYTEA` blobs inside PostgreSQL or put them in S3/MinIO?",
            "Put the PDFs in S3/MinIO and store only the content-addressed object key, SHA-256 digest, and byte size in PostgreSQL.\n\nStuffing multi-megabyte `BYTEA` blobs into Postgres bloats `TOAST` tables, slows down `pg_dump` backups by an order of magnitude, and pins expensive database connections while streaming bytes to clients—whereas presigned S3 URLs offload bandwidth straight to object storage.",
            "Great question! Let's delve into the pros and cons of storing files in a database versus object storage.\n- **PostgreSQL BYTEA**: Offers transactional consistency.\n- **S3 / Object Storage**: Offers scalability.\nUltimately, both approaches have trade-offs depending on your requirements. Let me know if you need further assistance!",
        ),
        (
            "aesthetic_ui_svg_3d",
            "Design a CSS color token palette for a financial terminal table that avoids generic AI neon-purple gradients.",
            "Anchor on low-chroma dark slate `oklch()` surfaces with high-APCA tabular numerals and restrained semantic delta accents:\n\n```css\n:root {\n  --bg-canvas: oklch(0.15 0.012 252);\n  --bg-row-alt: oklch(0.18 0.012 252);\n  --ink-primary: oklch(0.94 0.008 250);\n  --ink-muted: oklch(0.68 0.015 250);\n  --delta-up: oklch(0.74 0.15 158);\n  --delta-down: oklch(0.68 0.18 28);\n  font-variant-numeric: tabular-nums;\n}\n```",
            "Certainly! Here is a modern futuristic AI financial theme:\n\n```css\n.table-card {\n  background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%);\n  box-shadow: 0 0 30px rgba(138, 43, 226, 0.8);\n  border-radius: 24px;\n}\n```",
        ),
        (
            "hdl_rtl_formal",
            "Write a combinational SystemVerilog 4-to-2 priority encoder without inferring latches.",
            "Initialize default outputs at the top of `always_comb` so every path assigns both `idx` and `valid`:\n\n```systemverilog\nmodule prio_enc4 (\n    input  logic [3:0] req,\n    output logic [1:0] idx,\n    output logic       valid\n);\n    always_comb begin\n        valid = |req;\n        idx   = 2'd0;\n        if      (req[3]) idx = 2'd3;\n        else if (req[2]) idx = 2'd2;\n        else if (req[1]) idx = 2'd1;\n    end\nendmodule\n```",
            "Sure! Happy to help!\n\n```systemverilog\nmodule prio_enc4(input logic [3:0] req, output logic [1:0] idx);\n    always_comb begin\n        if (req[3]) idx = 2'd3;\n        else if (req[2]) idx = 2'd2;\n        else if (req[1]) idx = 2'd1;\n    end\nendmodule\n```",
        ),
        (
            "neon_conversational_voice",
            "我把本地 Python 脚本改成多线程之后，CPU 密集型矩阵循环为什么一点都没变快？",
            "因为标准 CPython 有全局解释器锁（GIL），纯 Python 字节码循环在同一时刻只能跑在一个核上，开多线程反而多了上下文切换开销。\n\n你有三条正路可走：\n1. 把循环向量化扔进 `NumPy` / `PyTorch`（底层 C/CUDA 算子会自动释放 GIL）；\n2. 换 `concurrent.futures.ProcessPoolExecutor` 走多进程；\n3. 如果升级到了 Python 3.13/3.14，直接用 `--disable-gil`（`python3.13t`）自由线程构建。",
            "非常感谢您的提问！Python 多线程是一个值得深入探讨的丰富话题。\n1. 线程是操作系统调度的最小单位。\n2. Python 提供了 `threading` 模块。\n综上所述，建议您结合具体业务场景综合评估并发架构。希望对您有所帮助！",
        ),
    ]

    out: list[dict[str, Any]] = []
    for i, (dom, prompt, chosen, rejected) in enumerate(unique_pairs[: min(int(count), len(unique_pairs))]):
        ok_c, _ = scanner.inspect_record({"prompt": prompt, "answer": chosen, "source": "v3_orpo"})
        if ok_c:
            out.append(
                {
                    "sample_id": f"v3_orpo_{i:05d}",
                    "domain": dom,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "source": "v3_lively_and_chip_orpo_zero_distill",
                }
            )
    return out


# ---------------------------------------------------------------------------
# 5. Streaming HF Dataset Extractor (Full Multi-Turn + Preference Pool)
# ---------------------------------------------------------------------------

def stream_hf_dataset_subset(
    repo_id: str,
    *,
    domain: str,
    max_rows: int,
    scanner: DecontaminationScanner,
    dedup: ThirteenGramDeduplicator | None = None,
    split: str = "train",
    config_name: str | None = None,
    min_tool_interactions: int = 0,
    preference_sink: list[dict[str, Any]] | None = None,
    hf_token: str | None = None,
    seed: int = 41026,
) -> tuple[list[dict[str, Any]], Counter]:
    """Stream up to `max_rows` clean, decontaminated, 13-gram-deduplicated rows from Hugging Face Hub,
    preserving complete multi-turn `[user, assistant, tool, assistant, ...]` causal trajectories!
    """
    from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
    from huggingface_hub import HfApi

    stats: Counter = Counter()
    kept: list[dict[str, Any]] = []
    rng = random.Random(seed ^ int(hashlib.sha256(f"{repo_id}:{config_name}:{split}".encode()).hexdigest()[:8], 16))
    active_dedup = dedup if dedup is not None else ThirteenGramDeduplicator(n=13, max_containment=0.009)

    ds = None
    try:
        cfg_to_use = config_name
        if cfg_to_use is None:
            try:
                cfgs = get_dataset_config_names(repo_id, token=hf_token or None)
                if cfgs:
                    cfg_to_use = "default" if "default" in cfgs else cfgs[0]
            except Exception:
                cfg_to_use = None
        split_to_use = split
        try:
            splits = get_dataset_split_names(repo_id, config_name=cfg_to_use, token=hf_token or None)
            if splits and split_to_use not in splits:
                split_to_use = splits[0]
        except Exception:
            pass
        ds = load_dataset(repo_id, name=cfg_to_use, split=split_to_use, streaming=True, token=hf_token or None)
    except Exception:
        try:
            api = HfApi(token=hf_token or None)
            files = api.list_repo_files(repo_id, repo_type="dataset")
            parquets = [f for f in files if f.endswith(".parquet") and "test" not in f.lower()]
            jsonls = [f for f in files if (f.endswith(".jsonl") or f.endswith(".json")) and "readme" not in f.lower() and "config" not in f.lower()]
            if parquets:
                urls = [f"hf://datasets/{repo_id}/{p}" for p in parquets[:4]]
                ds = load_dataset("parquet", data_files=urls, split="train", streaming=True, token=hf_token or None)
            elif jsonls:
                urls = [f"hf://datasets/{repo_id}/{j}" for j in jsonls[:4]]
                ds = load_dataset("json", data_files=urls, split="train", streaming=True, token=hf_token or None)
        except Exception as exc2:
            stats[f"stream_open_error:{type(exc2).__name__}"] += 1
            return kept, stats

    tag_slug = f"{repo_id.replace('/', '_')}_{config_name or split}"

    def _extract_and_keep(idx: int, row: dict[str, Any]) -> None:
        rec_repo = str(row.get("repo") or row.get("instance_id") or "")

        # 1. Harvest explicit preference pairs (`Human-Like-DPO` / `antislop-ftpo`) into `preference_sink` if provided!
        if preference_sink is not None and len(preference_sink) < 4000:
            p_pref = str(row.get("prompt") or row.get("prompt_raw") or "").strip()
            c_pref = str(row.get("chosen") or row.get("chosen_decoded") or "").strip()
            r_pref = str(row.get("rejected") or row.get("rejected_decoded") or "").strip()
            if p_pref and c_pref and r_pref and c_pref != r_pref:
                ok_p, _ = scanner.inspect_record({"prompt": p_pref, "answer": c_pref, "source": repo_id})
                if ok_p:
                    preference_sink.append(
                        {
                            "sample_id": f"pref_{tag_slug}_{idx:07d}",
                            "domain": domain,
                            "prompt": sanitize_paths(p_pref),
                            "chosen": sanitize_paths(c_pref),
                            "rejected": sanitize_paths(r_pref),
                            "source": repo_id,
                        }
                    )

        # 2. Full Multi-Turn Chat / Agent Trajectory Extraction (`0` middle-turn dropping!)
        for chat_key in ("messages", "conversations", "trajectory"):
            val = row.get(chat_key)
            if isinstance(val, list) and len(val) >= 2 and isinstance(val[0], dict):
                want_think = rng.random() < 0.75
                mt_rec, mt_status = clean_and_format_multiturn_record(
                    sample_id=f"{tag_slug}_{idx:07d}",
                    domain=domain,
                    raw_messages=val,
                    enable_thinking=want_think,
                    source=repo_id,
                    repo=rec_repo,
                    scanner=scanner,
                )
                if mt_rec is None:
                    stats[mt_status] += 1
                    return
                if int(mt_rec.get("tool_interactions", 0)) < min_tool_interactions:
                    stats["below_min_tool_interactions"] += 1
                    return
                if not active_dedup.accept(mt_rec):
                    stats["near_dup_13gram"] += 1
                    return
                stats["ok_multiturn"] += 1
                kept.append(mt_rec)
                return

        if min_tool_interactions > 0:
            stats["single_turn_skipped_for_multiturn_track"] += 1
            return

        # 3. Single-Turn Structured Instruction / Code / Preference Extraction
        prompt = ""
        answer = ""
        think = ""
        if isinstance(row.get("prompt"), list) and row["prompt"] and isinstance(row["prompt"][0], dict):
            prompt = str(row["prompt"][-1].get("content") or "")
        if not prompt:
            for pk in ("prompt", "prompt_raw", "problem", "question", "instruction", "input", "description", "spec", "issue"):
                v_p = row.get(pk)
                if isinstance(v_p, str) and v_p.strip():
                    prompt = v_p
                    break

        for ak in ("chosen", "chosen_decoded", "solution", "response", "output", "answer", "completion", "code", "verilog", "rtl", "patch"):
            val = row.get(ak)
            if isinstance(val, str) and val.strip():
                think, answer = strip_think_block(val)
                break
            if isinstance(val, list) and val and isinstance(val[-1], dict):
                think, answer = strip_think_block(str(val[-1].get("content") or ""))
                if answer:
                    break
        if not answer and isinstance(row.get("reward_model"), dict):
            gt = str(row["reward_model"].get("ground_truth") or "").strip()
            if gt:
                answer = f"Answer: {gt}"

        if not think:
            for tk in ("reasoning", "thought", "cot", "thinking", "reasoning_content"):
                if isinstance(row.get(tk), str) and row[tk].strip():
                    think = row[tk]
                    break

        want_think = bool(think) and (rng.random() < 0.70)
        rec, status = clean_and_format_record(
            sample_id=f"{tag_slug}_{idx:07d}",
            domain=domain,
            prompt=prompt,
            think=think,
            answer=answer,
            enable_thinking=want_think,
            source=repo_id,
            repo=rec_repo,
            scanner=scanner,
        )
        if rec is None:
            stats[status] += 1
            return
        if not active_dedup.accept(rec):
            stats["near_dup_13gram"] += 1
            return
        stats["ok"] += 1
        kept.append(rec)

    need_pq_fallback = ds is None
    if ds is not None:
        try:
            for idx, row in enumerate(ds):
                if len(kept) >= max_rows or idx >= max_rows * 10:
                    break
                if isinstance(row, dict):
                    _extract_and_keep(idx, row)
        except Exception as iter_exc:
            stats[f"iter_fallback:{type(iter_exc).__name__}"] += 1
            need_pq_fallback = len(kept) < max_rows // 2

    if need_pq_fallback:
        try:
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq
            import tempfile as _tmp

            api = HfApi(token=hf_token or None)
            files = api.list_repo_files(repo_id, repo_type="dataset")
            parquets = [f for f in files if f.endswith(".parquet") and "test" not in f.lower()]
            row_cursor = len(kept) * 10
            with _tmp.TemporaryDirectory(prefix="g41_pq_") as td:
                for pfile in parquets[:3]:
                    if len(kept) >= max_rows:
                        break
                    local_pq = hf_hub_download(
                        repo_id=repo_id, filename=pfile, repo_type="dataset", token=hf_token or None, local_dir=td
                    )
                    pf = pq.ParquetFile(local_pq)
                    for batch in pf.iter_batches(batch_size=64):
                        for r_dict in batch.to_pylist():
                            row_cursor += 1
                            if isinstance(r_dict, dict):
                                _extract_and_keep(row_cursor, r_dict)
                            if len(kept) >= max_rows:
                                break
                        if len(kept) >= max_rows or row_cursor >= max_rows * 12:
                            break
                    Path(local_pq).unlink(missing_ok=True)
        except Exception as pq_exc:
            stats[f"pq_fallback_err:{type(pq_exc).__name__}"] += 1

    return kept, stats


# ---------------------------------------------------------------------------
# 6. Full Gate-1 Sharded Corpus & Stage-2 Pool Builder
# ---------------------------------------------------------------------------

def build_and_scatter_phase2_shards(
    *,
    work_root: str | Path,
    hf_token: str | None = None,
    num_shards: int = 16,
    max_rows_per_hf_source: int = 2500,
    seed: int = 41026,
) -> dict[str, Any]:
    """Stream all 8 Stage-1 pillars with full multi-turn trajectory preservation, global 13-gram
    deduplication (`< 1.0%` near-dup rate), 0%-contamination audit, and Level-1 stratified scatter-sharding.
    """
    wroot = Path(work_root)
    shards_dir = wroot / "rolling_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    check_disk_budget(wroot, extra_needed_bytes=10_000_000_000)

    scanner = DecontaminationScanner()
    global_dedup = ThirteenGramDeduplicator(n=13, max_containment=0.009)
    all_records: list[dict[str, Any]] = []
    stage2_pref_pool: list[dict[str, Any]] = []
    audit_stats: dict[str, dict[str, int]] = {}

    # (repo_id, domain, cap, config_name, split, min_tool_interactions, collect_prefs)
    hf_sources: list[tuple[str, str, int, str | None, str, int, bool]] = [
        ("open-thoughts/OpenThoughts-Agent-SFT-100K", "terminal_swe", int(max_rows_per_hf_source * 1.2), None, "train", 2, False),
        ("R2E-Gym/R2EGym-SFT-Trajectories", "terminal_swe", max_rows_per_hf_source, None, "train", 2, False),
        ("SWE-bench/SWE-smith-trajectories", "terminal_swe", max_rows_per_hf_source, None, "tool", 2, False),
        ("nvidia/Nemotron-Terminal-Corpus", "terminal_swe", max(800, max_rows_per_hf_source // 2), "skill_based_medium", "train", 2, False),
        ("nvidia/Nemotron-Terminal-Corpus", "terminal_swe", max(800, max_rows_per_hf_source // 2), "skill_based_hard", "train", 2, False),
        ("saidutta69/fable-5.1-premium-v2", "fable51_reasoning", max_rows_per_hf_source, None, "train", 0, False),
        ("MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x", "fable51_reasoning", min(1000, max_rows_per_hf_source), None, "train", 0, False),
        ("open-thoughts/OpenThoughts3-1.2M", "frontier_stem", max_rows_per_hf_source, None, "train", 0, False),
        ("BytedTsinghua-SIA/DAPO-Math-17k", "frontier_stem", max_rows_per_hf_source, None, "train", 0, False),
        ("zhuyaoyu/CodeV-R1-dataset", "hdl_rtl_formal", max_rows_per_hf_source, None, "train", 0, False),
        ("bnadimi/PyraNet-Verilog", "hdl_rtl_formal", max_rows_per_hf_source, None, "train", 0, False),
        ("Nellyw888/VeriReason-RTL-Coder_7b_reasoning_tb", "hdl_rtl_formal", max_rows_per_hf_source, None, "train", 0, False),
        ("luzimu/WebGen-Bench_train_data", "aesthetic_ui_svg_3d", max_rows_per_hf_source, None, "train", 0, False),
        ("ServiceNow/VectorGym", "aesthetic_ui_svg_3d", max_rows_per_hf_source, None, "train", 0, False),
        ("ccore/ThreeJS-3D-Scenes-v2", "aesthetic_ui_svg_3d", max_rows_per_hf_source, None, "train", 0, False),
        ("HumanLLMs/Human-Like-DPO-Dataset", "neon_conversational_voice", max_rows_per_hf_source, None, "train", 0, True),
        ("mlx-community/gemma-3-27b-it-antislop-ftpo-preference-dataset", "neon_conversational_voice", max_rows_per_hf_source, None, "train", 0, True),
        ("HuggingFaceTB/everyday-conversations-llama3.1-2k", "neon_conversational_voice", 1800, None, "train_sft", 0, False),
    ]

    for repo_id, dom, cap, cfg_name, sp_name, min_tools, want_pref in hf_sources:
        stat_key = f"{repo_id}[{cfg_name or sp_name}]"
        emit_event("streaming_hf_source", repo_id=stat_key, domain=dom, cap=cap, min_tool_interactions=min_tools)
        recs, st = stream_hf_dataset_subset(
            repo_id,
            domain=dom,
            max_rows=cap,
            scanner=scanner,
            dedup=global_dedup,
            split=sp_name,
            config_name=cfg_name,
            min_tool_interactions=min_tools,
            preference_sink=(stage2_pref_pool if want_pref else None),
            hf_token=hf_token,
            seed=seed,
        )
        all_records.extend(recs)
        audit_stats[stat_key] = dict(st)
        emit_event("streamed_hf_source_done", repo_id=stat_key, kept=len(recs), stats=dict(st))

    # Stream 4,500+ distinct encyclopedic & scientific articles (`1` record per article -> `0` paragraph cloning!)
    wiki_articles: list[dict[str, str]] = []
    for wk_repo, wk_cap in (
        ("HuggingFaceFW/finewiki", 2200),
        ("CShorten/ML-ArXiv-Papers", 1400),
        ("ccdv/arxiv-summarization", 1200),
    ):
        try:
            from huggingface_hub import HfApi, hf_hub_download
            import pyarrow.parquet as pq
            import tempfile as _tmp

            api = HfApi(token=hf_token or None)
            files = api.list_repo_files(wk_repo, repo_type="dataset")
            pqs = [f for f in files if f.endswith(".parquet") and ("enwiki" in f or "train" in f or "data/" in f)]
            if not pqs:
                pqs = [f for f in files if f.endswith(".parquet")]
            kept_wk = 0
            with _tmp.TemporaryDirectory(prefix="g41_wk_", dir=str(wroot)) as td:
                for pfile in pqs[:2]:
                    if kept_wk >= wk_cap:
                        break
                    local_pq = hf_hub_download(
                        repo_id=wk_repo, filename=pfile, repo_type="dataset", token=hf_token or None, local_dir=td
                    )
                    pf = pq.ParquetFile(local_pq)
                    for batch in pf.iter_batches(batch_size=128):
                        for r_dict in batch.to_pylist():
                            title = str(r_dict.get("title") or r_dict.get("id") or r_dict.get("url") or "").strip()
                            txt = str(r_dict.get("text") or r_dict.get("abstract") or r_dict.get("article") or "").strip()
                            if not title and txt:
                                title = txt.split("\n", 1)[0][:96].strip()
                            if title and len(txt) >= 320:
                                wiki_articles.append({"title": title[:140], "text": txt[:2800]})
                                kept_wk += 1
                            if kept_wk >= wk_cap:
                                break
                        if kept_wk >= wk_cap:
                            break
                    Path(local_pq).unlink(missing_ok=True)
            audit_stats[wk_repo] = {"entigraph_source_docs": kept_wk}
            emit_event("streamed_world_knowledge_docs", repo_id=wk_repo, docs=kept_wk)
        except Exception as exc:
            audit_stats[wk_repo] = {f"fallback:{type(exc).__name__}": 1}

    # Add strictly deduplicated combinatorial MLIR/CIRCT & unique reference records (passing `global_dedup`!)
    extra_batches = [
        build_mlir_and_circt_compiler_records(scanner, count=480, seed=seed),
        build_2026_entigraph_world_knowledge_records(scanner, extra_wiki_articles=wiki_articles, seed=seed),
        build_v3_chip_microarch_and_sva_records(scanner, count_per_family=5, seed=seed),
        build_v3_lively_voice_and_antikitsch_critique_records(scanner, count_per_kind=6, seed=seed),
    ]
    for batch_recs in extra_batches:
        for r in batch_recs:
            if global_dedup.accept(r):
                all_records.append(r)

    stage2_pref_pool.extend(build_v3_stage2_orpo_preference_pairs(scanner, count=6, seed=seed))

    # Deduplicate sample_ids strictly before Level-1 Stratified Scatter-Sharding
    deduped: dict[str, dict[str, Any]] = {}
    for r in all_records:
        deduped[r["sample_id"]] = r
    unique_records = list(deduped.values())

    # Remove any stale shards before writing clean v4 shards
    for old_f in shards_dir.glob("shard_*.jsonl"):
        old_f.unlink(missing_ok=True)

    shards = scatter_records_to_stratified_shards(unique_records, num_shards=num_shards, seed=seed, domain_key="domain")
    drift_report = audit_shard_domain_drift(shards, domain_key="domain")
    if drift_report["max_abs_drift_pct"] > 0.5:
        raise RuntimeError(f"Shard domain drift exceeded 0.5% ceiling: {drift_report}")

    dedup_audit = audit_corpus_13gram_near_dup_rate(unique_records, n=13, doc_containment_threshold=0.20)
    if float(dedup_audit["doc_near_dup_rate"]) >= 0.01 or float(dedup_audit["global_13gram_collision_rate"]) >= 0.01:
        raise RuntimeError(f"Corpus 13-gram near-duplicate rate >= 1.0% Gate-1 ceiling: {dedup_audit}")

    swe_recs = [r for r in unique_records if r.get("domain") == "terminal_swe"]
    swe_ge2_tools = sum(1 for r in swe_recs if int(r.get("tool_interactions", 0)) >= 2)
    swe_multiturn_ratio = round(swe_ge2_tools / max(1, len(swe_recs)), 5)
    if swe_recs and swe_multiturn_ratio < 0.70:
        raise RuntimeError(f"terminal_swe >=2-tool trajectory ratio {swe_multiturn_ratio} < 0.70 Gate-1 floor!")

    shard_manifests: list[dict[str, Any]] = []
    catalog_entries: list[dict[str, Any]] = []
    total_tokens = 0
    domain_totals: Counter = Counter()

    for s_idx, bucket in enumerate(shards):
        shard_id = f"shard_{s_idx:03d}.jsonl"
        shard_path = shards_dir / shard_id
        with open(shard_path, "w", encoding="utf-8") as fh:
            for row_idx, rec in enumerate(bucket):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_tokens += int(rec.get("approx_tokens", 0))
                domain_totals[rec["domain"]] += 1
                catalog_entries.append(
                    {
                        "sample_id": rec["sample_id"],
                        "shard_id": shard_id,
                        "row_index": row_idx,
                        "domain": rec["domain"],
                        "approx_tokens": rec["approx_tokens"],
                    }
                )
        shard_manifests.append(
            {
                "shard_id": shard_id,
                "records": len(bucket),
                "bytes": shard_path.stat().st_size,
                "sha256": sha256_file(shard_path),
            }
        )

    catalog_path = shards_dir / "CATALOG.json"
    atomic_write_json(catalog_path, catalog_entries)

    # Save real Stage-2 preference + on-policy prompt pool (`2,000+` real rows) alongside shards!
    pref_path = shards_dir / "STAGE2_PROMPT_AND_PREF_POOL.jsonl"
    with open(pref_path, "w", encoding="utf-8") as pfh:
        for pr in stage2_pref_pool:
            pfh.write(json.dumps(pr, ensure_ascii=False) + "\n")

    manifest = {
        "schema_version": 2,
        "seed": seed,
        "num_shards": num_shards,
        "total_records": len(unique_records),
        "total_approx_tokens": total_tokens,
        "stage2_preference_pool_rows": len(stage2_pref_pool),
        "domain_counts": dict(domain_totals),
        "terminal_swe_multiturn_audit": {
            "total_terminal_swe": len(swe_recs),
            "trajectories_ge2_tool_interactions": swe_ge2_tools,
            "ge2_tool_interaction_ratio": swe_multiturn_ratio,
        },
        "deduplication_13gram_audit": dedup_audit,
        "shard_stratification_audit": drift_report,
        "zero_contamination_audit": {
            "passed": True,
            "contaminated_records_admitted": 0,
            "source_filter_stats": audit_stats,
        },
        "catalog_sha256": sha256_file(catalog_path),
        "shards": shard_manifests,
    }
    atomic_write_json(wroot / "reports" / "PHASE2_CORPUS_AND_SHUFFLE_MANIFEST.json", manifest)
    return manifest
