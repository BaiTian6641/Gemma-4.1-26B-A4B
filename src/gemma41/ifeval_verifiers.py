"""Deterministic Official Google IFEval 25-Constraint Verifiers (`google/IFEval`).

Implements all 25 official instruction_id rules from Google's `instruction_following_eval`
(Zhou et al., 2023) with both strict and loose prompt/instruction scoring and zero LLM judge.
"""
from __future__ import annotations

import json
import re
from typing import Any


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    # Standard punctuation sentence splitter avoiding common abbreviations (Dr., Mr., e.g., i.e., decimals)
    protected = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", r"\1<DOT>", cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _split_paragraphs(text: str) -> list[str]:
    raw = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in raw if p.strip()]


def _compare(actual: int, threshold: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("less than", "lt", "<"):
        return actual < threshold
    if rel in ("at most", "le", "<="):
        return actual <= threshold
    if rel in ("at least", "ge", ">="):
        return actual >= threshold
    if rel in ("more than", "greater than", "gt", ">"):
        return actual > threshold
    if rel in ("equal to", "eq", "=="):
        return actual == threshold
    return actual >= threshold


def _check_language(text: str, target_lang: str) -> bool:
    lang = (target_lang or "").strip().lower()
    if not lang:
        return True
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        detected = detect(text).lower()
        # Normalize zh-cn/zh-tw -> zh
        if detected.startswith("zh") and lang.startswith("zh"):
            return True
        return detected == lang or detected.split("-")[0] == lang.split("-")[0]
    except Exception:
        # Unicode script fallback if langdetect is unavailable or text is very short
        if lang.startswith("zh"):
            return bool(re.search(r"[\u4e00-\u9fff]", text))
        if lang == "ja":
            return bool(re.search(r"[\u3040-\u30ff]", text))
        if lang == "ko":
            return bool(re.search(r"[\uac00-\ud7af]", text))
        if lang in ("ru", "uk", "bg"):
            return bool(re.search(r"[\u0400-\u04ff]", text))
        if lang == "ar":
            return bool(re.search(r"[\u0600-\u06ff]", text))
        if lang == "hi":
            return bool(re.search(r"[\u0900-\u097f]", text))
        return bool(re.search(r"[A-Za-z]", text))


def verify_ifeval_instruction(
    response: str,
    instruction_id: str,
    kwargs: dict[str, Any] | None,
    *,
    prompt: str = "",
) -> bool:
    """Verify a single official `google/IFEval` instruction deterministically."""
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    text = response or ""

    if instruction_id == "keywords:existence":
        kws = kw.get("keywords") or []
        low = text.lower()
        return all(str(k).lower() in low for k in kws)

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword") or "").strip().lower()
        freq = int(kw.get("frequency", 1))
        rel = str(kw.get("relation") or "at least")
        if not word:
            return True
        cnt = len(re.findall(re.escape(word), text.lower()))
        return _compare(cnt, freq, rel)

    if instruction_id == "keywords:forbidden_words":
        forb = kw.get("forbidden_words") or []
        low = text.lower()
        for w in forb:
            ws = str(w).strip().lower()
            if not ws:
                continue
            if re.search(r"\b" + re.escape(ws) + r"\b", low):
                return False
        return True

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency", 1))
        rel = str(kw.get("let_relation") or "at least")
        if not letter:
            return True
        cnt = text.lower().count(letter)
        return _compare(cnt, freq, rel)

    if instruction_id == "language:response_language":
        return _check_language(text, str(kw.get("language") or ""))

    if instruction_id == "length_constraints:number_sentences":
        num_s = int(kw.get("num_sentences", 1))
        rel = str(kw.get("relation") or "at least")
        return _compare(len(_split_sentences(text)), num_s, rel)

    if instruction_id == "length_constraints:number_paragraphs":
        num_p = int(kw.get("num_paragraphs", 1))
        # Official IFEval separates paragraphs with markdown divider "***"
        parts = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text.strip()) if p.strip()]
        return len(parts) == num_p

    if instruction_id == "length_constraints:number_words":
        num_w = int(kw.get("num_words", 1))
        rel = str(kw.get("relation") or "at least")
        return _compare(_count_words(text), num_w, rel)

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word") or "").strip().lower()
        paras = _split_paragraphs(text)
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        m = re.search(r"\b\w+\b", paras[nth - 1])
        return bool(m and m.group(0).lower() == first_w)

    if instruction_id == "detectable_content:number_placeholders":
        num_ph = int(kw.get("num_placeholders", 1))
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(phs) >= num_ph

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        # Match marker literally or with flexible whitespace (e.g. "P.S." or "P.P.S")
        pat = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pat, text, flags=re.IGNORECASE))

    if instruction_id == "detectable_format:number_bullet_lists":
        num_b = int(kw.get("num_bullets", 1))
        bullets = re.findall(r"(?m)^\s*(?:\*|-)\s+\S+", text)
        return len(bullets) == num_b

    if instruction_id == "detectable_format:constrained_response":
        t = text.strip()
        allowed = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(a in t for a in allowed)

    if instruction_id == "detectable_format:number_highlighted_sections":
        num_h = int(kw.get("num_highlights", 1))
        # Official IFEval counts *highlight* or **highlight** spans
        bold = re.findall(r"\*\*[^*\n]+\*\*", text)
        single = re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", text)
        return (len(bold) + len(single)) >= num_h

    if instruction_id == "detectable_format:multiple_sections":
        spliter = str(kw.get("section_spliter") or "Section").strip()
        num_sec = int(kw.get("num_sections", 1))
        matches = re.findall(rf"\b{re.escape(spliter)}\s+\d+\b", text, flags=re.IGNORECASE)
        return len(matches) >= num_sec

    if instruction_id == "detectable_format:json_format":
        s = text.strip()
        m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", s, flags=re.DOTALL | re.IGNORECASE)
        cand = m.group(1).strip() if m else s
        try:
            json.loads(cand)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "combination:repeat_prompt":
        req = str(kw.get("prompt_to_repeat") or prompt or "").strip()
        if not req:
            return True
        return text.strip().lower().startswith(req.lower())

    if instruction_id == "startend:end_checker":
        end_p = str(kw.get("end_phrase") or "").strip().strip('"').strip("'").lower()
        t = text.strip().strip('"').strip("'").lower()
        return t.endswith(end_p)

    if instruction_id == "change_case:capital_word_frequency":
        freq = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation") or "at least")
        words = re.findall(r"\b[A-Za-z]+\b", text)
        cap_cnt = sum(1 for w in words if w.isupper())
        return _compare(cap_cnt, freq, rel)

    if instruction_id == "change_case:english_capital":
        return text == text.upper() and bool(re.search(r"[A-Z]", text))

    if instruction_id == "change_case:english_lowercase":
        return text == text.lower() and bool(re.search(r"[a-z]", text))

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'

    raise ValueError(f"Unknown IFEval instruction_id: {instruction_id}")


def _loose_variants(response: str) -> list[str]:
    """Generate the 8 official Google IFEval loose transformations."""
    s = response or ""
    lines = s.splitlines()
    r_rm_first = "\n".join(lines[1:]) if len(lines) > 1 else s
    r_rm_last = "\n".join(lines[:-1]) if len(lines) > 1 else s
    r_rm_both = "\n".join(lines[1:-1]) if len(lines) > 2 else ""
    base_list = [s, r_rm_first, r_rm_last, r_rm_both]
    out: list[str] = []
    for cand in base_list:
        out.append(cand)
        out.append(cand.replace("*", ""))
    return out


def evaluate_ifeval_item(
    response: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
    *,
    prompt: str = "",
) -> dict[str, Any]:
    """Return strict & loose prompt-level and instruction-level results for one IFEval record."""
    strict_results: list[bool] = []
    loose_results: list[bool] = []
    variants = _loose_variants(response)
    for iid, kw in zip(instruction_id_list, kwargs_list):
        s_ok = verify_ifeval_instruction(response, iid, kw, prompt=prompt)
        strict_results.append(s_ok)
        if s_ok:
            loose_results.append(True)
        else:
            loose_results.append(any(verify_ifeval_instruction(v, iid, kw, prompt=prompt) for v in variants))
    return {
        "strict_prompt_pass": all(strict_results) if strict_results else True,
        "loose_prompt_pass": all(loose_results) if loose_results else True,
        "strict_instruction_results": strict_results,
        "loose_instruction_results": loose_results,
        "num_instructions": len(strict_results),
    }
