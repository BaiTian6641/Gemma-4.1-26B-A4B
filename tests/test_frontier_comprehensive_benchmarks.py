"""Unit tests for Comprehensive Frontier Benchmark Harnesses (IFEval 25-rule, GPQA/AIME extractors, LiveCodeBench sandbox, TB4.1 reward parser)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.ifeval_verifiers import evaluate_ifeval_item, verify_ifeval_instruction


def _load_script(name: str):
    p = REPO_ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(p.stem, p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ifeval_all_25_rules_deterministic() -> None:
    assert verify_ifeval_instruction("Hello silicon world", "keywords:existence", {"keywords": ["silicon", "world"]})
    assert not verify_ifeval_instruction("Hello world", "keywords:existence", {"keywords": ["silicon"]})
    assert verify_ifeval_instruction("chip chip chip", "keywords:frequency", {"keyword": "chip", "frequency": 3, "relation": "at least"})
    assert verify_ifeval_instruction("clean text", "keywords:forbidden_words", {"forbidden_words": ["banned"]})
    assert not verify_ifeval_instruction("has banned word", "keywords:forbidden_words", {"forbidden_words": ["banned"]})
    assert verify_ifeval_instruction("banana", "keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "at least"})
    assert verify_ifeval_instruction("This is an English sentence.", "language:response_language", {"language": "en"})
    assert verify_ifeval_instruction("One. Two. Three.", "length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"})
    assert verify_ifeval_instruction("Para 1\n***\nPara 2", "length_constraints:number_paragraphs", {"num_paragraphs": 2})
    assert verify_ifeval_instruction("a b c d e", "length_constraints:number_words", {"num_words": 5, "relation": "at least"})
    assert verify_ifeval_instruction("First para.\n\nSecond starts here.", "length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"})
    assert verify_ifeval_instruction("Dear [name], meet at [place].", "detectable_content:number_placeholders", {"num_placeholders": 2})
    assert verify_ifeval_instruction("Done.\nP.S. Check timing.", "detectable_content:postscript", {"postscript_marker": "P.S."})
    assert verify_ifeval_instruction("* one\n* two", "detectable_format:number_bullet_lists", {"num_bullets": 2})
    assert verify_ifeval_instruction("My answer is yes.", "detectable_format:constrained_response", {})
    assert verify_ifeval_instruction("See *alpha* and **beta**.", "detectable_format:number_highlighted_sections", {"num_highlights": 2})
    assert verify_ifeval_instruction("Section 1\nHi\nSection 2\nBye", "detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2})
    assert verify_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {})
    assert not verify_ifeval_instruction("not json", "detectable_format:json_format", {})
    assert verify_ifeval_instruction("<<My Title>>\nBody", "detectable_format:title", {})
    assert verify_ifeval_instruction("Resp A\n******\nResp B", "combination:two_responses", {})
    assert verify_ifeval_instruction("Repeat this exact line. Sure!", "combination:repeat_prompt", {"prompt_to_repeat": "Repeat this exact line."})
    assert verify_ifeval_instruction("Done and all clear.", "startend:end_checker", {"end_phrase": "all clear."})
    assert verify_ifeval_instruction("THIS IS GOOD today", "change_case:capital_word_frequency", {"capital_frequency": 3, "capital_relation": "at least"})
    assert verify_ifeval_instruction("ALL CAPS ONLY!", "change_case:english_capital", {})
    assert verify_ifeval_instruction("all lowercase only.", "change_case:english_lowercase", {})
    assert verify_ifeval_instruction("no commas here at all", "punctuation:no_comma", {})
    assert not verify_ifeval_instruction("has, comma", "punctuation:no_comma", {})
    assert verify_ifeval_instruction('"quoted text"', "startend:quotation", {})

    ev = evaluate_ifeval_item(
        "Intro line\n<<Clean Title>>\nhello world",
        ["detectable_format:title", "punctuation:no_comma"],
        [{}, {}],
    )
    assert ev["strict_prompt_pass"] and ev["loose_prompt_pass"]


def test_frontier_extractors_and_lcb_sandbox() -> None:
    fc = _load_script("eval_qwen4_frontier_comprehensive.py")
    assert fc.extract_mcq_letter("Reasoning...\nExact Answer: C", "ABCD") == "C"
    assert fc.extract_mcq_letter("Therefore the answer is \\boxed{H}.", "ABCDEFGHIJ") == "H"
    assert fc.extract_aime_integer("We compute $277$. Thus \\boxed{042}.") == "42"
    assert fc.extract_aime_integer("Exact Answer: 277") == "277"

    # LiveCodeBench stdin verifier
    stdin_code = "a, b = map(int, input().split())\nprint(a + b)\n"
    vr_s = fc.verify_livecodebench_solution(
        stdin_code,
        [{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}, {"input": "10 20\n", "output": "30\n", "testtype": "stdin"}],
    )
    assert vr_s["passed"] is True and vr_s["tests_passed"] == 2

    # LiveCodeBench functional verifier (`class Solution`)
    func_code = "class Solution:\n    def addNums(self, a: int, b: int) -> int:\n        return a + b\n"
    vr_f = fc.verify_livecodebench_solution(
        func_code,
        [{"input": "3\n4", "output": "7", "testtype": "functional"}, {"input": "-1\n9", "output": "8", "testtype": "functional"}],
        func_name="addNums",
    )
    assert vr_f["passed"] is True and vr_f["tests_passed"] == 2


def test_tb41_reward_parser(tmp_path: Path) -> None:
    tb = _load_script("eval_terminal_bench_41_openai.py")
    (tmp_path / "reward.txt").write_text("1\n", encoding="utf-8")
    ok, rw, _ = tb._parse_reward_dir(tmp_path)
    assert ok is True and rw == 1.0

    (tmp_path / "reward.txt").unlink()
    (tmp_path / "reward.json").write_text('{"reward": 0.5}', encoding="utf-8")
    ok2, rw2, _ = tb._parse_reward_dir(tmp_path)
    assert ok2 is False and rw2 == 0.5

    norm = tb._normalize_artifacts([
        "/app/out.json",
        {"source": "/usr/local/lib/pkg", "exclude": ["./skip.py", "__pycache__"]},
    ])
    assert len(norm) == 2 and norm[0]["source"] == "/app/out.json" and norm[1]["exclude"] == ["./skip.py", "__pycache__"]

    # Verify SWE-bench Docker Hub fallback image naming (fixes matplotlib GHCR pull failures)
    cands = tb.swebench_candidate_images("matplotlib__matplotlib-25479")
    assert cands[0] == "ghcr.io/epoch-research/swe-bench.eval.x86_64.matplotlib__matplotlib-25479:latest"
    assert cands[1] == "docker.io/swebench/sweb.eval.x86_64.matplotlib_1776_matplotlib-25479:latest"

    # Verify 32K dynamic context guard preserves full 32768 budget on short histories and compacts safely on huge histories
    short_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "solve"}]
    _, cap_short = tb.prepare_context_and_max_tokens(short_msgs, max_tokens_per_turn=32768, max_model_len=98304)
    assert cap_short == 32768

    huge_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(40):
        huge_msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": "x" * 6000})
    comp_msgs, cap_huge = tb.prepare_context_and_max_tokens(huge_msgs, max_tokens_per_turn=32768, max_model_len=98304)
    assert 2048 <= cap_huge <= 32768
    assert tb._estimate_messages_tokens(comp_msgs) + cap_huge <= 98304
    assert {t["function"]["name"] for t in tb.AGENT_TOOLS} == {"run_bash", "view_file", "str_replace_edit", "finish"}
