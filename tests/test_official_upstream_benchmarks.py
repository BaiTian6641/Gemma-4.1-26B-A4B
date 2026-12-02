"""End-to-End Live Container & EDA Verification for Official Upstream Benchmarks (`Zero Proxy`).

Proves on `192.168.8.235` that every upstream grader strictly rejects `noop`/wrong candidates (`0.0`)
and passes official reference solutions (`1.0`):
1. Official `NVlabs/verilog-eval` v2 (`156` problems loaded; `Prob030_popcount255` wrong -> `False`, `RefModule` -> `True`).
2. Official `laude-institute/terminal-bench-2` (`fix-git` Harbor container: `noop` -> `False`, real git reflog merge -> `True`).
3. Official `princeton-nlp/SWE-bench_Verified` (`astropy__astropy-12907` `/testbed` container: noop diff -> `False`, official gold `patch` -> `True`).
"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.official_upstream_benchmarks import (
    DEFAULT_UPSTREAM_ROOT,
    grade_swebench_verified_patch_in_podman,
    load_official_swebench_verified_tasks,
    load_official_terminal_bench_2_tasks,
    load_official_verilogeval_v2_tasks,
    run_official_terminal_bench_2_episode,
    verify_official_verilogeval_v2_candidate,
)


@pytest.mark.skipif(not (DEFAULT_UPSTREAM_ROOT / "verilog-eval").is_dir(), reason="Upstream repos on workstation only")
def test_official_1_verilogeval_v2_all_156_and_sim_oracle() -> None:
    tasks = load_official_verilogeval_v2_tasks()
    assert len(tasks) == 156, f"Expected all 156 official VerilogEval v2 Spec-to-RTL tasks, got {len(tasks)}"
    p30 = next(t for t in tasks if t["id"].startswith("Prob030_popcount255"))

    bad_rtl = "```systemverilog\nmodule TopModule(input [254:0] in, output [7:0] out);\n  assign out = 8'd0;\nendmodule\n```"
    bad_res = verify_official_verilogeval_v2_candidate(p30, bad_rtl)
    assert bad_res["passed"] is False and (bad_res["mismatches"] or 0) > 0

    gold_rtl = Path(p30["ref_path"]).read_text(encoding="utf-8").replace("RefModule", "TopModule")
    good_res = verify_official_verilogeval_v2_candidate(p30, f"```systemverilog\n{gold_rtl}\n```")
    assert good_res["passed"] is True and good_res["mismatches"] == 0
    print(f"[Official-VE2 PASS] total_tasks={len(tasks)} | bad_mismatches={bad_res['mismatches']} | gold_mismatches=0")


@pytest.mark.skipif(not (DEFAULT_UPSTREAM_ROOT / "terminal-bench-2").is_dir(), reason="Upstream repos on workstation only")
def test_official_2_terminal_bench_2_harbor_container_noop_vs_solve() -> None:
    tasks = load_official_terminal_bench_2_tasks(max_items=89)
    assert len(tasks) >= 75
    fix_git = next(t for t in tasks if t["id"] == "fix-git")

    # 1. No-op immediately finishes -> MUST score 0 (`passed == False`)
    noop_res = run_official_terminal_bench_2_episode(
        fix_git,
        lambda _p: "TASK_COMPLETE",
        max_turns=2,
        prune_image_after=False,
    )
    assert noop_res["passed"] is False

    # 2. Multi-turn blind exploration (`git reflog` -> merge lost commit into `master`) -> MUST score 1 (`passed == True`)
    turn_counter = 0

    def _reflog_agent(_prompt: str) -> str:
        nonlocal turn_counter
        turn_counter += 1
        if turn_counter == 1:
            return "```bash\ngit reflog\n```"
        if turn_counter == 2:
            # Recover detached HEAD commit right before checkout master (`HEAD@{1}`) resolving conflict cleanly
            return "```bash\ngit merge --no-edit -X theirs HEAD@{1}\n```"
        return "TASK_COMPLETE"

    solve_res = run_official_terminal_bench_2_episode(
        fix_git,
        _reflog_agent,
        max_turns=4,
        prune_image_after=False,
    )
    assert solve_res["passed"] is True, f"fix-git official verifier failed: {solve_res}"
    print(f"[Official-TBench2 PASS] total_harbor_tasks={len(tasks)} | noop=False | reflog_multiturn_solve=True")


@pytest.mark.skipif(not (DEFAULT_UPSTREAM_ROOT / "terminal-bench-2").is_dir(), reason="Upstream repos on workstation only")
def test_official_3_swebench_verified_epoch_container_noop_vs_gold() -> None:
    from datasets import load_dataset
    import json as _json

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test", streaming=True)
    row = dict(next(iter(ds)))
    row["FAIL_TO_PASS_LIST"] = _json.loads(row["FAIL_TO_PASS"])
    row["PASS_TO_PASS_LIST"] = _json.loads(row["PASS_TO_PASS"])
    assert row["instance_id"] == "astropy__astropy-12907"

    # 1. Valid diff header noop on `/testbed/setup.py` MUST fail `FAIL_TO_PASS`!
    noop_diff = "--- a/setup.py\n+++ b/setup.py\n@@ -1,1 +1,2 @@\n+# noop comment\n #!/usr/bin/env python\n"
    bad = grade_swebench_verified_patch_in_podman(row, noop_diff)
    assert bad["passed"] is False

    # 2. Official gold `row['patch']` MUST pass `FAIL_TO_PASS` + `PASS_TO_PASS`!
    good = grade_swebench_verified_patch_in_podman(row, row["patch"])
    assert good["passed"] is True, f"Gold patch failed in /testbed: {good}"
    print(f"[Official-SWEBench PASS] instance={row['instance_id']} | noop_diff=False | gold_patch=True")
