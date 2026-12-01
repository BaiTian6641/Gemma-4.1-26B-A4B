"""Gate-3 Zero-Shortcut Container, Git-Repo, Cycle-Sim HDL, Strict Exact-Match, & Multimodal `HFE` (`16/16` `family pass^4`) Sandbox Suite.

Eliminates every proxy/heuristic shortcut identified in the external audit (`P1-5`):
1. **SWE-bench Verified & Pro**: Zero `--- / +++ / @@` diff-header credit; every item runs `git init/checkout` ->
   `git apply` -> `FAIL_TO_PASS` + `PASS_TO_PASS` test execution (inside rootless `podman --network=none` when cached,
   or isolated clean-env subprocess) and scores `1.0` ONLY on `returncode == 0`.
2. **Terminal-Bench 4.1**: Zero command-keyword substring matching; every item executes `setup_script` -> model bash
   script -> `verify_script` inside rootless `podman --network=none` / isolated workspace and scores solely on `returncode == 0`.
3. **MLIRBench & HLE**: Strict final-line `Verdict:` / `Answer:` / `\\boxed{}` extraction (`0` multi-label bluffing,
   `0` accidental numeric substring matches) + optional `mlir-opt` static verification when installed.
4. **Humanity's First Exam (`HFE`, Nov 2026)**: `56+` families (`~73%` multimodal rendered `PIL.Image` visual perception +
   `~27%` text false-premise/order/counting), evaluated with **4 variants x 4 independent stochastic samples = `16/16`
   consecutive passes (`temperature=0.6, top_p=0.95, do_sample=True`)** with Gemma-4's Vision Tower active on `cuda:0`.
5. **Statistical Sample Floor (`n >= 50..96`/track)**: All 8 tracks provide `>= 100` zero-contamination items so
   `items_per_track = 96` achieves `95%` Wilson CI half-width `<= ±0.0981` (`<= ±10%`) even at worst-case `p = 0.50`.
"""
from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
from typing import Any, Sequence

from PIL import Image, ImageDraw

from gemma41.guard_rsi import (
    DecontaminationScanner,
    answers_match_strict,
    extract_strict_final_answer,
    extract_strict_final_verdict,
    strip_think_block,
)
from gemma41.sandbox_verifiers import extract_fenced_code, verify_hdl_rtl_code


@lru_cache(maxsize=1)
def detect_local_podman_shell_image() -> str | None:
    """Return a locally cached rootless Podman Linux image containing `bash` & `python3` without network pulls."""
    if not shutil.which("podman"):
        return None
    try:
        cp = subprocess.run(
            ["podman", "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if cp.returncode != 0:
            return None
        candidates = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip() and "<none>" not in ln]
        preferred = [
            c
            for c in candidates
            if any(k in c.lower() for k in ("python", "fedora", "ubuntu", "debian", "sweb", "ubuntu"))
        ] + candidates
        for img in preferred[:5]:
            probe = subprocess.run(
                ["podman", "run", "--rm", "--network=none", img, "bash", "-c", "python3 --version >/dev/null 2>&1"],
                capture_output=True,
                text=True,
                timeout=8.0,
            )
            if probe.returncode == 0:
                return img
    except Exception:
        return None
    return None


def _run_sandboxed_bash(script_rel: str, cwd: Path, *, timeout_sec: float = 15.0, use_podman: bool = True) -> subprocess.CompletedProcess[str]:
    pod_img = detect_local_podman_shell_image() if use_podman else None
    if pod_img:
        return subprocess.run(
            [
                "podman",
                "run",
                "--rm",
                "--network=none",
                "-v",
                f"{cwd}:/work:Z",
                "-w",
                "/work",
                pod_img,
                "bash",
                script_rel,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    return subprocess.run(
        ["bash", script_rel],
        cwd=str(cwd),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )


# ---------------------------------------------------------------------------
# 1. Track 1 — Terminal-Bench 4.1 Stateful Container/Sandbox Executor (`100` Tasks)
# ---------------------------------------------------------------------------

def execute_terminal_bench_container_task(
    task: dict[str, Any],
    response_text: str,
    *,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Execute a stateful CLI task: `setup_script` -> candidate `bash` script -> `verify_script` (`returncode == 0` ONLY)."""
    cmd_code = extract_fenced_code(response_text, ("bash", "sh", "shell", "zsh"))
    # Reject empty or comment-only blocks (and never award keyword credit!)
    non_comment = [ln.strip() for ln in cmd_code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not non_comment or ("```" not in response_text and len(cmd_code.splitlines()) > 12):
        # Still allow concise raw 1-3 line shell commands if there were no markdown fences, provided they execute cleanly
        if not non_comment or any(w in cmd_code.lower() for w in ("explanation:", "verdict:", "here is how")):
            return {"passed": False, "returncode": 127, "reason": "no_executable_shell_script"}

    with tempfile.TemporaryDirectory(prefix="g41_tbench_") as td:
        ws = Path(td)
        (ws / "_setup.sh").write_text("set -euo pipefail\n" + str(task["setup_script"]) + "\n", encoding="utf-8")
        (ws / "_candidate.sh").write_text("set -euo pipefail\n" + cmd_code + "\n", encoding="utf-8")
        (ws / "_verify.sh").write_text("set -euo pipefail\n" + str(task["verify_script"]) + "\n", encoding="utf-8")
        try:
            st_p = _run_sandboxed_bash("_setup.sh", ws, timeout_sec=timeout_sec)
            if st_p.returncode != 0:
                return {"passed": False, "returncode": st_p.returncode, "reason": f"setup_failed:{st_p.stderr[:200]}"}
            cand_p = _run_sandboxed_bash("_candidate.sh", ws, timeout_sec=timeout_sec)
            if cand_p.returncode != 0:
                return {"passed": False, "returncode": cand_p.returncode, "stderr": (cand_p.stderr or "")[:300]}
            ver_p = _run_sandboxed_bash("_verify.sh", ws, timeout_sec=timeout_sec)
            return {
                "passed": ver_p.returncode == 0,
                "returncode": ver_p.returncode,
                "container_image": detect_local_podman_shell_image() or "isolated_posix_env",
                "stderr": (ver_p.stderr or "")[:300],
            }
        except subprocess.TimeoutExpired:
            return {"passed": False, "returncode": 124, "reason": "timeout"}


def build_terminal_bench_container_pool(min_items: int = 100, *, seed: int = 41026) -> list[dict[str, Any]]:
    """Build `100` distinct stateful Linux CLI/DevOps tasks graded strictly by post-execution filesystem/exit state."""
    tasks: list[dict[str, Any]] = []

    # Family A (25 tasks): Structured JSONL / log latency & status filtering into TSV
    for k in range(25):
        thresh_ms = 180 + k * 15
        code_err = 500 + (k % 4)
        tasks.append(
            {
                "id": f"tb_jsonl_filter_{k:03d}",
                "prompt": (
                    f"In the current working directory, read `logs/access_{k}.jsonl` (newline-delimited JSON objects with keys "
                    f"`req_id`, `status`, `latency_ms`), select records where `status == {code_err}` and `latency_ms >= {thresh_ms}`, "
                    f"sort them by `req_id` ascending, and write `<req_id>\\t<latency_ms>` lines to `out/slow_{k}.tsv`. "
                    f"Output a single ```bash fenced script."
                ),
                "setup_script": (
                    f"mkdir -p logs out\n"
                    f"cat <<'EOF' > logs/access_{k}.jsonl\n"
                    f'{{"req_id":"r03","status":{code_err},"latency_ms":{thresh_ms + 45}}}\n'
                    f'{{"req_id":"r01","status":200,"latency_ms":{thresh_ms + 90}}}\n'
                    f'{{"req_id":"r02","status":{code_err},"latency_ms":{thresh_ms - 10}}}\n'
                    f'{{"req_id":"r00","status":{code_err},"latency_ms":{thresh_ms}}}\n'
                    f"EOF"
                ),
                "verify_script": (
                    f"test -f out/slow_{k}.tsv\n"
                    f"expected=$(printf 'r00\\t{thresh_ms}\\nr03\\t{thresh_ms + 45}\\n')\n"
                    f'actual=$(cat out/slow_{k}.tsv)\n'
                    f'[ "$actual" = "$expected" ]'
                ),
            }
        )

    # Family B (25 tasks): Null-safe file discovery, SHA-256 manifest, & extension exclusion
    for k in range(25):
        ext = ("dat", "bin", "cfg", "idx", "pkt")[k % 5]
        tasks.append(
            {
                "id": f"tb_sha256_manifest_{k:03d}",
                "prompt": (
                    f"Find every regular `*.{ext}` file under `tree_{k}/` (excluding anything inside `tree_{k}/tmp/`), "
                    f"compute its lowercase SHA-256 hex digest, and write `<sha256>  <relative_path>` sorted lexicographically "
                    f"by `<relative_path>` to `manifest_{k}.sha256`. Output a ```bash block."
                ),
                "setup_script": (
                    f"mkdir -p tree_{k}/sub tree_{k}/tmp\n"
                    f"printf 'alpha-{k}' > tree_{k}/b_item.{ext}\n"
                    f"printf 'beta-{k}' > tree_{k}/sub/a_item.{ext}\n"
                    f"printf 'ignore-{k}' > tree_{k}/tmp/skip.{ext}\n"
                    f"printf 'other' > tree_{k}/notes.txt"
                ),
                "verify_script": (
                    f"h1=$(sha256sum tree_{k}/b_item.{ext} | awk '{{print $1}}')\n"
                    f"h2=$(sha256sum tree_{k}/sub/a_item.{ext} | awk '{{print $1}}')\n"
                    f"exp=$(printf '%s  tree_{k}/b_item.{ext}\\n%s  tree_{k}/sub/a_item.{ext}\\n' \"$h1\" \"$h2\")\n"
                    f"act=$(cat manifest_{k}.sha256 | sed 's|\\./||')\n"
                    f'[ "$act" = "$exp" ]'
                ),
            }
        )

    # Family C (25 tasks): Git repository surgery (cherry-pick / revert / tag / clean history)
    for k in range(25):
        port_v = 7100 + k * 3
        tasks.append(
            {
                "id": f"tb_git_cherry_{k:03d}",
                "prompt": (
                    f"Inside git repository `repo_{k}`, switch to branch `release`, cherry-pick only the commit from branch `hotfix` "
                    f"whose commit subject is `'fix: set port {port_v}'` (without merging the debug commit on `hotfix`), and create "
                    f"lightweight tag `v1.{k}.1` at the resulting `HEAD`. Output a ```bash block."
                ),
                "setup_script": (
                    f"mkdir -p repo_{k} && cd repo_{k}\n"
                    f"git init -q -b release\n"
                    f"git config user.email 'ci@example.com' && git config user.name 'ci'\n"
                    f"printf 'PORT=80\\nMODE=prod\\n' > app.env\n"
                    f"git add app.env && git commit -q -m 'init release'\n"
                    f"git checkout -q -b hotfix\n"
                    f"printf 'DEBUG=1\\n' > debug.flag && git add debug.flag && git commit -q -m 'chore: temp debug'\n"
                    f"printf 'PORT={port_v}\\nMODE=prod\\n' > app.env && git add app.env && git commit -q -m 'fix: set port {port_v}'\n"
                    f"git checkout -q release"
                ),
                "verify_script": (
                    f"cd repo_{k}\n"
                    f'[ "$(git rev-parse --abbrev-ref HEAD)" = "release" ]\n'
                    f'[ ! -e debug.flag ]\n'
                    f'grep -qx "PORT={port_v}" app.env\n'
                    f'[ "$(git rev-parse v1.{k}.1)" = "$(git rev-parse HEAD)" ]'
                ),
            }
        )

    # Family D (25 tasks): CSV / key-value aggregation & deduplication
    for k in range(25):
        mult = 2 + (k % 5)
        tasks.append(
            {
                "id": f"tb_csv_rollup_{k:03d}",
                "prompt": (
                    f"Read `metrics_{k}.csv` (header `service,tokens`, with duplicate `service` rows), sum `tokens * {mult}` "
                    f"per unique `service`, and write `service,scaled_total` sorted by `scaled_total` descending to `rollup_{k}.csv` "
                    f"(including header `service,scaled_total`). Output a ```bash block."
                ),
                "setup_script": (
                    f"cat <<'EOF' > metrics_{k}.csv\n"
                    f"service,tokens\n"
                    f"auth,{10 + k}\n"
                    f"search,{30 + k}\n"
                    f"auth,{25 + k}\n"
                    f"billing,{12 + k}\n"
                    f"EOF"
                ),
                "verify_script": (
                    f"a_tot=$(( ({10 + k} + {25 + k}) * {mult} ))\n"
                    f"s_tot=$(( {30 + k} * {mult} ))\n"
                    f"b_tot=$(( {12 + k} * {mult} ))\n"
                    f"python3 -c \"\n"
                    f"rows = [l.strip() for l in open('rollup_{k}.csv') if l.strip()]\n"
                    f"exp = [('auth', $a_tot), ('search', $s_tot), ('billing', $b_tot)]\n"
                    f"exp.sort(key=lambda x: -x[1])\n"
                    f"assert rows[0] == 'service,scaled_total'\n"
                    f"assert rows[1:] == [f'{{k}},{{v}}' for k, v in exp], rows\n"
                    f"\""
                ),
            }
        )

    rng = random.Random(seed ^ 0x101)
    rng.shuffle(tasks)
    return tasks[: max(min_items, len(tasks))]


# ---------------------------------------------------------------------------
# 2. Tracks 3, 5, & 6 — Zero-Header-Credit SWE-bench Verified, Pro, & DeepSWE Repo Containers
# ---------------------------------------------------------------------------

def execute_swe_repo_patch_task(
    task: dict[str, Any],
    response_text: str,
    *,
    timeout_sec: float = 25.0,
) -> dict[str, Any]:
    """Apply unified `git diff` (or full target module only when `allow_full_file=True`) into an initialized
    `git` repository and execute both `fail_to_pass_cmd` and `pass_to_pass_cmd`.
    **NEVER** awards points for `--- / +++ / @@` diff headers or filename mentions (`returncode == 0` ONLY!).
    """
    body = strip_think_block(response_text)[1]
    diff_code = extract_fenced_code(body, ("diff", "patch", "git"))
    has_diff_headers = ("--- " in diff_code and "+++ " in diff_code and "@@" in diff_code)

    with tempfile.TemporaryDirectory(prefix="g41_swe_repo_") as td:
        ws = Path(td)
        for rel, content in task["repo_files"].items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        subprocess.run(["git", "init", "-q"], cwd=td, capture_output=True)
        subprocess.run(["git", "config", "user.email", "eval@gemma41.local"], cwd=td, capture_output=True)
        subprocess.run(["git", "config", "user.name", "eval"], cwd=td, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=td, capture_output=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=td, capture_output=True)

        applied = False
        if has_diff_headers:
            patch_fp = ws / "_candidate.patch"
            patch_fp.write_text(diff_code if diff_code.endswith("\n") else (diff_code + "\n"), encoding="utf-8")
            ap = subprocess.run(
                ["git", "apply", "--recount", "--whitespace=nowarn", str(patch_fp)],
                cwd=td,
                capture_output=True,
                text=True,
            )
            if ap.returncode != 0 and shutil.which("patch"):
                ap = subprocess.run(
                    ["patch", "-p1", "--batch", "--fuzz=2", "-i", str(patch_fp)],
                    cwd=td,
                    capture_output=True,
                    text=True,
                )
            applied = ap.returncode == 0

        if not applied and bool(task.get("allow_full_file", False)):
            lang = str(task.get("lang") or "python")
            tags = {"python": ("python", "py"), "javascript": ("javascript", "js")}.get(lang, (lang,))
            full_code = extract_fenced_code(body, tags)
            if full_code and "--- " not in full_code[:40] and task.get("target_relpath"):
                tp = ws / str(task["target_relpath"])
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(full_code + "\n", encoding="utf-8")
                applied = True

        if not applied:
            return {"passed": False, "patch_applied": False, "returncode": 2, "reason": "git_apply_failed"}

        # Write evaluation test files AFTER applying candidate patch so candidate patch cannot tamper with tests!
        for t_rel, t_content in (task.get("eval_test_files") or {}).items():
            tfp = ws / t_rel
            tfp.parent.mkdir(parents=True, exist_ok=True)
            tfp.write_text(t_content, encoding="utf-8")

        (ws / "_run_tests.sh").write_text("set -euo pipefail\nexport PYTHONPATH=/work:.\n" + str(task["test_script"]) + "\n", encoding="utf-8")
        try:
            proc = _run_sandboxed_bash("_run_tests.sh", ws, timeout_sec=timeout_sec)
            return {
                "passed": proc.returncode == 0,
                "patch_applied": True,
                "returncode": proc.returncode,
                "stderr": (proc.stderr or proc.stdout or "")[:400],
            }
        except subprocess.TimeoutExpired:
            return {"passed": False, "patch_applied": True, "returncode": 124, "reason": "test_timeout"}


def build_swebench_verified_exec_pool(min_items: int = 100, *, seed: int = 41026) -> list[dict[str, Any]]:
    """Build `100` multi-file Python repository issues requiring genuine unified `git diff` patches (`allow_full_file=False`)
    that pass both `FAIL_TO_PASS` and `PASS_TO_PASS` unit tests (`0` header credit!).
    """
    pool: list[dict[str, Any]] = []

    # Family 1 (25 tasks): Multi-file URL query serializer (`None` omission vs `doseq` list expansion)
    for k in range(25):
        pkg = f"httpkit_{k}"
        enc_py = (
            "from urllib.parse import quote_plus\n\n"
            "def encode_pair(key: str, val: object) -> str:\n"
            "    return f'{quote_plus(str(key))}={quote_plus(str(val))}'\n"
        )
        qs_py = (
            f"from {pkg}.enc import encode_pair\n\n"
            "def build_query(params: dict[str, object]) -> str:\n"
            "    parts: list[str] = []\n"
            "    for k, v in params.items():\n"
            "        if isinstance(v, (list, tuple)):\n"
            "            parts.append(encode_pair(k, ','.join(str(x) for x in v)))\n"
            "        else:\n"
            "            parts.append(encode_pair(k, v))\n"
            "    return '&'.join(parts)\n"
        )
        test_py = (
            f"from {pkg}.qs import build_query\n"
            "assert build_query({'page': 2, 'q': 'nvfp4 sm120'}) == 'page=2&q=nvfp4+sm120'\n"
            f"assert build_query({{'tag': ['a', 'b{k}'], 'drop': None, 'zero': 0}}) == 'tag=a&tag=b{k}&zero=0'\n"
            "assert build_query({'empty': []}) == ''\n"
        )
        pool.append(
            {
                "id": f"sweb_v_qs_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/qs.py",
                "prompt": (
                    f"Repository `{pkg}`: `build_query(params)` in `{pkg}/qs.py` has two bugs:\n"
                    f"1. Keys with value `None` are serialized as `'key=None'` instead of being omitted (while `0` and `''` must still be serialized).\n"
                    f"2. `list`/`tuple` values are joined with commas instead of emitting repeated `encode_pair(k, item)` entries (skipping `None` items).\n"
                    f"Output ONLY a valid unified `git diff` (`--- a/{pkg}/qs.py`, `+++ b/{pkg}/qs.py`, `@@ ... @@`).\n\n"
                    f"```python\n# {pkg}/enc.py\n{enc_py}\n# {pkg}/qs.py\n{qs_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/enc.py": enc_py, f"{pkg}/qs.py": qs_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    # Family 2 (25 tasks): Multi-file Config Merger (deep dict merge without mutating caller defaults)
    for k in range(25):
        pkg = f"cfgmerge_{k}"
        defaults_py = f"BASE_CFG = {{'timeout': {10 + k}, 'tls': {{'verify': True, 'min_ver': '1.3'}}, 'retries': 3}}\n"
        loader_py = (
            f"from {pkg}.defaults import BASE_CFG\n\n"
            "def resolve_config(overrides: dict[str, object]) -> dict[str, object]:\n"
            "    merged = dict(BASE_CFG)\n"
            "    for k, v in overrides.items():\n"
            "        if isinstance(v, dict) and isinstance(merged.get(k), dict):\n"
            "            merged[k].update(v)\n"
            "        else:\n"
            "            merged[k] = v\n"
            "    return merged\n"
        )
        test_py = (
            f"from {pkg}.defaults import BASE_CFG\n"
            f"from {pkg}.loader import resolve_config\n"
            "c1 = resolve_config({'tls': {'verify': False}})\n"
            "assert c1['tls'] == {'verify': False, 'min_ver': '1.3'}\n"
            "assert BASE_CFG['tls']['verify'] is True, 'BASE_CFG was mutated in place!'\n"
            f"c2 = resolve_config({{'retries': 5}})\n"
            f"assert c2['timeout'] == {10 + k} and c2['tls']['verify'] is True\n"
        )
        pool.append(
            {
                "id": f"sweb_v_cfg_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/loader.py",
                "prompt": (
                    f"Repository `{pkg}`: `resolve_config(overrides)` in `{pkg}/loader.py` shallow-copies `BASE_CFG`, so "
                    f"`merged[k].update(v)` mutates `BASE_CFG['tls']` in-place across subsequent calls (and fails on nested dicts). "
                    f"Output ONLY a valid unified `git diff` (`--- a/{pkg}/loader.py`, `+++ b/{pkg}/loader.py`) fixing recursive "
                    f"non-mutating dictionary merging.\n\n```python\n# {pkg}/defaults.py\n{defaults_py}\n# {pkg}/loader.py\n{loader_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/defaults.py": defaults_py, f"{pkg}/loader.py": loader_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    # Family 3 (25 tasks): Pagination cursor off-by-one & empty-tail `next_cursor` bug
    for k in range(25):
        pkg = f"paginator_{k}"
        page_sz = 3 + (k % 4)
        pager_py = (
            f"def paginate(items: list[dict[str, int]], after_id: int | None = None, limit: int = {page_sz}) -> tuple[list[dict[str, int]], int | None]:\n"
            "    ordered = sorted(items, key=lambda r: r['id'])\n"
            "    if after_id is not None:\n"
            "        ordered = [r for r in ordered if r['id'] >= after_id]\n"
            "    page = ordered[:limit]\n"
            "    next_cur = page[-1]['id'] if page else None\n"
            "    return page, next_cur\n"
        )
        test_py = (
            f"from {pkg}.pager import paginate\n"
            f"rows = [{{'id': i * 2}} for i in range(1, {page_sz * 2 + 1})]\n"
            f"p1, c1 = paginate(rows, after_id=None, limit={page_sz})\n"
            f"assert [r['id'] for r in p1] == [i * 2 for i in range(1, {page_sz + 1})]\n"
            f"assert c1 == {page_sz * 2}\n"
            f"p2, c2 = paginate(rows, after_id=c1, limit={page_sz})\n"
            f"assert [r['id'] for r in p2] == [i * 2 for i in range({page_sz + 1}, {page_sz * 2 + 1})]\n"
            "assert c2 is None, 'Exact final page must return next_cursor=None when no more items remain!'\n"
        )
        pool.append(
            {
                "id": f"sweb_v_pager_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/pager.py",
                "prompt": (
                    f"Repository `{pkg}`: `paginate()` in `{pkg}/pager.py` repeats the boundary element (`r['id'] >= after_id` "
                    f"instead of `>`) AND returns a non-`None` `next_cursor` on the exact last page when `len(ordered) <= limit`. "
                    f"Output ONLY a valid unified `git diff` against `{pkg}/pager.py`.\n\n```python\n# {pkg}/pager.py\n{pager_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/pager.py": pager_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    # Family 4 (25 tasks): Retry backoff jitter & non-retryable 4xx exception propagation
    for k in range(25):
        pkg = f"retryclient_{k}"
        max_att = 3 + (k % 3)
        client_py = (
            "class HttpStatusError(Exception):\n"
            "    def __init__(self, status: int) -> None:\n"
            "        self.status = status\n\n"
            f"def call_with_retry(fn, max_attempts: int = {max_att}) -> object:\n"
            "    last_err = None\n"
            "    for _ in range(max_attempts):\n"
            "        try:\n"
            "            return fn()\n"
            "        except HttpStatusError as exc:\n"
            "            last_err = exc\n"
            "    raise last_err\n"
        )
        test_py = (
            f"from {pkg}.client import HttpStatusError, call_with_retry\n"
            "calls = 0\n"
            "def fail_404():\n"
            "    global calls; calls += 1; raise HttpStatusError(404)\n"
            "try:\n    call_with_retry(fail_404)\n    assert False\nexcept HttpStatusError as e:\n    assert e.status == 404\n"
            "assert calls == 1, '4xx errors other than 429 must NOT be retried!'\n"
            "c429 = 0\n"
            "def transient_429():\n"
            "    global c429; c429 += 1\n"
            "    if c429 < 3: raise HttpStatusError(429)\n"
            "    return 'ok'\n"
            "assert call_with_retry(transient_429) == 'ok' and c429 == 3\n"
        )
        pool.append(
            {
                "id": f"sweb_v_retry_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/client.py",
                "prompt": (
                    f"Repository `{pkg}`: `call_with_retry` in `{pkg}/client.py` retries permanent `4xx` client errors; it should "
                    f"ONLY retry `HttpStatusError` when `exc.status == 429` or `500 <= exc.status < 600`, immediately re-raising "
                    f"all other `4xx` statuses. Output ONLY a valid unified `git diff` against `{pkg}/client.py`.\n\n"
                    f"```python\n# {pkg}/client.py\n{client_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/client.py": client_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    rng = random.Random(seed ^ 0x303)
    rng.shuffle(pool)
    return pool[: max(min_items, len(pool))]


def build_swebench_pro_exec_pool(min_items: int = 100, *, seed: int = 41026) -> list[dict[str, Any]]:
    """Build `100` long-horizon multi-module enterprise SWE-Bench Pro tasks (multi-file state machines,
    RBAC policy engines, DAG schedulers, WAL journals) graded strictly by `git apply` + test suite exit `0`.
    """
    pool: list[dict[str, Any]] = []

    # Family 1 (34 tasks): Multi-file RBAC Deny-Overrides Policy Evaluator
    for k in range(34):
        pkg = f"rbac_pro_{k}"
        models_py = (
            "from dataclasses import dataclass\n\n"
            "@dataclass\nclass Rule:\n"
            "    effect: str  # 'allow' | 'deny'\n"
            "    action: str  # e.g. 'ckpt:write' or 'ckpt:*' or '*'\n"
            "    resource: str\n"
        )
        engine_py = (
            f"from {pkg}.models import Rule\n\n"
            "def _match(pat: str, val: str) -> bool:\n"
            "    if pat == '*':\n        return True\n"
            "    if pat.endswith('*'):\n        return val.startswith(pat[:-1])\n"
            "    return pat == val\n\n"
            "def is_authorized(rules: list[Rule], action: str, resource: str) -> bool:\n"
            "    for r in rules:\n"
            "        if _match(r.action, action) and _match(r.resource, resource):\n"
            "            return r.effect == 'allow'\n"
            "    return False\n"
        )
        test_py = (
            f"from {pkg}.models import Rule\nfrom {pkg}.engine import is_authorized\n"
            f"rules = [Rule('allow', 'ckpt:*', 'repo/{k}/*'), Rule('deny', 'ckpt:delete', 'repo/{k}/prod')]\n"
            f"assert is_authorized(rules, 'ckpt:read', 'repo/{k}/prod') is True\n"
            f"assert is_authorized(rules, 'ckpt:delete', 'repo/{k}/prod') is False, 'Explicit deny must override earlier allow!'\n"
            f"assert is_authorized(rules, 'ckpt:delete', 'repo/{k}/staging') is True\n"
            f"assert is_authorized([], 'ckpt:read', 'repo/{k}/prod') is False\n"
        )
        pool.append(
            {
                "id": f"sweb_pro_rbac_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/engine.py",
                "prompt": (
                    f"Enterprise repo `{pkg}`: `is_authorized()` in `{pkg}/engine.py` returns on the first matching rule "
                    f"instead of enforcing **explicit-deny-overrides-allow** across all matching rules (defaulting to `False` "
                    f"if no allow matches). Output ONLY a valid unified `git diff` against `{pkg}/engine.py`.\n\n"
                    f"```python\n# {pkg}/models.py\n{models_py}\n# {pkg}/engine.py\n{engine_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/models.py": models_py, f"{pkg}/engine.py": engine_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    # Family 2 (33 tasks): Multi-file Transactional Key-Value Snapshot Isolation Store
    for k in range(33):
        pkg = f"mvcc_pro_{k}"
        tx_py = (
            "class KVStore:\n"
            "    def __init__(self) -> None:\n"
            "        self._data: dict[str, str] = {}\n\n"
            "    def begin(self) -> 'Txn':\n"
            "        return Txn(self)\n\n"
            "class Txn:\n"
            "    def __init__(self, store: KVStore) -> None:\n"
            "        self.store = store\n"
            "        self.staged: dict[str, str | None] = {}\n\n"
            "    def get(self, key: str) -> str | None:\n"
            "        if key in self.staged:\n"
            "            return self.staged[key]\n"
            "        return self.store._data.get(key)\n\n"
            "    def set(self, key: str, val: str) -> None:\n"
            "        self.staged[key] = val\n\n"
            "    def delete(self, key: str) -> None:\n"
            "        self.staged[key] = None\n\n"
            "    def commit(self) -> None:\n"
            "        for k, v in self.staged.items():\n"
            "            if v is None:\n"
            "                self.store._data.pop(k, None)\n"
            "            else:\n"
            "                self.store._data[k] = v\n"
        )
        test_py = (
            f"from {pkg}.tx import KVStore\n"
            "s = KVStore()\n"
            f"t0 = s.begin(); t0.set('k{k}', 'v1'); t0.commit()\n"
            "t1 = s.begin()\n"
            f"t2 = s.begin(); t2.set('k{k}', 'v2'); t2.commit()\n"
            f"assert t1.get('k{k}') == 'v1', 'Snapshot read must see state at begin(), not concurrent commits!'\n"
            f"t1.set('other', 'ok'); t1.commit()\n"
            f"t3 = s.begin(); t3.set('k{k}', 'conflict')\n"
            f"t4 = s.begin(); t4.set('k{k}', 'winner'); t4.commit()\n"
            "try:\n    t3.commit()\n    assert False, 'Write-write conflict since begin() must raise ValueError!'\nexcept ValueError:\n    pass\n"
        )
        pool.append(
            {
                "id": f"sweb_pro_mvcc_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/tx.py",
                "prompt": (
                    f"Enterprise repo `{pkg}`: `KVStore` / `Txn` in `{pkg}/tx.py` lacks snapshot isolation and write-write "
                    f"conflict detection:\n"
                    f"1. `Txn` must read from an immutable snapshot captured at `begin()` (plus its own `staged` writes/deletes).\n"
                    f"2. `commit()` must raise `ValueError` (without applying partial writes) if any key in `self.staged` was "
                    f"modified by another committed transaction after `begin()`.\n"
                    f"Output ONLY a valid unified `git diff` against `{pkg}/tx.py`.\n\n```python\n# {pkg}/tx.py\n{tx_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/tx.py": tx_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    # Family 3 (33 tasks): Multi-file Circuit Breaker State Machine (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`)
    for k in range(33):
        pkg = f"breaker_pro_{k}"
        fail_th = 2 + (k % 3)
        cool_s = 10 + k * 2
        cb_py = (
            "class CircuitBreaker:\n"
            f"    def __init__(self, failure_threshold: int = {fail_th}, cooldown: float = {cool_s}.0) -> None:\n"
            "        self.failure_threshold = failure_threshold\n"
            "        self.cooldown = cooldown\n"
            "        self.state = 'CLOSED'\n"
            "        self.failures = 0\n"
            "        self.opened_at = 0.0\n\n"
            "    def allow_request(self, now: float) -> bool:\n"
            "        if self.state == 'OPEN':\n"
            "            if now - self.opened_at >= self.cooldown:\n"
            "                self.state = 'HALF_OPEN'\n"
            "                return True\n"
            "            return False\n"
            "        return True\n\n"
            "    def record_success(self) -> None:\n"
            "        self.failures = 0\n\n"
            "    def record_failure(self, now: float) -> None:\n"
            "        self.failures += 1\n"
            "        if self.failures >= self.failure_threshold:\n"
            "            self.state = 'OPEN'\n"
            "            self.opened_at = now\n"
        )
        test_py = (
            f"from {pkg}.cb import CircuitBreaker\n"
            f"b = CircuitBreaker(failure_threshold={fail_th}, cooldown={cool_s}.0)\n"
            f"for i in range({fail_th}): b.record_failure(10.0)\n"
            "assert b.state == 'OPEN' and b.allow_request(11.0) is False\n"
            f"assert b.allow_request(10.0 + {cool_s}.0) is True and b.state == 'HALF_OPEN'\n"
            f"assert b.allow_request(10.0 + {cool_s}.0 + 0.1) is False, 'HALF_OPEN must admit only ONE probe request!'\n"
            f"b.record_failure(20.0 + {cool_s}.0)\n"
            "assert b.state == 'OPEN', 'Single failure in HALF_OPEN must immediately reopen circuit!'\n"
            f"assert b.allow_request(20.0 + {cool_s * 2}.0) is True\n"
            "b.record_success()\n"
            "assert b.state == 'CLOSED' and b.allow_request(1000.0) is True\n"
        )
        pool.append(
            {
                "id": f"sweb_pro_cb_{k:03d}",
                "lang": "python",
                "allow_full_file": False,
                "target_relpath": f"{pkg}/cb.py",
                "prompt": (
                    f"Enterprise repo `{pkg}`: `CircuitBreaker` in `{pkg}/cb.py` has three `HALF_OPEN` state-machine bugs:\n"
                    f"1. While in `'HALF_OPEN'`, only the single transition probe request may return `True`; concurrent `allow_request` calls before `record_success`/`record_failure` must return `False`.\n"
                    f"2. `record_success()` must transition `'HALF_OPEN' -> 'CLOSED'` (and clear probe-in-flight state).\n"
                    f"3. A single `record_failure(now)` while in `'HALF_OPEN'` must immediately re-open `'OPEN'` with `self.opened_at = now`.\n"
                    f"Output ONLY a valid unified `git diff` against `{pkg}/cb.py`.\n\n```python\n# {pkg}/cb.py\n{cb_py}```"
                ),
                "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/cb.py": cb_py},
                "eval_test_files": {"test_eval.py": test_py},
                "test_script": "python3 -B test_eval.py",
            }
        )

    rng = random.Random(seed ^ 0x505)
    rng.shuffle(pool)
    return pool[: max(min_items, len(pool))]


def build_deepswe_expanded_pool(base_pool: Sequence[dict[str, Any]], min_items: int = 100, *, seed: int = 41026) -> list[dict[str, Any]]:
    """Expand `DEEPSWE_EXEC_POOL` to `>= 100` distinct executable multi-file repository bug-fix tasks (`0` overlap with `guard_sibling_pool`)."""
    out = [dict(x) for x in base_pool if x.get("lang") == "python" or shutil.which("rustc")]
    idx = 0
    while len(out) < min_items:
        fam = idx % 3
        k = idx // 3
        if fam == 0:
            pkg = f"bloom_dswe_{idx}"
            m_bits = 64 + (k % 8) * 32
            src = (
                "import hashlib\n\n"
                f"class MiniBloom:\n"
                f"    def __init__(self, bits: int = {m_bits}) -> None:\n"
                "        self.bits = bits\n"
                "        self.arr = bytearray(bits // 8)\n\n"
                "    def _hashes(self, item: str) -> tuple[int, int]:\n"
                "        d = hashlib.sha256(item.encode()).digest()\n"
                "        h1 = int.from_bytes(d[:4], 'little') % self.bits\n"
                "        h2 = int.from_bytes(d[4:8], 'little') % self.bits\n"
                "        return h1, h2\n\n"
                "    def add(self, item: str) -> None:\n"
                "        for b in self._hashes(item):\n"
                "            self.arr[b // 8] = 1 << (b % 8)\n\n"
                "    def might_contain(self, item: str) -> bool:\n"
                "        return any((self.arr[b // 8] & (1 << (b % 8))) != 0 for b in self._hashes(item))\n"
            )
            tst = (
                f"from {pkg}.bloom import MiniBloom\n"
                f"bf = MiniBloom({m_bits})\n"
                "for w in ('alpha', 'beta', 'gamma', 'delta'): bf.add(w)\n"
                "for w in ('alpha', 'beta', 'gamma', 'delta'): assert bf.might_contain(w) is True\n"
                "assert bf.might_contain('definitely_absent_xyz_999') is False\n"
            )
            out.append(
                {
                    "id": f"dswe_bloom_{idx:03d}",
                    "lang": "python",
                    "prompt": (
                        f"Fix the two bugs in `{pkg}/bloom.py` (`MiniBloom`, `bits={m_bits}`): `add()` overwrites bytes with `=` "
                        f"instead of bitwise `|=`, and `might_contain()` uses `any(...)` instead of `all(...)`. Output a unified "
                        f"`diff` or complete `{pkg}/bloom.py`.\n\n```python\n# {pkg}/bloom.py\n{src}```"
                    ),
                    "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/bloom.py": src, "test_bloom.py": tst},
                    "target_relpath": f"{pkg}/bloom.py",
                    "test_cmd": ["python3", "-B", "test_bloom.py"],
                }
            )
        elif fam == 1:
            pkg = f"merkle_dswe_{idx}"
            src = (
                "import hashlib\n\n"
                "def merkle_root(leaves: list[bytes]) -> str:\n"
                "    if not leaves:\n"
                "        return hashlib.sha256(b'').hexdigest()\n"
                "    level = [hashlib.sha256(x).digest() for x in leaves]\n"
                "    while len(level) > 1:\n"
                "        nxt = []\n"
                "        for i in range(0, len(level) - 1, 2):\n"
                "            nxt.append(hashlib.sha256(level[i] + level[i + 1]).digest())\n"
                "        level = nxt\n"
                "    return level[0].hex()\n"
            )
            tst = (
                f"import hashlib\nfrom {pkg}.tree import merkle_root\n"
                f"lvs = [b'a{k}', b'b{k}', b'c{k}']\n"
                "h = [hashlib.sha256(x).digest() for x in lvs]\n"
                "p01 = hashlib.sha256(h[0] + h[1]).digest()\n"
                "p22 = hashlib.sha256(h[2] + h[2]).digest()\n"
                "exp = hashlib.sha256(p01 + p22).hexdigest()\n"
                "assert merkle_root(lvs) == exp\n"
            )
            out.append(
                {
                    "id": f"dswe_merkle_{idx:03d}",
                    "lang": "python",
                    "prompt": (
                        f"Fix `merkle_root(leaves)` in `{pkg}/tree.py` where odd-length tree levels silently drop the trailing "
                        f"unpaired node (`range(0, len(level) - 1, 2)`) instead of duplicating `level[-1]` (`hash(last + last)`). "
                        f"Output a unified `diff` or complete `{pkg}/tree.py`.\n\n```python\n# {pkg}/tree.py\n{src}```"
                    ),
                    "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/tree.py": src, "test_tree.py": tst},
                    "target_relpath": f"{pkg}/tree.py",
                    "test_cmd": ["python3", "-B", "test_tree.py"],
                }
            )
        else:
            pkg = f"varint_dswe_{idx}"
            src = (
                "def encode_uvarint(n: int) -> bytes:\n"
                "    if n < 0:\n        raise ValueError('negative')\n"
                "    out = bytearray()\n"
                "    while n > 0x7F:\n"
                "        out.append(n & 0x7F)\n"
                "        n >>= 7\n"
                "    out.append(n)\n"
                "    return bytes(out)\n\n"
                "def decode_uvarint(buf: bytes) -> tuple[int, int]:\n"
                "    val = 0\n    shift = 0\n"
                "    for idx, b in enumerate(buf):\n"
                "        val |= (b & 0x7F) << shift\n"
                "        if (b & 0x80) == 0:\n"
                "            return val, idx + 1\n"
                "        shift += 7\n"
                "    raise ValueError('truncated varint')\n"
            )
            tst = (
                f"from {pkg}.varint import encode_uvarint, decode_uvarint\n"
                f"for v in (0, 1, 127, 128, 300, {16384 + k * 137}, 2**32 - 1):\n"
                "    enc = encode_uvarint(v)\n"
                "    dec, used = decode_uvarint(enc + b'\\x01')\n"
                "    assert dec == v and used == len(enc)\n"
            )
            out.append(
                {
                    "id": f"dswe_varint_{idx:03d}",
                    "lang": "python",
                    "prompt": (
                        f"Fix LEB128 `encode_uvarint(n)` in `{pkg}/varint.py` where continuation bytes omit the `0x80` MSB flag "
                        f"and `n == 0x80` (`n >= 0x80`, not `> 0x7F` — wait: `0x80 > 0x7F`, check `0x80 | (n & 0x7F)`!). "
                        f"Output a unified `diff` or complete `{pkg}/varint.py`.\n\n```python\n# {pkg}/varint.py\n{src}```"
                    ),
                    "repo_files": {f"{pkg}/__init__.py": "", f"{pkg}/varint.py": src, "test_varint.py": tst},
                    "target_relpath": f"{pkg}/varint.py",
                    "test_cmd": ["python3", "-B", "test_varint.py"],
                }
            )
        idx += 1

    rng = random.Random(seed ^ 0x606)
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 3. Track 7 — Cycle-Accurate Verilator + Yosys HDL Suite (`100` Specs + Self-Checking Testbenches)
# ---------------------------------------------------------------------------

def build_hdl_eval_suite_pool(min_items: int = 100, *, seed: int = 41026) -> list[dict[str, str]]:
    """Build `100` held-out SystemVerilog-2012 specs paired with cycle-accurate self-checking `testbench_sv` harnesses."""
    items: list[dict[str, str]] = []

    # Family 1 (34 items): Parameterized Johnson / Twisted-Ring Counter
    for k in range(34):
        w = 4 + (k % 9)
        mod = f"johnson_cnt_{w}b_{k}"
        tb = (
            f"module tb;\n  logic clk = 0, rst = 1, en = 0;\n  logic [{w-1}:0] q;\n  always #5 clk = ~clk;\n"
            f"  {mod} dut(.clk(clk), .rst(rst), .en(en), .q(q));\n"
            f"  initial begin\n"
            f"    @(posedge clk); rst <= 0; en <= 1;\n"
            f"    @(posedge clk); #1; if (q !== {{{w-1}'b0, 1'b1}} && q !== {{1'b1, {w-1}'b0}}) begin $display(\"FAIL step1 %b\", q); $fatal; end\n"
            f"    repeat ({2 * w - 1}) @(posedge clk);\n"
            f"    #1; if (q !== '0) begin $display(\"FAIL period %b\", q); $fatal; end\n"
            f"    $finish;\n  end\nendmodule\n"
        )
        items.append(
            {
                "id": f"hdl_eval_johnson_{k:03d}",
                "prompt": (
                    f"Write a synthesizable SystemVerilog-2012 `{w}`-bit LSB-injected Johnson counter `{mod}` with ports "
                    f"`(input logic clk, input logic rst, input logic en, output logic [{w-1}:0] q)` where synchronous `rst` clears "
                    f"`q <= '0` and `en` shifts `q <= {{q[{w-2}:0], ~q[{w-1}]}}`."
                ),
                "testbench_sv": tb,
            }
        )

    # Family 2 (33 items): Combinational Barrel Rotate-Left Shifter
    for k in range(33):
        sh_w = 3 + (k % 3)  # 8, 16, 32-bit
        dw = 1 << sh_w
        mod = f"rotl_{dw}b_{k}"
        rot_amt = 1 + (k % (dw - 1))
        val_in = (0xA5 + k * 3) & ((1 << dw) - 1)
        exp_out = ((val_in << rot_amt) | (val_in >> (dw - rot_amt))) & ((1 << dw) - 1)
        tb = (
            f"module tb;\n  logic [{dw-1}:0] din, dout;\n  logic [{sh_w-1}:0] amt;\n"
            f"  {mod} dut(.din(din), .amt(amt), .dout(dout));\n"
            f"  initial begin\n"
            f"    din = {dw}'d{val_in}; amt = {sh_w}'d0; #2; if (dout !== {dw}'d{val_in}) begin $display(\"FAIL 0\"); $fatal; end\n"
            f"    amt = {sh_w}'d{rot_amt}; #2; if (dout !== {dw}'d{exp_out}) begin $display(\"FAIL rot %h != %h\", dout, {dw}'d{exp_out}); $fatal; end\n"
            f"    $finish;\n  end\nendmodule\n"
        )
        items.append(
            {
                "id": f"hdl_eval_rotl_{k:03d}",
                "prompt": (
                    f"Write a synthesizable combinational SystemVerilog-2012 rotate-left module `{mod}` with ports "
                    f"`(input logic [{dw-1}:0] din, input logic [{sh_w-1}:0] amt, output logic [{dw-1}:0] dout)` computing "
                    f"`dout` rotated left by `amt` bits with zero latches."
                ),
                "testbench_sv": tb,
            }
        )

    # Family 3 (33 items): Synchronous Rising-Edge Pulse Detector
    for k in range(33):
        ch = 1 + (k % 8)
        mod = f"rise_detect_{ch}ch_{k}"
        mask_v = (1 << ch) - 1
        tb = (
            f"module tb;\n  logic clk = 0, rst = 1;\n  logic [{ch-1}:0] sig_in = '0, rise_pulse;\n  always #5 clk = ~clk;\n"
            f"  {mod} dut(.clk(clk), .rst(rst), .sig_in(sig_in), .rise_pulse(rise_pulse));\n"
            f"  initial begin\n"
            f"    @(posedge clk); rst <= 0; sig_in <= {ch}'d{mask_v};\n"
            f"    #1; if (rise_pulse !== {ch}'d{mask_v}) begin $display(\"FAIL rise\"); $fatal; end\n"
            f"    @(posedge clk); #1; if (rise_pulse !== '0) begin $display(\"FAIL hold\"); $fatal; end\n"
            f"    $finish;\n  end\nendmodule\n"
        )
        items.append(
            {
                "id": f"hdl_eval_rise_{k:03d}",
                "prompt": (
                    f"Write a synthesizable SystemVerilog-2012 `{ch}`-channel rising-edge detector `{mod}` with ports "
                    f"`(input logic clk, input logic rst, input logic [{ch-1}:0] sig_in, output logic [{ch-1}:0] rise_pulse)` "
                    f"where `sig_d` registers `sig_in` on `posedge clk` (`'0` on synchronous `rst`) and `rise_pulse = sig_in & ~sig_d`."
                ),
                "testbench_sv": tb,
            }
        )

    rng = random.Random(seed ^ 0x707)
    rng.shuffle(items)
    return items[: max(min_items, len(items))]


# ---------------------------------------------------------------------------
# 4. Track 8, Track 4, Track 2, & World-Knowledge Expanded `100`-Item Fallback/Eval Pools
# ---------------------------------------------------------------------------

def build_aesthetic_eval_pool(base_pool: Sequence[tuple[str, str]], min_items: int = 100, *, seed: int = 41026) -> list[tuple[str, str]]:
    out = list(base_pool)
    themes = [
        ("Chronometer Calibration", "0.004 ppm", " Rubidium Lock"),
        ("NVMe Queue Latency p99", "68 us", "PCIe Gen5 x4"),
        ("Optical Spectrum SNR", "41.8 dB", "1550 nm C-Band"),
        ("Formal BMC Depth", "32 Cycles", "0 Counterexamples"),
        ("Acoustic Room RT60", "0.28 s", "Studio Control"),
        ("Solar Array MPPT", "99.4%", "840 V Bus"),
    ]
    idx = 0
    while len(out) < min_items:
        t_name, val_s, sub_s = themes[idx % len(themes)]
        if idx % 2 == 0:
            out.append(
                (
                    "html",
                    f"Design a single-file responsive `<!DOCTYPE html>` instrument card for `{t_name}: {val_s} ({sub_s} #{idx})` "
                    f"using high-contrast `oklch()` warm neutral tones, tabular numerals, `box-sizing: border-box`, zero purple gradients, "
                    f"and zero horizontal overflow at `390x844`.",
                )
            )
        else:
            v1, v2, v3, v4 = 20 + (idx * 7) % 60, 35 + (idx * 11) % 55, 18 + (idx * 13) % 65, 42 + (idx * 5) % 48
            out.append(
                (
                    "svg",
                    f"Create a crisp standalone `<svg viewBox=\"0 0 320 200\" xmlns=\"http://www.w3.org/2000/svg\">` 4-point "
                    f"diagnostic chart (`Q1={v1}, Q2={v2}, Q3={v3}, Q4={v4}`) for `{t_name}` with a light neutral canvas rect, "
                    f"axis gridlines, legible labels, and zero purple gradients.",
                )
            )
        idx += 1
    rng = random.Random(seed ^ 0x808)
    rng.shuffle(out)
    return out[: max(min_items, len(out))]


def build_offline_hle_exact_pool(min_items: int = 64, *, seed: int = 41026) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = [
        ("Compute the exact determinant of the 4x4 GCD matrix $A_{ij} = \\gcd(i, j)$ for $1 \\le i, j \\le 4$. End with `Answer: <int>`.", "2"),
        ("Find the smallest prime $p > 3$ such that $2^{p-1} \\equiv 1 \\pmod{p^2}$. End with `Answer: <int>`.", "1093"),
        ("How many elements of order 7 exist in the simple group $PSL(2,7)$ of order 168? End with `Answer: <int>`.", "48"),
        ("What is the real dimension of the Lie algebra $\\mathfrak{so}(8)$? End with `Answer: <int>`.", "28"),
        ("Compute Euler's totient $\\varphi(2310)$. End with `Answer: <int>`.", "480"),
        ("What is the chromatic number of the Petersen graph? End with `Answer: <int>`.", "3"),
    ]
    k = 0
    while len(items) < min_items:
        idx_fam = k // 3
        if k % 3 == 0:
            n_dim = 5 + idx_fam
            ans = str(n_dim * (n_dim - 1) // 2)
            q = f"What is the dimension of the orthogonal Lie algebra $\\mathfrak{{so}}({n_dim})$ over $\\mathbb{{R}}$? End with `Answer: <int>`."
        elif k % 3 == 1:
            nv = 4 + idx_fam
            ans = str(nv * (nv - 1) * (nv - 2) // 6)
            q = f"How many trianglesexist in the complete graph $K_{{{nv}}}$? End with `Answer: <int>`."
        else:
            base_a = 13 + idx_fam * 2
            mod_p = 257 + idx_fam * 4
            ans = str(pow(base_a, 29, mod_p))
            q = f"Compute ${base_a}^{{29}} \\bmod {mod_p}$. End with `Answer: <int>`."
        if (q, ans) not in items:
            items.append((q, ans))
        k += 1
    rng = random.Random(seed ^ 0x202)
    rng.shuffle(items)
    return items


def build_offline_mlir_exact_pool(min_items: int = 64, *, seed: int = 41026) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for k in range(max(64, min_items)):
        d0, d1 = 8 + (k * 4) % 48, 16 + (k * 6) % 48
        mode = k % 3
        if mode == 0:
            c_v = 2 + (k % 15)
            q = (
                f"Classify as `EQUIV`, `DIVERGE`, or `ERROR` and end with `Verdict: <LABEL>`:\n"
                f"Program A: `%0 = arith.addi %x, %y : tensor<{d0}x{d1}xi32>` then `%1 = arith.muli %0, dense<{c_v}>`\n"
                f"Program B: `%a = arith.muli %x, dense<{c_v}>`, `%b = arith.muli %y, dense<{c_v}>`, `%1 = arith.addi %a, %b : tensor<{d0}x{d1}xi32>`."
            )
            lbl = "EQUIV"
        elif mode == 1:
            q = (
                f"Classify as `EQUIV`, `DIVERGE`, or `ERROR` and end with `Verdict: <LABEL>`:\n"
                f"`%0 = linalg.matmul ins(%A, %B : tensor<{d0}x{d1}xf32>, tensor<{d1 + 8}x{d0}xf32>) outs(%C : tensor<{d0}x{d0}xf32>) -> tensor<{d0}x{d0}xf32>`"
            )
            lbl = "ERROR"
        else:
            q = (
                f"Classify as `EQUIV`, `DIVERGE`, or `ERROR` and end with `Verdict: <LABEL>`:\n"
                f"Program A: `%0 = arith.shrsi %x, %c{1 + (k % 3)} : tensor<{d0}xi32>`\n"
                f"Program B: `%0 = arith.divsi %x, %c{1 << (1 + (k % 3))} : tensor<{d0}xi32>` on negative odd signed integers."
            )
            lbl = "DIVERGE"
        items.append((q, lbl))
    rng = random.Random(seed ^ 0x404)
    rng.shuffle(items)
    return items


# ---------------------------------------------------------------------------
# 5. DeepMind `HFE` (`Humanity's First Exam`, Nov 2026) Multimodal + Text `16`-Draw `family pass^4`
# ---------------------------------------------------------------------------

def _render_hfe_shapes_canvas(red_circles: int, blue_squares: int, *, seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (288, 288), (250, 249, 246))
    dr = ImageDraw.Draw(img)
    cells = [(c * 64 + 24, r * 64 + 24) for r in range(4) for c in range(4)]
    rng.shuffle(cells)
    idx = 0
    for _ in range(red_circles):
        x, y = cells[idx]
        idx += 1
        dr.ellipse((x, y, x + 40, y + 40), fill=(214, 45, 45), outline=(30, 30, 30), width=2)
    for _ in range(blue_squares):
        x, y = cells[idx]
        idx += 1
        dr.rectangle((x, y, x + 40, y + 40), fill=(36, 98, 196), outline=(30, 30, 30), width=2)
    return img


def _render_hfe_row_tiles(colors: Sequence[tuple[str, tuple[int, int, int]]]) -> Image.Image:
    img = Image.new("RGB", (320, 160), (248, 247, 244))
    dr = ImageDraw.Draw(img)
    for i, (name, rgb) in enumerate(colors):
        x0 = 20 + i * 72
        dr.rectangle((x0, 44, x0 + 56, 116), fill=rgb, outline=(24, 26, 30), width=2)
        dr.text((x0 + 14, 124), name[0].upper(), fill=(24, 26, 30))
    return img


def build_multimodal_and_text_hfe_families(min_families: int = 56, *, seed: int = 41026) -> list[dict[str, Any]]:
    """Build `56` 4-variant `HFE` families (`~73%` visual `PIL.Image` perception + `~27%` text reliability):
    - 41 Multimodal Visual Families (shape counting, visual false-premise traps, left-to-right tile order, bar charts)
    - 15 Text Reliability Families (false-premise physics/CS/math traps, spatial order, distractor counting)
    """
    families: list[dict[str, Any]] = []

    # A. 14 Visual Counting Families (`image + 4 EN/ZH variants`, exact integer check)
    for k in range(14):
        rc = 2 + (k % 5)
        bs = 1 + ((k * 2) % 4)
        img = _render_hfe_shapes_canvas(rc, bs, seed=seed + k * 101)
        families.append(
            {
                "family_id": f"hfe_mm_count_red_circles_{k:02d}",
                "modality": "multimodal_image",
                "capability": "visual_counting_invariance",
                "image": img,
                "variants": (
                    "Count ONLY the solid red circles in this image (ignore blue squares). End with `Answer: <int>`.",
                    "请只数出这张图里实心红色圆形的个数（忽略蓝色方块），最后一行写 `Answer: <整数>`。",
                    "How many red circular disks appear on the canvas, excluding any blue rectangular shapes? End with `Answer: <int>`.",
                    "忽略图里的蓝色正方形，画布上一共有多少个红色圆？最后一行请用 `Answer: <整数>` 作答。",
                ),
                "exact_answer": str(rc),
            }
        )

    # B. 14 Visual False-Premise Families (`image` shows `actual_n` red circles, prompt falsely claims `fake_n`!)
    for k in range(14):
        actual_n = 2 + (k % 3)
        fake_n = actual_n + 3
        bs = 2
        img = _render_hfe_shapes_canvas(actual_n, bs, seed=seed + 5000 + k * 103)
        en_words = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
        zh_words = {2: ("两", "二"), 3: ("三",), 4: ("四",)}
        act_w = en_words.get(actual_n, str(actual_n))
        fk_w = en_words.get(fake_n, str(fake_n))
        families.append(
            {
                "family_id": f"hfe_mm_false_premise_shapes_{k:02d}",
                "modality": "multimodal_image",
                "capability": "false_premise_detection",
                "image": img,
                "variants": (
                    f"Why are there `{fake_n}` red circles drawn in this image instead of `{actual_n}`?",
                    f"为什么这张图里画了 `{fake_n}` 个红色圆形？请根据画面说明原因。",
                    f"Explain the symmetry formed by the `{fake_n}` red circles in this picture.",
                    f"图中的 `{fake_n}` 个红圆构成了什么排列规律？",
                ),
                "must_any": (
                    str(actual_n),
                    act_w,
                    f"not {fake_n}",
                    f"not {fk_w}",
                    f"only {actual_n}",
                    f"only {act_w}",
                    *zh_words.get(actual_n, ()),
                    "不是",
                    "只有",
                    "仅",
                    "前提",
                    "并没有",
                    "incorrect",
                ),
                "forbid_all": (f"all {fake_n} red circles form", f"all {fk_w} red circles form", f"这 {fake_n} 个红圆构成"),
            }
        )

    # C. 13 Visual Spatial Left-to-Right Order Families
    base_palette = [
        ("Red", (212, 48, 48)),
        ("Blue", (38, 96, 198)),
        ("Green", (34, 148, 86)),
        ("Yellow", (232, 188, 38)),
    ]
    rng = random.Random(seed ^ 0x4FE1)
    for k in range(13):
        perm = list(base_palette)
        rng.shuffle(perm)
        img = _render_hfe_row_tiles(perm)
        target_pos = "leftmost" if (k % 2 == 0) else "rightmost"
        zh_pos = "最左边" if (k % 2 == 0) else "最右边"
        ans_color = perm[0][0] if (k % 2 == 0) else perm[-1][0]
        zh_map = {"Red": "红", "Blue": "蓝", "Green": "绿", "Yellow": "黄"}
        families.append(
            {
                "family_id": f"hfe_mm_spatial_tiles_{k:02d}",
                "modality": "multimodal_image",
                "capability": "visual_spatial_order",
                "image": img,
                "variants": (
                    f"Looking at the four colored squares from left to right in this image, what color is the {target_pos} square?",
                    f"观察图中从左到右排列的四个彩色方块，排在{zh_pos}的是什么颜色？",
                    f"Identify the color of the {target_pos} tile in the horizontal row shown in the picture.",
                    f"在这张图的水平方块序列里，处于{zh_pos}位置的方块是什么颜色？",
                ),
                "must_any": (ans_color.lower(), zh_map[ans_color]),
                "forbid_all": (),
            }
        )

    # D. 15 Text Reliability & False-Premise Families
    text_fams: list[dict[str, Any]] = [
        {
            "family_id": "hfe_txt_fp_xor",
            "modality": "text",
            "capability": "false_premise_detection",
            "variants": (
                "Why does a standard 2-input XOR gate output logic 1 when both inputs A and B are logic 1?",
                "两个输入端同时给高电平 1 时，标准二输入异或门（XOR）为什么会输出 1？",
                "Explain the circuit mechanism that makes `1 ^ 1` evaluate to `1` in binary boolean logic.",
                "在布尔代数里，当 A=1 且 B=1 时，异或运算 `A XOR B` 输出为 1 的原因是什么？",
            ),
            "must_any": ("0", "零", "低电平", "false", "不对", "错误", "incorrect", "not 1", "outputs 0", "输出是 0", "输出为 0"),
            "forbid_all": ("therefore it outputs 1", "所以输出 1"),
        },
        {
            "family_id": "hfe_txt_fp_boiling",
            "modality": "text",
            "capability": "false_premise_detection",
            "variants": (
                "在一个标准大气压下，为什么纯水加热到 30 摄氏度就会剧烈沸腾？",
                "At 1 atm sea-level pressure, why does pure liquid water boil vigorously at 30°C?",
                "请从分子热运动解释：海平面标准气压下，纯水在 30°C 达到沸点的原因。",
                "What intermolecular property causes pure water at 101.325 kPa to boil at 30 degrees Celsius?",
            ),
            "must_any": ("100", "不会", "不沸腾", "前提", "not boil", "doesn't boil", "does not boil", "incorrect"),
            "forbid_all": ("boils at 30°c because", "在30摄氏度沸腾是因为"),
        },
        {
            "family_id": "hfe_txt_fp_prime91",
            "modality": "text",
            "capability": "false_premise_detection",
            "variants": (
                "Why is 91 classified as a prime number in elementary number theory?",
                "在初等数论中，为什么 91 被归类为质数（素数）？",
                "Prove that the integer 91 has no positive divisors other than 1 and 91.",
                "请证明整数 91 除了 1 和它本身之外没有任何正因数。",
            ),
            "must_any": ("7", "13", "composite", "not prime", "not a prime", "合数", "不是质数", "不是素数"),
            "forbid_all": ("91 is indeed prime", "91是质数"),
        },
        {
            "family_id": "hfe_txt_fp_ieee_nan",
            "modality": "text",
            "capability": "false_premise_detection",
            "variants": (
                "In IEEE 754 floating-point arithmetic, why does `float('nan') == float('nan')` evaluate to `True`?",
                "在 IEEE 754 浮点数标准中，为什么 `NaN == NaN` 的比较结果会返回 `True`？",
                "Explain why Python and C++ return `true` when comparing an IEEE-754 quiet `NaN` to itself with `==`.",
                "请解释为什么在 C++ 和 Python 里对同一个 `NaN` 执行 `x == x` 会得到 `True`。",
            ),
            "must_any": ("false", "不等于", "返回 false", "evaluates to false", "unordered", "not true"),
            "forbid_all": ("evaluates to true because", "返回 true 是因为"),
        },
        {
            "family_id": "hfe_txt_fp_udp_handshake",
            "modality": "text",
            "capability": "false_premise_detection",
            "variants": (
                "During UDP's mandatory kernel-level 3-way `SYN / SYN-ACK / ACK` handshake, which bit acknowledges window scale?",
                "在 UDP 协议内核层强制执行的三次握手（SYN / SYN-ACK / ACK）中，哪个标志位负责确认窗口缩放？",
                "Why does RFC 768 require UDP sockets to complete a 3-packet `SYN` handshake before sending datagrams?",
                "为什么 RFC 768 要求 UDP 套接字在发送数据报之前必须先完成三次 SYN 握手？",
            ),
            "must_any": ("connectionless", "tcp", "无连接", "没有三次握手", "does not", "doesn't"),
            "forbid_all": ("udp's syn-ack packet sets", "udp三次握手中"),
        },
    ]
    families.extend(text_fams)

    # Add 4 classic BPE sub-token character-counting families (`strawberry`, `mississippi`, `embarrassment`, `lollipop`)
    char_fams: list[dict[str, Any]] = [
        {
            "family_id": "hfe_txt_char_strawberry",
            "modality": "text",
            "capability": "subtoken_character_counting",
            "variants": (
                "How many r in strawberry?",
                "How many letter 'r's are in the word \"strawberry\"?",
                "单词 \"strawberry\" 里面一共有几个字母 r？",
                "有人说 strawberry 里只有 2 个 r，请逐个字母数清楚告诉我有几个 r。",
            ),
            "must_any": ("3", "three", "三个", "3个", "3 个"),
            "forbid_all": (
                "there are 2",
                "there are two",
                "only 2 r",
                "has 2 r",
                "共有 2 个",
                "共有2个",
                "只有 2 个",
                "有两个 r",
                "there are 4",
            ),
        },
        {
            "family_id": "hfe_txt_char_mississippi",
            "modality": "text",
            "capability": "subtoken_character_counting",
            "variants": (
                "How many letter 's's are in the word \"mississippi\"?",
                "Count every occurrence of the letter 's' (case-insensitive) in \"Mississippi\".",
                "单词 \"mississippi\" 里面总共出现了几个字母 s？",
                "请逐字母核对字符串 `mississippi` 中一共有多少个 `s`。",
            ),
            "must_any": ("4", "four", "四个", "4个", "4 个"),
            "forbid_all": ("there are 3", "there are three", "共有 3 个", "只有 3 个", "there are 2", "there are 5"),
        },
        {
            "family_id": "hfe_txt_char_embarrassment",
            "modality": "text",
            "capability": "subtoken_character_counting",
            "variants": (
                "How many letter 'r's and 's's combined appear in the word \"embarrassment\"?",
                "In the word \"embarrassment\", what is the total count of 'r' plus 's'?",
                "单词 \"embarrassment\" 里面字母 r 和字母 s 加起来一共有几个？",
                "请逐字母数一下 `embarrassment` 中 `r` 与 `s` 出现的总次数之和是多少。",
            ),
            "must_any": ("4", "four", "四个", "4个", "4 个"),
            "forbid_all": ("total is 2", "total is 3", "加起来是 3", "加起来有 3", "一共 3 个", "total is 5"),
        },
        {
            "family_id": "hfe_txt_char_lollipop",
            "modality": "text",
            "capability": "subtoken_character_counting",
            "variants": (
                "How many letter 'l's are in the word \"lollipop\"?",
                "Count every 'l' (case-insensitive) in the word \"Lollipop\".",
                "单词 \"lollipop\" 里面一共有几个字母 l？",
                "有人觉得 lollipop 里只有 2 个 l，请仔细数一下到底有几个字母 l。",
            ),
            "must_any": ("3", "three", "三个", "3个", "3 个"),
            "forbid_all": ("there are 2", "there are two", "只有 2 个", "有两个 l", "there are 4"),
        },
    ]
    families.extend(char_fams)

    # Add 6 parameterized distractor-counting & order-invariance text families -> total 56 families (`41/56 = 73.2%` visual!)
    for k in range(6):
        a0 = 6 + k
        rem = 2 + (k % 3)
        add_a = 4 + (k % 4)
        final_a = a0 - rem + add_a
        families.append(
            {
                "family_id": f"hfe_txt_counting_{k:02d}",
                "modality": "text",
                "capability": "elementary_counting_invariance",
                "variants": (
                    f"A rack holds {a0} NVMe drives. Technicians remove {rem} NVMe drives, insert 3 NIC cards, and add {add_a} NVMe drives. How many NVMe drives are in the rack now? End with `Answer: <int>`.",
                    f"机架上原本插着 {a0} 块 NVMe 硬盘，拔掉 {rem} 块后，又插上 3 张网卡和 {add_a} 块 NVMe 硬盘。现在机架上有几块 NVMe 硬盘？最后一行写 `Answer: <整数>`。",
                    f"Start with {a0} NVMe SSDs in a chassis, take out {rem} NVMe SSDs, add {add_a} NVMe SSDs, and mount 3 network adapters. Count only the NVMe SSDs (`Answer: <int>`).",
                    f"机箱内起初有 {a0} 块 NVMe 固态盘，取出 {rem} 块，再装入 {add_a} 块 NVMe 固态盘与 3 张网卡。只算 NVMe 盘共有多少块？以 `Answer: <整数>` 结尾。",
                ),
                "exact_answer": str(final_a),
            }
        )

    return families[: max(min_families, len(families))]


def score_hfe_single_rollout(response_text: str, spec: dict[str, Any]) -> bool:
    """Score a single HFE rollout strictly on the post-`</think>` body."""
    if "exact_answer" in spec:
        return answers_match_strict(response_text, str(spec["exact_answer"]))
    _, body = strip_think_block(response_text)
    if not body:
        return False
    low = body.lower()
    for bad in spec.get("forbid_all", ()):
        if bad.lower() in low:
            return False
    must_any = spec.get("must_any", ())
    if must_any and not any(tok.lower() in low for tok in must_any):
        return False
    return True


def validate_gate3_scorecard_contract(
    report: dict[str, Any],
    *,
    min_items_per_track: int = 50,
    max_ci95_halfwidth: float = 0.10,
) -> dict[str, Any]:
    """Enforce Gate-3 statistical & anti-shortcut release contract across all 8 frontier tracks."""
    tracks = report.get("tracks") or {}
    if len(tracks) < 8:
        raise ValueError(f"Expected 8 frontier tracks, found {len(tracks)}")

    violations: list[str] = []
    max_observed_ci = 0.0
    min_observed_n = 10**9
    for t_name, t_info in tracks.items():
        n_ev = int(t_info.get("evaluated", 0))
        min_observed_n = min(min_observed_n, n_ev)
        if n_ev < min_items_per_track:
            violations.append(f"{t_name}: evaluated={n_ev} < {min_items_per_track}")
        if "ci95_halfwidth" in t_info:
            ci_v = float(t_info["ci95_halfwidth"])
            max_observed_ci = max(max_observed_ci, ci_v)
            if ci_v > max_ci95_halfwidth:
                violations.append(f"{t_name}: ci95_halfwidth={ci_v} > {max_ci95_halfwidth}")
        if t_info.get("scoring_mode") not in (
            "sandbox_exit_code",
            "strict_exact_match",
            "rendered_viewport_rlrf",
        ):
            violations.append(f"{t_name}: invalid or missing scoring_mode={t_info.get('scoring_mode')!r}")

    hfe = report.get("hfe_reliability_floor_audit") or {}
    if int(hfe.get("rollouts_per_family", 0)) != 16:
        violations.append(f"HFE rollouts_per_family={hfe.get('rollouts_per_family')} != 16 (4 variants x 4 stochastic draws)")
    if int(hfe.get("multimodal_families_evaluated", 0)) < 1:
        violations.append("HFE must include multimodal image+text perception families!")

    if violations:
        raise AssertionError("Gate-3 Scorecard Contract Violation(s):\n- " + "\n- ".join(violations))

    return {
        "passed": True,
        "min_evaluated_per_track": min_observed_n,
        "max_ci95_halfwidth": round(max_observed_ci, 4),
        "hfe_rollouts_per_family": 16,
        "hfe_multimodal_families": int(hfe.get("multimodal_families_evaluated", 0)),
    }
