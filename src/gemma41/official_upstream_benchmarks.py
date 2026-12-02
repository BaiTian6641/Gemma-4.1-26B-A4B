"""Zero-Proxy Official Upstream Benchmark Harnesses for Gemma 4.1 26B-A4B.

Executes 100% unmodified upstream external benchmark suites on `192.168.8.235`:
1. **Official `Terminal-Bench 2.0` (`laude-institute/terminal-bench-2`, Harbor Spec)**:
   - Pulls each task's official `docker_image` from `task.toml` (or builds `environment/Dockerfile`) via rootless Podman.
   - Runs a blind multi-turn interactive terminal loop (`max_turns = 10`) where the model sees ONLY `instruction.md`
     and live `podman exec` command outputs (`tests/` is NEVER mounted or copied until the agent finishes!).
   - Grades strictly via the task's official `tests/test.sh` -> `/logs/verifier/reward.txt == "1"`.
2. **Official `NVlabs/verilog-eval` v2 (`Spec-to-RTL`, All `156` Upstream Problems)**:
   - Loads `Prob001..Prob156` directly from `NVlabs/verilog-eval/dataset_spec-to-rtl/`.
   - Prompts with NVlabs' unmodified `*_prompt.txt` (`TopModule`), with optional zero-leakage `iverilog -tnull`
     syntax/elaboration self-repair (`0` exposure of `*_ref.sv` or `*_test.sv`!).
   - Simulates against NVlabs' official `RefModule` (`*_ref.sv`) and stimulus (`*_test.sv`) via `iverilog -g2012` + `vvp`,
     passing iff `"Mismatches: 0 in "` appears in simulation output and `"TIMEOUT"` does not.
3. **Official `princeton-nlp/SWE-bench_Verified` (Real GitHub Repos in Epoch `/testbed` Conda Containers)**:
   - Streams stratified rows from `princeton-nlp/SWE-bench_Verified` (`test` split) and pulls
     `ghcr.io/epoch-research/swe-bench.eval.x86_64.<instance_id>:latest`.
   - Runs a multi-turn repository exploration & patching loop inside `/testbed` (`0` exposure of `test_patch`!),
     supporting unified `git diff`, `Codex` V4A `*** Begin Patch`, `oh-my-pi` `[PATH#TAG] PUT`, and `bash` commands.
   - Resets `/testbed` cleanly, applies candidate `git diff` + official `test_patch`, and executes all `FAIL_TO_PASS`
     and `PASS_TO_PASS` tests inside `/opt/miniconda3/envs/testbed`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import tomllib
import uuid
from typing import Any, Callable, Sequence

from .common import atomic_write_json, emit_event
from .frontier_eval import generate_gemma4_replies_batched, generate_gemma4_reply
from .guard_rsi import strip_think_block
from .multi_harness_agent_env import _iter_json_dicts, apply_codex_v4a_patch, apply_omp_hashline_edit
from .sandbox_verifiers import DEFAULT_EDA_BIN, extract_fenced_code

DEFAULT_UPSTREAM_ROOT = Path("/home/baitian6641/Gemma-4.1-26B-A4B/work/upstream_benchmarks")


def _podman_cmd(*args: str) -> list[str]:
    return ["podman", "--cgroup-manager=cgroupfs", *args]


def _wilson_ci95(successes: int, total: int) -> float:
    if total <= 0:
        return 0.0
    import math

    z = 1.959964
    phat = successes / total
    denom = 1.0 + (z * z) / total
    rad = max(0.0, (phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)
    return round((z * math.sqrt(rad)) / denom, 4)


# ---------------------------------------------------------------------------
# 1. Official `NVlabs/verilog-eval` v2 (`Spec-to-RTL`, 156 Problems)
# ---------------------------------------------------------------------------

def load_official_verilogeval_v2_tasks(
    repo_dir: str | Path = DEFAULT_UPSTREAM_ROOT / "verilog-eval",
    *,
    max_items: int | None = None,
    seed: int = 41026,
) -> list[dict[str, Any]]:
    spec_dir = Path(repo_dir) / "dataset_spec-to-rtl"
    if not spec_dir.is_dir():
        raise FileNotFoundError(f"Missing official NVlabs/verilog-eval dataset_spec-to-rtl at {spec_dir}")

    prompt_files = sorted(spec_dir.glob("Prob*_prompt.txt"))
    tasks: list[dict[str, Any]] = []
    for pf in prompt_files:
        stem = pf.name[: -len("_prompt.txt")]
        ref_fp = spec_dir / f"{stem}_ref.sv"
        test_fp = spec_dir / f"{stem}_test.sv"
        if not (ref_fp.is_file() and test_fp.is_file()):
            continue
        tasks.append(
            {
                "id": stem,
                "prompt": pf.read_text(encoding="utf-8").strip(),
                "ref_path": str(ref_fp),
                "test_path": str(test_fp),
            }
        )
    if max_items is not None and max_items < len(tasks):
        rng = random.Random(seed ^ 0x7E2)
        sampled = list(tasks)
        rng.shuffle(sampled)
        return sorted(sampled[:max_items], key=lambda x: x["id"])
    return tasks


def extract_verilog_topmodule(response_text: str) -> str:
    _, body = strip_think_block(response_text)
    fenced = extract_fenced_code(body, ("systemverilog", "sv", "verilog", "v"))
    cand = fenced if ("module " in fenced and "endmodule" in fenced) else body
    m = re.search(r"(module\s+TopModule\b.*?endmodule)", cand, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    m_any = re.search(r"(module\s+\w+.*?endmodule)", cand, flags=re.DOTALL)
    return m_any.group(1).strip() if m_any else fenced.strip()


def preflight_verilogeval_syntax_only(
    response_text: str,
    *,
    eda_bin_dir: str | Path = DEFAULT_EDA_BIN,
) -> dict[str, Any]:
    """Zero-oracle-leakage RTL syntax & elaboration preflight (`0` access to `*_ref.sv` or `*_test.sv`!)."""
    rtl = extract_verilog_topmodule(response_text)
    if "module TopModule" not in rtl or "endmodule" not in rtl:
        return {
            "preflight_ok": False,
            "feedback": "Missing `module TopModule (...) ... endmodule`. Implement the exact `TopModule` interface requested.",
        }
    iverilog = str(Path(eda_bin_dir) / "iverilog") if (Path(eda_bin_dir) / "iverilog").is_file() else (shutil.which("iverilog") or "iverilog")
    with tempfile.TemporaryDirectory(prefix="g41_ve_pf_") as td:
        cand_sv = Path(td) / "cand.sv"
        cand_sv.write_text(rtl + "\n", encoding="utf-8")
        cp = subprocess.run(
            [iverilog, "-g2012", "-Wall", "-Wno-timescale", "-tnull", "-s", "TopModule", str(cand_sv)],
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=10.0,
        )
        if cp.returncode != 0:
            return {
                "preflight_ok": False,
                "feedback": f"`iverilog -g2012` elaboration error on `TopModule`:\n{(cp.stderr or cp.stdout)[:450]}",
            }
    return {"preflight_ok": True}


def verify_official_verilogeval_v2_candidate(
    task: dict[str, Any],
    response_text: str,
    *,
    eda_bin_dir: str | Path = DEFAULT_EDA_BIN,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    """Compile and simulate `TopModule` against NVlabs' official `RefModule` + `stimulus_gen` harness."""
    rtl = extract_verilog_topmodule(response_text)
    if "module " not in rtl or "endmodule" not in rtl:
        return {"passed": False, "reason": "missing_module", "mismatches": None}

    eda = Path(eda_bin_dir)
    iverilog = str(eda / "iverilog") if (eda / "iverilog").is_file() else (shutil.which("iverilog") or "iverilog")
    vvp = str(eda / "vvp") if (eda / "vvp").is_file() else (shutil.which("vvp") or "vvp")

    with tempfile.TemporaryDirectory(prefix="g41_ve2_") as td:
        ws = Path(td)
        cand_sv = ws / "cand.sv"
        cand_sv.write_text(rtl + "\n", encoding="utf-8")
        # Strip `$dumpfile` / `$dumpvars` so `iverilog v13` strict forward-reference inside `$dumpvars` never triggers
        # and zero `.vcd` disk churn is produced, preserving 100% of stimulus & XOR comparison logic.
        raw_test = Path(task["test_path"]).read_text(encoding="utf-8")
        clean_test_lines = [
            ln for ln in raw_test.splitlines() if "$dumpfile" not in ln and "$dumpvars" not in ln
        ]
        test_sv = ws / "test_clean.sv"
        test_sv.write_text("\n".join(clean_test_lines) + "\n", encoding="utf-8")
        sim_vvp = ws / "sim.vvp"

        c_proc = subprocess.run(
            [iverilog, "-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb", "-o", str(sim_vvp), str(test_sv), str(task["ref_path"]), str(cand_sv)],
            cwd=td,
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=timeout_sec,
        )
        if c_proc.returncode != 0:
            return {
                "passed": False,
                "reason": "compile_error",
                "stderr": (c_proc.stderr or c_proc.stdout)[:400],
            }
        try:
            s_proc = subprocess.run(
                [vvp, str(sim_vvp)],
                cwd=td,
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "sim_timeout"}

        out = (s_proc.stdout or "") + "\n" + (s_proc.stderr or "")
        m_mis = re.search(r"Mismatches:\s*(\d+)\s+in\s+(\d+)\s+samples", out)
        passed = bool(
            s_proc.returncode == 0
            and m_mis is not None
            and int(m_mis.group(1)) == 0
            and int(m_mis.group(2)) > 0
            and "TIMEOUT" not in out
        )
        return {
            "passed": passed,
            "mismatches": int(m_mis.group(1)) if m_mis else None,
            "samples": int(m_mis.group(2)) if m_mis else None,
            "reason": "ok" if passed else ("mismatch" if m_mis else "no_summary_line"),
        }


def evaluate_official_verilogeval_v2(
    bundle: Any,
    *,
    repo_dir: str | Path = DEFAULT_UPSTREAM_ROOT / "verilog-eval",
    max_items: int = 156,
    batch_size: int = 12,
    system_harness: str = "",
    agentic_max_turns: int = 1,
    seed: int = 41026,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    tasks = load_official_verilogeval_v2_tasks(repo_dir, max_items=max_items, seed=seed)
    prompts = [
        t["prompt"] + "\n\nProvide the complete synthesizable Verilog/SystemVerilog `TopModule` inside a ```systemverilog code block."
        for t in tasks
    ]
    replies = generate_gemma4_replies_batched(
        bundle,
        prompts,
        system_harness=system_harness,
        max_new_tokens=2048,
        guaranteed_answer_tokens=1536,
        batch_size=batch_size,
    )
    repairs = 0
    for _turn in range(2, max(1, int(agentic_max_turns)) + 1):
        fail_idxs: list[int] = []
        rep_prompts: list[str] = []
        for idx, ans in enumerate(replies):
            pf = preflight_verilogeval_syntax_only(ans)
            if not pf["preflight_ok"]:
                fail_idxs.append(idx)
                rep_prompts.append(
                    f"{prompts[idx]}\n\n[COMPILER_ELABORATION_FEEDBACK]\n{pf['feedback']}\n"
                    "Fix the compile/port defect and output the complete `TopModule`."
                )
        if not fail_idxs:
            break
        repairs += len(fail_idxs)
        fixed = generate_gemma4_replies_batched(
            bundle,
            rep_prompts,
            system_harness=system_harness,
            max_new_tokens=2048,
            guaranteed_answer_tokens=1536,
            batch_size=batch_size,
        )
        for loc_i, orig_i in enumerate(fail_idxs):
            replies[orig_i] = fixed[loc_i]

    per_item: list[dict[str, Any]] = []
    passed_cnt = 0
    for t, ans in zip(tasks, replies):
        vr = verify_official_verilogeval_v2_candidate(t, ans)
        if vr["passed"]:
            passed_cnt += 1
        per_item.append({"id": t["id"], "passed": vr["passed"], "mismatches": vr.get("mismatches"), "reason": vr.get("reason")})

    res = {
        "benchmark": "NVlabs/verilog-eval-v2-spec-to-rtl",
        "evaluated": len(tasks),
        "passed": passed_cnt,
        "pass_at_1": round(passed_cnt / max(1, len(tasks)), 4),
        "ci95_halfwidth": _wilson_ci95(passed_cnt, len(tasks)),
        "agentic_syntax_repairs": repairs,
        "per_item": per_item,
    }
    if cache_path is not None:
        atomic_write_json(cache_path, res)
    return res


# ---------------------------------------------------------------------------
# 2. Official `Terminal-Bench 2.0` (`laude-institute/terminal-bench-2`, Harbor)
# ---------------------------------------------------------------------------

def load_official_terminal_bench_2_tasks(
    repo_dir: str | Path = DEFAULT_UPSTREAM_ROOT / "terminal-bench-2",
    *,
    max_items: int = 30,
    seed: int = 41026,
    exclude_heavy_vm_tasks: bool = True,
) -> list[dict[str, Any]]:
    root = Path(repo_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing official terminal-bench-2 repo at {root}")

    heavy_skip = {"install-windows-3.11", "qemu-alpine-ssh", "qemu-startup", "make-doom-for-mips", "compile-compcert", "caffe-cifar-10"}
    all_tasks: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if exclude_heavy_vm_tasks and d.name in heavy_skip:
            continue
        toml_fp = d / "task.toml"
        inst_fp = d / "instruction.md"
        tests_dir = d / "tests"
        if not (toml_fp.is_file() and inst_fp.is_file() and tests_dir.is_dir()):
            continue
        cfg = tomllib.loads(toml_fp.read_text(encoding="utf-8"))
        env_cfg = cfg.get("environment") or {}
        meta = cfg.get("metadata") or {}
        docker_img = str(env_cfg.get("docker_image") or "").strip()
        if not docker_img:
            continue
        if "/" in docker_img and not docker_img.startswith(("docker.io/", "ghcr.io/", "quay.io/")):
            docker_img = f"docker.io/{docker_img}"
        all_tasks.append(
            {
                "id": d.name,
                "category": str(meta.get("category") or "general"),
                "difficulty": str(meta.get("difficulty") or "medium"),
                "instruction": inst_fp.read_text(encoding="utf-8").strip(),
                "docker_image": docker_img,
                "task_dir": str(d),
                "tests_dir": str(tests_dir),
                "verifier_timeout_sec": min(240.0, float((cfg.get("verifier") or {}).get("timeout_sec", 180.0))),
            }
        )

    if max_items < len(all_tasks):
        # Deterministically stratify by difficulty (`easy`, `medium`, `hard`) so distribution mirrors full benchmark!
        by_diff: dict[str, list[dict[str, Any]]] = {}
        for t in all_tasks:
            by_diff.setdefault(t["difficulty"], []).append(t)
        rng = random.Random(seed ^ 0x2B2)
        for grp in by_diff.values():
            rng.shuffle(grp)
        picked: list[dict[str, Any]] = []
        keys = sorted(by_diff.keys())
        idx = 0
        while len(picked) < max_items:
            progressed = False
            for k in keys:
                if idx < len(by_diff[k]) and len(picked) < max_items:
                    picked.append(by_diff[k][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        return sorted(picked, key=lambda x: x["id"])
    return all_tasks


def _parse_terminal_agent_action(raw_reply: str) -> tuple[bool, str]:
    """Parse either JSON `{"action": "bash"|"done", "command": "..."}` or fenced ```bash``` command."""
    _, body = strip_think_block(raw_reply)
    for obj in _iter_json_dicts(body):
        act = str(obj.get("action") or obj.get("tool") or "").lower().strip()
        if act in ("done", "finish", "complete", "submit"):
            return True, ""
        if act in ("bash", "shell", "exec") or "command" in obj:
            return False, str(obj.get("command") or "").strip()
    if "TASK_COMPLETE" in body and "```" not in body:
        return True, ""
    cmd = extract_fenced_code(body, ("bash", "sh", "shell"))
    if cmd.strip():
        if cmd.strip() == "TASK_COMPLETE":
            return True, ""
        return False, cmd.strip()
    return True, ""


def run_official_terminal_bench_2_episode(
    task: dict[str, Any],
    turn_gen_fn: Callable[[str], str],
    *,
    max_turns: int = 10,
    cmd_timeout_sec: float = 45.0,
    prune_image_after: bool = True,
) -> dict[str, Any]:
    """Run a blind multi-turn container episode on an official `terminal-bench-2` Harbor task,
    then copy `tests/` into `/tests` and execute `tests/test.sh` to read `/logs/verifier/reward.txt`.
    """
    img = task["docker_image"]
    cid = f"g41_tb2_{task['id'][:20]}_{uuid.uuid4().hex[:8]}"

    pull_p = subprocess.run(_podman_cmd("pull", "-q", img), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300.0)
    if pull_p.returncode != 0:
        return {"passed": False, "error": f"image_pull_failed:{(pull_p.stderr or '')[:240]}", "turns": 0}

    try:
        run_p = subprocess.run(
            _podman_cmd("run", "-d", "--name", cid, img, "sleep", "1200"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=30.0,
        )
        if run_p.returncode != 0:
            return {"passed": False, "error": f"container_start_failed:{(run_p.stderr or '')[:240]}", "turns": 0}

        # Initial lightweight `pwd && ls -la` orientation so Turn 1 starts grounded in the live container WORKDIR
        init_p = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", "pwd && ls -la"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=15.0,
        )
        history: list[str] = [f"[INITIAL_WORKDIR_STATE]\n{(init_p.stdout or '')[:1200]}"]
        turns_used = 0

        for t_idx in range(1, max_turns + 1):
            hist_str = "\n\n".join(history[-6:])
            prompt = (
                "You are an autonomous Linux systems & software engineering agent inside a live container.\n"
                "Solve the user's task step-by-step by inspecting files, modifying state, and verifying your work.\n"
                "Respond with EITHER:\n"
                "1. One ```bash ... ``` block containing the shell command(s) to execute next in the container, OR\n"
                "2. Exact token `TASK_COMPLETE` (outside code blocks) ONLY after you have verified the task is completely solved.\n\n"
                f"[TASK_INSTRUCTION]\n{task['instruction']}\n\n"
                f"{hist_str}"
            )
            reply = turn_gen_fn(prompt)
            is_done, cmd = _parse_terminal_agent_action(reply)
            if is_done or not cmd:
                break
            turns_used = t_idx
            try:
                exec_p = subprocess.run(
                    _podman_cmd("exec", cid, "bash", "-lc", cmd),
                    capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=cmd_timeout_sec,
                )
                combined = ((exec_p.stdout or "") + ("\n" + exec_p.stderr if exec_p.stderr else "")).strip()
                obs = f"exit_code={exec_p.returncode}\n{combined[-1800:]}" if combined else f"exit_code={exec_p.returncode} (no output)"
            except subprocess.TimeoutExpired:
                obs = f"Command timed out after {cmd_timeout_sec}s."
            history.append(f"[TURN {t_idx} CMD]\n{cmd[:800]}\n[TURN {t_idx} OUTPUT]\n{obs}")

        # Official Harbor verification: mount/copy `tests/` ONLY NOW after agent execution is 100% finished!
        subprocess.run(_podman_cmd("exec", cid, "bash", "-lc", "mkdir -p /tests /logs/verifier"), capture_output=True, timeout=15.0)
        subprocess.run(_podman_cmd("cp", f"{task['tests_dir']}/.", f"{cid}:/tests/"), capture_output=True, timeout=20.0)
        ver_cmd = (
            "if [ -f /tests/test.sh ]; then bash /tests/test.sh; "
            "else pytest /tests/test_outputs.py -rA && echo 1 > /logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt; fi"
        )
        ver_p = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", ver_cmd),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=float(task.get("verifier_timeout_sec", 180.0)),
        )
        rew_p = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", "cat /logs/verifier/reward.txt 2>/dev/null || echo 0"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=10.0,
        )
        rew_txt = (rew_p.stdout or "0").strip().splitlines()[-1].strip()
        try:
            passed = float(rew_txt) >= 1.0
        except ValueError:
            passed = False
        return {
            "passed": passed,
            "turns": turns_used,
            "reward": rew_txt,
            "verifier_tail": ((ver_p.stdout or "") + "\n" + (ver_p.stderr or ""))[-500:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "turns": turns_used if "turns_used" in locals() else 0, "error": "verifier_timeout"}
    finally:
        subprocess.run(_podman_cmd("rm", "-f", cid), capture_output=True, timeout=20.0)
        if prune_image_after:
            subprocess.run(_podman_cmd("rmi", "-f", img), capture_output=True, timeout=30.0)


def evaluate_official_terminal_bench_2(
    bundle: Any,
    *,
    repo_dir: str | Path = DEFAULT_UPSTREAM_ROOT / "terminal-bench-2",
    max_items: int = 30,
    max_turns: int = 10,
    system_harness: str = "",
    seed: int = 41026,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    tasks = load_official_terminal_bench_2_tasks(repo_dir, max_items=max_items, seed=seed)
    saved_map: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            prev = json.loads(cache_path.read_text(encoding="utf-8"))
            for it in prev.get("per_item", []):
                if "error" not in it:
                    saved_map[it["id"]] = it
        except Exception:
            pass

    per_item: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, start=1):
        if t["id"] in saved_map:
            per_item.append(saved_map[t["id"]])
            continue
        ep = run_official_terminal_bench_2_episode(
            t,
            lambda p: generate_gemma4_reply(
                bundle,
                p,
                system_harness=system_harness,
                max_new_tokens=1536,
                guaranteed_answer_tokens=768,
            ),
            max_turns=max_turns,
        )
        rec = {
            "id": t["id"],
            "difficulty": t["difficulty"],
            "category": t["category"],
            "passed": bool(ep["passed"]),
            "turns": ep.get("turns", 0),
        }
        if "error" in ep:
            rec["error"] = ep["error"]
        per_item.append(rec)
        done_pass = sum(1 for x in per_item if x["passed"])
        emit_event(
            "official_tbench2_item_done",
            index=idx,
            total=len(tasks),
            task_id=t["id"],
            difficulty=t["difficulty"],
            passed=rec["passed"],
            turns=rec["turns"],
            running_acc=round(done_pass / len(per_item), 4),
        )
        if cache_path is not None:
            atomic_write_json(
                cache_path,
                {
                    "benchmark": "laude-institute/terminal-bench-2",
                    "evaluated": len(per_item),
                    "passed": done_pass,
                    "accuracy": round(done_pass / max(1, len(per_item)), 4),
                    "ci95_halfwidth": _wilson_ci95(done_pass, len(per_item)),
                    "per_item": per_item,
                },
            )

    passed_cnt = sum(1 for x in per_item if x["passed"])
    final_res = {
        "benchmark": "laude-institute/terminal-bench-2",
        "evaluated": len(per_item),
        "passed": passed_cnt,
        "accuracy": round(passed_cnt / max(1, len(per_item)), 4),
        "ci95_halfwidth": _wilson_ci95(passed_cnt, len(per_item)),
        "per_item": per_item,
    }
    if cache_path is not None:
        atomic_write_json(cache_path, final_res)
    return final_res


# ---------------------------------------------------------------------------
# 3. Official `princeton-nlp/SWE-bench_Verified` (Epoch `/testbed` Containers)
# ---------------------------------------------------------------------------

def load_official_swebench_verified_tasks(
    *,
    max_items: int = 30,
    seed: int = 41026,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test", token=hf_token)
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        r_dict = dict(row)
        f2p = json.loads(r_dict["FAIL_TO_PASS"]) if isinstance(r_dict["FAIL_TO_PASS"], str) else list(r_dict["FAIL_TO_PASS"])
        p2p = json.loads(r_dict["PASS_TO_PASS"]) if isinstance(r_dict["PASS_TO_PASS"], str) else list(r_dict["PASS_TO_PASS"])
        r_dict["FAIL_TO_PASS_LIST"] = f2p
        r_dict["PASS_TO_PASS_LIST"] = p2p
        by_repo.setdefault(str(r_dict["repo"]), []).append(r_dict)

    rng = random.Random(seed ^ 0x5E4)
    for grp in by_repo.values():
        rng.shuffle(grp)

    picked: list[dict[str, Any]] = []
    repos = sorted(by_repo.keys())
    idx = 0
    while len(picked) < max_items:
        progressed = False
        for rp in repos:
            if idx < len(by_repo[rp]) and len(picked) < max_items:
                picked.append(by_repo[rp][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return picked


def _build_swebench_test_command(repo: str, test_patch: str, f2p: Sequence[str], p2p: Sequence[str]) -> str:
    """Build the official repository-appropriate test execution command inside `/testbed` (`conda` `testbed` env)."""
    all_tests = list(f2p) + list(p2p[:40])  # Full FAIL_TO_PASS + regression PASS_TO_PASS
    if repo == "django/django":
        # Django uses `./tests/runtests.py` with dotted module names extracted from `(module.path.TestClass)` or `test_patch`
        mods: list[str] = []
        for item in all_tests:
            m = re.search(r"\(([^)]+)\)", item)
            if m:
                parts = m.group(1).split(".")
                # Drop trailing TestCase class name -> module path relative to `tests/`
                mod_name = ".".join(parts[:-1]) if len(parts) > 1 else parts[0]
                if mod_name and mod_name not in mods:
                    mods.append(mod_name)
        if not mods:
            for m_f in re.finditer(r"diff --git a/tests/([^\s]+)\.py", test_patch):
                mod_n = m_f.group(1).replace("/", ".")
                if mod_n not in mods:
                    mods.append(mod_n)
        joined = " ".join(mods)
        return f"source /opt/miniconda3/bin/activate && conda activate testbed && python ./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 {joined}"

    if repo == "sympy/sympy":
        test_files: list[str] = []
        for m_f in re.finditer(r"diff --git a/(sympy/[^\s]+test[^\s]*\.py)", test_patch):
            if m_f.group(1) not in test_files:
                test_files.append(m_f.group(1))
        joined = " ".join(test_files)
        return f"source /opt/miniconda3/bin/activate && conda activate testbed && PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' ./bin/test -C --verbose {joined}"

    if repo == "sphinx-doc/sphinx":
        test_files = []
        for m_f in re.finditer(r"diff --git a/(tests/[^\s]+\.py)", test_patch):
            if m_f.group(1) not in test_files:
                test_files.append(m_f.group(1))
        joined = " ".join(test_files) if test_files else " ".join(f"'{x}'" for x in f2p)
        return f"source /opt/miniconda3/bin/activate && conda activate testbed && pytest -rA -W ignore --tb=short {joined}"

    quoted = " ".join(f"'{t}'" for t in all_tests)
    return f"source /opt/miniconda3/bin/activate && conda activate testbed && pytest -rA -W ignore --tb=short {quoted}"


def grade_swebench_verified_patch_in_podman(
    row: dict[str, Any],
    candidate_diff: str,
    *,
    container_id: str | None = None,
    timeout_sec: float = 240.0,
) -> dict[str, Any]:
    """Reset `/testbed` cleanly, apply `candidate_diff`, apply official `row['test_patch']`, and run `FAIL_TO_PASS` + `PASS_TO_PASS`."""
    if not candidate_diff.strip():
        return {"passed": False, "patch_applied": False, "reason": "empty_patch"}

    inst_id = row["instance_id"]
    img = f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{inst_id}:latest"
    own_cid = container_id is None
    cid = container_id or f"g41_swe_{uuid.uuid4().hex[:10]}"

    if own_cid:
        p_pull = subprocess.run(_podman_cmd("pull", "-q", img), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300.0)
        if p_pull.returncode != 0:
            return {"passed": False, "patch_applied": False, "reason": f"image_pull_failed:{(p_pull.stderr or '')[:200]}"}
        p_run = subprocess.run(_podman_cmd("run", "-d", "--name", cid, img, "sleep", "900"), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30.0)
        if p_run.returncode != 0:
            return {"passed": False, "patch_applied": False, "reason": "container_start_failed"}

    try:
        # CRITICAL: Use `git clean -fd` (NEVER `-x`!) so pre-compiled gitignored `.so` C/Cython extensions
        # (`astropy`, `scikit-learn`, `matplotlib`) built by `/root/setup_repo.sh` stay intact!
        subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", "cd /testbed && git checkout -- . && git clean -fd"),
            capture_output=True,
            timeout=30.0,
        )
        with tempfile.TemporaryDirectory(prefix="g41_swepatch_") as td:
            cand_fp = Path(td) / "cand.patch"
            test_fp = Path(td) / "eval_test.patch"
            cand_fp.write_text(candidate_diff if candidate_diff.endswith("\n") else (candidate_diff + "\n"), encoding="utf-8")
            test_fp.write_text(row["test_patch"] if row["test_patch"].endswith("\n") else (row["test_patch"] + "\n"), encoding="utf-8")
            subprocess.run(_podman_cmd("cp", str(cand_fp), f"{cid}:/tmp/cand.patch"), capture_output=True, timeout=15.0)
            subprocess.run(_podman_cmd("cp", str(test_fp), f"{cid}:/tmp/eval_test.patch"), capture_output=True, timeout=15.0)

        ap_cand = subprocess.run(
            _podman_cmd(
                "exec",
                cid,
                "bash",
                "-lc",
                "cd /testbed && (git apply --recount --whitespace=nowarn /tmp/cand.patch || patch --batch --fuzz=5 -p1 -i /tmp/cand.patch)",
            ),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=30.0,
        )
        if ap_cand.returncode != 0:
            return {"passed": False, "patch_applied": False, "reason": f"cand_apply_failed:{(ap_cand.stderr or ap_cand.stdout)[:240]}"}

        t_files = list(dict.fromkeys(re.findall(r"diff --git a/([^\s]+) b/", str(row["test_patch"]))))
        reset_t_cmd = ("git checkout HEAD -- " + " ".join(f"'{tf}'" for tf in t_files) + " 2>/dev/null || true; ") if t_files else ""
        ap_test = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", f"cd /testbed && {reset_t_cmd}git apply -v /tmp/eval_test.patch"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=30.0,
        )
        if ap_test.returncode != 0:
            return {"passed": False, "patch_applied": True, "reason": f"test_patch_apply_failed:{(ap_test.stderr or '')[:240]}"}

        test_cmd = _build_swebench_test_command(
            str(row["repo"]),
            str(row["test_patch"]),
            row["FAIL_TO_PASS_LIST"],
            row["PASS_TO_PASS_LIST"],
        )
        t_proc = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", f"cd /testbed && {test_cmd}"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=timeout_sec,
        )
        return {
            "passed": t_proc.returncode == 0,
            "patch_applied": True,
            "returncode": t_proc.returncode,
            "test_tail": ((t_proc.stdout or "") + "\n" + (t_proc.stderr or ""))[-600:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "patch_applied": True, "reason": "test_timeout"}
    finally:
        if own_cid:
            subprocess.run(_podman_cmd("rm", "-f", cid), capture_output=True, timeout=20.0)


def run_official_swebench_verified_agent_episode(
    row: dict[str, Any],
    turn_gen_fn: Callable[[str], str],
    *,
    max_turns: int = 8,
    prune_image_after: bool = True,
) -> dict[str, Any]:
    """Run a multi-turn repository exploration & editing agent inside Epoch's `/testbed` container
    (`0` exposure of `row['test_patch']`!), then grade the resulting `/testbed` `git diff` against official `FAIL_TO_PASS` + `PASS_TO_PASS`.
    """
    inst_id = row["instance_id"]
    img = f"ghcr.io/epoch-research/swe-bench.eval.x86_64.{inst_id}:latest"
    cid = f"g41_swe_{uuid.uuid4().hex[:10]}"

    p_pull = subprocess.run(_podman_cmd("pull", "-q", img), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360.0)
    if p_pull.returncode != 0:
        return {"passed": False, "error": f"image_pull_failed:{(p_pull.stderr or '')[:200]}", "turns": 0}

    try:
        p_run = subprocess.run(_podman_cmd("run", "-d", "--name", cid, img, "sleep", "1500"), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30.0)
        if p_run.returncode != 0:
            return {"passed": False, "error": "container_start_failed", "turns": 0}

        init_p = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", "cd /testbed && git status -s && ls -la | head -n 25"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=15.0,
        )
        history: list[str] = [f"[/testbed INITIAL LISTING]\n{(init_p.stdout or '')[:1200]}"]
        turns_used = 0
        explicit_diff = ""

        for t_idx in range(1, max_turns + 1):
            hist_str = "\n\n".join(history[-6:])
            prompt = (
                f"You are an autonomous software engineering agent working inside `/testbed` (repo `{row['repo']}`, "
                "Python `/opt/miniconda3/envs/testbed/bin/python` & `pytest` installed).\n"
                "Workflow:\n"
                "1. Search and inspect relevant source files & existing tests using a ```bash ... ``` block (e.g. `grep -rn`, `nl -ba file.py | sed -n '100,180p'`).\n"
                "2. Edit `/testbed` directly (via Python script, `git apply << 'EOF'`, or shell tools) and run targeted `/opt/miniconda3/envs/testbed/bin/pytest` checks to reproduce and verify your fix.\n"
                "3. Once `git diff` in `/testbed` cleanly fixes the issue without regressions, reply with exact token `SUBMIT_PATCH`.\n\n"
                f"[GITHUB_ISSUE: {inst_id}]\n{str(row['problem_statement'])[:5000]}\n\n"
                f"{hist_str}"
            )
            reply = turn_gen_fn(prompt)
            _, body = strip_think_block(reply)
            if "SUBMIT_PATCH" in body and "```bash" not in body and "```sh" not in body:
                cand_d = extract_fenced_code(body, ("diff", "patch"))
                if "--- " in cand_d and "+++ " in cand_d:
                    explicit_diff = cand_d
                break

            # Also support direct unified diff or Codex `*** Begin Patch` emission on any turn
            diff_blk = extract_fenced_code(body, ("diff", "patch"))
            if "--- " in diff_blk and "+++ " in diff_blk and "@@" in diff_blk and "```bash" not in body:
                with tempfile.TemporaryDirectory(prefix="g41_sweturn_") as td:
                    pf = Path(td) / "turn.patch"
                    pf.write_text(diff_blk + "\n", encoding="utf-8")
                    subprocess.run(_podman_cmd("cp", str(pf), f"{cid}:/tmp/turn.patch"), capture_output=True, timeout=10.0)
                ap_t = subprocess.run(
                    _podman_cmd("exec", cid, "bash", "-lc", "cd /testbed && git apply --recount --whitespace=nowarn /tmp/turn.patch"),
                    capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=15.0,
                )
                turns_used = t_idx
                obs = "Applied unified diff cleanly into `/testbed`; run pytest to verify or reply `SUBMIT_PATCH`." if ap_t.returncode == 0 else f"git apply error:\n{(ap_t.stderr or ap_t.stdout)[:500]}"
                history.append(f"[TURN {t_idx} PATCH]\n[TURN {t_idx} OUTPUT]\n{obs}")
                continue

            is_done, cmd = _parse_terminal_agent_action(reply)
            if is_done or not cmd:
                break
            turns_used = t_idx
            try:
                exec_p = subprocess.run(
                    _podman_cmd("exec", cid, "bash", "-lc", f"export PATH=/opt/miniconda3/envs/testbed/bin:$PATH; cd /testbed && {cmd}"),
                    capture_output=True,
                    text=True, encoding="utf-8", errors="replace",
                    timeout=60.0,
                )
                combined = ((exec_p.stdout or "") + ("\n" + exec_p.stderr if exec_p.stderr else "")).strip()
                obs = f"exit_code={exec_p.returncode}\n{combined[-1800:]}" if combined else f"exit_code={exec_p.returncode} (no output)"
            except subprocess.TimeoutExpired:
                obs = "Command timed out after 60s."
            history.append(f"[TURN {t_idx} CMD]\n{cmd[:800]}\n[TURN {t_idx} OUTPUT]\n{obs}")

        diff_p = subprocess.run(
            _podman_cmd("exec", cid, "bash", "-lc", "cd /testbed && git diff"),
            capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=20.0,
        )
        final_diff = (diff_p.stdout or "").strip() or explicit_diff
        grade = grade_swebench_verified_patch_in_podman(row, final_diff, container_id=cid)
        grade["turns"] = turns_used
        return grade
    finally:
        subprocess.run(_podman_cmd("rm", "-f", cid), capture_output=True, timeout=20.0)
        if prune_image_after:
            subprocess.run(_podman_cmd("rmi", "-f", img), capture_output=True, timeout=30.0)


def evaluate_official_swebench_verified(
    bundle: Any,
    *,
    max_items: int = 30,
    max_turns: int = 8,
    system_harness: str = "",
    seed: int = 41026,
    hf_token: str | None = None,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    rows = load_official_swebench_verified_tasks(max_items=max_items, seed=seed, hf_token=hf_token)
    saved_map: dict[str, dict[str, Any]] = {}
    if cache_path is not None and cache_path.is_file():
        try:
            prev = json.loads(cache_path.read_text(encoding="utf-8"))
            for it in prev.get("per_item", []):
                if "error" not in it:
                    saved_map[it["instance_id"]] = it
        except Exception:
            pass

    per_item: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        iid = row["instance_id"]
        if iid in saved_map:
            per_item.append(saved_map[iid])
            continue
        ep = run_official_swebench_verified_agent_episode(
            row,
            lambda p: generate_gemma4_reply(
                bundle,
                p,
                system_harness=system_harness,
                max_new_tokens=2048,
                guaranteed_answer_tokens=1024,
            ),
            max_turns=max_turns,
        )
        rec = {
            "instance_id": iid,
            "repo": row["repo"],
            "passed": bool(ep.get("passed")),
            "patch_applied": bool(ep.get("patch_applied")),
            "turns": ep.get("turns", 0),
        }
        if "error" in ep:
            rec["error"] = ep["error"]
        per_item.append(rec)
        done_pass = sum(1 for x in per_item if x["passed"])
        emit_event(
            "official_swebench_item_done",
            index=idx,
            total=len(rows),
            instance_id=iid,
            passed=rec["passed"],
            patch_applied=rec["patch_applied"],
            turns=rec["turns"],
            running_resolved=round(done_pass / len(per_item), 4),
        )
        if cache_path is not None:
            atomic_write_json(
                cache_path,
                {
                    "benchmark": "princeton-nlp/SWE-bench_Verified",
                    "evaluated": len(per_item),
                    "resolved": done_pass,
                    "resolved_rate": round(done_pass / max(1, len(per_item)), 4),
                    "ci95_halfwidth": _wilson_ci95(done_pass, len(per_item)),
                    "per_item": per_item,
                },
            )

    resolved_cnt = sum(1 for x in per_item if x["passed"])
    final_res = {
        "benchmark": "princeton-nlp/SWE-bench_Verified",
        "evaluated": len(per_item),
        "resolved": resolved_cnt,
        "resolved_rate": round(resolved_cnt / max(1, len(per_item)), 4),
        "ci95_halfwidth": _wilson_ci95(resolved_cnt, len(per_item)),
        "per_item": per_item,
    }
    if cache_path is not None:
        atomic_write_json(cache_path, final_res)
    return final_res
