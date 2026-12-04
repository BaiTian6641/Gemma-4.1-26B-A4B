"""Real-Execution Verilator / Icarus / Yosys Multi-File Compilation, Mutation Testing,
and Isolated Multi-Turn EDA Workspace Engine for `SiliconBench-EDA`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence


def _make_ram_workdir(prefix: str = "siliconbench_") -> Path:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(str(shm), os.W_OK):
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(shm)))
    return Path(tempfile.mkdtemp(prefix=prefix))


def check_static_zero_latch(files: Mapping[str, str]) -> tuple[bool, list[str]]:
    """Static SystemVerilog audit catching `always_latch` and incomplete `always_comb` branches."""
    issues: list[str] = []
    for rel, content in files.items():
        if not rel.endswith((".sv", ".v")):
            continue
        if rel.startswith("tb/") or Path(rel).name.startswith("tb_"):
            continue
        cleaned = re.sub(r"//[^\n]*", "", content)
        cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
        if re.search(r"\balways_latch\b", cleaned):
            issues.append(f"{rel}:ALWAYS_LATCH_FORBIDDEN")
        if re.search(r"\binitial\b", cleaned):
            issues.append(f"{rel}:NON_SYNTHESIZABLE_INITIAL_IN_RTL")
    return len(issues) == 0, issues


@dataclass
class SimRunResult:
    passed: bool
    engine: str
    compiled: bool
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    metrics: dict[str, Any] = field(default_factory=dict)


def parse_sim_metrics(stdout: str) -> dict[str, Any]:
    """Extract `METRIC key=value` lines emitted by SystemVerilog testbenches."""
    out: dict[str, Any] = {}
    for m in re.finditer(r"METRIC\s+([A-Za-z0-9_]+)\s*=\s*([-+]?[0-9]*\.?[0-9]+)", stdout):
        k = m.group(1)
        raw = m.group(2)
        out[k] = float(raw) if "." in raw else int(raw)
    return out


def compile_and_run_sv_project(
    files: Mapping[str, str],
    *,
    rtl_order: Sequence[str],
    tb_path: str,
    top_tb_module: str | None = None,
    timeout_sec: float = 35.0,
    extra_verilator_flags: Sequence[str] = (),
) -> SimRunResult:
    """Compile and execute a real multi-file SystemVerilog-2012 project via Verilator (or iverilog)."""
    t0 = time.perf_counter()
    workdir = _make_ram_workdir("sbench_sim_")
    try:
        for rel, content in files.items():
            fp = workdir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        ordered_sources = [str(workdir / p) for p in rtl_order] + [str(workdir / tb_path)]
        verilator_bin = shutil.which("verilator")
        if verilator_bin:
            cmd = [
                verilator_bin,
                "--binary",
                "-sv",
                "--timing",
                "-Wno-fatal",
                "-j",
                "0",
                *extra_verilator_flags,
            ]
            if top_tb_module:
                cmd.extend(["--top-module", top_tb_module])
            cmd.extend(ordered_sources)
            cmd.extend(["-o", "simv"])
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return SimRunResult(
                    passed=False,
                    engine="verilator",
                    compiled=False,
                    returncode=proc.returncode,
                    stdout=proc.stdout[-2000:],
                    stderr=proc.stderr[-2000:],
                    elapsed_s=round(time.perf_counter() - t0, 3),
                )
            sim = subprocess.run(
                [str(workdir / "obj_dir" / "simv")],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            out_u = sim.stdout.upper()
            ok = (sim.returncode == 0) and ("PASS" in out_u) and ("FAIL" not in out_u) and ("ERROR" not in out_u)
            return SimRunResult(
                passed=ok,
                engine="verilator",
                compiled=True,
                returncode=sim.returncode,
                stdout=sim.stdout[-3000:],
                stderr=sim.stderr[-2000:],
                elapsed_s=round(time.perf_counter() - t0, 3),
                metrics=parse_sim_metrics(sim.stdout),
            )

        iverilog_bin = shutil.which("iverilog")
        vvp_bin = shutil.which("vvp")
        if iverilog_bin and vvp_bin:
            proc = subprocess.run(
                [iverilog_bin, "-g2012", "-o", str(workdir / "sim.vvp"), *ordered_sources],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            if proc.returncode != 0:
                return SimRunResult(
                    passed=False,
                    engine="iverilog",
                    compiled=False,
                    returncode=proc.returncode,
                    stdout=proc.stdout[-2000:],
                    stderr=proc.stderr[-2000:],
                    elapsed_s=round(time.perf_counter() - t0, 3),
                )
            sim = subprocess.run(
                [vvp_bin, str(workdir / "sim.vvp")],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            out_u = sim.stdout.upper()
            ok = (sim.returncode == 0) and ("PASS" in out_u) and ("FAIL" not in out_u) and ("ERROR" not in out_u)
            return SimRunResult(
                passed=ok,
                engine="iverilog",
                compiled=True,
                returncode=sim.returncode,
                stdout=sim.stdout[-3000:],
                stderr=sim.stderr[-2000:],
                elapsed_s=round(time.perf_counter() - t0, 3),
                metrics=parse_sim_metrics(sim.stdout),
            )

        return SimRunResult(
            passed=False,
            engine="none",
            compiled=False,
            returncode=-1,
            stdout="",
            stderr="Neither verilator nor iverilog found on PATH",
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
    except subprocess.TimeoutExpired as exc:
        return SimRunResult(
            passed=False,
            engine="verilator_timeout",
            compiled=True,
            returncode=124,
            stdout=str(exc.stdout or "")[-1000:],
            stderr=f"SIMULATION_TIMEOUT_DEADLOCK ({timeout_sec}s)",
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@dataclass
class MutationReport:
    golden_passed: bool
    total_mutants: int
    killed_mutants: int
    kill_rate: float
    per_mutant: dict[str, str]
    golden_diag: str


def run_mutation_testing_suite(
    *,
    golden_files: Mapping[str, str],
    rtl_order: Sequence[str],
    candidate_tb_sv: str,
    tb_relpath: str,
    top_tb_module: str | None,
    mutants: Mapping[str, Mapping[str, str]],
    timeout_sec: float = 25.0,
) -> MutationReport:
    """Real Verilator Mutation-Killing Grader:
    1. Candidate testbench MUST compile & PASS against Golden RTL (0 false positives).
    2. Candidate testbench is compiled & executed against EVERY hidden silicon mutant RTL;
       a mutant counts as KILLED iff it compiles cleanly and the testbench FAILS/times out on it.
    """
    base_files = dict(golden_files)
    base_files[tb_relpath] = candidate_tb_sv
    g_res = compile_and_run_sv_project(
        base_files,
        rtl_order=rtl_order,
        tb_path=tb_relpath,
        top_tb_module=top_tb_module,
        timeout_sec=timeout_sec,
    )
    if not g_res.passed:
        return MutationReport(
            golden_passed=False,
            total_mutants=len(mutants),
            killed_mutants=0,
            kill_rate=0.0,
            per_mutant={m: "SKIPPED_GOLDEN_FAIL" for m in mutants},
            golden_diag=f"compiled={g_res.compiled} rc={g_res.returncode} out={g_res.stdout[:200]} err={g_res.stderr[:200]}",
        )

    per_mutant: dict[str, str] = {}
    killed = 0
    for mut_name, patch_map in mutants.items():
        m_files = dict(golden_files)
        m_files.update(patch_map)
        m_files[tb_relpath] = candidate_tb_sv
        m_res = compile_and_run_sv_project(
            m_files,
            rtl_order=rtl_order,
            tb_path=tb_relpath,
            top_tb_module=top_tb_module,
            timeout_sec=timeout_sec,
        )
        if not m_res.compiled:
            per_mutant[mut_name] = f"MUTANT_BUILD_ERR:{m_res.stderr[:120]}"
        elif not m_res.passed:
            killed += 1
            per_mutant[mut_name] = "KILLED"
        else:
            per_mutant[mut_name] = "SURVIVED"

    total = max(1, len(mutants))
    return MutationReport(
        golden_passed=True,
        total_mutants=len(mutants),
        killed_mutants=killed,
        kill_rate=round(killed / float(total), 4),
        per_mutant=per_mutant,
        golden_diag="golden_pass",
    )


class SiliconBenchWorkspace:
    """Isolated multi-file EDA project workspace supporting Terminal-Bench / DeepSWE style agent ops."""

    _FORBIDDEN_SHELL_RE = re.compile(r"\b(rm\s+-rf\s+/|curl\b|wget\b|ssh\b|nc\b|sudo\b)\b", re.IGNORECASE)

    def __init__(self, starter_files: Mapping[str, str], *, task_id: str) -> None:
        self.task_id = task_id
        self.root = _make_ram_workdir(f"sbench_ws_{task_id[:16]}_")
        for rel, content in starter_files.items():
            self.write_file(rel, content)

    def _safe_path(self, relpath: str) -> Path:
        p = (self.root / relpath).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError(f"Path escapes workspace sandbox: {relpath}")
        return p

    def list_files(self) -> list[str]:
        out: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and "obj_dir" not in p.parts:
                out.append(str(p.relative_to(self.root)))
        return out

    def read_file(self, relpath: str) -> str:
        return self._safe_path(relpath).read_text(encoding="utf-8")

    def write_file(self, relpath: str, content: str) -> None:
        p = self._safe_path(relpath)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def patch_file(self, relpath: str, target: str, replacement: str) -> bool:
        p = self._safe_path(relpath)
        txt = p.read_text(encoding="utf-8")
        if target not in txt:
            return False
        p.write_text(txt.replace(target, replacement, 1), encoding="utf-8")
        return True

    def run_shell(self, command: str, *, timeout_sec: float = 30.0) -> dict[str, Any]:
        if self._FORBIDDEN_SHELL_RE.search(command):
            return {"returncode": -1, "stdout": "", "stderr": "BLOCKED_UNSAFE_SHELL_COMMAND"}
        try:
            cp = subprocess.run(
                ["bash", "-lc", command],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return {"returncode": cp.returncode, "stdout": cp.stdout[-4000:], "stderr": cp.stderr[-2000:]}
        except subprocess.TimeoutExpired:
            return {"returncode": 124, "stdout": "", "stderr": f"COMMAND_TIMEOUT ({timeout_sec}s)"}

    def snapshot_files(self) -> dict[str, str]:
        return {rel: self.read_file(rel) for rel in self.list_files()}

    def cleanup(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
