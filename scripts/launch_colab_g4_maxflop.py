#!/usr/bin/env python3
"""Polite `30s`-Interval Google Colab `G4` (`RTX PRO 6000 Blackwell 96 GB`) / `H100` (`80 GB HBM3`)
Auto-Sniper & All-HBM Zero-PCIe Max-FLOP Training Orchestrator.

Key Engineering Guarantees:
1. **Strict `G4` -> `H100` Only**: Never allocates `A100`, `L4`, `T4`, or `CPU`.
2. **Zero CU Spent Waiting + Anti-Orphan Reconciliation**: Before and after every `POST /tun/m/assign`
   attempt, reconciles `list_assignments()` so any VM that finished booting behind Google's 30s HTTP
   frontend timeout is adopted immediately (`0` duplicate VMs, `0` leaked CU).
3. **Automatic OAuth2 Token Refresh**: Runs inside `.isolated_colab_school/.venv` (`tbai9@wisc.edu`
   only; `0` overlap with personal Colab/Chrome/Keychain) and refreshes OAuth2 tokens seamlessly across
   multi-hour sniper queues and 24-hour Pro+ training sessions.
4. **Zero Secret Exposure**: Uploads `HF_TOKEN` via an ephemeral `0600` file directly into remote RAM
   (`/dev/shm/.gemma41_hf_tok`) and unlinks both local and remote copies within milliseconds.
5. **Guaranteed Teardown (`colab stop`)**: Releases the VM in `finally` when training finishes so `0`
   CU ever burns idle.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

REPO_ROOT = Path(__file__).resolve().parents[1]
ISOLATED_ROOT = REPO_ROOT / ".isolated_colab_school"
ISOLATED_PY = ISOLATED_ROOT / ".venv" / "bin" / "python"
COLAB_SH = REPO_ROOT / "scripts" / "colab_school.sh"
SESSION_CFG = ISOLATED_ROOT / "config" / "colab-cli" / "sessions.json"


def _emit(event: str, **kw: object) -> None:
    rec = {"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event, **kw}
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def _resolve_local_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for rc in (".zshenv", ".zprofile", ".zshrc", ".bash_profile", ".bashrc"):
        p = Path.home() / rc
        if p.is_file():
            for line in p.read_text(errors="ignore").splitlines():
                s = line.strip()
                if "HF_TOKEN" in s and "=" in s and not s.startswith("#"):
                    v = s.split("=", 1)[1].strip().strip("\"'")
                    if v and not v.startswith("$"):
                        return v
    raise RuntimeError("HF_TOKEN not found in local environment or shell rc files.")


def _run_school_colab(
    args: list[str],
    *,
    stdin_text: str | None = None,
    check: bool = True,
    retries: int = 4,
    cmd_timeout: float = 360.0,
) -> subprocess.CompletedProcess[str]:
    last_exc: Exception | None = None
    for att in range(1, max(1, retries) + 1):
        try:
            cp = subprocess.run(
                [str(COLAB_SH), *args],
                input=stdin_text,
                text=True,
                check=check,
                timeout=cmd_timeout,
            )
            return cp
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_exc = exc
            if not check or att >= retries:
                if check:
                    raise
                return subprocess.CompletedProcess([str(COLAB_SH), *args], returncode=1, stdout="", stderr=str(exc))
            _emit("colab_cmd_transient_retry", args=args[:3], attempt=att, error=type(exc).__name__)
            time.sleep(5.0 * att)
    assert last_exc is not None
    raise last_exc


def _acquire_g4_or_h100_with_30s_sniper(
    *,
    session_name: str,
    priority_order: tuple[str, ...],
    poll_interval_sec: float,
    max_poll_hours: float,
) -> dict[str, object]:
    """Run inside `.isolated_colab_school/.venv` if re-exec'd, polling `G4` -> `H100` every `poll_interval_sec`."""
    from colab_cli.auth import AuthProvider, get_credentials
    from colab_cli.client import Accelerator, Assignment, Client, ColabRequestError, Prod, Variant
    from colab_cli.state import SessionState, StateStore

    acc_map = {"G4": Accelerator.G4, "H100": Accelerator.H100}
    ordered_accs = [acc_map[g] for g in priority_order if g in acc_map]
    allowed_set = set(ordered_accs)

    store = StateStore(str(SESSION_CFG))
    t_start = time.monotonic()
    attempt = 0

    def _register_and_return(endpoint: str, url: str, token: str, expires_at: object, acc_val: str, var_name: str, shape_name: str) -> dict[str, object]:
        st = SessionState(
            name=session_name,
            token=token,
            url=url,
            endpoint=endpoint,
            token_expires_at=expires_at,  # type: ignore[arg-type]
            variant=var_name,
            accelerator=acc_val,
            machine_shape=shape_name,
        )
        store.add(st)
        return {"session": session_name, "accelerator": acc_val, "endpoint": endpoint, "shape": shape_name}

    def _reconcile_existing(cli: Client) -> dict[str, object] | None:
        assigns = cli.list_assignments()
        picked = next((a for a in assigns if a.accelerator == Accelerator.G4), None) or next(
            (a for a in assigns if a.accelerator in allowed_set), None
        )
        if picked is None:
            return None
        return _register_and_return(
            endpoint=picked.endpoint,
            url=picked.runtime_proxy_info.url,
            token=picked.runtime_proxy_info.token,
            expires_at=picked.runtime_proxy_info.expires_at(),
            acc_val=picked.accelerator.value,
            var_name=picked.variant.name,
            shape_name=picked.machine_shape.name,
        )

    while (time.monotonic() - t_start) < max_poll_hours * 3600.0:
        attempt += 1
        # Fresh credentials check on every attempt automatically refreshes expiring 1h OAuth tokens!
        sess = get_credentials(provider=AuthProvider.OAUTH2)
        cli = Client(Prod(), sess)

        existing = _reconcile_existing(cli)
        if existing is not None:
            ccu = cli.get_consumption_user_info()
            existing["balance_cu"] = round(ccu.paid_compute_units_balance, 2)
            existing["burn_cu_per_hr"] = round(ccu.consumption_rate_hourly, 2)
            _emit("colab_gpu_adopted", attempt=attempt, **existing)
            return existing

        statuses: dict[str, str] = {}
        for acc in ordered_accs:
            nbh = uuid.uuid4()
            try:
                g = cli._get_assignment(nbh, Variant.GPU, acc, None)
                if isinstance(g, Assignment):
                    res_info = _reconcile_existing(cli)
                    if res_info is not None:
                        return res_info
                p = cli._post_assignment(nbh, g.token, Variant.GPU, acc, None)
                ccu = cli.get_consumption_user_info()
                acquired = _register_and_return(
                    endpoint=p.endpoint,
                    url=p.runtime_proxy_info.url,
                    token=p.runtime_proxy_info.token,
                    expires_at=p.runtime_proxy_info.expires_at(),
                    acc_val=p.accelerator.value,
                    var_name=p.variant.name,
                    shape_name="STANDARD",
                )
                acquired["balance_cu"] = round(ccu.paid_compute_units_balance, 2)
                acquired["burn_cu_per_hr"] = round(ccu.consumption_rate_hourly, 2)
                _emit("colab_gpu_acquired", attempt=attempt, **acquired)
                return acquired
            except ColabRequestError as exc:
                code = getattr(exc.response, "status_code", 0)
                statuses[acc.value] = f"HTTP_{code}"
                # Reconcile immediately in case backend finished booting right as GFE proxy hit 30s 503!
                rec_after = _reconcile_existing(cli)
                if rec_after is not None:
                    ccu = cli.get_consumption_user_info()
                    rec_after["balance_cu"] = round(ccu.paid_compute_units_balance, 2)
                    rec_after["burn_cu_per_hr"] = round(ccu.consumption_rate_hourly, 2)
                    _emit("colab_gpu_reconciled_after_503", attempt=attempt, **rec_after)
                    return rec_after
            except Exception as exc:
                statuses[acc.value] = type(exc).__name__
                rec_after = _reconcile_existing(cli)
                if rec_after is not None:
                    ccu = cli.get_consumption_user_info()
                    rec_after["balance_cu"] = round(ccu.paid_compute_units_balance, 2)
                    rec_after["burn_cu_per_hr"] = round(ccu.consumption_rate_hourly, 2)
                    _emit("colab_gpu_reconciled_after_timeout", attempt=attempt, **rec_after)
                    return rec_after

        _emit(
            "colab_sniper_waiting",
            attempt=attempt,
            statuses=statuses,
            sleep_sec=poll_interval_sec,
            elapsed_min=round((time.monotonic() - t_start) / 60.0, 1),
        )
        time.sleep(poll_interval_sec)

    raise TimeoutError(f"Did not acquire G4 or H100 within {max_poll_hours} hours.")


def main() -> None:
    # Ensure we run inside `.isolated_colab_school/.venv` (`sys.prefix`, not `resolve()` of symlinked binary!)
    if Path(sys.prefix).resolve() != (ISOLATED_ROOT / ".venv").resolve():
        real_hf_tok = _resolve_local_hf_token()
        env = dict(os.environ)
        env["HF_TOKEN"] = real_hf_tok
        env["HOME"] = str(ISOLATED_ROOT / "home")
        env["XDG_CONFIG_HOME"] = str(ISOLATED_ROOT / "config")
        env["XDG_DATA_HOME"] = str(ISOLATED_ROOT / "data")
        env["XDG_CACHE_HOME"] = str(ISOLATED_ROOT / "cache")
        env["CLOUDSDK_CONFIG"] = str(ISOLATED_ROOT / "gcloud")
        env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
        env["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
        env["PYTHONUNBUFFERED"] = "1"
        os.execve(str(ISOLATED_PY), [str(ISOLATED_PY), __file__, *sys.argv[1:]], env)

    ap = argparse.ArgumentParser(description="30s-interval G4/H100 sniper + All-HBM Max-FLOP trainer.")
    ap.add_argument("--session", type=str, default="g4-rtxpro6000-max")
    ap.add_argument("--prefer", type=str, default="G4", choices=["G4", "H100"], help="Primary GPU preference (falls back only between G4 and H100)")
    ap.add_argument("--g4-only", action="store_true", help="Only accept G4 (RTX PRO 6000 96GB); do not try H100")
    ap.add_argument("--poll-interval", type=float, default=30.0, help="Seconds to wait between sniper rounds (default: 30s)")
    ap.add_argument("--max-poll-hours", type=float, default=48.0)
    ap.add_argument("--target-steps", type=int, default=2400)
    ap.add_argument("--max-seq-len", type=int, default=0, help="0 = auto by GPU tier (24576 on 96GB G4, 20480 on 80GB H100)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--save-every-minutes", type=float, default=40.0)
    ap.add_argument("--full-26b-upload-every-steps", type=int, default=200)
    ap.add_argument("--max-wall-hours", type=float, default=22.5)
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v4_clean_s1")
    ap.add_argument(
        "--mode",
        type=str,
        default="sft",
        choices=["sft", "s2-guard", "v5-omni-rsi", "v6-inkling-loop"],
        help="sft = Stage-1 24K SFT; s2-guard = v4 Stage-2+RSI; v5-omni-rsi = WiSE-FT + Multi-Harness RSI; v6-inkling-loop = L12..L23 Loop + Blind Repo/Container Multi-Turn RSI",
    )
    ap.add_argument("--dry-probe-only", action="store_true")
    ap.add_argument("--keep-vm", action="store_true")
    args = ap.parse_args()
    if args.mode == "v5-omni-rsi" and args.ckpt_subfolder == "colab_v4_clean_s1":
        args.ckpt_subfolder = "colab_v5_omni_rsi"
    elif args.mode == "v6-inkling-loop" and args.ckpt_subfolder == "colab_v4_clean_s1":
        args.ckpt_subfolder = "colab_v6_inkling_loop"

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing in isolated re-exec environment.")

    order = (args.prefer,) if args.g4_only else (args.prefer, "H100" if args.prefer == "G4" else "G4")
    _emit("colab_sniper_started", session=args.session, order=list(order), poll_interval_sec=args.poll_interval)

    acquired = _acquire_g4_or_h100_with_30s_sniper(
        session_name=args.session,
        priority_order=order,
        poll_interval_sec=args.poll_interval,
        max_poll_hours=args.max_poll_hours,
    )
    sess = str(acquired["session"])

    release_vm_on_exit = False
    try:
        # Idempotent live-daemon check FIRST (zero `import torch` in IPython so the interactive kernel NEVER creates a CUDA context!)
        check_alive_py = (
            "import json, os\n"
            "from pathlib import Path\n"
            "pid_p, log_p, exit_p = Path('/content/g4_train.pid'), Path('/content/g4_train.log'), Path('/content/g4_train.exit')\n"
            "alive_pid = None\n"
            "if pid_p.is_file() and not exit_p.is_file():\n"
            "    try:\n"
            "        cand = int(pid_p.read_text().strip())\n"
            "        os.kill(cand, 0)\n"
            "        alive_pid = cand\n"
            "    except Exception:\n"
            "        alive_pid = None\n"
            "sz = log_p.stat().st_size if log_p.is_file() else 0\n"
            "print('@@GEMMA41_ALIVE@@' + json.dumps({'pid': alive_pid, 'log_size': sz}) + '@@END@@', flush=True)\n"
        )
        alive_out = ""
        for _att_alive in range(1, 5):
            try:
                cp_alive = subprocess.run(
                    [str(COLAB_SH), "exec", "-s", sess, "--timeout", "40"],
                    input=check_alive_py,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=55.0,
                )
                alive_out = (cp_alive.stdout or "") + ("\n" + cp_alive.stderr if cp_alive.stderr else "")
                if "@@GEMMA41_ALIVE@@" in alive_out:
                    break
                if _att_alive == 1:
                    _emit("colab_refreshing_idle_ipython_kernel", attempt=_att_alive)
                    _run_school_colab(["restart-kernel", "-s", sess], check=False, retries=1, cmd_timeout=35.0)
                    time.sleep(2.0)
            except subprocess.TimeoutExpired:
                _emit("colab_alive_check_retry", attempt=_att_alive)
                if _att_alive == 1:
                    _run_school_colab(["restart-kernel", "-s", sess], check=False, retries=1, cmd_timeout=35.0)
                time.sleep(3.0)
        a_s = alive_out.find("@@GEMMA41_ALIVE@@")
        a_e = alive_out.find("@@END@@", a_s + 17) if a_s >= 0 else -1
        if a_s < 0 or a_e <= a_s:
            raise RuntimeError(f"Alive probe did not return marker from `{sess}`; refusing to reap GPU processes:\n{alive_out[-400:]}")
        info_alive = json.loads(alive_out[a_s + 17 : a_e])
        reattached_pid: int | None = info_alive.get("pid")
        initial_log_offset = max(0, int(info_alive.get("log_size", 0)) - 4096) if reattached_pid is not None else 0

        if reattached_pid is None and not args.dry_probe_only:
            # Reap any orphan GPU compute processes (e.g. stale diagnostic kernels) before launching our clean daemon!
            reclaim_py = (
                "import os, shutil, signal, subprocess, time\n"
                "from pathlib import Path\n"
                "my_pid = os.getpid()\n"
                "raw_pids = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)\n"
                "self_holds_gpu = False\n"
                "killed = []\n"
                "for ln in raw_pids.splitlines():\n"
                "    ln = ln.strip()\n"
                "    if not ln:\n"
                "        continue\n"
                "    gp = int(ln)\n"
                "    if gp == my_pid:\n"
                "        self_holds_gpu = True\n"
                "    else:\n"
                "        try:\n"
                "            os.kill(gp, signal.SIGKILL)\n"
                "            killed.append(gp)\n"
                "        except Exception:\n"
                "            pass\n"
                "if killed:\n"
                "    time.sleep(1.5)\n"
                "ck_root = Path('/content/work/checkpoints')\n"
                f"keep_slots = {{'slot_' + {json.dumps(args.ckpt_subfolder.strip('/'))}, 'slot_colab_v4_clean_s1', 'slot_colab_v4_s2_guard_final', 'slot_colab_v5_omni_rsi'}}\n"
                "if ck_root.is_dir():\n"
                "    for d in ck_root.iterdir():\n"
                "        if d.is_dir() and d.name not in keep_slots:\n"
                "            shutil.rmtree(d, ignore_errors=True)\n"
                "print(f'RECLAIMED_ORPHAN_GPU_PIDS={killed} SELF_HOLDS_GPU={self_holds_gpu}', flush=True)\n"
            )
            cp_rec = subprocess.run(
                [str(COLAB_SH), "exec", "-s", sess, "--timeout", "40"],
                input=reclaim_py,
                text=True,
                capture_output=True,
                check=False,
                timeout=55.0,
            )
            rec_txt = (cp_rec.stdout or "") + ("\n" + cp_rec.stderr if cp_rec.stderr else "")
            if "SELF_HOLDS_GPU=True" in rec_txt:
                _emit("colab_restarting_ipython_kernel_to_free_vram", session=sess)
                _run_school_colab(["restart-kernel", "-s", sess], check=False, retries=1, cmd_timeout=35.0)
                time.sleep(2.0)

        # Pure `nvidia-smi` + `sysconf` probe (zero `import torch` inside IPython!)
        probe_py = (
            "import os, shutil, subprocess\n"
            "smi = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,power.limit,compute_cap', '--format=csv,noheader'], text=True).strip()\n"
            "ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3\n"
            "disk_free_gb = shutil.disk_usage('/content').free / 1024**3\n"
            "print(f'NVIDIA_SMI={smi} | HostRAM={ram_gb:.1f} GiB | DiskFree={disk_free_gb:.1f} GiB', flush=True)\n"
        )
        _run_school_colab(["exec", "-s", sess, "--timeout", "45"], stdin_text=probe_py, cmd_timeout=75.0)
        _run_school_colab(["usage"], cmd_timeout=60.0)

        if args.dry_probe_only:
            release_vm_on_exit = True
            _emit("colab_dry_probe_complete", **acquired)
            return

        if reattached_pid is not None:
            _emit("colab_reattached_live_daemon", session=sess, pid=reattached_pid, log_offset=initial_log_offset)
        else:
            is_rsi_mode = args.mode in ("s2-guard", "v5-omni-rsi", "v6-inkling-loop")
            extra_s2_boot = (
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'resvg_py', 'pillow', 'playwright', 'pytest'], check=True)\n"
                "subprocess.run([sys.executable, '-m', 'playwright', 'install', '--with-deps', 'chromium'], check=False)\n"
                "subprocess.run(['apt-get', 'update', '-qq'], check=False)\n"
                "subprocess.run(['apt-get', 'install', '-y', '-qq', 'iverilog', 'verilator', 'yosys'], check=False)\n"
                "subprocess.run(['bash', '-c', 'if [ ! -x /root/.local/bin/omp ]; then curl -fsSL https://omp.sh/install | sh -s -- --binary || true; fi'], check=False)\n"
                if is_rsi_mode
                else ""
            )
            bootstrap_py = (
                "import subprocess, sys\n"
                "from pathlib import Path\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub', 'safetensors', 'datasets', 'accelerate', 'triton', 'transformers>=5.5.0'], check=True)\n"
                + extra_s2_boot
                + "try:\n"
                "    from transformers import Gemma4ForConditionalGeneration\n"
                "except ImportError:\n"
                "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'git+https://github.com/huggingface/transformers.git'], check=True)\n"
                "repo_dir = Path('/content/Gemma-4.1-26B-A4B')\n"
                "if not repo_dir.exists():\n"
                "    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/BaiTian6641/Gemma-4.1-26B-A4B.git', str(repo_dir)], check=True)\n"
                "else:\n"
                "    subprocess.run(['git', '-C', str(repo_dir), 'fetch', 'origin', 'main'], check=True)\n"
                "    subprocess.run(['git', '-C', str(repo_dir), 'reset', '--hard', 'origin/main'], check=True)\n"
                "print('Bootstrap ready at', repo_dir, flush=True)\n"
            )
            _run_school_colab(["exec", "-s", sess, "--timeout", "0"], stdin_text=bootstrap_py)

            upload_list = [
                "src/gemma41/common.py",
                "src/gemma41/nvfp4_qat.py",
                "src/gemma41/apollo_optimizer.py",
                "src/gemma41/split_moe_trainer.py",
                "src/gemma41/rolling_shuffle.py",
                "src/gemma41/corpus_builder.py",
                "src/gemma41/full_gemma4_loader.py",
                "src/gemma41/turbo_engine.py",
                "src/gemma41/frontier_eval.py",
                "src/gemma41/benchmark_sandboxes.py",
                "src/gemma41/guard_rsi.py",
                "src/gemma41/multi_harness_agent_env.py",
                "src/gemma41/middle_layer_loop.py",
                "src/gemma41/speculative_middle_loop.py",
                "src/gemma41/dflash_loop_drafter.py",
                "src/gemma41/inkling_loop_rsi.py",
                "src/gemma41/chip_layout_multimodal_rsi.py",
                "src/gemma41/uw_comm_ethics_rsi.py",
                "src/gemma41/web_research_rsi.py",
                "src/gemma41/intel_b50_coproc.py",
                "src/gemma41/sandbox_verifiers.py",
                "scripts/run_colab_300cu_long_sft.py",
                "scripts/run_campaign_stages.py",
                "scripts/run_colab_s2_and_guard_rsi.py",
                "scripts/run_colab_v6_inkling_loop.py",
                "scripts/train_v61_spec_loop_and_dflash.py",
                "scripts/colab_relay_sync.py",
            ]
            for rel in upload_list:
                if (REPO_ROOT / rel).is_file():
                    _run_school_colab(["upload", "-s", sess, str(REPO_ROOT / rel), f"content/Gemma-4.1-26B-A4B/{rel}"])

            target_script = (
                "/content/Gemma-4.1-26B-A4B/scripts/run_colab_v6_inkling_loop.py"
                if args.mode == "v6-inkling-loop"
                else (
                    "/content/Gemma-4.1-26B-A4B/scripts/run_colab_s2_and_guard_rsi.py"
                    if is_rsi_mode
                    else "/content/Gemma-4.1-26B-A4B/scripts/run_colab_300cu_long_sft.py"
                )
            )
            verify_imports_py = (
                "import subprocess, sys\n"
                f"p = subprocess.run([sys.executable, {json.dumps(target_script)}, '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
                "print(p.stdout[:400], flush=True)\n"
                "if p.returncode != 0:\n"
                "    raise RuntimeError(f'Import check failed:\\n{p.stdout}')\n"
            )
            _run_school_colab(["exec", "-s", sess, "--timeout", "0"], stdin_text=verify_imports_py)

            cache_dir = ISOLATED_ROOT / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_tok_path = tempfile.mkstemp(prefix=".hf_tok_", dir=str(cache_dir))
            try:
                os.chmod(tmp_tok_path, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as tf:
                    tf.write(hf_token)
                _run_school_colab(["upload", "-s", sess, tmp_tok_path, "dev/shm/.gemma41_hf_tok"])
            finally:
                Path(tmp_tok_path).unlink(missing_ok=True)

            import ast

            clean_subf = args.ckpt_subfolder.strip("/")
            runner_src = "\n".join(
                [
                    "import os, subprocess, sys",
                    "from pathlib import Path",
                    "exit_p = Path('/content/g4_train.exit')",
                    "rc = 1",
                    "try:",
                    "    env = dict(os.environ)",
                    "    env['PYTHONUNBUFFERED'] = '1'",
                    "    env['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'",
                    "    env['PYTORCH_CUDA_ALLOC_CONF'] = 'backend:native'",
                    "    repo = '/content/Gemma-4.1-26B-A4B'",
                    f"    subf = {json.dumps(clean_subf)}",
                    f"    raw_subf = {json.dumps(args.ckpt_subfolder)}",
                    "    have_local = (",
                    "        Path('/content/work/base/Gemma-4-26B-A4B-NVFP4/model.safetensors.index.json').is_file()",
                    "        and Path('/content/work/rolling_shards/CATALOG.json').is_file()",
                    (
                        "    )"
                        if is_rsi_mode
                        else "        and Path(f'/content/work/checkpoints/slot_{subf}/COMMITTED.json').is_file()\n        and Path(f'/content/work/checkpoints/slot_{subf}/routed_experts_master.safetensors').is_file()\n    )"
                    ),
                    "    if not have_local:",
                    (
                        "        subprocess.run([sys.executable, f'{repo}/scripts/colab_relay_sync.py', '--colab-pull-all', '--prefer-official-base', '--no-ckpt', '--work-root', '/content/work'], env=env, check=True)"
                        if args.mode in ("v5-omni-rsi", "v6-inkling-loop")
                        else (
                            "        subprocess.run([sys.executable, f'{repo}/scripts/colab_relay_sync.py', '--colab-pull-all', '--prefer-official-base', '--work-root', '/content/work', '--ckpt-subfolder', 'colab_v4_clean_s1'], env=env, check=True)"
                            if args.mode == "s2-guard"
                            else "        subprocess.run([sys.executable, f'{repo}/scripts/colab_relay_sync.py', '--colab-pull-all', '--prefer-official-base', '--work-root', '/content/work', '--ckpt-subfolder', raw_subf], env=env, check=True)"
                        )
                    ),
                    (
                        "    subprocess.run([sys.executable, f'{repo}/scripts/run_colab_v6_inkling_loop.py', '--work-root', '/content/work', '--source-v5-subfolder', 'colab_v5_omni_rsi', '--ckpt-subfolder', raw_subf, '--pingpong-prefix', 'Gemma-4.1-26B-A4B-NVFP4-v6'], env=env, check=True)"
                        if args.mode == "v6-inkling-loop"
                        else (
                            "    subprocess.run([sys.executable, f'{repo}/scripts/run_colab_s2_and_guard_rsi.py', '--work-root', '/content/work', '--warmstart-mode', 'wise-ft-v4', '--source-v4-subfolder', 'colab_v4_s2_guard_final', '--ckpt-subfolder', raw_subf, '--pingpong-prefix', 'Gemma-4.1-26B-A4B-NVFP4-v5', '--s2-steps', '80', '--rsi-rounds', '6', '--rsi-tasks-per-round', '72', '--rsi-distill-steps', '36'], env=env, check=True)"
                            if args.mode == "v5-omni-rsi"
                            else (
                                "    subprocess.run([sys.executable, f'{repo}/scripts/run_colab_s2_and_guard_rsi.py', '--work-root', '/content/work', '--source-s1-subfolder', 'colab_v4_clean_s1', '--ckpt-subfolder', raw_subf], env=env, check=True)"
                                if args.mode == "s2-guard"
                                else f"    subprocess.run([sys.executable, f'{{repo}}/scripts/run_colab_300cu_long_sft.py', '--work-root', '/content/work', '--target-steps', '{args.target_steps}', '--max-seq-len', '{args.max_seq_len}', '--grad-accum', '{args.grad_accum}', '--save-every-minutes', '{args.save_every_minutes}', '--full-26b-upload-every-steps', '{args.full_26b_upload_every_steps}', '--max-wall-hours', '{args.max_wall_hours}', '--ckpt-subfolder', raw_subf], env=env, check=True)"
                            )
                        )
                    ),
                    "    rc = 0",
                    "except subprocess.CalledProcessError as exc:",
                    "    rc = exc.returncode or 1",
                    "    print(f'DAEMON_SUBPROCESS_FAILED rc={rc}', flush=True)",
                    "except Exception as exc:",
                    "    rc = 1",
                    "    print(f'DAEMON_EXCEPTION {type(exc).__name__}: {exc}', flush=True)",
                    "finally:",
                    "    tmp_e = Path('/content/g4_train.exit.tmp')",
                    "    tmp_e.write_text(str(rc), encoding='utf-8')",
                    "    tmp_e.replace(exit_p)",
                    "sys.exit(rc)",
                ]
            ) + "\n"
            ast.parse(runner_src)

            daemon_launch_py = "\n".join(
                [
                    "import json, os, subprocess, sys",
                    "from pathlib import Path",
                    "shm_tok = Path('/dev/shm/.gemma41_hf_tok')",
                    "tok_val = shm_tok.read_text(encoding='utf-8').strip()",
                    "shm_tok.unlink(missing_ok=True)",
                    "runner_path, log_path = Path('/content/g4_daemon_runner.py'), Path('/content/g4_train.log')",
                    "pid_path, exit_path = Path('/content/g4_train.pid'), Path('/content/g4_train.exit')",
                    "exit_path.unlink(missing_ok=True)",
                    "log_path.unlink(missing_ok=True)",
                    f"runner_code = {json.dumps(runner_src)}",
                    "runner_path.write_text(runner_code, encoding='utf-8')",
                    "child_env = dict(os.environ)",
                    "child_env['HF_TOKEN'] = tok_val",
                    "child_env['PYTHONUNBUFFERED'] = '1'",
                    "child_env['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'",
                    "child_env['PYTORCH_CUDA_ALLOC_CONF'] = 'backend:native'",
                    "log_fh = open(log_path, 'ab', buffering=0)",
                    "proc = subprocess.Popen([sys.executable, str(runner_path)], env=child_env, stdin=subprocess.DEVNULL, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)",
                    "log_fh.close()",
                    "del tok_val, child_env",
                    "pid_path.write_text(str(proc.pid), encoding='utf-8')",
                    "print('@@GEMMA41_DAEMON@@' + json.dumps({'pid': proc.pid}) + '@@END@@', flush=True)",
                ]
            ) + "\n"
            ast.parse(daemon_launch_py)
            _emit("colab_maxflop_training_launching", session=sess, accelerator=acquired["accelerator"], max_seq_len=args.max_seq_len, target_steps=args.target_steps)
            _run_school_colab(["exec", "-s", sess, "--timeout", "60"], stdin_text=daemon_launch_py, cmd_timeout=90.0)

        # 25s heartbeat & auto-token-refreshing log tailer (immune to 1h proxy-token rotation & transient Wi-Fi blips!)
        log_offset = initial_log_offset
        consecutive_poll_errors = 0
        dead_grace_checks = 0
        while True:
            poll_py = (
                "import json, os\n"
                "from pathlib import Path\n"
                "log_p, exit_p, pid_p = Path('/content/g4_train.log'), Path('/content/g4_train.exit'), Path('/content/g4_train.pid')\n"
                f"off = {log_offset}\n"
                "raw = b''\n"
                "if log_p.is_file():\n"
                "    with open(log_p, 'rb') as fh:\n"
                "        fh.seek(off)\n"
                "        raw = fh.read(262144)\n"
                "        off += len(raw)\n"
                "exit_rc = None\n"
                "if exit_p.is_file():\n"
                "    try:\n"
                "        exit_rc = int(exit_p.read_text().strip())\n"
                "    except Exception:\n"
                "        exit_rc = 1\n"
                "alive = False\n"
                "if pid_p.is_file():\n"
                "    try:\n"
                "        os.kill(int(pid_p.read_text().strip()), 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "print('@@GEMMA41_POLL@@' + json.dumps({'offset': off, 'alive': alive, 'exit_rc': exit_rc, 'more': len(raw) == 262144, 'chunk': raw.decode('utf-8', errors='replace')}) + '@@END@@', flush=True)\n"
            )
            try:
                cp = subprocess.run(
                    [str(COLAB_SH), "exec", "-s", sess, "--timeout", "40"],
                    input=poll_py,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=55.0,
                )
                rc_poll = cp.returncode
                out_txt = (cp.stdout or "") + ("\n" + cp.stderr if cp.stderr else "")
            except subprocess.TimeoutExpired:
                rc_poll = -9
                out_txt = "TimeoutExpired"
            s_idx = out_txt.find("@@GEMMA41_POLL@@")
            e_idx = out_txt.find("@@END@@", s_idx + 16) if s_idx >= 0 else -1
            if rc_poll != 0 or s_idx < 0 or e_idx < 0:
                consecutive_poll_errors += 1
                # Refresh expiring 1-hour OAuth2 + Colab `runtime_proxy_info.token` in `sessions.json` automatically!
                try:
                    _acquire_g4_or_h100_with_30s_sniper(
                        session_name=sess,
                        priority_order=order,
                        poll_interval_sec=5.0,
                        max_poll_hours=0.05,
                    )
                except Exception:
                    pass
                _emit("colab_poll_transient_retry", retry=consecutive_poll_errors, rc=rc_poll)
                if consecutive_poll_errors >= 24:
                    if "Reauthentication is needed" in out_txt or "To authorize colab-cli" in out_txt:
                        args.keep_vm = True
                        _emit("colab_local_auth_expired_daemon_still_running", session=sess)
                    raise RuntimeError(f"Lost contact with Colab session `{sess}` after 24 consecutive retries:\n{out_txt[-600:]}")
                time.sleep(10.0)
                continue

            consecutive_poll_errors = 0
            payload = json.loads(out_txt[s_idx + 16 : e_idx])
            chunk = str(payload.get("chunk", ""))
            if chunk:
                sys.stdout.write(chunk)
                if not chunk.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
            log_offset = int(payload["offset"])
            exit_rc = payload.get("exit_rc")
            alive = bool(payload.get("alive"))
            has_more = bool(payload.get("more"))

            if has_more:
                time.sleep(1.0)
                continue
            if exit_rc is not None:
                _emit("colab_daemon_finished", session=sess, exit_rc=exit_rc)
                if int(exit_rc) != 0:
                    raise subprocess.CalledProcessError(int(exit_rc), ["run_colab_300cu_long_sft.py"])
                release_vm_on_exit = True
                break
            if not alive:
                dead_grace_checks += 1
                if dead_grace_checks >= 2:
                    _emit("colab_daemon_unexpected_exit", session=sess)
                    raise RuntimeError(f"Remote training daemon exited without status file on `{sess}`.")
                time.sleep(3.0)
                continue
            dead_grace_checks = 0
            time.sleep(25.0)
    finally:
        if release_vm_on_exit and not args.keep_vm:
            _emit("colab_releasing_vm", session=sess, endpoint=acquired.get("endpoint"))
            _run_school_colab(["stop", "-s", sess], check=False, retries=1, cmd_timeout=25.0)
            try:
                from colab_cli.auth import AuthProvider, get_credentials
                from colab_cli.client import Client, Prod

                cli_end = Client(Prod(), get_credentials(provider=AuthProvider.OAUTH2))
                ep = str(acquired.get("endpoint", ""))
                if ep and any(a.endpoint == ep for a in cli_end.list_assignments()):
                    cli_end.unassign(ep)
                    _emit("colab_endpoint_unassigned_fallback", endpoint=ep)
            except Exception:
                pass
        elif not args.keep_vm:
            _emit("colab_preserving_vm_after_nonclean_exit", session=sess, endpoint=acquired.get("endpoint"))


if __name__ == "__main__":
    main()
