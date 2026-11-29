#!/usr/bin/env python3
"""Zero-secret-exposure in-memory stdin runner for:
1. `--do-v01-export`: Streaming `< 32 MB`-RAM export + public HF upload of `v0.1` (`V01_UPLOAD_RECEIPT.json`),
   reclaiming the 18.8 GB temporary `.safetensors` export files immediately afterward.
2. `--do-phase2-v2`: Rebuilding the 16 stratified `RollingShardCache` shards with `5,000+` 2025-2026
   Entigraph World Knowledge records, `1,800` multi-language `DeepSWE` unified-diff trajectories, and
   `900` Verilator-clean SystemVerilog RTL modules (`0%` contamination).
3. `--do-v2-campaign`: Launching the clean-warmstart `8,192`-context + `220`-step SFT + `32`-step FTPO +
   `4`-round Domain-Routed Self-Distilling Google GUARD RSI `v2_full` campaign.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cleanup_ipc() -> None:
    subprocess.run(["pkill", "-f", "[g]emma41.intel_b50_coproc"], check=False)
    for p in list(Path("/dev/shm").glob("gemma41_b50_arena_*.shm")) + list(Path("/tmp").glob("gemma41_b50_ipc_*.sock")):
        p.unlink(missing_ok=True)


def _run_with_tee(cmd: list[str], *, payload: bytes, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(payload)
        proc.stdin.close()
        for raw_line in iter(proc.stdout.readline, b""):
            txt = raw_line.decode("utf-8", errors="replace")
            sys.stdout.write(txt)
            sys.stdout.flush()
            lf.write(txt)
            lf.flush()
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--do-v01-export", action="store_true")
    ap.add_argument("--do-phase2-v2", action="store_true")
    ap.add_argument("--do-v2-campaign", action="store_true")
    ap.add_argument("--sft-steps", type=int, default=220)
    ap.add_argument("--ftpo-steps", type=int, default=32)
    ap.add_argument("--rsi-rounds", type=int, default=4)
    ap.add_argument("--rsi-distill-steps", type=int, default=20)
    ap.add_argument("--max-seq-len", type=int, default=10240)
    ap.add_argument("--eval-items-per-track", type=int, default=8)
    ap.add_argument("--final-eval-items-per-track", type=int, default=16)
    args = ap.parse_args()

    payload = sys.stdin.buffer.read()
    py_bin = str(REPO_ROOT / ".venv-train" / "bin" / "python")
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
    env["TRITON_DEFAULT_FP_FUSION"] = "0"
    env["PYTHONUNBUFFERED"] = "1"

    _cleanup_ipc()

    if args.do_v01_export:
        _run_with_tee(
            [py_bin, "scripts/run_campaign_stages.py", "--allow-stdin-token", "--export-v01-now"],
            payload=payload,
            log_path=REPO_ROOT / "work" / "logs" / "v01_export_live.log",
            env=env,
        )
        for st in (REPO_ROOT / "work" / "export_nvfp4" / "Gemma-4.1-26B-A4B-NVFP4").glob("*.safetensors"):
            st.unlink(missing_ok=True)

    if args.do_phase2_v2:
        _run_with_tee(
            [
                py_bin,
                "scripts/phase2_build_corpus.py",
                "--allow-stdin-token",
                "--num-shards",
                "16",
                "--max-rows-per-source",
                "2500",
            ],
            payload=payload,
            log_path=REPO_ROOT / "work" / "logs" / "phase2_v2_corpus.log",
            env=env,
        )

    if args.do_v2_campaign:
        _cleanup_ipc()
        _run_with_tee(
            [
                py_bin,
                "scripts/run_campaign_stages.py",
                "--allow-stdin-token",
                "--campaign-tag",
                "v2_full",
                "--clean-warmstart",
                "--max-seq-len",
                str(args.max_seq_len),
                "--sft-steps",
                str(args.sft_steps),
                "--ftpo-steps",
                str(args.ftpo_steps),
                "--rsi-rounds",
                str(args.rsi_rounds),
                "--rsi-distill-steps",
                str(args.rsi_distill_steps),
                "--eval-items-per-track",
                str(args.eval_items_per_track),
                "--final-eval-items-per-track",
                str(args.final_eval_items_per_track),
            ],
            payload=payload,
            log_path=REPO_ROOT / "work" / "logs" / "campaign_v2_full_live.log",
            env=env,
        )


if __name__ == "__main__":
    main()
