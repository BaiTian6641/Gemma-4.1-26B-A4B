#!/usr/bin/env python3
"""SiliconBench-EDA v1.0 CLI Runner, Golden/Mutant Self-Auditor & Public HuggingFace Publisher."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.siliconbench_eda.harness import SiliconBenchSuite


def _resolve_hf_token() -> str:
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    for p in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    for rc in (".zshenv", ".zprofile", ".zshrc", ".bash_profile", ".bashrc"):
        rc_p = Path.home() / rc
        if rc_p.is_file():
            for ln in rc_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = ln.strip()
                if "HF_TOKEN" in s and "=" in s and not s.startswith("#"):
                    raw = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if raw and not raw.startswith("$"):
                        return raw
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="SiliconBench-Omni v2.0 6-Stage Benchmark CLI")
    ap.add_argument("--subset", type=str, default="all", choices=["all", "from_nothing", "foundation", "advanced", "long_horizon", "epic", "omni"])
    ap.add_argument("--list", action="store_true", help="List all tasks grouped by tier")
    ap.add_argument("--verify-golden", action="store_true", help="Run live Verilator+Yosys+Physics self-audit on Starter & Golden")
    ap.add_argument("--export-hf", type=Path, default=None, help="Export HuggingFace dataset splits + README to directory")
    ap.add_argument("--upload-hf", type=str, default="", help="Upload exported dataset as PUBLIC HuggingFace repo (e.g. TassP0lar/SiliconBench-EDA-v1.0)")
    ap.add_argument("--audit-out", type=Path, default=None, help="Optional JSON path to save verification audit receipt")
    args = ap.parse_args()

    suite = SiliconBenchSuite()
    if args.list:
        for t in suite.get_subset(args.subset):
            print(f"[{t['tier']:15s}] {t['id']:45s} | {t['category']:28s} | {t['title']}")
        print(f"\nTotal tasks ({args.subset}): {len(suite.get_subset(args.subset))}")
        return

    audit_receipt: dict[str, Any] | None = None
    if args.verify_golden:
        audit_receipt = suite.verify_golden_and_starter_integrity(args.subset)
        print(json.dumps(audit_receipt["tier_summary"], indent=2))
        print(f"\nIntegrity passed: {audit_receipt['integrity_passed']}/{audit_receipt['total_tasks']} (all_ok={audit_receipt['all_integrity_ok']})")
        for r in audit_receipt["rows"]:
            mark = "OK  " if r["integrity_ok"] else "FAIL"
            print(
                f"  [{mark}] {r['task_id']:44s} | starter_fail={int(r['starter_failed_hidden'])} "
                f"smoke_ok={int(r['smoke_passed_on_buggy'])} golden_ok={int(r['golden_passed'])} | {r['golden_diag'][:90]}"
            )
        if args.audit_out:
            args.audit_out.parent.mkdir(parents=True, exist_ok=True)
            args.audit_out.write_text(json.dumps(audit_receipt, indent=2) + "\n", encoding="utf-8")
        if not audit_receipt["all_integrity_ok"]:
            sys.exit(1)

    if args.export_hf:
        exp = suite.export_hf_dataset(args.export_hf, audit_receipt=audit_receipt)
        print(json.dumps(exp, indent=2))

    if args.upload_hf:
        if not args.export_hf:
            raise SystemExit("--export-hf <dir> is required with --upload-hf")
        tok = _resolve_hf_token()
        if not tok:
            raise SystemExit("HF_TOKEN not found in environment or cache")
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
        api.create_repo(repo_id=args.upload_hf, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=args.upload_hf,
            repo_type="dataset",
            folder_path=str(args.export_hf),
            commit_message="Publish SiliconBench-Omni v2.0 (80 execution-verified 6-stage tasks incl. L0_from_nothing, Multimodal+MCP Custom Gate GDSII/DRC/LVS/PEX, Write-as-You-Go Compaction & 7-Axis Radar)",
        )
        print(f"Uploaded PUBLIC HuggingFace dataset: https://huggingface.co/datasets/{args.upload_hf}")


if __name__ == "__main__":
    main()
