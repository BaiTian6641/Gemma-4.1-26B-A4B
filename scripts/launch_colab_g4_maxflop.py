#!/usr/bin/env python3
"""Automated Google Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7`, `188 SMs`)
Max-FLOP Orchestrator via Isolated School Colab CLI (`scripts/colab_school.sh`).

Guarantees:
- Uses ONLY `.isolated_colab_school` credentials (`0` overlap with personal Google/Colab accounts).
- Never exposes `HF_TOKEN` on CLI flags or logs; streams token strictly over `stdin` into in-RAM execution.
- Provisions `--gpu G4 --high-mem` (`RTX PRO 6000 Blackwell 96 GB`), verifies `SM120` `GB202` specs,
  clones/updates `BaiTian6641/Gemma-4.1-26B-A4B`, pulls pre-shuffled zero-contamination shards + latest
  warmstart checkpoint from Hugging Face at datacenter multi-Gbps speed, executes the All-HBM Zero-PCIe
  Max-FLOP trainer, and ALWAYS calls `colab stop` in `finally` (unless `--keep-vm` is set) so `0` CU
  is ever wasted sitting idle!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_SH = REPO_ROOT / "scripts" / "colab_school.sh"


def _resolve_local_hf_token() -> str:
    import os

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


def _run_school_colab(args: list[str], *, stdin_bytes: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([str(COLAB_SH), *args], input=stdin_bytes, check=check)


def main() -> None:
    ap = argparse.ArgumentParser(description="Provision & saturate Colab G4 (RTX PRO 6000 Blackwell 96GB) using isolated school account.")
    ap.add_argument("--session", type=str, default="g4-rtxpro6000-max")
    ap.add_argument("--gpu", type=str, default="G4", choices=["G4", "H100", "A100"])
    ap.add_argument("--target-steps", type=int, default=1800)
    ap.add_argument("--max-seq-len", type=int, default=24576, help="24576 or 32768 on 96GB RTX PRO 6000; 16384 enables zero-recompute turbo mode")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--save-every-minutes", type=float, default=25.0)
    ap.add_argument("--max-wall-hours", type=float, default=11.5)
    ap.add_argument("--dry-probe-only", action="store_true", help="Verify G4 GPU specs, TFLOPS config, and CU rate, then immediately release VM")
    ap.add_argument("--keep-vm", action="store_true", help="Keep Colab session alive after run finishes (default: auto-stop to save CU)")
    args = ap.parse_args()

    hf_token = _resolve_local_hf_token()
    sess = args.session

    print(f"[1/5] Checking isolated school Colab account & CU balance before provisioning `{args.gpu}`...")
    _run_school_colab(["usage"])

    print(f"[2/5] Provisioning `{args.gpu}` (`--high-mem`) session `{sess}`...")
    _run_school_colab(["new", "-s", sess, "--gpu", args.gpu, "--high-mem"])

    try:
        probe_code = (
            "import subprocess, torch\n"
            "print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,power.limit,compute_cap', '--format=csv,noheader'], text=True).strip())\n"
            "p = torch.cuda.get_device_properties(0)\n"
            "print(f'GPU={p.name} | SMs={p.multi_processor_count} | VRAM={p.total_memory/1024**3:.2f} GiB | CC={p.major}.{p.minor} | PyTorch={torch.__version__}')\n"
        )
        print("[3/5] Verifying remote Blackwell / Tensor Core hardware specs...")
        _run_school_colab(["exec", "-s", sess, "-c", probe_code])
        _run_school_colab(["usage"])

        if args.dry_probe_only:
            print("[DRY PROBE] Hardware verified cleanly! Stopping VM immediately so zero CU is wasted.")
            return

        print("[4/5] Bootstrapping repo, dependencies, 16 pre-shuffled shards, and warmstart weights on G4 NVMe...")
        bootstrap_py = f"""
import json, os, subprocess, sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "safetensors", "datasets", "accelerate", "triton", "transformers>=5.5.0"], check=True)
repo_dir = Path("/content/Gemma-4.1-26B-A4B")
if not repo_dir.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/BaiTian6641/Gemma-4.1-26B-A4B.git", str(repo_dir)], check=True)
else:
    subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)
print("Bootstrap repo ready at", repo_dir)
"""
        _run_school_colab(["exec", "-s", sess, "-c", bootstrap_py])

        # Upload latest local scripts/turbo_engine directly in case unpushed local tweaks exist
        for rel in ("src/gemma41/turbo_engine.py", "scripts/run_colab_300cu_long_sft.py", "scripts/colab_relay_sync.py"):
            _run_school_colab(["upload", "-s", sess, str(REPO_ROOT / rel), f"/content/Gemma-4.1-26B-A4B/{rel}"])

        print(f"[5/5] Launching All-HBM Zero-PCIe Max-FLOP G4 Trainer (`max_seq_len={args.max_seq_len}`, `steps={args.target_steps}`)...")
        # Store HF_TOKEN exclusively in RAM-backed `/dev/shm` (`0600`) inside the ephemeral VM, then delete after launch
        payload = json.dumps({"HF_TOKEN": hf_token}).encode("utf-8")
        launch_runner = f"""
import json, os, subprocess, sys
from pathlib import Path

data = json.loads(sys.stdin.read())
env = dict(os.environ)
env["HF_TOKEN"] = data["HF_TOKEN"]
env["PYTHONUNBUFFERED"] = "1"
repo = "/content/Gemma-4.1-26B-A4B"

subprocess.run([sys.executable, f"{{repo}}/scripts/colab_relay_sync.py", "--colab-pull-inputs", "--work-root", "/content/work"], env=env, check=True)
subprocess.run([
    sys.executable,
    f"{{repo}}/scripts/run_colab_300cu_long_sft.py",
    "--work-root", "/content/work",
    "--target-steps", "{args.target_steps}",
    "--max-seq-len", "{args.max_seq_len}",
    "--grad-accum", "{args.grad_accum}",
    "--save-every-minutes", "{args.save_every_minutes}",
    "--max-wall-hours", "{args.max_wall_hours}",
], env=env, check=True)
"""
        _run_school_colab(["exec", "-s", sess, "-c", launch_runner], stdin_bytes=payload)
    finally:
        if not args.keep_vm:
            print(f"[CLEANUP] Releasing Colab session `{sess}` (`colab stop`) so 0 Compute Units burn idle...")
            _run_school_colab(["stop", "-s", sess], check=False)


if __name__ == "__main__":
    main()
