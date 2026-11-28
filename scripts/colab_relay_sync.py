#!/usr/bin/env python3
"""Zero-Secret-Exposure Relay Sync Utility between Local Workstation (`192.168.8.235`),
Private Hugging Face Repositories, and Google Colab (`300 CU` A100/H100 Long-Horizon Runner).

Modes:
1. `--push-shards`: Upload the 16 pre-shuffled, 0%-contaminated `work/rolling_shards/` JSONL shards +
   `CATALOG.json` to private dataset repo `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-shards` so Colab pulls
   all 36,385 records in ~10s instead of spending 45 minutes rebuilding datasets!
2. `--colab-pull-all`: On Colab startup, pull:
   - Warmstart NVFP4 model (`<hf_user>/Gemma-4.1-26B-A4B-NVFP4` if available, else `nvidia/Gemma-4-26B-A4B-NVFP4`)
   - All 16 stratified shards from `<hf_user>/Gemma-4.1-26B-A4B-NVFP4-shards`
   - Latest resumable `colab_v3_long/` full-26B checkpoint + `COMMITTED.json` mixer cursor (if resuming!)
3. `--local-pull-colab-ckpt`: Back on `192.168.8.235`, pull the trained `colab_v3_long/` full-26B split
   checkpoint into `work/checkpoints/slot_v3_colab_long` for free local GUARD RSI + 8-track eval + NVFP4 release.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.common import emit_event, resolve_hf_token


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--allow-stdin-token", action="store_true")
    ap.add_argument("--push-shards", action="store_true")
    ap.add_argument("--colab-pull-all", action="store_true")
    ap.add_argument("--local-pull-colab-ckpt", action="store_true")
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v3_long")
    ap.add_argument("--prefer-official-base", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing from environment or stdin JSON.")

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=hf_token)
    hf_user = api.whoami()["name"]
    shards_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4-shards"
    ckpt_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4-checkpoints"
    release_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4"

    if args.push_shards:
        shards_dir = args.work_root / "rolling_shards"
        if not (shards_dir / "CATALOG.json").is_file():
            raise FileNotFoundError(f"Missing {shards_dir / 'CATALOG.json'}")
        api.create_repo(repo_id=shards_repo, repo_type="dataset", private=True, exist_ok=True)
        emit_event("pushing_stratified_shards_start", repo=shards_repo, shards_dir=str(shards_dir))
        commit = api.upload_folder(
            repo_id=shards_repo,
            repo_type="dataset",
            folder_path=str(shards_dir),
            commit_message="Upload 16 stratified 0%-contaminated v2 shards + CATALOG.json for Colab 300CU relay",
        )
        manifest = args.work_root / "reports" / "PHASE2_CORPUS_AND_SHUFFLE_MANIFEST.json"
        if manifest.is_file():
            api.upload_file(
                repo_id=shards_repo,
                repo_type="dataset",
                path_or_fileobj=str(manifest),
                path_in_repo="PHASE2_CORPUS_AND_SHUFFLE_MANIFEST.json",
            )
        emit_event("pushing_stratified_shards_done", repo=shards_repo, commit_url=str(commit))

    if args.colab_pull_all:
        # 1. Pull warmstart NVFP4 model (`<hf_user>/Gemma-4.1-26B-A4B-NVFP4` if ready, else official NVIDIA base)
        base_dst = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
        base_dst.mkdir(parents=True, exist_ok=True)
        chosen_model_repo = "nvidia/Gemma-4-26B-A4B-NVFP4"
        if not args.prefer_official_base:
            try:
                files = set(api.list_repo_files(repo_id=release_repo, repo_type="model"))
                if "model.safetensors.index.json" in files:
                    chosen_model_repo = release_repo
            except Exception:
                pass
        emit_event("colab_pull_base_model_start", repo=chosen_model_repo, dst=str(base_dst))
        snapshot_download(
            repo_id=chosen_model_repo,
            local_dir=str(base_dst),
            token=hf_token,
            ignore_patterns=["*.msgpack", "*.h5"],
        )
        emit_event("colab_pull_base_model_done", repo=chosen_model_repo)

        # 2. Pull all 16 pre-shuffled shards
        shards_dst = args.work_root / "rolling_shards"
        shards_dst.mkdir(parents=True, exist_ok=True)
        emit_event("colab_pull_shards_start", repo=shards_repo, dst=str(shards_dst))
        snapshot_download(
            repo_id=shards_repo,
            repo_type="dataset",
            local_dir=str(shards_dst),
            token=hf_token,
        )
        emit_event("colab_pull_shards_done", repo=shards_repo)

        # 3. Check for existing resumable Colab checkpoint (`colab_v3_long/COMMITTED.json`)
        try:
            ckpt_files = set(api.list_repo_files(repo_id=ckpt_repo, repo_type="model"))
            sub = args.ckpt_subfolder.strip("/")
            if f"{sub}/COMMITTED.json" in ckpt_files and f"{sub}/active_backbone.safetensors" in ckpt_files:
                slot_dst = args.work_root / "checkpoints" / f"slot_{sub}"
                slot_dst.mkdir(parents=True, exist_ok=True)
                emit_event("colab_pull_resume_checkpoint_start", repo=ckpt_repo, subfolder=sub)
                dl_tmp = args.work_root / "_tmp_ckpt_dl"
                snapshot_download(
                    repo_id=ckpt_repo,
                    allow_patterns=[f"{sub}/*"],
                    local_dir=str(dl_tmp),
                    token=hf_token,
                )
                for item in (dl_tmp / sub).iterdir():
                    shutil.move(str(item), str(slot_dst / item.name))
                shutil.rmtree(dl_tmp, ignore_errors=True)
                committed = json.loads((slot_dst / "COMMITTED.json").read_text(encoding="utf-8"))
                emit_event("colab_pull_resume_checkpoint_done", step=committed.get("step"), slot=str(slot_dst))
        except Exception as exc:
            emit_event("colab_no_prior_resume_checkpoint", detail=str(exc)[:160])

    if args.local_pull_colab_ckpt:
        sub = args.ckpt_subfolder.strip("/")
        slot_dst = args.work_root / "checkpoints" / f"slot_{sub}"
        slot_dst.mkdir(parents=True, exist_ok=True)
        dl_tmp = args.work_root / "_tmp_colab_pull"
        emit_event("local_pull_colab_ckpt_start", repo=ckpt_repo, subfolder=sub, dst=str(slot_dst))
        snapshot_download(
            repo_id=ckpt_repo,
            allow_patterns=[f"{sub}/*"],
            local_dir=str(dl_tmp),
            token=hf_token,
        )
        for item in (dl_tmp / sub).iterdir():
            target = slot_dst / item.name
            if target.exists():
                target.unlink()
            shutil.move(str(item), str(target))
        shutil.rmtree(dl_tmp, ignore_errors=True)
        emit_event("local_pull_colab_ckpt_done", slot=str(slot_dst))


if __name__ == "__main__":
    main()
