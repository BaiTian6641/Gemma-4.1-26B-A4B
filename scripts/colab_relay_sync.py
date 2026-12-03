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
from gemma41.rolling_shuffle import PingPongHFCheckpointManager


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--allow-stdin-token", action="store_true")
    ap.add_argument("--push-shards", action="store_true")
    ap.add_argument("--colab-pull-all", action="store_true")
    ap.add_argument("--local-pull-colab-ckpt", action="store_true")
    ap.add_argument("--ckpt-subfolder", type=str, default="colab_v4_clean_s1")
    ap.add_argument("--prefer-official-base", action="store_true", default=True)
    ap.add_argument("--allow-release-warmstart", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true")
    args = ap.parse_args()

    hf_token = resolve_hf_token(allow_stdin_json=args.allow_stdin_token)
    if not hf_token:
        raise RuntimeError("HF_TOKEN missing from environment or stdin JSON.")

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=hf_token)
    hf_user = api.whoami()["name"]
    shards_repo = f"{hf_user}/Gemma-4.1-26B-A4B-NVFP4-shards"
    sub_hint = args.ckpt_subfolder.strip("/")
    if "v6" in sub_hint:
        ra_suf, rb_suf = "Gemma-4.1-26B-A4B-NVFP4-v6-a", "Gemma-4.1-26B-A4B-NVFP4-v6-b"
    elif "v5" in sub_hint:
        ra_suf, rb_suf = "Gemma-4.1-26B-A4B-NVFP4-v5-a", "Gemma-4.1-26B-A4B-NVFP4-v5-b"
    elif "s2" in sub_hint:
        ra_suf, rb_suf = "Gemma-4.1-26B-A4B-NVFP4-s2-a", "Gemma-4.1-26B-A4B-NVFP4-s2-b"
    else:
        ra_suf, rb_suf = "Gemma-4.1-26B-A4B-NVFP4-ckpt-a", "Gemma-4.1-26B-A4B-NVFP4-ckpt-b"
    pingpong = PingPongHFCheckpointManager(hf_user=hf_user, api=api, repo_a_suffix=ra_suf, repo_b_suffix=rb_suf)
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
        # 1. Pull warmstart NVFP4 model (strictly official `nvidia/Gemma-4-26B-A4B-NVFP4` unless `--allow-release-warmstart` is explicitly set!)
        base_dst = args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
        base_dst.mkdir(parents=True, exist_ok=True)
        chosen_model_repo = "nvidia/Gemma-4-26B-A4B-NVFP4"
        if args.allow_release_warmstart and not args.prefer_official_base:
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

        # 3. Check Dual-Repo Ping-Pong (`-ckpt-a` / `-ckpt-b` + legacy fallback) for latest verified checkpoint
        sub = args.ckpt_subfolder.strip("/")
        live_hit = None if args.no_ckpt else pingpong.find_latest_valid_remote(sub, include_legacy_fallback=True)
        if live_hit is not None:
            active_ckpt_repo = live_hit["repo_id"]
            slot_dst = args.work_root / "checkpoints" / f"slot_{sub}"
            slot_dst.mkdir(parents=True, exist_ok=True)
            emit_event("colab_pull_resume_checkpoint_start", repo=active_ckpt_repo, subfolder=sub, step=live_hit["step"])
            dl_tmp = args.work_root / "_tmp_ckpt_dl"
            snapshot_download(
                repo_id=active_ckpt_repo,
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
            committed = json.loads((slot_dst / "COMMITTED.json").read_text(encoding="utf-8"))
            emit_event("colab_pull_resume_checkpoint_done", repo=active_ckpt_repo, step=committed.get("step"), slot=str(slot_dst))
        else:
            emit_event("colab_no_prior_resume_checkpoint", subfolder=sub)

    if args.local_pull_colab_ckpt:
        sub = args.ckpt_subfolder.strip("/")
        live_hit = pingpong.find_latest_valid_remote(sub, include_legacy_fallback=True, require_full_26b=True)
        if live_hit is None:
            live_hit = pingpong.find_latest_valid_remote(sub, include_legacy_fallback=True, require_full_26b=False)
        if live_hit is None:
            raise RuntimeError(f"No valid remote checkpoint found for subfolder {sub!r} across ping-pong repos.")
        active_ckpt_repo = live_hit["repo_id"]
        slot_dst = args.work_root / "checkpoints" / f"slot_{sub}"
        slot_dst.mkdir(parents=True, exist_ok=True)
        dl_tmp = args.work_root / "_tmp_colab_pull"
        emit_event("local_pull_colab_ckpt_start", repo=active_ckpt_repo, subfolder=sub, step=live_hit["step"], dst=str(slot_dst))
        snapshot_download(
            repo_id=active_ckpt_repo,
            allow_patterns=[f"{sub}/*"],
            local_dir=str(dl_tmp),
            token=hf_token,
        )
        reports_dst = args.work_root / "reports"
        reports_dst.mkdir(parents=True, exist_ok=True)
        for item in (dl_tmp / sub).iterdir():
            target = slot_dst / item.name
            if target.exists():
                target.unlink()
            shutil.move(str(item), str(target))
            if target.name.startswith(("GUARD_STATE_", "STAGE1_LOOP_REPORT_", "STAGE2_REPORT_", "GUARD_VERIFIED_DISTILL_POOL")):
                shutil.copy2(target, reports_dst / target.name)
        shutil.rmtree(dl_tmp, ignore_errors=True)
        emit_event("local_pull_colab_ckpt_done", repo=active_ckpt_repo, step=live_hit["step"], slot=str(slot_dst))


if __name__ == "__main__":
    main()
