"""Core determinism, disk-budget enforcement, safe secret resolution, and STATE.json ledger utilities."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

MAX_PROJECT_SSD_BYTES = 350_000_000_000
MIN_FREE_FLOOR_BYTES = 60_000_000_000


class DiskBudgetExceededError(RuntimeError):
    """Raised when local project usage or free NVMe space violates the 350 GB rolling contract."""


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=indent, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def directory_occupied_bytes(root: str | Path) -> int:
    p = Path(root)
    if not p.exists():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(p, followlinks=False):
        for fname in filenames:
            fp = os.path.join(dirpath, fname)
            try:
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
            except OSError:
                continue
    return total


def check_disk_budget(
    work_root: str | Path,
    *,
    extra_needed_bytes: int = 0,
    max_project_bytes: int = MAX_PROJECT_SSD_BYTES,
    free_floor_bytes: int = MIN_FREE_FLOOR_BYTES,
) -> dict[str, int | float | bool]:
    root = Path(work_root)
    root.mkdir(parents=True, exist_ok=True)
    occupied = directory_occupied_bytes(root)
    usage = shutil.disk_usage(root)
    projected_occupied = occupied + max(0, int(extra_needed_bytes))
    projected_free = usage.free - max(0, int(extra_needed_bytes))
    if projected_occupied > max_project_bytes:
        raise DiskBudgetExceededError(
            f"Project work_root {root} would use {projected_occupied / 1e9:.2f} GB > "
            f"cap {max_project_bytes / 1e9:.2f} GB"
        )
    if projected_free < free_floor_bytes:
        raise DiskBudgetExceededError(
            f"Filesystem free space would drop to {projected_free / 1e9:.2f} GB < "
            f"floor {free_floor_bytes / 1e9:.2f} GB"
        )
    return {
        "ok": True,
        "occupied_bytes": occupied,
        "occupied_gb": round(occupied / 1e9, 3),
        "projected_occupied_gb": round(projected_occupied / 1e9, 3),
        "filesystem_free_bytes": usage.free,
        "filesystem_free_gb": round(usage.free / 1e9, 3),
        "max_project_gb": round(max_project_bytes / 1e9, 3),
    }


def resolve_hf_token(*, allow_stdin_json: bool = False) -> str:
    """Resolve HF_TOKEN strictly from environment or stdin JSON without ever logging secret values."""
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if allow_stdin_json and not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict) and str(data.get("HF_TOKEN", "")).strip():
                return str(data["HF_TOKEN"]).strip()
    cache_file = Path.home() / ".cache" / "huggingface" / "token"
    if cache_file.is_file():
        cached = cache_file.read_text(encoding="utf-8").strip()
        if cached:
            return cached
    raise RuntimeError("HF_TOKEN not found in environment, stdin JSON, or ~/.cache/huggingface/token")


def update_state_ledger(
    state_path: str | Path,
    *,
    phase_updates: dict[str, dict[str, Any]] | None = None,
    top_level_updates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(state_path)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    if phase_updates:
        phases = state.setdefault("phases", {})
        for phase_key, patch in phase_updates.items():
            entry = phases.setdefault(phase_key, {})
            entry.update(patch)
    if top_level_updates:
        for k, v in top_level_updates.items():
            if isinstance(v, dict) and isinstance(state.get(k), dict):
                state[k].update(v)
            else:
                state[k] = v
    atomic_write_json(path, state)
    return state


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def emit_event(event: str, **fields: Any) -> None:
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        **fields,
    }
    print(json.dumps(rec, ensure_ascii=False), flush=True)
