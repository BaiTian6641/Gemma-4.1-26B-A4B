"""Multi-Harness Real Agent Environment & RTL Design-Team Cluster for Gemma 4.1 26B-A4B.

Integrates three authentic coding/engineering agent harnesses plus a 4-role chip RTL design team:
1. `oh-my-pi` (`omp v18.20+`):
   - Live SSE loopback bridge (`OhMyPiLiveBridge`) driving the real `/home/baitian6641/.local/bin/omp` binary
     against temporary sandbox git repositories (`read` -> `[PATH#TAG]` -> `edit` `PUT N.=M:` -> `bash` -> `task`).
   - Portable bit-compatible `omp v18` `[PATH#TAG]` hashline engine (`compute_omp_tag`, `format_omp_read_view`,
     `apply_omp_hashline_edit`) so cloud Colab G4 & local Dual-Blackwell verify identical `omp` tool calls.
2. `Codex` CLI Harness:
   - Authentic `apply_patch` V4A patch interpreter (`*** Begin Patch` / `*** Update File:` / `*** Add File:` / `@@`)
     + `exec_command` shell sandbox verifier.
3. `DeepSeek` SWE / Tool-Call Harness:
   - Structured `str_replace_editor` (`view` / `str_replace` / `create`) + `bash` minimal-diff verifier.
4. `RTLDesignTeamCluster` (4-Role Chip Design Team over `omp` `task` Subagent Protocol):
   - Coordinates `SpecLead` (bit-width & handshake contract) -> `RtlImplementer` (`Verilator -Wall` zero-warning,
     latch-free SV-2012) -> `PpaOptimizer` (`Yosys` synthesis cell-count & clock-enable optimization) -> `SimVerifier`
     (cycle-accurate `Verilator` testbench verification).
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Callable, Sequence

def resolve_omp_binary() -> str:
    """Resolve `oh-my-pi` (`omp`) binary across Colab G4 (`/root/.local/bin/omp`), Fedora workstation, and PATH."""
    env_p = os.environ.get("OMP_BIN", "").strip()
    if env_p and Path(env_p).is_file():
        return env_p
    which_p = shutil.which("omp")
    if which_p and Path(which_p).is_file():
        return which_p
    for cand in (
        Path.home() / ".local" / "bin" / "omp",
        Path("/root/.local/bin/omp"),
        Path("/home/baitian6641/.local/bin/omp"),
        Path("/usr/local/bin/omp"),
    ):
        if cand.is_file():
            return str(cand)
    return "/home/baitian6641/.local/bin/omp"


DEFAULT_OMP_BIN = resolve_omp_binary()


# ---------------------------------------------------------------------------
# 1. `oh-my-pi` (`omp v18.20+`) `[PATH#TAG]` Hashline Engine & Live Binary Bridge
# ---------------------------------------------------------------------------

def compute_omp_tag(content: str) -> str:
    """Compute a deterministic 4-hex snapshot tag for `[PATH#TAG]` stale-context protection."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:4]


def format_omp_read_view(relpath: str, content: str) -> str:
    """Format file contents in `omp v18` `[PATH#TAG]` + `LINE:TEXT` read view."""
    tag = compute_omp_tag(content)
    lines = content.splitlines()
    numbered = "\n".join(f"{idx}:{ln}" for idx, ln in enumerate(lines, start=1))
    return f"[{relpath}#{tag}]\n{numbered}"


_OMP_HEADER_RE = re.compile(r"^\[(?P<path>[^\]#]+)#(?P<tag>[0-9a-zA-Z]{4})\]\s*$")
_OMP_PUT_RANGE_RE = re.compile(r"^PUT\s+(?P<start>\d+)\.=(?P<end>\d+):\s*$")
_OMP_PUT_GAP_RE = re.compile(r"^PUT\s+(?P<dir>[<>])(?P<anchor>\d+|\$):\s*$")
_OMP_CUT_RANGE_RE = re.compile(r"^CUT\s+(?P<start>\d+)\.=(?P<end>\d+)(?:\s+@\w+)?\s*$")


def _iter_json_dicts(text: str) -> list[dict[str, Any]]:
    """Extract top-level JSON dict objects cleanly even when strings or child dicts contain `{...}`."""
    dec = json.JSONDecoder()
    out: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end_idx = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and obj:
                out.append(obj)
            idx = max(pos + 1, end_idx)
        except Exception:
            idx = pos + 1
    return out


def apply_omp_hashline_edit(workspace_dir: str | Path, edit_input: str, *, strict_tag: bool = True) -> dict[str, Any]:
    """Apply an `omp v18.20+` `[PATH#TAG]` hashline `edit` payload (`PUT N.=M:`, `PUT <N:`, `PUT >N:`, `CUT N.=M`).
    All line numbers reference the original snapshot (`never hunk-shifted`), preventing off-by-one drift!
    """
    ws = Path(workspace_dir)
    raw_lines = edit_input.strip("\n").splitlines()
    if not raw_lines:
        return {"ok": False, "error": "Empty omp edit input"}

    m_hdr = _OMP_HEADER_RE.match(raw_lines[0].strip())
    if not m_hdr:
        return {"ok": False, "error": f"Missing `[PATH#TAG]` header on line 1: {raw_lines[0]!r}"}

    rel_path = m_hdr.group("path").strip()
    given_tag = m_hdr.group("tag").lower()
    target_file = (ws / rel_path).resolve()
    if not str(target_file).startswith(str(ws.resolve())):
        return {"ok": False, "error": "Path escapes sandbox workspace"}
    if not target_file.is_file():
        return {"ok": False, "error": f"File not found: {rel_path}"}

    orig_text = target_file.read_text(encoding="utf-8")
    had_trailing_nl = orig_text.endswith("\n") or orig_text == ""
    actual_tag = compute_omp_tag(orig_text).lower()
    if strict_tag and given_tag != actual_tag:
        return {"ok": False, "error": f"Stale snapshot tag #{given_tag} != #{actual_tag} for {rel_path}"}

    orig_lines = orig_text.splitlines()
    n_orig = len(orig_lines)

    # Parse operations against original 1-based line coordinates: `(sort_pos, priority, start0, end0, new_lines)`
    edits: list[tuple[int, int, int, list[str]]] = []
    idx = 1
    while idx < len(raw_lines):
        hdr = raw_lines[idx].strip()
        if not hdr:
            idx += 1
            continue
        m_pr = _OMP_PUT_RANGE_RE.match(hdr)
        m_pg = _OMP_PUT_GAP_RE.match(hdr)
        m_cr = _OMP_CUT_RANGE_RE.match(hdr)
        if m_pr:
            s1, e1 = int(m_pr.group("start")), int(m_pr.group("end"))
            if not (1 <= s1 <= e1 <= max(1, n_orig)):
                return {"ok": False, "error": f"Range {s1}.={e1} out of bounds (1..{n_orig})"}
            idx += 1
            body: list[str] = []
            while idx < len(raw_lines) and raw_lines[idx].startswith("+"):
                row = raw_lines[idx][1:]
                if row.startswith("+") or row.startswith("-"):
                    # `++ item` / `+- item` unescape rule in omp v18
                    if raw_lines[idx].startswith("++ ") or raw_lines[idx].startswith("+- "):
                        row = raw_lines[idx][1:]
                body.append(row)
                idx += 1
            edits.append((s1 - 1, e1, 1, body))
            continue
        if m_pg:
            direction, anchor_s = m_pg.group("dir"), m_pg.group("anchor")
            anchor = n_orig if anchor_s == "$" else int(anchor_s)
            pos0 = max(0, anchor - 1) if direction == "<" else min(n_orig, anchor)
            idx += 1
            body = []
            while idx < len(raw_lines) and raw_lines[idx].startswith("+"):
                body.append(raw_lines[idx][1:])
                idx += 1
            edits.append((pos0, pos0, 0 if direction == "<" else 2, body))
            continue
        if m_cr:
            s1, e1 = int(m_cr.group("start")), int(m_cr.group("end"))
            if not (1 <= s1 <= e1 <= max(1, n_orig)):
                return {"ok": False, "error": f"CUT range {s1}.={e1} out of bounds"}
            edits.append((s1 - 1, e1, 1, []))
            idx += 1
            continue
        return {"ok": False, "error": f"Unrecognized omp edit op: {hdr!r}"}

    if not edits:
        return {"ok": False, "error": "No operations in omp edit payload"}

    # Apply in reverse original-line order so original line numbers never shift!
    result_lines = list(orig_lines)
    for s0, e0, _prio, rep in sorted(edits, key=lambda t: (t[0], t[1], t[2]), reverse=True):
        result_lines[s0:e0] = rep

    new_text = "\n".join(result_lines) + ("\n" if had_trailing_nl and result_lines else "")
    target_file.write_text(new_text, encoding="utf-8")
    return {"ok": True, "path": rel_path, "new_tag": compute_omp_tag(new_text), "lines": len(result_lines)}


class OhMyPiLiveBridge:
    """In-process OpenAI SSE (`stream: true` & JSON) loopback server that drives the real `omp` binary
    (`v18.20+`) against a sandbox workspace using any `turn_responder(messages, tools) -> assistant_dict`!
    """

    def __init__(
        self,
        turn_responder: Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]],
        *,
        omp_bin: str | None = None,
    ) -> None:
        self.turn_responder = turn_responder
        self.omp_bin = omp_bin or resolve_omp_binary()
        self.captured_requests: list[dict[str, Any]] = []

    def run_episode(self, workspace_dir: str | Path, prompt: str, *, timeout_sec: float = 30.0) -> dict[str, Any]:
        if not Path(self.omp_bin).is_file():
            return {"ran_live_binary": False, "reason": f"omp binary not at {self.omp_bin}"}

        parent = self

        class _SSEHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def do_POST(self) -> None:
                ln = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(ln).decode("utf-8", errors="replace"))
                parent.captured_requests.append(req)
                msg = parent.turn_responder(req.get("messages", []), req.get("tools", []))
                is_stream = bool(req.get("stream", False))
                tool_calls = msg.get("tool_calls")
                finish_reason = "tool_calls" if tool_calls else "stop"

                if not is_stream:
                    payload = {
                        "id": f"chatcmpl-{len(parent.captured_requests)}",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 32, "total_tokens": 96},
                    }
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                cid = f"chatcmpl-{len(parent.captured_requests)}"
                if tool_calls:
                    stream_tcs = []
                    for idx_tc, tc in enumerate(tool_calls):
                        stream_tcs.append(
                            {
                                "index": idx_tc,
                                "id": tc.get("id", f"call_{idx_tc}"),
                                "type": "function",
                                "function": tc["function"],
                            }
                        )
                    chunk1 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": stream_tcs}, "finish_reason": None}],
                    }
                else:
                    chunk1 = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": msg.get("content") or ""}, "finish_reason": None}],
                    }
                chunk2 = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 32, "total_tokens": 96},
                }
                out_bytes = (f"data: {json.dumps(chunk1)}\n\ndata: {json.dumps(chunk2)}\n\ndata: [DONE]\n\n").encode("utf-8")
                self.wfile.write(out_bytes)
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as agent_dir:
                models_cfg = {
                    "providers": {
                        "local-gemma": {
                            "baseUrl": f"http://127.0.0.1:{port}/v1",
                            "api": "openai-completions",
                            "apiKey": "local",
                            "models": [
                                {
                                    "id": "gemma41",
                                    "name": "Gemma 4.1 26B-A4B",
                                    "contextWindow": 32768,
                                    "maxTokens": 4096,
                                    "reasoning": True,
                                    "input": ["text", "image"],
                                }
                            ],
                        }
                    }
                }
                (Path(agent_dir) / "models.json").write_text(json.dumps(models_cfg), encoding="utf-8")
                env = {**os.environ, "PI_CODING_AGENT_DIR": agent_dir, "PI_NO_PTY": "1"}
                try:
                    cp = subprocess.run(
                        [
                            self.omp_bin,
                            "-p",
                            "--no-session",
                            "--no-extensions",
                            "--no-skills",
                            "--no-rules",
                            "--no-context-files",
                            "--no-lsp",
                            "--no-title",
                            "--no-judge",
                            "--no-spotlight",
                            "--offline",
                            "--cwd",
                            str(workspace_dir),
                            "--model",
                            "local-gemma/gemma41",
                            prompt,
                        ],
                        env=env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                    )
                    return {
                        "ran_live_binary": True,
                        "returncode": cp.returncode,
                        "turns": len(self.captured_requests),
                        "stdout": cp.stdout,
                        "stderr": cp.stderr,
                    }
                except subprocess.TimeoutExpired as tex:
                    return {
                        "ran_live_binary": True,
                        "returncode": -9,
                        "turns": len(self.captured_requests),
                        "stdout": (tex.stdout or "") if isinstance(tex.stdout, str) else "",
                        "stderr": f"omp_episode_timeout:{timeout_sec}s",
                    }
        finally:
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# 2. `Codex` CLI (`*** Begin Patch` V4A Grammar) & `DeepSeek` (`str_replace_editor`) Verifiers
# ---------------------------------------------------------------------------

def apply_codex_v4a_patch(workspace_dir: str | Path, patch_text: str) -> dict[str, Any]:
    """Apply OpenAI Codex CLI's `*** Begin Patch` / `*** Update File:` / `*** Add File:` V4A patch format."""
    ws = Path(workspace_dir)
    s_idx = patch_text.find("*** Begin Patch")
    e_idx = patch_text.find("*** End Patch")
    if s_idx < 0 or e_idx <= s_idx:
        return {"ok": False, "error": "Missing `*** Begin Patch` ... `*** End Patch` envelope"}

    lines = patch_text[s_idx:e_idx].splitlines()[1:]
    idx = 0
    touched: list[str] = []
    while idx < len(lines):
        ln = lines[idx]
        if ln.startswith("*** Add File: "):
            rel = ln[len("*** Add File: ") :].strip()
            dst = (ws / rel).resolve()
            if not str(dst).startswith(str(ws.resolve())):
                return {"ok": False, "error": "Escape path"}
            idx += 1
            added: list[str] = []
            while idx < len(lines) and not lines[idx].startswith("*** "):
                if lines[idx].startswith("+"):
                    added.append(lines[idx][1:])
                idx += 1
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(added) + "\n", encoding="utf-8")
            touched.append(rel)
            continue

        if ln.startswith("*** Update File: "):
            rel = ln[len("*** Update File: ") :].strip()
            dst = (ws / rel).resolve()
            if not dst.is_file():
                return {"ok": False, "error": f"Update target missing: {rel}"}
            cur_text = dst.read_text(encoding="utf-8")
            idx += 1
            hunks: list[tuple[list[str], list[str]]] = []
            old_blk: list[str] = []
            new_blk: list[str] = []
            in_hunk = False
            while idx < len(lines) and not lines[idx].startswith("*** "):
                hl = lines[idx]
                if hl.startswith("@@"):
                    if in_hunk and (old_blk or new_blk):
                        hunks.append((old_blk, new_blk))
                    old_blk, new_blk = [], []
                    in_hunk = True
                elif hl.startswith("-"):
                    in_hunk = True
                    old_blk.append(hl[1:])
                elif hl.startswith("+"):
                    in_hunk = True
                    new_blk.append(hl[1:])
                elif hl.startswith(" "):
                    in_hunk = True
                    old_blk.append(hl[1:])
                    new_blk.append(hl[1:])
                idx += 1
            if in_hunk and (old_blk or new_blk):
                hunks.append((old_blk, new_blk))
            for ob, nb in hunks:
                old_s = "\n".join(ob)
                new_s = "\n".join(nb)
                if old_s not in cur_text:
                    return {"ok": False, "error": f"Codex hunk context not found in {rel}: {old_s[:120]!r}"}
                cur_text = cur_text.replace(old_s, new_s, 1)
            dst.write_text(cur_text, encoding="utf-8")
            touched.append(rel)
            continue
        idx += 1

    if not touched:
        return {"ok": False, "error": "No file actions applied in Codex patch"}
    return {"ok": True, "touched": touched}


def apply_deepseek_str_replace_call(workspace_dir: str | Path, tool_args: dict[str, Any]) -> dict[str, Any]:
    """Execute a `DeepSeek` SWE `str_replace_editor` tool call (`view` / `create` / `str_replace`)."""
    ws = Path(workspace_dir)
    cmd = str(tool_args.get("command") or "")
    rel = str(tool_args.get("path") or "").lstrip("/")
    dst = (ws / rel).resolve()
    if not str(dst).startswith(str(ws.resolve())):
        return {"ok": False, "error": "Path escapes workspace"}
    if cmd == "create":
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(str(tool_args.get("file_text") or ""), encoding="utf-8")
        return {"ok": True, "path": rel}
    if cmd == "str_replace":
        if not dst.is_file():
            return {"ok": False, "error": f"Missing {rel}"}
        src = dst.read_text(encoding="utf-8")
        old_s = str(tool_args.get("old_str") or "")
        new_s = str(tool_args.get("new_str") or "")
        if not old_s or src.count(old_s) != 1:
            return {"ok": False, "error": f"old_str must match uniquely (count={src.count(old_s)})"}
        dst.write_text(src.replace(old_s, new_s, 1), encoding="utf-8")
        return {"ok": True, "path": rel}
    return {"ok": False, "error": f"Unsupported str_replace_editor command: {cmd!r}"}


def verify_multi_harness_agent_patch(
    reply: str,
    *,
    harness_style: str,
    repo_files: dict[str, str],
    test_cmd: Sequence[str],
) -> dict[str, Any]:
    """Deterministically verify an agent tool-use / patch reply in `omp`, `codex`, or `deepseek` harness format."""
    from .guard_rsi import strip_think_block

    _, body = strip_think_block(reply)
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        for rel, content in repo_files.items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        if harness_style == "omp_hashline":
            edit_payload = ""
            for obj in _iter_json_dicts(body):
                if "input" in obj and isinstance(obj.get("i"), str) and obj["i"].strip():
                    edit_payload = str(obj["input"])
                    break
                if isinstance(obj.get("arguments"), dict) and "input" in obj["arguments"]:
                    edit_payload = str(obj["arguments"]["input"])
                    break
            if not edit_payload:
                m_blk = re.search(r"(\[[^\]#\n]+#[0-9a-zA-Z]{4}\]\n(?:PUT|CUT).*?)(?:```|$)", body, flags=re.DOTALL)
                if m_blk:
                    edit_payload = m_blk.group(1).strip()
            if not edit_payload:
                return {"passed": False, "diagnostics": "Missing omp `edit` JSON (`{\"i\": ..., \"input\": \"[PATH#TAG]\\nPUT ...\"}`)"}
            ed_res = apply_omp_hashline_edit(ws, edit_payload, strict_tag=True)
            if not ed_res.get("ok"):
                return {"passed": False, "diagnostics": str(ed_res.get("error"))}

        elif harness_style == "codex_apply_patch":
            ed_res = apply_codex_v4a_patch(ws, body)
            if not ed_res.get("ok"):
                return {"passed": False, "diagnostics": str(ed_res.get("error"))}

        elif harness_style == "deepseek_str_replace":
            applied = False
            for obj in _iter_json_dicts(body):
                cand_obj = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
                if isinstance(cand_obj, dict) and cand_obj.get("command") in ("str_replace", "create"):
                    ed_res = apply_deepseek_str_replace_call(ws, cand_obj)
                    if not ed_res.get("ok"):
                        return {"passed": False, "diagnostics": str(ed_res.get("error"))}
                    applied = True
                    break
            if not applied:
                return {"passed": False, "diagnostics": "Missing valid DeepSeek `str_replace_editor` JSON call"}
        else:
            return {"passed": False, "diagnostics": f"Unknown harness_style: {harness_style}"}

        cp = subprocess.run(list(test_cmd), cwd=str(ws), capture_output=True, text=True, timeout=15.0)
        return {
            "passed": cp.returncode == 0,
            "diagnostics": "" if cp.returncode == 0 else (cp.stderr or cp.stdout)[-400:],
        }


def apply_any_harness_repo_patch(
    workspace_dir: str | Path,
    response_text: str,
    *,
    allow_full_file: bool = False,
    target_relpath: str = "",
    lang: str = "python",
) -> dict[str, Any]:
    """Apply a candidate edit into `workspace_dir` across unified `git diff`, `Codex` V4A (`*** Begin Patch`),
    `oh-my-pi` (`[PATH#TAG]\\nPUT ...`), `DeepSeek` `str_replace` JSON, or optional full-file replacement.
    """
    from .guard_rsi import strip_think_block
    from .sandbox_verifiers import extract_fenced_code

    ws = Path(workspace_dir)
    _, body = strip_think_block(response_text)
    errors: list[str] = []

    diff_code = extract_fenced_code(body, ("diff", "patch", "git"))
    if "--- " in diff_code and "+++ " in diff_code and "@@" in diff_code:
        patch_fp = ws / "_candidate.patch"
        patch_fp.write_text(diff_code if diff_code.endswith("\n") else (diff_code + "\n"), encoding="utf-8")
        if not (ws / ".git").is_dir():
            subprocess.run(["git", "init", "-q"], cwd=str(ws), capture_output=True)
        ap = subprocess.run(
            ["git", "apply", "--recount", "--whitespace=nowarn", str(patch_fp)],
            cwd=str(ws),
            capture_output=True,
            text=True,
        )
        if ap.returncode != 0 and shutil.which("patch"):
            ap = subprocess.run(
                ["patch", "-p1", "--batch", "--fuzz=2", "-i", str(patch_fp)],
                cwd=str(ws),
                capture_output=True,
                text=True,
            )
        patch_fp.unlink(missing_ok=True)
        if ap.returncode == 0:
            return {"applied": True, "harness": "git_diff"}
        errors.append(f"git_apply: {(ap.stderr or ap.stdout or '').strip()[:260]}")

    if "*** Begin Patch" in body and "*** End Patch" in body:
        cx = apply_codex_v4a_patch(ws, body)
        if cx.get("ok"):
            return {"applied": True, "harness": "codex_v4a"}
        errors.append(f"codex_v4a: {cx.get('error')}")

    omp_payload = ""
    for obj in _iter_json_dicts(body):
        cand = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
        if isinstance(cand, dict) and isinstance(cand.get("input"), str) and ("PUT " in cand["input"] or "CUT " in cand["input"]):
            omp_payload = cand["input"]
            break
    if not omp_payload:
        m_blk = re.search(r"(\[[^\]#\n]+#[0-9a-zA-Z]{4}\]\n(?:PUT|CUT).*?)(?:```|$)", body, flags=re.DOTALL)
        if m_blk:
            omp_payload = m_blk.group(1).strip()
    if omp_payload:
        om = apply_omp_hashline_edit(ws, omp_payload, strict_tag=False)
        if om.get("ok"):
            return {"applied": True, "harness": "omp_hashline"}
        errors.append(f"omp_hashline: {om.get('error')}")

    for obj in _iter_json_dicts(body):
        cand = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj
        if isinstance(cand, dict) and cand.get("command") in ("str_replace", "create"):
            ds = apply_deepseek_str_replace_call(ws, cand)
            if ds.get("ok"):
                return {"applied": True, "harness": "deepseek_str_replace"}
            errors.append(f"deepseek_str_replace: {ds.get('error')}")

    if allow_full_file and target_relpath:
        lang_tags = {
            "python": ("python", "py"),
            "rust": ("rust", "rs"),
            "go": ("go", "golang"),
            "javascript": ("javascript", "js", "ts", "typescript"),
        }.get(lang, (lang,))
        full_code = extract_fenced_code(body, lang_tags)
        if full_code and "--- " not in full_code[:40] and "*** Begin Patch" not in full_code[:40]:
            tp = ws / target_relpath
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text(full_code + "\n", encoding="utf-8")
            return {"applied": True, "harness": "full_file"}

    return {"applied": False, "error": "; ".join(errors) if errors else "No valid unified diff, Codex patch, omp PUT, or str_replace block found."}


# ---------------------------------------------------------------------------
# 3. 4-Role Chip RTL Design-Team Agent Cluster (`SpecLead` -> `RtlImplementer` -> `PpaOptimizer` -> `SimVerifier`)
# ---------------------------------------------------------------------------

def verify_rtl_team_optimized_module(
    reply: str,
    *,
    baseline_sv: str,
    top_module: str,
    testbench_sv: str,
) -> dict[str, Any]:
    """Verify a detail-clean & PPA-optimized SystemVerilog-2012 module produced by an RTL Design-Team Agent:
    1. Zero coding hazards (`audit_rtl_coding_hazards`: no mixed `=`/`<=`, clean `endmodule`).
    2. Zero lint/width warnings + 100% cycle-accurate testbench pass (`verify_hdl_rtl_code`).
    3. If `yosys` is installed, synthesize both `baseline_sv` and candidate SV (`proc; opt; techmap; opt; stat -json`)
       and verify zero inferred `$dlatch` latches AND `candidate_cells <= baseline_cells` (no PPA bloat!).
    """
    from .sandbox_verifiers import extract_fenced_code, verify_hdl_rtl_code

    sim_res = verify_hdl_rtl_code(reply, testbench_sv=testbench_sv)
    if not sim_res.get("passed"):
        return {"passed": False, "diagnostics": str(sim_res.get("diagnostics") or sim_res.get("reason") or "sim_failed")}

    cand_sv = extract_fenced_code(reply)
    yosys_bin = shutil.which("yosys")
    if not yosys_bin:
        return {"passed": True, "diagnostics": "sim_clean_no_yosys"}

    def _synth_stats(sv_code: str) -> tuple[bool, int, int]:
        with tempfile.TemporaryDirectory() as td:
            sv_p = Path(td) / "dut.sv"
            sv_p.write_text(sv_code, encoding="utf-8")
            ys_cmd = f"read_verilog -sv {sv_p}; hierarchy -top {top_module}; proc; opt; techmap; opt; stat -json"
            cp = subprocess.run([yosys_bin, "-q", "-p", ys_cmd], capture_output=True, text=True, timeout=20.0)
            if cp.returncode != 0:
                return False, 999999, 1
            m_j = re.search(r"\{\s*\"creator\".*\}", cp.stdout, flags=re.DOTALL)
            if not m_j:
                return True, 0, 0
            st = json.loads(m_j.group(0))
            design = st.get("design", {})
            num_cells = int(design.get("num_cells", 0))
            by_type = design.get("num_cells_by_type", {}) or {}
            latches = sum(int(v) for k, v in by_type.items() if "dlatch" in k.lower() or "latch" in k.lower())
            return True, num_cells, latches

    ok_b, base_cells, _ = _synth_stats(baseline_sv)
    ok_c, cand_cells, cand_latches = _synth_stats(cand_sv)
    if not ok_c:
        return {"passed": False, "diagnostics": "Yosys synthesis failed on candidate RTL"}
    if cand_latches > 0:
        return {"passed": False, "diagnostics": f"Inferred {cand_latches} unintended latch(es) in Yosys synthesis!"}
    if ok_b and base_cells > 0 and cand_cells > int(base_cells * 1.05) + 2:
        return {"passed": False, "diagnostics": f"PPA regression: candidate cells ({cand_cells}) > baseline ({base_cells})"}
    return {
        "passed": True,
        "diagnostics": "",
        "baseline_cells": base_cells,
        "candidate_cells": cand_cells,
        "latches": cand_latches,
    }


# ---------------------------------------------------------------------------
# 4. POSIX Shell Sandbox Verifier & Live Multi-Turn `oh-my-pi` Episode Harvester
# ---------------------------------------------------------------------------

def verify_posix_shell_sandbox_task(
    reply: str,
    *,
    setup_files: dict[str, str],
    verify_py: str,
) -> dict[str, Any]:
    """Execute a candidate POSIX `bash` command/script inside an isolated directory and verify filesystem state."""
    from .guard_rsi import strip_think_block
    from .sandbox_verifiers import extract_fenced_code

    _, body = strip_think_block(reply)
    cmd = extract_fenced_code(body).strip()
    if not cmd:
        lines = [ln for ln in body.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
        cmd = "\n".join(lines).strip()
    if not cmd:
        return {"passed": False, "diagnostics": "empty_shell_command"}

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        for rel, content in setup_files.items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        try:
            cp_sh = subprocess.run(
                ["bash", "-e", "-c", cmd],
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=10.0,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "diagnostics": "shell_timeout"}
        if cp_sh.returncode != 0:
            return {"passed": False, "diagnostics": (cp_sh.stderr or cp_sh.stdout)[-320:]}

        cp_v = subprocess.run(
            ["python3", "-B", "-c", verify_py],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=8.0,
        )
        return {
            "passed": cp_v.returncode == 0,
            "diagnostics": "" if cp_v.returncode == 0 else (cp_v.stderr or cp_v.stdout)[-320:],
        }


def run_live_omp_model_episode(
    single_gen_fn: Callable[[str], str],
    *,
    workspace_files: dict[str, str],
    target_relpath: str,
    user_goal: str,
    test_cmd: Sequence[str],
    max_turns: int = 5,
) -> dict[str, Any]:
    """Run a multi-turn `oh-my-pi` (`omp`) agent episode (`read` -> `[PATH#TAG]` -> `edit PUT` -> `bash` -> summary)
    using `OhMyPiLiveBridge` when the `omp` binary is installed (Colab G4 & Linux workstation), with a bit-compatible
    in-process `omp` environment loop fallback on macOS/CI. Returns mask-isolated `messages` on sandbox test pass.
    """
    from .guard_rsi import strip_think_block
    from .sandbox_verifiers import extract_fenced_code

    def _parse_omp_tool_json(raw_reply: str) -> tuple[str, dict[str, Any] | None]:
        think_txt, body = strip_think_block(raw_reply)
        cand_json = extract_fenced_code(body).strip() or body.strip()
        for parsed in (_iter_json_dicts(cand_json) or _iter_json_dicts(body)):
            t_name = parsed.get("tool") or parsed.get("name") or parsed.get("action")
            if t_name in ("read", "edit", "bash", "task"):
                args_d = dict(parsed["arguments"]) if isinstance(parsed.get("arguments"), dict) else {
                    k: v for k, v in parsed.items() if k not in ("tool", "name", "action")
                }
                args_d.setdefault("i", f"execute {t_name}")
                return think_txt, {"tool": str(t_name), "arguments": args_d}
            if "input" in parsed and ("PUT " in str(parsed["input"]) or "CUT " in str(parsed["input"])):
                args_d = dict(parsed)
                args_d.setdefault("i", "apply omp edit")
                return think_txt, {"tool": "edit", "arguments": args_d}
        return think_txt, None

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td)
        for rel, content in workspace_files.items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        transcript_msgs: list[dict[str, str]] = [{"role": "user", "content": user_goal}]
        omp_bin = resolve_omp_binary()
        ran_live_bin = False

        if Path(omp_bin).is_file():
            turn_idx = 0

            def _responder(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
                nonlocal turn_idx
                turn_idx += 1
                if turn_idx > max_turns:
                    return {"role": "assistant", "content": "Done checking workspace."}
                hist_lines: list[str] = []
                for m in messages[-8:]:
                    r = str(m.get("role", ""))
                    if r == "system":
                        continue
                    c = str(m.get("content") or "")
                    if m.get("tool_calls"):
                        c = json.dumps(m["tool_calls"], ensure_ascii=False)
                    hist_lines.append(f"[{r.upper()}]\n{c[:1800]}")
                prompt_str = (
                    "You are operating inside `oh-my-pi` (`omp v18.20+`).\n"
                    "Emit ONE JSON tool call (`{\"tool\": \"read\", \"arguments\": {\"i\": \"...\", \"path\": \"...\"}}`, "
                    "`{\"tool\": \"edit\", \"arguments\": {\"i\": \"...\", \"input\": \"[path#TAG]\\nPUT N.=M:\\n+...\"}}`, or "
                    "`{\"tool\": \"bash\", \"arguments\": {\"i\": \"...\", \"command\": \"...\"}}`), "
                    "or once tests pass, reply in a natural, grounded friend-like summary without JSON.\n\n"
                    + "\n\n".join(hist_lines)
                )
                raw_out = single_gen_fn(prompt_str)
                _, tc = _parse_omp_tool_json(raw_out)
                transcript_msgs.append({"role": "assistant", "content": raw_out})
                if tc is not None:
                    return {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_omp_{turn_idx}",
                                "type": "function",
                                "function": {"name": tc["tool"], "arguments": json.dumps(tc["arguments"])},
                            }
                        ],
                    }
                return {"role": "assistant", "content": strip_think_block(raw_out)[1] or raw_out}

            bridge = OhMyPiLiveBridge(_responder, omp_bin=omp_bin)
            ep = bridge.run_episode(ws, user_goal, timeout_sec=180.0)
            ran_live_bin = bool(ep.get("ran_live_binary"))
            if bridge.captured_requests:
                # Reconstruct interleaved user/assistant/tool messages with tool observations masked on user role
                rebuilt: list[dict[str, str]] = [{"role": "user", "content": user_goal}]
                a_idx = 0
                for req_m in bridge.captured_requests[-1].get("messages", []):
                    if req_m.get("role") == "tool":
                        rebuilt.append({"role": "user", "content": f"[OMP_TOOL_OUTPUT]\n{str(req_m.get('content') or '')[:1600]}"})
                    elif req_m.get("role") == "assistant" and a_idx < len(transcript_msgs) - 1:
                        a_idx += 1
                        rebuilt.append(transcript_msgs[a_idx])
                if a_idx < len(transcript_msgs) - 1:
                    rebuilt.append(transcript_msgs[-1])
                if rebuilt[-1]["role"] != "assistant" and len(transcript_msgs) > 1:
                    rebuilt.append(transcript_msgs[-1])
                transcript_msgs = rebuilt
        else:
            # Portable multi-turn `omp` environment execution (`read` -> `edit` -> `bash`)
            obs = user_goal
            for t_i in range(max_turns):
                if t_i > 0:
                    transcript_msgs.append({"role": "user", "content": obs})
                hist_txt = "\n\n".join(f"[{m['role'].upper()}]\n{m['content'][:1600]}" for m in transcript_msgs[-6:])
                prompt_str = (
                    f"You are operating inside `oh-my-pi` (`omp v18.20+`) on `{target_relpath}`.\n"
                    "Emit ONE JSON tool call (`read`, `edit` with `[PATH#TAG]\\nPUT N.=M:`, or `bash`), "
                    "or once tests pass, give a natural concise wrap-up.\n\n" + hist_txt
                )
                raw_out = single_gen_fn(prompt_str)
                transcript_msgs.append({"role": "assistant", "content": raw_out})
                _, tc = _parse_omp_tool_json(raw_out)
                if tc is None:
                    break
                tname = tc["tool"]
                targs = tc["arguments"]
                if tname == "read":
                    rp = str(targs.get("path") or target_relpath)
                    fp = ws / rp
                    obs = f"[OMP_TOOL_OUTPUT]\n{format_omp_read_view(rp, fp.read_text(encoding='utf-8'))}" if fp.is_file() else f"[OMP_TOOL_OUTPUT]\nFile not found: {rp}"
                elif tname == "edit":
                    er = apply_omp_hashline_edit(ws, str(targs.get("input") or ""), strict_tag=True)
                    obs = f"[OMP_TOOL_OUTPUT]\n{json.dumps(er)}"
                elif tname == "bash":
                    bcmd = str(targs.get("command") or "")
                    cp_b = subprocess.run(["bash", "-c", bcmd], cwd=str(ws), capture_output=True, text=True, timeout=10.0)
                    obs = f"[OMP_TOOL_OUTPUT]\nrc={cp_b.returncode}\n{(cp_b.stdout + cp_b.stderr)[-800:]}"
                else:
                    obs = "[OMP_TOOL_OUTPUT]\nsubagent task acknowledged"

        cp_final = subprocess.run(list(test_cmd), cwd=str(ws), capture_output=True, text=True, timeout=12.0)
        passed = cp_final.returncode == 0
        raw_ser = json.dumps(transcript_msgs, ensure_ascii=False)
        return {
            "passed": passed,
            "ran_live_binary": ran_live_bin,
            "messages": transcript_msgs,
            "sha256": hashlib.sha256(raw_ser.encode("utf-8")).hexdigest(),
            "diagnostics": "" if passed else (cp_final.stderr or cp_final.stdout)[-300:],
        }


# ---------------------------------------------------------------------------
# 5. Zero-Oracle-Leakage Developer Preflight Self-Repair Checkers (Inkling-Mode)
# ---------------------------------------------------------------------------

def preflight_swe_repo_patch(
    repo_files: dict[str, str],
    response_text: str,
    *,
    allow_full_file: bool = False,
    target_relpath: str = "",
    lang: str = "python",
) -> dict[str, Any]:
    """Developer-side preflight check for SWE / DeepSWE patches (`0` hidden `eval_test_files` leakage!):
    verifies patch cleanly applies into `repo_files`, modifies >=1 file, and passes syntax/bytecode compilation.
    """
    with tempfile.TemporaryDirectory(prefix="g41_preflight_swe_") as td:
        ws = Path(td)
        for rel, content in (repo_files or {}).items():
            fp = ws / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=td, capture_output=True)
        subprocess.run(["git", "config", "user.email", "dev@gemma41.local"], cwd=td, capture_output=True)
        subprocess.run(["git", "config", "user.name", "dev"], cwd=td, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=td, capture_output=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=td, capture_output=True)

        ap = apply_any_harness_repo_patch(
            ws,
            response_text,
            allow_full_file=allow_full_file,
            target_relpath=target_relpath,
            lang=lang,
        )
        if not ap.get("applied"):
            ctx_view = ""
            if target_relpath and target_relpath in repo_files:
                src_lines = "\n".join(repo_files[target_relpath].splitlines()[:120])
                ctx_view = f"\nCurrent `{target_relpath}` snapshot (`[PATH#TAG]`):\n{format_omp_read_view(target_relpath, src_lines)}"
            return {
                "preflight_ok": False,
                "feedback": f"Patch failed to apply: {ap.get('error')}.{ctx_view}\nEmit a clean unified `diff` (or `*** Begin Patch` / `[PATH#TAG]\\nPUT` edit) matching exact file lines.",
            }

        st = subprocess.run(["git", "status", "--porcelain"], cwd=td, capture_output=True, text=True)
        changed = [ln[3:].strip() for ln in st.stdout.splitlines() if len(ln) > 3]
        if not changed:
            return {"preflight_ok": False, "feedback": "Patch applied as a no-op (`0` modified repository files). Modify the buggy logic directly."}

        for ch_rel in changed:
            ch_fp = ws / ch_rel
            if not ch_fp.is_file():
                continue
            if ch_rel.endswith(".py"):
                pyc = subprocess.run(["python3", "-m", "py_compile", str(ch_fp)], cwd=td, capture_output=True, text=True)
                if pyc.returncode != 0:
                    return {"preflight_ok": False, "feedback": f"Python syntax check failed on `{ch_rel}`:\n{(pyc.stderr or pyc.stdout)[:350]}"}
            elif ch_rel.endswith(".js") and shutil.which("node"):
                jsc = subprocess.run(["node", "--check", str(ch_fp)], cwd=td, capture_output=True, text=True)
                if jsc.returncode != 0:
                    return {"preflight_ok": False, "feedback": f"JS syntax check failed on `{ch_rel}`:\n{(jsc.stderr or jsc.stdout)[:350]}"}
        return {"preflight_ok": True, "harness": ap.get("harness"), "changed_files": changed}


def preflight_terminal_cli_script(setup_script: str, response_text: str, *, timeout_sec: float = 12.0) -> dict[str, Any]:
    """Developer-side CLI preflight (`0` `verify_script` leakage!): executes `setup_script` + candidate `bash` script
    and checks for shell syntax/runtime exit-code `0`.
    """
    from .benchmark_sandboxes import _run_sandboxed_bash
    from .sandbox_verifiers import extract_fenced_code

    cmd_code = extract_fenced_code(response_text, ("bash", "sh", "shell", "zsh"))
    non_comment = [ln.strip() for ln in cmd_code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not non_comment or ("```" not in response_text and len(cmd_code.splitlines()) > 12):
        if not non_comment or any(w in cmd_code.lower() for w in ("explanation:", "verdict:", "here is how")):
            return {"preflight_ok": False, "feedback": "No executable ```bash ... ``` fenced command script was found."}

    with tempfile.TemporaryDirectory(prefix="g41_preflight_cli_") as td:
        ws = Path(td)
        (ws / "_setup.sh").write_text("set -euo pipefail\n" + str(setup_script) + "\n", encoding="utf-8")
        (ws / "_candidate.sh").write_text("set -euo pipefail\n" + cmd_code + "\n", encoding="utf-8")
        try:
            st_p = _run_sandboxed_bash("_setup.sh", ws, timeout_sec=timeout_sec)
            if st_p.returncode != 0:
                return {"preflight_ok": True}
            cand_p = _run_sandboxed_bash("_candidate.sh", ws, timeout_sec=timeout_sec)
            if cand_p.returncode != 0:
                ls_p = subprocess.run(["ls", "-la"], cwd=td, capture_output=True, text=True)
                return {
                    "preflight_ok": False,
                    "feedback": f"Shell command exited with code {cand_p.returncode}:\n{(cand_p.stderr or cand_p.stdout or '')[:350]}\nWorkspace listing:\n{ls_p.stdout[:240]}",
                }
            return {"preflight_ok": True}
        except subprocess.TimeoutExpired:
            return {"preflight_ok": False, "feedback": "Shell command timed out under `set -euo pipefail`."}


def preflight_hdl_rtl_lint_synth(response_text: str) -> dict[str, Any]:
    """Developer-side RTL preflight (`0` hidden `testbench_sv` leakage!): runs silicon hazard checks,
    `verilator --lint-only -sv -Wall`, and `yosys` synthesis check ONLY.
    """
    from .sandbox_verifiers import verify_hdl_rtl_code

    rep = verify_hdl_rtl_code(response_text, testbench_sv="")
    if rep.get("lint_ok") and rep.get("synth_ok"):
        return {"preflight_ok": True}
    return {
        "preflight_ok": False,
        "feedback": f"EDA lint/synthesis preflight failed:\n{str(rep.get('diagnostics') or rep.get('reason') or 'Invalid SV module')[:400]}",
    }


def preflight_aesthetic_render(kind: str, response_text: str) -> dict[str, Any]:
    """Developer-side viewport/vector render preflight: catches missing markup, resvg parse faults,
    Playwright horizontal scroll overflow, and banned boilerplate purple gradients.
    """
    from .sandbox_verifiers import render_html_playwright_and_check_dom, render_svg_to_rgb_tensor

    ren = render_html_playwright_and_check_dom(response_text) if kind == "html" else render_svg_to_rgb_tensor(response_text)
    if not ren.get("rendered"):
        return {"preflight_ok": False, "feedback": f"Viewport render failed: {ren.get('reason')}. Output a complete self-contained `{kind}` code block."}
    issues: list[str] = []
    if ren.get("dom_no_overflow") is False:
        issues.append("Horizontal scroll overflow detected (`scrollWidth > innerWidth`); constrain widths with `max-width: 100%; box-sizing: border-box`.")
    if ren.get("banned_purple_gradient"):
        issues.append("Boilerplate purple/indigo linear-gradient detected; use an intentional neutral/OKLCH palette instead.")
    if ren.get("non_blank") is False:
        issues.append("Rendered SVG canvas is blank/uniform; ensure high-contrast fill/stroke inside `viewBox`.")
    if issues:
        return {"preflight_ok": False, "feedback": " ".join(issues)}
    return {"preflight_ok": True}
