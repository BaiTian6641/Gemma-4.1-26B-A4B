#!/usr/bin/env python3
"""Phase Q0-B: Real Multi-Turn Multimodal 12-Tool MCP Agent Evaluator for SiliconBench-Omni v2.0.

Connects an OpenAI/vLLM served multimodal tool-calling model (e.g. `Qwen4-35B-A3B-NVFP4` with
`--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`) directly to our
live `OmniEDAMCPServer` (plus sandboxed `workspace_read_file` & `workspace_write_file`) inside an
isolated per-task directory.

Whenever `layout_render_png` produces a custom-gate DRC PNG or 4-panel Block-PnR RUDY/IR/EM PNG,
the image is base64-encoded and injected directly into the next multimodal user observation so the
model closes the full visual-editing loop!
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from typing import Any, Mapping

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json, emit_event
from gemma41.siliconbench_eda.harness import SiliconBenchSuite
from gemma41.siliconbench_eda.omni_mcp_server import MCP_TOOL_SCHEMAS, OmniEDAMCPServer

FLAGSHIP_12_OMNI_IDS: tuple[str, ...] = (
    "L0_from_nothing_debounced_pwm_controller",
    "L0_from_nothing_tiny_sram_cache_arch_to_rtl",
    "L1_skid_buffer_full_bw",
    "L1_pdk_3stack_site_grid_and_tapcell",
    "L2_bug_axi4lite_deadlock_strb",
    "L2_layout_ihp_sg13cmos5l_5metal_pnr_pdn",
    "L3_proj_streaming_skid_dsp_and_pnr",
    "L4_epic_ff_explosion_sram_inference_debug",
    "L4_epic_ooo_ff_vs_sram_pnr_equilibrium",
    "L5_omni_custom_gate_nand2_sg13g2_mcp",
    "L5_omni_multimodal_block_pnr_visual_debug_mcp",
    "L5_omni_colleague_pr_review_anti_red_herring",
)

EXTRA_WS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "workspace_read_file",
        "description": "Read a text file inside the isolated task workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "workspace_write_file",
        "description": "Write complete contents to a file inside the isolated task workspace (creating parent dirs).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "eda_eval_block_pnr",
        "description": "Evaluate an IHP SG13CMOS5L / Sky130 / SG13G2 block PnR JSON config for exact CoreSite snapping, RUDY congestion, 2D Kirchhoff IR drop, EM limits, and render a 4-panel visual PNG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config_path": {"type": "string"},
                "out_png_path": {"type": "string"},
            },
            "required": ["config_path"],
        },
    },
]

_XML_TOOL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>|<tool_call\s+name=[\"']([^\"']+)[\"']\s*>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)


def _ensure_eda_tools_on_path(work_root: Path) -> None:
    cand_dirs = [
        work_root / "tools" / "eda-env" / "bin",
        Path.home() / "tools" / "oss-cad-suite" / "bin",
    ]
    cur = os.environ.get("PATH", "")
    parts = cur.split(os.pathsep) if cur else []
    for d in cand_dirs:
        if d.is_dir() and str(d) not in parts:
            parts.insert(0, str(d))
    os.environ["PATH"] = os.pathsep.join(parts)


def _openai_tools_payload() -> list[dict[str, Any]]:
    all_schemas = list(MCP_TOOL_SCHEMAS) + list(EXTRA_WS_TOOL_SCHEMAS)
    return [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["inputSchema"],
            },
        }
        for s in all_schemas
    ]


def _encode_png_b64(png_path: Path) -> str | None:
    if not png_path.is_file():
        return None
    try:
        img = Image.open(png_path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _post_chat(endpoint: str, body: dict[str, Any], timeout_s: float = 360.0) -> dict[str, Any]:
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _dispatch_tool(
    srv: OmniEDAMCPServer,
    ws_root: Path,
    name: str,
    arguments: Mapping[str, Any],
) -> tuple[dict[str, Any], Path | None]:
    """Execute one sandboxed MCP or workspace tool, returning `(result_dict, optional_png_path)`."""
    try:
        if name == "workspace_read_file":
            p = srv._safe(str(arguments["path"]))
            if not p.is_file():
                return {"ok": False, "error": f"FILE_NOT_FOUND:{arguments['path']}"}, None
            txt = p.read_text(encoding="utf-8", errors="replace")
            if len(txt) > 12000:
                txt = txt[:11500] + "\n... [truncated] ..."
            return {"ok": True, "path": str(arguments["path"]), "content": txt}, None

        if name == "workspace_write_file":
            rel = str(arguments["path"]).lstrip("./")
            p = srv._safe(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(arguments["content"])
            p.write_text(content, encoding="utf-8")
            return {"ok": True, "path": rel, "bytes": len(content.encode("utf-8"))}, None

        if name == "eda_eval_block_pnr":
            cfg_rel = str(arguments["config_path"])
            out_png = str(arguments.get("out_png_path") or "layout/pnr_4panel.png")
            res = srv.call_tool("layout_render_png", {"layout_path": cfg_rel, "out_png_path": out_png})
            png_p = Path(res["png_path"]) if res.get("png_path") else None
            return res, png_p

        res = srv.call_tool(name, arguments)
        png_p = Path(res["png_path"]) if name == "layout_render_png" and res.get("png_path") else None
        return res, png_p
    except Exception as exc:
        return {"ok": False, "error": f"TOOL_ERR:{type(exc).__name__}:{exc}"}, None


def _snapshot_workspace(ws_root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(ws_root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ws_root))
        if "obj_dir" in p.parts or p.name.startswith(".omni_") or p.suffix.lower() in (".png", ".gds", ".o", ".a", ".exe"):
            continue
        try:
            out[rel] = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
    # Also promote `.omni_stakeholder_log.json` to `CLARIFICATION_LOG.json` if agent didn't write it manually
    qa_log = ws_root / ".omni_stakeholder_log.json"
    if qa_log.is_file() and "CLARIFICATION_LOG.json" not in out:
        out["CLARIFICATION_LOG.json"] = qa_log.read_text(encoding="utf-8", errors="replace")
    return out


def _extract_fallback_tool_calls(content: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_XML_TOOL_RE.finditer(content)):
        try:
            if m.group(1):
                obj = json.loads(m.group(1))
                name = str(obj.get("name") or "")
                args = obj.get("arguments") or {}
            else:
                name = str(m.group(2) or "")
                args = json.loads(m.group(3) or "{}")
            if name:
                calls.append({
                    "id": f"xml_call_{idx}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                })
        except Exception:
            continue
    return calls


def _run_agent_episode(
    *,
    endpoint: str,
    model: str,
    srv: OmniEDAMCPServer,
    ws_root: Path,
    messages: list[dict[str, Any]],
    tools_payload: list[dict[str, Any]],
    max_turns: int,
    max_tokens_per_turn: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> tuple[int, list[str]]:
    """Drive bounded multi-turn MCP tool loop; returns `(total_tool_calls, tool_names_called)`."""
    tool_calls_total = 0
    tool_names: list[str] = []

    for turn in range(max_turns):
        # Keep only the latest 1 image in messages to respect vLLM `--limit-mm-per-prompt '{"image": 1}'`
        img_indices: list[int] = []
        for mi, m in enumerate(messages):
            if isinstance(m.get("content"), list):
                if any(part.get("type") == "image_url" for part in m["content"] if isinstance(part, dict)):
                    img_indices.append(mi)
        for old_i in img_indices[:-1]:
            messages[old_i]["content"] = [
                part for part in messages[old_i]["content"]
                if not (isinstance(part, dict) and part.get("type") == "image_url")
            ]

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools_payload,
            "tool_choice": "auto",
            "max_tokens": int(max_tokens_per_turn),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "chat_template_kwargs": {"enable_thinking": True},
        }
        if top_k > 0:
            body["top_k"] = int(top_k)

        data = _post_chat(endpoint, body)
        choice = data["choices"][0]
        msg = choice["message"]
        finish_reason = str(choice.get("finish_reason") or "")
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        tcalls = list(msg.get("tool_calls") or [])

        # s1 Phase-2 recovery if thinking truncated with no tool calls and no final content
        if finish_reason == "length" and not tcalls and not content.strip() and reasoning.strip():
            digest = reasoning.strip()[-8000:]
            p2_body = dict(body)
            p2_body["messages"] = list(messages) + [
                {"role": "assistant", "content": f"Working analysis:\n{digest}"},
                {"role": "user", "content": "Stop thinking and immediately call the next required tool or finish."},
            ]
            p2_body["max_tokens"] = 2048
            p2_body["chat_template_kwargs"] = {"enable_thinking": False}
            p2_data = _post_chat(endpoint, p2_body)
            msg = p2_data["choices"][0]["message"]
            content = str(msg.get("content") or "")
            tcalls = list(msg.get("tool_calls") or [])

        if not tcalls and content:
            tcalls = _extract_fallback_tool_calls(content)

        if not tcalls:
            messages.append({"role": "assistant", "content": content})
            break

        assistant_rec: dict[str, Any] = {"role": "assistant", "content": content or "", "tool_calls": tcalls}
        messages.append(assistant_rec)

        pending_images: list[tuple[str, str]] = []
        for tc in tcalls:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            try:
                args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            except Exception:
                args_dict = {}
            tool_calls_total += 1
            tool_names.append(tname)
            res, png_p = _dispatch_tool(srv, ws_root, tname, args_dict)
            # Keep tool output compact to avoid blowing context
            res_json = json.dumps(res, ensure_ascii=False)
            if len(res_json) > 5500:
                res_json = res_json[:5200] + '... "truncated": true}'
            messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or f"call_{tool_calls_total}"),
                "name": tname,
                "content": res_json,
            })
            if png_p is not None:
                b64 = _encode_png_b64(png_p)
                if b64:
                    pending_images.append((str(png_p.name), b64))
            # Enforce REAL hard context compaction when the agent seals `context_compact_checkpoint`!
            if tname == "context_compact_checkpoint" and res.get("ok"):
                ledger_txt = (ws_root / "STATE_LEDGER.json").read_text(encoding="utf-8", errors="replace") if (ws_root / "STATE_LEDGER.json").is_file() else "{}"
                nb_txt = (ws_root / "LAB_NOTEBOOK.md").read_text(encoding="utf-8", errors="replace") if (ws_root / "LAB_NOTEBOOK.md").is_file() else ""
                sys_m = messages[0]
                messages[:] = [
                    sys_m,
                    {
                        "role": "user",
                        "content": (
                            f"[HARD CONTEXT COMPACTION BARRIER SEALED: `{res.get('checkpoint_sealed')}`]\n"
                            f"All prior chat turns have been discarded. Resume strictly from your compact working memory:\n\n"
                            f"### `STATE_LEDGER.json`\n```json\n{ledger_txt.strip()}\n```\n\n"
                            f"### `LAB_NOTEBOOK.md`\n```markdown\n{nb_txt.strip()}\n```\n\n"
                            "Continue with the next stage (e.g. call `eco_fetch_order` or verify remaining files)."
                        ),
                    },
                ]
                break

        if pending_images:
            # Attach the latest rendered layout/4-panel PNG for live visual VLM inspection
            img_name, b64 = pending_images[-1]
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": f"Rendered visual layout image `{img_name}` from your tool call above. Inspect visually and continue fixing any remaining DRC/LVS/RUDY/IR/EM violations."},
                ],
            })

        if turn == max_turns - 2:
            messages.append({
                "role": "user",
                "content": "You have 1 tool turn left. Ensure all required target files and `STATE_LEDGER.json`/`LAB_NOTEBOOK.md` (if required) are written cleanly inside the workspace, then conclude.",
            })

    return tool_calls_total, tool_names


def _evaluate_mcp_task(
    *,
    endpoint: str,
    model: str,
    suite: SiliconBenchSuite,
    task: dict[str, Any],
    tools_payload: list[dict[str, Any]],
    max_turns: int,
    max_tokens_per_turn: int,
    allow_revision: bool,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    tid = str(task["id"])
    t0 = time.perf_counter()
    ws_root = Path(tempfile.mkdtemp(prefix=f"omni_mcp_{tid[:20]}_"))
    try:
        # Materialize starter workspace
        for rel, content in task["starter_files"].items():
            fp = ws_root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        srv = OmniEDAMCPServer(
            ws_root,
            stakeholder_qa=task.get("stakeholder_qa"),
            eco_payload=task.get("eco_payload"),
        )
        target_files = list(task.get("golden_patch", {}).keys())
        starter_list = sorted(task["starter_files"].keys())

        sys_prompt = (
            "You are an autonomous Principal Silicon Design & Verification Engineer solving a live chip-design "
            "workspace task via real EDA & IC-layout MCP tools. ALWAYS verify your work with real tools "
            "(`eda_run_verilator`, `eda_run_yosys_abc`, `layout_run_drc_lvs_pex`, `layout_render_png`, "
            "`eda_eval_block_pnr`, `stakeholder_ask`, `notebook_update_ledger`) before finishing! "
            "Do NOT guess grid coordinates or EM/IR math mentally when tools can verify them live. "
            "Keep thinking concise and tool-driven."
        )
        intro_lines = [
            f"Task ID: `{tid}` (tier: `{task['tier']}`, category: `{task['category']}`).",
            f"Workspace starter files: {', '.join(f'`{f}`' for f in starter_list)}.",
            f"Required deliverable files to update/create in workspace: {', '.join(f'`{f}`' for f in target_files)}.",
            "",
            "Start by inspecting README/brief and starter files (via `workspace_read_file` or below), use `stakeholder_ask` if the brief has missing/conflicting requirements, use EDA/layout MCP tools to iteratively verify until 100% clean, update `STATE_LEDGER.json` & `LAB_NOTEBOOK.md` via `notebook_update_ledger` if required, then reply DONE.",
            "",
        ]
        # Inline concise starter files so turn-1 starts immediately without burning turns just reading README
        for rel, content in task["starter_files"].items():
            if len(content) <= 5000:
                intro_lines.append(f"### `{rel}`\n```\n{content.rstrip()}\n```")
        user_text = "\n".join(intro_lines)

        # Pre-render initial PNG if multimodal layout/block-pnr task
        init_content: Any = user_text
        cat = str(task.get("category", ""))
        if cat == "omni_custom_gate_mcp":
            r0 = srv.call_tool("layout_render_png", {
                "layout_path": task["layout_relpath"],
                "out_png_path": "layout/initial_drc.png",
                "schematic_path": task["schematic_relpath"],
            })
            b64 = _encode_png_b64(Path(r0["png_path"])) if r0.get("png_path") else None
            if b64:
                init_content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": user_text + f"\n\nInitial DRC/LVS render summary: {json.dumps({k: v for k, v in r0.items() if k != 'png_path'})}"},
                ]
        elif cat == "omni_multimodal_block_pnr":
            r0 = srv.call_tool("layout_render_png", {
                "layout_path": task["block_pnr_relpath"],
                "out_png_path": "layout/initial_pnr4.png",
            })
            b64 = _encode_png_b64(Path(r0["png_path"])) if r0.get("png_path") else None
            if b64:
                init_content = [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": user_text + f"\n\nInitial 4-panel Block-PnR summary: {json.dumps({k: v for k, v in r0.items() if k != 'png_path'})}"},
                ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": init_content},
        ]

        # Attempt 0: Zero-Hint multi-turn MCP loop
        tc0, tn0 = _run_agent_episode(
            endpoint=endpoint,
            model=model,
            srv=srv,
            ws_root=ws_root,
            messages=messages,
            tools_payload=tools_payload,
            max_turns=max_turns,
            max_tokens_per_turn=max_tokens_per_turn,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )
        sub0 = _snapshot_workspace(ws_root)
        g0 = suite.grade_files(task, sub0, run_yosys=True)

        # Attempt 1: Max 1-Round Revision if Attempt 0 failed
        g1 = None
        tc1 = 0
        tn1: list[str] = []
        if allow_revision and not g0["passed"]:
            hint = str(task.get("hint_level_1") or "").strip()
            rev_msg = (
                f"Attempt 0 verification FAILED for `{tid}`.\n"
                f"Exact verifier diagnostic: `{g0.get('diag', 'FAIL')}`\n"
                + (f"Minimal Revision Hint (1-Round Max): {hint}\n" if hint else "")
                + "Use the workspace & EDA/layout MCP tools to fix the exact root cause and verify cleanly before finishing."
            )
            messages.append({"role": "user", "content": rev_msg})
            tc1, tn1 = _run_agent_episode(
                endpoint=endpoint,
                model=model,
                srv=srv,
                ws_root=ws_root,
                messages=messages,
                tools_payload=tools_payload,
                max_turns=max(4, max_turns // 2),
                max_tokens_per_turn=max_tokens_per_turn,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
            sub1 = _snapshot_workspace(ws_root)
            g1 = suite.grade_files(task, sub1, run_yosys=True)

        final_g = g1 if g1 is not None else g0
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "task_id": tid,
            "tier": task["tier"],
            "category": task["category"],
            "omni_axes": list(task.get("omni_axes") or ()),
            "mcp_tool_calls_attempt_0": tc0,
            "mcp_tools_attempt_0": tn0,
            "mcp_tool_calls_attempt_1": tc1,
            "mcp_tools_attempt_1": tn1,
            "attempt_0": {
                "passed": bool(g0["passed"]),
                "score": float(g0["score"]),
                "composite_ppa_score": g0.get("composite_ppa_score"),
                "diag": str(g0.get("diag", ""))[:260],
            },
            "attempt_1": (
                {
                    "passed": bool(g1["passed"]),
                    "score": float(g1["score"]),
                    "composite_ppa_score": g1.get("composite_ppa_score"),
                    "diag": str(g1.get("diag", ""))[:260],
                }
                if g1 is not None
                else None
            ),
            "passed": bool(final_g["passed"]),
            "score": float(final_g["score"]),
            "composite_ppa_score": final_g.get("composite_ppa_score"),
            "final_diag": str(final_g.get("diag", ""))[:260],
            "elapsed_s": elapsed,
        }
    finally:
        shutil.rmtree(ws_root, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live 12-Tool MCP Multi-Turn Multimodal SiliconBench-Omni Evaluator")
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--openai-base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--openai-model", type=str, default="qwen4-35b-a3b-nvfp4")
    ap.add_argument("--model-label", type=str, required=True)
    ap.add_argument("--subset", type=str, default="flagship12")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens-per-turn", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--allow-revision", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    _ensure_eda_tools_on_path(args.work_root)
    suite = SiliconBenchSuite()
    tasks = [suite.by_id[tid] for tid in FLAGSHIP_12_OMNI_IDS] if args.subset == "flagship12" else suite.get_subset(args.subset)
    endpoint = args.openai_base_url.rstrip("/") + "/chat/completions"
    tools_payload = _openai_tools_payload()

    done_by_id: dict[str, dict[str, Any]] = {}
    if args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        for r in prev.get("tasks") or []:
            done_by_id[str(r["task_id"])] = r

    task_order = [str(t["id"]) for t in tasks]
    rows_by_id: dict[str, dict[str, Any]] = dict(done_by_id)
    lock = threading.Lock()
    payload: dict[str, Any] = {}

    def _record(row: dict[str, Any]) -> None:
        nonlocal payload
        with lock:
            rows_by_id[row["task_id"]] = row
            ordered = [rows_by_id[k] for k in task_order if k in rows_by_id]
            a0_p = sum(1 for r in ordered if r["attempt_0"]["passed"])
            fin_p = sum(1 for r in ordered if r["passed"])
            tot_calls = sum(r["mcp_tool_calls_attempt_0"] + r["mcp_tool_calls_attempt_1"] for r in ordered)
            print(
                f"[{len(ordered):02d}/{len(tasks):02d}] {row['task_id']:46s} | A0={int(row['attempt_0']['passed'])} F={int(row['passed'])} | calls={row['mcp_tool_calls_attempt_0']}+{row['mcp_tool_calls_attempt_1']} ({row['elapsed_s']:.1f}s) | {row['final_diag'][:65]}",
                flush=True,
            )
            radar_a0 = suite.compute_7axis_radar([
                {"task_id": r["task_id"], "tier": r["tier"], "omni_axes": r["omni_axes"], "passed": r["attempt_0"]["passed"], "score": r["attempt_0"]["score"], "composite_ppa_score": r["attempt_0"].get("composite_ppa_score")}
                for r in ordered
            ])
            radar_fin = suite.compute_7axis_radar(ordered)
            by_tier: dict[str, list[dict[str, Any]]] = {}
            for r in ordered:
                by_tier.setdefault(r["tier"], []).append(r)
            prog = suite.evaluate_6stage_progression(by_tier)
            payload = {
                "model_label": args.model_label,
                "mode": "live_12tool_multimodal_mcp_agent",
                "subset": args.subset,
                "max_turns": args.max_turns,
                "evaluated": len(ordered),
                "total": len(tasks),
                "attempt_0_passed": a0_p,
                "attempt_0_pass_rate": round(a0_p / max(1, len(ordered)), 4),
                "final_passed": fin_p,
                "final_pass_rate": round(fin_p / max(1, len(ordered)), 4),
                "total_mcp_tool_calls": tot_calls,
                "radar_7axis_attempt_0": radar_a0,
                "radar_7axis_final": radar_fin,
                "progression_6stage": prog,
                "tasks": ordered,
            }
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(args.out_json, payload)
            emit_event("siliconbench_omni_mcp_done", model=args.model_label, task_id=row["task_id"], a0=int(row["attempt_0"]["passed"]), final=int(row["passed"]))

    pending = [t for t in tasks if str(t["id"]) not in done_by_id]
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = {
            ex.submit(
                _evaluate_mcp_task,
                endpoint=endpoint,
                model=args.openai_model,
                suite=suite,
                task=t,
                tools_payload=tools_payload,
                max_turns=args.max_turns,
                max_tokens_per_turn=args.max_tokens_per_turn,
                allow_revision=args.allow_revision,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            ): t
            for t in pending
        }
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                row = fut.result()
            except Exception as exc:
                row = {
                    "task_id": str(t["id"]),
                    "tier": t["tier"],
                    "category": t["category"],
                    "omni_axes": list(t.get("omni_axes") or ()),
                    "mcp_tool_calls_attempt_0": 0,
                    "mcp_tools_attempt_0": [],
                    "mcp_tool_calls_attempt_1": 0,
                    "mcp_tools_attempt_1": [],
                    "attempt_0": {"passed": False, "score": 0.0, "diag": f"exc:{exc}"},
                    "attempt_1": None,
                    "passed": False,
                    "score": 0.0,
                    "final_diag": f"exc:{exc}",
                    "elapsed_s": 0.0,
                }
            _record(row)

    print("\n=== FINAL LIVE MCP SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in payload.items() if k != "tasks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
