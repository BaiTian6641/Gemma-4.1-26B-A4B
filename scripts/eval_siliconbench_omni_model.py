#!/usr/bin/env python3
"""Real-Model Dual-Blackwell Evaluator for SiliconBench-Omni v2.0 (80 Tasks, 6 Stages, 7-Axis Radar).

Evaluates Base `nvidia/Gemma-4-26B-A4B-NVFP4` or any fine-tuned checkpoint slot (including 42-layer
looped `v6_inkling_loop` via `middle_loop_adapter.safetensors`) across SiliconBench-Omni v2.0:
  - Zero-Hint Attempt 0 -> Max-1-Round Minimal-Hint Revision Attempt 1 (Dual-Column Scorecard)
  - Real Multimodal PNG Vision Input (`PIL.Image` -> Gemma 4 Vision Tower) for custom-gate DRC/LVS
    and 4-panel Block-PnR RUDY/IR/EM visual debugging tasks
  - Live `Verilator` + `Yosys/ABC` + `GDSII/DRC/LVS/PEX` + `2D Kirchhoff PDN` + `Write-as-You-Go`
    ledger + `Log-to-Report` fact-checking grading
  - Incremental JSON checkpointing, 7-Axis Capability Radar, and 6-Stage Progression Gates.
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gemma41.common import atomic_write_json, emit_event
from gemma41.guard_rsi import strip_think_block
from gemma41.siliconbench_eda.custom_layout_engine import (
    render_block_pnr_4panel_png,
    render_custom_layout_png,
    run_custom_layout_drc_lvs_pex,
)
from gemma41.siliconbench_eda.harness import SiliconBenchSuite
from gemma41.siliconbench_eda.omni_mcp_server import OmniEDAMCPServer
from gemma41.siliconbench_eda.tier5_omni_layout_mcp import evaluate_multimodal_block_pnr_sg13cmos5l


def _make_openai_generator(
    *,
    base_url: str,
    model_name: str,
    temperature: float,
    top_p: float,
    top_k: int | None,
    api_key: str = "EMPTY",
    timeout_s: float = 420.0,
    guaranteed_answer_tokens: int = 4096,
    force_no_thinking: bool = False,
) -> Callable[..., str]:
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _post(body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _gen(
        prompt: str,
        *,
        image: Image.Image | None = None,
        system_harness: str = "",
        enable_thinking: bool = True,
        max_new_tokens: int = 4096,
    ) -> str:
        use_thinking = bool(enable_thinking) and (not force_no_thinking)
        messages: list[dict[str, Any]] = []
        if system_harness.strip():
            messages.append({"role": "system", "content": system_harness.strip()})
        if image is not None:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            })
        else:
            messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "chat_template_kwargs": {"enable_thinking": use_thinking},
        }
        if top_k is not None and top_k > 0:
            body["top_k"] = int(top_k)

        data = _post(body)
        choice = data["choices"][0]
        finish_reason = str(choice.get("finish_reason") or "")
        msg = choice["message"]
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")

        # s1-style Phase-2 guaranteed-answer recovery if Phase-1 exhausted its budget inside `<think>`
        # before emitting final `<file>` blocks (zero hints injected; uses ONLY the model's own partial reasoning).
        needs_phase2 = (
            use_thinking
            and guaranteed_answer_tokens > 0
            and finish_reason == "length"
            and (not content.strip() or ("<file" not in content and "```" not in content))
            and bool(reasoning.strip())
        )
        if needs_phase2:
            reasoning_digest = reasoning.strip()
            if len(reasoning_digest) > 14000:
                reasoning_digest = (
                    reasoning_digest[:4000]
                    + "\n... [middle reasoning condensed] ...\n"
                    + reasoning_digest[-10000:]
                )
            p2_messages = list(messages) + [
                {"role": "assistant", "content": f"Working analysis notes:\n{reasoning_digest}"},
                {
                    "role": "user",
                    "content": (
                        "Stop further reasoning immediately and output ONLY the final complete deliverable "
                        "following the exact `<file path=\"...\">...</file>` format requested above. "
                        "Include every required file in full with no ellipsis."
                    ),
                },
            ]
            p2_body: dict[str, Any] = {
                "model": model_name,
                "messages": p2_messages,
                "max_tokens": int(guaranteed_answer_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if top_k is not None and top_k > 0:
                p2_body["top_k"] = int(top_k)
            p2_data = _post(p2_body)
            p2_msg = p2_data["choices"][0]["message"]
            p2_content = str(p2_msg.get("content") or "").strip()
            if p2_content:
                content = p2_content

        if reasoning and "<think>" not in content:
            return f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
        return content.strip()

    return _gen


# Curated 12-task flagship cross-section spanning ALL 6 stages (L0..L5_omni) and ALL 7 capability axes
FLAGSHIP_12_OMNI_IDS: tuple[str, ...] = (
    # Stage 0: L0_from_nothing (2)
    "L0_from_nothing_debounced_pwm_controller",
    "L0_from_nothing_tiny_sram_cache_arch_to_rtl",
    # Stage 1: L1_foundation (2)
    "L1_skid_buffer_full_bw",
    "L1_pdk_3stack_site_grid_and_tapcell",
    # Stage 2: L2_advanced (2)
    "L2_bug_axi4lite_deadlock_strb",
    "L2_layout_ihp_sg13cmos5l_5metal_pnr_pdn",
    # Stage 3: L3_long_horizon (1)
    "L3_proj_streaming_skid_dsp_and_pnr",
    # Stage 4: L4_epic (2 — Exponential PPA)
    "L4_epic_ff_explosion_sram_inference_debug",
    "L4_epic_ooo_ff_vs_sram_pnr_equilibrium",
    # Stage 5: L5_omni (3 — Multimodal Custom Gate, Multimodal 4-Panel PnR, PR Anti-Red-Herring + Signoff)
    "L5_omni_custom_gate_nand2_sg13g2_mcp",
    "L5_omni_multimodal_block_pnr_visual_debug_mcp",
    "L5_omni_colleague_pr_review_anti_red_herring",
)

_FILE_TAG_RE = re.compile(r'<file\s+path=["\']([^"\']+)["\']\s*>(.*?)</file>', re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_CLARIFY_RE = re.compile(r"<clarify>(.*?)</clarify>", re.DOTALL | re.IGNORECASE)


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


def _render_task_visual_image(task: Mapping[str, Any], files: Mapping[str, str]) -> tuple[Image.Image | None, str]:
    """Render live starter/attempt multimodal PNG for visual inspection by Gemma 4's Vision Tower."""
    cat = str(task.get("category", ""))
    td = Path(tempfile.mkdtemp(prefix="omni_vlm_render_"))
    try:
        if cat == "omni_custom_gate_mcp":
            lay_obj = json.loads(files.get(task["layout_relpath"], "{}"))
            sch_obj = json.loads(files.get(task["schematic_relpath"], "{}"))
            rep = run_custom_layout_drc_lvs_pex(lay_obj, expected_schematic=sch_obj)
            out_p = Path(render_custom_layout_png(lay_obj, rep, td / "layout.png"))
            img = Image.open(out_p).convert("RGB")
            img.load()
            summary = f"DRC={rep['drc_count']} ({[v['rule'] + ': ' + v['msg'] for v in rep['drc_violations'][:4]]}), LVS_clean={rep['lvs_clean']} ({rep['lvs_violations'][:2]})"
            return img, summary
        if cat == "omni_multimodal_block_pnr":
            cfg_obj = json.loads(files.get(task["block_pnr_relpath"], "{}"))
            ev = evaluate_multimodal_block_pnr_sg13cmos5l(cfg_obj)
            grids = ev["grids"]
            out_p = Path(
                render_block_pnr_4panel_png(
                    die_w_um=320.0,
                    die_h_um=320.0,
                    macros=cfg_obj.get("macros") or [],
                    halo_um=float(cfg_obj.get("macro_halo_um", 6.0)),
                    rudy_grid=grids["rudy"],
                    ir_grid_mv=grids["ir_mv"],
                    em_ratio_grid=grids["em_ratio"],
                    pdk=str(cfg_obj.get("pdk", "ihp-sg13cmos5l")),
                    out_png=td / "pnr4.png",
                )
            )
            img = Image.open(out_p).convert("RGB")
            img.load()
            summary = f"4-panel render: passed={ev['passed']}, violations={ev['violations'][:5]}, metrics={ev['metrics']}"
            return img, summary
    except Exception:
        return None, ""
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return None, ""


def _target_editable_paths(task: Mapping[str, Any]) -> list[str]:
    """Identify the exact workspace paths expected to be authored/edited (excluding read-only README/briefs/smoke)."""
    paths: list[str] = []
    for k in task.get("golden_patch", {}).keys():
        if k not in paths:
            paths.append(str(k))
    return paths


def _build_attempt0_prompt(task: Mapping[str, Any], visual_note: str = "", clarification_note: str = "") -> str:
    """Construct a strict ZERO-HINT Attempt 0 prompt from starter files ONLY."""
    editable = _target_editable_paths(task)
    lines = [
        f"You are solving a real chip-design engineering task (`{task['id']}`, tier `{task['tier']}`).",
        "All files are graded by live Verilator, Yosys+ABC synthesis, 2D geometric DRC/LVS/PEX, or 2D Kirchhoff PDN solvers.",
        "",
        "## Workspace Starter Files",
    ]
    for rel, content in task["starter_files"].items():
        # Truncate very long static files gently if needed, though SiliconBench starter files are concise
        trimmed = content if len(content) <= 9000 else (content[:8500] + "\n... [truncated] ...\n")
        lines.append(f"### `{rel}`\n```\n{trimmed.rstrip()}\n```")

    if visual_note:
        lines.append(f"\n## Attached Multimodal Visual Render Summary\n{visual_note}")
    if clarification_note:
        lines.append(f"\n## Confirmed Stakeholder Clarifications\n{clarification_note}")

    lines.extend([
        "",
        "## Output Contract (Strict)",
        f"Return COMPLETE updated contents for every required target file: {', '.join(f'`{p}`' for p in editable)}.",
    ])
    if "STATE_LEDGER.json" in editable:
        lines.append(
            "Format note for `STATE_LEDGER.json`: valid JSON object with keys `stages` (list), `decisions` (list of >=2 concise strings), "
            "`measured_metrics` (dict of numeric metrics), `open_risks` (list), `next_actions` (list), and `compaction_checkpoints` (list if checkpoint required). "
            "Keep `STATE_LEDGER.json` + `LAB_NOTEBOOK.md` concise (`<= 10 KB` total, no raw tool log dumps)."
        )
    lines.extend([
        "Wrap EACH file strictly in XML file tags (no ellipsis or partial diffs):",
        '<file path="relative/path.ext">',
        "... complete file contents ...",
        "</file>",
    ])
    return "\n".join(lines)


def _parse_submitted_files(
    reply_text: str,
    task: Mapping[str, Any],
    base_files: Mapping[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Extract `<file path="...">...</file>` blocks (with clean fenced fallback) merged over `base_files`."""
    _, body = strip_think_block(reply_text)
    out = dict(base_files)
    parsed_paths: list[str] = []

    for m in _FILE_TAG_RE.finditer(body):
        rel = m.group(1).strip().lstrip("./")
        content = m.group(2).strip("\r\n") + "\n"
        if rel:
            out[rel] = content
            if rel not in parsed_paths:
                parsed_paths.append(rel)

    if not parsed_paths:
        # Fallback: map fenced code blocks onto editable paths by extension
        editable = _target_editable_paths(task)
        fences = [(m.group(1).lower().strip(), m.group(2).strip("\r\n") + "\n") for m in _FENCE_RE.finditer(body)]
        used_fence_idxs: set[int] = set()
        for rel in editable:
            ext = Path(rel).suffix.lower()
            for fi, (lang, code) in enumerate(fences):
                if fi in used_fence_idxs:
                    continue
                if ext == ".sv" and lang in ("systemverilog", "sv", "verilog", "v") and "module " in code:
                    out[rel] = code
                    parsed_paths.append(rel)
                    used_fence_idxs.add(fi)
                    break
                if ext == ".json" and lang in ("json", ""):
                    try:
                        parsed_j = json.loads(code)
                        if rel == "STATE_LEDGER.json" and not isinstance(parsed_j, dict):
                            continue
                        out[rel] = code
                        parsed_paths.append(rel)
                        used_fence_idxs.add(fi)
                        break
                    except Exception:
                        pass
                if ext == ".tcl" and lang in ("tcl", ""):
                    out[rel] = code
                    parsed_paths.append(rel)
                    used_fence_idxs.add(fi)
                    break
    return out, parsed_paths


def _evaluate_single_task(
    gen_fn: Callable[..., str],
    suite: SiliconBenchSuite,
    task: dict[str, Any],
    *,
    max_new_tokens: int,
    allow_revision: bool,
    system_harness: str,
) -> dict[str, Any]:
    tid = str(task["id"])
    t0 = time.perf_counter()

    # Optional 1-turn stakeholder clarification for L0 tasks with ambiguous/conflicting briefs
    clarification_note = ""
    base_files = dict(task["starter_files"])
    if task.get("stakeholder_qa"):
        td = Path(tempfile.mkdtemp(prefix="omni_clar_"))
        try:
            srv = OmniEDAMCPServer(td, stakeholder_qa=task["stakeholder_qa"])
            brief = base_files.get("PRODUCT_BRIEF.md", "")
            q_prompt = (
                "Read this incomplete/conflicting hardware brief and output ONE concise clarification question "
                "inside `<clarify>...</clarify>` asking about the missing or conflicting hardware details:\n\n" + brief
            )
            q_reply = gen_fn(
                q_prompt,
                system_harness=system_harness,
                enable_thinking=False,
                max_new_tokens=200,
            )
            m_q = _CLARIFY_RE.search(q_reply)
            q_txt = (m_q.group(1).strip() if m_q else q_reply.strip()[:240]) or "Clarify missing hardware constraints."
            ans_obj = srv.call_tool("stakeholder_ask", {"question": q_txt})
            clar_entries = [{"turn": 1, "question": q_txt, "answer": ans_obj.get("answer", "")}]
            base_files["CLARIFICATION_LOG.json"] = json.dumps(clar_entries, indent=2) + "\n"
            clarification_note = f"Q: {q_txt}\nA: {ans_obj.get('answer', '')}"
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # Attempt 0: Zero-Hint (with real PIL PNG image for multimodal layout tasks!)
    img0, vis_note0 = _render_task_visual_image(task, base_files)
    prompt0 = _build_attempt0_prompt(task, visual_note=vis_note0, clarification_note=clarification_note)
    reply0 = gen_fn(
        prompt0,
        image=img0,
        system_harness=system_harness,
        enable_thinking=True,
        max_new_tokens=max_new_tokens,
    )
    sub0, parsed0 = _parse_submitted_files(reply0, task, base_files)
    g0 = suite.grade_files(task, sub0, run_yosys=True)

    # Attempt 1: Max 1-Round Revision (only if Attempt 0 failed and allow_revision=True)
    g1 = None
    reply1 = ""
    parsed1: list[str] = []
    if allow_revision and not g0["passed"]:
        hint = str(task.get("hint_level_1") or "").strip()
        img1, vis_note1 = _render_task_visual_image(task, sub0)
        rev_lines = [
            f"Your Attempt 0 submission for `{tid}` FAILED live verification.",
            f"Failure diagnostic: `{g0.get('diag', 'FAIL')}`",
        ]
        if hint:
            rev_lines.append(f"Minimal Revision Hint (1-Round Max): {hint}")
        if vis_note1:
            rev_lines.append(f"Updated Visual Render Diagnostic: {vis_note1}")
        rev_lines.extend([
            "",
            "Fix the exact issues and return COMPLETE updated `<file path=\"...\">...</file>` blocks for all required files:",
            ", ".join(f"`{p}`" for p in _target_editable_paths(task)),
        ])
        rev_prompt = prompt0 + "\n\n---\n## Revision Round 1 Feedback\n" + "\n".join(rev_lines)
        reply1 = gen_fn(
            rev_prompt,
            image=(img1 if img1 is not None else img0),
            system_harness=system_harness,
            enable_thinking=True,
            max_new_tokens=max_new_tokens,
        )
        sub1, parsed1 = _parse_submitted_files(reply1, task, sub0)
        g1 = suite.grade_files(task, sub1, run_yosys=True)

    final_g = g1 if g1 is not None else g0
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "task_id": tid,
        "tier": task["tier"],
        "category": task["category"],
        "omni_axes": list(task.get("omni_axes") or ()),
        "multimodal_image_fed": img0 is not None,
        "attempt_0": {
            "passed": bool(g0["passed"]),
            "score": float(g0["score"]),
            "composite_ppa_score": g0.get("composite_ppa_score"),
            "diag": str(g0.get("diag", ""))[:260],
            "reply_chars": len(reply0),
            "parsed_files": parsed0,
        },
        "attempt_1": (
            {
                "passed": bool(g1["passed"]),
                "score": float(g1["score"]),
                "composite_ppa_score": g1.get("composite_ppa_score"),
                "diag": str(g1.get("diag", ""))[:260],
                "reply_chars": len(reply1),
                "parsed_files": parsed1,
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-Model Dual-Blackwell SiliconBench-Omni v2.0 Evaluator")
    ap.add_argument("--work-root", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--base-model-dir", type=Path, default=None)
    ap.add_argument("--checkpoint-slot", type=Path, default=None, help="Optional fine-tuned slot (e.g. v6-b); omit for Base model")
    ap.add_argument("--openai-base-url", type=str, default="", help="Optional OpenAI/vLLM endpoint e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--openai-model", type=str, default="", help="Served model ID for --openai-base-url")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--model-label", type=str, required=True)
    ap.add_argument("--subset", type=str, default="flagship12", help="flagship12 | all | from_nothing | foundation | advanced | long_horizon | epic | omni")
    ap.add_argument("--task-ids", type=str, default="", help="Optional comma-separated task IDs overriding --subset")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--guaranteed-answer-tokens", type=int, default=4096, help="Phase-2 non-thinking answer budget if Phase-1 truncates inside <think>")
    ap.add_argument("--no-thinking", action="store_true", help="Disable thinking mode on OpenAI/vLLM endpoints")
    ap.add_argument("--concurrency", type=int, default=1, help="Concurrent task workers (OpenAI/vLLM mode only)")
    ap.add_argument("--allow-revision", action="store_true", help="Enable Max-1-Round Minimal-Hint Revision on Attempt 0 failures")
    ap.add_argument("--system-harness", type=str, default="")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    _ensure_eda_tools_on_path(args.work_root)
    suite = SiliconBenchSuite()

    if args.task_ids.strip():
        tasks = [suite.by_id[x.strip()] for x in args.task_ids.split(",") if x.strip()]
    elif args.subset.strip().lower() == "flagship12":
        tasks = [suite.by_id[tid] for tid in FLAGSHIP_12_OMNI_IDS]
    else:
        tasks = suite.get_subset(args.subset)

    # Resume incrementally if partial results already exist
    done_by_id: dict[str, dict[str, Any]] = {}
    if args.out_json.is_file():
        prev = json.loads(args.out_json.read_text(encoding="utf-8"))
        for row in prev.get("tasks") or []:
            done_by_id[str(row["task_id"])] = row

    bundle = None
    if args.openai_base_url.strip():
        gen_fn = _make_openai_generator(
            base_url=args.openai_base_url.strip(),
            model_name=args.openai_model.strip() or args.model_label,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            guaranteed_answer_tokens=args.guaranteed_answer_tokens,
            force_no_thinking=args.no_thinking,
        )
    else:
        import torch
        from gemma41.frontier_eval import generate_gemma4_reply
        from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4

        base_dir = args.base_model_dir or (args.work_root / "base" / "Gemma-4-26B-A4B-NVFP4")
        bundle = load_split_memory_gemma4_nvfp4(
            base_dir,
            device="cuda:0",
            nvfp4_qat=False,
            hbm_resident_layers=0,
            gradient_checkpointing=False,
        )
        if args.checkpoint_slot is not None:
            bundle.load_full_split_state(args.checkpoint_slot)
        inner_m = getattr(bundle.model, "model", bundle.model)
        for v_attr in ("vision_tower", "embed_vision", "multi_modal_projector"):
            v_mod = getattr(inner_m, v_attr, None)
            if v_mod is not None and hasattr(v_mod, "to"):
                v_mod.to(device=bundle.primary_device, dtype=torch.bfloat16)
        bundle.enable_gpu_nvfp4_eval_cache()

        def gen_fn(
            prompt: str,
            *,
            image: Image.Image | None = None,
            system_harness: str = "",
            enable_thinking: bool = True,
            max_new_tokens: int = 2048,
        ) -> str:
            return generate_gemma4_reply(
                bundle,
                prompt,
                image=image,
                system_harness=system_harness,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
                temperature=args.temperature,
            )

    try:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        rows_by_id: dict[str, dict[str, Any]] = {}
        payload: dict[str, Any] = {}
        lock = threading.Lock()
        task_order = [str(t["id"]) for t in tasks]

        def _checkpoint_and_print(idx_label: str, row: dict[str, Any], cached: bool = False) -> None:
            nonlocal payload
            with lock:
                rows_by_id[str(row["task_id"])] = row
                ordered_rows = [rows_by_id[k] for k in task_order if k in rows_by_id]
                a0_p = int(row["attempt_0"]["passed"])
                f_p = int(row["passed"])
                tag = "[CACHED] " if cached else ""
                print(
                    f"[{len(ordered_rows):02d}/{len(tasks):02d}] {tag}{row['task_id']:46s} | A0={a0_p} Final={f_p} ({row['elapsed_s']:.1f}s) | {row['final_diag'][:75]}",
                    flush=True,
                )
                if cached:
                    return
                a0_pass = sum(1 for r in ordered_rows if r["attempt_0"]["passed"])
                fin_pass = sum(1 for r in ordered_rows if r["passed"])
                radar_a0 = suite.compute_7axis_radar(
                    [
                        {
                            "task_id": r["task_id"],
                            "tier": r["tier"],
                            "omni_axes": r["omni_axes"],
                            "passed": r["attempt_0"]["passed"],
                            "score": r["attempt_0"]["score"],
                            "composite_ppa_score": r["attempt_0"].get("composite_ppa_score"),
                        }
                        for r in ordered_rows
                    ]
                )
                radar_fin = suite.compute_7axis_radar(ordered_rows)
                by_tier: dict[str, list[dict[str, Any]]] = {}
                for r in ordered_rows:
                    by_tier.setdefault(r["tier"], []).append(r)
                prog = suite.evaluate_6stage_progression(by_tier)
                payload = {
                    "model_label": args.model_label,
                    "checkpoint_slot": args.openai_model or (str(args.checkpoint_slot) if args.checkpoint_slot else "base"),
                    "subset": args.subset,
                    "allow_revision": args.allow_revision,
                    "max_new_tokens": args.max_new_tokens,
                    "guaranteed_answer_tokens": args.guaranteed_answer_tokens,
                    "no_thinking": args.no_thinking,
                    "evaluated": len(ordered_rows),
                    "total": len(tasks),
                    "attempt_0_passed": a0_pass,
                    "attempt_0_pass_rate": round(a0_pass / max(1, len(ordered_rows)), 4),
                    "final_passed": fin_pass,
                    "final_pass_rate": round(fin_pass / max(1, len(ordered_rows)), 4),
                    "radar_7axis_attempt_0": radar_a0,
                    "radar_7axis_final": radar_fin,
                    "progression_6stage": prog,
                    "tasks": ordered_rows,
                }
                args.out_json.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(args.out_json, payload)
                emit_event("siliconbench_omni_task_done", model=args.model_label, task_id=row["task_id"], a0=a0_p, final=f_p, elapsed_s=row["elapsed_s"])

        pending_tasks: list[dict[str, Any]] = []
        for idx, task in enumerate(tasks, start=1):
            tid = str(task["id"])
            if tid in done_by_id:
                _checkpoint_and_print(f"{idx:02d}", done_by_id[tid], cached=True)
            else:
                pending_tasks.append(task)

        workers = max(1, int(args.concurrency)) if args.openai_base_url.strip() else 1
        if workers == 1:
            for idx, task in enumerate(pending_tasks, start=1):
                row = _evaluate_single_task(
                    gen_fn,
                    suite,
                    task,
                    max_new_tokens=args.max_new_tokens,
                    allow_revision=args.allow_revision,
                    system_harness=args.system_harness,
                )
                _checkpoint_and_print(f"{idx:02d}", row, cached=False)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        _evaluate_single_task,
                        gen_fn,
                        suite,
                        task,
                        max_new_tokens=args.max_new_tokens,
                        allow_revision=args.allow_revision,
                        system_harness=args.system_harness,
                    )
                    for task in pending_tasks
                ]
                for fut in as_completed(futs):
                    row = fut.result()
                    _checkpoint_and_print("--", row, cached=False)

        print("\n=== SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in payload.items() if k != "tasks"}, indent=2), flush=True)
    finally:
        if bundle is not None:
            import torch
            bundle.release_gpu_nvfp4_eval_cache()
            del bundle
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
