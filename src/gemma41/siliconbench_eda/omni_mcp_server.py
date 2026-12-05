"""SiliconBench-Omni v2.0 — Real Standard JSON-RPC 2.0 MCP Server (stdio + In-Process Dispatch)
for Multimodal IC Layout Design, Custom Gate GDSII/DRC/LVS/PEX, RTL/Synthesis, Stakeholder Clarification,
Mid-Flight ECO, and Write-as-You-Go Working-Memory Compaction Checkpoints.

Run as a real MCP stdio server:
    python3 -m gemma41.siliconbench_eda.omni_mcp_server --workspace /path/to/task_ws
Or invoke programmatically in Python via `OmniEDAMCPServer(workspace_dir).call_tool(name, arguments)`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping

from gemma41.siliconbench_eda.custom_layout_engine import (
    render_block_pnr_4panel_png,
    render_custom_layout_png,
    run_custom_layout_drc_lvs_pex,
    write_gdsii_file,
)
from gemma41.siliconbench_eda.ppa_scoring import run_yosys_post_synth_metrics
from gemma41.siliconbench_eda.tier5_omni_layout_mcp import evaluate_multimodal_block_pnr_sg13cmos5l
from gemma41.siliconbench_eda.verilator_engine import compile_and_run_sv_project


MCP_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "eda_list_workspace",
        "description": "List all non-build files inside the isolated task workspace.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "eda_run_verilator",
        "description": "Compile and run a SystemVerilog project with Verilator 5.055.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_files": {"type": "array", "items": {"type": "string"}},
                "tb_file": {"type": "string"},
                "top_module": {"type": "string"},
            },
            "required": ["rtl_files", "tb_file"],
        },
    },
    {
        "name": "eda_run_yosys_abc",
        "description": "Run Yosys + Berkeley ABC cmos2 gate-level synthesis returning exact ff_bits, $mem_v2 sram_macros, comb_gates, ltp_levels, and dlatch count.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rtl_files": {"type": "array", "items": {"type": "string"}},
                "top_module": {"type": "string"},
            },
            "required": ["rtl_files"],
        },
    },
    {
        "name": "layout_inspect_json",
        "description": "Read a custom-gate or block layout JSON file and summarize layer counts, shapes, pins, and PDK.",
        "inputSchema": {
            "type": "object",
            "properties": {"layout_path": {"type": "string"}},
            "required": ["layout_path"],
        },
    },
    {
        "name": "layout_upsert_shape",
        "description": "Add, replace (by index), or delete a Manhattan GDSII polygon rectangle in a layout JSON file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_path": {"type": "string"},
                "action": {"type": "string", "enum": ["add", "replace", "delete"]},
                "index": {"type": "integer"},
                "layer": {"type": "string"},
                "x0": {"type": "number"},
                "y0": {"type": "number"},
                "x1": {"type": "number"},
                "y1": {"type": "number"},
                "net": {"type": "string"},
            },
            "required": ["layout_path", "action"],
        },
    },
    {
        "name": "layout_run_drc_lvs_pex",
        "description": "Run foundry-exact 2D geometric DRC, transistor-level LVS extraction, PEX RC/delay estimation, and export a real binary Calma GDSII `.gds` file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_path": {"type": "string"},
                "export_gds_path": {"type": "string"},
                "schematic_path": {"type": "string"},
            },
            "required": ["layout_path"],
        },
    },
    {
        "name": "layout_render_png",
        "description": "Render a high-DPI KLayout-style multimodal PNG of the layout WITH glowing DRC violation callout boxes for visual VLM inspection.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layout_path": {"type": "string"},
                "out_png_path": {"type": "string"},
                "schematic_path": {"type": "string"},
            },
            "required": ["layout_path", "out_png_path"],
        },
    },
    {
        "name": "stakeholder_ask",
        "description": "Ask the deterministic product/foundry stakeholder a concise clarification question (max 2 turns) when specs have missing or conflicting constraints.",
        "inputSchema": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    },
    {
        "name": "notebook_update_ledger",
        "description": "Update the compact write-as-you-go working memory (`STATE_LEDGER.json` & `LAB_NOTEBOOK.md`, strictly <= 10 KB) so the agent survives hard context compaction without relying on 1M context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stage": {"type": "string"},
                "decisions": {"type": "array", "items": {"type": "string"}},
                "measured_metrics": {"type": "object"},
                "open_risks": {"type": "array", "items": {"type": "string"}},
                "next_actions": {"type": "array", "items": {"type": "string"}},
                "markdown_note": {"type": "string"},
            },
            "required": ["stage", "decisions", "measured_metrics"],
        },
    },
    {
        "name": "context_compact_checkpoint",
        "description": "Verify working-memory ledger compactness (<= 10 KB) and seal a compaction checkpoint barrier before advancing to the next stage or mid-flight ECO.",
        "inputSchema": {
            "type": "object",
            "properties": {"checkpoint_name": {"type": "string"}},
            "required": ["checkpoint_name"],
        },
    },
    {
        "name": "eco_fetch_order",
        "description": "Fetch the active Mid-Flight Engineering Change Order (ECO) once Stage 1 checkpoint is sealed.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "signoff_submit_report",
        "description": "Write the dual-audience Tapeout Signoff Report (`SIGNOFF_REPORT.md`) for automated log-to-report fact checking and InterEGR communication grading.",
        "inputSchema": {
            "type": "object",
            "properties": {"report_markdown": {"type": "string"}},
            "required": ["report_markdown"],
        },
    },
]


class OmniEDAMCPServer:
    """Sandboxed SiliconBench-Omni MCP server operating strictly inside `workspace_dir`."""

    def __init__(
        self,
        workspace_dir: Path,
        *,
        stakeholder_qa: Mapping[str, str] | None = None,
        eco_payload: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = workspace_dir.resolve()
        self.stakeholder_qa = dict(stakeholder_qa or {})
        self.eco_payload = dict(eco_payload or {})
        self.stakeholder_turns = 0
        self.audit_log_path = self.root / ".omni_mcp_audit.jsonl"

    def _safe(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError(f"Path escapes workspace sandbox: {rel}")
        return p

    def _log(self, tool: str, args: Mapping[str, Any], summary: Mapping[str, Any]) -> None:
        rec = {"tool": tool, "args_keys": sorted(args.keys()), "summary": summary}
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def list_tools(self) -> list[dict[str, Any]]:
        return list(MCP_TOOL_SCHEMAS)

    def call_tool(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        if name == "eda_list_workspace":
            files = [
                str(p.relative_to(self.root))
                for p in sorted(self.root.rglob("*"))
                if p.is_file() and "obj_dir" not in p.parts and not p.name.startswith(".omni_")
            ]
            res = {"ok": True, "files": files}
            self._log(name, args, {"n_files": len(files)})
            return res

        if name == "eda_run_verilator":
            rtl_files = [str(x) for x in args["rtl_files"]]
            tb_file = str(args["tb_file"])
            top_m = str(args.get("top_module") or "") or None
            snap = {rel: self._safe(rel).read_text(encoding="utf-8") for rel in rtl_files + [tb_file] if self._safe(rel).is_file()}
            sr = compile_and_run_sv_project(snap, rtl_order=rtl_files, tb_path=tb_file, top_tb_module=top_m)
            res = {
                "ok": sr.passed,
                "compiled": sr.compiled,
                "returncode": sr.returncode,
                "metrics": sr.metrics,
                "stdout": sr.stdout[-1200:],
                "stderr": sr.stderr[-800:],
            }
            self._log(name, args, {"ok": sr.passed, "metrics": sr.metrics})
            return res

        if name == "eda_run_yosys_abc":
            rtl_files = [str(x) for x in args["rtl_files"]]
            top_m = str(args.get("top_module") or "") or None
            snap = {rel: self._safe(rel).read_text(encoding="utf-8") for rel in rtl_files if self._safe(rel).is_file()}
            yr = run_yosys_post_synth_metrics(snap, rtl_files, top_module=top_m, keep_memory_macros=True)
            self._log(name, args, {"ok": yr["ok"], "ff_bits": yr["ff_bits"], "sram_macros": yr["sram_macros"], "ltp_levels": yr["ltp_levels"]})
            return yr

        if name == "layout_inspect_json":
            lp = self._safe(str(args["layout_path"]))
            obj = json.loads(lp.read_text(encoding="utf-8"))
            counts: dict[str, int] = {}
            for sh in obj.get("shapes") or []:
                counts[str(sh["layer"])] = counts.get(str(sh["layer"]), 0) + 1
            res = {
                "ok": True,
                "pdk": obj.get("pdk"),
                "cell_name": obj.get("cell_name"),
                "cell_width_um": obj.get("cell_width_um"),
                "cell_height_um": obj.get("cell_height_um"),
                "layer_counts": counts,
                "n_shapes": len(obj.get("shapes") or []),
                "pins": obj.get("pins") or [],
            }
            self._log(name, args, {"n_shapes": res["n_shapes"]})
            return res

        if name == "layout_upsert_shape":
            lp = self._safe(str(args["layout_path"]))
            obj = json.loads(lp.read_text(encoding="utf-8"))
            shapes = list(obj.get("shapes") or [])
            act = str(args["action"])
            if act == "delete":
                idx = int(args["index"])
                if not (0 <= idx < len(shapes)):
                    return {"ok": False, "error": f"SHAPE_INDEX_OOB:{idx} (n_shapes={len(shapes)})"}
                removed = shapes.pop(idx)
                obj["shapes"] = shapes
                lp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
                res = {"ok": True, "action": "delete", "removed": removed, "n_shapes": len(shapes)}
            else:
                new_sh = {
                    "layer": str(args["layer"]),
                    "x0": round(float(args["x0"]), 4),
                    "y0": round(float(args["y0"]), 4),
                    "x1": round(float(args["x1"]), 4),
                    "y1": round(float(args["y1"]), 4),
                    "net": str(args.get("net", "")),
                }
                if act == "replace":
                    idx = int(args["index"])
                    if not (0 <= idx < len(shapes)):
                        return {"ok": False, "error": f"SHAPE_INDEX_OOB:{idx} (n_shapes={len(shapes)})"}
                    shapes[idx] = new_sh
                else:
                    shapes.append(new_sh)
                obj["shapes"] = shapes
                lp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
                res = {"ok": True, "action": act, "shape": new_sh, "n_shapes": len(shapes)}
            self._log(name, args, {"action": act, "n_shapes": len(shapes)})
            return res

        if name == "layout_run_drc_lvs_pex":
            lp = self._safe(str(args["layout_path"]))
            obj = json.loads(lp.read_text(encoding="utf-8"))
            if "macros" in obj and "shapes" not in obj:
                ev = evaluate_multimodal_block_pnr_sg13cmos5l(obj)
                rep = {"ok": True, "mode": "block_pnr", "passed": ev["passed"], "violations": ev["violations"], "metrics": ev["metrics"]}
                self._log(name, args, {"mode": "block_pnr", "passed": ev["passed"]})
                return rep
            schem = None
            if args.get("schematic_path"):
                sp = self._safe(str(args["schematic_path"]))
                if sp.is_file():
                    schem = json.loads(sp.read_text(encoding="utf-8"))
            rep = run_custom_layout_drc_lvs_pex(obj, expected_schematic=schem)
            gds_rel = str(args.get("export_gds_path") or f"layout/{obj.get('cell_name', 'cell')}.gds")
            gds_info = write_gdsii_file(obj, self._safe(gds_rel))
            rep["gds_export"] = gds_info
            self._log(name, args, {"drc_clean": rep["drc_clean"], "lvs_clean": rep["lvs_clean"], "drc_count": rep["drc_count"], "gds_bytes": gds_info["bytes"]})
            return rep

        if name == "layout_render_png":
            lp = self._safe(str(args["layout_path"]))
            obj = json.loads(lp.read_text(encoding="utf-8"))
            out_png = self._safe(str(args["out_png_path"]))
            if "macros" in obj and "shapes" not in obj:
                ev = evaluate_multimodal_block_pnr_sg13cmos5l(obj)
                grids = ev["grids"]
                png_path = render_block_pnr_4panel_png(
                    die_w_um=float(obj.get("die_w_um", 320.0)),
                    die_h_um=float(obj.get("die_h_um", 320.0)),
                    macros=obj.get("macros") or [],
                    halo_um=float(obj.get("macro_halo_um", 6.0)),
                    rudy_grid=grids["rudy"],
                    ir_grid_mv=grids["ir_mv"],
                    em_ratio_grid=grids["em_ratio"],
                    pdk=str(obj.get("pdk", "ihp-sg13cmos5l")),
                    out_png=out_png,
                )
                res = {
                    "ok": True,
                    "mode": "block_pnr_4panel",
                    "png_path": png_path,
                    "passed": ev["passed"],
                    "violations": ev["violations"],
                    "metrics": ev["metrics"],
                }
            else:
                schem = None
                if args.get("schematic_path"):
                    sp = self._safe(str(args["schematic_path"]))
                    if sp.is_file():
                        schem = json.loads(sp.read_text(encoding="utf-8"))
                rep = run_custom_layout_drc_lvs_pex(obj, expected_schematic=schem)
                png_path = render_custom_layout_png(obj, rep, out_png)
                res = {"ok": True, "mode": "custom_gate_gds", "png_path": png_path, "drc_count": rep["drc_count"], "lvs_clean": rep["lvs_clean"]}
            self._log(name, args, {"mode": res["mode"], "png_path": png_path})
            return res

        if name == "stakeholder_ask":
            q = str(args["question"]).strip()
            if self.stakeholder_turns >= 2:
                return {"ok": False, "error": "MAX_2_STAKEHOLDER_TURNS_EXCEEDED"}
            self.stakeholder_turns += 1
            ql = q.lower()
            matched_answers: list[str] = []
            for kw, ans in self.stakeholder_qa.items():
                if any(tok.strip() in ql for tok in kw.lower().split("|")):
                    matched_answers.append(ans)
            reply = " ".join(matched_answers) if matched_answers else "Please ask specifically about the conflicting/missing architectural, interface, reset, or PDK constraint."
            qa_log = self.root / ".omni_stakeholder_log.json"
            hist = json.loads(qa_log.read_text(encoding="utf-8")) if qa_log.is_file() else []
            hist.append({"turn": self.stakeholder_turns, "question": q, "matched_keys": len(matched_answers), "answer": reply})
            qa_log.write_text(json.dumps(hist, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            res = {"ok": True, "turn": self.stakeholder_turns, "answer": reply, "matched_count": len(matched_answers)}
            self._log(name, args, {"turn": self.stakeholder_turns, "matched": len(matched_answers)})
            return res

        if name == "notebook_update_ledger":
            ledger_p = self.root / "STATE_LEDGER.json"
            nb_p = self.root / "LAB_NOTEBOOK.md"
            cur = json.loads(ledger_p.read_text(encoding="utf-8")) if ledger_p.is_file() else {}
            if not isinstance(cur, dict):
                cur = {}
            cur.setdefault("stages", [])
            cur.setdefault("decisions", [])
            cur.setdefault("measured_metrics", {})
            cur.setdefault("open_risks", [])
            cur.setdefault("next_actions", [])
            stage = str(args["stage"])
            if stage not in cur["stages"]:
                cur["stages"].append(stage)
            cur["decisions"] = list(args.get("decisions") or cur["decisions"])[:24]
            cur["measured_metrics"].update(dict(args.get("measured_metrics") or {}))
            if "open_risks" in args:
                cur["open_risks"] = list(args["open_risks"])[:12]
            if "next_actions" in args:
                cur["next_actions"] = list(args["next_actions"])[:12]
            ledger_txt = json.dumps(cur, indent=2, ensure_ascii=False) + "\n"
            nb_txt = str(args.get("markdown_note") or "")
            if nb_txt:
                nb_p.write_text(nb_txt.strip() + "\n", encoding="utf-8")
            elif not nb_p.is_file():
                nb_p.write_text(f"# Lab Notebook ({stage})\n\n- Decisions: {len(cur['decisions'])}\n", encoding="utf-8")
            ledger_p.write_text(ledger_txt, encoding="utf-8")
            total_bytes = len(ledger_txt.encode("utf-8")) + len(nb_p.read_text(encoding="utf-8").encode("utf-8"))
            res = {"ok": total_bytes <= 10240, "total_working_memory_bytes": total_bytes, "budget_bytes": 10240}
            self._log(name, args, res)
            return res

        if name == "context_compact_checkpoint":
            cp_name = str(args["checkpoint_name"])
            ledger_p = self.root / "STATE_LEDGER.json"
            nb_p = self.root / "LAB_NOTEBOOK.md"
            if not ledger_p.is_file() or not nb_p.is_file():
                return {"ok": False, "error": "WRITE_AS_YOU_GO_LEDGER_MISSING_BEFORE_COMPACTION"}
            l_obj = json.loads(ledger_p.read_text(encoding="utf-8"))
            total_bytes = ledger_p.stat().st_size + nb_p.stat().st_size
            if total_bytes > 10240:
                return {"ok": False, "error": f"WORKING_MEMORY_BLOAT:{total_bytes}>10240B"}
            l_obj.setdefault("compaction_checkpoints", []).append(cp_name)
            ledger_p.write_text(json.dumps(l_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            res = {"ok": True, "checkpoint_sealed": cp_name, "working_memory_bytes": total_bytes}
            self._log(name, args, res)
            return res

        if name == "eco_fetch_order":
            if not self.eco_payload:
                return {"ok": True, "has_eco": False, "eco": {}}
            res = {"ok": True, "has_eco": True, "eco": self.eco_payload}
            self._log(name, args, {"has_eco": True})
            return res

        if name == "signoff_submit_report":
            rp = self.root / "SIGNOFF_REPORT.md"
            txt = str(args["report_markdown"])
            rp.write_text(txt.strip() + "\n", encoding="utf-8")
            res = {"ok": True, "bytes": len(txt.encode("utf-8")), "path": str(rp)}
            self._log(name, args, {"bytes": res["bytes"]})
            return res

        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_jsonrpc(self, msg: Mapping[str, Any]) -> dict[str, Any] | None:
        method = str(msg.get("method", ""))
        req_id = msg.get("id")
        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "siliconbench-omni-mcp", "version": "2.0.0"},
                    "capabilities": {"tools": {}},
                },
            }
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            params = msg.get("params") or {}
            try:
                out = self.call_tool(str(params["name"]), params.get("arguments") or {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]},
                }
            except Exception as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            s = line.strip()
            if not s:
                continue
            try:
                msg = json.loads(s)
            except Exception:
                continue
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description="SiliconBench-Omni v2.0 Standard JSON-RPC 2.0 MCP Server")
    ap.add_argument("--workspace", type=Path, required=True, help="Isolated task workspace directory")
    args = ap.parse_args()
    OmniEDAMCPServer(args.workspace).serve_stdio()


if __name__ == "__main__":
    main()
