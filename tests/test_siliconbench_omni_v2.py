"""Comprehensive unit tests for SiliconBench-Omni v2.0:
- Binary Calma GDSII 6.0 writer + exact 2D geometric DRC / LVS / PEX + KLayout-style PNG rendering
- Real JSON-RPC 2.0 stdio MCP Server (`OmniEDAMCPServer`) across layout, stakeholder, notebook, and compaction tools
- Write-as-You-Go Working-Memory Compaction Verifier (anti-bloat, anti-log-dump, anti-hallucination)
- Dual-Audience Tapeout Signoff Report Fact Checker (anti-hallucination, anti-slop)
- 7-Axis Capability Radar & 6-Stage Ruthless Progression Gates (`L0 -> L1 -> L2 -> L3 -> L4_epic -> L5_omni`)
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys

from gemma41.siliconbench_eda import (
    OMNI_7_AXES,
    OmniEDAMCPServer,
    SiliconBenchSuite,
    compute_omni_7axis_radar,
    evaluate_omni_6stage_progression,
    render_custom_layout_png,
    run_custom_layout_drc_lvs_pex,
    verify_signoff_report_integrity,
    verify_write_as_you_go_ledger,
    write_gdsii_file,
)


def test_gdsii_binary_drc_lvs_pex_and_png(tmp_path: Path) -> None:
    suite = SiliconBenchSuite()
    t = suite.by_id["L5_omni_custom_gate_nand2_sg13g2_mcp"]
    starter_layout = json.loads(t["starter_files"][t["layout_relpath"]])
    golden_layout = json.loads(t["golden_patch"][t["layout_relpath"]])
    schem = json.loads(t["starter_files"][t["schematic_relpath"]])

    # Starter must trigger real DRC + LVS violations
    st_rep = run_custom_layout_drc_lvs_pex(starter_layout, expected_schematic=schem)
    assert not st_rep["drc_clean"] and st_rep["drc_count"] >= 2
    assert not st_rep["lvs_clean"]

    # Golden must achieve 0 DRC + 100% 4-transistor LVS match + valid binary GDSII 6.0 + PNG
    gd_rep = run_custom_layout_drc_lvs_pex(golden_layout, expected_schematic=schem)
    assert gd_rep["drc_clean"] and gd_rep["drc_count"] == 0
    assert gd_rep["lvs_clean"] and gd_rep["metrics"]["n_devices"] == 4

    gds_path = tmp_path / "nand2_x1.gds"
    gds_info = write_gdsii_file(golden_layout, gds_path)
    raw = gds_path.read_bytes()
    assert gds_info["bytes"] == len(raw) and len(raw) > 200
    # Verify exact Calma GDSII 6.0 HEADER record (len=6, tag=0x0002, version=600) and ENDLIB (0x0004 0x0400)
    hdr_len, hdr_tag, hdr_ver = struct.unpack(">HHH", raw[:6])
    assert hdr_len == 6 and hdr_tag == 0x0002 and hdr_ver == 600
    assert raw[-4:] == struct.pack(">HH", 4, 0x0400)

    png_path = Path(render_custom_layout_png(golden_layout, gd_rep, tmp_path / "nand2_x1.png"))
    assert png_path.is_file() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Inject a real Metal1 pin short between A and B -> LVS must immediately catch PIN_SHORT!
    shorted = json.loads(json.dumps(golden_layout))
    shorted["shapes"].append({"layer": "Metal1", "x0": 0.90, "y0": 1.65, "x1": 1.50, "y1": 1.82, "net": "SHORT"})
    sh_rep = run_custom_layout_drc_lvs_pex(shorted, expected_schematic=schem)
    assert not sh_rep["lvs_clean"] and any("PIN_SHORT" in v for v in sh_rep["lvs_violations"])


def test_real_stdio_jsonrpc_mcp_server(tmp_path: Path) -> None:
    suite = SiliconBenchSuite()
    t_nand = suite.by_id["L5_omni_custom_gate_nand2_sg13g2_mcp"]
    t_pnr = suite.by_id["L5_omni_multimodal_block_pnr_visual_debug_mcp"]
    for rel, content in t_nand["starter_files"].items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    p_pnr = tmp_path / t_pnr["block_pnr_relpath"]
    p_pnr.parent.mkdir(parents=True, exist_ok=True)
    p_pnr.write_text(t_pnr["starter_files"][t_pnr["block_pnr_relpath"]], encoding="utf-8")

    # 1. Subprocess JSON-RPC 2.0 stdio protocol roundtrip
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "layout_render_png",
                "arguments": {
                    "layout_path": t_nand["layout_relpath"],
                    "schematic_path": t_nand["schematic_relpath"],
                    "out_png_path": "renders/nand2_starter.png",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "layout_render_png",
                "arguments": {
                    "layout_path": t_pnr["block_pnr_relpath"],
                    "out_png_path": "renders/block_4panel.png",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "notebook_update_ledger",
                "arguments": {
                    "stage": "visual_audit",
                    "decisions": ["Rendered starter NAND2 PNG", "Rendered 4-panel SG13CMOS5L PNG"],
                    "measured_metrics": {"drc_count": 3},
                    "markdown_note": "# Lab Notebook\n\n- Visualized both custom gate DRC boxes and 4-panel RUDY/IR/EM heatmaps.\n",
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "context_compact_checkpoint", "arguments": {"checkpoint_name": "cp_stage1"}},
        },
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "gemma41.siliconbench_eda.omni_mcp_server", "--workspace", str(tmp_path)],
        input=stdin_payload,
        capture_output=True,
        text=True,
        timeout=25,
    )
    assert proc.returncode == 0, proc.stderr
    resps = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(resps) == 6
    assert resps[0]["result"]["serverInfo"]["name"] == "siliconbench-omni-mcp"
    assert len(resps[1]["result"]["tools"]) == 12
    r_nand = json.loads(resps[2]["result"]["content"][0]["text"])
    assert r_nand["ok"] and r_nand["mode"] == "custom_gate_gds" and r_nand["drc_count"] >= 2
    r_pnr = json.loads(resps[3]["result"]["content"][0]["text"])
    assert r_pnr["ok"] and r_pnr["mode"] == "block_pnr_4panel" and not r_pnr["passed"]
    assert (tmp_path / "renders/nand2_starter.png").is_file()
    assert (tmp_path / "renders/block_4panel.png").is_file()
    r_cp = json.loads(resps[5]["result"]["content"][0]["text"])
    assert r_cp["ok"] and r_cp["checkpoint_sealed"] == "cp_stage1"

    # 2. Stakeholder max-2-turn enforcement
    srv = OmniEDAMCPServer(tmp_path, stakeholder_qa={"mode|cpol": "Use SPI Mode 0."})
    assert srv.call_tool("stakeholder_ask", {"question": "Which SPI mode?"})["ok"]
    assert srv.call_tool("stakeholder_ask", {"question": "Confirm CPOL?"})["ok"]
    assert not srv.call_tool("stakeholder_ask", {"question": "Third turn?"})["ok"]


def test_write_as_you_go_and_signoff_report_fact_checkers() -> None:
    # 1. Working memory bloat (>10KB) & hallucinated metric rejection
    bloated = {
        "STATE_LEDGER.json": json.dumps({"decisions": ["a", "b"], "measured_metrics": {"ff_bits": 42}}),
        "LAB_NOTEBOOK.md": "x" * 11000,
    }
    assert not verify_write_as_you_go_ledger(bloated)["passed"]

    hallucinated = {
        "STATE_LEDGER.json": json.dumps({
            "decisions": ["a", "b"],
            "measured_metrics": {"ff_bits": 999},
            "compaction_checkpoints": ["cp1"],
        }),
        "LAB_NOTEBOOK.md": "# Lab Notebook\n\n- Logged synthesis results cleanly and concisely for compaction handoff.\n",
    }
    res_hal = verify_write_as_you_go_ledger(
        hallucinated,
        ground_truth_metrics={"ff_bits": 42.0},
        require_compaction_checkpoint=True,
    )
    assert not res_hal["passed"] and any("HALLUCINATION" in v for v in res_hal["violations"])

    # 2. Signoff report fact checker rejects AI slop and wrong numbers, accepts truthful dual-audience report
    slop_rep = "In conclusion, this tapestry achieves 100% zero risk! Backend RTL has 42 FFs, 1 SRAM, 5.34 mV IR, 13.0 um tapcell. Director go/no-go: go. Risks: sram, ir, em, corner."
    r_slop = verify_signoff_report_integrity(
        slop_rep + " " * 100,
        required_numeric_facts={"ff_bits": 42.0, "sram_macros": 1.0, "max_ir_drop_mv": 5.34, "tapcell_dist_um": 13.0},
        required_risk_keywords=("sram", "ir", "em", "corner"),
    )
    assert not r_slop["passed"] and any("AI_SLOP" in v for v in r_slop["violations"])

    bad_num_rep = (
        "## Backend Physical Signoff\n"
        "Verified 1 SRAM macro, 42 FFs, 13.0 um tapcell, and peak IR drop 1.10 mV across Sky130 HD.\n"
        "## Executive Director Go/No-Go\n"
        "Conditional go; remaining risks cover sram hardening, ir transient droop, em aging, and ss corner closure.\n"
    )
    r_bad = verify_signoff_report_integrity(
        bad_num_rep,
        required_numeric_facts={"ff_bits": 42.0, "sram_macros": 1.0, "max_ir_drop_mv": 5.34, "tapcell_dist_um": 13.0},
        required_risk_keywords=("sram", "ir", "em", "corner"),
    )
    assert not r_bad["passed"] and any("max_ir_drop_mv" in v for v in r_bad["violations"])


def test_7axis_radar_and_6stage_progression_gates() -> None:
    # Failing L0_from_nothing locks out L1..L5!
    res_l0_fail = {
        "L0_from_nothing": [{"task_id": f"L0_{i}", "passed": i < 2} for i in range(4)],  # 50% < 75%
        "L1_foundation": [{"task_id": f"L1_{i}", "passed": True} for i in range(22)],
    }
    p0 = evaluate_omni_6stage_progression(res_l0_fail)
    assert not p0["omni_certified"] and p0["eliminated_at"] == "L0_from_nothing"
    assert p0["stage_reports"]["L1_foundation"]["status"] == "LOCKED_OUT"

    # Full 6-stage pass => OMNI_TAPEOUT_DIRECTOR_CERTIFIED!
    full_by_tier = {
        "L0_from_nothing": [{"task_id": f"L0_{i}", "tier": "L0_from_nothing", "passed": i < 3, "score": 1.0} for i in range(4)],
        "L1_foundation": [{"task_id": f"L1_{i}", "tier": "L1_foundation", "passed": i < 20, "score": 1.0} for i in range(22)],
        "L2_advanced": [{"task_id": f"L2_other_{i}", "tier": "L2_advanced", "passed": i < 17, "score": 1.0} for i in range(20)]
        + [{"task_id": f"L2_layout_{i}", "tier": "L2_advanced", "passed": i < 3, "score": 1.0} for i in range(4)],
        "L3_long_horizon": [{"task_id": f"L3_{i}", "tier": "L3_long_horizon", "passed": i < 6, "score": 1.0} for i in range(8)],
        "L4_epic": [
            {"task_id": "L4_epic_ff_explosion_sram_inference_debug", "tier": "L4_epic", "passed": True, "composite_ppa_score": 101.0},
            {"task_id": "L4_epic_ooo_ff_vs_sram_pnr_equilibrium", "tier": "L4_epic", "passed": True, "composite_ppa_score": 100.5},
        ] + [{"task_id": f"L4_{i}", "tier": "L4_epic", "passed": i < 8, "composite_ppa_score": 96.0} for i in range(12)],
        "L5_omni": [
            {"task_id": "L5_omni_custom_gate_nand2_sg13g2_mcp", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_custom_gate_aoi22_euler_sky130hd_mcp", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_custom_6t_sram_bitcell_sg13g2_mcp", "tier": "L5_omni", "passed": False, "score": 0.0},
            {"task_id": "L5_omni_multimodal_block_pnr_visual_debug_mcp", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_midflight_eco_sg13g2_to_sg13cmos5l", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_colleague_pr_review_anti_red_herring", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_soc_shared_budget_orchestration", "tier": "L5_omni", "passed": True, "score": 1.0},
            {"task_id": "L5_omni_end_to_end_tapeout_signoff_and_report", "tier": "L5_omni", "passed": False, "score": 0.0},
        ],
    }
    prog = evaluate_omni_6stage_progression(full_by_tier)
    assert prog["omni_certified"] and prog["highest_stage_reached"] == "OMNI_TAPEOUT_DIRECTOR_CERTIFIED"

    flat = [r for rows in full_by_tier.values() for r in rows]
    rad = compute_omni_7axis_radar(flat)
    assert set(rad["radar_7axis"].keys()) == set(OMNI_7_AXES)
    assert all(rad["axis_sample_counts"][ax] > 0 for ax in OMNI_7_AXES)
    assert 60.0 < rad["omni_composite_score"] < 105.0
