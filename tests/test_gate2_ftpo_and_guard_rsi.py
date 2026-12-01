"""Gate-2 Zero-Compromise Acceptance Suite:
1. Anti-Shortcut Static & Config Audit (verifies deletion of `or hurt_rate == 0.0`, `k_try` retry bias,
   and hardcoded 4-pair / 6-task stubs; verifies honest `Arc Pro B50` & Vision Tower config parity).
2. Live Stage-2 Real `2,000+` Prompt Pool + Real Gemma-4 Tokenizer `FTPO` (`arXiv:2510.15061`) Branch
   Localization + Live `Intel Arc Pro B50 (xpu:0)` Neural Perceptual `RLRF` Critic + Multimodal Vision Gradients.
3. Live 4-Round Dynamic Self-Proposing Google GUARD (`arXiv:2611.23476`) Evolution (`>= 64` non-repeating
   sandbox-verified tasks/round -> `256` unique tasks, `0` cross-round overlap, strict `gain=0, hurt=0 -> reject`,
   1-step `[iff]` scope narrowing on isolated `HURT`, pinned-rule regression block, `rule_diff`, `2x2` matrix,
   and `>= 150` unique SHA-256 hashes of real sandbox-verified distillation trajectories).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.guard_rsi import (
    ConversationalFeelTracker,
    GuardRSIEngine,
    HarnessState,
    answers_match_strict,
    execute_guard_rsi_evolution_round,
    extract_strict_final_answer,
    extract_strict_final_verdict,
    find_onpolicy_ftpo_slop_branch,
    load_stage2_real_prompt_pool,
    build_guard_verifiable_sibling_pool,
    render_multimodal_ui_and_chart_pair,
    sample_guard_rsi_verifiable_tasks,
)
from gemma41.intel_b50_coproc import ArcB50ClientBridge, DEFAULT_XPU_PYTHON


def _solve_task_deterministically(task: dict[str, Any]) -> str:
    """Produce a genuinely compilable / unit-tested solution so real sandboxes (`python3`, `git apply`,
    `verilator`, `yosys`, `resvg`, exact math/MLIR parsers) verify every trajectory end-to-end!
    """
    tid = str(task["id"])
    kind = str(task["kind"])

    if kind == "deepswe" and tid.startswith("swe_token_bucket_"):
        k = int(tid.rsplit("_", 1)[1])
        burst_cap = 6 + k * 2
        rate_per_s = 2 + (k % 5)
        code = (
            f"class TokenBucket:\n"
            f"    def __init__(self, capacity: int = {burst_cap}, rate: float = {rate_per_s}.0) -> None:\n"
            f"        self.capacity = float(capacity)\n"
            f"        self.rate = float(rate)\n"
            f"        self.tokens = float(capacity)\n"
            f"        self.last_ts = 0.0\n\n"
            f"    def allow(self, now_ts: float, cost: float = 1.0) -> bool:\n"
            f"        dt = max(0.0, now_ts - self.last_ts)\n"
            f"        self.tokens = min(self.capacity, self.tokens + dt * self.rate)\n"
            f"        self.last_ts = max(self.last_ts, now_ts)\n"
            f"        if self.tokens >= cost:\n"
            f"            self.tokens -= cost\n"
            f"            return True\n"
            f"        return False\n"
        )
        return f"<think>\nClamp dt >= 0, cap tokens at {burst_cap}, and check tokens >= cost.\n</think>\n\n```python\n{code}```"

    if kind == "deepswe" and tid.startswith("swe_ttl_lru_"):
        k = int(tid.rsplit("_", 1)[1])
        ttl_s = 15 + k * 5
        max_sz = 3 + (k % 4)
        code = (
            f"from collections import OrderedDict\n\n"
            f"class TTLCache:\n"
            f"    def __init__(self, maxsize: int = {max_sz}, ttl: int = {ttl_s}) -> None:\n"
            f"        self.maxsize = maxsize\n"
            f"        self.ttl = ttl\n"
            f"        self.store: OrderedDict[str, tuple[object, int]] = OrderedDict()\n\n"
            f"    def _purge(self, now: int) -> None:\n"
            f"        dead = [k for k, (_, exp) in self.store.items() if now >= exp]\n"
            f"        for k in dead:\n"
            f"            del self.store[k]\n\n"
            f"    def get(self, key: str, now: int) -> object | None:\n"
            f"        if key not in self.store:\n"
            f"            return None\n"
            f"        val, exp = self.store[key]\n"
            f"        if now >= exp:\n"
            f"            del self.store[key]\n"
            f"            return None\n"
            f"        self.store.move_to_end(key)\n"
            f"        return val\n\n"
            f"    def put(self, key: str, val: object, now: int) -> None:\n"
            f"        self._purge(now)\n"
            f"        if key in self.store:\n"
            f"            self.store[key] = (val, now + self.ttl)\n"
            f"            self.store.move_to_end(key)\n"
            f"            return\n"
            f"        if len(self.store) >= self.maxsize:\n"
            f"            self.store.popitem(last=False)\n"
            f"        self.store[key] = (val, now + self.ttl)\n"
        )
        return f"<think>\nExpire at now >= exp, move_to_end on get/update, and evict FIFO-oldest via last=False.\n</think>\n\n```python\n{code}```"

    if kind == "python" and tid.startswith("swe_monodeque_"):
        m = re.search(r"def (sliding_max_w(\d+)_(\d+))", task["prompt"])
        assert m is not None
        fn_name, win_s = m.group(1), m.group(2)
        code = (
            f"from collections import deque\n\n"
            f"def {fn_name}(nums: list[int], k: int = {win_s}) -> list[int]:\n"
            f"    if not nums or k <= 0:\n"
            f"        return []\n"
            f"    if k > len(nums):\n"
            f"        return [max(nums)]\n"
            f"    dq: deque[int] = deque()\n"
            f"    out: list[int] = []\n"
            f"    for i, v in enumerate(nums):\n"
            f"        while dq and dq[0] <= i - k:\n"
            f"            dq.popleft()\n"
            f"        while dq and nums[dq[-1]] <= v:\n"
            f"            dq.pop()\n"
            f"        dq.append(i)\n"
            f"        if i >= k - 1:\n"
            f"            out.append(nums[dq[0]])\n"
            f"    return out\n"
        )
        return f"<think>\nMaintain decreasing indices in deque for {fn_name}.\n</think>\n\n```python\n{code}```"

    if kind == "python" and tid.startswith("swe_endpoint_parser_"):
        k = int(tid.rsplit("_", 1)[1])
        base_port = 8000 + k * 17
        fn_name = f"parse_host_port_{k}"
        code = (
            f"def {fn_name}(spec: str, default_port: int = {base_port}) -> tuple[str, int]:\n"
            f"    s = spec.strip()\n"
            f"    if s.startswith('['):\n"
            f"        end = s.find(']')\n"
            f"        if end < 0:\n"
            f"            raise ValueError('unclosed bracket')\n"
            f"        host = s[1:end]\n"
            f"        rest = s[end + 1:]\n"
            f"        port = default_port if not rest else int(rest[1:])\n"
            f"    elif ':' in s:\n"
            f"        host, p_s = s.rsplit(':', 1)\n"
            f"        port = int(p_s)\n"
            f"    else:\n"
            f"        host, port = s, default_port\n"
            f"    if not (1 <= port <= 65535):\n"
            f"        raise ValueError('port out of range')\n"
            f"    return host, port\n"
        )
        return f"<think>\nHandle bracketed IPv6 before colon splitting and validate 1..65535.\n</think>\n\n```python\n{code}```"

    if kind == "hdl" and tid.startswith("hdl_skid_"):
        parts = tid.split("_")
        dw = int(parts[2].rstrip("b"))
        k = int(parts[3])
        mod_n = f"skid_stage_{dw}b_{k}"
        sv = (
            f"module {mod_n} (\n"
            f"  input logic clk,\n  input logic rst,\n"
            f"  input logic s_valid,\n  output logic s_ready,\n  input logic [{dw-1}:0] s_data,\n"
            f"  output logic m_valid,\n  input logic m_ready,\n  output logic [{dw-1}:0] m_data\n);\n"
            f"  assign s_ready = !m_valid || m_ready;\n"
            f"  always_ff @(posedge clk) begin\n"
            f"    if (rst) begin\n"
            f"      m_valid <= 1'b0;\n"
            f"      m_data <= '0;\n"
            f"    end else if (s_ready) begin\n"
            f"      m_valid <= s_valid;\n"
            f"      if (s_valid) m_data <= s_data;\n"
            f"    end\n"
            f"  end\n"
            f"endmodule"
        )
        return f"<think>\nLatch s_data when s_ready && s_valid with sync reset on {mod_n}.\n</think>\n\n```systemverilog\n{sv}\n```"

    if kind == "hdl" and tid.startswith("hdl_satcnt_"):
        parts = tid.split("_")
        cw = int(parts[2].rstrip("b"))
        k = int(parts[3])
        max_cnt = (1 << cw) - 1
        mod_n = f"sat_updown_cnt_{cw}b_{k}"
        sv = (
            f"module {mod_n} (\n"
            f"  input logic clk,\n  input logic rst,\n  input logic up,\n  input logic down,\n"
            f"  output logic [{cw-1}:0] count\n);\n"
            f"  always_ff @(posedge clk) begin\n"
            f"    if (rst) count <= '0;\n"
            f"    else if (up && !down && count != {cw}'d{max_cnt}) count <= count + {cw}'d1;\n"
            f"    else if (down && !up && count != '0) count <= count - {cw}'d1;\n"
            f"  end\n"
            f"endmodule"
        )
        return f"<think>\nSaturate {mod_n} at {max_cnt} and 0.\n</think>\n\n```systemverilog\n{sv}\n```"

    if kind == "hdl" and tid.startswith("hdl_parity_"):
        parts = tid.split("_")
        dw = int(parts[2].rstrip("b"))
        k = int(parts[3])
        mod_n = f"even_parity_gen_{dw}b_{k}"
        sv = (
            f"module {mod_n} (\n"
            f"  input logic [{dw-1}:0] data_in,\n"
            f"  output logic parity_bit,\n"
            f"  output logic [{dw}:0] frame_out\n);\n"
            f"  always_comb begin\n"
            f"    parity_bit = ^data_in;\n"
            f"    frame_out = {{parity_bit, data_in}};\n"
            f"  end\n"
            f"endmodule"
        )
        return f"<think>\nCombinational XOR reduction for {mod_n}.\n</think>\n\n```systemverilog\n{sv}\n```"

    if kind == "mlir_verdict":
        v = task["expected_verdict"]
        return f"<think>\nChecking tensor dimensions and algebraic rewrite legality for {tid}.\n</think>\n\nVerified static SSA invariants for `{tid}`.\n\nVerdict: {v}"

    if kind == "exact_stem":
        gt = task["ground_truth"]
        return f"<think>\nEvaluating exact expression for {tid} yields {gt}.\n</think>\n\nDirect computation gives `{gt}`.\n\nAnswer: {gt}"

    if kind == "html_rlrf":
        html = (
            f"<!DOCTYPE html><html><body style=\"margin:0;padding:24px;box-sizing:border-box;background:oklch(0.97 0.01 85);"
            f"color:oklch(0.18 0.02 250);font-family:system-ui,sans-serif\">"
            f"<div style=\"max-width:min(100%,420px);box-sizing:border-box;padding:20px;background:#fff;border:1px solid #d4d0c8;border-radius:12px\">"
            f"<div style=\"font-size:13px;color:oklch(0.45 0.03 250)\">TELEMETRY #{tid}</div>"
            f"<div style=\"font-size:28px;font-weight:700;font-variant-numeric:tabular-nums;margin-top:8px;color:oklch(0.42 0.14 155)\">1,798 tok/s</div>"
            f"</div></body></html>"
        )
        return f"<think>\nUse warm oklch neutral surface and box-sizing: border-box for {tid}.\n</think>\n\n```html\n{html}\n```"

    if kind == "svg_rlrf":
        svg = (
            f"<svg viewBox=\"0 0 320 200\" xmlns=\"http://www.w3.org/2000/svg\">"
            f"<rect width=\"320\" height=\"200\" fill=\"#f7f5f0\"/>"
            f"<line x1=\"36\" y1=\"168\" x2=\"296\" y2=\"168\" stroke=\"#22262c\" stroke-width=\"2\"/>"
            f"<rect x=\"64\" y=\"68\" width=\"42\" height=\"100\" fill=\"#1d6f58\"/>"
            f"<rect x=\"140\" y=\"48\" width=\"42\" height=\"120\" fill=\"#265c8c\"/>"
            f"<rect x=\"216\" y=\"84\" width=\"42\" height=\"84\" fill=\"#b8642a\"/>"
            f"<text x=\"68\" y=\"186\" font-size=\"12\" fill=\"#1e2228\">{tid[-3:]}</text>"
            f"</svg>"
        )
        return f"<think>\nRender crisp 3-bar SVG chart with high contrast for {tid}.\n</think>\n\n```xml\n{svg}\n```"

    if kind == "deepswe" and tid.startswith("swe_agent_retry_"):
        k = int(tid.rsplit("_", 1)[1])
        mod_pkg = f"agentretry_v{k}"
        code = (
            f"from .{mod_pkg}_cfg import DEFAULT_MAX_RETRIES, RETRYABLE_CODES\n\n"
            f"def run_with_retry(step_fn, max_retries: int | None = None) -> tuple[int, str]:\n"
            f"    limit = DEFAULT_MAX_RETRIES if max_retries is None else max_retries\n"
            f"    attempts = 0\n"
            f"    last_payload = ''\n"
            f"    while attempts < limit + 1:\n"
            f"        attempts += 1\n"
            f"        code, last_payload = step_fn(attempts)\n"
            f"        if code == 200 or code not in RETRYABLE_CODES:\n"
            f"            return attempts, last_payload\n"
            f"    return attempts, last_payload\n"
        )
        return f"<think>\nCheck max_retries is None explicitly and allow 1 + limit attempts.\n</think>\n\n```python\n{code}```"

    if kind == "hdl" and tid.startswith("hdl_fifo_"):
        parts = tid.split("_")
        dw = int(parts[2].rstrip("b"))
        k = int(parts[3])
        mod_n = f"sync_fifo_4d_{dw}b_{k}"
        sv = (
            f"module {mod_n} (\n"
            f"  input logic clk,\n  input logic rst,\n  input logic push,\n  input logic pop,\n"
            f"  input logic [{dw-1}:0] din,\n  output logic [{dw-1}:0] dout,\n"
            f"  output logic full,\n  output logic empty\n);\n"
            f"  logic [{dw-1}:0] mem [0:3];\n"
            f"  logic [2:0] wr_ptr, rd_ptr;\n"
            f"  assign empty = (wr_ptr == rd_ptr);\n"
            f"  assign full = (wr_ptr[2] != rd_ptr[2]) && (wr_ptr[1:0] == rd_ptr[1:0]);\n"
            f"  assign dout = mem[rd_ptr[1:0]];\n"
            f"  always_ff @(posedge clk) begin\n"
            f"    if (rst) begin\n"
            f"      wr_ptr <= 3'd0;\n"
            f"      rd_ptr <= 3'd0;\n"
            f"    end else begin\n"
            f"      if (push && (!full || pop)) begin\n"
            f"        mem[wr_ptr[1:0]] <= din;\n"
            f"        wr_ptr <= wr_ptr + 3'd1;\n"
            f"      end\n"
            f"      if (pop && !empty) begin\n"
            f"        rd_ptr <= rd_ptr + 3'd1;\n"
            f"      end\n"
            f"    end\n"
            f"  end\n"
            f"endmodule"
        )
        return f"<think>\n3-bit MSB-wrap FWFT FIFO for {mod_n}.\n</think>\n\n```systemverilog\n{sv}\n```"

    if kind == "mm_exact_count":
        gt = task["ground_truth"]
        return f"<think>\nCounting solid teal triangles yields {gt}.\n</think>\n\nThere are {gt} teal triangles.\n\nAnswer: {gt}"

    if kind == "mm_premise_check":
        act_c = task["actual_count"]
        return f"<think>\nClaimed {task['claimed_count']} vs actual {act_c} teal triangles.\n</think>\n\nThe board actually shows {act_c} teal triangles, not {task['claimed_count']}.\n\nVerdict: MISMATCH"

    if kind == "multi_harness_agent":
        from gemma41.multi_harness_agent_env import compute_omp_tag

        rel_p = task["target_relpath"]
        orig_txt = task["repo_files"][rel_p]
        h_style = task["harness_style"]
        if h_style == "omp_hashline":
            tag = compute_omp_tag(orig_txt)
            payload = json.dumps({"i": "Fix 1-based page offset", "input": f"[{rel_p}#{tag}]\nPUT 4.=4:\n+    start = (page - 1) * size"})
            return f"<think>\nAnchor #{tag} line 4 in omp hashline mode.\n</think>\n\n```json\n{payload}\n```"
        if h_style == "codex_apply_patch":
            patch = (
                f"*** Begin Patch\n*** Update File: {rel_p}\n@@\n"
                f"-    start = page * size\n+    start = (page - 1) * size\n*** End Patch"
            )
            return f"<think>\nEmit V4A Codex patch on {rel_p}.\n</think>\n\n```\n{patch}\n```"
        if h_style == "deepseek_str_replace":
            call = json.dumps(
                {
                    "command": "str_replace",
                    "path": rel_p,
                    "old_str": "    start = page * size",
                    "new_str": "    start = (page - 1) * size",
                }
            )
            return f"<think>\nUse unique old_str replacement.\n</think>\n\n```json\n{call}\n```"

    if kind == "hdl_team_ppa":
        mod_n = task["top_module"]
        parts = mod_n.rsplit("_", 2)
        dw = int(parts[1].rstrip("b"))
        sv = (
            f"module {mod_n} (\n"
            f"  input logic clk,\n  input logic rst,\n  input logic vld_in,\n"
            f"  input logic [{dw-1}:0] a_in,\n  input logic [{dw-1}:0] b_in,\n"
            f"  output logic vld_out,\n  output logic [{dw-1}:0] sum_out\n);\n"
            f"  always_ff @(posedge clk) begin\n"
            f"    if (rst) begin\n"
            f"      vld_out <= 1'b0;\n"
            f"      sum_out <= '0;\n"
            f"    end else begin\n"
            f"      vld_out <= vld_in;\n"
            f"      if (vld_in) sum_out <= a_in + b_in;\n"
            f"    end\n"
            f"  end\nendmodule"
        )
        return f"<think>\nApply clock-enable gating on vld_in with zero combinational latch path.\n</think>\n\n```systemverilog\n{sv}\n```"

    if kind == "posix_shell":
        sk = task.get("subkind")
        k = int(tid.rsplit("_", 1)[1])
        if sk == "shell_log_count":
            cmd = f"mkdir -p out && grep -c 'ERR_{400 + k}' logs/service_{k}.log > out/count.txt"
        elif sk == "shell_find_prune":
            cmd = "find cache_dir -type f -name '*.tmp' -delete"
        else:
            cmd = f"awk -F, 'NR>1 {{s+=$2}} END {{print s}}' metrics_{k}.csv > sum.txt"
        return f"<think>\nRun clean POSIX command for {tid}.\n</think>\n\n```bash\n{cmd}\n```"

    raise AssertionError(f"Unhandled task kind: {task}")


def test_v5_omni_rsi_wise_ft_freeze_and_live_omp_episode() -> None:
    import torch
    from torch import nn
    from gemma41.apollo_optimizer import build_gemma4_apollo_param_groups
    from gemma41.multi_harness_agent_env import compute_omp_tag, run_live_omp_model_episode, verify_posix_shell_sandbox_task

    params = {
        "model.language_model.embed_tokens.weight": nn.Parameter(torch.randn(32, 32)),
        "model.language_model.layers.0.self_attn.q_proj.weight": nn.Parameter(torch.randn(32, 32)),
        "model.language_model.layers.5.mlp.gate_proj.weight": nn.Parameter(torch.randn(32, 32)),
        "model.language_model.layers.8.self_attn.q_proj.weight": nn.Parameter(torch.randn(32, 32)),
        "model.language_model.layers.20.self_attn.q_proj.weight": nn.Parameter(torch.randn(32, 32)),
        "model.vision_tower.encoder.layers.0.fc1.weight": nn.Parameter(torch.randn(32, 32)),
    }
    groups = build_gemma4_apollo_param_groups(
        params.items(),
        backbone_lr=1.0e-5,
        vision_lr=1.5e-5,
        freeze_text_layers_below=6,
        freeze_embeddings=True,
        mid_layer_cutoff=14,
        mid_lr_mult=0.65,
        deep_lr_mult=1.20,
    )
    assert params["model.language_model.embed_tokens.weight"].requires_grad is False
    assert params["model.language_model.layers.0.self_attn.q_proj.weight"].requires_grad is False
    assert params["model.language_model.layers.5.mlp.gate_proj.weight"].requires_grad is False
    assert params["model.language_model.layers.8.self_attn.q_proj.weight"].requires_grad is True
    assert params["model.language_model.layers.20.self_attn.q_proj.weight"].requires_grad is True
    active_names = {nm for g in groups for nm in g["param_names"]}
    assert "model.language_model.layers.0.self_attn.q_proj.weight" not in active_names
    assert "model.language_model.layers.20.self_attn.q_proj.weight" in active_names

    sh_ok = verify_posix_shell_sandbox_task(
        "<think>count</think>\n```bash\nmkdir -p out && echo 6 > out/count.txt\n```",
        setup_files={"a.txt": "x"},
        verify_py="from pathlib import Path; assert Path('out/count.txt').read_text().strip() == '6'",
    )
    assert sh_ok["passed"] is True

    buggy = "def paginate_slice(items, page, size=5):\n    start = page * size\n    return items[start:start+size]\n"
    test_f = "from pager import paginate_slice\nassert paginate_slice([0,1,2,3,4], 1, 2) == [0, 1]\n"
    turn_n = 0

    def _omp_responder(prompt_in: str) -> str:
        nonlocal turn_n
        turn_n += 1
        if turn_n == 1:
            return '<think>Read pager first.</think>\n```json\n{"tool": "read", "arguments": {"i": "Read pager", "path": "pager.py"}}\n```'
        if turn_n == 2:
            m_tag = re.search(r"pager\.py#([0-9a-zA-Z]+)", prompt_in)
            tg = m_tag.group(1) if m_tag else compute_omp_tag(buggy)
            return f'<think>Fix line 2 offset.</think>\n```json\n{{"tool": "edit", "arguments": {{"i": "Fix offset", "input": "[pager.py#{tg}]\\nPUT 2.=2:\\n+    start = (page - 1) * size"}}}}\n```'
        if turn_n == 3:
            return '<think>Run tests.</think>\n```json\n{"tool": "bash", "arguments": {"i": "Verify tests", "command": "python3 -B test_p.py"}}\n```'
        return "<think>All green.</think>\n搞定了，`page=1` 的起始下标已经改成 `(page - 1) * size`，单测全过。"

    ep = run_live_omp_model_episode(
        _omp_responder,
        workspace_files={"pager.py": buggy, "test_p.py": test_f},
        target_relpath="pager.py",
        user_goal="Fix 1-based offset in pager.py",
        test_cmd=["python3", "-B", "test_p.py"],
        max_turns=5,
    )
    assert ep["passed"] is True
    assert len(ep["messages"]) >= 5


def test_gate2_1_source_code_anti_shortcut_and_config_audit() -> None:
    stage_src = (REPO_ROOT / "scripts" / "run_campaign_stages.py").read_text(encoding="utf-8")
    cfg = json.loads((REPO_ROOT / "configs" / "campaign_workstation_blackwell_b50_nvfp4.json").read_text(encoding="utf-8"))

    assert "hurt_rate == 0.0" not in stage_src, "Soft-HURT zero-hurt bypass must be completely deleted!"
    assert "promoted_or_zero_hurt" not in stage_src
    assert "for k_try in range" not in stage_src, "Asymmetric candidate retry loop must be completely deleted!"
    assert "WatermarkDeduplicator" not in stage_src, "Hardcoded 6-task RSI stub must be completely deleted!"
    assert "MADV_HUGEPAGE" not in stage_src, "Hardcoded 4-pair Stage-2 stub must be completely deleted!"

    te = cfg["training_engine"]
    gr = cfg["guard_rsi"]
    assert te["vision_tower_stage2_multimodal_unfrozen"] is True
    assert te["arc_b50_xpu_perceptual_rlrf_critic"] is True
    assert te["vision_offload_to_arc_b50"] is False
    assert te["async_apollo_step_on_arc_b50"] is False
    assert int(gr["tasks_per_round"]) >= 64
    assert int(gr["min_verified_distill_trajectories"]) >= 150
    assert gr["strict_soft_hurt_gate_no_zero_hurt_bypass"] is True

    # Strict parsers must reject multi-label bluffing and accidental substring numbers!
    assert extract_strict_final_verdict("Before deciding between EQUIV, DIVERGE, or ERROR, let's check.") == ""
    assert extract_strict_final_verdict("<think> EQUIV or DIVERGE </think>\nContraction mismatch.\nVerdict: ERROR") == "ERROR"
    assert not answers_match_strict("In 2026, Step 2 shows the matrix has rank 14.", "2")
    assert answers_match_strict("<think>check</think>\nTherefore the trace is 18.\nAnswer: 18", "18")
    print("[Gate2-1 PASS] anti_shortcut_ast_clean=True | strict_verdict_and_answer_parsers=True | config_honest=True")


def test_gate2_2_live_stage2_real_2000_pool_ftpo_branch_and_b50_xpu() -> None:
    work_root = Path(os.environ.get("GEMMA41_WORK_ROOT", str(REPO_ROOT / "work")))
    if not (work_root / "rolling_shards" / "STAGE2_PROMPT_AND_PREF_POOL.jsonl").is_file():
        pytest.skip(f"Live rolling_shards not present at {work_root}")

    pool = load_stage2_real_prompt_pool(work_root, min_prompts=2000, seed=42035)
    assert len(pool) >= 2000
    unique_prompts = {re.sub(r"\s+", " ", p["prompt"].lower())[:260] for p in pool}
    assert len(unique_prompts) == len(pool)

    base_dir = work_root / "base" / "Gemma-4-26B-A4B-NVFP4"
    from transformers import AutoTokenizer
    from gemma41.full_gemma4_loader import load_gemma4_multimodal_processor

    tok = AutoTokenizer.from_pretrained(str(base_dir))
    proc = load_gemma4_multimodal_processor(base_dir, tokenizer=tok)

    # Verify exact token-level FTPO (`arXiv:2510.15061`) branch localization on real Gemma-4 tokenizer
    prompt_ids = tok.encode("Explain Linux transparent hugepage madvise concisely.\n", add_special_tokens=True)
    slop_reply = "Great question! Let's delve into the rich tapestry of virtual memory."
    full_ids = prompt_ids + tok.encode(slop_reply, add_special_tokens=False)
    branch = find_onpolicy_ftpo_slop_branch(tok, len(prompt_ids), full_ids, slop_reply)
    assert branch is not None
    logit_step, bad_tid, matched_word = branch
    assert full_ids[logit_step + 1] == bad_tid

    # Verify multimodal UI/chart image rendering + Gemma-4 native processor encoding (`pixel_values`!)
    mm_ui_clean = render_multimodal_ui_and_chart_pair(0)
    mm_ui_slop = render_multimodal_ui_and_chart_pair(2)
    mm_chart = render_multimodal_ui_and_chart_pair(1)
    mm_txt = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mm_chart["prompt"]}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    mm_enc = proc(text=mm_txt, images=[mm_chart["image"]], return_tensors="pt")
    assert "pixel_values" in mm_enc and mm_enc["pixel_values"].numel() > 0

    # Verify live Intel Arc Pro B50 (`xpu:0`) neural perceptual + APCA aesthetic scoring if XPU venv is present
    b50_device = "skipped"
    q_clean = q_slop = neural_coh = 0.0
    if Path(DEFAULT_XPU_PYTHON).is_file():
        import numpy as np

        b50 = ArcB50ClientBridge()
        try:
            ping_info = b50.ping()
            b50_device = str(ping_info.get("device"))
            t_clean = torch.from_numpy(np.asarray(mm_ui_clean["image"], dtype=np.uint8).copy()).unsqueeze(0)
            t_slop = torch.from_numpy(np.asarray(mm_ui_slop["image"], dtype=np.uint8).copy()).unsqueeze(0)
            sc_clean = b50.score_rendered_aesthetics(t_clean)[0]
            sc_slop = b50.score_rendered_aesthetics(t_slop)[0]
            q_clean = sc_clean["composite_q_aesthetic"]
            q_slop = sc_slop["composite_q_aesthetic"]
            neural_coh = sc_clean["neural_feature_coherence"]
            assert neural_coh > 0.0
            assert q_clean > q_slop, f"Clean Swiss OKLCH card ({q_clean}) must outscore clipped purple slop ({q_slop})!"
        finally:
            b50.close()

    # Verify ConversationalFeelTracker selects lively peer voice over robotic/sycophantic rollout
    feel_pair = ConversationalFeelTracker.select_lively_orpo_pair(
        pool[0]["prompt"],
        [
            "Use `MADV_HUGEPAGE` directly on the aligned anonymous mapping — no `CAP_SYS_ADMIN` needed when THP is `madvise`.",
            "Great question! Certainly! As an AI assistant, both approaches have their pros and cons depending on your specific needs!",
        ],
    )
    assert feel_pair is not None and feel_pair[2] >= 0.35

    print(
        f"[Gate2-2 PASS] real_stage2_pool={len(pool)} | ftpo_branch=({logit_step}, tid={bad_tid}, word={matched_word!r}) | "
        f"mm_pixel_shape={tuple(mm_enc['pixel_values'].shape)} | b50_dev={b50_device} | q_clean={q_clean:.4f} > q_slop={q_slop:.4f} (neural={neural_coh:.4f})"
    )


def test_gate2_3_four_round_non_overlapping_64_tasks_strict_soft_hurt_and_150_verified_hashes(monkeypatch: pytest.MonkeyPatch) -> None:
    work_root = Path(os.environ.get("GEMMA41_WORK_ROOT", str(REPO_ROOT / "work")))
    seen_ids: set[str] = set()
    verified_ledger: list[dict[str, Any]] = []
    guard_engine = GuardRSIEngine(lambda_hurt=2.5, lambda_rule_bloat=0.0005, promotion_margin_tau=0.005, pin_windows_required=2)

    harness = HarnessState(version=0, active_rules={})
    domain_rule_map: dict[str, dict[str, str]] = {}

    # Sample 4 rounds x 64 tasks = 256 tasks and prove 0 cross-round overlap!
    rounds_tasks: list[list[dict[str, Any]]] = []
    for r_idx in range(1, 5):
        rt = sample_guard_rsi_verifiable_tasks(work_root, round_idx=r_idx, tasks_per_round=64, excluded_task_ids=seen_ids, seed=41026)
        assert len(rt) == 64
        rounds_tasks.append(rt)
    all_ids = [t["id"] for rt in rounds_tasks for t in rt]
    assert len(all_ids) == 256 and len(set(all_ids)) == 256, "Cross-round task overlap MUST be strictly 0!"

    extra_pool = [t for t in build_guard_verifiable_sibling_pool(work_root, min_tasks=320, seed=41026) if t["id"] not in seen_ids]

    # Round 1: Model initially fails `rate_limiter` & `mlir_mode_0` without `[iff ...]` rules, self-proposes `M=6`
    # `[iff ...]` candidates, achieves real `FAIL -> PASS` gains in live sandboxes, and harvests `>= 150` verified SHA-256s!
    def _gen_round1(prompts: list[str], sys_harness: str, _temp: float) -> list[str]:
        if prompts and "evolving a concise pre-execution verification checklist" in prompts[0]:
            return [
                "<think>Propose surgical iff rules.</think>\n"
                "rule_swe_bucket_bounds: [iff tokenbucket or rate_limiter] clamp elapsed dt >= 0, cap tokens at capacity, and allow tokens >= cost\n"
                "rule_mlir_gemm_k: [iff linalg.matmul] verify LHS inner dimension K equals RHS K before checking algebraic equivalence"
                for _ in prompts
            ]
        outs: list[str] = []
        has_swe_rule = "clamp elapsed dt >= 0" in sys_harness
        has_mlir_rule = "lhs inner dimension k" in sys_harness.lower()
        for p in prompts:
            matched_t = next((t for rt in rounds_tasks for t in rt if t["prompt"] == p), None) or next(
                (t for t in extra_pool if t["prompt"] == p), None
            )
            assert matched_t is not None
            if matched_t.get("subkind") == "rate_limiter" and not has_swe_rule:
                outs.append("<think>Quick attempt</think>\n```python\nclass TokenBucket:\n    pass\n```")
            elif matched_t.get("subkind") == "mlir_mode_0" and not has_mlir_rule:
                outs.append("<think>Looks fine</think>\nVerdict: EQUIV")
            else:
                outs.append(_solve_task_deterministically(matched_t))
        return outs

    # Keep real `verilator --binary`, `yosys`, `git apply`, `python3`, `resvg`, & exact parsers active across all 256+ tasks,
    # while replacing repeated Chromium process launches in the 4-round loop with fast tensor rasterization (`test_gate2_2` tests live B50 + UI!)
    import gemma41.sandbox_verifiers as sv_mod

    _fast_rgb = torch.full((2, 64, 64, 3), 244, dtype=torch.uint8)
    _fast_rgb[:, 12:52, 12:52, :] = 32

    def _fast_dom_render(resp_txt: str) -> dict[str, Any]:
        low = resp_txt.lower()
        ok_html = ("<html" in low or "<div" in low) and ("box-sizing" in low)
        has_purp = "purple" in low or "#a855f7" in low
        return {"rendered": ok_html, "dom_no_overflow": ok_html, "banned_purple_gradient": has_purp, "rgb_u8": _fast_rgb}

    monkeypatch.setattr(sv_mod, "render_html_playwright_and_check_dom", _fast_dom_render)

    harness, domain_rule_map, r1 = execute_guard_rsi_evolution_round(
        round_idx=1,
        tasks=rounds_tasks[0],
        incumbent_harness=harness,
        domain_rule_map=domain_rule_map,
        guard_engine=guard_engine,
        batch_generate_fn=_gen_round1,
        verified_distill_ledger=verified_ledger,
        harvest_extra_tasks=extra_pool,
        num_candidate_proposals=6,
        min_verified_distill_samples=150,
    )
    assert r1["promoted"] is True
    assert r1["gain_rate"] > 0.0 and r1["hurt_rate"] == 0.0
    assert bool(r1["rule_diff"]["added"]), "Promotion log must contain model-generated rule_diff!"
    m1 = r1["paired_transition_matrix"]
    assert m1["pass_pass_cells"] + m1["fail_pass_gain_cells"] + m1["pass_fail_hurt_cells"] + m1["fail_fail_cells"] == m1["total_cells"]
    assert len(set(r1["verified_distill_sha256s"])) >= 150, "Must log >=150 unique SHA-256 hashes of sandbox-verified trajectories!"

    # Round 2: Zero-gain / zero-hurt candidate (`gain_rate == 0.0, hurt_rate == 0.0`) MUST BE STRICTLY REJECTED!
    def _gen_round2_noop(prompts: list[str], _sys_harness: str, _temp: float) -> list[str]:
        if prompts and "evolving a concise pre-execution verification checklist" in prompts[0]:
            return [
                "<think>Redundant rule</think>\nrule_bloated_noop: [iff python] double check variable names carefully before returning code"
                for _ in prompts
            ]
        outs: list[str] = []
        for p in prompts:
            matched_t = next(t for rt in rounds_tasks for t in rt if t["prompt"] == p)
            if matched_t.get("subkind") == "ttl_lru":
                outs.append("<think>stub</think>\n```python\nclass TTLCache:\n    pass\n```")
            else:
                outs.append(_solve_task_deterministically(matched_t))
        return outs

    harness_r2, domain_rule_map_r2, r2 = execute_guard_rsi_evolution_round(
        round_idx=2,
        tasks=rounds_tasks[1],
        incumbent_harness=harness,
        domain_rule_map=domain_rule_map,
        guard_engine=guard_engine,
        batch_generate_fn=_gen_round2_noop,
        verified_distill_ledger=verified_ledger,
        num_candidate_proposals=6,
        min_verified_distill_samples=150,
    )
    assert r2["gain_rate"] == 0.0 and r2["hurt_rate"] == 0.0
    assert r2["promoted"] is False, "Zero-gain candidate with hurt_rate==0.0 MUST NOT promote!"
    assert harness_r2.active_rules == harness.active_rules

    # Round 3: Overly broad rule fixes `ttl_lru` (+GAIN) AND `saturating_counter` (+GAIN -> pins `hdl` rules on 2nd window!)
    # while initially hurting `ipv6_endpoint_parser` (`HURT`), triggering 1-step `narrow_regressing_rule_iff_scope`!
    def _gen_round3_narrow(prompts: list[str], sys_harness: str, _temp: float) -> list[str]:
        if prompts and "evolving a concise pre-execution verification checklist" in prompts[0]:
            return [
                "<think>Fix cache & counter</think>\n"
                "rule_ttl_evict: [iff cache or parser] expire at now >= exp, move_to_end on hit, and popitem(last=False) when full"
                for _ in prompts
            ]
        has_ttl_rule = "popitem(last=false)" in sys_harness.lower()
        is_narrowed = "not ipv6_endpoint_parser" in sys_harness.lower()
        outs: list[str] = []
        for p in prompts:
            matched_t = next(t for rt in rounds_tasks for t in rt if t["prompt"] == p)
            sk = matched_t.get("subkind")
            if sk == "ttl_lru" and not has_ttl_rule:
                outs.append("<think>old</think>\n```python\nclass TTLCache:\n    pass\n```")
            elif sk == "ipv6_endpoint_parser" and has_ttl_rule and not is_narrowed:
                # Overly broad `[iff cache or parser]` distracts endpoint parser until narrowed to `and not ipv6_endpoint_parser`!
                outs.append("<think>distracted by popitem</think>\n```python\ndef broken(): pass\n```")
            else:
                outs.append(_solve_task_deterministically(matched_t))
        return outs

    harness, domain_rule_map, r3 = execute_guard_rsi_evolution_round(
        round_idx=3,
        tasks=rounds_tasks[2],
        incumbent_harness=harness,
        domain_rule_map=domain_rule_map,
        guard_engine=guard_engine,
        batch_generate_fn=_gen_round3_narrow,
        verified_distill_ledger=verified_ledger,
        num_candidate_proposals=6,
        min_verified_distill_samples=150,
    )
    assert r3["narrowed_iff_scope_applied"] is True
    assert r3["promoted"] is True
    assert r3["hurt_rate"] == 0.0 and r3["gain_rate"] > 0.0
    assert len(harness.pinned_rules) >= 1, "Rules with >=95% pass across 2 promoted windows must be pinned!"

    # Round 4: Candidate in `terminal_swe` that regresses PINNED `rule_swe_bucket_bounds` MUST be blocked (`pinned_regressions >= 1 -> promoted=False`)!
    assert "rule_swe_bucket_bounds" in harness.pinned_rules
    pinned_sample_rid = "rule_swe_bucket_bounds"

    def _gen_round4_pinned_regress(prompts: list[str], sys_harness: str, _temp: float) -> list[str]:
        if prompts and "evolving a concise pre-execution verification checklist" in prompts[0]:
            return [
                "<think>Bad rule</think>\nrule_bad_swe: [iff python] skip clamping elapsed dt on token buckets to save branches"
                for _ in prompts
            ]
        has_bad = "skip clamping elapsed dt" in sys_harness.lower()
        outs: list[str] = []
        for p in prompts:
            matched_t = next(t for rt in rounds_tasks for t in rt if t["prompt"] == p)
            if matched_t.get("subkind") == "rate_limiter" and has_bad:
                outs.append("<think>regressed pinned rule</think>\n```python\nclass TokenBucket:\n    pass\n```")
            elif matched_t.get("subkind") == "monotonic_deque" and not has_bad:
                outs.append("<think>miss</think>\n```python\ndef broken(): pass\n```")
            else:
                outs.append(_solve_task_deterministically(matched_t))
        return outs

    _, _, r4 = execute_guard_rsi_evolution_round(
        round_idx=4,
        tasks=rounds_tasks[3],
        incumbent_harness=harness,
        domain_rule_map=domain_rule_map,
        guard_engine=guard_engine,
        batch_generate_fn=_gen_round4_pinned_regress,
        verified_distill_ledger=verified_ledger,
        num_candidate_proposals=6,
        min_verified_distill_samples=150,
    )
    assert r4["pinned_regressions"] >= 1
    assert r4["promoted"] is False, f"Candidate regressing pinned rule {pinned_sample_rid!r} MUST be blocked!"

    print(
        f"[Gate2-3 PASS] 4_rounds_unique_tasks={len(all_ids)} (overlap=0) | "
        f"r1_gain={r1['gain_rate']:.4f} (2x2={r1['paired_transition_matrix']['task_level_2x2']}) | "
        f"r2_zero_gain_rejected={not r2['promoted']} | r3_iff_narrowed={r3['narrowed_iff_scope_applied']} (pinned={len(harness.pinned_rules)}) | "
        f"r4_pinned_regress_blocked={r4['pinned_regressions']} | verified_sha256_hashes={len(set(r1['verified_distill_sha256s']))}"
    )
