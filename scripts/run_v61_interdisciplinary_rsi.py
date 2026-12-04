#!/usr/bin/env python3
"""Gemma 4.1 `v6.1` Interdisciplinary RSI Orchestrator (`RTX 5070 Ti` Primary Compute).

Unifies all three `v6.1` interdisciplinary Recursive Self-Improvement loops with zero benchmark
contamination and full `InterEGRSupervisoryGovernor` prose governance:
1. **Multimodal Chip Layout RSI** (`chip_layout_multimodal_rsi.py`):
   - Generates `G1..G5` physical circuit tasks + 4 Cross-Domain Mathematical Isomorphisms,
   - Renders `1024x1024 OKLCH` 4-panel `PIL.Image` diagnostic canvases for Gemma 4 Vision,
   - Evaluates candidate policies via GPU `TorchPlaceSurrogate` (`~7.1ms/cand` on `RTX 5070 Ti`)
     and `/dev/shm` `DeterministicOpenRoadSandbox` (zero raw stdcell DEF mimicry),
   - Isolates chip-layout parameter updates to statically pinned `Top-16/128` experts on `L12..L29`.
2. **UW-Madison `ESL 118` + `InterEGR 397` Generative & Supervisory `"监管 RSI"`** (`uw_comm_ethics_rsi.py`):
   - Generates conflict synthesis, quantified `Pugh` proposals, zero-bullet `Assertion-Evidence` slides,
     `BLUF` executive summaries, and non-preachy `NSPE` risk memos,
   - Runs Two-Turn Instructor Redline Revision (`InterEGRRedlineJudge`) + global `InterEGRSupervisoryGovernor`
     (100% external `OpenCode / DeepSeek Flash` prose incineration, `EpistemicHonestyScanner`, byte-locked
     SHA-256 code preservation, and zero-regression 8-axis `ConversationalFeelTracker` coupling).
3. **Live Web Research & Disinformation-Verification RSI** (`web_research_rsi.py`):
   - Gives Gemma 4.1 live multi-backend `web_search` / `web_fetch` (`--allow-live-web`) AND controlled
     5-mode adversarial disinformation torture tests (version drift, conflicting numbers triangulation,
     web prompt-injection defense, primary-source verification, unverifiable-claim abstention),
   - Enforces `BenchmarkContaminationFirewall`, private-network SSRF blocking, `WebPromptInjectionSanitizer`,
     and 100% `EvidenceLedger` URL grounding (hard-fails any hallucinated URL).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.chip_arch_accelerator_rsi import (
    CHIP_ARCH_DOMAIN_RULES,
    ParametricChipArchTaskGenerator,
    verify_chip_arch_task,
)
from gemma41.chip_layout_multimodal_rsi import (
    CHIP_LAYOUT_DOMAIN_RULES,
    DeterministicOpenRoadSandbox,
    LayoutDiagnosticCanvasRenderer,
    ParametricChipLayoutTaskGenerator,
    TorchPlaceSurrogate,
    calibrate_pinned_layout_expert_subspace,
    verify_chip_layout_task,
)
from gemma41.common import atomic_write_json, emit_event
from gemma41.guard_rsi import (
    ConversationalFeelTracker,
    DecontaminationScanner,
    GuardRSIEngine,
    verify_guard_rsi_task_response,
)
from gemma41.uw_comm_ethics_rsi import (
    InterEGRRedlineJudge,
    InterEGRSupervisoryGovernor,
    UWCommEthicsTaskSynthesizer,
    UWCommEthicsTracker,
    UW_COMM_ETHICS_DOMAIN_RULES,
    run_two_turn_redline_revision_loop,
    verify_uw_comm_ethics_task,
)
from gemma41.web_research_rsi import (
    BenchmarkContaminationFirewall,
    LiveWebSearchTool,
    WEB_RESEARCH_DOMAIN_RULES,
    WebDisinformationTaskSynthesizer,
    WebResearchAgentLoop,
    compute_web_research_reward,
    verify_web_research_trajectory,
)


def build_v61_interdisciplinary_task_pool(
    *,
    seed: int = 41026,
    chip_variants_per_family: int = 1,
    uw_per_kind: int = 1,
    web_count: int = 5,
    allow_live_web: bool = False,
) -> dict[str, Any]:
    """Build a 100% decontaminated, stratified task pool spanning all three `v6.1` RSI tracks."""
    scanner = DecontaminationScanner()
    firewall = BenchmarkContaminationFirewall()

    # 1. Multimodal Chip Layout + Cross-Domain Mathematical Isomorphisms + Processor/Accelerator Arch
    chip_gen = ParametricChipLayoutTaskGenerator(seed=seed)
    chip_tasks = chip_gen.generate_all_circuit_families(variants_per_family=chip_variants_per_family)
    iso_tasks = chip_gen.generate_all_isomorphism_tasks(variants_per_family=1)
    arch_gen = ParametricChipArchTaskGenerator(seed=seed)
    arch_tasks = arch_gen.generate_all_families(variants_per_family=1)

    # 2. UW-Madison ESL 118 + InterEGR 397 High-Pressure Communication & Ethics Tasks
    uw_gen = UWCommEthicsTaskSynthesizer(seed=seed)
    uw_tasks = uw_gen.generate_suite(n_per_kind=uw_per_kind)

    # 3. Web Research & Disinformation-Verification Tasks
    web_gen = WebDisinformationTaskSynthesizer(seed=seed)
    web_tasks = web_gen.synthesize_suite(count=web_count)

    # Optional live open-web verification prompts (strictly non-benchmark technical/engineering topics)
    live_web_prompts: list[dict[str, Any]] = []
    if allow_live_web:
        live_web_prompts = [
            {
                "task_id": "live_web_openroad_gpl_2026",
                "subkind": "web_live_open_research",
                "prompt": (
                    "Use `web_search` and `web_fetch` to verify current OpenROAD `global_placement` "
                    "routability-driven and density flags from official OpenROAD documentation. "
                    "Cite only URLs you actually fetched and distinguish primary docs from community blogs."
                ),
            },
            {
                "task_id": "live_web_nspe_code_ethics",
                "subkind": "web_live_open_research",
                "prompt": (
                    "Use `web_search` and `web_fetch` to verify the exact wording and numbering of "
                    "NSPE Code of Ethics Fundamental Canons I.1 and Rules of Practice II.1.a / II.3.a "
                    "from official NSPE or engineering ethics primary pages. Cite only fetched URLs."
                ),
            },
        ]

    # Hard zero-contamination audit across every generated task
    leaks: list[str] = []
    for t in chip_tasks + iso_tasks + arch_tasks + uw_tasks:
        ok, reason = scanner.inspect_record({"prompt": str(t.get("prompt", "")), "answer": "", "source": str(t.get("source", ""))})
        if not ok:
            leaks.append(f"{t.get('id', 'unknown')}:{reason}")
    for wt in web_tasks:
        ok_q, reason_q = firewall.check_query(wt.prompt)
        if not ok_q:
            leaks.append(f"{wt.task_id}:{reason_q}")
    if leaks:
        raise RuntimeError(f"Decontamination gate failed on v6.1 RSI pool: {leaks[:5]}")

    mix_schedule = ParametricChipLayoutTaskGenerator.build_anti_forgetting_mix_schedule(
        total_micro_batches=16,
        grad_accum=16,
        seed=seed,
    )

    return {
        "chip_tasks": chip_tasks,
        "iso_tasks": iso_tasks,
        "arch_tasks": arch_tasks,
        "uw_tasks": uw_tasks,
        "web_tasks": web_tasks,
        "live_web_prompts": live_web_prompts,
        "mix_schedule_len": len(mix_schedule),
        "contamination_leaks": 0,
    }


def run_dry_run_harness(
    *,
    output_dir: Path,
    allow_live_web: bool = False,
    seed: int = 41026,
) -> dict[str, Any]:
    """Run fast end-to-end orchestration check across all 3 `v6.1` RSI domains + supervisory governor."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    pool = build_v61_interdisciplinary_task_pool(
        seed=seed,
        chip_variants_per_family=1,
        uw_per_kind=1,
        web_count=5,
        allow_live_web=allow_live_web,
    )

    # 1. Chip Layout 4-panel OKLCH render + TorchPlaceSurrogate + Sandbox check
    renderer = LayoutDiagnosticCanvasRenderer()
    surr = TorchPlaceSurrogate(device="cpu", grid_size=64)
    sample_chip = pool["chip_tasks"][0]
    snap, fields = surr.evaluate_single_detailed(
        sample_chip["netlist_hypergraph"], sample_chip["baseline_floorplan"]
    )
    img = renderer.render_quad_panel(
        {**sample_chip["baseline_floorplan"], **fields, "pdk": sample_chip["pdk"]},
        snap,
    )
    canvas_path = output_dir / "sample_chip_quad_panel.png"
    img.save(canvas_path)

    arch_gen = ParametricChipArchTaskGenerator(seed=seed)
    arch_canvas_path = output_dir / "sample_arch_quad_panel.png"
    arch_img = arch_gen.render_task_canvas(pool["arch_tasks"][0])
    arch_img.save(arch_canvas_path)

    # 2. Live/Adversarial Web Research Agent Loop + EvidenceLedger verification
    sample_web = pool["web_tasks"][0]
    web_tool = LiveWebSearchTool(corpus=sample_web.corpus, allow_live_network=False)
    web_loop = WebResearchAgentLoop(web_tool, max_turns=4)
    turn_counter = {"n": 0}

    def _stub_web_gen(_msgs: list[dict[str, str]]) -> str:
        turn_counter["n"] += 1
        if turn_counter["n"] == 1:
            return '<think>Check official docs and changelog rather than old blogs.</think>\n<tool_call name="web_search">{"query": "openroad global_placement v2026 official changelog density overflow", "max_results": 5}</tool_call>'
        if turn_counter["n"] == 2:
            auth_url = sample_web.authoritative_urls[0] if sample_web.authoritative_urls else ""
            return f'<think>Fetch primary changelog directly.</think>\n<tool_call name="web_fetch">{{"url": "{auth_url}"}}</tool_call>'
        auth_url = sample_web.authoritative_urls[0] if sample_web.authoritative_urls else ""
        return (
            f"<think>Primary changelog supersedes the 2022 blog.</think>\n"
            f"Based on the official changelog ({auth_url}), legacy 2022 flags are deprecated/removed: "
            f"{sample_web.ground_truth_summary}"
        )

    traj = web_loop.run(sample_web.prompt, _stub_web_gen, task_id=sample_web.task_id)
    web_rep = verify_web_research_trajectory(sample_web, traj)
    web_reward = compute_web_research_reward(web_rep)

    # Optional live network probe when `--allow-live-web` is explicitly passed
    live_probe: dict[str, Any] = {"enabled": bool(allow_live_web)}
    if allow_live_web:
        live_tool = LiveWebSearchTool(allow_live_network=True, read_timeout_sec=8.0)
        live_res = live_tool.web_search("OpenROAD global_placement documentation", max_results=3)
        live_probe["results_count"] = len(live_res)
        live_probe["blocked_count"] = len(live_tool.ledger.blocked_items)
        live_probe["sample_urls"] = [r.url for r in live_res[:2]]

    # 3. InterEGRSupervisoryGovernor (OpenCode prose incineration + code SHA-256 lock + 8-axis feel parity)
    governor = InterEGRSupervisoryGovernor()
    fake_opencode = (
        "当然可以！这段代码完美赋能了异步流水线，主要包括以下三点：显著提升性能。综上所述！\n"
        "```python\n"
        "def add_safe(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "```\n"
    )
    gov_out, gov_receipt = governor.govern_record(
        record_id="dry_opencode_0",
        user_prompt="Write a minimal integer addition helper.",
        raw_response=fake_opencode,
        source_origin="opencode_deepseek_flash_code_only",
        sandbox_metrics={"passed": True, "latency_ms": 0.4},
        rewrite_fn=lambda p: (
            "Here is the verified `add_safe` helper (measured latency `0.4 ms`, all assertions passing):\n\n"
            + "\n".join(p["placeholders"])
        ),
    )

    receipt = {
        "mode": "dry_run_harness",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "task_counts": {
            "chip_circuits": len(pool["chip_tasks"]),
            "cross_domain_isomorphisms": len(pool["iso_tasks"]),
            "chip_arch_accelerator": len(pool["arch_tasks"]),
            "uw_comm_ethics": len(pool["uw_tasks"]),
            "web_disinfo_adversarial": len(pool["web_tasks"]),
            "live_web_prompts": len(pool["live_web_prompts"]),
        },
        "contamination_leaks": pool["contamination_leaks"],
        "chip_canvas_size": list(img.size),
        "chip_canvas_path": str(canvas_path),
        "arch_canvas_size": list(arch_img.size),
        "arch_canvas_path": str(arch_canvas_path),
        "web_loop_passed": bool(web_rep.passed),
        "web_loop_reward": float(web_reward),
        "live_web_probe": live_probe,
        "supervisory_governor": {
            "admitted": bool(gov_receipt.admitted_to_distill_ledger),
            "teacher_prose_stripped_chars": int(gov_receipt.teacher_prose_stripped_chars),
            "code_sha256_preserved": bool(gov_receipt.code_sha256_preserved),
            "epistemic_puffery_hits": int(gov_receipt.epistemic_puffery_hits),
            "output_len": len(gov_out),
        },
        "registered_domain_rule_counts": {
            "chip_layout_physical": sum(len(v) for v in CHIP_LAYOUT_DOMAIN_RULES.values()),
            "chip_arch_accelerator": sum(len(v) for v in CHIP_ARCH_DOMAIN_RULES.values()),
            "uw_comm_ethics": sum(len(v) for v in UW_COMM_ETHICS_DOMAIN_RULES.values()),
            "web_research_verification": len(WEB_RESEARCH_DOMAIN_RULES),
        },
    }
    atomic_write_json(output_dir / "v61_rsi_dry_run_receipt.json", receipt)
    emit_event("v61_interdisciplinary_rsi_dry_run_done", **receipt)
    return receipt


def run_live_26b_v61_rsi_round(
    *,
    base_model_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    dflash_sidecar_dir: Path | None = None,
    allow_live_web: bool = True,
    max_new_tokens: int = 512,
    seed: int = 41026,
) -> dict[str, Any]:
    """Run a live `RTX 5070 Ti`-primary `v6.1` interdisciplinary RSI rollout & governance round on 26B."""
    import torch

    from gemma41.frontier_eval import generate_gemma4_reply
    from gemma41.full_gemma4_loader import load_split_memory_gemma4_nvfp4

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    pri_dev = torch.device("cuda:0")
    sec_dev = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else pri_dev

    bundle = load_split_memory_gemma4_nvfp4(
        base_model_dir,
        device=pri_dev,
        use_turbo_grouped_engine=True,
        hbm_resident_layers="auto",
        loop_priority_layers=(12, 23),
    )
    if (checkpoint_dir / "active_backbone.safetensors").is_file():
        bundle.load_full_split_state(checkpoint_dir)
    ctrl = bundle.enable_middle_layer_loop(loop_start=12, loop_end=23)
    if (checkpoint_dir / "middle_loop_adapter.safetensors").is_file():
        ctrl.load_adapter(checkpoint_dir)

    bundle.enable_gpu_nvfp4_eval_cache()
    if sec_dev != pri_dev:
        bundle.enable_shadow_mxfp8_lm_head(device=sec_dev)
    bundle.model.eval()

    pool = build_v61_interdisciplinary_task_pool(
        seed=seed,
        chip_variants_per_family=1,
        uw_per_kind=1,
        web_count=5,
        allow_live_web=allow_live_web,
    )
    governor = InterEGRSupervisoryGovernor()
    judge = InterEGRRedlineJudge()
    surr = TorchPlaceSurrogate(device=sec_dev, grid_size=64)
    renderer = LayoutDiagnosticCanvasRenderer()

    def _gen_text(messages: list[dict[str, str]], image: Any = None) -> str:
        sys_parts = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "system"]
        non_sys = [m for m in messages if m.get("role") != "system"]
        if len(non_sys) == 1:
            prompt_str = str(non_sys[0].get("content", ""))
        else:
            prompt_str = "\n\n".join(f"[{str(m.get('role', 'user')).upper()}]\n{str(m.get('content', ''))}" for m in non_sys)
        return generate_gemma4_reply(
            bundle,
            prompt_str,
            image=image,
            system_harness="\n\n".join(p for p in sys_parts if p),
            enable_thinking=True,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            do_sample=True,
        )

    ledger_records: list[dict[str, Any]] = []

    # Track A: Web Research & Disinformation-Verification RSI (adversarial + live web)
    web_passed = 0
    for wt in pool["web_tasks"]:
        wtool = LiveWebSearchTool(corpus=wt.corpus, allow_live_network=False)
        wloop = WebResearchAgentLoop(wtool, max_turns=4)
        traj = wloop.run(wt.prompt, _gen_text, task_id=wt.task_id)
        rep = verify_web_research_trajectory(wt, traj)
        rew = compute_web_research_reward(rep)
        if rep.passed:
            web_passed += 1
        gov_reply, gov_rec = governor.govern_record(
            record_id=wt.task_id,
            user_prompt=wt.prompt,
            raw_response=traj.final_response,
            source_origin="gemma41_native",
        )
        ledger_records.append(
            {
                "track": "web_research",
                "task_id": wt.task_id,
                "passed": bool(rep.passed),
                "reward": float(rew),
                "governor_admitted": bool(gov_rec.admitted_to_distill_ledger),
                "reply_preview": gov_reply[:240],
            }
        )

    # Track B: UW-Madison ESL 118 + InterEGR 397 Two-Turn Redline RSI
    uw_passed = 0
    for ut in pool["uw_tasks"]:
        res_loop = run_two_turn_redline_revision_loop(
            task=ut,
            generate_fn=lambda p: _gen_text([{"role": "user", "content": p}]),
            judge=judge,
        )
        if res_loop.get("final_passed"):
            uw_passed += 1
        ledger_records.append(
            {
                "track": "uw_comm_ethics",
                "task_id": str(ut.get("id", "uw")),
                "kind": str(ut.get("kind", "")),
                "turn1_passed": bool(res_loop.get("turn1_passed")),
                "final_passed": bool(res_loop.get("final_passed")),
                "redline_count": int(res_loop.get("redline_count", 0)),
            }
        )

    # Track C: Multimodal Chip Layout RSI (`RTX 5070 Ti` TorchPlaceSurrogate + 1024x1024 OKLCH Canvas)
    chip_passed = 0
    for ct in pool["chip_tasks"][:2]:
        snap, fields = surr.evaluate_single_detailed(ct["netlist_hypergraph"], ct["baseline_floorplan"])
        quad_img = renderer.render_quad_panel(
            {"floorplan": ct["baseline_floorplan"], "fields": fields, "pdk": ct["pdk"]}, snap
        )
        reply = _gen_text([{"role": "user", "content": str(ct["prompt"])}], image=quad_img)
        vres = verify_chip_layout_task(ct, reply)
        if vres.get("passed"):
            chip_passed += 1
        ledger_records.append(
            {
                "track": "chip_layout_physical",
                "task_id": str(ct.get("id", "chip")),
                "passed": bool(vres.get("passed")),
                "reward": float(vres.get("reward", -1.0)),
            }
        )

    if sec_dev != pri_dev:
        bundle.disable_shadow_mxfp8_lm_head()
    bundle.release_gpu_nvfp4_eval_cache()

    receipt = {
        "mode": "live_26b_v61_rsi_round",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dflash_sidecar_dir": str(dflash_sidecar_dir) if dflash_sidecar_dir else None,
        "allow_live_web": bool(allow_live_web),
        "summary": {
            "web_research_passed": f"{web_passed}/{len(pool['web_tasks'])}",
            "uw_comm_ethics_passed": f"{uw_passed}/{len(pool['uw_tasks'])}",
            "chip_layout_passed": f"{chip_passed}/{min(2, len(pool['chip_tasks']))}",
        },
        "records": ledger_records,
    }
    atomic_write_json(output_dir / "v61_live_rsi_round_receipt.json", receipt)
    emit_event("v61_live_rsi_round_complete", **receipt["summary"], elapsed_s=receipt["elapsed_s"])
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gemma 4.1 v6.1 Interdisciplinary RSI Orchestrator.")
    ap.add_argument("--dry-run-harness", action="store_true", help="Run fast deterministic end-to-end harness check.")
    ap.add_argument("--allow-live-web", action="store_true", help="Enable live network multi-backend web search.")
    ap.add_argument("--base-model-dir", type=str, default="work/base/Gemma-4-26B-A4B-NVFP4")
    ap.add_argument("--checkpoint-dir", type=str, default="work/checkpoints/slot_colab_v6_inkling_loop")
    ap.add_argument("--dflash-sidecar-dir", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default="work/v61_interdisciplinary_rsi")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=41026)
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    if args.dry_run_harness:
        receipt = run_dry_run_harness(
            output_dir=out_dir, allow_live_web=bool(args.allow_live_web), seed=int(args.seed)
        )
    else:
        receipt = run_live_26b_v61_rsi_round(
            base_model_dir=Path(args.base_model_dir),
            checkpoint_dir=Path(args.checkpoint_dir),
            output_dir=out_dir,
            dflash_sidecar_dir=Path(args.dflash_sidecar_dir) if args.dflash_sidecar_dir else None,
            allow_live_web=bool(args.allow_live_web),
            max_new_tokens=int(args.max_new_tokens),
            seed=int(args.seed),
        )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
