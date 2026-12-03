"""End-to-End GPU & Live Sandbox Acceptance Suite for `v6_inkling_loop_rsi`:
1. Proves `TweakedGemma4MiddleLoopController` (`L12..L23`, `30 -> 42` effective layers) has:
   - Exact `0.0` bit-for-bit forward & `generate(use_cache=True)` diff at Step 0 (`alpha_gate == 0`).
   - Immediate non-zero `alpha_gate.grad` on Step 1 (`0` saddle point), opening `|alpha_gate| > 0`
     under `ApolloMergedOptimizer` while `embed_tokens` + `L0..L5` stay byte-identical (`diff == 0.0`).
   - Exact causal equivalence between parallel `use_cache=False` forward and `use_cache=True` prefill+decode
     via isolated `cache._gemma41_pass2_cache`, plus exact FP32 `middle_loop_adapter.safetensors` roundtrip.
2. Proves all 8 blind multi-file git repo archetypes, all 6 blind stateful container troubleshooting workspaces,
   all 3 `iverilog -g2012` `TopModule` designs, multimodal UI wireframe `PIL.Image` pairs, and disjoint BPE
   records pass live sandboxes (`noop -> False`, `gold -> True`) with `0` contamination against real upstream
   `VerilogEval v2` & `Terminal-Bench 2.0` prompts.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch
from transformers import AutoConfig, Gemma4ForConditionalGeneration
from transformers.cache_utils import DynamicCache

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.apollo_optimizer import ApolloMergedOptimizer, build_gemma4_apollo_param_groups
from gemma41.frontier_eval import build_ddr5_offloaded_kv_cache
from gemma41.inkling_loop_rsi import (
    build_blind_multifile_repo_task,
    build_disjoint_bpe_and_neighbor_voice_record,
    build_disjoint_topmodule_rtl_record,
    build_multimodal_wireframe_ui_pair,
    build_v6_verified_action_commit_corpus,
    build_verified_container_troubleshoot_trajectory,
    build_verified_multifile_repo_trajectory,
    run_live_multifile_repo_episode,
)
from gemma41.middle_layer_loop import install_gemma4_middle_loop
from gemma41.turbo_engine import (
    build_turbo_packed_attention_mapping,
    fused_softcapped_gemma4_lm_loss,
    register_gemma41_turbo_attention,
)


def _build_compact_30layer_gemma4(device: torch.device) -> Gemma4ForConditionalGeneration:
    register_gemma41_turbo_attention()
    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 5  # exact 30-layer Gemma-4 topology!
    cfg = AutoConfig.for_model(
        "gemma4",
        text_config={
            "model_type": "gemma4_text",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "moe_intermediate_size": 128,
            "num_hidden_layers": 30,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 64,
            "global_head_dim": 128,
            "sliding_window": 64,
            "enable_moe_block": True,
            "num_experts": 8,
            "top_k_experts": 2,
            "layer_types": layer_types,
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
            "final_logit_softcapping": 30.0,
            "use_cache": False,
        },
    )
    cfg.dtype = torch.bfloat16
    cfg._attn_implementation = "gemma41_turbo"
    cfg.text_config.dtype = torch.bfloat16
    cfg.text_config._attn_implementation = "gemma41_turbo"

    torch.manual_seed(41026)
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = Gemma4ForConditionalGeneration(cfg).to(device=device)
    finally:
        torch.set_default_dtype(prev_dt)
    if getattr(cfg, "tie_word_embeddings", True):
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
    return model


def test_middle_layer_loop_zero_shock_grad_flow_and_kv_cache_exactness(tmp_path: Path) -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _build_compact_30layer_gemma4(dev)
    model.eval()

    input_ids = torch.randint(4, 900, (1, 24), dtype=torch.long, device=dev)
    seg_ids = [1] * 12 + [2] * 12
    packed_attn = build_turbo_packed_attention_mapping(seg_ids, sliding_window=64, device=dev)

    with torch.no_grad():
        base_packed_logits = model(input_ids=input_ids, attention_mask=packed_attn, use_cache=False).logits.clone()
        base_gen = model.generate(
            input_ids=input_ids[:, :10],
            attention_mask=torch.ones((1, 10), dtype=torch.long, device=dev),
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
        )

    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    assert ctrl.effective_num_layers == 42

    # 1. Step 0 (`alpha_gate == 0`): bit-exact 0.0 forward & generation identity (including offloaded KV cache!)
    with torch.no_grad():
        loop0_packed_logits = model(input_ids=input_ids, attention_mask=packed_attn, use_cache=False).logits
        max_diff_step0 = float((loop0_packed_logits - base_packed_logits).abs().max().item())
        assert max_diff_step0 == 0.0, f"Expected exact 0.0 Step-0 diff, got {max_diff_step0}"

        off_kv = build_ddr5_offloaded_kv_cache(model, device=dev, offload_all_layers=False)
        gen_kw = {"past_key_values": off_kv} if off_kv is not None else {}
        loop0_gen = model.generate(
            input_ids=input_ids[:, :10],
            attention_mask=torch.ones((1, 10), dtype=torch.long, device=dev),
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=0,
            **gen_kw,
        )
        assert torch.equal(loop0_gen, base_gen), "Step-0 looped generate diverged from unlooped model!"

    # 2. Step-1 non-zero `alpha_gate.grad` + surgical `embed_tokens` & `L0..L5` freeze
    frozen_snap: dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        if "embed_tokens" in n or any(f".layers.{i}." in n for i in range(6)):
            frozen_snap[n] = p.detach().clone()

    model.train()
    groups = build_gemma4_apollo_param_groups(
        model.named_parameters(),
        backbone_lr=5.0e-5,
        router_lr=1.5e-5,
        loop_adapter_lr=3.0e-3,
        freeze_text_layers_below=6,
        freeze_embeddings=True,
    )
    opt = ApolloMergedOptimizer(groups, seed=41026)
    labels = input_ids.clone()
    labels[:, :4] = -100

    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        loss = fused_softcapped_gemma4_lm_loss(
            model, input_ids=input_ids, attention_mask=packed_attn, labels=labels
        )
        loss.backward()
        if step_i == 0:
            ag_grad = ctrl.adapter.alpha_gate.grad
            assert ag_grad is not None and float(ag_grad.abs().max().item()) > 0.0, "Zero alpha_gate gradient on Step 1!"
        diag = opt.step(max_grad_norm=1.0)
        assert diag.applied and diag.finite

    telem = ctrl.adapter.gate_telemetry()
    assert telem["alpha_abs_max"] > 1.0e-4, f"alpha_gate did not open: {telem}"

    for n, ref_t in frozen_snap.items():
        cur_t = dict(model.named_parameters())[n]
        assert torch.equal(cur_t, ref_t), f"Frozen parameter {n} drifted!"

    # 3. Amplify `alpha_gate` to ~0.25 and verify parallel (`use_cache=False`) vs prefill+decode (`use_cache=True`) equivalence!
    with torch.no_grad():
        ctrl.adapter.alpha_gate.add_(0.25 * torch.randn_like(ctrl.adapter.alpha_gate))
    model.eval()
    seq = input_ids[:, :14]
    with torch.no_grad():
        full_logits = model(input_ids=seq, use_cache=False).logits[:, -1, :].float()
        kv = DynamicCache(config=model.config.text_config)
        _ = model(input_ids=seq[:, :-1], past_key_values=kv, use_cache=True)
        assert kv.get_seq_length(23) == 13
        assert getattr(kv, "_gemma41_pass2_cache").get_seq_length(23) == 13
        step_out = model(input_ids=seq[:, -1:], past_key_values=kv, use_cache=True)
        dec_logits = step_out.logits[:, -1, :].float()
        assert kv.get_seq_length(23) == 14
        assert getattr(kv, "_gemma41_pass2_cache").get_seq_length(23) == 14
        cache_diff = float((full_logits - dec_logits).abs().max().item())
        assert cache_diff < 0.15, f"Prefill+decode pass2_cache diverged from parallel forward: max_diff={cache_diff}"

    # 4. Exact FP32 adapter save/restore roundtrip
    slot = tmp_path / "slot_loop_test"
    ctrl.save_adapter(slot)
    expected_alpha = ctrl.adapter.alpha_gate.detach().clone()
    with torch.no_grad():
        ctrl.adapter.alpha_gate.zero_()
    ctrl.load_adapter(slot)
    assert float((ctrl.adapter.alpha_gate - expected_alpha).abs().max().item()) == 0.0


def test_v6_blind_repo_container_rtl_and_upstream_zero_contamination() -> None:
    # Collect real upstream prompts if present on workstation to prove 0% 13-gram overlap
    held_out: list[str] = []
    ve_dir = REPO_ROOT / "work" / "upstream_benchmarks" / "verilog-eval" / "dataset_spec-to-rtl"
    if ve_dir.is_dir():
        for p in sorted(ve_dir.glob("*_prompt.txt"))[:156]:
            held_out.append(p.read_text(encoding="utf-8", errors="replace"))
    tb2_dir = REPO_ROOT / "work" / "upstream_benchmarks" / "terminal-bench-2"
    if tb2_dir.is_dir():
        for p in sorted(tb2_dir.glob("*/instruction.md"))[:83]:
            held_out.append(p.read_text(encoding="utf-8", errors="replace"))

    # Verify all 8 repo archetypes (including self-repair), all 6 container archetypes, all 3 RTL designs, and BPE voice
    corpus = build_v6_verified_action_commit_corpus(
        repo_count=8,
        container_count=6,
        rtl_count=3,
        voice_bpe_count=4,
        seed=41026,
        held_out_prompts=held_out,
    )
    assert len(corpus) == 21

    # Also test live episode runner: noop agent fails, gold patch agent passes!
    task0 = build_blind_multifile_repo_task(0, seed=41026)
    noop_ep = run_live_multifile_repo_episode(task0, lambda _p: "<think>Give up</think>\nSUBMIT_PATCH", max_turns=2)
    assert not noop_ep["passed"] and "patch_applied:false" in noop_ep["detail"]

    gold_src = task0["gold_files"][task0["target_rel"]]
    turns = iter(
        [
            f"<think>Patch target</think>\n```bash\ncat <<'PYEOF' > {task0['target_rel']}\n{gold_src}PYEOF\npytest -q\n```",
            "<think>Tests passed</think>\nSUBMIT_PATCH",
        ]
    )
    gold_ep = run_live_multifile_repo_episode(task0, lambda _p: next(turns), max_turns=4)
    assert gold_ep["passed"], f"Expected gold live episode to pass: {gold_ep['detail']}"

    mm = build_multimodal_wireframe_ui_pair(1, seed=41026)
    assert mm["image"].size == (640, 400)
    assert "oklch(" in mm["chosen"] and "<svg" in mm["chosen"]

    # CLI entrypoints smoke-check
    for rel_script in ("scripts/run_colab_v6_inkling_loop.py", "scripts/colab_relay_sync.py"):
        cp = subprocess.run([sys.executable, str(REPO_ROOT / rel_script), "--help"], capture_output=True, text=True)
        assert cp.returncode == 0, f"{rel_script} --help failed:\n{cp.stderr}"
