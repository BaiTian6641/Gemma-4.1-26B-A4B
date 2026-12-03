"""Deterministic Mathematical & System Acceptance Suite for Gemma 4.1 `v6.1`
(`Layer 1: SpecLoop` x `Layer 2: DFlash-DSpark-FR-Spec` + `Pass2RouterAdapter` + `S_alloc=1041`).

Covers all 10 gating invariants:
1. `test_dflash_tricache_greedy_bit_exact_parity`
2. `test_dflash_frspec_32k_longtail_lossless_recovery`
3. `test_dspark_markov_head_breaks_parallel_mode_mixing`
4. `test_greedy_18layer_cached_stem_bit_exact_parity`
5. `test_overprovisioned_sliding_ring_and_crop_rollback`
6. `test_b_kv1_so_d_rope_commutativity_and_zero_hole_skip`
7. `test_sinkhorn_mhc_picard_contraction_k4`
8. `test_pass2_router_adapter_zero_shock_and_grad`
9. `test_left_pad_beam_reorder_and_s1_think_continuation`
10. `test_frozen_backbone_sidecar_training_zero_drift`
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch
from torch import nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gemma41.dflash_loop_drafter import (
    DFlashBlockDiffusionBackbone,
    DFlashContextCache,
    DFlashDSparkLoopModel,
    DSparkMarkovConfidenceHead,
    FRSpecSubVocabHead,
    LoopAwareFeatureFuser,
    TriCacheDFlashCoordinator,
    leviathan_block_rejection_sample,
)
from gemma41.middle_layer_loop import Pass2RouterAdapter, install_gemma4_middle_loop
from gemma41.speculative_middle_loop import (
    AdaptiveMiddleLoopSkipper,
    DualLoopCacheManager,
    LatentDeltaSpeculator,
    OverprovisionedSlidingRingBuffer,
    Pass1ToPass2KVForwarder,
    SelfSpeculativeLoopDecoder,
    SinkhornMHCPicardMixer,
    apply_rope_2d,
    logits_to_filtered_probs,
    verify_18_layers_from_cached_stem,
)


def _load_train_v61_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "train_v61_spec_loop_and_dflash.py"
    spec = importlib.util.spec_from_file_location("train_v61_spec_loop_and_dflash", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_compact_30layer_gemma4(
    device: torch.device,
    *,
    sliding_window: int = 64,
    vocab_size: int = 512,
    hidden_size: int = 128,
    dtype: torch.dtype = torch.float32,
    seed: int = 41026,
) -> Any:
    """Build a compact 30-layer Gemma-4 MoE model with exact `(5x sliding + 1x full) x 5` topology."""
    from transformers import AutoConfig, Gemma4ForConditionalGeneration

    layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 5
    cfg = AutoConfig.for_model(
        "gemma4",
        text_config={
            "model_type": "gemma4_text",
            "vocab_size": int(vocab_size),
            "hidden_size": int(hidden_size),
            "intermediate_size": int(hidden_size * 2),
            "moe_intermediate_size": int(hidden_size // 2),
            "num_hidden_layers": 30,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_global_key_value_heads": 2,
            "head_dim": 32,
            "global_head_dim": 64,
            "sliding_window": int(sliding_window),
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
    cfg.dtype = dtype
    cfg.text_config.dtype = dtype

    torch.manual_seed(seed)
    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        model = Gemma4ForConditionalGeneration(cfg).to(device=device)
    finally:
        torch.set_default_dtype(prev_dt)
    if getattr(cfg, "tie_word_embeddings", True):
        model.lm_head.weight = model.model.language_model.embed_tokens.weight
    model.eval()
    return model


def _build_compact_drafter(model: Any, device: torch.device, *, hot_vocab_size: int = 256) -> DFlashDSparkLoopModel:
    text_cfg = model.config.text_config
    vocab_size = int(text_cfg.vocab_size)
    hid = int(text_cfg.hidden_size)
    hot_ids = torch.arange(min(hot_vocab_size, vocab_size), dtype=torch.long, device=device)
    drafter = DFlashDSparkLoopModel(
        target_hidden_size=hid,
        d_draft=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
        max_block_size=16,
        markov_rank=32,
        full_vocab_size=vocab_size,
        hot_vocab_ids=hot_ids,
        hot_vocab_size=int(hot_ids.numel()),
        logit_softcap=float(getattr(text_cfg, "final_logit_softcapping", 30.0) or 30.0),
        share_lm_head_weight=model.lm_head.weight,
    ).to(device=device, dtype=next(model.parameters()).dtype)
    drafter.eval()
    return drafter


def _serial_greedy_42l(model: Any, prompt: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=model.config.text_config)
    with torch.no_grad():
        out = model(input_ids=prompt, past_key_values=cache, use_cache=True)
        tok = out.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
        tokens = [tok]
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=tok, past_key_values=cache, use_cache=True)
            tok = out.logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
            tokens.append(tok)
    return torch.cat([prompt, *tokens], dim=1)


# ---------------------------------------------------------------------------
# Test 1: DFlash Tri-Cache Greedy Bit-Exact Parity (k in {0, 3, 7, 15})
# ---------------------------------------------------------------------------


def test_dflash_tricache_greedy_bit_exact_parity() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _build_compact_30layer_gemma4(dev, sliding_window=64, vocab_size=512, hidden_size=128, dtype=torch.float32)
    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    with torch.no_grad():
        torch.manual_seed(101)
        ctrl.adapter.alpha_gate.copy_(0.25 * torch.randn_like(ctrl.adapter.alpha_gate))

    prompt = torch.randint(4, 240, (1, 10), dtype=torch.long, device=dev)
    total_new = 30  # g_0 + (0+1) + (3+1) + (7+1) + (15+1) = 1 + 1 + 4 + 8 + 16 = 30!
    ref_seq = _serial_greedy_42l(model, prompt, max_new_tokens=total_new)
    ref_gen = ref_seq[:, prompt.shape[1] :]  # [1, 30]

    drafter = _build_compact_drafter(model, dev, hot_vocab_size=256)
    coord = TriCacheDFlashCoordinator(model, ctrl, drafter, block_size=16, surv_threshold=0.38)

    # A. Exact injected accept lengths k in {0, 3, 7, 15}
    prefill_logits, main_cache, dflash_cache = coord.prefill(prompt)
    assert coord.assert_tri_cache_invariant(main_cache, dflash_cache) == 10
    first_tok = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    assert torch.equal(first_tok, ref_gen[:, 0:1])

    emitted_parts = [first_tok]
    anchor = first_tok
    cursor = 1  # Next index inside ref_gen to generate

    plan = [
        (0, 4),   # accept 0 of 4 -> emit 1 (g_1)
        (3, 6),   # accept 3 of 6 -> emit 4 (g_2..g_5)
        (7, 10),  # accept 7 of 10 -> emit 8 (g_6..g_13)
        (15, 15), # accept ALL 15 of 15 + Bonus -> emit 16 (g_14..g_29)
    ]
    prev_append_calls = dflash_cache.append_calls
    for expected_k, m_draft in plan:
        draft_vec = torch.zeros((1, m_draft), dtype=torch.long, device=dev)
        for j in range(expected_k):
            draft_vec[0, j] = ref_gen[0, cursor + j]
        if expected_k < m_draft:
            wrong_id = (int(ref_gen[0, cursor + expected_k].item()) + 17) % 256
            draft_vec[0, expected_k] = wrong_id

        acc_seq, anchor, stats = coord.step_block(
            anchor,
            main_cache,
            dflash_cache,
            temperature=0.0,
            override_draft_ids=draft_vec,
        )
        assert stats["accepted_drafts"] == expected_k, f"Expected k={expected_k}, got {stats}"
        assert acc_seq.shape[1] == expected_k + 1
        assert torch.equal(acc_seq, ref_gen[:, cursor : cursor + expected_k + 1])
        expected_cache_len = prompt.shape[1] + cursor + expected_k
        assert coord.assert_tri_cache_invariant(main_cache, dflash_cache) == expected_cache_len
        assert dflash_cache.append_calls == prev_append_calls + 1
        prev_append_calls = dflash_cache.append_calls
        emitted_parts.append(acc_seq)
        cursor += expected_k + 1

    full_out = torch.cat([prompt, *emitted_parts], dim=1)
    assert torch.equal(full_out, ref_seq), "TriCacheDFlashCoordinator diverged from 42L reference!"

    # B. End-to-end real drafter (no override) greedy generation parity
    gen_seq, mc2, dc2, _st = coord.generate(prompt, max_new_tokens=12, block_size=6, temperature=0.0)
    assert torch.equal(gen_seq, ref_seq[:, : prompt.shape[1] + 12])
    assert coord.assert_tri_cache_invariant(mc2, dc2) == int(mc2.get_seq_length(23))


# ---------------------------------------------------------------------------
# Test 2: FR-Spec 32K Hot-Vocab Long-Tail Lossless Recovery (T=0 & T=0.8)
# ---------------------------------------------------------------------------


def test_dflash_frspec_32k_longtail_lossless_recovery() -> None:
    # Part A: Full Gemma-4 scale V=262,144, V_hot=32,768, rare token id=259,000 outside V_hot
    full_v = 262_144
    hot_v = 32_768
    rare_id = 259_000
    hot_ids = torch.arange(hot_v, dtype=torch.long)

    # Verify FRSpecSubVocabHead softcapping stays strictly within (-30, 30)
    sub_head = FRSpecSubVocabHead(
        target_hidden_size=16,
        hot_vocab_ids=hot_ids,
        full_vocab_size=full_v,
        logit_softcap=30.0,
    )
    h_big = torch.full((1, 16), 100.0)
    capped = sub_head(h_big)
    assert capped.shape == (1, hot_v)
    assert float(capped.abs().max().item()) <= 30.0

    # Greedy T = 0.0: target puts argmax at rare_id = 259,000 (outside hot_v = 32,768)
    t_logits_262k = torch.full((1, 2, full_v), -10.0, dtype=torch.float32)
    t_logits_262k[0, 0, rare_id] = 15.0
    t_logits_262k[0, 1, 42] = 10.0
    q_hot_262k = torch.zeros((1, 1, hot_v), dtype=torch.float32)
    q_hot_262k[0, 0, 7] = 1.0
    draft_ids_262k = torch.tensor([[7]], dtype=torch.long)

    k_acc, next_tok = leviathan_block_rejection_sample(
        draft_ids_262k, q_hot_262k, t_logits_262k, hot_ids, temperature=0.0
    )
    assert k_acc == 0
    assert int(next_tok[0, 0].item()) == rare_id, f"Failed greedy recovery of rare token {rare_id}"

    # Stochastic T = 0.8 on 262K: rare_id has ~99.9% target mass -> must recover rare_id immediately
    t_logits_262k_stoch = torch.full((1, 2, full_v), -25.0, dtype=torch.float32)
    t_logits_262k_stoch[0, 0, rare_id] = 12.0
    t_logits_262k_stoch[0, 0, 7] = 2.0
    gen_262k = torch.Generator().manual_seed(41026)
    k_s, tok_s = leviathan_block_rejection_sample(
        draft_ids_262k, q_hot_262k, t_logits_262k_stoch, hot_ids, temperature=0.8, generator=gen_262k
    )
    assert k_s == 0 and int(tok_s[0, 0].item()) == rare_id

    # Part B: Statistical Proposition-2 TV < 0.015 proof at T = 0.8 with long-tail tokens outside V_hot
    v_stat = 64
    v_hot_stat = 16
    hot_stat = torch.arange(v_hot_stat, dtype=torch.long)
    rare_a, rare_b = 55, 61  # strictly outside [0..15]

    t_logits = torch.full((1, 2, v_stat), -20.0, dtype=torch.float32)
    # Mix of hot tokens AND dominant long-tail tokens outside V_hot
    t_logits[0, 0, 0] = 1.4
    t_logits[0, 0, 3] = 1.1
    t_logits[0, 0, 7] = 0.7
    t_logits[0, 0, rare_a] = 2.0
    t_logits[0, 0, rare_b] = 1.5

    q_logits_hot = torch.full((v_hot_stat,), -20.0, dtype=torch.float32)
    q_logits_hot[0] = 2.2
    q_logits_hot[3] = 1.0
    q_logits_hot[7] = 1.6
    q_logits_hot[11] = 0.9

    temp = 0.8
    p_target = logits_to_filtered_probs(t_logits[0, 0, :], temperature=temp)
    q_hot_probs = logits_to_filtered_probs(q_logits_hot, temperature=temp)
    assert float(p_target[rare_a] + p_target[rare_b]) > 0.45

    n_trials = 12_000
    gen = torch.Generator().manual_seed(2026)
    counts = torch.zeros(v_stat, dtype=torch.long)
    sampled_hot_idx = torch.multinomial(q_hot_probs, num_samples=n_trials, replacement=True, generator=gen)
    q_hot_batch = q_hot_probs.view(1, 1, v_hot_stat)

    for i in range(n_trials):
        d_id = hot_stat[sampled_hot_idx[i]].view(1, 1)
        k_i, tok_i = leviathan_block_rejection_sample(
            d_id, q_hot_batch, t_logits, hot_stat, temperature=temp, generator=gen
        )
        emitted = int(d_id[0, 0].item()) if k_i == 1 else int(tok_i[0, 0].item())
        counts[emitted] += 1

    p_emp = counts.float() / float(n_trials)
    tv_dist = 0.5 * float((p_emp - p_target).abs().sum().item())
    assert tv_dist < 0.015, f"Proposition-2 stochastic TV={tv_dist:.5f} exceeded 0.015!"
    assert abs(float(p_emp[rare_a] - p_target[rare_a])) < 0.015
    assert abs(float(p_emp[rare_b] - p_target[rare_b])) < 0.015


# ---------------------------------------------------------------------------
# Test 3: DSpark Markov Head Breaks Parallel Mode Mixing (`let x` vs `var y`)
# ---------------------------------------------------------------------------


def test_dspark_markov_head_breaks_parallel_mode_mixing() -> None:
    torch.manual_seed(41026)
    # Toy vocab: 0=<anchor>, 1="let", 2="var", 3="x", 4="y"
    vocab_size = 8
    d_target = 32
    d_draft = 32

    emb = nn.Embedding(vocab_size, d_target)
    with torch.no_grad():
        emb.weight.copy_(torch.eye(vocab_size, d_target) * 2.0)

    head = DSparkMarkovConfidenceHead(d_draft=d_draft, target_hidden_size=d_target, rank=24)
    frspec = FRSpecSubVocabHead(
        target_hidden_size=d_target,
        hot_vocab_ids=torch.arange(vocab_size),
        full_vocab_size=vocab_size,
        logit_softcap=30.0,
        share_lm_head_weight=emb.weight,
    )

    # Identical parallel backbone outputs (u_1, u_2) for BOTH modes -> pure parallel decoding MUST mix modes!
    u_fixed = torch.randn(1, 2, d_draft)

    # Training batch: Mode A = [anchor=0 -> let=1 -> x=3], Mode B = [anchor=0 -> var=2 -> y=4]
    u_batch = u_fixed.expand(2, 2, d_draft)
    prev_ids = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)
    targ_ids = torch.tensor([[1, 3], [2, 4]], dtype=torch.long)
    prev_embs = emb(prev_ids).detach()

    opt = torch.optim.AdamW(head.parameters(), lr=3e-2)
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        h_draft, surv_p = head.forward_teacher_forced(u_batch, prev_embs)
        logits = frspec(h_draft)  # [2, 2, V]
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targ_ids.reshape(-1))
        # Calibrate survival high on both slots
        loss = loss + 0.1 * F.binary_cross_entropy(surv_p, torch.full_like(surv_p, 0.95))
        loss.backward()
        opt.step()

    # Sample 200 pairs autoregressively through DSpark Markov head at T=1.0
    head.eval()
    gen = torch.Generator().manual_seed(777)
    anchor_emb = emb(torch.tensor([0], dtype=torch.long))
    pair_counts: dict[tuple[int, int], int] = {}
    with torch.no_grad():
        for _ in range(200):
            d_ids, _q, surv = head.forward_autoregressive_markov(
                u_fixed, anchor_emb, emb, frspec, temperature=1.0, generator=gen
            )
            pair = (int(d_ids[0, 0].item()), int(d_ids[0, 1].item()))
            pair_counts[pair] = pair_counts.get(pair, 0) + 1

    illegal = pair_counts.get((1, 4), 0) + pair_counts.get((2, 3), 0)
    valid_a = pair_counts.get((1, 3), 0)
    valid_b = pair_counts.get((2, 4), 0)
    assert illegal == 0, f"Mode mixing occurred! Illegal cross-pairs={illegal}, counts={pair_counts}"
    assert valid_a > 50 and valid_b > 50, f"Expected balanced bimodal sampling, got {pair_counts}"

    # Verify dynamic survival truncation
    surv_test = torch.tensor([[0.9, 0.9, 0.8, 0.2, 0.2]])
    # cumprod: [0.9, 0.81, 0.648, 0.1296, 0.02592] -> 3 slots >= 0.38
    assert DSparkMarkovConfidenceHead.compute_effective_block_len(surv_test, surv_threshold=0.38) == 3


# ---------------------------------------------------------------------------
# Test 4: Greedy 18-Layer Cached-Stem Bit-Exact Parity (Route A, 0 Double-Append)
# ---------------------------------------------------------------------------


def test_greedy_18layer_cached_stem_bit_exact_parity() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _build_compact_30layer_gemma4(dev, sliding_window=64, vocab_size=512, hidden_size=128, dtype=torch.float32)
    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    with torch.no_grad():
        torch.manual_seed(202)
        ctrl.adapter.alpha_gate.copy_(0.30 * torch.randn_like(ctrl.adapter.alpha_gate))

    prompt = torch.randint(4, 240, (1, 12), dtype=torch.long, device=dev)
    max_new = 14
    ref_seq = _serial_greedy_42l(model, prompt, max_new_tokens=max_new)

    # Run Route A SelfSpeculativeLoopDecoder (30L draft + 18L zero-recompute verify)
    decoder = SelfSpeculativeLoopDecoder(model, ctrl, gamma=4)
    spec_seq, main_cache, stats = decoder.generate(prompt, max_new_tokens=max_new, gamma=4, temperature=0.0)

    assert torch.equal(spec_seq, ref_seq), (
        f"Route A 18L cached-stem decode diverged!\nref:  {ref_seq.tolist()}\nspec: {spec_seq.tolist()}"
    )
    assert stats["rounds"] >= 1
    synced_len = DualLoopCacheManager.assert_sync_invariant(main_cache, 12, 23)
    # Final emitted token has not been fed yet, so committed cache length is prompt + max_new - 1 (or <= total)
    assert synced_len <= int(spec_seq.shape[1])
    assert int(main_cache.get_seq_length(0)) == int(getattr(main_cache, "_gemma41_pass2_cache").get_seq_length(23))


# ---------------------------------------------------------------------------
# Test 5: Overprovisioned S_alloc=1041 Ring Buffer + DualLoopCacheManager Crop
# ---------------------------------------------------------------------------


def test_overprovisioned_sliding_ring_and_crop_rollback() -> None:
    # Part A: IEEE Theorem 2 `S_alloc = S + B_max + 1 = 1041` zero-copy wraparound rollback
    sw = 1024
    b_max = 16
    ring = OverprovisionedSlidingRingBuffer(
        batch_size=1,
        num_kv_heads=2,
        head_dim=16,
        sliding_window=sw,
        max_spec_block=b_max,
        dtype=torch.float32,
        device="cpu",
    )
    assert ring.s_alloc == 1041

    torch.manual_seed(505)
    # Serial ground-truth history of 1080 tokens (wraps around 1041!)
    total_prefill = 1050
    gt_k = torch.randn(1, 2, total_prefill + 40, 16)
    gt_v = torch.randn(1, 2, total_prefill + 40, 16)

    ring.write_committed(gt_k[:, :, :total_prefill, :], gt_v[:, :, :total_prefill, :], start_pos=0)
    cur_committed = total_prefill

    # Perform multiple speculative writes with rejected tails across wraparound (tau = 0, 1, 3, 16)
    for tau in (0, 1, 3, 16):
        spec_len = b_max + 1  # 17 tokens: [anchor, d_1..d_16]
        fake_k = torch.randn(1, 2, spec_len, 16) * 99.0
        fake_v = torch.randn(1, 2, spec_len, 16) * 99.0
        # First `tau` entries match ground truth; rejected tail holds garbage * 99.0
        if tau > 0:
            fake_k[:, :, :tau, :] = gt_k[:, :, cur_committed : cur_committed + tau, :]
            fake_v[:, :, :tau, :] = gt_v[:, :, cur_committed : cur_committed + tau, :]

        ring.write_speculative(fake_k, fake_v, start_pos=cur_committed)
        new_committed = cur_committed + tau
        ring.rollback_o1(new_committed)
        cur_committed = new_committed

        # Zero tensor copy invariant!
        assert ring.rollback_copy_bytes == 0

        # Active window for query at `cur_committed - 1` (full S=1024 tokens!) must match serial GT with 0.0 error
        k_win, v_win, pos_win = ring.read_active_window(query_pos=cur_committed - 1)
        expected_start = cur_committed - sw
        assert int(k_win.shape[-2]) == sw
        assert int(pos_win[0].item()) == expected_start and int(pos_win[-1].item()) == cur_committed - 1
        assert float((k_win - gt_k[:, :, expected_start:cur_committed, :]).abs().max().item()) == 0.0
        assert float((v_win - gt_v[:, :, expected_start:cur_committed, :]).abs().max().item()) == 0.0

        # Verify mask-based zero-gather ring read covers the exact same valid slots
        k_raw, _v_raw, valid_mask = ring.read_ring_with_mask(query_pos=cur_committed - 1)
        assert int(valid_mask.sum().item()) == sw
        assert k_raw.shape[-2] == 1041

    # Part B: DualLoopCacheManager sliding-window boundary crop rollback (crossing sw & past sw)
    class _MockSlidingLayer:
        def __init__(self, cap: int) -> None:
            self.sliding_window = cap
            self.max_cache_len = cap
            self.is_sliding = True
            self.keys: torch.Tensor | None = None
            self.values: torch.Tensor | None = None
            self.cumulative_length = 0

        def append(self, k: torch.Tensor, v: torch.Tensor) -> None:
            if self.keys is None:
                self.keys, self.values = k.clone(), v.clone()
            else:
                self.keys = torch.cat([self.keys, k], dim=-2)
                self.values = torch.cat([self.values, v], dim=-2)
            self.cumulative_length += int(k.shape[-2])
            if self.keys.shape[-2] > self.max_cache_len:
                self.keys = self.keys[..., -self.max_cache_len :, :]
                self.values = self.values[..., -self.max_cache_len :, :]

        def get_seq_length(self) -> int:
            return self.cumulative_length

    class _MockCache:
        def __init__(self, n_layers: int, sw_cap: int) -> None:
            self.layers = [_MockSlidingLayer(sw_cap) for _ in range(n_layers)]

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self.layers[layer_idx].get_seq_length()

    sw_small = 16
    for base_len, append_m, target_len in [(13, 6, 15), (13, 6, 13), (22, 6, 24), (22, 6, 22)]:
        ref_k = torch.randn(1, 2, base_len + append_m, 8)
        ref_v = torch.randn(1, 2, base_len + append_m, 8)

        c_spec = _MockCache(4, sw_small)
        c_ref = _MockCache(4, sw_small)
        for li in range(4):
            c_spec.layers[li].append(ref_k[:, :, :base_len, :], ref_v[:, :, :base_len, :])
            c_ref.layers[li].append(ref_k[:, :, :target_len, :], ref_v[:, :, :target_len, :])

        snap = DualLoopCacheManager.snapshot_sliding_eviction(c_spec, range(4), base_len, append_m, sw=sw_small)
        for li in range(4):
            c_spec.layers[li].append(
                ref_k[:, :, base_len : base_len + append_m, :],
                ref_v[:, :, base_len : base_len + append_m, :],
            )
        DualLoopCacheManager.crop_layer_range(c_spec, range(4), target_len, base_len + append_m, snap)

        for li in range(4):
            assert c_spec.get_seq_length(li) == target_len
            assert float((c_spec.layers[li].keys - c_ref.layers[li].keys).abs().max().item()) == 0.0
            assert float((c_spec.layers[li].values - c_ref.layers[li].values).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 6: Solution B-KV1 SO(D) RoPE Commutativity & 80% MoRD Zero-Hole Skip
# ---------------------------------------------------------------------------


def test_b_kv1_so_d_rope_commutativity_and_zero_hole_skip() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Part A: Theorem 3 `Gamma_K(RoPE_t(k)) == RoPE_t(Gamma_K(k))` (< 1e-5) for sliding D=256 & p-RoPE global D=512
    class _Cfg:
        layer_types = (["sliding_attention"] * 5 + ["full_attention"]) * 5
        num_key_value_heads = 8
        num_global_key_value_heads = 2
        head_dim = 256
        global_head_dim = 512

    for mode in ("conformal_2x2", "per_head_scalar"):
        fwd = Pass1ToPass2KVForwarder(_Cfg(), loop_start=12, loop_end=23, mode=mode).to(dev)
        # Verify exact Step-0 identity first
        k_id = torch.randn(1, 8, 5, 256, device=dev)
        v_id = torch.randn(1, 8, 5, 256, device=dev)
        k_out0, v_out0 = fwd.forward_kv(k_id, v_id, 12)
        assert float((k_out0 - k_id).abs().max().item()) == 0.0
        assert float((v_out0 - v_id).abs().max().item()) == 0.0

        # Perturb to non-trivial conformal-orthogonal parameters (a, b)
        torch.manual_seed(606)
        with torch.no_grad():
            for li_s in fwd.k_scale:
                fwd.k_scale[li_s].copy_(0.5 + torch.rand_like(fwd.k_scale[li_s]))
                fwd.k_ortho[li_s].copy_(0.6 * torch.randn_like(fwd.k_ortho[li_s]))

        # Check both sliding layer L12 (D=256, full RoPE) and global layer L23 (D=512, p-RoPE 25% rotated)
        for li, h_kv, d_head, rot_frac in [(12, 8, 256, 1.0), (23, 2, 512, 0.25)]:
            k_base = torch.randn(1, h_kv, 4, d_head, device=dev, dtype=torch.float32)
            q_base = torch.randn(1, h_kv, 4, d_head, device=dev, dtype=torch.float32)
            positions = torch.tensor([[0, 7, 137, 4095]], device=dev, dtype=torch.float32)
            half = d_head // 2
            rot_planes = int(half * rot_frac)
            inv_freq = torch.zeros(half, device=dev, dtype=torch.float32)
            inv_freq[:rot_planes] = 1.0 / (10000.0 ** (torch.arange(rot_planes, device=dev).float() / rot_planes))
            angles = positions.unsqueeze(-1) * inv_freq.view(1, 1, -1)  # [1, 4, half]
            emb_a = torch.cat([angles, angles], dim=-1).unsqueeze(1)  # [1, 1, 4, D]
            cos_t, sin_t = torch.cos(emb_a), torch.sin(emb_a)

            lhs = fwd.forward_key(apply_rope_2d(k_base, cos_t, sin_t), li)
            rhs = apply_rope_2d(fwd.forward_key(k_base, li), cos_t, sin_t)
            comm_err = float((lhs - rhs).abs().max().item())
            assert comm_err < 1e-5, f"RoPE commutativity violated ({mode}, L{li}): {comm_err}"

            # Relative-position shift invariance: <RoPE_{t+dt}(q), Gamma_K RoPE_{s+dt}(k)> == <RoPE_t(q), Gamma_K RoPE_s(k)>
            shift = 53.0
            angles_s = (positions + shift).unsqueeze(-1) * inv_freq.view(1, 1, -1)
            emb_s = torch.cat([angles_s, angles_s], dim=-1).unsqueeze(1)
            cos_s, sin_s = torch.cos(emb_s), torch.sin(emb_s)
            dot_orig = (apply_rope_2d(q_base, cos_t, sin_t) * lhs).sum(dim=-1)
            dot_shifted = (
                apply_rope_2d(q_base, cos_s, sin_s) * fwd.forward_key(apply_rope_2d(k_base, cos_s, sin_s), li)
            ).sum(dim=-1)
            shift_err = float((dot_orig - dot_shifted).abs().max().item())
            assert shift_err < 1e-4, f"Relative-position shift invariance violated ({mode}, L{li}): {shift_err}"

    # Part B: Live 80% MoRD skip on compact 30-layer Gemma 4 (Prefill + Decode -> ZERO KV holes!)
    from transformers.cache_utils import DynamicCache

    model = _build_compact_30layer_gemma4(dev, sliding_window=64, vocab_size=512, hidden_size=128, dtype=torch.float32)
    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    with torch.no_grad():
        ctrl.adapter.alpha_gate.fill_(0.2)

    speculator = LatentDeltaSpeculator(hidden_size=128, rank=32, max_passes=4).to(dev)
    kv_fwd = Pass1ToPass2KVForwarder(model.config.text_config, loop_start=12, loop_end=23, mode="conformal_2x2").to(dev)
    skipper = AdaptiveMiddleLoopSkipper(
        speculator, kv_fwd, risk_threshold=0.95, gamma_flux=0.5, target_active_ratio=0.20
    )
    ctrl.spec_loop_hook = skipper

    kv = DynamicCache(config=model.config.text_config)
    prompt = torch.randint(4, 240, (1, 20), dtype=torch.long, device=dev)
    with torch.no_grad():
        out_pre = model(input_ids=prompt, past_key_values=kv, use_cache=True)
        assert torch.isfinite(out_pre.logits).all()
        assert DualLoopCacheManager.assert_sync_invariant(kv, 12, 23) == 20
        assert skipper.active_tokens == 4 and skipper.skipped_tokens == 16  # exact 80% skip!

        # Decode 4 skipped steps + 1 forced active step -> zero holes at every step
        tok = out_pre.logits[:, -1:, :].argmax(dim=-1)
        for step_i in range(5):
            skipper.risk_threshold = 0.0 if step_i == 3 else 0.99
            out_step = model(input_ids=tok, past_key_values=kv, use_cache=True)
            assert torch.isfinite(out_step.logits).all()
            assert DualLoopCacheManager.assert_sync_invariant(kv, 12, 23) == 21 + step_i
            tok = out_step.logits[:, -1:, :].argmax(dim=-1)

    assert skipper.skip_rate >= 0.75
    ctrl.spec_loop_hook = None


# ---------------------------------------------------------------------------
# Test 7: Sinkhorn mHC Birkhoff Norm <= 1 & K=4 Parallel Picard Contraction
# ---------------------------------------------------------------------------


def test_sinkhorn_mhc_picard_contraction_k4() -> None:
    torch.manual_seed(707)
    mixer = SinkhornMHCPicardMixer(num_streams=4, hidden_size=64, max_passes=4, sinkhorn_iters=20, tau=0.8)

    # 1. Birkhoff doubly-stochastic polytope checks (`row_sums == 1`, `col_sums == 1`, `sigma_max <= 1`)
    for mat_logits in [torch.randn(4, 4) * 3.0, torch.randn(2, 2) * 5.0, 8.0 * torch.eye(4)]:
        m_mat = SinkhornMHCPicardMixer.sinkhorn_knopp(mat_logits, iters=24, tau=1.0)
        assert float(m_mat.min().item()) >= 0.0
        assert float((m_mat.sum(dim=-1) - 1.0).abs().max().item()) < 1e-5
        assert float((m_mat.sum(dim=-2) - 1.0).abs().max().item()) < 1e-5
        sigma_max = float(torch.linalg.svdvals(m_mat).max().item())
        assert sigma_max <= 1.0 + 1e-5, f"Birkhoff spectral norm exceeded 1: {sigma_max}"

    # 2. Non-expansive RMS ball clamp & [0, 1] convex merge
    h_entry = torch.randn(2, 6, 64)
    h_huge = h_entry * 5.0 + torch.randn_like(h_entry)
    h_clamped = SinkhornMHCPicardMixer.clamp_rms_ball(h_huge, h_entry)
    rms_entry = h_entry.pow(2).mean(dim=-1).sqrt()
    rms_clamped = h_clamped.pow(2).mean(dim=-1).sqrt()
    assert bool((rms_clamped <= rms_entry + 1e-5).all().item())

    h_a = torch.ones(2, 64)
    h_b = torch.full((2, 64), 3.0)
    merged_hi = SinkhornMHCPicardMixer.convex_residual_merge(h_a, h_b, torch.tensor(5.0))
    merged_lo = SinkhornMHCPicardMixer.convex_residual_merge(h_a, h_b, torch.tensor(-5.0))
    assert float((merged_hi - h_b).abs().max().item()) == 0.0
    assert float((merged_lo - h_a).abs().max().item()) == 0.0

    # 3. K=4 Parallel Picard Fixed-Point Contraction vs exact serial K=4 execution
    # Build a contractive nonlinear loop operator with `kappa_picard ~ 0.18 < 1`
    w_loop = torch.randn(64, 64) / (64.0**0.5)
    # Normalize spectral norm of w_loop to 1.0
    w_loop = w_loop / float(torch.linalg.svdvals(w_loop).max().item())
    gate = 0.18

    def contractive_step(h_ent: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh((h_prev - 0.5 * h_ent) @ w_loop)
        return h_prev + gate * delta

    h_p1 = contractive_step(h_entry, h_entry)
    # Exact serial K=4 trajectory: [h^(1), h^(2), h^(3), h^(4)]
    serial = [h_p1]
    for _ in range(3):
        serial.append(contractive_step(h_entry, serial[-1]))
    serial_traj = torch.stack(serial, dim=0)

    # Start from perturbed speculative initial trajectory
    init_traj = serial_traj.clone()
    init_traj[1:] = init_traj[1:] + 0.15 * torch.randn_like(init_traj[1:])

    res = mixer.picard_parallel_verify(
        h_entry,
        init_traj,
        contractive_step,
        max_picard_iters=4,
        tol=1e-4,
        enforce_rms_ball=False,
    )
    assert res.converged, f"Picard failed to converge: {res.residual_history}"
    assert res.parallel_calls <= 4
    assert res.contraction_factor < 1.0, f"Expected contraction < 1, got {res.contraction_factor}"
    rel_err = float(
        ((res.final_state - serial_traj[-1]).norm() / serial_traj[-1].norm().clamp_min(1e-6)).item()
    )
    assert rel_err < 1e-4, f"Parallel Picard final state diverged from serial K=4 fixed point: {rel_err}"


# ---------------------------------------------------------------------------
# Test 8: Pass2RouterAdapter Zero-Shock, Pass-2 Isolation, Grad, & Save/Load
# ---------------------------------------------------------------------------


def test_pass2_router_adapter_zero_shock_and_grad(tmp_path: Path) -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _build_compact_30layer_gemma4(dev, sliding_window=64, vocab_size=512, hidden_size=128, dtype=torch.float32)

    # Reference controller WITHOUT router adapter (with non-zero alpha_gate so Pass 2 is active!)
    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    with torch.no_grad():
        ctrl.adapter.alpha_gate.fill_(0.35)

    x = torch.randint(4, 240, (1, 10), dtype=torch.long, device=dev)
    with torch.no_grad():
        ref_logits = model(input_ids=x, use_cache=False).logits.clone()

    # Save legacy v6 checkpoint (no pass2_router_adapter.* keys)
    legacy_slot = tmp_path / "legacy_v6_slot"
    ctrl.save_adapter(legacy_slot)

    # Enable zero-initialized Pass2RouterAdapter -> Step-0 diff MUST be strictly 0.0!
    ra = ctrl.enable_router_adapter(rank=16, device=dev)
    assert isinstance(ra, Pass2RouterAdapter)
    with torch.no_grad():
        step0_logits = model(input_ids=x, use_cache=False).logits
        diff_step0 = float((step0_logits - ref_logits).abs().max().item())
        assert diff_step0 == 0.0, f"Expected exact 0.0 Step-0 router adapter diff, got {diff_step0}"

    # Verify backward-compatible load of legacy v6 checkpoint into router-adapter-enabled controller
    ctrl.load_adapter(legacy_slot)
    assert float(ra.telemetry()["up_abs_max"]) == 0.0

    # Verify Pass-1 router logits stay untouched while Pass-2 router logits shift when `up != 0`
    captured_l12: list[torch.Tensor] = []

    def _spy_l12(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
        captured_l12.append(out.detach().clone())

    spy_handle = model.model.language_model.layers[12].router.proj.register_forward_hook(_spy_l12)
    try:
        with torch.no_grad():
            _ = model(input_ids=x, use_cache=False)
            p1_zero, p2_zero = captured_l12[0], captured_l12[1]
            captured_l12.clear()

            torch.manual_seed(808)
            ra.layer_adapters["12"]["up"].weight.copy_(
                0.5 * torch.randn_like(ra.layer_adapters["12"]["up"].weight)
            )
            _ = model(input_ids=x, use_cache=False)
            p1_mod, p2_mod = captured_l12[0], captured_l12[1]
            assert float((p1_mod - p1_zero).abs().max().item()) == 0.0, "Pass2RouterAdapter leaked into Pass 1!"
            assert float((p2_mod - p2_zero).abs().max().item()) > 1e-3, "Pass2RouterAdapter did not affect Pass 2!"
            ra.layer_adapters["12"]["up"].weight.zero_()
    finally:
        spy_handle.remove()

    # Step-1 backward: verify non-zero gradient on `up.weight` from Step 0!
    model.train()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in ra.parameters():
        p.requires_grad_(True)

    out_tr = model(input_ids=x, use_cache=False).logits
    loss = F.cross_entropy(out_tr[:, :-1, :].reshape(-1, out_tr.shape[-1]), x[:, 1:].reshape(-1))
    loss.backward()

    nonzero_up_layers = sum(
        1
        for blk in ra.layer_adapters.values()
        if blk["up"].weight.grad is not None and float(blk["up"].weight.grad.abs().max().item()) > 0.0
    )
    assert nonzero_up_layers == 12, f"Expected non-zero Step-1 up.grad on all 12 loop layers, got {nonzero_up_layers}"

    # Save/load roundtrip with router adapter weights
    with torch.no_grad():
        for blk in ra.layer_adapters.values():
            blk["up"].weight.copy_(0.1 * torch.randn_like(blk["up"].weight))
    expected_up12 = ra.layer_adapters["12"]["up"].weight.detach().clone()

    v61_slot = tmp_path / "v61_router_slot"
    ctrl.save_adapter(v61_slot)
    with torch.no_grad():
        ra.layer_adapters["12"]["up"].weight.zero_()
    ctrl.load_adapter(v61_slot)
    assert float((ra.layer_adapters["12"]["up"].weight - expected_up12).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 9: Left-Pad position_ids, Beam Reorder/Crop Proxy, & s1 <think> Continuation
# ---------------------------------------------------------------------------


def test_left_pad_beam_reorder_and_s1_think_continuation() -> None:
    from transformers.cache_utils import DynamicCache

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = _build_compact_30layer_gemma4(dev, sliding_window=64, vocab_size=512, hidden_size=128, dtype=torch.float32)
    ctrl = install_gemma4_middle_loop(model, loop_start=12, loop_end=23, beta_init=0.5, device=dev)
    with torch.no_grad():
        torch.manual_seed(909)
        ctrl.adapter.alpha_gate.copy_(0.22 * torch.randn_like(ctrl.adapter.alpha_gate))

    # A. Direct forward() with left-padded 2D attention_mask (`position_ids=None`)
    active_toks = torch.tensor([[12, 34, 56, 78]], dtype=torch.long, device=dev)
    padded_batch = torch.tensor(
        [
            [0, 0, 12, 34, 56, 78],
            [9, 10, 11, 12, 13, 14],
        ],
        dtype=torch.long,
        device=dev,
    )
    padded_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
        device=dev,
    )
    with torch.no_grad():
        unpadded_logits = model(input_ids=active_toks, use_cache=False).logits[0, -1, :].float()
        padded_logits = model(input_ids=padded_batch, attention_mask=padded_mask, use_cache=False).logits[0, -1, :].float()
        diff_lp = float((unpadded_logits - padded_logits).abs().max().item())
        assert diff_lp < 1e-3, f"Left-padded direct forward diverged from unpadded: max_diff={diff_lp}"

    # B. Transparent proxy on `main_cache` mirrors `reorder_cache`, `batch_repeat_interleave`, and `crop` onto `pass2_cache`
    kv_batch = DynamicCache(config=model.config.text_config)
    with torch.no_grad():
        _ = model(input_ids=padded_batch, attention_mask=padded_mask, past_key_values=kv_batch, use_cache=True)
    p2_batch = getattr(kv_batch, "_gemma41_pass2_cache")
    k23_before = p2_batch.layers[23].keys.clone()
    assert k23_before.shape[0] == 2 and k23_before.shape[-2] == 6

    # Reorder beams [1, 0]
    beam_idx = torch.tensor([1, 0], dtype=torch.long, device=dev)
    kv_batch.reorder_cache(beam_idx)
    assert torch.equal(p2_batch.layers[23].keys[0], k23_before[1])
    assert torch.equal(p2_batch.layers[23].keys[1], k23_before[0])

    # Batch repeat interleave x2
    if hasattr(kv_batch, "batch_repeat_interleave"):
        kv_batch.batch_repeat_interleave(2)
        assert p2_batch.layers[23].keys.shape[0] == 4
        assert torch.equal(p2_batch.layers[23].keys[0], k23_before[1])
        assert torch.equal(p2_batch.layers[23].keys[1], k23_before[1])

    # Crop to length 4
    kv_batch.crop(4)
    assert kv_batch.get_seq_length(23) == 4
    assert p2_batch.get_seq_length(23) == 4
    assert p2_batch.layers[23].keys.shape[-2] == 4

    # C. Seamless `s1` `<think>` continuation via `TriCacheDFlashCoordinator` (zero re-prefill, exact greedy parity!)
    drafter = _build_compact_drafter(model, dev, hot_vocab_size=256)
    coord = TriCacheDFlashCoordinator(model, ctrl, drafter, block_size=6, surv_threshold=0.38)

    prompt = torch.randint(4, 200, (1, 8), dtype=torch.long, device=dev)
    prefill_logits, mc, dc = coord.prefill(prompt)
    anchor = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
    acc1, anchor, _st1 = coord.step_block(anchor, mc, dc, block_size=5, temperature=0.0)
    phase1_seq = torch.cat([prompt, prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True), acc1], dim=1)
    # Note: `anchor` (= phase1_seq[:, -1:]) has not yet been fed into the 3 caches (`len == phase1_seq.len - 1`)
    assert coord.assert_tri_cache_invariant(mc, dc) == phase1_seq.shape[1] - 1

    # Inject closing `</think>\n` suffix tokens along with unfed `anchor` in one seamless continuation call!
    close_think_ids = torch.tensor([[201, 202, 203]], dtype=torch.long, device=dev)
    suffix_to_feed = torch.cat([anchor, close_think_ids], dim=1)
    _suf_logits, next_anchor = coord.continue_with_suffix(suffix_to_feed, main_cache=mc, dflash_cache=dc, temperature=0.0)
    combined_prefix = torch.cat([phase1_seq, close_think_ids], dim=1)
    assert coord.assert_tri_cache_invariant(mc, dc) == combined_prefix.shape[1]

    acc2, _next_a2, _st2 = coord.step_block(next_anchor, mc, dc, block_size=5, temperature=0.0)
    cont_tokens = torch.cat([next_anchor, acc2], dim=1)

    # Compare against clean single-shot 42L reference from `combined_prefix`
    ref_after = _serial_greedy_42l(model, combined_prefix, max_new_tokens=int(cont_tokens.shape[1]))
    assert torch.equal(cont_tokens, ref_after[:, combined_prefix.shape[1] :]), "s1 continuation diverged from 42L ref!"


# ---------------------------------------------------------------------------
# Test 10: Frozen-Backbone Sidecar Training Zero Drift (`byte_diff == 0`)
# ---------------------------------------------------------------------------


def test_frozen_backbone_sidecar_training_zero_drift(tmp_path: Path) -> None:
    train_mod = _load_train_v61_module()
    out_dir = tmp_path / "v61_sidecar_dry_run"

    receipt = train_mod.run_frozen_backbone_sidecar_training(
        dry_run_synthetic=True,
        output_dir=out_dir,
        steps=16,
        lr=3.0e-3,
        block_size=6,
        num_anchors=6,
        seq_len=48,
        hot_vocab_size=64,
        sidecar_device="cpu",
        seed=41026,
    )

    assert receipt["external_teacher_distillation"] is False
    assert receipt["frozen_backbone_audit"]["byte_diff"] == 0
    assert receipt["frozen_backbone_audit"]["checked_tensors"] > 0
    assert receipt["loss_dropped"] is True, f"Expected loss to decrease, got receipt={receipt}"
    assert receipt["final_loss"] < receipt["initial_loss"]

    # Verify saved safetensors reload cleanly
    reloaded_drafter = DFlashDSparkLoopModel.load_safetensors(out_dir / "dflash_dspark_loop.safetensors")
    assert reloaded_drafter.config_dict["hot_vocab_size"] == 64
    reloaded_spec = LatentDeltaSpeculator.load_safetensors(out_dir / "speculative_loop_head.safetensors")
    assert reloaded_spec.hidden_size == 64

    # Verify CLI `--help` smoke check
    cp = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train_v61_spec_loop_and_dflash.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert cp.returncode == 0, f"CLI --help failed:\n{cp.stderr}"
